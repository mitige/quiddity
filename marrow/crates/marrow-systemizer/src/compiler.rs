use anyhow::{Context, Result};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use crate::haec_std::HaecStdCrate;

/// Compilation profile for `wasm32-unknown-unknown` pure-compute candidate solutions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CompileMode {
    /// `#![no_std]` zero-import `wasm32-unknown-unknown` cdylib.
    NoStd,
    /// Pure-compute `std`/`alloc` `wasm32-unknown-unknown` cdylib (still MUST pass
    /// `cradle::WasmSandbox::compile_strict` zero-imports verification).
    StdPure,
}

/// Structured compiler diagnostic parsed directly from `rustc --error-format=json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StructuredDiagnostic {
    pub code: Option<String>,
    pub level: String,
    pub message: String,
    pub line: Option<u32>,
    pub col: Option<u32>,
    pub rendered: String,
    pub suggestion: Option<String>,
}

/// Output of a host `rustc --target=wasm32-unknown-unknown` compilation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompileOutput {
    pub success: bool,
    pub wasm_bytes: Vec<u8>,
    pub wasm_sha256: String,
    pub stderr: String,
    pub compile_ms: f64,
    pub diagnostics: Vec<StructuredDiagnostic>,
    pub warnings_clean: bool,
}

impl CompileOutput {
    /// Produces a compact, deterministic error/warning summary suitable for multi-turn
    /// `<err>...</err>` model repair prompts, truncated safely on UTF-8 char boundaries.
    pub fn compact_error_summary(&self, max_chars: usize) -> String {
        if max_chars == 0 {
            return String::new();
        }
        if self.success && self.warnings_clean {
            return String::new();
        }

        let mut lines: Vec<String> = Vec::new();

        // Errors first, then warnings / other diagnostics.
        let ordered = self
            .diagnostics
            .iter()
            .filter(|d| d.level == "error" || d.level == "error: internal compiler error")
            .chain(
                self.diagnostics
                    .iter()
                    .filter(|d| d.level != "error" && d.level != "error: internal compiler error"),
            );

        for d in ordered {
            let mut line = String::new();
            if let Some(code) = &d.code {
                line.push('[');
                line.push_str(code);
                line.push_str("] ");
            }
            if let Some(ln) = d.line {
                line.push('L');
                line.push_str(&ln.to_string());
                if let Some(c) = d.col {
                    line.push(':');
                    line.push_str(&c.to_string());
                }
                line.push(' ');
            }
            line.push_str(&d.level);
            line.push_str(": ");
            line.push_str(d.message.trim());
            if let Some(sugg) = &d.suggestion {
                let s = sugg.trim();
                if !s.is_empty() {
                    line.push_str(" (help: ");
                    line.push_str(s);
                    line.push(')');
                }
            }
            lines.push(line);
        }

        let joined = if lines.is_empty() {
            self.stderr.trim().to_string()
        } else {
            lines.join("\n")
        };

        truncate_utf8(&joined, max_chars)
    }
}

/// Single compilation job for parallel batch verification via [`RustcWasmCompiler::compile_batch`].
#[derive(Debug, Clone)]
pub struct CompileJob {
    pub unit_name: String,
    pub rust_source: String,
    pub mode: CompileMode,
    pub haec_std_rlib: Option<PathBuf>,
    pub haec_std_dep_dir: Option<PathBuf>,
    pub deny_warnings: bool,
}

impl CompileJob {
    pub fn new(
        unit_name: impl Into<String>,
        rust_source: impl Into<String>,
        mode: CompileMode,
    ) -> Self {
        Self {
            unit_name: unit_name.into(),
            rust_source: rust_source.into(),
            mode,
            haec_std_rlib: None,
            haec_std_dep_dir: None,
            deny_warnings: false,
        }
    }

    pub fn with_haec_std(mut self, haec_std: &HaecStdCrate) -> Self {
        self.haec_std_rlib = Some(haec_std.rlib_path());
        self.haec_std_dep_dir = Some(haec_std.dep_dir());
        self
    }

    pub fn with_deny_warnings(mut self, deny_warnings: bool) -> Self {
        self.deny_warnings = deny_warnings;
        self
    }
}

/// Host-side `rustc --target wasm32-unknown-unknown` compiler for candidate programs.
/// Tracks every single invocation in `total_calls` for the provenance ledger and guarantees
/// deterministic cleanup of all temporary `.rs`, `.wasm`, `.o`, `.d` artifacts.
pub struct RustcWasmCompiler {
    work_dir: PathBuf,
    total_calls: AtomicU64,
    total_compile_ok: AtomicU64,
    deny_warnings: bool,
}

impl RustcWasmCompiler {
    pub fn new(work_dir: impl AsRef<Path>) -> Result<Self> {
        let dir = work_dir.as_ref().to_path_buf();
        std::fs::create_dir_all(&dir)?;
        Ok(Self {
            work_dir: dir,
            total_calls: AtomicU64::new(0),
            total_compile_ok: AtomicU64::new(0),
            deny_warnings: false,
        })
    }

    /// Configures whether `-D warnings` is passed by default on compilation methods.
    /// When `false` (default), strict warning lints (`-W unused -W dead_code -W unreachable_code
    /// -W unused_mut -W unused_variables`) are still enabled so code compiles while accurately
    /// populating `CompileOutput::warnings_clean`.
    pub fn with_deny_warnings(mut self, deny_warnings: bool) -> Self {
        self.deny_warnings = deny_warnings;
        self
    }

    pub fn work_dir(&self) -> &Path {
        &self.work_dir
    }

    pub fn total_rustc_calls(&self) -> u64 {
        self.total_calls.load(Ordering::Relaxed)
    }

    pub fn total_compile_ok(&self) -> u64 {
        self.total_compile_ok.load(Ordering::Relaxed)
    }

    /// Compile a `#![no_std]` Rust source string into a zero-import `wasm32-unknown-unknown` module.
    /// Preserved for full backward compatibility with existing stages.
    pub fn compile_no_std(&self, unit_name: &str, rust_source: &str) -> Result<CompileOutput> {
        self.compile_internal(
            unit_name,
            rust_source,
            CompileMode::NoStd,
            None,
            None,
            self.deny_warnings,
        )
    }

    /// Compile Rust source (`NoStd` or `StdPure`), optionally linking a verified `libhaec_std.rlib`
    /// crate via `--extern haec_std=<rlib> -L dependency=<dir>`.
    pub fn compile_with_haec_std(
        &self,
        name: &str,
        rust_source: &str,
        mode: CompileMode,
        haec_std: Option<&HaecStdCrate>,
    ) -> CompileOutput {
        self.compile_with_options(name, rust_source, mode, haec_std, self.deny_warnings)
    }

    /// Compile Rust source with explicit `deny_warnings` control (`-D warnings`).
    pub fn compile_with_options(
        &self,
        name: &str,
        rust_source: &str,
        mode: CompileMode,
        haec_std: Option<&HaecStdCrate>,
        deny_warnings: bool,
    ) -> CompileOutput {
        let rlib = haec_std.map(HaecStdCrate::rlib_path);
        let dep_dir = haec_std.map(HaecStdCrate::dep_dir);
        match self.compile_internal(
            name,
            rust_source,
            mode,
            rlib.as_deref(),
            dep_dir.as_deref(),
            deny_warnings,
        ) {
            Ok(out) => out,
            Err(err) => CompileOutput {
                success: false,
                wasm_bytes: Vec::new(),
                wasm_sha256: String::new(),
                stderr: format!("compiler invocation error: {err:#}"),
                compile_ms: 0.0,
                diagnostics: Vec::new(),
                warnings_clean: false,
            },
        }
    }

    /// Compiles a batch of [`CompileJob`]s in parallel across CPU cores using `rayon`,
    /// preserving input order in the returned `Vec<CompileOutput>`.
    pub fn compile_batch(&self, jobs: &[CompileJob]) -> Vec<CompileOutput> {
        jobs.par_iter()
            .map(|job| {
                match self.compile_internal(
                    &job.unit_name,
                    &job.rust_source,
                    job.mode,
                    job.haec_std_rlib.as_deref(),
                    job.haec_std_dep_dir.as_deref(),
                    job.deny_warnings || self.deny_warnings,
                ) {
                    Ok(out) => out,
                    Err(err) => CompileOutput {
                        success: false,
                        wasm_bytes: Vec::new(),
                        wasm_sha256: String::new(),
                        stderr: format!("compiler invocation error: {err:#}"),
                        compile_ms: 0.0,
                        diagnostics: Vec::new(),
                        warnings_clean: false,
                    },
                }
            })
            .collect()
    }

    fn compile_internal(
        &self,
        unit_name: &str,
        rust_source: &str,
        _mode: CompileMode,
        haec_std_rlib: Option<&Path>,
        haec_std_dep_dir: Option<&Path>,
        deny_warnings: bool,
    ) -> Result<CompileOutput> {
        let seq = self.total_calls.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let safe_name = sanitize_crate_ident(unit_name, seq);

        // Isolated per-invocation temp directory guarantees zero collision across rayon threads
        // AND deterministic RAII cleanup of all .rs, .wasm, .o, .d, and auxiliary rustc files.
        let job_dir = self.work_dir.join(format!(".rustc_job_{pid}_{seq}"));
        std::fs::create_dir_all(&job_dir)
            .with_context(|| format!("failed to create temp compile dir {}", job_dir.display()))?;
        let _cleanup = TempDirGuard::new(job_dir.clone());

        let src_path = job_dir.join(format!("{safe_name}.rs"));
        let out_path = job_dir.join(format!("{safe_name}.wasm"));
        std::fs::write(&src_path, rust_source)
            .with_context(|| format!("failed to write source {}", src_path.display()))?;

        let mut cmd = Command::new("rustc");
        cmd.arg("--edition=2021")
            .arg("--crate-type=cdylib")
            .arg("--crate-name")
            .arg(&safe_name)
            .arg("--target=wasm32-unknown-unknown")
            .arg("-C")
            .arg("opt-level=2")
            .arg("-C")
            .arg("panic=abort")
            .arg("--error-format=json")
            .arg("-W")
            .arg("unused")
            .arg("-W")
            .arg("dead_code")
            .arg("-W")
            .arg("unreachable_code")
            .arg("-W")
            .arg("unused_mut")
            .arg("-W")
            .arg("unused_variables");

        if deny_warnings {
            cmd.arg("-D").arg("warnings");
        }

        if let Some(rlib) = haec_std_rlib {
            let mut arg = std::ffi::OsString::from("haec_std=");
            arg.push(rlib.as_os_str());
            cmd.arg("--extern").arg(arg);
        }
        if let Some(dep_dir) = haec_std_dep_dir {
            let mut arg = std::ffi::OsString::from("dependency=");
            arg.push(dep_dir.as_os_str());
            cmd.arg("-L").arg(arg);
        }

        cmd.arg("-o").arg(&out_path).arg(&src_path);

        let t0 = Instant::now();
        let output = cmd.output().context("failed to execute host rustc")?;
        let compile_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let raw_stderr = String::from_utf8_lossy(&output.stderr);
        let (diagnostics, rendered_stderr, has_warnings) =
            parse_rustc_json_diagnostics(&raw_stderr);

        if output.status.success() {
            let wasm_bytes = std::fs::read(&out_path)
                .with_context(|| format!("failed to read compiled wasm {}", out_path.display()))?;
            self.total_compile_ok.fetch_add(1, Ordering::Relaxed);
            let wasm_sha256 = hex::encode(Sha256::digest(&wasm_bytes));
            Ok(CompileOutput {
                success: true,
                wasm_bytes,
                wasm_sha256,
                stderr: rendered_stderr,
                compile_ms,
                diagnostics,
                warnings_clean: !has_warnings,
            })
        } else {
            Ok(CompileOutput {
                success: false,
                wasm_bytes: Vec::new(),
                wasm_sha256: String::new(),
                stderr: rendered_stderr,
                compile_ms,
                diagnostics,
                warnings_clean: false,
            })
        }
    }
}

/// RAII cleanup guard ensuring every per-job temporary directory and its `.rs`, `.wasm`, `.o`,
/// `.d`, and auxiliary files are deterministically removed on scope exit or panic.
struct TempDirGuard {
    dir: PathBuf,
}

impl TempDirGuard {
    fn new(dir: PathBuf) -> Self {
        Self { dir }
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

fn sanitize_crate_ident(unit_name: &str, seq: u64) -> String {
    let mut s = String::with_capacity(unit_name.len() + 16);
    s.push('u');
    s.push('_');
    for c in unit_name.chars() {
        if c.is_ascii_alphanumeric() || c == '_' {
            s.push(c.to_ascii_lowercase());
        } else {
            s.push('_');
        }
        if s.len() >= 48 {
            break;
        }
    }
    s.push('_');
    s.push_str(&seq.to_string());
    s
}

fn truncate_utf8(s: &str, max_chars: usize) -> String {
    let char_count = s.chars().count();
    if char_count <= max_chars {
        return s.to_string();
    }
    if max_chars <= 3 {
        return s.chars().take(max_chars).collect();
    }
    let mut out: String = s.chars().take(max_chars - 3).collect();
    out.push_str("...");
    out
}

// ============================================================================
// `rustc --error-format=json` Parser
// ============================================================================

#[derive(Debug, Deserialize)]
struct RustcJsonDiag {
    #[serde(default)]
    message: String,
    #[serde(default)]
    code: Option<RustcJsonCode>,
    #[serde(default)]
    level: String,
    #[serde(default)]
    spans: Vec<RustcJsonSpan>,
    #[serde(default)]
    children: Vec<RustcJsonDiag>,
    #[serde(default)]
    rendered: Option<String>,
}

#[derive(Debug, Deserialize)]
struct RustcJsonCode {
    code: String,
}

#[derive(Debug, Deserialize)]
struct RustcJsonSpan {
    #[serde(default)]
    line_start: u32,
    #[serde(default)]
    column_start: u32,
    #[serde(default)]
    is_primary: bool,
    #[serde(default)]
    suggested_replacement: Option<String>,
}

/// Parses newline-delimited `rustc --error-format=json` stderr output into:
/// - `Vec<StructuredDiagnostic>` (filtered of noisy summary/failure-note lines)
/// - Human-readable `rendered_stderr` string
/// - `has_warnings: bool`
pub fn parse_rustc_json_diagnostics(raw_stderr: &str) -> (Vec<StructuredDiagnostic>, String, bool) {
    let mut diags = Vec::new();
    let mut rendered_parts = Vec::new();
    let mut has_warnings = false;

    for raw_line in raw_stderr.lines() {
        let trimmed = raw_line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Ok(parsed) = serde_json::from_str::<RustcJsonDiag>(trimmed) {
            if parsed.level == "failure-note" {
                continue;
            }
            let is_summary_line = parsed.spans.is_empty()
                && parsed.code.is_none()
                && (parsed.message.starts_with("aborting due to ")
                    || parsed.message.ends_with(" warning emitted")
                    || parsed.message.ends_with(" warnings emitted"));
            if is_summary_line {
                continue;
            }

            let suggestion = extract_suggestion(&parsed);
            let code = parsed.code.map(|c| c.code);
            if parsed.level == "warning"
                || code.as_deref() == Some("warnings")
                || (parsed.level == "error" && code.as_deref().is_some_and(|c| !c.starts_with('E')))
            {
                has_warnings = true;
            }

            let primary_span = parsed
                .spans
                .iter()
                .find(|s| s.is_primary)
                .or_else(|| parsed.spans.first());
            let line = primary_span.and_then(|s| (s.line_start > 0).then_some(s.line_start));
            let col = primary_span.and_then(|s| (s.column_start > 0).then_some(s.column_start));

            let rendered = parsed
                .rendered
                .unwrap_or_else(|| format!("{}: {}", parsed.level, parsed.message));
            if !rendered.trim().is_empty() {
                rendered_parts.push(rendered.trim_end().to_string());
            }

            diags.push(StructuredDiagnostic {
                code,
                level: parsed.level,
                message: parsed.message,
                line,
                col,
                rendered,
                suggestion,
            });
        } else {
            // Non-JSON stderr line (e.g., rust-lld linker error or environment issue).
            rendered_parts.push(trimmed.to_string());
        }
    }

    (diags, rendered_parts.join("\n"), has_warnings)
}

fn extract_suggestion(diag: &RustcJsonDiag) -> Option<String> {
    // 1. Direct primary span suggested replacement
    if let Some(span) = diag.spans.iter().find(|s| s.is_primary) {
        if let Some(rep) = &span.suggested_replacement {
            if !rep.is_empty() {
                return Some(rep.clone());
            }
        }
    }
    // 2. Child `help` diagnostic (e.g. "consider cloning the value...: `.clone()`")
    for child in &diag.children {
        if child.level == "help" {
            let span_rep = child
                .spans
                .iter()
                .find_map(|s| s.suggested_replacement.as_deref().filter(|r| !r.is_empty()));
            return match span_rep {
                Some(rep) => Some(format!("{}: `{rep}`", child.message)),
                None => Some(child.message.clone()),
            };
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_work_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "marrow_compiler_test_{}_{}",
            tag,
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn parses_real_e0308_e0382_e0425_json_diagnostics() {
        let work = temp_work_dir("json_diags");
        let compiler = RustcWasmCompiler::new(&work).unwrap();

        // 1. E0308 (type mismatch) + E0425 (unresolved name)
        let bad_types = r#"
            pub fn broken(x: i32) -> i32 {
                let a: i32 = "not_an_int";
                let b = missing_ident;
                x + a + b
            }
        "#;
        let out1 =
            compiler.compile_with_haec_std("e308_e425", bad_types, CompileMode::StdPure, None);
        assert!(!out1.success);
        assert!(!out1.warnings_clean);
        let codes1: Vec<&str> = out1
            .diagnostics
            .iter()
            .filter_map(|d| d.code.as_deref())
            .collect();
        assert!(codes1.contains(&"E0308"), "expected E0308 in {codes1:?}");
        assert!(codes1.contains(&"E0425"), "expected E0425 in {codes1:?}");
        assert!(
            out1.diagnostics
                .iter()
                .all(|d| d.line.is_some() && d.col.is_some())
        );
        let summary1 = out1.compact_error_summary(300);
        assert!(summary1.contains("E0308"));
        assert!(summary1.contains("E0425"));
        assert!(summary1.chars().count() <= 300);

        // 2. E0382 (use of moved value) + suggestion extraction
        let bad_move = r#"
            pub fn moved(v: Vec<i32>) -> usize {
                let a = v;
                let b = v;
                a.len() + b.len()
            }
        "#;
        let out2 = compiler.compile_with_haec_std("e382", bad_move, CompileMode::StdPure, None);
        assert!(!out2.success);
        let e382 = out2
            .diagnostics
            .iter()
            .find(|d| d.code.as_deref() == Some("E0382"))
            .expect("expected E0382 diagnostic");
        assert!(e382.line.is_some());
        assert!(
            e382.suggestion.is_some(),
            "expected help suggestion on E0382: {e382:?}"
        );

        // 3. Two-level warning reporting: compiles with unused var -> warnings_clean = false; clean -> warnings_clean = true
        let with_warn = r#"
            #[no_mangle]
            pub extern "C" fn solve(a: i32) -> i32 {
                let unused_x = 42;
                a + 1
            }
        "#;
        let out_w =
            compiler.compile_with_haec_std("warn_case", with_warn, CompileMode::StdPure, None);
        assert!(
            out_w.success,
            "default mode should still compile with warnings: {}",
            out_w.stderr
        );
        assert!(!out_w.warnings_clean, "expected warnings_clean == false");
        assert!(out_w.diagnostics.iter().any(|d| d.level == "warning"));

        // Strict `-D warnings` rejects the same code
        let out_strict = compiler.compile_with_options(
            "warn_strict",
            with_warn,
            CompileMode::StdPure,
            None,
            true,
        );
        assert!(
            !out_strict.success,
            "deny_warnings should fail compilation on unused variable"
        );
        assert!(!out_strict.warnings_clean);

        // Verify deterministic cleanup: work dir must contain zero leftover temp files/dirs!
        let leftover: Vec<_> = std::fs::read_dir(&work).unwrap().collect();
        assert!(leftover.is_empty(), "temp artifacts leaked: {leftover:?}");
        let _ = std::fs::remove_dir_all(&work);
    }

    #[test]
    fn rayon_compile_batch_compiles_in_parallel_and_cleans_up() {
        let work = temp_work_dir("rayon_batch");
        let compiler = RustcWasmCompiler::new(&work).unwrap();

        let jobs: Vec<CompileJob> = (0..4)
            .map(|i| {
                let src = format!(
                    r#"#![no_std]
#[panic_handler]
fn _p(_: &core::panic::PanicInfo) -> ! {{ core::arch::wasm32::unreachable() }}
#[no_mangle]
pub extern "C" fn solve(a: i32, b: i32, c: i32, d: i32) -> i32 {{
    a.wrapping_add(b).wrapping_add(c).wrapping_add(d).wrapping_add({i})
}}"#
                );
                CompileJob::new(format!("batch_{i}"), src, CompileMode::NoStd)
            })
            .collect();

        let outputs = compiler.compile_batch(&jobs);
        assert_eq!(outputs.len(), 4);
        for (i, o) in outputs.iter().enumerate() {
            assert!(o.success, "job {i} failed: {}", o.stderr);
            assert!(
                o.warnings_clean,
                "job {i} had warnings: {:?}",
                o.diagnostics
            );
            assert!(!o.wasm_bytes.is_empty());
            assert_eq!(o.wasm_sha256.len(), 64);
        }
        assert_eq!(compiler.total_rustc_calls(), 4);
        assert_eq!(compiler.total_compile_ok(), 4);

        let leftover: Vec<_> = std::fs::read_dir(&work).unwrap().collect();
        assert!(
            leftover.is_empty(),
            "temp artifacts leaked after batch: {leftover:?}"
        );
        let _ = std::fs::remove_dir_all(&work);
    }
}
