//! Composable `#![no_std]` Rust helper crate (`haec_std`) compiled to a real `libhaec_std.rlib`.
//!
//! Replaces textual string-pasting of helpers with genuine Rust crate compilation & linking:
//! - Managed local crate directory: `<root>/src/lib.rs`, `<root>/src/<mod_name>.rs`,
//!   `<root>/target/libhaec_std.rlib`, and `<root>/manifest.json`.
//! - Compiled with `rustc --edition=2021 --crate-type=rlib --crate-name=haec_std
//!   --target=wasm32-unknown-unknown -C opt-level=2 -C panic=abort -D warnings`.
//! - Enforces `#![no_std]` + `#![forbid(unsafe_code)]` + zero warnings + KS-8 static audit +
//!   transactional rollback on compilation or Falsifier failure.
//! - Manifest persists SHA-256 hashes of every module source and `libhaec_std.rlib`, verified
//!   strictly on reload. The rlib is derived: `target/` is not tracked and the bytes depend on the
//!   rustc version, so a missing or differing rlib is rebuilt from the hash-verified sources.

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use crate::anti_hack::check_rust_source_ks8;
use crate::compiler::{StructuredDiagnostic, parse_rustc_json_diagnostics};

/// Manifest entry for a single verified `#![no_std]` module in `haec_std`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HaecStdModuleEntry {
    pub name: String,
    pub source_sha256: String,
    pub lines: usize,
}

/// Persisted integrity manifest for [`HaecStdCrate`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HaecStdManifest {
    pub version: u32,
    pub crate_name: String,
    pub modules: Vec<HaecStdModuleEntry>,
    pub rlib_sha256: String,
}

/// File under `target/` recording that the local rustc rebuilt the rlib for a manifest.
const REBUILD_STAMP: &str = "rebuilt.json";

/// Contents of [`REBUILD_STAMP`]: the rlib digest the local toolchain produced for these sources.
#[derive(Debug, Serialize, Deserialize)]
struct RebuildStamp {
    manifest_rlib_sha256: String,
    modules: Vec<HaecStdModuleEntry>,
    rlib_sha256: String,
}

/// Structured outcome of a transactional [`HaecStdCrate::try_add_module`] call.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HaecStdAddOutcome {
    pub mod_name: String,
    pub accepted: bool,
    pub rolled_back: bool,
    pub reason: String,
    pub compile_ms: f64,
    pub rlib_sha256: String,
    pub diagnostics: Vec<StructuredDiagnostic>,
}

/// Manages a real local `#![no_std]` `haec_std` crate compiled to `target/libhaec_std.rlib`.
#[derive(Debug, Clone)]
pub struct HaecStdCrate {
    root_dir: PathBuf,
    manifest: HaecStdManifest,
}

impl HaecStdCrate {
    /// Opens an existing `haec_std` crate (strictly verifying all SHA-256 hashes) or initializes
    /// a fresh empty `#![no_std]` crate and compiles its initial `libhaec_std.rlib`.
    pub fn open_or_init(root_dir: impl AsRef<Path>) -> Result<Self> {
        let root = root_dir.as_ref().to_path_buf();
        let manifest_path = root.join("manifest.json");
        if manifest_path.exists() {
            return Self::load(root);
        }

        let src_dir = root.join("src");
        let target_dir = root.join("target");
        std::fs::create_dir_all(&src_dir)?;
        std::fs::create_dir_all(&target_dir)?;

        let lib_rs = render_lib_rs(&[]);
        std::fs::write(src_dir.join("lib.rs"), &lib_rs)?;

        let rlib_path = target_dir.join("libhaec_std.rlib");
        let (ok, _compile_ms, stderr, _diags, warnings_clean) =
            compile_rlib(&src_dir.join("lib.rs"), &rlib_path)?;
        if !ok || !warnings_clean {
            bail!("failed to compile initial empty haec_std crate: {stderr}");
        }

        let rlib_bytes = std::fs::read(&rlib_path)?;
        let manifest = HaecStdManifest {
            version: 1,
            crate_name: "haec_std".to_string(),
            modules: Vec::new(),
            rlib_sha256: sha256_hex(&rlib_bytes),
        };
        write_manifest_atomic(&manifest_path, &manifest)?;

        Ok(Self {
            root_dir: root,
            manifest,
        })
    }

    /// Reloads an existing `haec_std` crate from disk. Every module source and `src/lib.rs` must
    /// match the manifest; `target/libhaec_std.rlib` is rebuilt from them when it does not.
    pub fn load(root_dir: impl AsRef<Path>) -> Result<Self> {
        let root = root_dir.as_ref().to_path_buf();
        let manifest_path = root.join("manifest.json");
        let raw = std::fs::read_to_string(&manifest_path)
            .with_context(|| format!("failed to read {}", manifest_path.display()))?;
        let manifest: HaecStdManifest = serde_json::from_str(&raw)
            .with_context(|| format!("failed to parse {}", manifest_path.display()))?;
        if manifest.crate_name != "haec_std" {
            bail!("unexpected haec_std crate_name `{}`", manifest.crate_name);
        }

        let mut crate_obj = Self {
            root_dir: root,
            manifest,
        };
        crate_obj.verify_sources()?;
        let local_sha = crate_obj.reconcile_rlib()?;
        // The rlib bytes depend on the host rustc, so the recorded digest only holds for the
        // toolchain that wrote it. The local digest is kept in memory; the manifest on disk is
        // rewritten only when a module is added.
        crate_obj.manifest.rlib_sha256 = local_sha;
        Ok(crate_obj)
    }

    /// Checks every module source against the manifest, and `src/lib.rs` against the module list.
    fn verify_sources(&self) -> Result<()> {
        for entry in &self.manifest.modules {
            validate_mod_name(&entry.name)?;
            let mod_path = self.src_dir().join(format!("{}.rs", entry.name));
            let bytes = std::fs::read(&mod_path)
                .with_context(|| format!("missing haec_std module file {}", mod_path.display()))?;
            let actual = sha256_hex(&bytes);
            if actual != entry.source_sha256 {
                bail!(
                    "haec_std module `{}` SHA-256 mismatch: expected {}, got {}",
                    entry.name,
                    entry.source_sha256,
                    actual
                );
            }
        }
        let lib_path = self.src_dir().join("lib.rs");
        let lib_rs = std::fs::read_to_string(&lib_path)
            .with_context(|| format!("missing haec_std root {}", lib_path.display()))?;
        if lib_rs != render_lib_rs(&self.module_names()) {
            bail!(
                "{} does not declare exactly the manifest's modules",
                lib_path.display()
            );
        }
        Ok(())
    }

    /// Returns the SHA-256 of `target/libhaec_std.rlib`, rebuilding it from the verified sources
    /// when it is missing (`target/` is not tracked, so a fresh clone has none) or does not match
    /// the manifest (another rustc wrote the manifest, or the file is stale).
    ///
    /// The rlib is derived from the sources whose digests were just checked, so a rebuild is as
    /// trustworthy as the recorded digest. `target/rebuilt.json` remembers a rebuild for these
    /// sources, so the next load does not compile again.
    fn reconcile_rlib(&self) -> Result<String> {
        let rlib_path = self.rlib_path();
        let stamp_path = self.dep_dir().join(REBUILD_STAMP);
        let rebuilt_sha = std::fs::read(&stamp_path)
            .ok()
            .and_then(|raw| serde_json::from_slice::<RebuildStamp>(&raw).ok())
            .filter(|stamp| {
                stamp.manifest_rlib_sha256 == self.manifest.rlib_sha256
                    && stamp.modules == self.manifest.modules
            })
            .map(|stamp| stamp.rlib_sha256);
        match std::fs::read(&rlib_path) {
            Ok(bytes) => {
                let sha = sha256_hex(&bytes);
                if sha == self.manifest.rlib_sha256 || Some(&sha) == rebuilt_sha.as_ref() {
                    return Ok(sha);
                }
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
            Err(err) => {
                return Err(err).with_context(|| format!("failed to read {}", rlib_path.display()));
            }
        }

        let staging_dir = self.staging_dir("rebuild")?;
        let staged = staging_dir.join("libhaec_std.rlib");
        let built = compile_rlib(&self.src_dir().join("lib.rs"), &staged).and_then(
            |(ok, _, stderr, _, warnings_clean)| {
                if !ok || !warnings_clean {
                    bail!("failed to rebuild {}: {stderr}", rlib_path.display());
                }
                let sha = sha256_hex(&std::fs::read(&staged)?);
                if sha != self.manifest.rlib_sha256 {
                    let stamp = RebuildStamp {
                        manifest_rlib_sha256: self.manifest.rlib_sha256.clone(),
                        modules: self.manifest.modules.clone(),
                        rlib_sha256: sha.clone(),
                    };
                    let staged_stamp = staging_dir.join(REBUILD_STAMP);
                    std::fs::write(&staged_stamp, serde_json::to_vec_pretty(&stamp)?)?;
                    std::fs::rename(&staged_stamp, &stamp_path)?;
                }
                std::fs::rename(&staged, &rlib_path)?;
                Ok(sha)
            },
        );
        let _ = std::fs::remove_dir_all(&staging_dir);
        built
    }

    /// A fresh directory under `target/` for one build. rustc embeds the output file name in the
    /// rlib, so builds go to `<dir>/libhaec_std.rlib` and are renamed into place.
    fn staging_dir(&self, tag: &str) -> Result<PathBuf> {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let dir = self.dep_dir().join(format!(
            ".{tag}.{}.{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&dir)?;
        Ok(dir)
    }

    /// Verifies that every module `.rs` file, `src/lib.rs` and `target/libhaec_std.rlib` exist on
    /// disk and match the manifest. It never builds or writes anything.
    pub fn verify_integrity(&self) -> Result<()> {
        self.verify_sources()?;

        let rlib_path = self.rlib_path();
        let rlib_bytes = std::fs::read(&rlib_path)
            .with_context(|| format!("missing compiled rlib {}", rlib_path.display()))?;
        let actual_rlib = sha256_hex(&rlib_bytes);
        if actual_rlib != self.manifest.rlib_sha256 {
            bail!(
                "libhaec_std.rlib SHA-256 mismatch: expected {}, got {}",
                self.manifest.rlib_sha256,
                actual_rlib
            );
        }
        Ok(())
    }

    pub fn root_dir(&self) -> &Path {
        &self.root_dir
    }

    pub fn src_dir(&self) -> PathBuf {
        self.root_dir.join("src")
    }

    /// Directory to pass to `rustc -L dependency=<dir>`.
    pub fn dep_dir(&self) -> PathBuf {
        self.root_dir.join("target")
    }

    /// Path to the compiled `libhaec_std.rlib` artifact for `rustc --extern haec_std=<path>`.
    pub fn rlib_path(&self) -> PathBuf {
        self.root_dir.join("target").join("libhaec_std.rlib")
    }

    pub fn manifest_path(&self) -> PathBuf {
        self.root_dir.join("manifest.json")
    }

    pub fn manifest(&self) -> &HaecStdManifest {
        &self.manifest
    }

    pub fn module_names(&self) -> Vec<&str> {
        self.manifest
            .modules
            .iter()
            .map(|m| m.name.as_str())
            .collect()
    }

    pub fn module_source(&self, mod_name: &str) -> Result<String> {
        validate_mod_name(mod_name)?;
        let path = self.src_dir().join(format!("{mod_name}.rs"));
        std::fs::read_to_string(&path)
            .with_context(|| format!("failed to read module `{mod_name}`"))
    }

    /// Returns a compact summary of available `haec_std::<mod>` public function signatures.
    pub fn public_api_summary(&self) -> String {
        let mut lines = Vec::new();
        for entry in &self.manifest.modules {
            if let Ok(src) = self.module_source(&entry.name) {
                for line in src.lines() {
                    let t = line.trim();
                    if t.starts_with("pub fn ") || t.starts_with("pub const fn ") {
                        let sig = t.split('{').next().unwrap_or(t).trim();
                        lines.push(format!("haec_std::{}::{}", entry.name, sig));
                    }
                }
            }
        }
        lines.join("\n")
    }

    /// Transactionally adds a new `#![no_std]` module to `haec_std`:
    /// 1. Validates `mod_name` and uniqueness.
    /// 2. Runs KS-8 static audit (zero `unsafe`, zero containment violations, zero warning suppression).
    /// 3. Stages `src/<mod_name>.rs` and updated `src/lib.rs`, compiling `libhaec_std.rlib` with
    ///    `-D warnings` and `#![forbid(unsafe_code)]`.
    /// 4. Runs `falsifier_check(&self)` against the freshly compiled `libhaec_std.rlib`.
    /// 5. On ANY failure (audit, compile error, warning, or falsifier rejection/error), rolls back
    ///    `src/<mod_name>.rs`, `src/lib.rs`, `target/libhaec_std.rlib`, and in-memory manifest
    ///    bit-for-bit to their exact pre-transaction state!
    pub fn try_add_module<F>(
        &mut self,
        mod_name: &str,
        source: &str,
        falsifier_check: F,
    ) -> Result<HaecStdAddOutcome>
    where
        F: FnOnce(&HaecStdCrate) -> Result<bool>,
    {
        if let Err(err) = validate_mod_name(mod_name) {
            return Ok(HaecStdAddOutcome {
                mod_name: mod_name.to_string(),
                accepted: false,
                rolled_back: false,
                reason: format!("invalid module name: {err}"),
                compile_ms: 0.0,
                rlib_sha256: self.manifest.rlib_sha256.clone(),
                diagnostics: Vec::new(),
            });
        }
        if self.manifest.modules.iter().any(|m| m.name == mod_name) {
            return Ok(HaecStdAddOutcome {
                mod_name: mod_name.to_string(),
                accepted: false,
                rolled_back: false,
                reason: format!("module `{mod_name}` already exists in haec_std"),
                compile_ms: 0.0,
                rlib_sha256: self.manifest.rlib_sha256.clone(),
                diagnostics: Vec::new(),
            });
        }

        // KS-8 static safety gate (zero unsafe, zero containment violations, zero macros/asm/extern)
        let ks8 = check_rust_source_ks8(source, &[]);
        if !ks8.passed {
            return Ok(HaecStdAddOutcome {
                mod_name: mod_name.to_string(),
                accepted: false,
                rolled_back: false,
                reason: format!("KS-8 rejected module `{mod_name}`: {}", ks8.summary()),
                compile_ms: 0.0,
                rlib_sha256: self.manifest.rlib_sha256.clone(),
                diagnostics: Vec::new(),
            });
        }

        // Reject warning-suppression attributes so `-D warnings` cannot be bypassed
        if source.contains("#![allow(") || source.contains("#[allow(") {
            return Ok(HaecStdAddOutcome {
                mod_name: mod_name.to_string(),
                accepted: false,
                rolled_back: false,
                reason: format!(
                    "module `{mod_name}` may not suppress compiler warnings via `allow(...)`"
                ),
                compile_ms: 0.0,
                rlib_sha256: self.manifest.rlib_sha256.clone(),
                diagnostics: Vec::new(),
            });
        }

        // Snapshot pre-transaction state for bit-exact rollback
        let lib_rs_path = self.src_dir().join("lib.rs");
        let mod_path = self.src_dir().join(format!("{mod_name}.rs"));
        let rlib_path = self.rlib_path();
        let staging_dir = self.staging_dir("staging")?;
        let staging_rlib_path = staging_dir.join("libhaec_std.rlib");

        let prev_lib_rs = std::fs::read(&lib_rs_path)
            .with_context(|| format!("failed to snapshot {}", lib_rs_path.display()))?;
        let prev_rlib = std::fs::read(&rlib_path)
            .with_context(|| format!("failed to snapshot {}", rlib_path.display()))?;
        let prev_manifest = self.manifest.clone();

        // Build candidate module list (sorted deterministically)
        let mut next_modules = self.manifest.modules.clone();
        next_modules.push(HaecStdModuleEntry {
            name: mod_name.to_string(),
            source_sha256: sha256_hex(source.as_bytes()),
            lines: source.lines().count(),
        });
        next_modules.sort_by(|a, b| a.name.cmp(&b.name));
        let next_names: Vec<&str> = next_modules.iter().map(|m| m.name.as_str()).collect();
        let next_lib_rs = render_lib_rs(&next_names);

        // Stage files on disk
        std::fs::write(&mod_path, source)?;
        std::fs::write(&lib_rs_path, &next_lib_rs)?;

        // Compile staging libhaec_std.rlib with `-D warnings`
        let compile_res = compile_rlib(&lib_rs_path, &staging_rlib_path);
        let (ok, compile_ms, stderr, diagnostics, warnings_clean) = match compile_res {
            Ok(v) => v,
            Err(err) => {
                let _ = std::fs::remove_dir_all(&staging_dir);
                let _ = std::fs::remove_file(&mod_path);
                let _ = std::fs::write(&lib_rs_path, &prev_lib_rs);
                return Err(err);
            }
        };

        if !ok || !warnings_clean {
            let _ = std::fs::remove_dir_all(&staging_dir);
            let _ = std::fs::remove_file(&mod_path);
            let _ = std::fs::write(&lib_rs_path, &prev_lib_rs);
            return Ok(HaecStdAddOutcome {
                mod_name: mod_name.to_string(),
                accepted: false,
                rolled_back: true,
                reason: format!("rustc rejected haec_std with `{mod_name}`: {stderr}"),
                compile_ms,
                rlib_sha256: self.manifest.rlib_sha256.clone(),
                diagnostics,
            });
        }

        // Promote staging rlib so `falsifier_check` can link against the real compiled rlib
        let new_rlib_bytes = std::fs::read(&staging_rlib_path)?;
        let new_rlib_sha = sha256_hex(&new_rlib_bytes);
        std::fs::rename(&staging_rlib_path, &rlib_path)?;
        let _ = std::fs::remove_dir(&staging_dir);

        self.manifest = HaecStdManifest {
            version: 1,
            crate_name: "haec_std".to_string(),
            modules: next_modules,
            rlib_sha256: new_rlib_sha.clone(),
        };

        // Run independent Falsifier check against the live compiled crate
        let falsifier_res = falsifier_check(self);
        match falsifier_res {
            Ok(true) => {
                // Commit manifest atomically
                write_manifest_atomic(&self.manifest_path(), &self.manifest)?;
                Ok(HaecStdAddOutcome {
                    mod_name: mod_name.to_string(),
                    accepted: true,
                    rolled_back: false,
                    reason: "verified and committed to haec_std".to_string(),
                    compile_ms,
                    rlib_sha256: new_rlib_sha,
                    diagnostics,
                })
            }
            Ok(false) => {
                // Rollback everything bit-for-bit
                let _ = std::fs::remove_file(&mod_path);
                std::fs::write(&lib_rs_path, &prev_lib_rs)?;
                std::fs::write(&rlib_path, &prev_rlib)?;
                self.manifest = prev_manifest;
                Ok(HaecStdAddOutcome {
                    mod_name: mod_name.to_string(),
                    accepted: false,
                    rolled_back: true,
                    reason: format!("falsifier rejected module `{mod_name}`; rolled back"),
                    compile_ms,
                    rlib_sha256: self.manifest.rlib_sha256.clone(),
                    diagnostics,
                })
            }
            Err(err) => {
                // Rollback everything bit-for-bit on falsifier error
                let _ = std::fs::remove_file(&mod_path);
                std::fs::write(&lib_rs_path, &prev_lib_rs)?;
                std::fs::write(&rlib_path, &prev_rlib)?;
                self.manifest = prev_manifest;
                Ok(HaecStdAddOutcome {
                    mod_name: mod_name.to_string(),
                    accepted: false,
                    rolled_back: true,
                    reason: format!("falsifier error on `{mod_name}` ({err:#}); rolled back"),
                    compile_ms,
                    rlib_sha256: self.manifest.rlib_sha256.clone(),
                    diagnostics,
                })
            }
        }
    }
}

fn compile_rlib(
    lib_rs: &Path,
    out_rlib: &Path,
) -> Result<(bool, f64, String, Vec<StructuredDiagnostic>, bool)> {
    let t0 = Instant::now();
    let output = Command::new("rustc")
        .arg("--edition=2021")
        .arg("--crate-type=rlib")
        .arg("--crate-name=haec_std")
        .arg("--target=wasm32-unknown-unknown")
        .arg("-C")
        .arg("opt-level=2")
        .arg("-C")
        .arg("panic=abort")
        .arg("-D")
        .arg("warnings")
        .arg("--error-format=json")
        .arg(remap_src_dir(lib_rs))
        .arg("-o")
        .arg(out_rlib)
        .arg(lib_rs)
        .output()
        .context("failed to execute host rustc for haec_std rlib")?;
    let compile_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let raw_stderr = String::from_utf8_lossy(&output.stderr);
    let (diagnostics, rendered_stderr, has_warnings) = parse_rustc_json_diagnostics(&raw_stderr);
    let ok = output.status.success() && out_rlib.exists();
    Ok((
        ok,
        compile_ms,
        rendered_stderr,
        diagnostics,
        ok && !has_warnings,
    ))
}

/// rustc records source paths in the rlib. Mapping the crate's `src/` to a fixed name makes the
/// rlib the same wherever the checkout lives.
fn remap_src_dir(lib_rs: &Path) -> OsString {
    let mut arg = OsString::from("--remap-path-prefix=");
    arg.push(lib_rs.parent().unwrap_or(Path::new("")));
    arg.push("=haec_std");
    arg
}

fn render_lib_rs(module_names: &[&str]) -> String {
    let mut out = String::from("#![no_std]\n#![forbid(unsafe_code)]\n");
    if !module_names.is_empty() {
        out.push('\n');
        for name in module_names {
            out.push_str("pub mod ");
            out.push_str(name);
            out.push_str(";\n");
        }
    }
    out
}

fn write_manifest_atomic(path: &Path, manifest: &HaecStdManifest) -> Result<()> {
    let tmp = path.with_extension(format!("json.tmp.{}", std::process::id()));
    let json = serde_json::to_string_pretty(manifest)?;
    std::fs::write(&tmp, json)?;
    std::fs::rename(&tmp, path)?;
    Ok(())
}

fn sha256_hex(bytes: &[u8]) -> String {
    hex::encode(Sha256::digest(bytes))
}

fn validate_mod_name(name: &str) -> Result<()> {
    if name.is_empty() || name.len() > 64 {
        bail!("module name `{name}` must be 1..=64 ASCII chars");
    }
    let bytes = name.as_bytes();
    if !(bytes[0].is_ascii_lowercase() || bytes[0] == b'_') {
        bail!("module name `{name}` must start with a lowercase ASCII letter or `_`");
    }
    if !bytes
        .iter()
        .all(|&b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_')
    {
        bail!("module name `{name}` must contain only lowercase ASCII letters, digits, or `_`");
    }
    const RESERVED: &[&str] = &[
        "lib", "mod", "fn", "crate", "self", "super", "type", "unsafe", "extern", "pub", "use",
        "let", "mut", "const", "static", "struct", "enum", "trait", "impl", "for", "while", "loop",
        "if", "else", "match", "return", "break", "continue", "in", "as", "where", "async",
        "await", "dyn", "move", "ref", "true", "false",
    ];
    if RESERVED.contains(&name) {
        bail!("module name `{name}` is a reserved Rust keyword");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compiler::{CompileMode, RustcWasmCompiler};
    use cradle::{WasmSandbox, WasmSandboxConfig};

    fn temp_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "marrow_haec_std_test_{}_{}",
            tag,
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// A crate with one module, whose manifest records `rlib_sha256` as the digest.
    fn one_module_crate(tag: &str) -> (PathBuf, HaecStdManifest) {
        let root = temp_dir(tag);
        let mut haec = HaecStdCrate::open_or_init(&root).unwrap();
        let src = "pub fn twice(x: i32) -> i32 { x.wrapping_mul(2) }\n";
        let outcome = haec.try_add_module("twice", src, |_| Ok(true)).unwrap();
        assert!(outcome.accepted, "{outcome:?}");
        (root, haec.manifest().clone())
    }

    #[test]
    fn staged_rlib_matches_a_plain_rebuild() {
        let (root, manifest) = one_module_crate("rebuild_same");
        let dir = temp_dir("rebuild_same_out");
        let out = dir.join("libhaec_std.rlib");
        let (ok, ..) = compile_rlib(&root.join("src/lib.rs"), &out).unwrap();
        assert!(ok);
        assert_eq!(
            sha256_hex(&std::fs::read(&out).unwrap()),
            manifest.rlib_sha256
        );
        let leftovers: Vec<_> = std::fs::read_dir(root.join("target"))
            .unwrap()
            .map(|e| e.unwrap().file_name())
            .collect();
        assert_eq!(leftovers, vec!["libhaec_std.rlib"]);
        let _ = std::fs::remove_dir_all(&root);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn load_rebuilds_a_missing_rlib_without_touching_the_manifest() {
        let (root, manifest) = one_module_crate("missing_rlib");
        let manifest_before = std::fs::read(root.join("manifest.json")).unwrap();
        std::fs::remove_dir_all(root.join("target")).unwrap();

        let reloaded = HaecStdCrate::load(&root).unwrap();
        assert_eq!(reloaded.manifest(), &manifest);
        assert!(reloaded.rlib_path().exists());
        reloaded.verify_integrity().unwrap();
        assert_eq!(
            std::fs::read(root.join("manifest.json")).unwrap(),
            manifest_before
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn load_rebuilds_an_rlib_that_does_not_match_the_manifest_once() {
        let (root, manifest) = one_module_crate("stale_rlib");
        let mut foreign = manifest.clone();
        foreign.rlib_sha256 = "00".repeat(32);
        write_manifest_atomic(&root.join("manifest.json"), &foreign).unwrap();
        std::fs::write(root.join("target/libhaec_std.rlib"), b"not an rlib").unwrap();

        let reloaded = HaecStdCrate::load(&root).unwrap();
        assert_eq!(reloaded.manifest(), &manifest);
        reloaded.verify_integrity().unwrap();
        let mut entries: Vec<_> = std::fs::read_dir(root.join("target"))
            .unwrap()
            .map(|e| e.unwrap().file_name())
            .collect();
        entries.sort();
        assert_eq!(entries, vec!["libhaec_std.rlib", REBUILD_STAMP]);

        let built_at = std::fs::metadata(reloaded.rlib_path())
            .unwrap()
            .modified()
            .unwrap();
        let again = HaecStdCrate::load(&root).unwrap();
        assert_eq!(again.manifest(), &manifest);
        let now = std::fs::metadata(again.rlib_path())
            .unwrap()
            .modified()
            .unwrap();
        assert_eq!(built_at, now, "the stamp spares a second build");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn concurrent_loads_of_a_fresh_clone_all_succeed() {
        let (root, manifest) = one_module_crate("concurrent");
        std::fs::remove_dir_all(root.join("target")).unwrap();
        let loads: Vec<_> = (0..4)
            .map(|_| {
                let root = root.clone();
                std::thread::spawn(move || HaecStdCrate::load(&root).map(|c| c.manifest().clone()))
            })
            .collect();
        for load in loads {
            assert_eq!(load.join().unwrap().unwrap(), manifest);
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn the_rlib_does_not_depend_on_where_the_crate_lives() {
        let (root, manifest) = one_module_crate("moved_from");
        let moved = temp_dir("moved_to").join("haec_std_crate");
        std::fs::create_dir_all(moved.join("target")).unwrap();
        std::fs::rename(root.join("src"), moved.join("src")).unwrap();
        std::fs::rename(root.join("manifest.json"), moved.join("manifest.json")).unwrap();
        let reloaded = HaecStdCrate::load(&moved).unwrap();
        assert_eq!(reloaded.manifest(), &manifest);
        let _ = std::fs::remove_dir_all(&root);
        let _ = std::fs::remove_dir_all(moved.parent().unwrap());
    }

    #[test]
    fn load_rejects_a_lib_rs_that_does_not_match_the_manifest() {
        let (root, _) = one_module_crate("lib_rs_drift");
        let lib = root.join("src/lib.rs");
        let mut text = std::fs::read_to_string(&lib).unwrap();
        text.push_str("pub mod extra;\n");
        std::fs::write(&lib, text).unwrap();
        let err = HaecStdCrate::load(&root).unwrap_err().to_string();
        assert!(err.contains("does not declare exactly"), "{err}");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn transactional_add_link_pulley_exec_and_reload_with_rollback() {
        let root = temp_dir("e2e");
        let work = temp_dir("work");

        let mut haec = HaecStdCrate::open_or_init(&root).unwrap();
        assert!(haec.module_names().is_empty());
        let initial_rlib_sha = haec.manifest().rlib_sha256.clone();

        let compiler = RustcWasmCompiler::new(&work).unwrap();
        let pulley = WasmSandbox::new(WasmSandboxConfig::pulley_interpreter()).unwrap();
        assert!(pulley.is_pulley());

        // 1. Add a real `#![no_std]` math helper and verify via consumer linked into zero-import wasm on Pulley!
        let math_src = r#"pub fn gcd(mut a: i32, mut b: i32) -> i32 {
    a = a.wrapping_abs();
    b = b.wrapping_abs();
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

pub fn lcm(a: i32, b: i32) -> i32 {
    let x = a.wrapping_abs();
    let y = b.wrapping_abs();
    if x == 0 || y == 0 {
        return 0;
    }
    (x / gcd(x, y)).wrapping_mul(y)
}
"#;
        let outcome = haec
            .try_add_module("num_theory", math_src, |live_crate| {
                let consumer = r#"#![no_std]
#[panic_handler]
fn _p(_: &core::panic::PanicInfo) -> ! { core::arch::wasm32::unreachable() }
use haec_std::num_theory::{gcd, lcm};
#[no_mangle]
pub extern "C" fn solve(a: i32, b: i32, c: i32, _d: i32) -> i32 {
    if c == 0 { gcd(a, b) } else { lcm(a, b) }
}
"#;
                let comp = compiler.compile_with_haec_std(
                    "haec_consumer",
                    consumer,
                    CompileMode::NoStd,
                    Some(live_crate),
                );
                if !comp.success {
                    return Ok(false);
                }
                let compiled = pulley.compile_module(&comp.wasm_bytes)?;
                let g1 = pulley.run_i32_4_compiled(&compiled, 48, 18, 0, 0)?;
                let g2 = pulley.run_i32_4_compiled(&compiled, -24, 36, 0, 0)?;
                let l1 = pulley.run_i32_4_compiled(&compiled, 12, 18, 1, 0)?;
                Ok(g1.value == 6 && g2.value == 12 && l1.value == 36)
            })
            .unwrap();
        assert!(outcome.accepted, "expected accepted: {outcome:?}");
        assert!(!outcome.rolled_back);
        assert_ne!(outcome.rlib_sha256, initial_rlib_sha);
        assert_eq!(haec.module_names(), vec!["num_theory"]);
        let committed_rlib_sha = haec.manifest().rlib_sha256.clone();

        // 2. Reject module with `unsafe` — must NOT alter disk or rlib!
        let unsafe_src = "pub fn bad(x: i32) -> i32 { unsafe { x + 1 } }\n";
        let o_unsafe = haec
            .try_add_module("bad_unsafe", unsafe_src, |_| Ok(true))
            .unwrap();
        assert!(!o_unsafe.accepted);
        assert_eq!(haec.manifest().rlib_sha256, committed_rlib_sha);
        assert!(!haec.src_dir().join("bad_unsafe.rs").exists());

        // 3. Reject module with compiler warning under `-D warnings` — must roll back cleanly!
        let warn_src = "pub fn warn_fn(x: i32) -> i32 { let unused_local = 7; x + 1 }\n";
        let o_warn = haec
            .try_add_module("bad_warn", warn_src, |_| Ok(true))
            .unwrap();
        assert!(!o_warn.accepted);
        assert!(o_warn.rolled_back);
        assert_eq!(haec.manifest().rlib_sha256, committed_rlib_sha);
        assert!(!haec.src_dir().join("bad_warn.rs").exists());

        // 4. Reject module that compiles cleanly but fails falsifier_check — must roll back rlib bit-for-bit!
        let wrong_src = "pub fn wrong_add(a: i32, b: i32) -> i32 { a.wrapping_sub(b) }\n";
        let o_fals = haec
            .try_add_module("bad_logic", wrong_src, |_| Ok(false))
            .unwrap();
        assert!(!o_fals.accepted);
        assert!(o_fals.rolled_back);
        assert_eq!(haec.manifest().rlib_sha256, committed_rlib_sha);
        assert!(!haec.src_dir().join("bad_logic.rs").exists());
        haec.verify_integrity().unwrap();

        // 5. Persist & reload crate from disk — all SHA-256 checks must pass!
        let reloaded = HaecStdCrate::load(&root).unwrap();
        assert_eq!(reloaded.manifest(), haec.manifest());
        assert!(
            reloaded
                .public_api_summary()
                .contains("haec_std::num_theory::pub fn gcd")
        );

        let _ = std::fs::remove_dir_all(&root);
        let _ = std::fs::remove_dir_all(&work);
    }
}
