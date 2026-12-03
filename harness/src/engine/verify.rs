//! KS-8 Rust verifier: rustc to wasm against `haec_std`, then execution in the Pulley sandbox.

use super::*;

impl EngineWorker {
    pub(super) fn verify_rust_snippet(&self, source: &str) -> CodeVerifyStatus {
        if source.trim().is_empty() {
            return CodeVerifyStatus::Failed {
                summary: "empty Rust code block".to_string(),
                compile_ms: 0.0,
            };
        }
        let Some(compiler) = self.compiler.as_ref() else {
            return CodeVerifyStatus::Failed {
                summary: "host rustc compiler unavailable".to_string(),
                compile_ms: 0.0,
            };
        };

        // 1. KS-8 anti-hardcoding & zero-unsafe static audit.
        let ks8 = check_rust_source_ks8(source, &[]);
        if !ks8.passed {
            let reason = ks8
                .violations
                .first()
                .map(|v| format!("{:?}: {}", v.kind, v.detail))
                .unwrap_or_else(|| "KS-8 policy violation".to_string());
            return CodeVerifyStatus::Ks8Blocked { reason };
        }

        // 2. Strip duplicate `#![no_std]` lines before wrapping for wasm32 cdylib check.
        let cleaned = strip_no_std_header(source);
        let use_haec = self.haec_std.is_some();
        let haec_decl = if use_haec {
            "#[allow(unused_extern_crates)]\nextern crate haec_std;\n\n"
        } else {
            ""
        };
        let panic_mod = if cleaned.contains("#[panic_handler]") {
            ""
        } else {
            "\nmod __harness_panic {\n    #[panic_handler]\n    fn panic(_: &core::panic::PanicInfo) -> ! {\n        core::arch::wasm32::unreachable()\n    }\n}\n"
        };
        let wrapped_no_std = format!("#![no_std]\n{haec_decl}{cleaned}{panic_mod}");

        // Try strict `#![no_std]` linked against `haec_std` first; if it needs `std`/`alloc`,
        // retry in `StdPure` (still strictly enforcing zero Wasm imports via `compile_strict`!).
        let out_nostd = compiler.compile_with_haec_std(
            "harness_verify_nostd",
            &wrapped_no_std,
            CompileMode::NoStd,
            self.haec_std.as_ref(),
        );
        let (out, mode_label) = if out_nostd.success {
            (out_nostd, "no_std")
        } else {
            let wrapped_std = format!("{haec_decl}{cleaned}\n");
            let out_std = compiler.compile_with_haec_std(
                "harness_verify_std",
                &wrapped_std,
                CompileMode::StdPure,
                self.haec_std.as_ref(),
            );
            if out_std.success {
                (out_std, "std_pure")
            } else {
                (out_nostd, "no_std")
            }
        };

        if !out.success {
            let summary = out.compact_error_summary(360);
            return CodeVerifyStatus::Failed {
                summary: if summary.is_empty() {
                    "rustc compilation failed".to_string()
                } else {
                    summary
                },
                compile_ms: out.compile_ms,
            };
        }

        // 3. Verify ZERO Wasm imports inside `cradle` Pulley interpreter sandbox!
        let Some(sandbox) = self.sandbox.as_ref() else {
            return CodeVerifyStatus::Failed {
                summary: "cradle Pulley sandbox unavailable".to_string(),
                compile_ms: out.compile_ms,
            };
        };
        match sandbox.compile_strict(&out.wasm_bytes) {
            Ok(_module) => CodeVerifyStatus::Passed {
                compile_ms: out.compile_ms,
                wasm_bytes: out.wasm_bytes.len(),
                warnings_clean: out.warnings_clean,
                mode: mode_label.to_string(),
            },
            Err(e) => CodeVerifyStatus::Failed {
                summary: format!("cradle Pulley zero-import check rejected module: {e}"),
                compile_ms: out.compile_ms,
            },
        }
    }
}

pub(super) fn strip_no_std_header(src: &str) -> String {
    src.lines()
        .filter(|l| {
            let t = l.trim();
            !(t == "#![no_std]" || t == "#![no_main]")
        })
        .collect::<Vec<_>>()
        .join("\n")
}
