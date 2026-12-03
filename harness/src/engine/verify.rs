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
        let wrap_no_std = |body: &str| format!("#![no_std]\n{haec_decl}{body}{panic_mod}");
        let wrap_std = |body: &str| format!("{haec_decl}{body}\n");

        // Try strict `#![no_std]` linked against `haec_std` first; if it needs `std`/`alloc`,
        // retry in `StdPure` (still strictly enforcing zero Wasm imports via `compile_strict`!).
        let out_nostd = compiler.compile_with_haec_std(
            "harness_verify_nostd",
            &wrap_no_std(&cleaned),
            CompileMode::NoStd,
            self.haec_std.as_ref(),
        );
        let (out, mode) = if out_nostd.success {
            (out_nostd, CompileMode::NoStd)
        } else {
            let out_std = compiler.compile_with_haec_std(
                "harness_verify_std",
                &wrap_std(&cleaned),
                CompileMode::StdPure,
                self.haec_std.as_ref(),
            );
            if out_std.success {
                (out_std, CompileMode::StdPure)
            } else {
                (out_nostd, CompileMode::NoStd)
            }
        };
        let mode_label = match mode {
            CompileMode::NoStd => "no_std",
            CompileMode::StdPure => "std_pure",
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
        if let Err(e) = sandbox.compile_strict(&out.wasm_bytes) {
            return CodeVerifyStatus::Failed {
                summary: format!("cradle Pulley zero-import check rejected module: {e}"),
                compile_ms: out.compile_ms,
            };
        }

        // 4. Run the snippet's own `#[test]`s and `self_test()` under the sandbox's fuel and
        //    epoch limits, in the mode the snippet itself compiled in.
        let mut compile_ms = out.compile_ms;
        let mut tests_passed = 0;
        if let Some(inst) = selftest::instrument(&cleaned) {
            let body = match mode {
                CompileMode::NoStd => wrap_no_std(&inst.source),
                CompileMode::StdPure => wrap_std(&inst.source),
            };
            let tout = compiler.compile_with_haec_std(
                "harness_verify_tests",
                &body,
                mode,
                self.haec_std.as_ref(),
            );
            compile_ms += tout.compile_ms;
            if !tout.success {
                return CodeVerifyStatus::Failed {
                    summary: format!("tests do not compile: {}", tout.compact_error_summary(320)),
                    compile_ms,
                };
            }
            let module = match sandbox.compile_module(&tout.wasm_bytes) {
                Ok(m) => m,
                Err(e) => {
                    return CodeVerifyStatus::Failed {
                        summary: format!("cradle rejected the test module: {e}"),
                        compile_ms,
                    };
                }
            };
            for check in &inst.checks {
                let res = sandbox.run_i32_nullary_compiled(&module, &check.export);
                if let Some(why) = check_failure(check, res) {
                    return CodeVerifyStatus::Failed {
                        summary: format!("test `{}` {why}", check.label),
                        compile_ms,
                    };
                }
                tests_passed += 1;
            }
        }

        CodeVerifyStatus::Passed {
            compile_ms,
            wasm_bytes: out.wasm_bytes.len(),
            warnings_clean: out.warnings_clean,
            mode: mode_label.to_string(),
            tests_passed,
        }
    }
}

/// One verification pass over the Rust blocks an answer emitted since the previous pass.
#[derive(Debug, Default)]
pub(super) struct VerifyRound {
    pub statuses: Vec<(usize, CodeVerifyStatus)>,
    /// Source and diagnostic of the last block that did not pass.
    pub failure: Option<(String, String)>,
    /// Sources that verified, with whether they were warning-free.
    pub passed: Vec<(String, bool)>,
    pub cancelled: bool,
    /// First code index the next round should look at.
    pub next_idx: usize,
}

impl VerifyRound {
    /// Whether the answer's latest block verified, which ends the repair loop.
    pub fn latest_passed(&self) -> bool {
        self.statuses
            .last()
            .is_some_and(|(_, st)| matches!(st, CodeVerifyStatus::Passed { .. }))
    }

    /// The diagnostic to hand back as `<err>` when another repair hop is allowed.
    pub fn repair_diag(&self, hop: usize, max_hops: usize) -> Option<&str> {
        if self.cancelled || hop >= max_hops || self.latest_passed() {
            return None;
        }
        self.failure.as_ref().map(|(_, diag)| diag.trim())
    }
}

impl EngineWorker {
    /// Verifies the Rust blocks of `raw_text` whose code index is at least `from_idx`, streaming a
    /// `Checking` then a final status per block. Returns `None` when there is no new block.
    pub(super) fn verify_new_blocks(
        &self,
        session_id: u64,
        msg_id: u64,
        raw_text: &str,
        from_idx: usize,
    ) -> Option<VerifyRound> {
        let blocks: Vec<_> = extract_code_blocks(raw_text)
            .into_iter()
            .filter(|(idx, _)| *idx >= from_idx)
            .collect();
        let last_idx = blocks.last()?.0;
        self.emit(EngineEvent::PhaseChanged(EnginePhase::Verifying));
        let rustc_calls = || {
            self.compiler
                .as_ref()
                .map_or(0, RustcWasmCompiler::total_rustc_calls)
        };
        let mut round = VerifyRound {
            next_idx: last_idx + 1,
            ..VerifyRound::default()
        };
        for (code_idx, src) in blocks {
            if self.cancel.load(Ordering::SeqCst) {
                round.cancelled = true;
                break;
            }
            self.emit(EngineEvent::CodeVerified {
                session_id,
                msg_id,
                code_idx,
                status: CodeVerifyStatus::Checking,
                rustc_calls: rustc_calls(),
            });
            let status = self.verify_rust_snippet(&src);
            self.emit(EngineEvent::CodeVerified {
                session_id,
                msg_id,
                code_idx,
                status: status.clone(),
                rustc_calls: rustc_calls(),
            });
            match &status {
                CodeVerifyStatus::Ks8Blocked { reason: diag }
                | CodeVerifyStatus::Failed { summary: diag, .. } => {
                    round.failure = Some((src, diag.clone()));
                }
                CodeVerifyStatus::Passed { warnings_clean, .. } => {
                    round.passed.push((src, *warnings_clean));
                }
                CodeVerifyStatus::Idle | CodeVerifyStatus::Checking => {}
            }
            round.statuses.push((code_idx, status));
        }
        Some(round)
    }
}

/// Why a check failed, or `None` if it behaved as declared.
fn check_failure(
    check: &selftest::Check,
    res: Result<cradle::WasmRunOutcome<i32>, WasmSandboxError>,
) -> Option<String> {
    match res {
        Ok(out) if check.expect_panic => {
            Some(format!("should have panicked but returned {}", out.value))
        }
        Ok(out) if out.value != 0 => Some("returned a failure".to_string()),
        Ok(_) => None,
        Err(WasmSandboxError::Trap { .. }) if check.expect_panic => None,
        Err(WasmSandboxError::Trap { .. }) => Some("panicked".to_string()),
        Err(
            e @ (WasmSandboxError::OutOfFuel { .. }
            | WasmSandboxError::EpochInterrupted { .. }
            | WasmSandboxError::WallClockExceeded { .. }),
        ) => Some(format!("exceeded the sandbox budget ({e})")),
        Err(e) => Some(format!("could not run: {e}")),
    }
}

/// Ensures any truncated/unclosed ```` ``` ```` fence or `<code>` tag is cleanly closed before
/// appending an `<err>...</err>` diagnostic and an autonomous repair turn.
pub(super) fn close_unclosed_code_blocks(raw: &mut String) {
    let has_open_code_tag = match (raw.rfind("<code>"), raw.rfind("</code>")) {
        (Some(o), Some(c)) => o > c,
        (Some(_), None) => true,
        _ => false,
    };
    // The fence sits inside the tag, so it closes first.
    if raw.matches("```").count() % 2 == 1 {
        if !raw.ends_with('\n') {
            raw.push('\n');
        }
        raw.push_str("```");
    }
    if has_open_code_tag {
        if !raw.ends_with('\n') {
            raw.push('\n');
        }
        raw.push_str("</code>");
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
