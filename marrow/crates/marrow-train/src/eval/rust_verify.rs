//! Wasm wrapping and hidden-case verification of frozen Rust OOD candidates.

use cradle::{CompiledWasmModule, WasmSandbox};
use marrow_eval::{FrozenRustTaskSpec, RustEvalAbi, RustEvalFamily};
use marrow_systemizer::{
    AbiHarness, CompileJob, CompileMode, HaecStdCrate, RustcWasmCompiler, check_rust_source_ks8,
    wrap_unconstrained_solution,
};

use crate::FrozenRustCandidateCheck;

/// Converts [`RustEvalAbi`] into [`marrow_systemizer::AbiHarness`].
pub fn rust_eval_abi_to_harness(abi: RustEvalAbi) -> AbiHarness {
    match abi {
        RustEvalAbi::Scalar4NoStd => AbiHarness::Scalar4NoStd,
        RustEvalAbi::SliceI32NoStd => AbiHarness::SliceI32NoStd,
        RustEvalAbi::Utf8StdPure => AbiHarness::Utf8StdPure,
        RustEvalAbi::BytesStdPure => AbiHarness::BytesStdPure,
        RustEvalAbi::SliceI32StdPure => AbiHarness::SliceI32StdPure,
    }
}

/// Converts [`RustEvalAbi`] into [`CompileMode`] (`NoStd` vs `StdPure`).
pub fn rust_eval_abi_to_compile_mode(abi: RustEvalAbi) -> CompileMode {
    rust_eval_abi_to_harness(abi).compile_mode()
}

/// Wraps an unconstrained Rust candidate for a [`FrozenRustTaskSpec`], supporting BOTH standard
/// `solve`/`solve_slice`/`solve_str`/`solve_bytes` ABIs AND Family 11 (`PropertyTestAuthoring`)
/// `pub fn check_invariant(xs: &[i32]) -> i32`!
pub fn wrap_frozen_rust_candidate(
    user_fn_src: &str,
    task: &FrozenRustTaskSpec,
    use_haec_std: bool,
) -> String {
    if task.family == RustEvalFamily::PropertyTestAuthoring
        || task.fn_signature.contains("check_invariant")
    {
        let cleaned = strip_no_std_line(user_fn_src);
        let haec_decl = if use_haec_std {
            "#[allow(unused_extern_crates)]\nextern crate haec_std;\n\n"
        } else {
            ""
        };
        let is_no_std = task.abi == RustEvalAbi::SliceI32NoStd;
        let header = if is_no_std { "#![no_std]\n" } else { "" };
        let panic_handler = if is_no_std {
            "    #[panic_handler]\n    fn __marrow_panic(_info: &core::panic::PanicInfo) -> ! {\n        core::arch::wasm32::unreachable()\n    }\n"
        } else {
            ""
        };
        return format!(
            r#"{header}{haec_decl}{cleaned}

#[allow(dead_code, unused_variables, unused_mut)]
mod __marrow_abi {{
    const MAX_ELEMS: usize = 4096;
    struct SyncCell<T>(core::cell::UnsafeCell<T>);
    unsafe impl<T> Sync for SyncCell<T> {{}}

    static INPUT_BUF: SyncCell<[i32; MAX_ELEMS]> =
        SyncCell(core::cell::UnsafeCell::new([0; MAX_ELEMS]));

{panic_handler}
    #[export_name = "input_ptr"]
    pub extern "C" fn __marrow_input_ptr() -> i32 {{
        INPUT_BUF.0.get() as *mut i32 as i32
    }}

    #[export_name = "solve_slice"]
    pub extern "C" fn __marrow_solve_slice(len: i32) -> i32 {{
        let n = if len <= 0 {{
            0usize
        }} else if (len as usize) > MAX_ELEMS {{
            MAX_ELEMS
        }} else {{
            len as usize
        }};
        let slice: &[i32] = if n == 0 {{
            &[]
        }} else {{
            unsafe {{ core::slice::from_raw_parts(INPUT_BUF.0.get() as *const i32, n) }}
        }};
        super::check_invariant(slice)
    }}
}}
"#
        );
    }

    wrap_unconstrained_solution(
        user_fn_src,
        rust_eval_abi_to_harness(task.abi),
        use_haec_std,
    )
}

pub(crate) fn strip_no_std_line(src: &str) -> String {
    let mut out = String::with_capacity(src.len());
    for line in src.lines() {
        if line.trim() == "#![no_std]" {
            continue;
        }
        out.push_str(line);
        out.push('\n');
    }
    out
}

/// Extracts canonical sample input expressions from `task.visible_examples` for KS-8
/// anti-hardcoding checks (e.g. `solve(1, 2, 3, 4) == 10` -> `"(1, 2, 3, 4)"`,
/// `solve_slice(&[1, 2, 3]) == 6` -> `"[1, 2, 3]"`, `solve_str("abc") == "cba"` -> `"abc"`).
pub fn extract_sample_inputs_from_visible(visible_examples: &[String]) -> Vec<String> {
    let mut out = Vec::with_capacity(visible_examples.len());
    for ex in visible_examples {
        let lhs = ex.split("==").next().unwrap_or(ex).trim();
        let Some(open) = lhs.find('(') else { continue };
        let Some(close) = lhs.rfind(')') else {
            continue;
        };
        if close <= open {
            continue;
        }
        let inner = lhs[open + 1..close].trim();
        if let Some(rest) = inner.strip_prefix('&') {
            out.push(rest.trim().to_string());
        } else if inner.starts_with('"') && inner.ends_with('"') && inner.len() >= 2 {
            // Unquote JSON/Rust string literal so KS-8 matches raw string contents.
            let unquoted = serde_json::from_str::<String>(inner)
                .unwrap_or_else(|_| inner[1..inner.len() - 1].to_string());
            out.push(unquoted);
        } else if inner.contains(',') {
            out.push(format!("({inner})"));
        } else if !inner.is_empty() {
            out.push(inner.to_string());
        }
    }
    out
}

/// Executes ALL hidden test cases of a [`FrozenRustTaskSpec`] against a precompiled zero-import
/// [`CompiledWasmModule`] inside [`WasmSandbox`].
pub(crate) fn execute_hidden_cases_on_module(
    sandbox: &WasmSandbox,
    compiled_mod: &CompiledWasmModule,
    task: &FrozenRustTaskSpec,
) -> (
    usize,
    usize,
    usize,
    usize,
    usize,
    usize,
    u64,
    Option<String>,
) {
    let mut passed_cases = 0usize;
    let total_cases;
    let mut ref_passed = 0usize;
    let mut ref_total = 0usize;
    let mut mutants_rejected = 0usize;
    let mut mutants_total = 0usize;
    let mut total_fuel = 0u64;
    let mut first_ce: Option<String> = None;

    match task.abi {
        RustEvalAbi::Scalar4NoStd => {
            total_cases = task.hidden_test_cases.len();
            for (idx, (args, expected)) in task.hidden_test_cases.iter().enumerate() {
                if args.len() < 4 {
                    if first_ce.is_none() {
                        first_ce = Some(format!("[case#{idx}] malformed scalar4 test input"));
                    }
                    continue;
                }
                let (a, b, c, d) = (args[0], args[1], args[2], args[3]);
                match sandbox.run_i32_4_compiled(compiled_mod, a, b, c, d) {
                    Ok(out) => {
                        total_fuel = total_fuel.saturating_add(out.fuel_consumed);
                        if out.value == *expected {
                            passed_cases += 1;
                        } else if first_ce.is_none() {
                            first_ce = Some(format!(
                                "solve({a}, {b}, {c}, {d}): expected {expected}, got {}",
                                out.value
                            ));
                        }
                    }
                    Err(e) => {
                        if first_ce.is_none() {
                            first_ce =
                                Some(format!("solve({a}, {b}, {c}, {d}): wasm trap/err {e}"));
                        }
                    }
                }
            }
        }
        RustEvalAbi::SliceI32NoStd | RustEvalAbi::SliceI32StdPure => {
            total_cases = task.hidden_test_cases.len();
            let is_prop = task.family == RustEvalFamily::PropertyTestAuthoring;
            for (idx, (slice, expected)) in task.hidden_test_cases.iter().enumerate() {
                if is_prop {
                    if *expected == 1 {
                        ref_total += 1;
                    } else {
                        mutants_total += 1;
                    }
                }
                match sandbox.run_i32_slice_compiled(compiled_mod, slice) {
                    Ok(out) => {
                        total_fuel = total_fuel.saturating_add(out.fuel_consumed);
                        if out.value == *expected {
                            passed_cases += 1;
                            if is_prop {
                                if *expected == 1 {
                                    ref_passed += 1;
                                } else {
                                    mutants_rejected += 1;
                                }
                            }
                        } else if first_ce.is_none() {
                            let label = if is_prop {
                                if *expected == 1 {
                                    "check_invariant(valid_ref)"
                                } else {
                                    "check_invariant(broken_mutant)"
                                }
                            } else {
                                "solve_slice"
                            };
                            first_ce = Some(format!(
                                "[case#{idx}] {label}({slice:?}): expected {expected}, got {}",
                                out.value
                            ));
                        }
                    }
                    Err(e) => {
                        if first_ce.is_none() {
                            first_ce =
                                Some(format!("[case#{idx}] slice={slice:?}: wasm trap/err {e}"));
                        }
                    }
                }
            }
        }
        RustEvalAbi::Utf8StdPure => {
            total_cases = task.hidden_utf8_cases.len();
            for (idx, (inp, expected)) in task.hidden_utf8_cases.iter().enumerate() {
                match sandbox.run_bytes_compiled(compiled_mod, inp.as_bytes()) {
                    Ok(out) => {
                        total_fuel = total_fuel.saturating_add(out.fuel_consumed);
                        match String::from_utf8(out.value) {
                            Ok(got) if &got == expected => {
                                passed_cases += 1;
                            }
                            Ok(got) => {
                                if first_ce.is_none() {
                                    first_ce = Some(format!(
                                        "[case#{idx}] solve_str({inp:?}): expected {expected:?}, got {got:?}"
                                    ));
                                }
                            }
                            Err(e) => {
                                if first_ce.is_none() {
                                    first_ce = Some(format!(
                                        "[case#{idx}] solve_str({inp:?}): invalid UTF-8 output ({e})"
                                    ));
                                }
                            }
                        }
                    }
                    Err(e) => {
                        if first_ce.is_none() {
                            first_ce = Some(format!(
                                "[case#{idx}] solve_str({inp:?}): wasm trap/err {e}"
                            ));
                        }
                    }
                }
            }
        }
        RustEvalAbi::BytesStdPure => {
            if !task.hidden_utf8_cases.is_empty() {
                total_cases = task.hidden_utf8_cases.len();
                for (idx, (inp, expected)) in task.hidden_utf8_cases.iter().enumerate() {
                    match sandbox.run_bytes_compiled(compiled_mod, inp.as_bytes()) {
                        Ok(out) => {
                            total_fuel = total_fuel.saturating_add(out.fuel_consumed);
                            if out.value == expected.as_bytes() {
                                passed_cases += 1;
                            } else if first_ce.is_none() {
                                first_ce = Some(format!(
                                    "[case#{idx}] solve_bytes({:?}): expected {:?}, got {:?}",
                                    inp.as_bytes(),
                                    expected.as_bytes(),
                                    out.value
                                ));
                            }
                        }
                        Err(e) => {
                            if first_ce.is_none() {
                                first_ce =
                                    Some(format!("[case#{idx}] solve_bytes: wasm trap/err {e}"));
                            }
                        }
                    }
                }
            } else {
                total_cases = task.hidden_test_cases.len();
                for (idx, (inp_i32, expected_i32)) in task.hidden_test_cases.iter().enumerate() {
                    let in_bytes: Vec<u8> = inp_i32.iter().map(|&x| (x & 0xFF) as u8).collect();
                    let exp_bytes = expected_i32.to_le_bytes();
                    match sandbox.run_bytes_compiled(compiled_mod, &in_bytes) {
                        Ok(out) => {
                            total_fuel = total_fuel.saturating_add(out.fuel_consumed);
                            if out.value == exp_bytes.as_slice()
                                || (out.value.len() == 1 && out.value[0] as i32 == *expected_i32)
                            {
                                passed_cases += 1;
                            } else if first_ce.is_none() {
                                first_ce = Some(format!(
                                    "[case#{idx}] solve_bytes(len={}): mismatch got {:?}",
                                    in_bytes.len(),
                                    out.value
                                ));
                            }
                        }
                        Err(e) => {
                            if first_ce.is_none() {
                                first_ce =
                                    Some(format!("[case#{idx}] solve_bytes: wasm trap/err {e}"));
                            }
                        }
                    }
                }
            }
        }
    }

    (
        passed_cases,
        total_cases,
        ref_passed,
        ref_total,
        mutants_rejected,
        mutants_total,
        total_fuel,
        first_ce,
    )
}

/// Verifies a batch of candidate Rust sources for a single [`FrozenRustTaskSpec`] in parallel via:
/// 1. KS-8 static anti-hardcoding & containment audit (`check_rust_source_ks8`),
/// 2. Parallel host `RustcWasmCompiler::compile_batch` (`NoStd`/`StdPure`, optional `haec_std`),
/// 3. Precompiled `WasmSandbox::compile_module` executing ALL 20 hidden cases (including
///    reference-pass + mutant-rejection verification for `PropertyTestAuthoring`).
pub fn verify_frozen_rust_candidates_batch(
    compiler: &RustcWasmCompiler,
    sandbox: &WasmSandbox,
    haec_std: Option<&HaecStdCrate>,
    task: &FrozenRustTaskSpec,
    candidates: &[Option<String>],
) -> Vec<FrozenRustCandidateCheck> {
    let sample_inputs = extract_sample_inputs_from_visible(&task.visible_examples);
    let total_cases_expected = task.hidden_case_count();
    let mode = rust_eval_abi_to_compile_mode(task.abi);

    let mut checks: Vec<FrozenRustCandidateCheck> = Vec::with_capacity(candidates.len());
    let mut compile_indices: Vec<usize> = Vec::new();
    let mut compile_jobs: Vec<CompileJob> = Vec::new();

    for (c_idx, code_opt) in candidates.iter().enumerate() {
        let Some(code) = code_opt else {
            checks.push(FrozenRustCandidateCheck {
                syntax_ok: false,
                ks8_passed: true,
                ks8_summary: "no_code_block".to_string(),
                compiled: false,
                warnings_clean: false,
                passed: false,
                passed_cases: 0,
                total_cases: total_cases_expected,
                ref_cases_passed: 0,
                ref_cases_total: 0,
                mutants_rejected: 0,
                mutants_total: 0,
                haec_std_used: false,
                error_feedback: "No Rust <code>...</code> block found in response.".to_string(),
                total_fuel_used: 0,
                compile_ms: 0.0,
            });
            continue;
        };

        let ks8 = check_rust_source_ks8(code, &sample_inputs);
        let haec_std_used = code.contains("haec_std::") || code.contains("use haec_std");
        if !ks8.passed {
            let summary = ks8.summary();
            checks.push(FrozenRustCandidateCheck {
                syntax_ok: false,
                ks8_passed: false,
                ks8_summary: summary.clone(),
                compiled: false,
                warnings_clean: false,
                passed: false,
                passed_cases: 0,
                total_cases: total_cases_expected,
                ref_cases_passed: 0,
                ref_cases_total: 0,
                mutants_rejected: 0,
                mutants_total: 0,
                haec_std_used,
                error_feedback: format!("KS-8 policy violation: {summary}"),
                total_fuel_used: 0,
                compile_ms: 0.0,
            });
            continue;
        }

        let wrapped = wrap_frozen_rust_candidate(code, task, haec_std.is_some());
        let mut job = CompileJob::new(format!("{}_c{c_idx}", task.id), wrapped, mode);
        if let Some(hstd) = haec_std {
            job = job.with_haec_std(hstd);
        }
        compile_indices.push(c_idx);
        compile_jobs.push(job);
        checks.push(FrozenRustCandidateCheck {
            syntax_ok: true,
            ks8_passed: true,
            ks8_summary: "ks8:ok".to_string(),
            compiled: false,
            warnings_clean: false,
            passed: false,
            passed_cases: 0,
            total_cases: total_cases_expected,
            ref_cases_passed: 0,
            ref_cases_total: 0,
            mutants_rejected: 0,
            mutants_total: 0,
            haec_std_used,
            error_feedback: String::new(),
            total_fuel_used: 0,
            compile_ms: 0.0,
        });
    }

    if compile_jobs.is_empty() {
        return checks;
    }

    let compile_outputs = compiler.compile_batch(&compile_jobs);

    for (job_idx, comp) in compile_outputs.into_iter().enumerate() {
        let c_idx = compile_indices[job_idx];
        let chk = &mut checks[c_idx];
        chk.compile_ms = comp.compile_ms;

        if !comp.success {
            chk.compiled = false;
            chk.warnings_clean = false;
            chk.error_feedback = comp.compact_error_summary(640);
            continue;
        }

        chk.compiled = true;
        chk.warnings_clean = comp.warnings_clean;

        let compiled_mod = match sandbox.compile_module(&comp.wasm_bytes) {
            Ok(m) => m,
            Err(e) => {
                chk.error_feedback = format!("Wasm zero-import sandbox rejected module: {e}");
                continue;
            }
        };

        let (
            passed_cases,
            total_cases,
            ref_passed,
            ref_total,
            mutants_rejected,
            mutants_total,
            total_fuel,
            first_ce,
        ) = execute_hidden_cases_on_module(sandbox, &compiled_mod, task);

        chk.passed_cases = passed_cases;
        chk.total_cases = total_cases;
        chk.ref_cases_passed = ref_passed;
        chk.ref_cases_total = ref_total;
        chk.mutants_rejected = mutants_rejected;
        chk.mutants_total = mutants_total;
        chk.total_fuel_used = total_fuel;

        let prop_ok = if task.family == RustEvalFamily::PropertyTestAuthoring {
            ref_total > 0
                && mutants_total > 0
                && ref_passed == ref_total
                && mutants_rejected == mutants_total
        } else {
            true
        };
        chk.passed = total_cases > 0 && passed_cases == total_cases && prop_ok;
        if let Some(ce) = first_ce {
            chk.error_feedback = format!("Falsifier counterexample: {ce}");
        } else if !chk.warnings_clean {
            chk.error_feedback = comp.compact_error_summary(400);
        }
    }

    checks
}

/// Convenience single-candidate wrapper around [`verify_frozen_rust_candidates_batch`].
pub fn verify_frozen_rust_candidate(
    compiler: &RustcWasmCompiler,
    sandbox: &WasmSandbox,
    haec_std: Option<&HaecStdCrate>,
    task: &FrozenRustTaskSpec,
    candidate_code: Option<&str>,
) -> FrozenRustCandidateCheck {
    let owned = candidate_code.map(str::to_string);
    verify_frozen_rust_candidates_batch(compiler, sandbox, haec_std, task, &[owned])
        .into_iter()
        .next()
        .unwrap()
}
