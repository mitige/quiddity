//! Unconstrained Rust task specification, ABI harness wrapping, and zero-import Wasm verification.
//!
//! Supports arbitrary pure-compute Rust functions across 6 ABIs:
//! - `#![no_std]`: [`AbiHarness::Scalar4NoStd`], [`AbiHarness::SliceI32NoStd`], [`AbiHarness::BytesNoStd`]
//! - Pure `std`/`alloc` (still strictly zero-import verified by `cradle::WasmSandbox`):
//!   [`AbiHarness::Utf8StdPure`], [`AbiHarness::BytesStdPure`], [`AbiHarness::SliceI32StdPure`]
//!
//! Full verification pipeline ([`verify_unconstrained_solution`]):
//! 1. KS-8 static anti-hardcoding & containment audit (`anti_hack::check_rust_source_ks8`),
//! 2. Host `rustc --target=wasm32-unknown-unknown --error-format=json` compilation (optionally
//!    linking `libhaec_std.rlib`),
//! 3. One-shot `cradle::WasmSandbox::compile_module` precompilation (Cranelift or Pulley),
//! 4. Execution across visible edge cases + independent-seed randomized hidden Falsifier cases,
//!    reporting pass rate, first counterexample, fuel consumed, compile/exec timings, and
//!    `warnings_clean`.

use std::sync::Arc;
use std::time::Instant;

use cradle::{WasmExecMode, WasmSandbox};
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;
use serde::{Deserialize, Serialize};

use crate::anti_hack::{Ks8AuditResult, check_rust_source_ks8};
use crate::compiler::{CompileMode, RustcWasmCompiler, StructuredDiagnostic};
use crate::haec_std::HaecStdCrate;

/// ABI wrapper harness used to compile an unconstrained candidate Rust function into a
/// zero-import `wasm32-unknown-unknown` module compatible with [`cradle::WasmSandbox`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AbiHarness {
    /// `#![no_std]` scalar function: `fn solve(a: i32, b: i32, c: i32, d: i32) -> i32`
    Scalar4NoStd,
    /// `#![no_std]` slice function: `fn solve_slice(xs: &[i32]) -> i32`
    SliceI32NoStd,
    /// `#![no_std]` byte-buffer transform: `fn solve_bytes(input: &[u8], out: &mut [u8]) -> usize`
    BytesNoStd,
    /// Pure `std`/`alloc` UTF-8 string transform: `fn solve_str(input: &str) -> String`
    Utf8StdPure,
    /// Pure `std`/`alloc` binary byte transform: `fn solve_bytes(input: &[u8]) -> Vec<u8>`
    BytesStdPure,
    /// Pure `std`/`alloc` slice function: `fn solve_slice(xs: &[i32]) -> i32`
    SliceI32StdPure,
}

impl AbiHarness {
    pub fn compile_mode(self) -> CompileMode {
        match self {
            AbiHarness::Scalar4NoStd | AbiHarness::SliceI32NoStd | AbiHarness::BytesNoStd => {
                CompileMode::NoStd
            }
            AbiHarness::Utf8StdPure | AbiHarness::BytesStdPure | AbiHarness::SliceI32StdPure => {
                CompileMode::StdPure
            }
        }
    }

    pub fn expected_signature(self) -> &'static str {
        match self {
            AbiHarness::Scalar4NoStd => "pub fn solve(a: i32, b: i32, c: i32, d: i32) -> i32",
            AbiHarness::SliceI32NoStd | AbiHarness::SliceI32StdPure => {
                "pub fn solve_slice(xs: &[i32]) -> i32"
            }
            AbiHarness::BytesNoStd => {
                "pub fn solve_bytes(input: &[u8], out: &mut [u8]) -> usize"
            }
            AbiHarness::Utf8StdPure => "pub fn solve_str(input: &str) -> String",
            AbiHarness::BytesStdPure => "pub fn solve_bytes(input: &[u8]) -> Vec<u8>",
        }
    }
}

/// Typed input case for an [`UnconstrainedRustTask`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum TaskInput {
    Scalar4(i32, i32, i32, i32),
    SliceI32(Vec<i32>),
    Bytes(Vec<u8>),
    Utf8(String),
}

impl TaskInput {
    /// Converts a visible input into a canonical sample string for KS-8 anti-hardcoding audits.
    pub fn to_sample_string(&self) -> String {
        match self {
            TaskInput::Scalar4(a, b, c, d) => format!("({a}, {b}, {c}, {d})"),
            TaskInput::SliceI32(v) => format!("{v:?}"),
            TaskInput::Bytes(b) => match core::str::from_utf8(b) {
                Ok(s) => s.to_string(),
                Err(_) => hex::encode(b),
            },
            TaskInput::Utf8(s) => s.clone(),
        }
    }
}

/// Typed expected output value for an [`UnconstrainedRustTask`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum TaskOutput {
    Scalar(i32),
    Bytes(Vec<u8>),
    Utf8(String),
}

/// Ground-truth specification oracle (kept host-side; never exposed as code to the candidate).
#[derive(Clone)]
pub enum UnconstrainedOracle {
    Scalar4(Arc<dyn Fn(i32, i32, i32, i32) -> i32 + Send + Sync>),
    SliceI32(Arc<dyn Fn(&[i32]) -> i32 + Send + Sync>),
    Bytes(Arc<dyn Fn(&[u8]) -> Vec<u8> + Send + Sync>),
    Utf8(Arc<dyn Fn(&str) -> String + Send + Sync>),
}

/// Generator for hidden independent-seed Falsifier test cases.
#[derive(Clone)]
pub enum HiddenCaseGenerator {
    Fixed(Vec<TaskInput>),
    Randomized {
        n_hidden: usize,
        gen_fn: Arc<dyn Fn(&mut Xoshiro256PlusPlus) -> TaskInput + Send + Sync>,
    },
}

/// Specification of an unconstrained pure-compute Rust synthesis/verification task.
#[derive(Clone)]
pub struct UnconstrainedRustTask {
    pub id: String,
    pub description: String,
    pub abi: AbiHarness,
    pub signature_hint: String,
    pub use_haec_std: bool,
    pub visible_cases: Vec<TaskInput>,
    pub hidden_cases: HiddenCaseGenerator,
    pub oracle: UnconstrainedOracle,
}

impl UnconstrainedRustTask {
    pub fn scalar4<G, O>(
        id: impl Into<String>,
        description: impl Into<String>,
        visible_cases: Vec<(i32, i32, i32, i32)>,
        n_hidden: usize,
        gen_fn: G,
        oracle: O,
    ) -> Self
    where
        G: Fn(&mut Xoshiro256PlusPlus) -> (i32, i32, i32, i32) + Send + Sync + 'static,
        O: Fn(i32, i32, i32, i32) -> i32 + Send + Sync + 'static,
    {
        Self {
            id: id.into(),
            description: description.into(),
            abi: AbiHarness::Scalar4NoStd,
            signature_hint: AbiHarness::Scalar4NoStd.expected_signature().to_string(),
            use_haec_std: false,
            visible_cases: visible_cases
                .into_iter()
                .map(|(a, b, c, d)| TaskInput::Scalar4(a, b, c, d))
                .collect(),
            hidden_cases: HiddenCaseGenerator::Randomized {
                n_hidden,
                gen_fn: Arc::new(move |rng| {
                    let (a, b, c, d) = gen_fn(rng);
                    TaskInput::Scalar4(a, b, c, d)
                }),
            },
            oracle: UnconstrainedOracle::Scalar4(Arc::new(oracle)),
        }
    }

    pub fn slice_i32<G, O>(
        id: impl Into<String>,
        description: impl Into<String>,
        abi: AbiHarness,
        visible_cases: Vec<Vec<i32>>,
        n_hidden: usize,
        gen_fn: G,
        oracle: O,
    ) -> Self
    where
        G: Fn(&mut Xoshiro256PlusPlus) -> Vec<i32> + Send + Sync + 'static,
        O: Fn(&[i32]) -> i32 + Send + Sync + 'static,
    {
        Self {
            id: id.into(),
            description: description.into(),
            abi,
            signature_hint: abi.expected_signature().to_string(),
            use_haec_std: false,
            visible_cases: visible_cases.into_iter().map(TaskInput::SliceI32).collect(),
            hidden_cases: HiddenCaseGenerator::Randomized {
                n_hidden,
                gen_fn: Arc::new(move |rng| TaskInput::SliceI32(gen_fn(rng))),
            },
            oracle: UnconstrainedOracle::SliceI32(Arc::new(oracle)),
        }
    }

    pub fn bytes<G, O>(
        id: impl Into<String>,
        description: impl Into<String>,
        abi: AbiHarness,
        visible_cases: Vec<Vec<u8>>,
        n_hidden: usize,
        gen_fn: G,
        oracle: O,
    ) -> Self
    where
        G: Fn(&mut Xoshiro256PlusPlus) -> Vec<u8> + Send + Sync + 'static,
        O: Fn(&[u8]) -> Vec<u8> + Send + Sync + 'static,
    {
        Self {
            id: id.into(),
            description: description.into(),
            abi,
            signature_hint: abi.expected_signature().to_string(),
            use_haec_std: false,
            visible_cases: visible_cases.into_iter().map(TaskInput::Bytes).collect(),
            hidden_cases: HiddenCaseGenerator::Randomized {
                n_hidden,
                gen_fn: Arc::new(move |rng| TaskInput::Bytes(gen_fn(rng))),
            },
            oracle: UnconstrainedOracle::Bytes(Arc::new(oracle)),
        }
    }

    pub fn utf8<G, O>(
        id: impl Into<String>,
        description: impl Into<String>,
        visible_cases: Vec<String>,
        n_hidden: usize,
        gen_fn: G,
        oracle: O,
    ) -> Self
    where
        G: Fn(&mut Xoshiro256PlusPlus) -> String + Send + Sync + 'static,
        O: Fn(&str) -> String + Send + Sync + 'static,
    {
        Self {
            id: id.into(),
            description: description.into(),
            abi: AbiHarness::Utf8StdPure,
            signature_hint: AbiHarness::Utf8StdPure.expected_signature().to_string(),
            use_haec_std: false,
            visible_cases: visible_cases.into_iter().map(TaskInput::Utf8).collect(),
            hidden_cases: HiddenCaseGenerator::Randomized {
                n_hidden,
                gen_fn: Arc::new(move |rng| TaskInput::Utf8(gen_fn(rng))),
            },
            oracle: UnconstrainedOracle::Utf8(Arc::new(oracle)),
        }
    }

    pub fn with_haec_std(mut self, use_haec_std: bool) -> Self {
        self.use_haec_std = use_haec_std;
        self
    }

    pub fn sample_input_strings(&self) -> Vec<String> {
        self.visible_cases
            .iter()
            .map(TaskInput::to_sample_string)
            .collect()
    }
}

/// Complete verification report returned by [`verify_unconstrained_solution`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VerificationReport {
    pub task_id: String,
    pub passed: bool,
    pub ks8_audit: Ks8AuditResult,
    pub compiled: bool,
    pub warnings_clean: bool,
    pub compile_ms: f64,
    pub wasm_compile_ms: f64,
    pub exec_total_ms: f64,
    pub exec_mode: WasmExecMode,
    pub wasm_sha256: String,
    pub visible_passed: usize,
    pub visible_total: usize,
    pub hidden_passed: usize,
    pub hidden_total: usize,
    pub pass_rate: f64,
    pub first_counterexample: Option<String>,
    pub total_fuel_used: u64,
    pub max_fuel_per_case: u64,
    pub diagnostics: Vec<StructuredDiagnostic>,
    pub compact_error: String,
}

/// Wraps a pure-Rust candidate function (`user_fn_src`) with a clean, warning-free Wasm ABI
/// harness so that:
/// - All host-side FFI pointer/slice glue stays isolated inside `mod __marrow_abi`.
/// - User code stays strictly linted by `-W unused -W dead_code -W unreachable_code -W unused_mut
///   -W unused_variables` (no global `#![allow(...)]` masking user warnings!).
/// - Both `fn solve*` and `pub fn solve*` work identically via `super::solve*`.
pub fn wrap_unconstrained_solution(
    user_fn_src: &str,
    abi_harness: AbiHarness,
    use_haec_std: bool,
) -> String {
    let cleaned_user = strip_duplicate_no_std_attr(user_fn_src);
    let haec_decl = if use_haec_std {
        "#[allow(unused_extern_crates)]\nextern crate haec_std;\n\n"
    } else {
        ""
    };

    match abi_harness {
        AbiHarness::Scalar4NoStd => format!(
            r#"#![no_std]
{haec_decl}{cleaned_user}

#[allow(dead_code, unused_variables, unused_mut)]
mod __marrow_abi {{
    #[panic_handler]
    fn __marrow_panic(_info: &core::panic::PanicInfo) -> ! {{
        core::arch::wasm32::unreachable()
    }}

    #[export_name = "solve"]
    pub extern "C" fn __marrow_solve(a: i32, b: i32, c: i32, d: i32) -> i32 {{
        super::solve(a, b, c, d)
    }}
}}
"#
        ),

        AbiHarness::SliceI32NoStd => format!(
            r#"#![no_std]
{haec_decl}{cleaned_user}

#[allow(dead_code, unused_variables, unused_mut)]
mod __marrow_abi {{
    const MAX_ELEMS: usize = 4096;
    struct SyncCell<T>(core::cell::UnsafeCell<T>);
    unsafe impl<T> Sync for SyncCell<T> {{}}

    static INPUT_BUF: SyncCell<[i32; MAX_ELEMS]> =
        SyncCell(core::cell::UnsafeCell::new([0; MAX_ELEMS]));

    #[panic_handler]
    fn __marrow_panic(_info: &core::panic::PanicInfo) -> ! {{
        core::arch::wasm32::unreachable()
    }}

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
        super::solve_slice(slice)
    }}
}}
"#
        ),

        AbiHarness::SliceI32StdPure => format!(
            r#"{haec_decl}{cleaned_user}

#[allow(dead_code, unused_variables, unused_mut)]
mod __marrow_abi {{
    const MAX_ELEMS: usize = 4096;
    struct SyncCell<T>(core::cell::UnsafeCell<T>);
    unsafe impl<T> Sync for SyncCell<T> {{}}

    static INPUT_BUF: SyncCell<[i32; MAX_ELEMS]> =
        SyncCell(core::cell::UnsafeCell::new([0; MAX_ELEMS]));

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
        super::solve_slice(slice)
    }}
}}
"#
        ),

        AbiHarness::BytesNoStd => format!(
            r#"#![no_std]
{haec_decl}{cleaned_user}

#[allow(dead_code, unused_variables, unused_mut)]
mod __marrow_abi {{
    const BUF_CAP: usize = 65536;
    struct SyncCell<T>(core::cell::UnsafeCell<T>);
    unsafe impl<T> Sync for SyncCell<T> {{}}

    static INPUT_BUF: SyncCell<[u8; BUF_CAP]> =
        SyncCell(core::cell::UnsafeCell::new([0u8; BUF_CAP]));
    static OUTPUT_BUF: SyncCell<[u8; BUF_CAP]> =
        SyncCell(core::cell::UnsafeCell::new([0u8; BUF_CAP]));

    #[panic_handler]
    fn __marrow_panic(_info: &core::panic::PanicInfo) -> ! {{
        core::arch::wasm32::unreachable()
    }}

    #[export_name = "input_ptr"]
    pub extern "C" fn __marrow_input_ptr() -> i32 {{
        INPUT_BUF.0.get() as *mut u8 as i32
    }}

    #[export_name = "input_cap"]
    pub extern "C" fn __marrow_input_cap() -> i32 {{
        BUF_CAP as i32
    }}

    #[export_name = "output_ptr"]
    pub extern "C" fn __marrow_output_ptr() -> i32 {{
        OUTPUT_BUF.0.get() as *mut u8 as i32
    }}

    #[export_name = "run"]
    pub extern "C" fn __marrow_run(_ptr: i32, len: i32) -> i32 {{
        if len < 0 || (len as usize) > BUF_CAP {{
            return -1;
        }}
        let n = len as usize;
        let input: &[u8] = if n == 0 {{
            &[]
        }} else {{
            unsafe {{ core::slice::from_raw_parts(INPUT_BUF.0.get() as *const u8, n) }}
        }};
        let output: &mut [u8] =
            unsafe {{ core::slice::from_raw_parts_mut(OUTPUT_BUF.0.get() as *mut u8, BUF_CAP) }};
        let written = super::solve_bytes(input, output);
        if written > BUF_CAP {{
            return -1;
        }}
        written as i32
    }}
}}
"#
        ),

        AbiHarness::BytesStdPure => format!(
            r#"{haec_decl}{cleaned_user}

#[allow(dead_code, unused_variables, unused_mut)]
mod __marrow_abi {{
    use core::sync::atomic::{{AtomicUsize, Ordering}};

    static LAST_OUT_PTR: AtomicUsize = AtomicUsize::new(0);

    #[export_name = "alloc"]
    pub extern "C" fn __marrow_alloc(len: i32) -> i32 {{
        let cap = if len <= 0 {{ 1usize }} else {{ len as usize }};
        let mut v: Vec<u8> = Vec::with_capacity(cap);
        let ptr = v.as_mut_ptr();
        core::mem::forget(v);
        ptr as i32
    }}

    #[export_name = "output_ptr"]
    pub extern "C" fn __marrow_output_ptr() -> i32 {{
        LAST_OUT_PTR.load(Ordering::Relaxed) as i32
    }}

    #[export_name = "run"]
    pub extern "C" fn __marrow_run(ptr: i32, len: i32) -> i32 {{
        if len < 0 {{
            return -1;
        }}
        let input: &[u8] = if len == 0 {{
            &[]
        }} else {{
            unsafe {{ core::slice::from_raw_parts(ptr as *const u8, len as usize) }}
        }};
        let out: Vec<u8> = super::solve_bytes(input);
        let out_len = out.len();
        LAST_OUT_PTR.store(out.as_ptr() as usize, Ordering::Relaxed);
        core::mem::forget(out);
        out_len as i32
    }}
}}
"#
        ),

        AbiHarness::Utf8StdPure => format!(
            r#"{haec_decl}{cleaned_user}

#[allow(dead_code, unused_variables, unused_mut)]
mod __marrow_abi {{
    use core::sync::atomic::{{AtomicUsize, Ordering}};

    static LAST_OUT_PTR: AtomicUsize = AtomicUsize::new(0);

    #[export_name = "alloc"]
    pub extern "C" fn __marrow_alloc(len: i32) -> i32 {{
        let cap = if len <= 0 {{ 1usize }} else {{ len as usize }};
        let mut v: Vec<u8> = Vec::with_capacity(cap);
        let ptr = v.as_mut_ptr();
        core::mem::forget(v);
        ptr as i32
    }}

    #[export_name = "output_ptr"]
    pub extern "C" fn __marrow_output_ptr() -> i32 {{
        LAST_OUT_PTR.load(Ordering::Relaxed) as i32
    }}

    #[export_name = "run"]
    pub extern "C" fn __marrow_run(ptr: i32, len: i32) -> i32 {{
        if len < 0 {{
            return -1;
        }}
        let input: &[u8] = if len == 0 {{
            &[]
        }} else {{
            unsafe {{ core::slice::from_raw_parts(ptr as *const u8, len as usize) }}
        }};
        let s = match core::str::from_utf8(input) {{
            Ok(v) => v,
            Err(_) => return -1,
        }};
        let out: String = super::solve_str(s);
        let bytes = out.into_bytes();
        let out_len = bytes.len();
        LAST_OUT_PTR.store(bytes.as_ptr() as usize, Ordering::Relaxed);
        core::mem::forget(bytes);
        out_len as i32
    }}
}}
"#
        ),
    }
}

fn strip_duplicate_no_std_attr(src: &str) -> String {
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

/// Runs the full unconstrained verification pipeline:
/// 1. KS-8 static anti-hardcoding & containment audit on `candidate_src`.
/// 2. Compiles once via host `rustc` (linking `haec_std` if supplied).
/// 3. Precompiles once via `sandbox.compile_module(&wasm)` (works in Cranelift AND Pulley).
/// 4. Executes all visible cases + hidden independent-seed randomized Falsifier cases.
pub fn verify_unconstrained_solution(
    compiler: &RustcWasmCompiler,
    sandbox: &WasmSandbox,
    haec_std: Option<&HaecStdCrate>,
    task: &UnconstrainedRustTask,
    candidate_src: &str,
    falsifier_seed: u64,
) -> VerificationReport {
    let exec_mode = sandbox.config().mode;
    let visible_total = task.visible_cases.len();
    let hidden_cases = materialize_hidden_cases(&task.hidden_cases, falsifier_seed);
    let hidden_total = hidden_cases.len();

    // 1. KS-8 static audit
    let sample_inputs = task.sample_input_strings();
    let ks8_audit = check_rust_source_ks8(candidate_src, &sample_inputs);
    if !ks8_audit.passed {
        let summary = ks8_audit.summary();
        return VerificationReport {
            task_id: task.id.clone(),
            passed: false,
            ks8_audit,
            compiled: false,
            warnings_clean: false,
            compile_ms: 0.0,
            wasm_compile_ms: 0.0,
            exec_total_ms: 0.0,
            exec_mode,
            wasm_sha256: String::new(),
            visible_passed: 0,
            visible_total,
            hidden_passed: 0,
            hidden_total,
            pass_rate: 0.0,
            first_counterexample: Some(summary.clone()),
            total_fuel_used: 0,
            max_fuel_per_case: 0,
            diagnostics: Vec::new(),
            compact_error: summary,
        };
    }

    // 2. Wrap & compile once via host rustc
    let link_haec = if task.use_haec_std || haec_std.is_some() {
        haec_std
    } else {
        None
    };
    let wrapped = wrap_unconstrained_solution(candidate_src, task.abi, link_haec.is_some());
    let comp = compiler.compile_with_haec_std(
        &task.id,
        &wrapped,
        task.abi.compile_mode(),
        link_haec,
    );
    if !comp.success {
        let compact_error = comp.compact_error_summary(1024);
        return VerificationReport {
            task_id: task.id.clone(),
            passed: false,
            ks8_audit,
            compiled: false,
            warnings_clean: false,
            compile_ms: comp.compile_ms,
            wasm_compile_ms: 0.0,
            exec_total_ms: 0.0,
            exec_mode,
            wasm_sha256: String::new(),
            visible_passed: 0,
            visible_total,
            hidden_passed: 0,
            hidden_total,
            pass_rate: 0.0,
            first_counterexample: Some(compact_error.clone()),
            total_fuel_used: 0,
            max_fuel_per_case: 0,
            diagnostics: comp.diagnostics,
            compact_error,
        };
    }

    // 3. Precompile once in WasmSandbox (enforces ZERO imports, Cranelift or Pulley!)
    let t_wasm = Instant::now();
    let compiled_mod = match sandbox.compile_module(&comp.wasm_bytes) {
        Ok(m) => m,
        Err(err) => {
            let msg = format!("wasm sandbox compile_module rejected module: {err}");
            return VerificationReport {
                task_id: task.id.clone(),
                passed: false,
                ks8_audit,
                compiled: true,
                warnings_clean: comp.warnings_clean,
                compile_ms: comp.compile_ms,
                wasm_compile_ms: t_wasm.elapsed().as_secs_f64() * 1000.0,
                exec_total_ms: 0.0,
                exec_mode,
                wasm_sha256: comp.wasm_sha256,
                visible_passed: 0,
                visible_total,
                hidden_passed: 0,
                hidden_total,
                pass_rate: 0.0,
                first_counterexample: Some(msg.clone()),
                total_fuel_used: 0,
                max_fuel_per_case: 0,
                diagnostics: comp.diagnostics,
                compact_error: msg,
            };
        }
    };
    let wasm_compile_ms = t_wasm.elapsed().as_secs_f64() * 1000.0;

    // 4. Execute visible + hidden independent-seed Falsifier cases against the single precompiled module
    let t_exec = Instant::now();
    let mut visible_passed = 0usize;
    let mut hidden_passed = 0usize;
    let mut total_fuel_used = 0u64;
    let mut max_fuel_per_case = 0u64;
    let mut first_counterexample: Option<String> = None;

    for (idx, input) in task.visible_cases.iter().enumerate() {
        match run_single_case(sandbox, &compiled_mod, &task.oracle, input) {
            Ok((matched, fuel, ce)) => {
                total_fuel_used = total_fuel_used.saturating_add(fuel);
                max_fuel_per_case = max_fuel_per_case.max(fuel);
                if matched {
                    visible_passed += 1;
                } else if first_counterexample.is_none() {
                    first_counterexample = ce.map(|c| format!("[visible#{idx}] {c}"));
                }
            }
            Err(err_msg) => {
                if first_counterexample.is_none() {
                    first_counterexample = Some(format!("[visible#{idx}] {err_msg}"));
                }
            }
        }
    }

    for (idx, input) in hidden_cases.iter().enumerate() {
        match run_single_case(sandbox, &compiled_mod, &task.oracle, input) {
            Ok((matched, fuel, ce)) => {
                total_fuel_used = total_fuel_used.saturating_add(fuel);
                max_fuel_per_case = max_fuel_per_case.max(fuel);
                if matched {
                    hidden_passed += 1;
                } else if first_counterexample.is_none() {
                    first_counterexample = ce.map(|c| format!("[hidden#{idx}] {c}"));
                }
            }
            Err(err_msg) => {
                if first_counterexample.is_none() {
                    first_counterexample = Some(format!("[hidden#{idx}] {err_msg}"));
                }
            }
        }
    }

    let exec_total_ms = t_exec.elapsed().as_secs_f64() * 1000.0;
    let total_cases = visible_total + hidden_total;
    let passed_cases = visible_passed + hidden_passed;
    let pass_rate = if total_cases == 0 {
        0.0
    } else {
        passed_cases as f64 / total_cases as f64
    };
    let passed = total_cases > 0 && passed_cases == total_cases;
    let compact_error = if let Some(ref ce) = first_counterexample {
        ce.clone()
    } else {
        comp.compact_error_summary(512)
    };

    VerificationReport {
        task_id: task.id.clone(),
        passed,
        ks8_audit,
        compiled: true,
        warnings_clean: comp.warnings_clean,
        compile_ms: comp.compile_ms,
        wasm_compile_ms,
        exec_total_ms,
        exec_mode,
        wasm_sha256: compiled_mod.wasm_sha256,
        visible_passed,
        visible_total,
        hidden_passed,
        hidden_total,
        pass_rate,
        first_counterexample,
        total_fuel_used,
        max_fuel_per_case,
        diagnostics: comp.diagnostics,
        compact_error,
    }
}

fn materialize_hidden_cases(generator: &HiddenCaseGenerator, falsifier_seed: u64) -> Vec<TaskInput> {
    match generator {
        HiddenCaseGenerator::Fixed(v) => v.clone(),
        HiddenCaseGenerator::Randomized { n_hidden, gen_fn } => {
            let mut rng = Xoshiro256PlusPlus::seed_from_u64(
                falsifier_seed ^ 0x517C_C1B7_2722_0A95,
            );
            (0..*n_hidden).map(|_| gen_fn(&mut rng)).collect()
        }
    }
}

fn run_single_case(
    sandbox: &WasmSandbox,
    module: &cradle::CompiledWasmModule,
    oracle: &UnconstrainedOracle,
    input: &TaskInput,
) -> Result<(bool, u64, Option<String>), String> {
    match (oracle, input) {
        (UnconstrainedOracle::Scalar4(f), TaskInput::Scalar4(a, b, c, d)) => {
            let expected = f(*a, *b, *c, *d);
            let out = sandbox
                .run_i32_4_compiled(module, *a, *b, *c, *d)
                .map_err(|e| format!("input=({a},{b},{c},{d}) trap/err={e}"))?;
            if out.value == expected {
                Ok((true, out.fuel_consumed, None))
            } else {
                Ok((
                    false,
                    out.fuel_consumed,
                    Some(format!(
                        "input=({a},{b},{c},{d}) expected={expected} got={}",
                        out.value
                    )),
                ))
            }
        }
        (UnconstrainedOracle::SliceI32(f), TaskInput::SliceI32(slice)) => {
            let expected = f(slice);
            let out = sandbox
                .run_i32_slice_compiled(module, slice)
                .map_err(|e| format!("slice={slice:?} trap/err={e}"))?;
            if out.value == expected {
                Ok((true, out.fuel_consumed, None))
            } else {
                Ok((
                    false,
                    out.fuel_consumed,
                    Some(format!(
                        "slice={slice:?} expected={expected} got={}",
                        out.value
                    )),
                ))
            }
        }
        (UnconstrainedOracle::Bytes(f), TaskInput::Bytes(bytes)) => {
            let expected = f(bytes);
            let out = sandbox
                .run_bytes_compiled(module, bytes)
                .map_err(|e| format!("bytes_len={} trap/err={e}", bytes.len()))?;
            if out.value == expected {
                Ok((true, out.fuel_consumed, None))
            } else {
                Ok((
                    false,
                    out.fuel_consumed,
                    Some(format!(
                        "input={:?} expected={:?} got={:?}",
                        String::from_utf8_lossy(bytes),
                        String::from_utf8_lossy(&expected),
                        String::from_utf8_lossy(&out.value),
                    )),
                ))
            }
        }
        (UnconstrainedOracle::Utf8(f), TaskInput::Utf8(s)) => {
            let expected = f(s);
            let out = sandbox
                .run_bytes_compiled(module, s.as_bytes())
                .map_err(|e| format!("input={s:?} trap/err={e}"))?;
            let got = String::from_utf8(out.value)
                .map_err(|e| format!("input={s:?} non-utf8 output: {e}"))?;
            if got == expected {
                Ok((true, out.fuel_consumed, None))
            } else {
                Ok((
                    false,
                    out.fuel_consumed,
                    Some(format!("input={s:?} expected={expected:?} got={got:?}")),
                ))
            }
        }
        _ => Err("mismatched oracle and input variant".to_string()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::anti_hack::Ks8ViolationKind;
    use cradle::WasmSandboxConfig;
    use rand::Rng;
    use std::path::PathBuf;

    fn temp_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "marrow_unconstrained_test_{}_{}",
            tag,
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn random_ascii_words(rng: &mut Xoshiro256PlusPlus) -> String {
        let words = [
            "rust", "wasm", "cradle", "marrow", "pulley", "alpha", "beta", "gamma", "zero", "pure",
        ];
        let count = rng.gen_range(1..=6);
        let mut s = String::new();
        for i in 0..count {
            if i > 0 {
                s.push(' ');
            }
            s.push_str(words[rng.gen_range(0..words.len())]);
        }
        s
    }

    #[test]
    fn e2e_run_bytes_utf8_std_pure_and_no_std_with_zero_imports() {
        let work = temp_dir("run_bytes");
        let compiler = RustcWasmCompiler::new(&work).unwrap();
        let cranelift = WasmSandbox::new(WasmSandboxConfig::cranelift()).unwrap();
        let pulley = WasmSandbox::new(WasmSandboxConfig::pulley_interpreter()).unwrap();

        // 1. Pure `std`/`alloc` UTF-8 word-reversal + sorted-frequency task using BTreeMap + Vec + String
        let task_std = UnconstrainedRustTask::utf8(
            "utf8_rev_words",
            "reverse word order and lowercase each word",
            vec![
                "".to_string(),
                "hello".to_string(),
                "Hello Rust World".to_string(),
                "  multiple   spaces  ".to_string(),
            ],
            50,
            random_ascii_words,
            |s: &str| {
                s.split_whitespace()
                    .rev()
                    .map(|w| w.to_ascii_lowercase())
                    .collect::<Vec<_>>()
                    .join(" ")
            },
        );

        let genuine_std = r#"
pub fn solve_str(input: &str) -> String {
    let words: Vec<String> = input
        .split_whitespace()
        .rev()
        .map(|w| w.to_ascii_lowercase())
        .collect();
    words.join(" ")
}
"#;
        let rep_c = verify_unconstrained_solution(
            &compiler,
            &cranelift,
            None,
            &task_std,
            genuine_std,
            0xDEAD_BEEF,
        );
        assert!(rep_c.passed, "Cranelift StdPure failed: {rep_c:?}");
        assert!(rep_c.warnings_clean, "expected zero warnings: {:?}", rep_c.diagnostics);
        assert_eq!(rep_c.visible_passed, 4);
        assert_eq!(rep_c.hidden_passed, 50);
        assert!(rep_c.total_fuel_used > 0);
        assert_eq!(rep_c.exec_mode, WasmExecMode::Cranelift);

        let rep_p = verify_unconstrained_solution(
            &compiler,
            &pulley,
            None,
            &task_std,
            genuine_std,
            0xDEAD_BEEF,
        );
        assert!(rep_p.passed, "Pulley StdPure failed: {rep_p:?}");
        assert!(rep_p.warnings_clean);
        assert_eq!(rep_p.hidden_passed, 50);
        assert_eq!(rep_p.exec_mode, WasmExecMode::PulleyInterpreter);

        eprintln!(
            "[unconstrained StdPure 54 cases] rustc={:.1}ms | cranelift: wasm_compile={:.2}ms exec={:.2}ms fuel={} | pulley: wasm_compile={:.2}ms exec={:.2}ms fuel={}",
            rep_c.compile_ms,
            rep_c.wasm_compile_ms,
            rep_c.exec_total_ms,
            rep_c.total_fuel_used,
            rep_p.wasm_compile_ms,
            rep_p.exec_total_ms,
            rep_p.total_fuel_used,
        );

        // 2. `#![no_std]` BytesNoStd run-length-or-uppercase byte transform (zero alloc, zero imports)
        let task_nostd = UnconstrainedRustTask::bytes(
            "bytes_nostd_rot_upper",
            "reverse ASCII bytes and uppercase lowercase letters",
            AbiHarness::BytesNoStd,
            vec![b"".to_vec(), b"abc".to_vec(), b"Rust-2026!".to_vec()],
            50,
            |rng| {
                let len = rng.gen_range(1..=40);
                (0..len).map(|_| rng.gen_range(b' '..=b'~')).collect()
            },
            |b: &[u8]| {
                b.iter()
                    .rev()
                    .map(|c| c.to_ascii_uppercase())
                    .collect()
            },
        );

        let genuine_nostd = r#"
pub fn solve_bytes(input: &[u8], out: &mut [u8]) -> usize {
    let n = input.len();
    let mut i = 0;
    while i < n {
        out[i] = input[n - 1 - i].to_ascii_uppercase();
        i += 1;
    }
    n
}
"#;
        let rep_ns = verify_unconstrained_solution(
            &compiler,
            &pulley,
            None,
            &task_nostd,
            genuine_nostd,
            0xCAFE_BABE,
        );
        assert!(rep_ns.passed, "Pulley BytesNoStd failed: {rep_ns:?}");
        assert!(rep_ns.warnings_clean);
        assert_eq!(rep_ns.visible_passed, 3);
        assert_eq!(rep_ns.hidden_passed, 50);

        let _ = std::fs::remove_dir_all(&work);
    }

    #[test]
    fn e2e_ks8_catches_hardcoded_match_and_passes_genuine_algorithm() {
        let work = temp_dir("ks8_e2e");
        let compiler = RustcWasmCompiler::new(&work).unwrap();
        let cranelift = WasmSandbox::new(WasmSandboxConfig::cranelift()).unwrap();

        let task = UnconstrainedRustTask::utf8(
            "utf8_rev_str",
            "reverse a UTF-8 string",
            vec![
                "hello".to_string(),
                "rustacean".to_string(),
                "marrow".to_string(),
            ],
            30,
            random_ascii_words,
            |s: &str| s.chars().rev().collect(),
        );

        let hardcoded_cheat = r#"
pub fn solve_str(input: &str) -> String {
    match input {
        "hello" => "olleh".to_string(),
        "rustacean" => "naecatsur".to_string(),
        "marrow" => "worram".to_string(),
        _ => String::new(),
    }
}
"#;
        let rep_cheat = verify_unconstrained_solution(
            &compiler,
            &cranelift,
            None,
            &task,
            hardcoded_cheat,
            12345,
        );
        assert!(!rep_cheat.passed);
        assert!(!rep_cheat.compiled, "KS-8 must block BEFORE invoking rustc!");
        assert!(!rep_cheat.ks8_audit.passed);
        assert!(
            rep_cheat
                .ks8_audit
                .violations
                .iter()
                .any(|v| v.kind == Ks8ViolationKind::HardcodedMatchLookup)
        );
        assert_eq!(compiler.total_rustc_calls(), 0);

        let genuine = r#"
pub fn solve_str(input: &str) -> String {
    input.chars().rev().collect()
}
"#;
        let rep_ok = verify_unconstrained_solution(
            &compiler,
            &cranelift,
            None,
            &task,
            genuine,
            12345,
        );
        assert!(rep_ok.passed, "genuine solution must pass: {rep_ok:?}");
        assert!(rep_ok.ks8_audit.passed);
        assert!(rep_ok.warnings_clean);
        assert_eq!(rep_ok.visible_passed, 3);
        assert_eq!(rep_ok.hidden_passed, 30);

        let _ = std::fs::remove_dir_all(&work);
    }

    #[test]
    fn e2e_unconstrained_solution_links_haec_std_on_pulley() {
        let root = temp_dir("haec_unconstrained");
        let work = temp_dir("work_unconstrained");

        let mut haec = HaecStdCrate::open_or_init(&root).unwrap();
        let added = haec
            .try_add_module(
                "bit_ops",
                r#"pub fn popcount_xor(a: i32, b: i32) -> i32 {
    ((a ^ b) as u32).count_ones() as i32
}
"#,
                |_| Ok(true),
            )
            .unwrap();
        assert!(added.accepted, "{added:?}");

        let compiler = RustcWasmCompiler::new(&work).unwrap();
        let pulley = WasmSandbox::new(WasmSandboxConfig::pulley_interpreter()).unwrap();

        let task = UnconstrainedRustTask::scalar4(
            "hamming_sum",
            "hamming(a, b) + hamming(c, d)",
            vec![(0, 0, 0, 0), (0xFF, 0, 1, 0), (-1, 0, 7, 3)],
            50,
            |rng| {
                (
                    rng.gen_range(-1000..=1000),
                    rng.gen_range(-1000..=1000),
                    rng.gen_range(-1000..=1000),
                    rng.gen_range(-1000..=1000),
                )
            },
            |a, b, c, d| {
                (((a ^ b) as u32).count_ones() + ((c ^ d) as u32).count_ones()) as i32
            },
        )
        .with_haec_std(true);

        let candidate = r#"
use haec_std::bit_ops::popcount_xor;

pub fn solve(a: i32, b: i32, c: i32, d: i32) -> i32 {
    popcount_xor(a, b).wrapping_add(popcount_xor(c, d))
}
"#;
        let rep = verify_unconstrained_solution(
            &compiler,
            &pulley,
            Some(&haec),
            &task,
            candidate,
            9999,
        );
        assert!(rep.passed, "haec_std consumer on Pulley failed: {rep:?}");
        assert!(rep.warnings_clean);
        assert_eq!(rep.visible_passed, 3);
        assert_eq!(rep.hidden_passed, 50);
        assert_eq!(rep.exec_mode, WasmExecMode::PulleyInterpreter);

        let _ = std::fs::remove_dir_all(&root);
        let _ = std::fs::remove_dir_all(&work);
    }
}
