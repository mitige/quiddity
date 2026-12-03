//! marrow-systemizer — Execution-verified rule/code synthesis (DSL & unconstrained Rust -> wasm32),
//! DreamCoder / `haec_std` composable crate library, KS-8 anti-hardcoding audit,
//! Explorer vs Falsifier self-duels (independent seeds), and Skill-Verification Suite (SVS).
//!
//! Hard rules:
//! - Host compiles `#![no_std]` or pure-compute `std`/`alloc` Rust to `wasm32-unknown-unknown`
//!   with ZERO Wasm imports (enforced by `cradle::WasmSandbox::compile_strict`).
//! - Every candidate executes ONLY through `cradle::WasmSandbox` / `WasmExecutor` (fuel + epoch +
//!   wall-clock + memory bounded, in Cranelift or Pulley interpreter mode).
//! - Every `rustc` call is counted for the provenance ledger and deterministically cleans up all
//!   temporary files.

pub mod anti_hack;
pub mod compiler;
/// Phase I expression DSL (retired sketch bank). Behind `legacy-phase1`.
#[cfg(feature = "legacy-phase1")]
pub mod dsl;
pub mod haec_std;
pub mod library;
pub mod tasks;
pub mod unconstrained;

pub use anti_hack::{
    Ks8AuditOptions, Ks8AuditResult, Ks8Violation, Ks8ViolationKind, check_rust_source_ks8,
    check_rust_source_ks8_with_options,
};
pub use compiler::{
    CompileJob, CompileMode, CompileOutput, RustcWasmCompiler, StructuredDiagnostic,
    parse_rustc_json_diagnostics,
};
#[cfg(feature = "legacy-phase1")]
pub use dsl::{BinOp, DslExpr, DslProgram, FoldOp, UnOp, emit_rust_scalar4, emit_rust_slice};
pub use haec_std::{HaecStdAddOutcome, HaecStdCrate, HaecStdManifest, HaecStdModuleEntry};
pub use library::{SkillLibrary, SkillRecord};
pub use tasks::{
    DuelOutcome, SkillFamily, SvsEvalReport, SvsTask, WasmExecutor, build_svs_suite,
    verify_candidate_with_falsifier,
};
pub use unconstrained::{
    AbiHarness, HiddenCaseGenerator, TaskInput, TaskOutput, UnconstrainedOracle,
    UnconstrainedRustTask, VerificationReport, verify_unconstrained_solution,
    wrap_unconstrained_solution,
};
