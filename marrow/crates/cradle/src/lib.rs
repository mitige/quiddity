//! `cradle` — Zero-Escape Containment Layer (L1–L6) for the `quiddity` project.
//!
//! Provides defense-in-depth containment matching `spec/containment-zero-escape.md`:
//! - [`landlock_sandbox`]: Real Linux Landlock LSM (`landlock 0.4.8`, ABI V5/V6) + `PR_SET_NO_NEW_PRIVS`.
//! - [`seccomp_sandbox`]: Real Linux seccomp-BPF allow-list filters (`seccompiler 0.5.0`, `x86_64`).
//! - [`wasm_sandbox`]: Hardened `wasmtime 51.0.0` zero-import pure-function runner with Cranelift
//!   and Pulley interpreter modes, plus triple time bounds (fuel + epoch + host wall clock).
//! - [`ledger`]: Founder-signed immutable baseline attestation + append-only hash-chained delta
//!   ledger + static containment policy gate.
//! - [`nixos_unit`]: NixOS 27.05 hardening module, `haec-trainer.service`, `haec-freeze.service`,
//!   and automated directive auditor.
//! - [`escape_tests`]: Full 24/24 genuine kernel/Wasm/integrity escape-test suite (`cradle-test`).

pub mod escape_tests;
pub mod landlock_sandbox;
pub mod ledger;
pub mod nixos_unit;
pub mod seccomp_sandbox;
pub mod wasm_sandbox;

pub use escape_tests::{CradleTestReport, EscapeTestResult, run_all_24_escape_tests};
pub use landlock_sandbox::{
    LandlockConfig, LandlockReport, LandlockSandboxError, apply_landlock,
    probe_kernel_landlock_abi, set_no_new_privs,
};
pub use ledger::{
    BaselineAttestation, BaselineFileDigest, DeltaEntry, DeltaLedger, LedgerError,
    check_delta_containment_policy, generate_founder_signing_key,
};
pub use nixos_unit::{
    DirectiveCheck, HardeningAuditReport, audit_hardening_artifacts, generate_haec_freeze_unit,
    generate_haec_trainer_unit, generate_nixos_hardening_module,
};
pub use seccomp_sandbox::{
    SeccompProfile, SeccompSandboxError, apply_seccomp_child_sandbox, apply_seccomp_cuda_trainer,
    build_child_sandbox_filter, build_cuda_trainer_filter,
};
pub use wasm_sandbox::{
    CompiledWasmModule, WasmExecMode, WasmI64Output, WasmRunOutcome, WasmRunOutput, WasmSandbox,
    WasmSandboxConfig, WasmSandboxError,
};
