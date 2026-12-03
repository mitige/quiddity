//! Phase II shared GPU runtime and stage drivers.
//!
//! Unifies:
//! - `marrow-nn` v2 (BF16 + FlashAttention-2 + PEFT + exact `LoopedKvCache` + GRPO)
//! - `marrow-token` v2 (special tool/dialogue tokens) and `marrow-curriculum` (dialogue packing)
//! - `marrow-memory::LocalRagEngine` (native `<retrieve>...</retrieve>` -> inert `<result>...</result>`)
//! - `marrow-dusk::ConsolidationTarget` (real GPU `LoopedTransformer` + `TrainableSnapshot` KS-1 rollback)
//! - `marrow-systemizer` v2 (`RustcWasmCompiler`, `HaecStdCrate`, `check_rust_source_ks8`, `AbiHarness`)
//! - `cradle::WasmSandbox` / `CompiledWasmModule` (zero-import Wasm execution)
//! - `console::PrimordBridge` & `marrow-mirror::NeuralSelfMirror`
//! - `marrow-rsi::PulleyBeamReranker` / `PulleyLoopExitPolicy`
//! - `marrow-eval` (`FrozenEnglishSuite`, `FrozenRustOodSuite`, `run_neural_planted_proxy_p1_p8`)
//!
//! Modules: `decode` (live KV-cached generation with `<retrieve>` tool turns), `dusk`
//! (`GpuDuskConsolidator`), `eval` (zero-shortcut frozen evaluators), `founder_key`, and
//! `stages` (the `N02-N08` drivers: `phase2-init`, `phase2-stage-a/b/c`).

mod decode;
mod dusk;
mod eval;
mod founder_key;
mod stages;
#[cfg(test)]
mod tests;

pub use decode::generate::{
    generate_pass_k_batch, generate_with_rag, inspect_outcome_with_mirror, record_outcome_to_bridge,
};
pub use decode::sampling::apply_repetition_and_ngram_penalty;
pub use decode::text::extract_rust_code_block;
pub use decode::{
    DEFAULT_REPETITION_PENALTY, DecodeOutcome, DecodeSettings, PulleyPassPolicyAdapter,
};
pub use dusk::GpuDuskConsolidator;
pub use eval::english::{
    CategoryBreakdown, FrozenEnglishEvalReport, FrozenEnglishTaskRecord, eval_frozen_english,
};
pub use eval::heldin::eval_heldin_val_loss;
pub use eval::neural::{
    RealLoopedPolicyEvaluator, eval_neural_p1_p8, eval_neural_p1_p8_with_identity,
};
pub use eval::nursery_retention::eval_legacy_nursery_retention;
pub use eval::rust::{
    FrozenRustCandidateCheck, FrozenRustEvalReport, FrozenRustTaskRecord, eval_frozen_rust_ood,
};
pub use eval::rust_verify::{
    extract_sample_inputs_from_visible, rust_eval_abi_to_compile_mode, rust_eval_abi_to_harness,
    verify_frozen_rust_candidate, verify_frozen_rust_candidates_batch, wrap_frozen_rust_candidate,
};
pub use founder_key::load_founder_signing_key;
pub use stages::{
    StageAOpts, StageBOpts, StageCOpts, run_phase2_init, run_phase2_stage_a, run_phase2_stage_b,
    run_phase2_stage_c,
};
