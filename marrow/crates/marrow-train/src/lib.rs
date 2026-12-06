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
pub mod shards;
mod stages;
#[cfg(test)]
mod tests;

pub use decode::generate::{
    generate_pass_k_batch, generate_with_rag, generate_with_rag_v3, inspect_outcome_with_mirror,
    record_outcome_to_bridge,
};
pub use decode::text::extract_rust_code_block;
pub use decode::{
    DEFAULT_REPETITION_PENALTY, DecodeOutcome, DecodeSettings, PulleyPassPolicyAdapter,
};
pub use dusk::GpuDuskConsolidator;
pub use eval::english::{
    CategoryBreakdown, FrozenEnglishEvalReport, FrozenEnglishTaskRecord, eval_frozen_english,
    eval_frozen_english_v3,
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
pub use marrow_nn::apply_repetition_and_ngram_penalty;
pub use shards::{
    DecontaminationIndex, QShardHeader, QShardReader, SourceShardStats, TokenizeShardsOpts,
    TokenizeShardsReport, run_tokenize_shards, tokenizer_structural_sha256,
};
pub use stages::{
    BlimpEvalReport, BlimpUidBreakdown, Phase3EvalOpts, Phase3EvalReport, Phase3PretrainOpts,
    Phase3PretrainReport, Phase3SftOpts, Phase3SftReport, ShardPplReport, StageAOpts, StageBOpts,
    StageCOpts, eval_blimp_jsonl, eval_qshard_ppl, run_phase2_init, run_phase2_stage_a,
    run_phase2_stage_b, run_phase2_stage_c, run_phase3_eval, run_phase3_pretrain, run_phase3_sft,
};
