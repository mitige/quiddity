//! Phase II high-density, zero-contamination curriculum engine.
//!
//! Pure CPU data for `haec-S2` training, with no GPU dependency:
//! 1. The dialogue schema (`DialogueTurn`, `DialogueExample`), special-token encoding with
//!    assistant-only loss masking and fixed-shape batch packing (`PackedBatch`).
//! 2. Frontier-authored JSONL seed datasets (`load_seed_jsonl`, `load_all_seed_datasets`) and
//!    containment-verified `PrimordBridge` `primord_inbox/` on-policy GKD corrections.
//! 3. Procedural adult English mastery across all 8 foundational pillars (causal/counterfactual
//!    chains, formal logic & quantifiers, grounded reading comprehension & real `LocalRagEngine`
//!    `<retrieve>` synthesis, argument critique & summarization, multi-turn clarification,
//!    register control, Axiom A4 calibrated refusal, and KS-9 anti-sycophancy refutation).
//! 4. Grounded `nursery` retention dialogues (`generate_gcogs_episodes` +
//!    `generate_pragmatics_episodes`) for `DuskEngine` `KS-1 <= 3.0 pt` continuity.
//! 5. Unconstrained `#![no_std]` and pure `std`/`alloc` Rust engineering across 12 algorithmic
//!    & systems paradigms, plus authentic multi-turn compiler-error repair backed by parallel
//!    host `rustc --target=wasm32-unknown-unknown --error-format=json` compilation.
//! 6. Disjoint-seed held-in ZPD English probes and executable held-in GRPO `UnconstrainedRustTask`
//!    generators for live GPU RL in Stages B & D.
//!
//! Strictly zero contamination: never reads or references any frozen evaluation suite.

mod builders;
mod dialogue;
mod english;
mod heldin;
mod nursery_retention;
mod pretrain;
mod rust;
mod seeds;
#[cfg(test)]
mod tests;

pub use builders::{curriculum_category_counts, extract_code_block};
pub use dialogue::{
    DialogueExample, DialogueTurn, PackedBatch, encode_dialogue_full_lm, encode_dialogue_with_mask,
    pack_dialogue_batches, pack_encoded_sequences, pack_full_lm_batches,
};
pub use english::generate_procedural_english;
pub use english::reading::generate_dynamic_reading_comprehension;
pub use heldin::{generate_heldin_grpo_rust_tasks, generate_heldin_zpd_english_probes};
pub use nursery_retention::generate_nursery_retention_dialogues;
pub use pretrain::{collect_pretrain_source_paths, load_pretrain_prose_and_code};
pub use rust::generate_procedural_rust;
pub use seeds::{
    load_all_seed_datasets, load_primord_inbox_after, load_primord_inbox_corrections,
    load_seed_jsonl,
};
