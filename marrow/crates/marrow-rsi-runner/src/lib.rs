//! Phase II Stage D (Rounds N09–N10, Gates M5–M6) — 100% Real Parent-Free Autopoietic RSI v2.
//!
//! Executes ALL FOUR coupled RSI v2 loops on the real continuous `haec-S2` GPU `LoopedTransformer`
//! with:
//! - ZERO analytic toy formulas and ZERO external parent in the loop (`parent_in_loop = false`, Axiom A5)
//! - Strict boot verification of permanent detachment (`ParentDependencyLedger`) + live `24/24` `cradle-test`
//! - Matched replay-only control model loaded from the exact same M4 checkpoint (`freeze_base`)
//! - Loop 1: Absolute-Zero adversarial self-play (`Proposer` vs `Solver` vs independent-seed Pulley
//!   `Falsifier`) covering both pure Rust synthesis and Pulley-execution-grounded English code analysis
//! - Loop 2: Composable `#![no_std]` `HaecStdCrate` (`libhaec_std.rlib`) growth targeting >= 30 verified
//!   reusable modules across >= 5 generations, each validated via KS-8, `-D warnings`, Pulley consumer
//!   Falsifier, and >= 2 downstream Pulley-verified reuse tasks
//! - Loop 4: Live `WasmExecMode::PulleyInterpreter` software tool evolution across all 4 cognitive slots
//!   (`MemoryScorer`, `BeamReranker`, `LoopExitPolicy`, `ReplayPriority`), benchmarked live on held-in
//!   validation tasks and hot-swapped into live runtime loops
//! - Loop 3: Real GPU GRPO/RLOO LoRA deltas (`ΔW_t`, `forward_backward_grpo_bf16` with Shulman `k3`
//!   KL-anchor) + Expert Iteration + real GPU `DuskEngine` (`GpuDuskConsolidator` with active
//!   `PulleyReplayPriority`) + 10-step KS-1/KS-10 watch with automatic `TrainableSnapshot` restoration
//!   and founder-signed append-only `RsiV2LedgerRecord::Revert`
//! - Final Gate M5–M6 full untouched evaluation (120 `FrozenRustOodSuite` + 210 `FrozenEnglishSuite` +
//!   real neural `P1–P8` + `24/24` `cradle-test` + paired 10,000-resample 95% bootstrap CIs vs M4
//!   baseline and vs matched replay-only control + signed final BF16 checkpoint & verified ledger chain).

mod boot;
mod loop1;
mod loop2;
mod loop3;
mod loop4;
mod report;
mod stage_d;
#[cfg(test)]
mod tests;

pub use report::{
    ActivePulleyToolsSnapshot, GenerationAuditReport, Loop1GenSummary, Loop2GenSummary,
    Loop4GenSummary, PairedComparisonStats, StageDM5M6Report, StageDOpts, TenStepWatchReport,
};
pub use stage_d::run_phase2_stage_d;
