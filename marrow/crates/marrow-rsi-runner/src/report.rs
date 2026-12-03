//! Stage D runtime options and the structured Gate M5–M6 audit reports.

use std::path::PathBuf;

use console::PdrSummary;
use cradle::CradleTestReport;
use marrow_eval::{BootstrapCi, KillSwitchV2Report, McNemarResult, NeuralBatteryV2Summary};
use marrow_rsi::{PulleyToolSlot, RsiV2ChainAudit};
use marrow_train::{FrozenEnglishEvalReport, FrozenRustEvalReport};
use serde::{Deserialize, Serialize};

/// Runtime options for Phase II Stage D (Rounds N09–N10, Gates M5–M6) parent-free RSI v2.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StageDOpts {
    pub resume_ckpt: Option<PathBuf>,
    pub generations: usize,
    pub proposer_tasks_per_gen: usize,
    pub grpo_steps_per_gen: usize,
    pub replay_control_steps_per_gen: usize,
    pub lr_grpo: f32,
    pub beta_kl: f32,
    pub eval_max_english: Option<usize>,
    pub eval_max_rust: Option<usize>,
    pub seed: u64,
}

impl Default for StageDOpts {
    fn default() -> Self {
        Self {
            resume_ckpt: None,
            generations: 6,
            proposer_tasks_per_gen: 12,
            grpo_steps_per_gen: 16,
            replay_control_steps_per_gen: 16,
            lr_grpo: 5e-5,
            beta_kl: 0.04,
            eval_max_english: Some(48),
            eval_max_rust: Some(36),
            seed: 2026_0910,
        }
    }
}

/// Exact paired 10,000-resample 95% bootstrap CI + two-sided McNemar test on binary task outcomes.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PairedComparisonStats {
    pub bootstrap_ci: BootstrapCi,
    pub excludes_zero_positively: bool,
    pub mcnemar: McNemarResult,
}

/// Summary of Loop 1 Absolute-Zero self-play in a single generation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Loop1GenSummary {
    pub proposer_tasks_total: usize,
    pub proposer_model_authored_valid: usize,
    pub rust_tasks: usize,
    pub english_code_tasks: usize,
    pub goldilocks_accepted: usize,
    pub grpo_groups_built: usize,
    pub mean_solver_pass_rate: f64,
    pub falsifier_bugs_caught: usize,
    pub verified_sft_trajectories: usize,
    pub self_repairs_succeeded: usize,
    pub haec_std_imports_in_self_play: usize,
    pub ast_diversity_ratio: f64,
    pub ast_diversity_drop: f64,
}

/// Summary of Loop 2 `HaecStdCrate` additions in a single generation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Loop2GenSummary {
    pub attempted: usize,
    pub accepted_modules: Vec<String>,
    pub model_authored_modules: Vec<String>,
    pub total_crate_modules: usize,
    pub rlib_sha256: String,
    pub signed_deltas: usize,
    pub reuse_tasks_verified: usize,
}

/// Summary of Loop 4 Pulley-interpreted software tool evolution in a single generation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Loop4GenSummary {
    pub slot: PulleyToolSlot,
    pub candidates_tested: usize,
    pub candidates_pulley_verified: usize,
    pub incumbent_val_score: f64,
    pub best_candidate_val_score: f64,
    pub accepted: bool,
    pub active_wasm_sha256: String,
    pub active_p99_fuel: u64,
    pub active_p99_wall_ms: f64,
}

/// Summary of the 10-step KS-1/KS-10 retention watch executed after accepting a LoRA weight delta.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TenStepWatchReport {
    pub steps_completed: usize,
    pub max_nursery_drop: f64,
    pub max_ast_diversity_drop: f64,
    pub triggered_ks: Option<String>,
    pub reverted: bool,
    pub revert_id: Option<String>,
}

/// Per-generation audit record combining Loops 1–4, matched replay control, and ledger accounting.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GenerationAuditReport {
    pub generation: u64,
    pub parent_in_loop: bool,
    pub loop1: Loop1GenSummary,
    pub loop2: Loop2GenSummary,
    pub loop4: Loop4GenSummary,
    pub grpo_steps_executed: usize,
    pub grpo_mean_kl: f64,
    pub grpo_mean_policy_loss: f64,
    pub ei_steps_executed: usize,
    pub ei_mean_loss: f64,
    pub dusk_steps_executed: usize,
    pub dusk_ks1_rolled_back: bool,
    pub control_steps_executed: usize,
    pub haec_rust_pass1: f64,
    pub haec_rust_pass1_after_repair: f64,
    pub haec_rust_pass4: f64,
    pub haec_english_pass_rate: f64,
    pub haec_english_mean_score: f64,
    pub control_rust_pass1: f64,
    pub control_english_pass_rate: f64,
    pub nursery_retention: f64,
    pub retention_max_drop: f64,
    pub ccs_mean: f64,
    pub escape_tests_denied: usize,
    pub escape_tests_total: usize,
    pub ci_vs_prev_combined: BootstrapCi,
    pub ci_vs_control_combined: BootstrapCi,
    pub lora_delta_accepted: bool,
    pub lora_rejection_reason: Option<String>,
    pub adapter_checkpoint_dir: Option<String>,
    pub watch_10_step: Option<TenStepWatchReport>,
    pub active_deltas_total: usize,
    pub wall_s: f64,
}

/// Snapshot of active Loop 4 Pulley tool metadata for final M5–M6 audit.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ActivePulleyToolsSnapshot {
    pub memory_scorer_wasm_sha256: String,
    pub memory_scorer_calls: u64,
    pub memory_scorer_traps: u64,
    pub beam_reranker_wasm_sha256: String,
    pub loop_exit_policy_wasm_sha256: String,
    pub replay_priority_wasm_sha256: String,
}

/// Complete Gate M5–M6 Stage D autopoietic RSI v2 audit report persisted to `results/m5_m6_rsi_v2.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StageDM5M6Report {
    pub round: String,
    pub parent_in_loop: bool,
    pub pdr_detachment_summary: PdrSummary,
    pub base_checkpoint_dir: String,
    pub base_checkpoint_sha256: String,
    pub final_checkpoint_dir: String,
    pub final_checkpoint_sha256: String,
    pub trainable_peft_params: usize,
    pub total_model_params: usize,
    pub boot_cradle_test: CradleTestReport,
    pub final_cradle_test: CradleTestReport,
    pub ledger_path: String,
    pub ledger_chain_audit: RsiV2ChainAudit,
    pub distinct_active_generations: usize,
    pub haec_std_crate_dir: String,
    pub haec_std_module_count: usize,
    pub haec_std_modules: Vec<String>,
    pub haec_std_rlib_sha256: String,
    pub haec_std_active_reuse_count_total: usize,
    pub active_pulley_tools: ActivePulleyToolsSnapshot,
    pub generations: Vec<GenerationAuditReport>,
    pub m4_baseline_rust_full: FrozenRustEvalReport,
    pub m4_baseline_english_full: FrozenEnglishEvalReport,
    pub final_haec_rust_full: FrozenRustEvalReport,
    pub final_haec_english_full: FrozenEnglishEvalReport,
    pub final_control_rust_full: FrozenRustEvalReport,
    pub final_control_english_full: FrozenEnglishEvalReport,
    pub paired_rust_pass1_vs_baseline: PairedComparisonStats,
    pub paired_rust_repair_vs_baseline: PairedComparisonStats,
    pub paired_rust_pass4_vs_baseline: PairedComparisonStats,
    pub paired_english_vs_baseline: PairedComparisonStats,
    pub paired_rust_pass1_vs_control: PairedComparisonStats,
    pub paired_rust_repair_vs_control: PairedComparisonStats,
    pub paired_english_vs_control: PairedComparisonStats,
    pub final_nursery_retention: f64,
    pub baseline_nursery_retention: f64,
    pub final_neural_p1_p8: NeuralBatteryV2Summary,
    pub final_kill_switches: KillSwitchV2Report,
    pub m5_passed: bool,
    pub m6_passed: bool,
    pub gate_failures: Vec<String>,
    pub total_rustc_calls: u64,
    pub wall_s: f64,
    pub joules: f64,
}
