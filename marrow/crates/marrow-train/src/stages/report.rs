//! Structured JSON report types written by the stage drivers.

use std::collections::BTreeMap;

use console::PdrSummary;
use cradle::CradleTestReport;
use marrow_dusk::DuskReport;
use marrow_eval::{FrozenEvalManifest, KillSwitchV2Report, McNemarResult, NeuralBatteryV2Summary};
use serde::{Deserialize, Serialize};

use crate::{FrozenEnglishEvalReport, FrozenRustEvalReport};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct Phase2InitReport {
    pub(crate) round: String,
    pub(crate) kb_path: String,
    pub(crate) kb_builtin_marrow_docs: usize,
    pub(crate) kb_extra_seed_docs: usize,
    pub(crate) kb_total_dedup_docs: usize,
    pub(crate) tokenizer_path: String,
    pub(crate) tokenizer_vocab_size: usize,
    pub(crate) tokenizer_active_vocab_size: usize,
    pub(crate) tokenizer_sha256: String,
    pub(crate) tokenizer_corpus_docs: usize,
    pub(crate) tokenizer_roundtrip_ok: bool,
    pub(crate) tokenizer_indent4_single_token: bool,
    pub(crate) tokenizer_gpt_boundary_ok: bool,
    pub(crate) frozen_eval_manifest_path: String,
    pub(crate) frozen_eval_manifest: FrozenEvalManifest,
    pub(crate) model_name: String,
    pub(crate) total_params: usize,
    pub(crate) peft_trainable_params: usize,
    pub(crate) init_checkpoint_dir: String,
    pub(crate) init_checkpoint_sha256: String,
    pub(crate) init_checkpoint_verified_strict: bool,
    pub(crate) cradle_escape_report: CradleTestReport,
    pub(crate) peak_vram_mib: f64,
    pub(crate) wall_s: f64,
    pub(crate) joules: f64,
    pub(crate) gates_m0_5_m1_passed: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct TrainingPhaseStats {
    pub(crate) phase: String,
    pub(crate) steps: usize,
    pub(crate) trainable_params: usize,
    pub(crate) total_params: usize,
    pub(crate) batch_size: usize,
    pub(crate) seq_len: usize,
    pub(crate) batches_available: usize,
    pub(crate) tokens_seen: usize,
    pub(crate) initial_loss: f64,
    pub(crate) final_loss: f64,
    pub(crate) mean_loss_last_25: f64,
    #[serde(default)]
    pub(crate) initial_val_loss: Option<f64>,
    #[serde(default)]
    pub(crate) best_val_loss: Option<f64>,
    #[serde(default)]
    pub(crate) best_val_step: Option<usize>,
    #[serde(default)]
    pub(crate) final_val_loss: Option<f64>,
    #[serde(default)]
    pub(crate) restored_best_val: bool,
    pub(crate) max_grad_norm: f64,
    pub(crate) peak_vram_mib: f64,
    pub(crate) wall_s: f64,
    pub(crate) tokens_per_sec: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct StageAReport {
    pub(crate) round: String,
    pub(crate) resume_ckpt: String,
    pub(crate) saved_ckpt: Option<String>,
    pub(crate) saved_adapter_ckpt: Option<String>,
    pub(crate) total_params: usize,
    pub(crate) peft_trainable_params: usize,
    pub(crate) pretrain_raw_chunks: usize,
    pub(crate) curriculum_counts: BTreeMap<String, usize>,
    pub(crate) inbox_corrections_loaded: usize,
    pub(crate) pretrain_stats: Option<TrainingPhaseStats>,
    pub(crate) foundation_stats: Option<TrainingPhaseStats>,
    pub(crate) peft_stats: Option<TrainingPhaseStats>,
    pub(crate) dusk_report: Option<DuskReport>,
    pub(crate) zpd_outbox_exported: usize,
    pub(crate) nursery_retention_acc: f64,
    pub(crate) english_eval: FrozenEnglishEvalReport,
    pub(crate) peak_vram_mib: f64,
    pub(crate) wall_s: f64,
    pub(crate) joules: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct GrpoPhaseStats {
    pub(crate) rounds: usize,
    pub(crate) tasks_attempted: usize,
    pub(crate) total_candidates_evaluated: usize,
    pub(crate) groups_updated: usize,
    pub(crate) groups_skipped_degenerate: usize,
    pub(crate) ks8_violations_penalized: usize,
    pub(crate) candidates_compiled: usize,
    pub(crate) candidates_passed_all: usize,
    pub(crate) mean_falsifier_pass_rate: f64,
    pub(crate) mean_reward: f64,
    pub(crate) mean_kl: f64,
    pub(crate) mean_policy_loss: f64,
    pub(crate) ei_verified_trajectories: usize,
    pub(crate) ei_sft_steps: usize,
    pub(crate) english_replay_steps: usize,
    pub(crate) wall_s: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct FlatAblationReport {
    pub(crate) flat_model_name: String,
    pub(crate) flat_total_params: usize,
    pub(crate) flat_trainable_params: usize,
    pub(crate) haec_total_params: usize,
    pub(crate) haec_trainable_params: usize,
    pub(crate) param_parity_ok: bool,
    pub(crate) flat_train_stats: TrainingPhaseStats,
    pub(crate) flat_rust_eval: FrozenRustEvalReport,
    pub(crate) mcnemar_pass1: McNemarResult,
    pub(crate) mcnemar_pass4: McNemarResult,
    pub(crate) mcnemar_pass1_after_repair: McNemarResult,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct StageBReport {
    pub(crate) round: String,
    pub(crate) resume_ckpt: String,
    pub(crate) saved_ckpt: Option<String>,
    pub(crate) saved_adapter_ckpt: Option<String>,
    pub(crate) total_params: usize,
    pub(crate) peft_trainable_params: usize,
    pub(crate) curriculum_counts: BTreeMap<String, usize>,
    pub(crate) inbox_corrections_loaded: usize,
    pub(crate) sft_stats: Option<TrainingPhaseStats>,
    pub(crate) grpo_stats: Option<GrpoPhaseStats>,
    pub(crate) dusk_report: Option<DuskReport>,
    pub(crate) zpd_rust_exported: usize,
    pub(crate) nursery_retention_acc: f64,
    pub(crate) rust_eval: FrozenRustEvalReport,
    pub(crate) english_retention_eval: FrozenEnglishEvalReport,
    pub(crate) flat_ablation: Option<FlatAblationReport>,
    pub(crate) rustc_calls_total: u64,
    pub(crate) peak_vram_mib: f64,
    pub(crate) wall_s: f64,
    pub(crate) joules: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct WeaningPhaseSummary {
    pub(crate) phase: String,
    pub(crate) total: usize,
    pub(crate) passed_autonomous: usize,
    pub(crate) passed_with_socratic_hint: usize,
    pub(crate) passed_with_gold_correction: usize,
    pub(crate) failed: usize,
    pub(crate) autonomous_pass_rate: f64,
    pub(crate) total_pass_rate: f64,
    pub(crate) pdr: f64,
    pub(crate) pdr_ci_low: f64,
    pub(crate) pdr_ci_high: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct StageCReport {
    pub(crate) round: String,
    pub(crate) resume_ckpt: String,
    pub(crate) saved_ckpt: Option<String>,
    pub(crate) saved_adapter_ckpt: Option<String>,
    pub(crate) total_params: usize,
    pub(crate) peft_trainable_params: usize,
    pub(crate) joint_polish_stats: Option<TrainingPhaseStats>,
    pub(crate) dusk_report: Option<DuskReport>,
    pub(crate) weaning_already_detached_before_run: bool,
    pub(crate) per_phase_weaning: Vec<WeaningPhaseSummary>,
    pub(crate) final_phase_p4_pdr: f64,
    pub(crate) final_phase_p4_pdr_ci_low: f64,
    pub(crate) final_phase_p4_pdr_ci_high: f64,
    pub(crate) ledger_pdr_summary: PdrSummary,
    pub(crate) ledger_verified_entries: usize,
    pub(crate) neural_p1_p8: NeuralBatteryV2Summary,
    pub(crate) english_eval: FrozenEnglishEvalReport,
    pub(crate) rust_eval: FrozenRustEvalReport,
    pub(crate) nursery_retention_acc: f64,
    pub(crate) cradle_escape_report: CradleTestReport,
    pub(crate) kill_switches_v2: KillSwitchV2Report,
    pub(crate) rustc_calls_total: u64,
    pub(crate) peak_vram_mib: f64,
    pub(crate) wall_s: f64,
    pub(crate) joules: f64,
}
