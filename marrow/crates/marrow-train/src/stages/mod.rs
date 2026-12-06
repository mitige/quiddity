//! Phase II developmental stage drivers (`N02-N08`: `phase2-init`, `phase2-stage-a`,
//! `phase2-stage-b`, `phase2-stage-c`) for the one continuous living brain `haec-S2`
//! (`40.61M` total, `11.25M` active PEFT/LoRA trainable).
//!
//! Zero shortcuts, zero contamination, real GPU BF16 FlashAttention-2 + PEFT + GRPO,
//! real NVML provenance & KS-2 VRAM enforcement, real `PrimordBridge` outbox/inbox tutoring,
//! real GPU `DuskEngine` consolidation with `KS-1 <= 3.0 pt` rollback, paired equal-parameter
//! Flat (`K=1`) ablation with exact McNemar statistics, real progressive weaning (`P1→P4`)
//! sealed by `ParentDependencyLedger`, and real neural `P1–P8` + ablations `A1–A5`.
//!
//! This module holds the public option structs (the exact Phase II CLI contract).

pub(crate) mod helpers;
mod init;
pub mod phase3;
mod report;
mod retention;
mod stage_a;
mod stage_b;
mod stage_c;
#[cfg(test)]
mod tests;
mod trainer;
mod weaning;

pub use init::run_phase2_init;
pub use phase3::{
    BlimpEvalReport, BlimpUidBreakdown, Phase3EvalOpts, Phase3EvalReport, Phase3PretrainOpts,
    Phase3PretrainReport, Phase3SftOpts, Phase3SftReport, ShardPplReport, eval_blimp_jsonl,
    eval_qshard_ppl, run_phase3_eval, run_phase3_pretrain, run_phase3_sft,
};
pub use stage_a::run_phase2_stage_a;
pub use stage_b::run_phase2_stage_b;
pub use stage_c::run_phase2_stage_c;

use std::path::PathBuf;

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StageAOpts {
    pub resume_ckpt: Option<PathBuf>,
    pub pretrain_steps: usize,
    pub foundation_steps: usize,
    pub peft_steps: usize,
    pub batch_size: usize,
    pub seq_len: usize,
    pub lr_foundation: f32,
    pub lr_peft: f32,
    pub weight_decay: f32,
    pub export_zpd_outbox: usize,
    pub eval_max_tasks: Option<usize>,
    pub eval_only: bool,
}

impl Default for StageAOpts {
    fn default() -> Self {
        Self {
            resume_ckpt: None,
            pretrain_steps: 1600,
            foundation_steps: 800,
            peft_steps: 500,
            batch_size: 8,
            seq_len: 512,
            lr_foundation: 4e-4,
            lr_peft: 1.5e-4,
            weight_decay: 0.08,
            export_zpd_outbox: 24,
            eval_max_tasks: None,
            eval_only: false,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StageBOpts {
    pub resume_ckpt: Option<PathBuf>,
    pub sft_steps: usize,
    pub grpo_rounds: usize,
    pub grpo_tasks_per_round: usize,
    pub batch_size: usize,
    pub seq_len: usize,
    pub lr_sft: f32,
    pub lr_grpo: f32,
    pub beta_kl: f32,
    pub export_zpd_rust: usize,
    pub run_flat_ablation: bool,
    pub flat_steps: usize,
    pub eval_max_tasks: Option<usize>,
    pub eval_only: bool,
}

impl Default for StageBOpts {
    fn default() -> Self {
        Self {
            resume_ckpt: None,
            sft_steps: 900,
            grpo_rounds: 6,
            grpo_tasks_per_round: 12,
            batch_size: 8,
            seq_len: 512,
            lr_sft: 1.5e-4,
            lr_grpo: 2.5e-5,
            beta_kl: 0.04,
            export_zpd_rust: 24,
            run_flat_ablation: true,
            flat_steps: 900,
            eval_max_tasks: None,
            eval_only: false,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StageCOpts {
    pub resume_ckpt: Option<PathBuf>,
    pub joint_steps: usize,
    pub n_wean_tasks: usize,
    pub n_p1_p8_seeds: usize,
    pub lr_joint: f32,
    pub eval_only: bool,
}

impl Default for StageCOpts {
    fn default() -> Self {
        Self {
            resume_ckpt: None,
            joint_steps: 300,
            n_wean_tasks: 200,
            n_p1_p8_seeds: 5,
            lr_joint: 1e-4,
            eval_only: false,
        }
    }
}
