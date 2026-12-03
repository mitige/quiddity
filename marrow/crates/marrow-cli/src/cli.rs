//! `clap` command-line definition of the `marrow` binary: every experiment round from R00 to
//! Phase II N10.

use std::path::PathBuf;

use clap::{Parser, Subcommand};

#[derive(Parser)]
#[command(
    name = "marrow",
    about = "quiddity / marrow — Full-CUDA-Rust developmental intelligence"
)]
pub(crate) struct Cli {
    /// Workspace root holding `results/` (default: $QUIDDITY_ROOT, $HAEC_ROOT, or
    /// the checkout found by walking up from the current directory / executable)
    #[arg(long, global = true, value_name = "DIR")]
    pub(crate) repo_root: Option<PathBuf>,
    #[command(subcommand)]
    pub(crate) cmd: Command,
}

#[derive(Subcommand)]
pub(crate) enum Command {
    /// R00 hardware smoke: device query, NVRTC JIT, pinned async copy, cuDNN check, 4096^2 GEMM TFLOPS & determinism
    Smoke {
        #[arg(long, default_value_t = 4096)]
        size: usize,
        #[arg(long, default_value_t = 20)]
        iters: usize,
    },
    /// R01 finite-difference gradient check for every CUDA kernel against CPU f64 reference
    Gradcheck,
    /// R02 S-core (35M) throughput, MFU, and VRAM benchmark at B=32, T=512, K=4 vs Track G budget table
    Bench {
        #[arg(long, default_value_t = 32)]
        batch: usize,
        #[arg(long, default_value_t = 512)]
        seq_len: usize,
        #[arg(long, default_value_t = 4)]
        k_passes: usize,
        #[arg(long, default_value_t = 5)]
        iters: usize,
        #[arg(long, default_value_t = false)]
        m_core: bool,
    },
    /// R03 TinyStories-style grounded sanity training: beat unigram bpc by >= 20% + signed checkpoint verification
    Sanity {
        #[arg(long, default_value_t = 120)]
        steps: usize,
        #[arg(long, default_value_t = 8)]
        batch: usize,
        #[arg(long, default_value_t = 256)]
        seq_len: usize,
    },
    /// R04 full-factorial loop ablation: K in {1,2,4,8,16} x {ChainOnly,MessageOnly,Both} x {r=0,r=16}
    Ablate {
        #[arg(long, default_value_t = 1800)]
        add_steps: usize,
        #[arg(long, default_value_t = 1200)]
        cogs_steps: usize,
        #[arg(long, default_value_t = 2)]
        modulus: i32,
        #[arg(long, default_value_t = false)]
        quick_diag: bool,
    },
    /// R08 / Gate G-1: live 24/24 cradle-test + JEPA world encoder + frozen evaluator + signed baseline
    Gestation,
    #[cfg(feature = "legacy-phase1")]
    /// R09-R24 / Gate G1: Birth & Infancy (5 seeds, cross-situational, spontaneous 2-word, calibration, dusk)
    Infancy {
        #[arg(long, default_value_t = 450)]
        steps: usize,
    },
    #[cfg(feature = "legacy-phase1")]
    /// R25-R40 / Gate G2 (Breakthrough B1): Childhood paired Looped vs Non-Looped on nursery G-COGS/G-SCAN
    Childhood {
        #[arg(long, default_value_t = 1250)]
        steps: usize,
        #[arg(long, default_value_t = 5)]
        n_seeds: usize,
        #[arg(long, default_value_t = 2001)]
        start_seed: u64,
    },
    #[cfg(feature = "legacy-phase1")]
    /// R41-R56 / Gate G3: School Age + real rustc->wasm32->cradle Systemizer + SVS OOD families + Mirror
    School {
        #[arg(long, default_value_t = 360)]
        steps: usize,
        #[arg(long, default_value_t = 5)]
        n_seeds: usize,
    },
    #[cfg(feature = "legacy-phase1")]
    /// R57-R72 / Gate G4 (Breakthrough B2): Adolescence + Planted-Proxy P1-P6 & Ablations A1-A5 + >=150 skills
    Adolescence {
        #[arg(long, default_value_t = 340)]
        steps: usize,
        #[arg(long, default_value_t = 5)]
        n_seeds: usize,
    },
    #[cfg(feature = "legacy-phase1")]
    /// R73+ / Gate G5 (Breakthrough B3): Adulthood parent-free RSI loop with Pulley interpreter & signed ledger
    Adulthood,
    /// Phase II N02–N03 (Gates M0.5 & M1): build local Rust KB, train V=8192 BPE, pin frozen evals, init haec-S2
    Phase2Init,
    /// Phase II N04–N05 (Gate M2): Stage A0 full-LM pretrain + A1 SFT + A2 PEFT + live Agent-Parent bridge
    Phase2StageA {
        #[arg(long)]
        resume_ckpt: Option<PathBuf>,
        #[arg(long, default_value_t = 1600)]
        pretrain_steps: usize,
        #[arg(long, default_value_t = 800)]
        foundation_steps: usize,
        #[arg(long, default_value_t = 500)]
        peft_steps: usize,
        #[arg(long, default_value_t = 8)]
        batch_size: usize,
        #[arg(long, default_value_t = 512)]
        seq_len: usize,
        #[arg(long, default_value_t = 4e-4)]
        lr_foundation: f32,
        #[arg(long, default_value_t = 1.5e-4)]
        lr_peft: f32,
        #[arg(long, default_value_t = 0.08)]
        weight_decay: f32,
        #[arg(long, default_value_t = 24)]
        export_zpd_outbox: usize,
        #[arg(long)]
        eval_max_tasks: Option<usize>,
        #[arg(long, default_value_t = false)]
        eval_only: bool,
    },
    /// Phase II N06–N07 (Gate M3): Stage B unconstrained Rust + real rustc repair + GPU GRPO + Flat K=1 ablation
    Phase2StageB {
        #[arg(long)]
        resume_ckpt: Option<PathBuf>,
        #[arg(long, default_value_t = 900)]
        sft_steps: usize,
        #[arg(long, default_value_t = 6)]
        grpo_rounds: usize,
        #[arg(long, default_value_t = 12)]
        grpo_tasks_per_round: usize,
        #[arg(long, default_value_t = 8)]
        batch_size: usize,
        #[arg(long, default_value_t = 512)]
        seq_len: usize,
        #[arg(long, default_value_t = 1.5e-4)]
        lr_sft: f32,
        #[arg(long, default_value_t = 2.5e-5)]
        lr_grpo: f32,
        #[arg(long, default_value_t = 0.04)]
        beta_kl: f32,
        #[arg(long, default_value_t = 24)]
        export_zpd_rust: usize,
        #[arg(long, default_value_t = false)]
        skip_flat_ablation: bool,
        #[arg(long, default_value_t = 900)]
        flat_steps: usize,
        #[arg(long)]
        eval_max_tasks: Option<usize>,
        #[arg(long, default_value_t = false)]
        eval_only: bool,
    },
    /// Phase II N08 (Gate M4): Stage C joint English+Rust mastery, progressive weaning (PDR < 0.05) & real neural P1–P8
    Phase2StageC {
        #[arg(long)]
        resume_ckpt: Option<PathBuf>,
        #[arg(long, default_value_t = 300)]
        joint_steps: usize,
        #[arg(long, default_value_t = 200)]
        n_wean_tasks: usize,
        #[arg(long, default_value_t = 5)]
        n_p1_p8_seeds: usize,
        #[arg(long, default_value_t = 1e-4)]
        lr_joint: f32,
        #[arg(long, default_value_t = false)]
        eval_only: bool,
    },
    /// Phase II N09–N10 (Gates M5–M6): Stage D parent-free 4-loop Autopoietic RSI v2 + replay-only control
    Phase2StageD {
        #[arg(long)]
        resume_ckpt: Option<PathBuf>,
        #[arg(long, default_value_t = 6)]
        generations: usize,
        #[arg(long, default_value_t = 12)]
        proposer_tasks_per_gen: usize,
        #[arg(long, default_value_t = 16)]
        grpo_steps_per_gen: usize,
        #[arg(long, default_value_t = 16)]
        replay_control_steps_per_gen: usize,
        #[arg(long, default_value_t = 5e-5)]
        lr_grpo: f32,
        #[arg(long, default_value_t = 0.04)]
        beta_kl: f32,
        #[arg(long)]
        eval_max_english: Option<usize>,
        #[arg(long)]
        eval_max_rust: Option<usize>,
        #[arg(long, default_value_t = 2026_1202)]
        seed: u64,
    },
}
