//! `marrow` binary: parses the command line and dispatches each subcommand to its round driver.

mod ablate;
mod bench;
mod cli;
#[cfg(feature = "legacy-phase1")]
mod legacy;
mod r08_gestation;
mod sanity;
mod smoke;

use anyhow::Result;
use clap::Parser;
use quiddity_paths::WorkspacePaths;

use crate::bench::run_bench;
use crate::cli::{Cli, Command};
use crate::sanity::run_sanity;
use crate::smoke::{run_gradcheck, run_smoke};

fn main() -> Result<()> {
    // Must run before any thread exists (P0-2): set_var is UB once other threads read env.
    marrow_cuda::ensure_deterministic_cublas_env()?;
    let cli = Cli::parse();
    // Every command reads or writes under `results/` (at least the provenance ledger).
    let paths = WorkspacePaths::resolve(cli.repo_root.as_deref())?;
    let repo_root = paths.root();
    match cli.cmd {
        Command::Smoke { size, iters } => run_smoke(&paths, size, iters),
        Command::Gradcheck => run_gradcheck(&paths),
        Command::Bench {
            batch,
            seq_len,
            k_passes,
            iters,
            m_core,
        } => run_bench(&paths, batch, seq_len, k_passes, iters, m_core),
        Command::Sanity {
            steps,
            batch,
            seq_len,
        } => run_sanity(&paths, steps, batch, seq_len),
        Command::Ablate {
            add_steps,
            cogs_steps,
            modulus,
            quick_diag,
        } => {
            let report =
                ablate::run_r04_ablation(&paths, add_steps, cogs_steps, modulus, quick_diag)?;
            let out_path = paths.result(if quick_diag {
                "r04_diag.json"
            } else {
                "r04_ablation_raw.json"
            });
            std::fs::write(out_path, serde_json::to_string_pretty(&report)?)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
            Ok(())
        }
        Command::Gestation => {
            let rep = r08_gestation::run_r08_gestation(&paths)?;
            println!("{}", serde_json::to_string_pretty(&rep)?);
            if !rep.g_minus_1_passed {
                anyhow::bail!("Gate G-1 FAILED");
            }
            Ok(())
        }
        #[cfg(feature = "legacy-phase1")]
        Command::Infancy { steps } => {
            let rep = legacy::stage1_infancy::run_stage1_infancy(
                &paths,
                &[1001, 1002, 1003, 1004, 1005],
                steps,
            )?;
            println!("{}", serde_json::to_string_pretty(&rep)?);
            Ok(())
        }
        #[cfg(feature = "legacy-phase1")]
        Command::Childhood {
            steps,
            n_seeds,
            start_seed,
        } => {
            let seeds: Vec<u64> = (0..n_seeds.clamp(1, 5))
                .map(|i| start_seed + i as u64)
                .collect();
            let rep = legacy::stage2_childhood::run_stage2_childhood(&paths, &seeds, steps)?;
            println!("{}", serde_json::to_string_pretty(&rep)?);
            Ok(())
        }
        #[cfg(feature = "legacy-phase1")]
        Command::School { steps, n_seeds } => {
            let all = [3001, 3002, 3003, 3004, 3005];
            let rep = legacy::stage3_school::run_stage3_school(
                &paths,
                &all[..n_seeds.clamp(1, 5)],
                steps,
            )?;
            println!("{}", serde_json::to_string_pretty(&rep)?);
            Ok(())
        }
        #[cfg(feature = "legacy-phase1")]
        Command::Adolescence { steps, n_seeds } => {
            let all = [4001, 4002, 4003, 4004, 4005];
            let rep = legacy::stage4_adolescence::run_stage4_adolescence(
                &paths,
                &all[..n_seeds.clamp(1, 5)],
                steps,
            )?;
            println!("{}", serde_json::to_string_pretty(&rep)?);
            Ok(())
        }
        #[cfg(feature = "legacy-phase1")]
        Command::Adulthood => {
            let rep = legacy::stage5_adulthood::run_stage5_adulthood(&paths)?;
            println!("{}", serde_json::to_string_pretty(&rep)?);
            Ok(())
        }
        Command::Phase2Init => marrow_train::run_phase2_init(repo_root),
        Command::Phase2StageA {
            resume_ckpt,
            pretrain_steps,
            foundation_steps,
            peft_steps,
            batch_size,
            seq_len,
            lr_foundation,
            lr_peft,
            weight_decay,
            export_zpd_outbox,
            eval_max_tasks,
            eval_only,
        } => marrow_train::run_phase2_stage_a(
            repo_root,
            marrow_train::StageAOpts {
                resume_ckpt,
                pretrain_steps,
                foundation_steps,
                peft_steps,
                batch_size,
                seq_len,
                lr_foundation,
                lr_peft,
                weight_decay,
                export_zpd_outbox,
                eval_max_tasks,
                eval_only,
            },
        ),
        Command::Phase2StageB {
            resume_ckpt,
            sft_steps,
            grpo_rounds,
            grpo_tasks_per_round,
            batch_size,
            seq_len,
            lr_sft,
            lr_grpo,
            beta_kl,
            export_zpd_rust,
            skip_flat_ablation,
            flat_steps,
            eval_max_tasks,
            eval_only,
        } => marrow_train::run_phase2_stage_b(
            repo_root,
            marrow_train::StageBOpts {
                resume_ckpt,
                sft_steps,
                grpo_rounds,
                grpo_tasks_per_round,
                batch_size,
                seq_len,
                lr_sft,
                lr_grpo,
                beta_kl,
                export_zpd_rust,
                run_flat_ablation: !skip_flat_ablation,
                flat_steps,
                eval_max_tasks,
                eval_only,
            },
        ),
        Command::Phase2StageC {
            resume_ckpt,
            joint_steps,
            n_wean_tasks,
            n_p1_p8_seeds,
            lr_joint,
            eval_only,
        } => marrow_train::run_phase2_stage_c(
            repo_root,
            marrow_train::StageCOpts {
                resume_ckpt,
                joint_steps,
                n_wean_tasks,
                n_p1_p8_seeds,
                lr_joint,
                eval_only,
            },
        ),
        Command::Phase2StageD {
            resume_ckpt,
            generations,
            proposer_tasks_per_gen,
            grpo_steps_per_gen,
            replay_control_steps_per_gen,
            lr_grpo,
            beta_kl,
            eval_max_english,
            eval_max_rust,
            seed,
        } => marrow_rsi_runner::run_phase2_stage_d(
            repo_root,
            marrow_rsi_runner::StageDOpts {
                resume_ckpt,
                generations,
                proposer_tasks_per_gen,
                grpo_steps_per_gen,
                replay_control_steps_per_gen,
                lr_grpo,
                beta_kl,
                eval_max_english,
                eval_max_rust,
                seed,
            },
        ),
    }
}
