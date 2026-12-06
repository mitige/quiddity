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
        Command::TokenizeShards {
            input_jsonl,
            out_dir,
            prefix,
            tokenizer,
            train_new_tokenizer,
            target_vocab,
            tok_sample_docs,
            tok_min_freq,
            blimp_jsonl,
            no_local_rust,
            val_frac,
            max_val_tokens,
            max_docs,
            max_tokens,
            min_doc_chars,
            seed,
        } => {
            let rep = marrow_train::run_tokenize_shards(
                repo_root,
                &marrow_train::TokenizeShardsOpts {
                    input_jsonl,
                    out_dir,
                    prefix,
                    tokenizer_path: tokenizer,
                    train_new_tokenizer,
                    target_vocab,
                    tok_sample_docs,
                    tok_min_freq,
                    blimp_jsonl,
                    include_local_rust: !no_local_rust,
                    val_frac,
                    max_val_tokens,
                    max_docs,
                    max_tokens,
                    min_doc_chars,
                    seed,
                },
            )?;
            println!("{}", serde_json::to_string_pretty(&rep)?);
            Ok(())
        }
        Command::Phase3Pretrain {
            arch,
            resume_ckpt,
            tokenizer,
            train_shard,
            val_shard,
            save_dir,
            steps,
            batch_size,
            seq_len,
            grad_accum,
            optimizer,
            muon_lr,
            adamw_lr,
            min_lr_ratio,
            weight_decay,
            grad_clip,
            lr_schedule,
            warmup_steps,
            decay_frac,
            k_start,
            k_min,
            k_max,
            k_ramp_frac,
            k_eval,
            bptt_cap,
            deep_sup_weight,
            engram_buckets,
            engram_lr,
            engram_no_canon,
            val_every,
            val_batches,
            save_every,
            log_every,
            pass_checkpoint,
            restore_best_val,
            seed,
        } => {
            let _ = marrow_train::run_phase3_pretrain(
                repo_root,
                marrow_train::Phase3PretrainOpts {
                    arch,
                    resume_ckpt,
                    tokenizer_path: tokenizer,
                    train_shard,
                    val_shard,
                    save_dir,
                    steps,
                    batch_size,
                    seq_len,
                    grad_accum,
                    optimizer,
                    muon_lr,
                    adamw_lr,
                    min_lr_ratio,
                    weight_decay,
                    grad_clip,
                    lr_schedule,
                    warmup_steps,
                    decay_frac,
                    k_start,
                    k_min,
                    k_max,
                    k_ramp_frac,
                    k_eval,
                    bptt_cap,
                    deep_sup_weight,
                    engram_buckets,
                    engram_lr,
                    engram_use_canon: !engram_no_canon,
                    val_every,
                    val_batches,
                    save_every,
                    log_every,
                    pass_checkpoint,
                    restore_best_val,
                    seed,
                },
            )?;
            Ok(())
        }
        Command::Phase3Sft {
            resume_ckpt,
            save_dir,
            smoltalk_jsonl,
            smoltalk_max,
            blimp_jsonl,
            replay_shard,
            replay_frac,
            pillars_per_cat,
            dyn_reading,
            pragmatics_boost,
            rust_count,
            nursery_count,
            steps,
            batch_size,
            seq_len,
            grad_accum,
            optimizer,
            muon_lr,
            adamw_lr,
            engram_lr,
            weight_decay,
            grad_clip,
            k_min,
            k_max,
            deep_sup_weight,
            val_every,
            val_batches,
            restore_best_val,
            peft_only,
            seed,
        } => {
            let _ = marrow_train::run_phase3_sft(
                repo_root,
                marrow_train::Phase3SftOpts {
                    resume_ckpt,
                    save_dir,
                    smoltalk_jsonl,
                    smoltalk_max,
                    blimp_jsonl,
                    replay_shard,
                    replay_frac,
                    pillars_per_cat,
                    dyn_reading,
                    pragmatics_boost,
                    rust_count,
                    nursery_count,
                    steps,
                    batch_size,
                    seq_len,
                    grad_accum,
                    optimizer,
                    muon_lr,
                    adamw_lr,
                    engram_lr,
                    weight_decay,
                    grad_clip,
                    k_min,
                    k_max,
                    deep_sup_weight,
                    val_every,
                    val_batches,
                    restore_best_val,
                    peft_only,
                    seed,
                },
            )?;
            Ok(())
        }
        Command::Phase3Eval {
            ckpt_dir,
            out_json,
            val_shard,
            val_batches,
            val_batch_size,
            val_seq_len,
            blimp_jsonl,
            blimp_max_per_uid,
            blimp_batch_size,
            eval_english,
            max_english,
            loopcd_alpha,
            loopcd_early_pass,
            loopcd_beta,
            eval_rust,
            max_rust,
            rust_repair_turns,
            eval_p1_p8,
            p1_p8_seeds,
            eval_nursery,
            k_passes,
            max_new_tokens,
            seed,
        } => {
            let _ = marrow_train::run_phase3_eval(
                repo_root,
                marrow_train::Phase3EvalOpts {
                    ckpt_dir,
                    out_json,
                    val_shard,
                    val_batches,
                    val_batch_size,
                    val_seq_len,
                    blimp_jsonl,
                    blimp_max_per_uid,
                    blimp_batch_size,
                    eval_english,
                    max_english,
                    loopcd_alpha,
                    loopcd_early_pass,
                    loopcd_beta,
                    eval_rust,
                    max_rust,
                    rust_repair_turns,
                    eval_p1_p8,
                    p1_p8_seeds,
                    eval_nursery,
                    k_passes,
                    max_new_tokens,
                    seed,
                },
            )?;
            Ok(())
        }
    }
}
