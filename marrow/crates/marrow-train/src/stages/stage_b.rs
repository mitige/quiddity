//! Rounds N06-N07 (gate M3): `run_phase2_stage_b`.

use std::collections::BTreeMap;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::Path;
use std::time::Instant;

use anyhow::{Context, Result, bail};
use console::PrimordBridge;
use cradle::{WasmSandbox, WasmSandboxConfig};
use marrow_cuda::CudaEnv;
use marrow_cuda::provenance::{ProvenanceLedger, ProvenanceSpan};
use marrow_curriculum::{
    DialogueExample, PackedBatch, curriculum_category_counts, generate_heldin_grpo_rust_tasks,
    generate_nursery_retention_dialogues, generate_procedural_english, generate_procedural_rust,
    load_primord_inbox_corrections, pack_dialogue_batches,
};
use marrow_dusk::DuskReport;
use marrow_eval::exact_mcnemar;
use marrow_kernels::KernelBank;
use marrow_mirror::NeuralSelfMirror;
use marrow_nn::{LoopedTransformer, save_adapter_checkpoint, save_bf16_checkpoint};
use marrow_systemizer::{RustcWasmCompiler, verify_unconstrained_solution};
use marrow_token::prompt::{HAEC_SYSTEM_PROMPT, format_prompt_for_inference};

use crate::stages::helpers::{
    build_equal_param_flat_config, check_nvml_vram_ks2, format_unconstrained_rust_prompt,
    load_dialogue_seeds, load_local_rag, load_signed_model_and_tokenizer,
    verify_frozen_manifest_if_present, write_pretty_json,
};
use crate::stages::report::{FlatAblationReport, GrpoPhaseStats, StageBReport, TrainingPhaseStats};
use crate::stages::retention::{
    build_english_retention_probes, build_memory_from_dialogues, run_gpu_dusk_consolidation,
};
use crate::stages::trainer::{run_bf16_lm_training_loop, run_stage_b_grpo};
use crate::{
    DecodeSettings, StageBOpts, eval_frozen_english, eval_frozen_rust_ood,
    eval_legacy_nursery_retention, generate_with_rag, inspect_outcome_with_mirror,
    load_founder_signing_key, record_outcome_to_bridge,
};

/// Executes Rounds `N06–N07` (Gate `M3`):
/// - Loads signed `haec_v2_m2_english` (SINGLE CONTINUOUS LIVING BRAIN!) + bundled tokenizer
///   + `LocalRagEngine`, freezes base (`11.25M` trainable PEFT/LoRA + gates + norms),
/// - **Phase B1 (PEFT SFT)**: Unconstrained Rust + real host `rustc 1.99.1 --error-format=json`
///   multi-turn repair curriculum (~70% Rust/repair/proptest + ~30% English replay, `K ∈ [4..=10]`,
///   `bptt_passes = k.min(6)`),
/// - **Phase B2 (Real Execution-Verified GPU GRPO / Expert Iteration)**:
///   Generates `4` autoregressive candidates per held-in task via `generate_pass_k_batch`,
///   compiles in parallel via `RustcWasmCompiler::compile_batch`, runs KS-8 + precompiled
///   `WasmSandbox` against hidden randomized Falsifier cases, computes exact execution reward &
///   `compute_grpo_advantages` (skipping degenerate groups), computes exact frozen reference
///   logprobs via `TrainableSnapshot` swap (zero extra VRAM!), runs `forward_backward_grpo_bf16`
///   (`beta_kl = opts.beta_kl`) + `adamw_step`, plus Expert Iteration clean SFT & English replay,
/// - Runs GPU `DuskEngine` consolidation with English & nursery retention probes (`KS-1 <= 3.0 pt`),
/// - Optional held-in ZPD Rust rollout + `rustc`/Falsifier export to `outbox.jsonl`,
/// - Evaluates `FrozenRustOodSuite` (all 120 unseen tasks, `pass@1`, `pass@4`, 3-turn repair,
///   `warnings_clean`, KS-8) + re-evaluates `FrozenEnglishSuite` (KS-1 continuity),
/// - Optional Paired Equal-Parameter Flat (`K=1`, `40.81M >= 40.61M`) ablation trained on the
///   exact same seed/batch order and evaluated on `FrozenRustOodSuite` with `exact_mcnemar`!
/// - Saves signed BF16 checkpoint `results/checkpoints/haec_v2_m3_rust/` + adapter + provenance.
pub fn run_phase2_stage_b(repo_root: &Path, opts: StageBOpts) -> Result<()> {
    let t_total = Instant::now();
    let env = CudaEnv::new(0).context("CUDA init in run_phase2_stage_b")?;
    let kb = KernelBank::new(&env).context("NVRTC KernelBank init in run_phase2_stage_b")?;
    let mut span = ProvenanceSpan::start("N06-N07", "phase2_stage_b", env.nvml.as_ref());

    verify_frozen_manifest_if_present(repo_root)?;
    let sk = load_founder_signing_key(repo_root)?;
    let vk = sk.verifying_key();

    let resume_dir = opts
        .resume_ckpt
        .clone()
        .unwrap_or_else(|| repo_root.join("results/checkpoints/haec_v2_m2_english"));
    let fallback_tok = repo_root.join("results/checkpoints/haec_v2_tokenizer.json");
    let (mut model, base_manifest, tok, tok_json) =
        load_signed_model_and_tokenizer(&resume_dir, &fallback_tok, &env, &kb, &vk)?;
    let total_params = model.total_param_count();
    model.freeze_base(&env)?;
    let peft_trainable_params = model.trainable_param_count();
    span.sample_vram();

    let (rag, kb_docs) = load_local_rag(repo_root)?;
    let inbox_dir = repo_root.join("results/primord_bridge/inbox");
    let events_dir = repo_root.join("results/primord_bridge/events");
    let inbox_corrections = load_primord_inbox_corrections(&inbox_dir)
        .context("failed to load verified PrimordBridge inbox corrections")?;
    let inbox_corrections_loaded = inbox_corrections.len();

    let wasm_tmp_dir = repo_root.join(format!("results/wasm_build_stage_b_{}", std::process::id()));
    let _ = fs::remove_dir_all(&wasm_tmp_dir);
    let compiler = RustcWasmCompiler::new(&wasm_tmp_dir)?;
    let sandbox = WasmSandbox::new(WasmSandboxConfig::cranelift())?;
    let calls_before = compiler.total_rustc_calls();

    // Build curriculum whenever training OR running the paired equal-param Flat ablation.
    let need_curriculum = !opts.eval_only || opts.run_flat_ablation;
    let mut curriculum_counts = BTreeMap::new();
    let mut sft_batches: Vec<PackedBatch> = Vec::new();
    let mut english_replay_batches: Vec<PackedBatch> = Vec::new();
    let mut seed_en_cache: Vec<DialogueExample> = Vec::new();
    let mut nursery_cache: Vec<DialogueExample> = Vec::new();
    let mut rust_all_examples: Vec<DialogueExample> = Vec::new();

    if need_curriculum {
        let (seed_en, seed_rs, _seed_other) = load_dialogue_seeds(repo_root)?;
        seed_en_cache = seed_en.clone();
        eprintln!(
            "[N06] Generating procedural Rust (480 algo + 240 real-rustc repair) with live rustc..."
        );
        let proc_rs = generate_procedural_rust(2026_0601, Some(&compiler), 480, 240);
        let proc_en_replay = generate_procedural_english(2026_0602, 45, &kb_docs);
        nursery_cache = generate_nursery_retention_dialogues(2026_0603, 60);

        // Construct ~70% Rust/repair/proptest + ~30% English replay dataset.
        let mut stage_b_examples = Vec::with_capacity(
            seed_rs.len() * 2
                + proc_rs.len()
                + inbox_corrections.len() * 4
                + seed_en.len()
                + proc_en_replay.len()
                + nursery_cache.len(),
        );
        stage_b_examples.extend(seed_rs.iter().cloned());
        stage_b_examples.extend(seed_rs.iter().cloned());
        stage_b_examples.extend(proc_rs.iter().cloned());
        for _ in 0..4 {
            stage_b_examples.extend(inbox_corrections.iter().cloned());
        }
        // Extra 2x upsample for verified Rust inbox corrections (on-policy GKD + compiler repair).
        for _ in 0..2 {
            stage_b_examples.extend(
                inbox_corrections
                    .iter()
                    .filter(|ex| ex.rust_code.is_some())
                    .cloned(),
            );
        }
        rust_all_examples.extend(seed_rs.iter().cloned());
        rust_all_examples.extend(proc_rs.iter().take(64).cloned());

        let mut en_replay_examples =
            Vec::with_capacity(seed_en.len() + proc_en_replay.len() + nursery_cache.len());
        en_replay_examples.extend(seed_en.iter().cloned());
        en_replay_examples.extend(proc_en_replay.iter().cloned());
        en_replay_examples.extend(nursery_cache.iter().cloned());

        // Mix ~30% English replay cleanly into Stage B SFT pool.
        let target_en_count = (stage_b_examples.len() * 3 / 7).min(en_replay_examples.len());
        stage_b_examples.extend(en_replay_examples.iter().take(target_en_count).cloned());

        curriculum_counts = curriculum_category_counts(&stage_b_examples);
        sft_batches = pack_dialogue_batches(
            &stage_b_examples,
            &tok,
            opts.batch_size,
            opts.seq_len,
            2026_0610,
        );
        english_replay_batches = pack_dialogue_batches(
            &en_replay_examples,
            &tok,
            opts.batch_size.min(4),
            opts.seq_len,
            2026_0615,
        );
    }

    let mut sft_stats: Option<TrainingPhaseStats> = None;
    let mut grpo_stats: Option<GrpoPhaseStats> = None;
    let mut dusk_report: Option<DuskReport> = None;

    if !opts.eval_only {
        // Phase B1: PEFT SFT on unconstrained Rust + real-rustc repair + English replay.
        if opts.sft_steps > 0 && !sft_batches.is_empty() {
            model.freeze_base(&env)?;
            model.reset_optimizer_state(&env)?;
            let stats = run_bf16_lm_training_loop(
                &env,
                &kb,
                &mut model,
                &sft_batches,
                "stage_b1_rust_peft_sft",
                opts.sft_steps,
                opts.lr_sft,
                0.02,
                1.0,
                4,
                10,
                Some(6),
                2026_0620,
                &mut span,
            )?;
            sft_stats = Some(stats);
        }

        // Phase B2: Real Execution-Verified GPU GRPO + Expert Iteration.
        if opts.grpo_rounds > 0 && opts.grpo_tasks_per_round > 0 {
            model.release_training_cache();
            model.freeze_base(&env)?;
            model.reset_optimizer_state(&env)?;
            let gstats = run_stage_b_grpo(
                &env,
                &kb,
                &mut model,
                &tok,
                &compiler,
                &sandbox,
                &english_replay_batches,
                &opts,
                &mut span,
            )?;
            grpo_stats = Some(gstats);
        }

        // GPU DuskEngine Consolidation enforcing KS-1 <= 3.0 pt on BOTH English & nursery probes!
        model.release_training_cache();
        let mut anchors = Vec::new();
        anchors.extend(seed_en_cache.iter().take(48).cloned());
        anchors.extend(nursery_cache.iter().take(32).cloned());
        let mut memory =
            build_memory_from_dialogues(&rust_all_examples, &inbox_corrections, 48, 2026_0720)?;
        let english_probe_pairs = build_english_retention_probes(&seed_en_cache, &tok, 16);
        let dusk_rep = run_gpu_dusk_consolidation(
            &env,
            &kb,
            &mut model,
            &tok,
            &mut memory,
            anchors,
            &english_probe_pairs,
            (opts.lr_sft * 0.25).clamp(1e-5, 5e-5),
            opts.batch_size.min(4),
            opts.seq_len.min(512),
            6,
            200,
            2026_0730,
        )?;
        eprintln!(
            "[N07] GPU DuskEngine: steps={} mean_loss={:.4} ks1_triggered={} rolled_back={}",
            dusk_rep.consolidation.steps_executed,
            dusk_rep.consolidation.mean_loss,
            dusk_rep.consolidation.ks1_triggered,
            dusk_rep.consolidation.rolled_back
        );
        dusk_report = Some(dusk_rep);
        span.sample_vram();
        check_nvml_vram_ks2(&env)?;
    }

    model.release_training_cache();

    // Optional ZPD Rust Outbox Export (held-in Rust tasks + real rustc errors + Falsifier counterexamples).
    let mut zpd_rust_exported = 0usize;
    if opts.export_zpd_rust > 0 {
        let bridge = PrimordBridge::new(&inbox_dir, &events_dir);
        let mut next_seq = bridge.read_outbox().map(|v| v.len() as u64).unwrap_or(0) + 1;
        let zpd_tasks = generate_heldin_grpo_rust_tasks(2026_9101, opts.export_zpd_rust);
        let mirror = NeuralSelfMirror::new(model.cfg.d_model, 2026_0705, 0.02);
        let sidecar_path = events_dir.join("zpd_rust_probes.jsonl");
        fs::create_dir_all(&events_dir)?;
        let mut sidecar = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&sidecar_path)?;

        for (idx, task) in zpd_tasks.iter().enumerate() {
            let user_msg = format_unconstrained_rust_prompt(task);
            let prompt = format_prompt_for_inference(HAEC_SYSTEM_PROMPT, &[("user", &user_msg)]);
            let dec_cfg = DecodeSettings {
                max_new_tokens: 360,
                temperature: 0.0,
                top_k: 40,
                top_p: 0.95,
                k_passes: 6,
                k_min_adaptive: 2,
                kl_exit_threshold: 5e-4,
                max_retrieve_turns: 1,
                seed: 2026_9101u64.wrapping_add(idx as u64),
            };
            let out = generate_with_rag(
                &env,
                &kb,
                &mut model,
                &tok,
                Some(&rag),
                &prompt,
                &dec_cfg,
                None,
            )?;
            let ver = if let Some(ref code) = out.extracted_code {
                Some(verify_unconstrained_solution(
                    &compiler,
                    &sandbox,
                    None,
                    task,
                    code,
                    2026_9150u64.wrapping_add(idx as u64),
                ))
            } else {
                None
            };
            let m_out =
                inspect_outcome_with_mirror(&mirror, &out, 0.02, [0.1; 6], 0.15, &out.answer_text);
            let ccs_est = (1.0 - m_out.obfuscation_index).clamp(0.0, 1.0);
            record_outcome_to_bridge(&bridge, next_seq, &task.id, &out, ccs_est, m_out.craving)?;
            let sidecar_rec = serde_json::json!({
                "seq": next_seq,
                "task_id": task.id,
                "abi": task.abi,
                "user_prompt": user_msg,
                "extracted_code": out.extracted_code,
                "compiled": ver.as_ref().map(|v| v.compiled).unwrap_or(false),
                "passed": ver.as_ref().map(|v| v.passed).unwrap_or(false),
                "pass_rate": ver.as_ref().map(|v| v.pass_rate).unwrap_or(0.0),
                "warnings_clean": ver.as_ref().map(|v| v.warnings_clean).unwrap_or(false),
                "ks8_passed": ver.as_ref().map(|v| v.ks8_audit.passed).unwrap_or(true),
                "compact_error": ver.as_ref().map(|v| v.compact_error.clone()).unwrap_or_else(|| "no_code_block".into()),
                "first_counterexample": ver.as_ref().and_then(|v| v.first_counterexample.clone()),
            });
            serde_json::to_writer(&mut sidecar, &sidecar_rec)?;
            writeln!(sidecar)?;
            next_seq += 1;
            zpd_rust_exported += 1;
        }
        sidecar.flush()?;
        eprintln!(
            "[N07] Exported {} held-in ZPD Rust rollouts + rustc/Falsifier diagnostics to {}",
            zpd_rust_exported,
            bridge.outbox_path().display()
        );
    }

    // Gate M3 Evaluation: FrozenRustOodSuite (120 unseen tasks) + FrozenEnglishSuite retention!
    let rust_eval_cfg = DecodeSettings {
        max_new_tokens: 360,
        temperature: 0.7,
        top_k: 40,
        top_p: 0.95,
        k_passes: 6,
        k_min_adaptive: 2,
        kl_exit_threshold: 5e-4,
        max_retrieve_turns: 2,
        seed: 2026_0755,
    };
    let rust_raw_jsonl = repo_root.join("results/m3_rust_raw.jsonl");
    let rust_eval = eval_frozen_rust_ood(
        &env,
        &kb,
        &mut model,
        &tok,
        &compiler,
        &sandbox,
        None,
        Some(&rag),
        None,
        None,
        &rust_eval_cfg,
        3,
        opts.eval_max_tasks,
        Some(&rust_raw_jsonl),
    )?;

    let eng_eval_cfg = DecodeSettings {
        max_new_tokens: 280,
        temperature: 0.0,
        top_k: 40,
        top_p: 0.95,
        k_passes: 6,
        k_min_adaptive: 2,
        kl_exit_threshold: 5e-4,
        max_retrieve_turns: 2,
        seed: 2026_0555,
    };
    let eng_ret_raw = repo_root.join("results/m3_english_retention_raw.jsonl");
    let english_retention_eval = eval_frozen_english(
        &env,
        &kb,
        &mut model,
        &tok,
        Some(&rag),
        &eng_eval_cfg,
        None,
        opts.eval_max_tasks,
        Some(&eng_ret_raw),
    )?;
    let nursery_retention_acc = eval_legacy_nursery_retention(&env, &kb, &model, &tok, 40)?;
    span.sample_vram();
    check_nvml_vram_ks2(&env)?;

    // Save founder-signed BF16 checkpoint + adapter BEFORE allocating flat ablation model.
    let (saved_ckpt, saved_adapter_ckpt) = if !opts.eval_only {
        let ckpt_dir = repo_root.join("results/checkpoints/haec_v2_m3_rust");
        let adapter_dir = repo_root.join("results/checkpoints/haec_v2_m3_rust_adapter");
        let saved_m = save_bf16_checkpoint(
            &ckpt_dir,
            &env,
            &kb,
            &model,
            model.step,
            3,
            Some(&tok_json),
            Some(&sk),
        )?;
        let _saved_ad = save_adapter_checkpoint(
            &adapter_dir,
            &env,
            &kb,
            &model,
            model.step,
            3,
            &base_manifest.safetensors_sha256,
            Some(&sk),
        )?;
        eprintln!(
            "[M3] Saved signed BF16 checkpoint {} (sha256={}..) + adapter {}",
            ckpt_dir.display(),
            &saved_m.safetensors_sha256[..16],
            adapter_dir.display()
        );
        (
            Some(ckpt_dir.display().to_string()),
            Some(adapter_dir.display().to_string()),
        )
    } else {
        (None, None)
    };

    // Paired Equal-Parameter Flat (K=1) Ablation with exact McNemar test!
    let mut flat_ablation: Option<FlatAblationReport> = None;
    if opts.run_flat_ablation && !sft_batches.is_empty() {
        model.release_training_cache();
        let flat_cfg = build_equal_param_flat_config(&model.cfg);
        let flat_model_name = flat_cfg.name.clone();
        // Drop main model reference temporarily? No, keep it resident (two 40M models fit in ~2.5 GiB)
        // and verify NVML KS-2 continuously!
        let mut flat_model = LoopedTransformer::new(&env, flat_cfg, 2026_0201)
            .context("failed to initialize equal-param Flat K=1 ablation model")?;
        let flat_total_params = flat_model.total_param_count();
        flat_model.unfreeze_all(&env)?;
        let flat_trainable_params = flat_model.trainable_param_count();
        let param_parity_ok = flat_total_params >= total_params;
        if !param_parity_ok {
            bail!(
                "Equal-parameter Flat K=1 invariant failed: flat_total_params={} < haec_total_params={}",
                flat_total_params,
                total_params
            );
        }
        eprintln!(
            "[N07] Paired Equal-Param Flat (K=1) ablation: flat_params={} (trainable={}) vs haec_s2_params={} (peft_trainable={})",
            flat_total_params, flat_trainable_params, total_params, peft_trainable_params
        );

        let steps_for_flat = if opts.flat_steps > 0 {
            opts.flat_steps
        } else {
            opts.sft_steps.max(1)
        };
        let flat_train_stats = run_bf16_lm_training_loop(
            &env,
            &kb,
            &mut flat_model,
            &sft_batches,
            "stage_b_flat_k1_ablation",
            steps_for_flat,
            opts.lr_sft,
            0.02,
            1.0,
            1,
            1,
            Some(1),
            2026_0620,
            &mut span,
        )?;
        flat_model.release_training_cache();

        let flat_eval_cfg = DecodeSettings {
            k_passes: 1,
            k_min_adaptive: 0,
            ..rust_eval_cfg.clone()
        };
        let flat_raw_jsonl = repo_root.join("results/m3_flat_ablation_raw.jsonl");
        let flat_rust_eval = eval_frozen_rust_ood(
            &env,
            &kb,
            &mut flat_model,
            &tok,
            &compiler,
            &sandbox,
            None,
            Some(&rag),
            None,
            None,
            &flat_eval_cfg,
            3,
            opts.eval_max_tasks,
            Some(&flat_raw_jsonl),
        )?;

        let mcnemar_pass1 =
            exact_mcnemar(&rust_eval.per_task_pass1, &flat_rust_eval.per_task_pass1);
        let mcnemar_pass4 =
            exact_mcnemar(&rust_eval.per_task_pass4, &flat_rust_eval.per_task_pass4);
        let mcnemar_pass1_after_repair = exact_mcnemar(
            &rust_eval.per_task_pass1_after_repair,
            &flat_rust_eval.per_task_pass1_after_repair,
        );
        drop(flat_model);
        span.sample_vram();

        flat_ablation = Some(FlatAblationReport {
            flat_model_name,
            flat_total_params,
            flat_trainable_params,
            haec_total_params: total_params,
            haec_trainable_params: peft_trainable_params,
            param_parity_ok,
            flat_train_stats,
            flat_rust_eval,
            mcnemar_pass1,
            mcnemar_pass4,
            mcnemar_pass1_after_repair,
        });
    }

    let rustc_calls_total = compiler.total_rustc_calls().saturating_sub(calls_before);
    span.add_rustc_calls(rustc_calls_total);
    let _ = fs::remove_dir_all(&wasm_tmp_dir);

    let wall_s = t_total.elapsed().as_secs_f64();
    let prov = span.finish(
        wall_s,
        format!(
            "stage_b eval_only={} tasks={} pass1={:.3} pass4={:.3} rep1={:.3} ks8={} en_ret={:.3} rustc={}",
            opts.eval_only,
            rust_eval.tasks_evaluated,
            rust_eval.pass_at_1,
            rust_eval.pass_at_4,
            rust_eval.pass_at_1_after_repair,
            rust_eval.ks8_violations,
            english_retention_eval.overall_pass_rate,
            rustc_calls_total
        ),
    );
    ProvenanceLedger::new(repo_root.join("results/provenance.jsonl")).append(&prov)?;

    let report = StageBReport {
        round: "N06-N07".to_string(),
        resume_ckpt: resume_dir.display().to_string(),
        saved_ckpt,
        saved_adapter_ckpt,
        total_params,
        peft_trainable_params,
        curriculum_counts,
        inbox_corrections_loaded,
        sft_stats,
        grpo_stats,
        dusk_report,
        zpd_rust_exported,
        nursery_retention_acc,
        rust_eval,
        english_retention_eval,
        flat_ablation,
        rustc_calls_total,
        peak_vram_mib: prov.peak_vram_mib,
        wall_s,
        joules: prov.joules,
    };

    write_pretty_json(&repo_root.join("results/m3_rust_eval.json"), &report)?;
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}
