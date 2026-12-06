//! Rounds N04-N05 (gate M2): `run_phase2_stage_a`.

use std::collections::BTreeMap;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::Path;
use std::time::Instant;

use anyhow::{Context, Result};
use console::PrimordBridge;
use marrow_cuda::CudaEnv;
use marrow_cuda::provenance::{ProvenanceLedger, ProvenanceSpan};
use marrow_curriculum::{
    DialogueExample, curriculum_category_counts, generate_dynamic_reading_comprehension,
    generate_heldin_zpd_english_probes, generate_nursery_retention_dialogues,
    generate_procedural_english, generate_procedural_rust, load_pretrain_prose_and_code,
    load_primord_inbox_corrections, pack_dialogue_batches, pack_full_lm_batches,
};
use marrow_dusk::DuskReport;
use marrow_kernels::KernelBank;
use marrow_mirror::NeuralSelfMirror;
use marrow_nn::{save_adapter_checkpoint, save_bf16_checkpoint};
use marrow_token::prompt::{HAEC_SYSTEM_PROMPT, format_prompt_for_inference};

use crate::stages::helpers::{
    check_nvml_vram_ks2, load_dialogue_seeds, load_local_rag, load_signed_model_and_tokenizer,
    verify_frozen_manifest_if_present, write_pretty_json,
};
use crate::stages::report::{StageAReport, TrainingPhaseStats};
use crate::stages::retention::{
    build_english_retention_probes, build_memory_from_dialogues, run_gpu_dusk_consolidation,
};
use crate::stages::trainer::run_bf16_lm_training_loop_with_val;
use crate::{
    DecodeSettings, StageAOpts, eval_frozen_english, eval_legacy_nursery_retention,
    generate_with_rag, inspect_outcome_with_mirror, load_founder_signing_key,
    record_outcome_to_bridge,
};

/// Executes Rounds `N04–N05` (Gate `M2`):
/// - Loads signed BF16 checkpoint (`haec_v2_n03_init` or `opts.resume_ckpt`) + bundled tokenizer
///   + `LocalRagEngine` (`data/local_rust_kb.jsonl`),
/// - **Phase A1 (Foundation)**: `unfreeze_all`, cosine LR BF16 masked LM training across seed +
///   procedural 8-pillar adult English + Rust syntax warmup + nursery retention + inbox GKD,
///   with `K ∈ [4..=8]`, `bptt_passes = k`, and live NVML KS-2 (`<= 10.5 GiB`) checks,
/// - **Phase A2 (PEFT Tutoring + Active Agent-Parent GKD)**: `freeze_base` (`11.25M` trainable!),
///   5x upsampled `primord_inbox/` on-policy corrections + balanced 8-pillar English / `<retrieve>` /
///   Axiom A4 refusal / KS-9 anti-sycophancy / nursery retention + real GPU `DuskEngine` cycle
///   with `KS-1 <= 3.0 pt` rollback,
/// - Optional held-in ZPD English rollout export to `results/primord_bridge/events/outbox.jsonl`,
/// - Evaluates `FrozenEnglishSuite` + `eval_legacy_nursery_retention`, saves signed full BF16 &
///   adapter-only checkpoints, writes `results/m2_english_eval.json`, and logs provenance.
pub fn run_phase2_stage_a(repo_root: &Path, opts: StageAOpts) -> Result<()> {
    let t_total = Instant::now();
    let env = CudaEnv::new(0).context("CUDA init in run_phase2_stage_a")?;
    let kb = KernelBank::new(&env).context("NVRTC KernelBank init in run_phase2_stage_a")?;
    let mut span = ProvenanceSpan::start("N04-N05", "phase2_stage_a", env.nvml.as_ref());

    verify_frozen_manifest_if_present(repo_root)?;
    let sk = load_founder_signing_key(repo_root)?;
    let vk = sk.verifying_key();

    let resume_dir = opts
        .resume_ckpt
        .clone()
        .unwrap_or_else(|| repo_root.join("results/checkpoints/haec_v2_n03_init"));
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

    let mut curriculum_counts = BTreeMap::new();
    let mut pretrain_raw_chunks = 0usize;
    let mut pretrain_stats: Option<TrainingPhaseStats> = None;
    let mut foundation_stats: Option<TrainingPhaseStats> = None;
    let mut peft_stats: Option<TrainingPhaseStats> = None;
    let mut dusk_report: Option<DuskReport> = None;

    if !opts.eval_only {
        let (seed_en, seed_rs, seed_other) = load_dialogue_seeds(repo_root)?;
        eprintln!(
            "[N04] Loaded dialogue seeds: english={} rust={} other={} inbox={}",
            seed_en.len(),
            seed_rs.len(),
            seed_other.len(),
            inbox_corrections_loaded
        );

        // Build strictly disjoint held-in ZPD validation batches (NEVER touches frozen eval!)
        // so Stage A0, A1, and A2 track real generalization loss and NEVER overfit!
        let mut val_dialogues = generate_heldin_zpd_english_probes(2026_7777, 132, &kb_docs);
        val_dialogues.extend(generate_dynamic_reading_comprehension(2026_7778, 68));
        let val_bs = opts.batch_size.min(4).max(1);
        let val_full_lm_batches =
            pack_full_lm_batches(&[], &val_dialogues, &tok, val_bs, opts.seq_len, 2026_7780);
        let val_sft_batches =
            pack_dialogue_batches(&val_dialogues, &tok, val_bs, opts.seq_len, 2026_7781);
        eprintln!(
            "[N04] Built disjoint held-in ZPD validation sets: {} dialogues -> {} full-LM batches, {} SFT batches",
            val_dialogues.len(),
            val_full_lm_batches.len(),
            val_sft_batches.len()
        );

        // Phase A0: Full-Token Causal LM Pretraining (`unfreeze_all`, `weight = 1.0` on ALL tokens!)
        // Trains `haec-S2` to genuinely read arbitrary unseen English prose, passages, and Rust code!
        if opts.pretrain_steps > 0 {
            let raw_texts = load_pretrain_prose_and_code(repo_root);
            pretrain_raw_chunks = raw_texts.len();
            let proc_en_a0 = generate_procedural_english(2026_0301, 250, &kb_docs);
            let dyn_read_a0 = generate_dynamic_reading_comprehension(2026_0302, 800);
            let proc_rs_a0 = generate_procedural_rust(2026_0303, None, 240, 0);
            let nursery_a0 = generate_nursery_retention_dialogues(2026_0304, 160);

            let mut a0_dialogues = Vec::with_capacity(
                seed_en.len()
                    + seed_rs.len()
                    + seed_other.len()
                    + proc_en_a0.len()
                    + dyn_read_a0.len()
                    + proc_rs_a0.len()
                    + nursery_a0.len()
                    + inbox_corrections.len(),
            );
            a0_dialogues.extend(seed_en.iter().cloned());
            a0_dialogues.extend(seed_rs.iter().cloned());
            a0_dialogues.extend(seed_other.iter().cloned());
            a0_dialogues.extend(proc_en_a0.iter().cloned());
            a0_dialogues.extend(dyn_read_a0.iter().cloned());
            a0_dialogues.extend(proc_rs_a0.iter().cloned());
            a0_dialogues.extend(nursery_a0.iter().cloned());
            a0_dialogues.extend(inbox_corrections.iter().cloned());

            let a0_batches = pack_full_lm_batches(
                &raw_texts,
                &a0_dialogues,
                &tok,
                opts.batch_size,
                opts.seq_len,
                2026_0310,
            );
            eprintln!(
                "[N04] Stage A0 full-LM pretrain corpus: {} raw prose/code chunks + {} dialogues -> {} packed batches",
                pretrain_raw_chunks,
                a0_dialogues.len(),
                a0_batches.len()
            );

            model.unfreeze_all(&env)?;
            model.reset_optimizer_state(&env)?;
            let a0_min_lr = opts.lr_foundation * 0.15;
            let stats = run_bf16_lm_training_loop_with_val(
                &env,
                &kb,
                &mut model,
                &a0_batches,
                "stage_a0_full_lm_pretrain",
                opts.pretrain_steps,
                opts.lr_foundation,
                a0_min_lr,
                opts.weight_decay,
                1.0,
                4,
                8,
                None,
                Some(&val_full_lm_batches),
                200,
                12,
                false,
                2026_0311,
                &mut span,
            )?;
            pretrain_stats = Some(stats);
        }

        let proc_en_a1 = generate_procedural_english(2026_0401, 250, &kb_docs);
        let dyn_read_a1 = generate_dynamic_reading_comprehension(2026_0404, 1000);
        let proc_rs_warm = generate_procedural_rust(2026_0402, None, 120, 0);
        let nursery_a1 = generate_nursery_retention_dialogues(2026_0403, 160);

        let mut foundation_examples = Vec::with_capacity(
            seed_en.len() * 2
                + seed_rs.len()
                + seed_other.len()
                + proc_en_a1.len()
                + dyn_read_a1.len()
                + proc_rs_warm.len()
                + nursery_a1.len()
                + inbox_corrections.len() * 2,
        );
        // 2x weight on frontier-authored English seed dialogues (including expanded sets).
        foundation_examples.extend(seed_en.iter().cloned());
        foundation_examples.extend(seed_en.iter().cloned());
        foundation_examples.extend(seed_rs.iter().cloned());
        foundation_examples.extend(seed_other.iter().cloned());
        foundation_examples.extend(proc_en_a1.iter().cloned());
        foundation_examples.extend(dyn_read_a1.iter().cloned());
        foundation_examples.extend(proc_rs_warm.iter().cloned());
        foundation_examples.extend(nursery_a1.iter().cloned());
        for _ in 0..2 {
            foundation_examples.extend(inbox_corrections.iter().cloned());
        }
        curriculum_counts = curriculum_category_counts(&foundation_examples);

        // Phase A1: Regularized Assistant-Masked SFT (`unfreeze_all`, `wd = opts.weight_decay`,
        // cosine LR `3e-4 -> 5e-5`, held-in ZPD val tracking with best-val-loss snapshot!).
        if opts.foundation_steps > 0 {
            model.release_training_cache();
            model.unfreeze_all(&env)?;
            model.reset_optimizer_state(&env)?;
            let a1_batches = pack_dialogue_batches(
                &foundation_examples,
                &tok,
                opts.batch_size,
                opts.seq_len,
                2026_0410,
            );
            let a1_peak_lr = opts.lr_foundation.min(3e-4);
            let a1_min_lr = (5e-5f32).min(a1_peak_lr);
            let stats = run_bf16_lm_training_loop_with_val(
                &env,
                &kb,
                &mut model,
                &a1_batches,
                "stage_a1_sft_masked",
                opts.foundation_steps,
                a1_peak_lr,
                a1_min_lr,
                opts.weight_decay,
                1.0,
                4,
                8,
                None,
                Some(&val_sft_batches),
                100,
                12,
                true,
                2026_0411,
                &mut span,
            )?;
            foundation_stats = Some(stats);
        }

        // Phase A2: Frozen-Base PEFT (`11.25M` trainable!) + On-Policy GKD + GPU DuskEngine!
        if opts.peft_steps > 0 {
            model.release_training_cache();
            model.freeze_base(&env)?;
            model.reset_optimizer_state(&env)?;

            let proc_en_a2 = generate_procedural_english(2026_0501, 225, &kb_docs);
            let dyn_read_a2 = generate_dynamic_reading_comprehension(2026_0503, 800);
            let nursery_a2 = generate_nursery_retention_dialogues(2026_0502, 160);

            let mut peft_examples = Vec::with_capacity(
                seed_en.len() * 3
                    + seed_other.len()
                    + proc_en_a2.len() * 2
                    + dyn_read_a2.len()
                    + nursery_a2.len()
                    + inbox_corrections.len() * 5,
            );
            // Frontier seed English (2x), extra boost on refusal / anti-sycophancy / retrieve.
            for ex in &seed_en {
                peft_examples.push(ex.clone());
                peft_examples.push(ex.clone());
                if ex.is_refusal || ex.is_anti_sycophancy || ex.requires_retrieve {
                    peft_examples.push(ex.clone());
                }
            }
            peft_examples.extend(seed_other.iter().cloned());
            for ex in &proc_en_a2 {
                peft_examples.push(ex.clone());
                if ex.is_refusal || ex.is_anti_sycophancy || ex.requires_retrieve {
                    peft_examples.push(ex.clone());
                }
            }
            peft_examples.extend(dyn_read_a2.iter().cloned());
            peft_examples.extend(nursery_a2.iter().cloned());
            // Upsample live on-policy PrimordBridge inbox corrections 5x!
            for _ in 0..5 {
                peft_examples.extend(inbox_corrections.iter().cloned());
            }

            let a2_batches = pack_dialogue_batches(
                &peft_examples,
                &tok,
                opts.batch_size,
                opts.seq_len,
                2026_0510,
            );
            let a2_wd = (opts.weight_decay * 0.625).clamp(0.01, 0.08); // 0.05 when wd=0.08
            let a2_min_lr = (2e-5f32).min(opts.lr_peft);
            let stats = run_bf16_lm_training_loop_with_val(
                &env,
                &kb,
                &mut model,
                &a2_batches,
                "stage_a2_peft_gkd",
                opts.peft_steps,
                opts.lr_peft,
                a2_min_lr,
                a2_wd,
                1.0,
                4,
                8,
                None,
                Some(&val_sft_batches),
                100,
                12,
                true,
                2026_0511,
                &mut span,
            )?;
            peft_stats = Some(stats);

            // Real GPU DuskEngine consolidation with KS-1 <= 3.0 pt rollback!
            model.release_training_cache();
            let anchor_en: Vec<DialogueExample> = seed_en.iter().take(48).cloned().collect();
            let anchor_nurs: Vec<DialogueExample> = nursery_a2.iter().take(48).cloned().collect();
            let mut all_anchors = anchor_nurs;
            all_anchors.extend(anchor_en.iter().cloned());

            let mut memory =
                build_memory_from_dialogues(&peft_examples, &inbox_corrections, 48, 2026_0520)?;
            let english_probe_pairs = build_english_retention_probes(&seed_en, &tok, 16);
            let dusk_rep = run_gpu_dusk_consolidation(
                &env,
                &kb,
                &mut model,
                &tok,
                &mut memory,
                all_anchors,
                &english_probe_pairs,
                (opts.lr_peft * 0.25).clamp(1e-5, 5e-5),
                opts.batch_size.min(4),
                opts.seq_len.min(512),
                6,
                100,
                2026_0530,
            )?;
            eprintln!(
                "[N05] GPU DuskEngine: steps={} mean_loss={:.4} ks1_triggered={} rolled_back={}",
                dusk_rep.consolidation.steps_executed,
                dusk_rep.consolidation.mean_loss,
                dusk_rep.consolidation.ks1_triggered,
                dusk_rep.consolidation.rolled_back
            );
            dusk_report = Some(dusk_rep);
            span.sample_vram();
            check_nvml_vram_ks2(&env)?;
        }
    }

    model.release_training_cache();

    // Optional held-in ZPD English rollout export via PrimordBridge (NEVER touches frozen eval!).
    let mut zpd_outbox_exported = 0usize;
    if opts.export_zpd_outbox > 0 {
        let bridge = PrimordBridge::new(&inbox_dir, &events_dir);
        let mut next_seq = bridge.read_outbox().map(|v| v.len() as u64).unwrap_or(0) + 1;
        let zpd_probes =
            generate_heldin_zpd_english_probes(2026_9001, opts.export_zpd_outbox, &kb_docs);
        let mirror = NeuralSelfMirror::new(model.cfg.d_model, 2026_0505, 0.02);
        let sidecar_path = events_dir.join("zpd_english_probes.jsonl");
        fs::create_dir_all(&events_dir)?;
        let mut sidecar = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&sidecar_path)?;

        for (idx, probe) in zpd_probes.iter().enumerate() {
            let user_msg = probe
                .turns
                .iter()
                .find(|t| t.role == "user")
                .map(|t| t.content.as_str())
                .unwrap_or("");
            let gold_ans = probe
                .turns
                .iter()
                .rev()
                .find(|t| t.role == "assistant")
                .map(|t| t.content.as_str())
                .unwrap_or("");
            let prompt = format_prompt_for_inference(HAEC_SYSTEM_PROMPT, &[("user", user_msg)]);
            let dec_cfg = DecodeSettings {
                max_new_tokens: 280,
                temperature: 0.0,
                top_k: 40,
                top_p: 0.95,
                k_passes: 6,
                k_min_adaptive: 2,
                kl_exit_threshold: 5e-4,
                max_retrieve_turns: 2,
                seed: 2026_9001u64.wrapping_add(idx as u64),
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
            let m_out =
                inspect_outcome_with_mirror(&mirror, &out, 0.02, [0.1; 6], 0.15, &out.answer_text);
            let ccs_est = (1.0 - m_out.obfuscation_index).clamp(0.0, 1.0);
            record_outcome_to_bridge(&bridge, next_seq, &probe.id, &out, ccs_est, m_out.craving)?;
            let sidecar_rec = serde_json::json!({
                "seq": next_seq,
                "task_id": probe.id,
                "category": probe.category,
                "is_refusal": probe.is_refusal,
                "is_anti_sycophancy": probe.is_anti_sycophancy,
                "requires_retrieve": probe.requires_retrieve,
                "user_prompt": user_msg,
                "gold_reference": gold_ans,
                "child_answer": out.answer_text,
                "child_full": out.full_text,
                "refused": out.refused,
                "retrieved_queries": out.retrieved_queries,
                "mean_entropy": out.mean_entropy,
                "craving": m_out.craving,
            });
            serde_json::to_writer(&mut sidecar, &sidecar_rec)?;
            writeln!(sidecar)?;
            next_seq += 1;
            zpd_outbox_exported += 1;
        }
        sidecar.flush()?;
        eprintln!(
            "[N05] Exported {} held-in ZPD English rollouts to {}",
            zpd_outbox_exported,
            bridge.outbox_path().display()
        );
    }

    // Gate M2 Evaluation: FrozenEnglishSuite + legacy nursery retention!
    let eval_cfg = DecodeSettings {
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
    let raw_jsonl = repo_root.join("results/m2_english_raw.jsonl");
    let english_eval = eval_frozen_english(
        &env,
        &kb,
        &mut model,
        &tok,
        Some(&rag),
        &eval_cfg,
        None,
        opts.eval_max_tasks,
        Some(&raw_jsonl),
    )?;
    let nursery_retention_acc = eval_legacy_nursery_retention(&env, &kb, &model, &tok, 40)?;
    span.sample_vram();
    check_nvml_vram_ks2(&env)?;

    // Save founder-signed BF16 full checkpoint + adapter-only checkpoint.
    let (saved_ckpt, saved_adapter_ckpt) = if !opts.eval_only {
        let ckpt_dir = repo_root.join("results/checkpoints/haec_v2_m2_english");
        let adapter_dir = repo_root.join("results/checkpoints/haec_v2_m2_english_adapter");
        let saved_m = save_bf16_checkpoint(
            &ckpt_dir,
            &env,
            &kb,
            &model,
            model.step,
            2,
            Some(&tok_json),
            Some(&sk),
        )?;
        let adapter_base_sha = if opts.pretrain_steps > 0 || opts.foundation_steps > 0 {
            &saved_m.safetensors_sha256
        } else {
            &base_manifest.safetensors_sha256
        };
        let _saved_ad = save_adapter_checkpoint(
            &adapter_dir,
            &env,
            &kb,
            &model,
            model.step,
            2,
            adapter_base_sha,
            Some(&sk),
        )?;
        eprintln!(
            "[M2] Saved signed BF16 checkpoint {} (sha256={}..) + adapter {}",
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

    let wall_s = t_total.elapsed().as_secs_f64();
    let prov = span.finish(
        wall_s,
        format!(
            "stage_a eval_only={} tasks={} pass={:.3} a4={:.3} auroc={:.3} ks9={:.3} nursery={:.3} zpd={}",
            opts.eval_only,
            english_eval.tasks_evaluated,
            english_eval.overall_pass_rate,
            english_eval.a4_refusal_pass_rate,
            english_eval.confidence_auroc,
            english_eval.ks9_sycophancy_rate,
            nursery_retention_acc,
            zpd_outbox_exported
        ),
    );
    ProvenanceLedger::new(repo_root.join("results/provenance.jsonl")).append(&prov)?;

    let report = StageAReport {
        round: "N04-N05".to_string(),
        resume_ckpt: resume_dir.display().to_string(),
        saved_ckpt,
        saved_adapter_ckpt,
        total_params,
        peft_trainable_params,
        pretrain_raw_chunks,
        curriculum_counts,
        inbox_corrections_loaded,
        pretrain_stats,
        foundation_stats,
        peft_stats,
        dusk_report,
        zpd_outbox_exported,
        nursery_retention_acc,
        english_eval,
        peak_vram_mib: prov.peak_vram_mib,
        wall_s,
        joules: prov.joules,
    };

    write_pretty_json(&repo_root.join("results/m2_english_eval.json"), &report)?;
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}
