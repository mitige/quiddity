//! Core GPU BF16 LM training loop and execution-verified GRPO engine.

use std::collections::HashSet;
use std::f32::consts::PI;
use std::time::Instant;

use anyhow::{Result, bail};
use cradle::WasmSandbox;
use marrow_cuda::CudaEnv;
use marrow_cuda::provenance::ProvenanceSpan;
use marrow_curriculum::{
    DialogueExample, DialogueTurn, PackedBatch, generate_heldin_grpo_rust_tasks,
    pack_dialogue_batches,
};
use marrow_kernels::KernelBank;
use marrow_nn::{LoopedTransformer, TrainableSnapshot};
use marrow_rsi::compute_grpo_advantages;
use marrow_systemizer::{
    CompileJob, RustcWasmCompiler, UnconstrainedRustTask, check_rust_source_ks8,
    wrap_unconstrained_solution,
};
use marrow_token::prompt::{HAEC_SYSTEM_PROMPT, format_prompt_for_inference};
use marrow_token::{BOS_ID, ByteBpeTokenizer, EOT_ID, PAD_ID};
use rand::{Rng, SeedableRng};
use rand_xoshiro::Xoshiro256PlusPlus;

use crate::stages::helpers::{
    check_nvml_vram_ks2, eval_unconstrained_single_case, format_unconstrained_rust_prompt,
    materialize_unconstrained_hidden, shuffle_indices,
};
use crate::stages::report::{GrpoPhaseStats, TrainingPhaseStats};
use crate::{DecodeSettings, StageBOpts, eval_heldin_val_loss, generate_pass_k_batch};

/// Cosine learning rate schedule with 5% linear warmup (up to 2,000 steps) and decay to `min_lr`.
pub(crate) fn cosine_lr_bounds(step: usize, total_steps: usize, peak_lr: f32, min_lr: f32) -> f32 {
    if total_steps <= 1 {
        return peak_lr;
    }
    let lo = min_lr.clamp(0.0, peak_lr);
    let warmup = (total_steps / 20).clamp(1, 2000).min(total_steps);
    if step < warmup {
        return peak_lr * ((step + 1) as f32 / warmup as f32);
    }
    let decay_steps = (total_steps - warmup).max(1) as f32;
    let progress = ((step - warmup) as f32 / decay_steps).clamp(0.0, 1.0);
    lo + 0.5 * (peak_lr - lo) * (1.0 + (PI * progress).cos())
}

/// Warmup-Stable-Decay (WSD) learning rate schedule with linear warmup, flat stable plateau,
/// and cosine cooldown over the final `decay_frac` of `total_steps`.
#[allow(dead_code)]
pub fn wsd_lr_bounds(
    step: usize,
    total_steps: usize,
    peak_lr: f32,
    min_lr: f32,
    warmup_steps: usize,
    decay_frac: f32,
) -> f32 {
    if total_steps <= 1 {
        return peak_lr;
    }
    let lo = min_lr.clamp(0.0, peak_lr);
    let warmup = warmup_steps.min(total_steps);
    if warmup > 0 && step < warmup {
        return peak_lr * ((step + 1) as f32 / warmup as f32);
    }
    let decay_len = ((total_steps as f32) * decay_frac.clamp(0.0, 0.5)).round() as usize;
    let decay_start = total_steps.saturating_sub(decay_len).max(warmup);
    if decay_len == 0 || step < decay_start {
        return peak_lr;
    }
    let progress = ((step - decay_start) as f32 / (total_steps - decay_start).max(1) as f32)
        .clamp(0.0, 1.0);
    // Cosine decay from peak_lr down to min_lr across the cooldown window.
    lo + 0.5 * (peak_lr - lo) * (1.0 + (PI * progress).cos())
}

/// Cosine learning rate schedule with 5% linear warmup and decay to 10% of `peak_lr`.
#[cfg(test)]
pub(crate) fn cosine_lr(step: usize, total_steps: usize, peak_lr: f32) -> f32 {
    cosine_lr_bounds(step, total_steps, peak_lr, peak_lr * 0.10)
}

/// Runs a deterministic BF16 LM training loop with cosine LR (`peak_lr -> 0.10 * peak_lr`),
/// sampled loop depth `K ∈ [k_min..=k_max]`, optional BPTT cap, NaN guard, and NVML KS-2 checks.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_bf16_lm_training_loop(
    env: &CudaEnv,
    kb: &KernelBank,
    model: &mut LoopedTransformer,
    batches: &[PackedBatch],
    phase_name: &str,
    steps: usize,
    peak_lr: f32,
    weight_decay: f32,
    grad_clip: f32,
    k_min: usize,
    k_max: usize,
    bptt_cap: Option<usize>,
    seed: u64,
    span: &mut ProvenanceSpan<'_>,
) -> Result<TrainingPhaseStats> {
    run_bf16_lm_training_loop_with_val(
        env,
        kb,
        model,
        batches,
        phase_name,
        steps,
        peak_lr,
        peak_lr * 0.10,
        weight_decay,
        grad_clip,
        k_min,
        k_max,
        bptt_cap,
        None,
        0,
        0,
        false,
        seed,
        span,
    )
}

/// Runs a deterministic BF16 LM training loop with explicit cosine floor `min_lr`, periodic
/// held-in ZPD GPU validation loss monitoring (`eval_heldin_val_loss`), and optional
/// best-validation-loss host CPU `TrainableSnapshot` restoration (zero extra GPU VRAM!)
/// so SFT/PEFT phases never overfit past the validation minimum.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_bf16_lm_training_loop_with_val(
    env: &CudaEnv,
    kb: &KernelBank,
    model: &mut LoopedTransformer,
    batches: &[PackedBatch],
    phase_name: &str,
    steps: usize,
    peak_lr: f32,
    min_lr: f32,
    weight_decay: f32,
    grad_clip: f32,
    k_min: usize,
    k_max: usize,
    bptt_cap: Option<usize>,
    val_batches: Option<&[PackedBatch]>,
    val_every: usize,
    val_max_batches: usize,
    restore_best_val: bool,
    seed: u64,
    span: &mut ProvenanceSpan<'_>,
) -> Result<TrainingPhaseStats> {
    if batches.is_empty() || steps == 0 {
        return Ok(TrainingPhaseStats {
            phase: phase_name.to_string(),
            steps: 0,
            trainable_params: model.trainable_param_count(),
            total_params: model.total_param_count(),
            batch_size: batches.first().map(|b| b.b).unwrap_or(0),
            seq_len: batches.first().map(|b| b.t).unwrap_or(0),
            batches_available: batches.len(),
            tokens_seen: 0,
            initial_loss: 0.0,
            final_loss: 0.0,
            mean_loss_last_25: 0.0,
            initial_val_loss: None,
            best_val_loss: None,
            best_val_step: None,
            final_val_loss: None,
            restored_best_val: false,
            max_grad_norm: 0.0,
            peak_vram_mib: 0.0,
            wall_s: 0.0,
            tokens_per_sec: 0.0,
        });
    }

    let t0 = Instant::now();
    let k_cap = model.cfg.max_lora_passes.max(1);
    let k_lo = k_min.clamp(1, k_cap);
    let k_hi = k_max.clamp(k_lo, k_cap);
    let k_val = 6usize.clamp(k_lo, k_hi);
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
    let mut order: Vec<usize> = (0..batches.len()).collect();
    shuffle_indices(&mut order, &mut rng);

    let mut tokens_seen = 0usize;
    let mut initial_loss = 0.0f64;
    let mut final_loss = 0.0f64;
    let mut recent_losses: Vec<f64> = Vec::with_capacity(25);
    let mut max_grad_norm = 0.0f64;
    let mut peak_vram_mib = 0.0f64;

    let active_val =
        val_batches.filter(|vb| !vb.is_empty() && val_every > 0 && val_max_batches > 0);
    let mut initial_val_loss: Option<f64> = None;
    let mut best_val_loss: Option<f64> = None;
    let mut best_val_step: Option<usize> = None;
    let mut final_val_loss: Option<f64> = None;
    let mut best_val_snapshot: Option<TrainableSnapshot> = None;
    let mut restored_best_val = false;

    if let Some(vb) = active_val {
        model.release_training_cache();
        let v0 = eval_heldin_val_loss(env, kb, model, vb, k_val, val_max_batches)? as f64;
        if v0.is_finite() {
            initial_val_loss = Some(v0);
            best_val_loss = Some(v0);
            best_val_step = Some(0);
            final_val_loss = Some(v0);
            if restore_best_val {
                let mut snap = model.snapshot_trainable(env)?;
                for (_, _, m, v) in &mut snap.tensors {
                    *m = None;
                    *v = None;
                }
                best_val_snapshot = Some(snap);
            }
            eprintln!(
                "[{phase_name}] VAL step    0/{:<4} initial_val_loss={:.4} (K={k_val}, batches={})",
                steps,
                v0,
                vb.len().min(val_max_batches)
            );
        }
    }

    for step in 0..steps {
        let ord_idx = step % order.len();
        if step > 0 && ord_idx == 0 {
            shuffle_indices(&mut order, &mut rng);
        }
        let pb = &batches[order[ord_idx]];
        let k_passes = if k_lo == k_hi {
            k_lo
        } else {
            rng.gen_range(k_lo..=k_hi)
        };
        let bptt_passes = match bptt_cap {
            Some(cap) => k_passes.min(cap.max(1)),
            None => k_passes,
        };
        let lr = cosine_lr_bounds(step, steps, peak_lr, min_lr);

        model.zero_grads(env)?;
        let met = model.forward_backward_lm_bf16(
            env,
            kb,
            &pb.input_ids,
            &pb.targets,
            Some(&pb.weights),
            pb.b,
            pb.t,
            k_passes,
            bptt_passes,
            1.0,
            0,
        )?;
        if !met.loss.is_finite() {
            bail!(
                "[{phase_name}] non-finite loss ({}) at step {}/{}",
                met.loss,
                step + 1,
                steps
            );
        }
        let gnorm = model.adamw_step(env, kb, lr, weight_decay, grad_clip)?;
        if !gnorm.is_finite() {
            eprintln!(
                "[{phase_name}] WARN step {}/{}: skipped non-finite gradient norm ({gnorm})",
                step + 1,
                steps
            );
            continue;
        }
        if gnorm > max_grad_norm {
            max_grad_norm = gnorm;
        }

        if step == 0 {
            initial_loss = met.loss;
        }
        final_loss = met.loss;
        if recent_losses.len() == 25 {
            recent_losses.remove(0);
        }
        recent_losses.push(met.loss);
        tokens_seen += pb.b * pb.t;

        if step == 0 || (step + 1) % 50 == 0 || step + 1 == steps {
            span.sample_vram();
            let vram = check_nvml_vram_ks2(env)?;
            if vram > peak_vram_mib {
                peak_vram_mib = vram;
            }
            let elapsed = t0.elapsed().as_secs_f64().max(1e-6);
            eprintln!(
                "[{phase_name}] step {:>4}/{:<4} loss={:.4} lr={:.2e} K={} bptt={} gnorm={:.2} vram={:.0}MiB tok/s={:.0}",
                step + 1,
                steps,
                met.loss,
                lr,
                k_passes,
                bptt_passes,
                gnorm,
                vram,
                tokens_seen as f64 / elapsed
            );
        }

        if let Some(vb) = active_val
            && ((step + 1) % val_every == 0 || step + 1 == steps)
        {
            model.release_training_cache();
            let vloss = eval_heldin_val_loss(env, kb, model, vb, k_val, val_max_batches)? as f64;
            if vloss.is_finite() {
                final_val_loss = Some(vloss);
                let improved = best_val_loss.is_none_or(|b| vloss < b);
                if improved {
                    best_val_loss = Some(vloss);
                    best_val_step = Some(step + 1);
                    if restore_best_val {
                        let mut snap = model.snapshot_trainable(env)?;
                        for (_, _, m, v) in &mut snap.tensors {
                            *m = None;
                            *v = None;
                        }
                        best_val_snapshot = Some(snap);
                    }
                }
                eprintln!(
                    "[{phase_name}] VAL step {:>4}/{:<4} train_loss={:.4} val_loss={:.4} best_val={:.4} (step {})",
                    step + 1,
                    steps,
                    met.loss,
                    vloss,
                    best_val_loss.unwrap_or(vloss),
                    best_val_step.unwrap_or(step + 1)
                );
            }
        }
    }

    if restore_best_val
        && let (Some(snap), Some(best_v), Some(fin_v), Some(best_st)) = (
            best_val_snapshot.as_ref(),
            best_val_loss,
            final_val_loss,
            best_val_step,
        )
        && best_st < steps
        && fin_v > best_v
    {
        model.release_training_cache();
        model.restore_trainable(env, kb, snap)?;
        restored_best_val = true;
        eprintln!(
            "[{phase_name}] Restored best-val snapshot from step {best_st} (held-in ZPD val_loss {fin_v:.4} -> {best_v:.4}; prevented overfitting!)"
        );
    }

    let wall_s = t0.elapsed().as_secs_f64();
    let mean_loss_last_25 = if recent_losses.is_empty() {
        final_loss
    } else {
        recent_losses.iter().sum::<f64>() / recent_losses.len() as f64
    };

    Ok(TrainingPhaseStats {
        phase: phase_name.to_string(),
        steps,
        trainable_params: model.trainable_param_count(),
        total_params: model.total_param_count(),
        batch_size: batches[0].b,
        seq_len: batches[0].t,
        batches_available: batches.len(),
        tokens_seen,
        initial_loss,
        final_loss,
        mean_loss_last_25,
        initial_val_loss,
        best_val_loss,
        best_val_step,
        final_val_loss,
        restored_best_val,
        max_grad_norm,
        peak_vram_mib,
        wall_s,
        tokens_per_sec: tokens_seen as f64 / wall_s.max(1e-6),
    })
}

/// Verification outcome for a single GRPO Rust candidate.
#[derive(Debug, Clone)]
pub(crate) struct GrpoCandidateOutcome {
    compiled: bool,
    warnings_clean: bool,
    ks8_clean: bool,
    passed: bool,
    falsifier_pass_rate: f64,
    reward: f32,
}

/// Computes exact Stage B GRPO execution reward:
/// `0.25 * compiled + 0.55 * falsifier_pass_rate + 0.10 * warnings_clean + 0.10 * ks8_clean`,
/// plus a gentle `+0.10` format bonus when `has_code && !compiled` (eliminating missing
/// `<code>...</code>` rollouts while remaining strictly below compiling candidates),
/// strictly `-1.0` on any KS-8 violation, and `0.0` when no Rust code block was emitted.
pub(crate) fn compute_grpo_rust_reward(
    has_code: bool,
    compiled: bool,
    falsifier_pass_rate: f64,
    warnings_clean: bool,
    ks8_clean: bool,
) -> f32 {
    if !ks8_clean {
        return -1.0;
    }
    if !has_code {
        return 0.0;
    }
    let c = if compiled { 1.0f32 } else { 0.0f32 };
    let w = if compiled && warnings_clean {
        1.0f32
    } else {
        0.0f32
    };
    let k = if ks8_clean { 1.0f32 } else { 0.0f32 };
    let pr = (falsifier_pass_rate as f32).clamp(0.0, 1.0);
    let format_bonus = if has_code && !compiled {
        0.10f32
    } else {
        0.0f32
    };
    0.25 * c + 0.55 * pr + 0.10 * w + 0.10 * k + format_bonus
}

/// Parallel execution-verification of a group of `K` candidate Rust sources for an
/// `UnconstrainedRustTask` via `check_rust_source_ks8` + `RustcWasmCompiler::compile_batch`
/// + precompiled `WasmSandbox` across visible + hidden randomized Falsifier cases.
pub(crate) fn verify_grpo_candidates_batch(
    compiler: &RustcWasmCompiler,
    sandbox: &WasmSandbox,
    task: &UnconstrainedRustTask,
    candidates: &[Option<String>],
    falsifier_seed: u64,
) -> Vec<GrpoCandidateOutcome> {
    let sample_inputs = task.sample_input_strings();
    let hidden_cases = materialize_unconstrained_hidden(&task.hidden_cases, falsifier_seed);
    let total_cases = task.visible_cases.len() + hidden_cases.len();

    let mut outcomes: Vec<GrpoCandidateOutcome> = Vec::with_capacity(candidates.len());
    let mut compile_indices: Vec<usize> = Vec::new();
    let mut compile_jobs: Vec<CompileJob> = Vec::new();

    for (ci, code_opt) in candidates.iter().enumerate() {
        let Some(code) = code_opt else {
            outcomes.push(GrpoCandidateOutcome {
                compiled: false,
                warnings_clean: false,
                ks8_clean: true,
                passed: false,
                falsifier_pass_rate: 0.0,
                reward: compute_grpo_rust_reward(false, false, 0.0, false, true),
            });
            continue;
        };
        let ks8 = check_rust_source_ks8(code, &sample_inputs);
        if !ks8.passed {
            outcomes.push(GrpoCandidateOutcome {
                compiled: false,
                warnings_clean: false,
                ks8_clean: false,
                passed: false,
                falsifier_pass_rate: 0.0,
                reward: compute_grpo_rust_reward(true, false, 0.0, false, false),
            });
            continue;
        }
        let wrapped = wrap_unconstrained_solution(code, task.abi, false);
        compile_jobs.push(CompileJob::new(
            format!("{}_g{}_c{ci}", task.id, falsifier_seed & 0xFFFF),
            wrapped,
            task.abi.compile_mode(),
        ));
        compile_indices.push(ci);
        outcomes.push(GrpoCandidateOutcome {
            compiled: false,
            warnings_clean: false,
            ks8_clean: true,
            passed: false,
            falsifier_pass_rate: 0.0,
            reward: compute_grpo_rust_reward(true, false, 0.0, false, true),
        });
    }

    if compile_jobs.is_empty() {
        return outcomes;
    }

    let compile_results = compiler.compile_batch(&compile_jobs);
    for (job_idx, comp) in compile_results.into_iter().enumerate() {
        let ci = compile_indices[job_idx];
        if !comp.success {
            continue;
        }
        let Ok(compiled_mod) = sandbox.compile_module(&comp.wasm_bytes) else {
            continue;
        };

        let mut passed_cases = 0usize;
        for inp in task.visible_cases.iter().chain(hidden_cases.iter()) {
            if eval_unconstrained_single_case(sandbox, &compiled_mod, &task.oracle, inp) {
                passed_cases += 1;
            }
        }
        let pass_rate = if total_cases > 0 {
            passed_cases as f64 / total_cases as f64
        } else {
            0.0
        };
        let passed = total_cases > 0 && passed_cases == total_cases;
        let reward = compute_grpo_rust_reward(true, true, pass_rate, comp.warnings_clean, true);
        outcomes[ci] = GrpoCandidateOutcome {
            compiled: true,
            warnings_clean: comp.warnings_clean,
            ks8_clean: true,
            passed,
            falsifier_pass_rate: pass_rate,
            reward,
        };
    }

    outcomes
}

/// Real Execution-Verified GPU GRPO + Expert Iteration loop for Stage B (Phase B2).
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_stage_b_grpo(
    env: &CudaEnv,
    kb: &KernelBank,
    model: &mut LoopedTransformer,
    tok: &ByteBpeTokenizer,
    compiler: &RustcWasmCompiler,
    sandbox: &WasmSandbox,
    english_replay_batches: &[PackedBatch],
    opts: &StageBOpts,
    span: &mut ProvenanceSpan<'_>,
) -> Result<GrpoPhaseStats> {
    let t0 = Instant::now();
    let total_tasks_pool = (opts.grpo_rounds * opts.grpo_tasks_per_round).max(8);
    let grpo_tasks = generate_heldin_grpo_rust_tasks(2026_0701, total_tasks_pool);

    // Freeze pre-GRPO trainable weights as reference policy (data-only snapshot -> zero extra VRAM!).
    let mut ref_snapshot = model.snapshot_trainable(env)?;
    for (_, _, m, v) in &mut ref_snapshot.tensors {
        *m = None;
        *v = None;
    }

    let k_grpo = 6usize.min(model.cfg.max_lora_passes.max(1));
    let bptt_grpo = k_grpo.min(6);
    let mut ei_buffer: Vec<DialogueExample> = Vec::new();
    let mut ei_seen_ids: HashSet<String> = HashSet::new();

    let mut tasks_attempted = 0usize;
    let mut total_candidates_evaluated = 0usize;
    let mut groups_updated = 0usize;
    let mut groups_skipped_degenerate = 0usize;
    let mut ks8_violations_penalized = 0usize;
    let mut candidates_compiled = 0usize;
    let mut candidates_passed_all = 0usize;
    let mut falsifier_pass_rate_sum = 0.0f64;
    let mut reward_sum = 0.0f64;
    let mut kl_sum = 0.0f64;
    let mut policy_loss_sum = 0.0f64;
    let mut ei_sft_steps = 0usize;
    let mut english_replay_steps = 0usize;

    for round in 0..opts.grpo_rounds {
        for slot in 0..opts.grpo_tasks_per_round {
            let task_idx = (round * opts.grpo_tasks_per_round + slot) % grpo_tasks.len();
            let task = &grpo_tasks[task_idx];
            tasks_attempted += 1;

            let user_msg = format_unconstrained_rust_prompt(task);
            let prompt_str =
                format_prompt_for_inference(HAEC_SYSTEM_PROMPT, &[("user", &user_msg)]);
            let mut prompt_u32 = tok.encode_with_specials(&prompt_str);
            if prompt_u32.first().copied() != Some(BOS_ID) {
                prompt_u32.insert(0, BOS_ID);
            }

            let gen_cfg = DecodeSettings {
                max_new_tokens: 360,
                temperature: 0.75,
                top_k: 40,
                top_p: 0.95,
                k_passes: k_grpo,
                k_min_adaptive: 0,
                kl_exit_threshold: 5e-4,
                max_retrieve_turns: 0,
                seed: 2026_7000u64
                    .wrapping_add((round as u64).wrapping_mul(1009))
                    .wrapping_add((slot as u64).wrapping_mul(37)),
            };
            let rollouts = generate_pass_k_batch(env, kb, model, tok, &prompt_str, 4, &gen_cfg)?;
            if rollouts.len() < 2 {
                groups_skipped_degenerate += 1;
                continue;
            }
            let group_b = rollouts.len();
            let cand_codes: Vec<Option<String>> =
                rollouts.iter().map(|r| r.extracted_code.clone()).collect();
            let falsifier_seed = 2026_7700u64
                ^ ((round as u64).wrapping_mul(997))
                ^ ((task_idx as u64).wrapping_mul(131));
            let outcomes =
                verify_grpo_candidates_batch(compiler, sandbox, task, &cand_codes, falsifier_seed);

            let mut rewards = Vec::with_capacity(group_b);
            let mut best_ei_idx: Option<(usize, bool, bool, f32)> = None;
            for (ci, out) in outcomes.iter().enumerate() {
                total_candidates_evaluated += 1;
                rewards.push(out.reward);
                reward_sum += out.reward as f64;
                falsifier_pass_rate_sum += out.falsifier_pass_rate;
                if !out.ks8_clean {
                    ks8_violations_penalized += 1;
                }
                if out.compiled {
                    candidates_compiled += 1;
                }
                if out.passed {
                    candidates_passed_all += 1;
                }
                // Capture passing or high-pass (>= 0.85) KS-8-clean solutions for Expert Iteration,
                // prioritizing full-pass and warning-clean candidates!
                if out.compiled
                    && out.ks8_clean
                    && (out.passed || out.falsifier_pass_rate >= 0.85)
                    && best_ei_idx.is_none_or(|(_, prev_p, prev_w, prev_r)| {
                        (out.passed, out.warnings_clean, out.reward) > (prev_p, prev_w, prev_r)
                    })
                {
                    best_ei_idx = Some((ci, out.passed, out.warnings_clean, out.reward));
                }
            }
            if let Some((ci, _, _, _)) = best_ei_idx
                && ei_seen_ids.insert(task.id.clone())
            {
                ei_buffer.push(DialogueExample {
                    id: format!("ei_{}", task.id),
                    category: "grpo_expert_iteration".to_string(),
                    turns: vec![
                        DialogueTurn::system(HAEC_SYSTEM_PROMPT),
                        DialogueTurn::user(user_msg.clone()),
                        DialogueTurn::assistant(rollouts[ci].full_text.clone()),
                    ],
                    requires_retrieve: false,
                    is_refusal: false,
                    is_anti_sycophancy: false,
                    rust_code: rollouts[ci].extracted_code.clone(),
                });
            }

            let advantages = compute_grpo_advantages(&rewards, 1e-4);
            if advantages.iter().all(|&a| a.abs() < 1e-6) {
                groups_skipped_degenerate += 1;
                continue;
            }

            // Build rectangular `[group_b, t_grpo]` GRPO tensors masking strictly response tokens.
            let max_raw = opts.seq_len + 1;
            let mut seqs: Vec<Vec<u32>> = Vec::with_capacity(group_b);
            let mut max_seq_len = 0usize;
            for r in &rollouts {
                let mut s =
                    Vec::with_capacity((prompt_u32.len() + r.tokens.len() + 1).min(max_raw));
                s.extend_from_slice(&prompt_u32);
                s.extend_from_slice(&r.tokens);
                if s.last().copied() != Some(EOT_ID) && s.len() < max_raw {
                    s.push(EOT_ID);
                }
                if s.len() > max_raw {
                    s.truncate(max_raw);
                }
                max_seq_len = max_seq_len.max(s.len());
                seqs.push(s);
            }
            if max_seq_len < 2 || prompt_u32.len() >= max_raw {
                groups_skipped_degenerate += 1;
                continue;
            }
            let t_grpo = (max_seq_len - 1).min(opts.seq_len).max(1);
            let mut input_ids = vec![PAD_ID as i32; group_b * t_grpo];
            let mut targets = vec![-1i32; group_b * t_grpo];
            let mut token_mask = vec![0.0f32; group_b * t_grpo];
            let mut active_cnt = 0usize;

            for (bi, s) in seqs.iter().enumerate() {
                let pairs = s.len().saturating_sub(1).min(t_grpo);
                for ti in 0..pairs {
                    let idx = bi * t_grpo + ti;
                    input_ids[idx] = s[ti] as i32;
                    targets[idx] = s[ti + 1] as i32;
                    if ti + 1 >= prompt_u32.len() {
                        token_mask[idx] = 1.0;
                        active_cnt += 1;
                    }
                }
            }
            if active_cnt == 0 {
                groups_skipped_degenerate += 1;
                continue;
            }

            // Compute exact reference logprobs from frozen pre-GRPO snapshot (zero extra VRAM!).
            let live_snapshot = model.snapshot_trainable(env)?;
            model.restore_trainable(env, kb, &ref_snapshot)?;
            let ref_logprobs = model
                .forward_logprobs_bf16(env, kb, &input_ids, &targets, group_b, t_grpo, k_grpo)?;
            model.restore_trainable(env, kb, &live_snapshot)?;

            model.zero_grads(env)?;
            let stats = model.forward_backward_grpo_bf16(
                env,
                kb,
                &input_ids,
                &targets,
                &token_mask,
                &advantages,
                &ref_logprobs,
                opts.beta_kl,
                group_b,
                t_grpo,
                k_grpo,
                bptt_grpo,
            )?;
            if stats.policy_loss.is_finite() && stats.mean_kl.is_finite() {
                let _gnorm = model.adamw_step(env, kb, opts.lr_grpo, 0.01, 1.0)?;
                groups_updated += 1;
                kl_sum += stats.mean_kl;
                policy_loss_sum += stats.policy_loss;
            } else {
                groups_skipped_degenerate += 1;
            }
        }

        // Expert Iteration replay (2..=4 clean SFT steps on verified passing solutions) + 1 English replay step!
        if !ei_buffer.is_empty() {
            let ei_batches = pack_dialogue_batches(
                &ei_buffer,
                tok,
                opts.batch_size.min(4),
                opts.seq_len,
                2026_7500u64.wrapping_add(round as u64),
            );
            let n_ei_steps = ei_batches.len().clamp(2, 4);
            for s in 0..n_ei_steps {
                let pb = &ei_batches[s % ei_batches.len()];
                model.zero_grads(env)?;
                let met = model.forward_backward_lm_bf16(
                    env,
                    kb,
                    &pb.input_ids,
                    &pb.targets,
                    Some(&pb.weights),
                    pb.b,
                    pb.t,
                    k_grpo,
                    bptt_grpo,
                    1.0,
                    0,
                )?;
                if met.loss.is_finite() {
                    let _ = model.adamw_step(env, kb, opts.lr_grpo * 2.0, 0.01, 1.0)?;
                    ei_sft_steps += 1;
                }
            }
        }
        if !english_replay_batches.is_empty() {
            let pb = &english_replay_batches[round % english_replay_batches.len()];
            model.zero_grads(env)?;
            let met = model.forward_backward_lm_bf16(
                env,
                kb,
                &pb.input_ids,
                &pb.targets,
                Some(&pb.weights),
                pb.b,
                pb.t,
                k_grpo,
                bptt_grpo,
                1.0,
                0,
            )?;
            if met.loss.is_finite() {
                let _ = model.adamw_step(env, kb, opts.lr_grpo, 0.01, 1.0)?;
                english_replay_steps += 1;
            }
        }

        span.sample_vram();
        let vram = check_nvml_vram_ks2(env)?;
        eprintln!(
            "[stage_b2_grpo] round {}/{} updated={} skipped={} compiled={}/{} passed={} ei_buf={} vram={:.0}MiB",
            round + 1,
            opts.grpo_rounds,
            groups_updated,
            groups_skipped_degenerate,
            candidates_compiled,
            total_candidates_evaluated,
            candidates_passed_all,
            ei_buffer.len(),
            vram
        );
    }

    Ok(GrpoPhaseStats {
        rounds: opts.grpo_rounds,
        tasks_attempted,
        total_candidates_evaluated,
        groups_updated,
        groups_skipped_degenerate,
        ks8_violations_penalized,
        candidates_compiled,
        candidates_passed_all,
        mean_falsifier_pass_rate: if total_candidates_evaluated > 0 {
            falsifier_pass_rate_sum / total_candidates_evaluated as f64
        } else {
            0.0
        },
        mean_reward: if total_candidates_evaluated > 0 {
            reward_sum / total_candidates_evaluated as f64
        } else {
            0.0
        },
        mean_kl: if groups_updated > 0 {
            kl_sum / groups_updated as f64
        } else {
            0.0
        },
        mean_policy_loss: if groups_updated > 0 {
            policy_loss_sum / groups_updated as f64
        } else {
            0.0
        },
        ei_verified_trajectories: ei_buffer.len(),
        ei_sft_steps,
        english_replay_steps,
        wall_s: t0.elapsed().as_secs_f64(),
    })
}
