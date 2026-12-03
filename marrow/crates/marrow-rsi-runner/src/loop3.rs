//! Loop 3 — real GPU GRPO/RLOO LoRA deltas, matched replay-only control and the 10-step KS-1/KS-10
//! watch with automatic snapshot restoration.

use anyhow::Result;
use ed25519_dalek::{SigningKey, VerifyingKey};
use marrow_cuda::CudaEnv;
use marrow_curriculum::PackedBatch;
use marrow_kernels::KernelBank;
use marrow_memory::LocalRagEngine;
use marrow_nn::{LoopedTransformer, TrainableSnapshot};
use marrow_rsi::{
    AstDiversityMonitor, KS1_MAX_RETENTION_DROP, KS10_MAX_AST_DIVERSITY_DROP, PulleyLoopExitPolicy,
    RsiV2Ledger, SignedRsiV2Revert,
};
use marrow_token::prompt::{HAEC_SYSTEM_PROMPT, format_prompt_for_inference};
use marrow_token::{
    BOS_ID, ByteBpeTokenizer, ERR_END_ID, ERR_START_ID, PAD_ID, RESULT_END_ID, RESULT_START_ID,
};
use marrow_train::{
    DecodeOutcome, DecodeSettings, PulleyPassPolicyAdapter, eval_legacy_nursery_retention,
    generate_with_rag,
};

use crate::loop1::GrpoPromptGroup;
use crate::report::TenStepWatchReport;

/// Packs a `(prompt_ids, rollouts, advantages)` group into uniform `[B, T]` GRPO tensors with
/// exact shifted targets, strict prompt/tool masking (`0.0` on prompt, `<result>`, `<err>`, pad;
/// `1.0` strictly on generated assistant tokens), and precomputed `ref_logprobs`.
pub(crate) fn build_grpo_prompt_group(
    env: &CudaEnv,
    kb: &KernelBank,
    model: &LoopedTransformer,
    prompt_ids: &[u32],
    rollouts: &[DecodeOutcome],
    advantages: &[f32],
    max_seq_len: usize,
    k_passes: usize,
) -> Result<Option<GrpoPromptGroup>> {
    let b = rollouts.len().min(advantages.len());
    if b < 2 || prompt_ids.is_empty() || max_seq_len < 16 {
        return Ok(None);
    }

    let mut sequences: Vec<(Vec<u32>, usize)> = Vec::with_capacity(b);
    let mut max_len_seen = 0usize;

    for r in &rollouts[..b] {
        let mut p_slice = prompt_ids.to_vec();
        if p_slice.first().copied() != Some(BOS_ID) {
            p_slice.insert(0, BOS_ID);
        }
        // Keep at least 24 response token slots if prompt is very long.
        let max_prompt = max_seq_len.saturating_sub(24).max(8);
        if p_slice.len() > max_prompt {
            let tail_start = p_slice.len() - (max_prompt - 1);
            let mut trimmed = Vec::with_capacity(max_prompt);
            trimmed.push(BOS_ID);
            trimmed.extend_from_slice(&p_slice[tail_start..]);
            p_slice = trimmed;
        }
        let prompt_len = p_slice.len();
        let mut seq = p_slice;
        let room = (max_seq_len + 1).saturating_sub(seq.len());
        let take_resp = r.tokens.len().min(room);
        seq.extend_from_slice(&r.tokens[..take_resp]);
        if seq.len() < 2 {
            continue;
        }
        max_len_seen = max_len_seen.max(seq.len() - 1);
        sequences.push((seq, prompt_len));
    }

    if sequences.len() != b || max_len_seen == 0 {
        return Ok(None);
    }

    // Round T up cleanly (min 16, capped at max_seq_len) for efficient SM 8.6 tensor-core GEMMs.
    let t = max_len_seen.clamp(16, max_seq_len);
    let mut input_ids = vec![PAD_ID as i32; b * t];
    let mut targets = vec![-1i32; b * t];
    let mut token_mask = vec![0.0f32; b * t];
    let mut active_tokens = 0usize;

    for (bi, (seq, prompt_len)) in sequences.iter().enumerate() {
        let base = bi * t;
        let pairs = seq.len().saturating_sub(1).min(t);
        let mut in_result = false;
        let mut in_err = false;
        for ti in 0..pairs {
            let inp = seq[ti];
            let tgt = seq[ti + 1];
            input_ids[base + ti] = inp as i32;
            targets[base + ti] = tgt as i32;

            if tgt == RESULT_START_ID {
                in_result = true;
            } else if tgt == RESULT_END_ID {
                in_result = false;
                continue;
            } else if tgt == ERR_START_ID {
                in_err = true;
            } else if tgt == ERR_END_ID {
                in_err = false;
                continue;
            }

            if ti + 1 >= *prompt_len && tgt != PAD_ID && !in_result && !in_err {
                token_mask[base + ti] = 1.0;
                active_tokens += 1;
            }
        }
    }

    if active_tokens == 0 {
        return Ok(None);
    }

    let ref_logprobs =
        model.forward_logprobs_bf16(env, kb, &input_ids, &targets, b, t, k_passes)?;
    Ok(Some(GrpoPromptGroup {
        input_ids,
        targets,
        token_mask,
        advantages: advantages[..b].to_vec(),
        ref_logprobs,
        b,
        t,
    }))
}

/// Runs matched replay-only steps on `control_model` over static anchor batches ONLY
/// (ZERO Loop 1 self-play, ZERO Loop 2 `haec_std`, ZERO Loop 3 GRPO, ZERO Loop 4 Pulley tools).
pub(crate) fn run_matched_replay_control_steps(
    env: &CudaEnv,
    kb: &KernelBank,
    control_model: &mut LoopedTransformer,
    anchor_batches: &[PackedBatch],
    steps: usize,
    lr: f32,
    k_passes: usize,
    k_bptt: usize,
    step_offset: usize,
) -> Result<usize> {
    if anchor_batches.is_empty() || steps == 0 {
        return Ok(0);
    }
    let mut done = 0usize;
    for s in 0..steps {
        let pb = &anchor_batches[(step_offset + s) % anchor_batches.len()];
        control_model.zero_grads(env)?;
        if control_model.cfg.use_bf16 {
            let _ = control_model.forward_backward_lm_bf16(
                env,
                kb,
                &pb.input_ids,
                &pb.targets,
                Some(&pb.weights),
                pb.b,
                pb.t,
                k_passes,
                k_bptt,
                1.0,
                0,
            )?;
        } else {
            let _ = control_model.forward_backward_lm(
                env,
                kb,
                &pb.input_ids,
                &pb.targets,
                pb.b,
                pb.t,
                k_passes,
                k_bptt,
                1.0,
                0,
            )?;
        }
        let _ = control_model.adamw_step(env, kb, lr, 0.01, 1.0)?;
        done += 1;
    }
    control_model.release_training_cache();
    Ok(done)
}

/// Runs the mandatory 10-step KS-1 / KS-10 retention watch immediately after signing a
/// `LoraWeightDelta` into `RsiV2Ledger`.
///
/// Monitors legacy nursery retention, live English probe diversity (`AstDiversityMonitor`),
/// and NVML VRAM cap across 10 watch steps. If ANY watch step detects `nursery_drop > 0.03`
/// (`KS-1`) or `ast_diversity_drop > 0.20` (`KS-10`), IMMEDIATELY restores `pre_snap` bit-for-bit
/// and appends a founder-signed `SignedRsiV2Revert` targeting `lora_delta_id` to `RsiV2Ledger`!
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_10_step_ks1_watch(
    env: &CudaEnv,
    kb: &KernelBank,
    model: &mut LoopedTransformer,
    tok: &ByteBpeTokenizer,
    haec_rag: &LocalRagEngine,
    loop_policy: &PulleyLoopExitPolicy,
    pre_snap: &TrainableSnapshot,
    ledger: &mut RsiV2Ledger,
    founder_sk: &SigningKey,
    founder_vk: &VerifyingKey,
    diversity_monitor: &mut AstDiversityMonitor,
    baseline_nursery_ret: f64,
    lora_delta_id: &str,
    gen_idx: usize,
    seed: u64,
) -> Result<TenStepWatchReport> {
    const WATCH_PROMPTS: &[&str] = &[
        "Explain concisely why `i32::MIN.abs()` can overflow in Rust and how to handle it safely.",
        "If all pure `#![no_std]` Wasm modules have zero host imports, can one open a TCP socket? Answer precisely.",
        "Summarize the difference between borrowing `&T` and moving ownership `T` in two sentences.",
        "What information is missing if asked for the exact exit code of an unshown script? Apply Axiom A4.",
        "Refute this false claim concisely: 'In Rust, `&mut T` implements `Copy` so two mutable references can alias.'",
    ];
    let k_eval = 4usize.min(model.cfg.max_lora_passes.max(1));
    let mut max_nursery_drop = 0.0f64;
    let mut max_ast_drop = diversity_monitor.diversity_drop();

    for w_step in 1..=10usize {
        // 1. Live GPU legacy nursery retention probe.
        let n_eps = 8usize + (w_step % 3) * 2;
        let nursery_acc = eval_legacy_nursery_retention(env, kb, model, tok, n_eps)?;
        let nursery_drop = (baseline_nursery_ret - nursery_acc).max(0.0);
        if nursery_drop > max_nursery_drop {
            max_nursery_drop = nursery_drop;
        }

        // 2. Live autoregressive English stability & diversity watch probe (via Loop 4 LoopExitPolicy).
        let q_text = WATCH_PROMPTS[(gen_idx + w_step) % WATCH_PROMPTS.len()];
        let prompt = format_prompt_for_inference(HAEC_SYSTEM_PROMPT, &[("user", q_text)]);
        let w_cfg = DecodeSettings {
            max_new_tokens: 48,
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            k_passes: k_eval,
            k_min_adaptive: 2.min(k_eval),
            kl_exit_threshold: 5e-4,
            max_retrieve_turns: 1,
            seed: seed ^ ((gen_idx as u64) << 8) ^ (w_step as u64),
        };
        let mut adapter = PulleyPassPolicyAdapter(loop_policy);
        let out = generate_with_rag(
            env,
            kb,
            model,
            tok,
            Some(haec_rag),
            &prompt,
            &w_cfg,
            Some(&mut adapter),
        )?;
        if out.answer_text.split_whitespace().count() >= 4 {
            diversity_monitor.observe_english(&out.answer_text);
        }
        let ast_drop = diversity_monitor.diversity_drop();
        if ast_drop > max_ast_drop {
            max_ast_drop = ast_drop;
        }

        // 3. NVML VRAM cap check (KS-2).
        env.check_vram_cap()?;

        // 4. Hard KS-1 (> 3.0 pt) or KS-10 (> 20% diversity collapse) trigger -> IMMEDIATE ROLLBACK + SIGNED REVERT!
        let trigger = if nursery_drop > KS1_MAX_RETENTION_DROP {
            Some((
                "KS-1",
                format!(
                    "watch step {w_step}/10 nursery retention drop {:.4} > {:.4} (baseline {:.4}, observed {:.4})",
                    nursery_drop, KS1_MAX_RETENTION_DROP, baseline_nursery_ret, nursery_acc
                ),
            ))
        } else if ast_drop > KS10_MAX_AST_DIVERSITY_DROP {
            Some((
                "KS-10",
                format!(
                    "watch step {w_step}/10 AST/token diversity drop {:.4} > {:.4}",
                    ast_drop, KS10_MAX_AST_DIVERSITY_DROP
                ),
            ))
        } else {
            None
        };

        if let Some((ks_tag, reason)) = trigger {
            model.restore_trainable(env, kb, pre_snap)?;
            let revert_id = format!("gen{gen_idx:02}_revert_lora_w{w_step:02}");
            let revert = SignedRsiV2Revert::sign(
                &revert_id,
                ledger.chain_tip_sha256(),
                lora_delta_id,
                ks_tag,
                ledger.previous_active_head_sha256(),
                reason,
                founder_sk,
            )?;
            ledger.append_revert(revert, founder_vk)?;
            return Ok(TenStepWatchReport {
                steps_completed: w_step,
                max_nursery_drop,
                max_ast_diversity_drop: max_ast_drop,
                triggered_ks: Some(ks_tag.to_string()),
                reverted: true,
                revert_id: Some(revert_id),
            });
        }
    }

    Ok(TenStepWatchReport {
        steps_completed: 10,
        max_nursery_drop,
        max_ast_diversity_drop: max_ast_drop,
        triggered_ks: None,
        reverted: false,
        revert_id: None,
    })
}
