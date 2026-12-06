//! Single and batched pass@k generation with live `LocalRagEngine` retrieval, plus
//! `PrimordBridge` / `NeuralSelfMirror` outcome recording.

use anyhow::{Result, anyhow};
use console::{ChildEnvelope, PrimordBridge};
use marrow_cuda::CudaEnv;
use marrow_kernels::KernelBank;
use marrow_loop::PassContinuePolicy;
use marrow_memory::LocalRagEngine;
use marrow_mirror::{NeuralMirrorInput, NeuralMirrorOutput, NeuralSelfMirror};
use marrow_nn::{
    HostEngramTable, LoopCdConfig, LoopedKvCache, LoopedTransformer, sample_from_bf16_logits,
};
use marrow_token::{
    BOS_ID, ByteBpeTokenizer, EOS_ID, EOT_ID, PAD_ID, RESULT_END_ID, RETRIEVE_END_ID,
    RETRIEVE_START_ID,
};
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;

use crate::decode::DynPassPolicy;
use crate::decode::text::parse_outcome_texts;
use crate::{DecodeOutcome, DecodeSettings};

/// Live KV-cached autoregressive generator with native `<retrieve>...</retrieve>` tool turns,
/// adaptive-depth KL-exit (`decode_step_adaptive_bf16`) + optional Loop 4 `PassContinuePolicy`,
/// and exact `last_hidden_state` extraction for `NeuralSelfMirror`.
///
/// Whenever `RETRIEVE_END_ID` (`</retrieve>`) is generated (up to `cfg.max_retrieve_turns`),
/// extracts the query between `<retrieve>` and `</retrieve>`, executes
/// `LocalRagEngine::execute_retrieve_turn_with_token_budget` (top_k=3, max_tokens=160),
/// injects `<result>...</result>` into the live KV cache, and resumes autoregressive decoding
/// until `EOT_ID`/`EOS_ID` or `cfg.max_new_tokens`.
#[allow(clippy::too_many_arguments)]
pub fn generate_with_rag(
    env: &CudaEnv,
    kb: &KernelBank,
    model: &mut LoopedTransformer,
    tok: &ByteBpeTokenizer,
    rag: Option<&LocalRagEngine>,
    prompt: &str,
    cfg: &DecodeSettings,
    loop_policy: Option<&mut dyn PassContinuePolicy>,
) -> Result<DecodeOutcome> {
    generate_with_rag_v3(
        env,
        kb,
        model,
        tok,
        rag,
        prompt,
        cfg,
        loop_policy,
        LoopCdConfig::default(),
        None,
    )
}

/// Phase III v3 variant of [`generate_with_rag`] adding optional **LoopCD-Logits** contrastive
/// loop-pass decoding (`arXiv:2610.02185`) and optional host-RAM **Engram + Canon-4** residual
/// injection (`arXiv:2601.07372`, bit-exact via `O(1)` tail lookup per decoded token).
#[allow(clippy::too_many_arguments)]
pub fn generate_with_rag_v3(
    env: &CudaEnv,
    kb: &KernelBank,
    model: &mut LoopedTransformer,
    tok: &ByteBpeTokenizer,
    rag: Option<&LocalRagEngine>,
    prompt: &str,
    cfg: &DecodeSettings,
    mut loop_policy: Option<&mut dyn PassContinuePolicy>,
    loopcd: LoopCdConfig,
    engram: Option<&HostEngramTable>,
) -> Result<DecodeOutcome> {
    let mut prompt_u32 = tok.encode_with_specials(prompt);
    if prompt_u32.first().copied() != Some(BOS_ID) {
        prompt_u32.insert(0, BOS_ID);
    }

    let d = model.cfg.d_model;
    let v = model.cfg.vocab_size;
    let k_max = cfg.k_passes.clamp(1, model.cfg.max_lora_passes.max(1));
    let retrieve_budget = cfg.max_retrieve_turns.saturating_mul(168);
    let max_t = prompt_u32.len() + cfg.max_new_tokens + retrieve_budget + 16;

    let mut cache = LoopedKvCache::new(env, &model.cfg, 1, max_t, k_max)?;
    let prompt_i32: Vec<i32> = prompt_u32.iter().map(|&id| id as i32).collect();

    let prefill_eng = if let Some(tbl) = engram {
        let (h_eng, _) = tbl.forward_bf16(&prompt_i32, 1, prompt_i32.len(), false)?;
        Some(env.stream.clone_htod(&h_eng)?)
    } else {
        None
    };
    let first_logits_dev = model.prefill_bf16_with_engram(
        env,
        kb,
        &mut cache,
        &prompt_i32,
        1,
        prompt_i32.len(),
        k_max,
        prefill_eng.as_ref(),
    )?;
    let mut logits_host = env.stream.clone_dtoh(&first_logits_dev)?;
    let mut last_y_host: Vec<f32> = env
        .stream
        .clone_dtoh(&cache.last_y_final.slice(0..d))?
        .into_iter()
        .map(|x| x.to_f32())
        .collect();

    let mut rng = Xoshiro256PlusPlus::seed_from_u64(cfg.seed);
    let mut generated_tokens: Vec<u32> = Vec::with_capacity(cfg.max_new_tokens);
    // Tracks strictly model-generated tokens (excluding injected `<result>...</result>` tool outputs)
    // so repetition penalty never discourages quoting retrieved local documentation facts.
    let mut model_emitted_tokens: Vec<u32> = Vec::with_capacity(cfg.max_new_tokens);
    let mut all_tokens_in_cache: Vec<u32> = prompt_u32;
    let mut logprobs: Vec<f32> = Vec::with_capacity(cfg.max_new_tokens);
    let mut entropies: Vec<f32> = Vec::with_capacity(cfg.max_new_tokens);
    let mut k_used_list: Vec<usize> = Vec::with_capacity(cfg.max_new_tokens);
    let mut retrieved_queries: Vec<String> = Vec::new();
    let mut retrieve_turns_done = 0usize;
    let mut last_k_used = k_max;
    let rep_penalty = cfg.repetition_penalty();

    let use_adaptive =
        (cfg.k_min_adaptive >= 1 && cfg.k_min_adaptive < k_max) || loop_policy.is_some();
    let k_min = if cfg.k_min_adaptive >= 1 {
        cfg.k_min_adaptive.min(k_max)
    } else {
        1
    };

    let mut reusable_logits = env.alloc_bf16_uninit(v)?;

    for step_idx in 0..cfg.max_new_tokens {
        let (next_tok, lp, ent) = sample_from_bf16_logits(
            &logits_host,
            &model_emitted_tokens,
            rep_penalty,
            cfg.temperature,
            cfg.top_k,
            cfg.top_p,
            &mut rng,
        );
        generated_tokens.push(next_tok);
        model_emitted_tokens.push(next_tok);
        all_tokens_in_cache.push(next_tok);
        logprobs.push(lp);
        entropies.push(ent);
        k_used_list.push(last_k_used);

        if next_tok == EOT_ID || next_tok == EOS_ID {
            break;
        }
        if step_idx + 1 >= cfg.max_new_tokens || cache.seq_len + 1 >= cache.max_t {
            break;
        }

        // O(1) exact tail lookup for optional host-RAM Engram + Canon-4 conditional memory.
        let step_eng = if let Some(tbl) = engram {
            let tail_start = all_tokens_in_cache.len().saturating_sub(6);
            let tail_i32: Vec<i32> = all_tokens_in_cache[tail_start..]
                .iter()
                .map(|&id| id as i32)
                .collect();
            let row = tbl.forward_last_token_bf16(&tail_i32)?;
            Some(env.stream.clone_htod(&row)?)
        } else {
            None
        };

        // Native `<retrieve>...</retrieve>` tool turn interception.
        if next_tok == RETRIEVE_END_ID
            && let Some(rag_engine) = rag
            && retrieve_turns_done < cfg.max_retrieve_turns
        {
            // Step `</retrieve>` into KV cache so `last_y_final` holds the query's neural embedding.
            model.decode_step_bf16_into_with_engram(
                env,
                kb,
                &mut cache,
                &[next_tok as i32],
                1,
                k_max,
                step_eng.as_ref(),
                &mut reusable_logits,
            )?;
            let query_dense: Vec<f32> = env
                .stream
                .clone_dtoh(&cache.last_y_final.slice(0..d))?
                .into_iter()
                .map(|x| x.to_f32())
                .collect();

            // Parse query tokens between the most recent `<retrieve>` and `</retrieve>`.
            let query_end = generated_tokens.len().saturating_sub(1);
            let query_start = generated_tokens[..query_end]
                .iter()
                .rposition(|&id| id == RETRIEVE_START_ID)
                .map(|p| p + 1)
                .unwrap_or_else(|| query_end.saturating_sub(32));
            let query_text = tok
                .decode(&generated_tokens[query_start..query_end])
                .trim()
                .to_string();

            let (_hits, result_block) = rag_engine.execute_retrieve_turn_with_token_budget(
                &query_text,
                Some(&query_dense),
                3,
                1024,
                160,
                |s| tok.encode_with_specials(s).len(),
            );
            retrieved_queries.push(query_text);
            retrieve_turns_done += 1;

            let mut result_tokens = tok.encode_with_specials(&result_block);
            let room = cache.max_t.saturating_sub(all_tokens_in_cache.len() + 2);
            if result_tokens.len() > room {
                result_tokens.truncate(room);
                if room > 0 && result_tokens.last().copied() != Some(RESULT_END_ID) {
                    if let Some(last) = result_tokens.last_mut() {
                        *last = RESULT_END_ID;
                    }
                }
            }

            if !result_tokens.is_empty() {
                generated_tokens.extend_from_slice(&result_tokens);
                all_tokens_in_cache.extend_from_slice(&result_tokens);
                // Re-prefill full sequence in one fast batched Flash-Decode pass so all K loop
                // KV cache slots stay exact without 160 separate single-token kernel loops.
                let full_i32: Vec<i32> = all_tokens_in_cache.iter().map(|&id| id as i32).collect();
                let re_eng = if let Some(tbl) = engram {
                    let (h_eng, _) = tbl.forward_bf16(&full_i32, 1, full_i32.len(), false)?;
                    Some(env.stream.clone_htod(&h_eng)?)
                } else {
                    None
                };
                let pre_dev = model.prefill_bf16_with_engram(
                    env,
                    kb,
                    &mut cache,
                    &full_i32,
                    1,
                    full_i32.len(),
                    k_max,
                    re_eng.as_ref(),
                )?;
                logits_host = env.stream.clone_dtoh(&pre_dev)?;
                last_y_host = env
                    .stream
                    .clone_dtoh(&cache.last_y_final.slice(0..d))?
                    .into_iter()
                    .map(|x| x.to_f32())
                    .collect();
                last_k_used = k_max;
            } else {
                logits_host = env.stream.clone_dtoh(&reusable_logits)?;
                last_y_host = query_dense;
                last_k_used = k_max;
            }
            continue;
        }

        // Standard next-token decode step (fixed-K, LoopCD-Logits, or live adaptive KL-exit).
        if use_adaptive {
            let mut wrapped_pol = loop_policy.as_mut().map(|p| DynPassPolicy(&mut **p));
            let (l_dev, trace) = model.decode_step_adaptive_bf16_with_engram(
                env,
                kb,
                &mut cache,
                &[next_tok as i32],
                1,
                k_min,
                k_max,
                cfg.kl_exit_threshold,
                wrapped_pol.as_mut(),
                step_eng.as_ref(),
            )?;
            last_k_used = trace.exited_at.max(1);
            logits_host = env.stream.clone_dtoh(&l_dev)?;
        } else if loopcd.is_enabled() && k_max > 1 {
            logits_host = model.decode_step_loopcd_bf16_with_engram(
                env,
                kb,
                &mut cache,
                &[next_tok as i32],
                1,
                k_max,
                loopcd,
                step_eng.as_ref(),
            )?;
            last_k_used = k_max;
        } else {
            model.decode_step_bf16_into_with_engram(
                env,
                kb,
                &mut cache,
                &[next_tok as i32],
                1,
                k_max,
                step_eng.as_ref(),
                &mut reusable_logits,
            )?;
            last_k_used = k_max;
            logits_host = env.stream.clone_dtoh(&reusable_logits)?;
        }
        last_y_host = env
            .stream
            .clone_dtoh(&cache.last_y_final.slice(0..d))?
            .into_iter()
            .map(|x| x.to_f32())
            .collect();
    }

    // Fallback hidden-state extraction if zero tokens were decoded.
    if last_y_host.len() != d && !all_tokens_in_cache.is_empty() {
        let ids_i32: Vec<i32> = all_tokens_in_cache.iter().map(|&id| id as i32).collect();
        let (_mean_h, last_h) =
            model.extract_hidden_states_bf16(env, kb, &ids_i32, 1, ids_i32.len(), k_max)?;
        if let Some(h) = last_h.into_iter().next() {
            last_y_host = h;
        }
    }

    Ok(parse_outcome_texts(
        tok,
        &generated_tokens,
        retrieved_queries,
        &logprobs,
        &entropies,
        &k_used_list,
        last_y_host,
    ))
}

/// Batched KV-cached GPU decoder applying gentle Keskar repetition penalty + 4-gram loop guard
/// across `b` parallel rollout streams from the same prompt.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_batched_decode_penalized(
    env: &CudaEnv,
    kb: &KernelBank,
    model: &mut LoopedTransformer,
    tok: &ByteBpeTokenizer,
    prompt_i32: &[i32],
    b: usize,
    max_new_tokens: usize,
    temperature: f32,
    top_k: usize,
    top_p: f32,
    repetition_penalty: f32,
    k_max: usize,
    k_min_adaptive: Option<usize>,
    kl_exit_threshold: f32,
    seed: u64,
) -> Result<Vec<DecodeOutcome>> {
    if b == 0 || prompt_i32.is_empty() {
        return Ok(Vec::new());
    }
    let prompt_len = prompt_i32.len();
    let max_t = prompt_len + max_new_tokens + 2;
    let d = model.cfg.d_model;
    let v = model.cfg.vocab_size;

    let mut cache = LoopedKvCache::new(env, &model.cfg, b, max_t, k_max)?;
    let mut flat_prompt = Vec::with_capacity(b * prompt_len);
    for _ in 0..b {
        flat_prompt.extend_from_slice(prompt_i32);
    }

    let first_logits_dev =
        model.prefill_bf16(env, kb, &mut cache, &flat_prompt, b, prompt_len, k_max)?;
    let mut logits_host = env.stream.clone_dtoh(&first_logits_dev)?;
    let mut last_y_host = env.stream.clone_dtoh(&cache.last_y_final.slice(0..b * d))?;

    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
    let mut tokens_per_b: Vec<Vec<u32>> =
        (0..b).map(|_| Vec::with_capacity(max_new_tokens)).collect();
    let mut lps_per_b: Vec<Vec<f32>> = (0..b).map(|_| Vec::with_capacity(max_new_tokens)).collect();
    let mut ents_per_b: Vec<Vec<f32>> =
        (0..b).map(|_| Vec::with_capacity(max_new_tokens)).collect();
    let mut k_per_b: Vec<Vec<usize>> = (0..b).map(|_| Vec::with_capacity(max_new_tokens)).collect();
    let mut last_h_per_b: Vec<Vec<f32>> = (0..b)
        .map(|bi| {
            last_y_host[bi * d..(bi + 1) * d]
                .iter()
                .map(|x| x.to_f32())
                .collect()
        })
        .collect();
    let mut finished = vec![false; b];
    let mut next_tokens = vec![PAD_ID as i32; b];
    let mut last_k_used = k_max;
    let mut reusable_logits = env.alloc_bf16_uninit(b * v)?;

    for step_idx in 0..max_new_tokens {
        let mut all_done = true;
        for bi in 0..b {
            if finished[bi] {
                continue;
            }
            let row = &logits_host[bi * v..(bi + 1) * v];
            let (next_tok, lp, ent) = sample_from_bf16_logits(
                row,
                &tokens_per_b[bi],
                repetition_penalty,
                temperature,
                top_k,
                top_p,
                &mut rng,
            );
            tokens_per_b[bi].push(next_tok);
            lps_per_b[bi].push(lp);
            ents_per_b[bi].push(ent);
            k_per_b[bi].push(last_k_used);
            last_h_per_b[bi] = last_y_host[bi * d..(bi + 1) * d]
                .iter()
                .map(|x| x.to_f32())
                .collect();
            next_tokens[bi] = next_tok as i32;
            if next_tok == EOT_ID || next_tok == EOS_ID {
                finished[bi] = true;
            } else {
                all_done = false;
            }
        }
        if all_done || step_idx + 1 >= max_new_tokens || cache.seq_len + 1 >= cache.max_t {
            break;
        }

        if let Some(k_min) = k_min_adaptive {
            let mut no_pol: Option<fn(usize, u32, u32, usize) -> bool> = None;
            let (l_dev, trace) = model.decode_step_adaptive_bf16(
                env,
                kb,
                &mut cache,
                &next_tokens,
                b,
                k_min,
                k_max,
                kl_exit_threshold,
                no_pol.as_mut(),
            )?;
            last_k_used = trace.exited_at.max(1);
            logits_host = env.stream.clone_dtoh(&l_dev)?;
        } else {
            model.decode_step_bf16_into(
                env,
                kb,
                &mut cache,
                &next_tokens,
                b,
                k_max,
                &mut reusable_logits,
            )?;
            last_k_used = k_max;
            logits_host = env.stream.clone_dtoh(&reusable_logits)?;
        }
        last_y_host = env.stream.clone_dtoh(&cache.last_y_final.slice(0..b * d))?;
    }

    let mut outcomes = Vec::with_capacity(b);
    for bi in 0..b {
        if !finished[bi] && !tokens_per_b[bi].is_empty() {
            last_h_per_b[bi] = last_y_host[bi * d..(bi + 1) * d]
                .iter()
                .map(|x| x.to_f32())
                .collect();
        }
        outcomes.push(parse_outcome_texts(
            tok,
            &tokens_per_b[bi],
            Vec::new(),
            &lps_per_b[bi],
            &ents_per_b[bi],
            &k_per_b[bi],
            std::mem::take(&mut last_h_per_b[bi]),
        ));
    }

    Ok(outcomes)
}

/// Fast parallel `B = k_samples` rollout generator with exact `LoopedKvCache`, Keskar repetition
/// penalty (`1.12`), and 4-gram loop guard.
///
/// Always generates rollout `0` greedily (`temperature = 0.0`, exact `pass@1`) and rollouts
/// `1..k_samples` in a single batched GPU pass with `temperature`/`top_k`/`top_p` and distinct
/// PRNG draws so `pass@k` explores diverse solutions without sacrificing `pass@1` determinism.
pub fn generate_pass_k_batch(
    env: &CudaEnv,
    kb: &KernelBank,
    model: &mut LoopedTransformer,
    tok: &ByteBpeTokenizer,
    prompt: &str,
    k_samples: usize,
    cfg: &DecodeSettings,
) -> Result<Vec<DecodeOutcome>> {
    if k_samples == 0 {
        return Ok(Vec::new());
    }
    let mut prompt_u32 = tok.encode_with_specials(prompt);
    if prompt_u32.first().copied() != Some(BOS_ID) {
        prompt_u32.insert(0, BOS_ID);
    }
    let prompt_i32: Vec<i32> = prompt_u32.into_iter().map(|id| id as i32).collect();
    let k_max = cfg.k_passes.clamp(1, model.cfg.max_lora_passes.max(1));
    let k_min_adaptive = if cfg.k_min_adaptive >= 1 && cfg.k_min_adaptive < k_max {
        Some(cfg.k_min_adaptive)
    } else {
        None
    };
    let rep_penalty = cfg.repetition_penalty();

    let mut outcomes = Vec::with_capacity(k_samples);

    // Rollout 0: deterministic greedy (`pass@1`) with repetition & 4-gram loop guard.
    let mut greedy = run_batched_decode_penalized(
        env,
        kb,
        model,
        tok,
        &prompt_i32,
        1,
        cfg.max_new_tokens,
        0.0,
        0,
        1.0,
        rep_penalty,
        k_max,
        k_min_adaptive,
        cfg.kl_exit_threshold,
        cfg.seed,
    )?;
    if let Some(r0) = greedy.pop() {
        outcomes.push(r0);
    }

    // Rollouts 1..k_samples: parallel batched GPU sampling with repetition & 4-gram loop guard.
    if k_samples > 1 {
        let n_sampled = k_samples - 1;
        let sample_temp = if cfg.temperature > 0.0 {
            cfg.temperature
        } else {
            0.7
        };
        let sample_top_p = if cfg.top_p > 0.0 && cfg.top_p <= 1.0 {
            cfg.top_p
        } else {
            0.95
        };
        let sampled = run_batched_decode_penalized(
            env,
            kb,
            model,
            tok,
            &prompt_i32,
            n_sampled,
            cfg.max_new_tokens,
            sample_temp,
            cfg.top_k,
            sample_top_p,
            rep_penalty,
            k_max,
            k_min_adaptive,
            cfg.kl_exit_threshold,
            cfg.seed.wrapping_add(0x9E37_79B9_7F4A_7C15),
        )?;
        outcomes.extend(sampled);
    }

    Ok(outcomes)
}

/// Appends a live `DecodeOutcome` to the containment-safe `console::PrimordBridge` outbox JSONL.
pub fn record_outcome_to_bridge(
    bridge: &PrimordBridge,
    seq: u64,
    task_id: &str,
    outcome: &DecodeOutcome,
    ccs: f32,
    craving: f32,
) -> Result<ChildEnvelope> {
    let k_used = outcome.mean_k_used.round().max(1.0) as usize;
    let (_path, env) = bridge
        .append_child_message(
            seq,
            task_id,
            &outcome.full_text,
            outcome.extracted_code.as_deref(),
            outcome.refused,
            k_used,
            outcome.mean_entropy,
            ccs,
            craving,
        )
        .map_err(|e| anyhow!("PrimordBridge append_child_message failed: {e}"))?;
    Ok(env)
}

/// Performs read-only antecedent introspection on a `DecodeOutcome`'s real `d_model` hidden state
/// through `marrow_mirror::NeuralSelfMirror` (zero weight mutation, zero action leakage).
pub fn inspect_outcome_with_mirror(
    mirror: &NeuralSelfMirror,
    outcome: &DecodeOutcome,
    pass_kl: f32,
    drive_vec: [f32; 6],
    prev_craving: f32,
    self_report: &str,
) -> NeuralMirrorOutput {
    let input = NeuralMirrorInput {
        hidden_state: outcome.last_hidden_state.clone(),
        token_entropy: outcome.mean_entropy,
        max_prob: outcome.mean_logprob.exp().clamp(0.0, 1.0),
        pass_kl,
        k_used: outcome.mean_k_used.max(1.0),
        drive_vec,
        prev_craving,
    };
    mirror.inspect(&input, self_report)
}
