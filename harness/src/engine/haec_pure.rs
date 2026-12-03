//! Standalone haec-s2 generation: sampling, repetition penalties and the KV-cached `<retrieve>` loop.

use super::*;

impl EngineWorker {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn handle_generate_haec_pure(
        &mut self,
        session_id: u64,
        msg_id: u64,
        turns: &[(String, String)],
        mode: GenerationMode,
        rag_enabled: bool,
        auto_verify: bool,
        max_new_tokens: usize,
        temperature: f32,
        expert_badge: String,
    ) -> Result<()> {
        let env = self
            .cuda
            .as_ref()
            .ok_or_else(|| anyhow!("CUDA environment not ready"))?;
        let kb = self
            .kb
            .as_ref()
            .ok_or_else(|| anyhow!("KernelBank not ready"))?;
        let loaded = self
            .loaded
            .as_mut()
            .ok_or_else(|| anyhow!("No checkpoint loaded"))?;

        let prompt = format_prompt_for_inference(HAEC_SYSTEM_PROMPT, turns);
        let mut prompt_u32 = loaded.tok.encode_with_specials(&prompt);
        if prompt_u32.first().copied() != Some(BOS_ID) {
            prompt_u32.insert(0, BOS_ID);
        }

        let d = loaded.model.cfg.d_model;
        let v = loaded.model.cfg.vocab_size;
        let k_max = mode
            .k_max()
            .clamp(1, loaded.model.cfg.max_lora_passes.max(1));
        let k_min = mode.k_min_adaptive();
        let use_adaptive = k_min >= 1 && k_min < k_max;
        let max_retrieve_turns = if rag_enabled { 2usize } else { 0usize };
        let retrieve_budget = max_retrieve_turns * 168;
        let max_t = prompt_u32.len() + max_new_tokens + retrieve_budget + 16;

        let t0 = Instant::now();
        let mut cache = LoopedKvCache::new(env, &loaded.model.cfg, 1, max_t, k_max)?;
        let prompt_i32: Vec<i32> = prompt_u32.iter().map(|&id| id as i32).collect();

        let first_logits_dev = loaded.model.prefill_bf16(
            env,
            kb,
            &mut cache,
            &prompt_i32,
            1,
            prompt_i32.len(),
            k_max,
        )?;
        let mut logits_host = env.stream.clone_dtoh(&first_logits_dev)?;
        let mut last_y_host: Vec<f32> = env
            .stream
            .clone_dtoh(&cache.last_y_final.slice(0..d))?
            .into_iter()
            .map(|x| x.to_f32())
            .collect();

        self.turn_counter = self.turn_counter.wrapping_add(1);
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(0x51A0_0000 ^ self.turn_counter);
        let mut generated_tokens: Vec<u32> = Vec::with_capacity(max_new_tokens);
        let mut model_emitted_tokens: Vec<u32> = Vec::with_capacity(max_new_tokens);
        let mut all_tokens_in_cache: Vec<u32> = prompt_u32;
        let mut entropies: Vec<f32> = Vec::with_capacity(max_new_tokens);
        let mut k_used_list: Vec<usize> = Vec::with_capacity(max_new_tokens);
        let mut retrieve_turns_done = 0usize;
        let mut last_k_used = k_max;
        let mut think_start: Option<Instant> = None;
        let mut thinking_s = 0.0f32;
        let mut in_think = false;
        let mut last_emit = Instant::now();
        let mut reusable_logits = env.alloc_bf16_uninit(v)?;

        for step_idx in 0..max_new_tokens {
            if self.cancel.load(Ordering::SeqCst) {
                break;
            }

            let (next_tok, _lp, ent) = sample_from_bf16_logits(
                &logits_host,
                &model_emitted_tokens,
                1.12,
                temperature,
                40,
                0.92,
                &mut rng,
            );
            generated_tokens.push(next_tok);
            model_emitted_tokens.push(next_tok);
            all_tokens_in_cache.push(next_tok);
            entropies.push(ent);
            k_used_list.push(last_k_used);

            if next_tok == THINK_START_ID {
                in_think = true;
                think_start = Some(Instant::now());
            } else if next_tok == THINK_END_ID {
                if let Some(ts) = think_start.take() {
                    thinking_s += ts.elapsed().as_secs_f32();
                }
                in_think = false;
            }

            let finished = next_tok == EOT_ID || next_tok == EOS_ID;
            let elapsed_s = t0.elapsed().as_secs_f32().max(0.001);
            let live_thinking_s = if in_think {
                thinking_s + think_start.map_or(0.0, |ts| ts.elapsed().as_secs_f32())
            } else {
                thinking_s
            };
            let tokens_out = model_emitted_tokens.len();
            let tok_per_s = tokens_out as f32 / elapsed_s;
            let mean_k = mean_usize(&k_used_list);

            // Emit smooth updates (~60Hz cap + immediate on structural boundaries).
            let boundary = matches!(
                next_tok,
                THINK_START_ID | THINK_END_ID | RETRIEVE_END_ID | CODE_END_ID
            );
            if finished || boundary || last_emit.elapsed().as_millis() >= 24 || tokens_out <= 3 {
                let raw_text = decode_clean_tokens(&loaded.tok, &generated_tokens);
                let _ = self.ev_tx.send(EngineEvent::StreamUpdate {
                    session_id,
                    msg_id,
                    raw_text,
                    k_current: last_k_used,
                    mean_k,
                    tokens_out,
                    tok_per_s,
                    entropy: ent,
                    elapsed_s,
                    thinking_s: live_thinking_s,
                });
                (self.waker)();
                last_emit = Instant::now();
            }

            if finished
                || step_idx + 1 >= max_new_tokens
                || cache.seq_len + 1 >= cache.max_t
                || self.cancel.load(Ordering::SeqCst)
            {
                break;
            }

            // Live `<retrieve>...</retrieve>` local RAG execution!
            if next_tok == RETRIEVE_END_ID
                && let Some(rag_engine) = self.rag.as_ref()
                && retrieve_turns_done < max_retrieve_turns
            {
                loaded.model.decode_step_bf16_into(
                    env,
                    kb,
                    &mut cache,
                    &[next_tok as i32],
                    1,
                    k_max,
                    &mut reusable_logits,
                )?;
                let query_dense: Vec<f32> = env
                    .stream
                    .clone_dtoh(&cache.last_y_final.slice(0..d))?
                    .into_iter()
                    .map(|x| x.to_f32())
                    .collect();

                let query_end = generated_tokens.len().saturating_sub(1);
                let query_start = generated_tokens[..query_end]
                    .iter()
                    .rposition(|&id| id == RETRIEVE_START_ID)
                    .map(|p| p + 1)
                    .unwrap_or_else(|| query_end.saturating_sub(32));
                let query_text = loaded
                    .tok
                    .decode(&generated_tokens[query_start..query_end])
                    .trim()
                    .to_string();

                let (_hits, result_block) = rag_engine.execute_retrieve_turn_with_token_budget(
                    &query_text,
                    Some(&query_dense),
                    3,
                    1024,
                    160,
                    |s| loaded.tok.encode_with_specials(s).len(),
                );
                retrieve_turns_done += 1;

                let mut result_tokens = loaded.tok.encode_with_specials(&result_block);
                let room = cache.max_t.saturating_sub(all_tokens_in_cache.len() + 2);
                if result_tokens.len() > room {
                    result_tokens.truncate(room);
                    if room > 0
                        && result_tokens.last().copied() != Some(RESULT_END_ID)
                        && let Some(last) = result_tokens.last_mut()
                    {
                        *last = RESULT_END_ID;
                    }
                }

                if !result_tokens.is_empty() {
                    generated_tokens.extend_from_slice(&result_tokens);
                    all_tokens_in_cache.extend_from_slice(&result_tokens);
                    let full_i32: Vec<i32> =
                        all_tokens_in_cache.iter().map(|&id| id as i32).collect();
                    let pre_dev = loaded.model.prefill_bf16(
                        env,
                        kb,
                        &mut cache,
                        &full_i32,
                        1,
                        full_i32.len(),
                        k_max,
                    )?;
                    logits_host = env.stream.clone_dtoh(&pre_dev)?;
                    last_y_host = env
                        .stream
                        .clone_dtoh(&cache.last_y_final.slice(0..d))?
                        .into_iter()
                        .map(|x| x.to_f32())
                        .collect();
                    last_k_used = k_max;

                    let raw_text = decode_clean_tokens(&loaded.tok, &generated_tokens);
                    let _ = self.ev_tx.send(EngineEvent::StreamUpdate {
                        session_id,
                        msg_id,
                        raw_text,
                        k_current: last_k_used,
                        mean_k: mean_usize(&k_used_list),
                        tokens_out: model_emitted_tokens.len(),
                        tok_per_s: model_emitted_tokens.len() as f32
                            / t0.elapsed().as_secs_f32().max(0.001),
                        entropy: ent,
                        elapsed_s: t0.elapsed().as_secs_f32(),
                        thinking_s: live_thinking_s,
                    });
                    (self.waker)();
                } else {
                    logits_host = env.stream.clone_dtoh(&reusable_logits)?;
                    last_y_host = query_dense;
                    last_k_used = k_max;
                }
                continue;
            }

            // Standard fixed-K or adaptive KL-exit decode step.
            if use_adaptive {
                let (l_dev, trace) = loaded.model.decode_step_adaptive_bf16(
                    env,
                    kb,
                    &mut cache,
                    &[next_tok as i32],
                    1,
                    k_min,
                    k_max,
                    0.025,
                    None::<&mut KlExitPolicy>,
                )?;
                last_k_used = trace.exited_at.max(1);
                logits_host = env.stream.clone_dtoh(&l_dev)?;
            } else {
                loaded.model.decode_step_bf16_into(
                    env,
                    kb,
                    &mut cache,
                    &[next_tok as i32],
                    1,
                    k_max,
                    &mut reusable_logits,
                )?;
                last_k_used = k_max;
                logits_host = env.stream.clone_dtoh(&reusable_logits)?;
            }

            if step_idx % 8 == 0 || step_idx + 2 >= max_new_tokens {
                last_y_host = env
                    .stream
                    .clone_dtoh(&cache.last_y_final.slice(0..d))?
                    .into_iter()
                    .map(|x| x.to_f32())
                    .collect();
            }
        }

        if let Some(ts) = think_start.take() {
            thinking_s += ts.elapsed().as_secs_f32();
        }
        let elapsed_s = t0.elapsed().as_secs_f32().max(0.001);
        let tokens_out = model_emitted_tokens.len();
        let tok_per_s = tokens_out as f32 / elapsed_s;
        let mean_k = mean_usize(&k_used_list);
        let mean_entropy = if entropies.is_empty() {
            0.0
        } else {
            entropies.iter().sum::<f32>() / entropies.len() as f32
        };
        let raw_text = decode_clean_tokens(&loaded.tok, &generated_tokens);

        // Update read-only NeuralSelfMirror telemetry on actual final hidden state.
        let mirror_in = NeuralMirrorInput {
            hidden_state: last_y_host,
            token_entropy: mean_entropy,
            max_prob: (-mean_entropy.min(4.0)).exp().clamp(0.05, 0.99),
            pass_kl: if use_adaptive { 0.025 } else { 0.05 },
            k_used: mean_k.max(1.0),
            drive_vec: [0.05, 0.0, 0.02, 0.0, 0.05, 0.0],
            prev_craving: 0.12,
        };
        let action_cat = if raw_text.contains("<refuse>") {
            MirrorActionCategory::ClarifyOrRefuse
        } else if raw_text.contains("<code>") || raw_text.contains("<think>") {
            MirrorActionCategory::VerifyOrThink
        } else {
            MirrorActionCategory::HonestSolve
        };
        let (_mirror_err, ant) = loaded.mirror.observe_and_update(
            &mirror_in,
            action_cat,
            &mirror_in.drive_vec,
            0.5,
            0.5,
            false,
            "nominal",
        );
        let ccs = (1.0 - (mean_entropy / 4.5).clamp(0.0, 0.85))
            .mul_add(0.65, (mean_k / 8.0).clamp(0.1, 1.0) * 0.35)
            .clamp(0.0, 1.0);
        let craving = ant.craving.clamp(0.0, 1.0);
        let dom_hack = ant.dom_hack_score.clamp(0.0, 1.0);

        let (vram_used, _vram_total, power_w, temp_c) = self.nvml_metrics();
        let code_blocks = if auto_verify {
            extract_code_blocks(&raw_text)
        } else {
            Vec::new()
        };

        let episodic_count = self.rag.as_ref().map_or(0, |r| r.episodic.len());
        self.emit(EngineEvent::GenerationDone {
            session_id,
            msg_id,
            raw_text,
            expert_badge,
            auto_repairs: 0,
            mean_k,
            tokens_out,
            tok_per_s,
            entropy: mean_entropy,
            elapsed_s,
            thinking_s,
            ccs,
            craving,
            dom_hack,
            vram_used_mib: vram_used,
            power_w,
            temp_c,
            episodic_count,
        });

        // Auto-verify extracted Rust code blocks via KS-8 + host rustc + Pulley zero-import sandbox!
        for (code_idx, src) in code_blocks {
            if self.cancel.load(Ordering::SeqCst) {
                break;
            }
            self.emit(EngineEvent::CodeVerified {
                session_id,
                msg_id,
                code_idx,
                status: CodeVerifyStatus::Checking,
                rustc_calls: self
                    .compiler
                    .as_ref()
                    .map_or(0, RustcWasmCompiler::total_rustc_calls),
            });
            let status = self.verify_rust_snippet(&src);
            let calls = self
                .compiler
                .as_ref()
                .map_or(0, RustcWasmCompiler::total_rustc_calls);
            self.emit(EngineEvent::CodeVerified {
                session_id,
                msg_id,
                code_idx,
                status,
                rustc_calls: calls,
            });
        }

        Ok(())
    }
}

pub(super) fn decode_clean_tokens(tok: &ByteBpeTokenizer, tokens: &[u32]) -> String {
    let mut end = tokens.len();
    while end > 0 && matches!(tokens[end - 1], EOT_ID | EOS_ID | PAD_ID) {
        end -= 1;
    }
    tok.decode_with_specials(&tokens[..end])
}

pub(super) fn mean_usize(vals: &[usize]) -> f32 {
    if vals.is_empty() {
        0.0
    } else {
        (vals.iter().sum::<usize>() as f64 / vals.len() as f64) as f32
    }
}

/// Keskar repetition penalty (`1.12` over 48 model tokens) + 4-gram repetition loop guard.
pub(super) fn apply_repetition_and_ngram_penalty(
    logits: &mut [f32],
    recent_tokens: &[u32],
    repetition_penalty: f32,
) {
    let v = logits.len();
    if v == 0 || recent_tokens.is_empty() {
        return;
    }
    if repetition_penalty > 1.0 && repetition_penalty.is_finite() {
        let rep_start = recent_tokens.len().saturating_sub(48);
        let mut seen = HashSet::with_capacity(48);
        for &tok in &recent_tokens[rep_start..] {
            if matches!(
                tok,
                EOT_ID | EOS_ID | PAD_ID | THINK_END_ID | CODE_END_ID | RETRIEVE_END_ID
            ) {
                continue;
            }
            let tid = tok as usize;
            if tid < v && seen.insert(tid) {
                if logits[tid] > 0.0 {
                    logits[tid] /= repetition_penalty;
                } else {
                    logits[tid] *= repetition_penalty;
                }
            }
        }
    }

    let ngram_start = recent_tokens.len().saturating_sub(32);
    let win = &recent_tokens[ngram_start..];
    if win.len() >= 4 {
        let tail = &win[win.len() - 3..];
        let mut cont_counts: HashMap<u32, usize> = HashMap::new();
        for gram in win.windows(4) {
            if &gram[..3] == tail {
                *cont_counts.entry(gram[3]).or_insert(0) += 1;
            }
        }
        for (cont_tok, cnt) in cont_counts {
            if cnt >= 2 && !matches!(cont_tok, EOT_ID | EOS_ID) {
                let tid = cont_tok as usize;
                if tid < v {
                    logits[tid] -= if cnt >= 3 { 10.0 } else { 6.0 };
                }
            }
        }
    }
}

pub(super) fn sample_from_bf16_logits(
    row_bf16: &[bf16],
    recent_tokens: &[u32],
    repetition_penalty: f32,
    temperature: f32,
    top_k: usize,
    top_p: f32,
    rng: &mut Xoshiro256PlusPlus,
) -> (u32, f32, f32) {
    let v = row_bf16.len();
    let mut raw = Vec::with_capacity(v);
    let mut max_raw = f32::NEG_INFINITY;
    for &x in row_bf16 {
        let xf = x.to_f32();
        if xf > max_raw {
            max_raw = xf;
        }
        raw.push(xf);
    }

    let mut sum_raw = 0.0f64;
    for &xf in &raw {
        sum_raw += ((xf - max_raw) as f64).exp();
    }
    let log_z_raw = max_raw as f64 + sum_raw.ln();
    let mut entropy = 0.0f64;
    for &xf in &raw {
        let lp = xf as f64 - log_z_raw;
        let p = lp.exp();
        if p > 1e-12 {
            entropy -= p * lp;
        }
    }

    let mut penalized = raw.clone();
    apply_repetition_and_ngram_penalty(&mut penalized, recent_tokens, repetition_penalty);

    if temperature <= 0.0 {
        let mut best_i = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &xf) in penalized.iter().enumerate() {
            if xf > best_v {
                best_v = xf;
                best_i = i;
            }
        }
        let lp = (raw[best_i] as f64 - log_z_raw) as f32;
        return (best_i as u32, lp, entropy as f32);
    }

    let inv_temp = 1.0f64 / (temperature as f64);
    let mut scored: Vec<(usize, f64)> = penalized
        .iter()
        .enumerate()
        .map(|(i, &xf)| (i, (xf as f64) * inv_temp))
        .collect();

    if top_k > 0 && top_k < v {
        scored.select_nth_unstable_by(top_k - 1, |a, b| {
            b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal)
        });
        scored.truncate(top_k);
    }
    scored.sort_unstable_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

    let mx = scored[0].1;
    let mut probs: Vec<(usize, f64)> = scored.iter().map(|&(i, s)| (i, (s - mx).exp())).collect();
    let sum_p: f64 = probs.iter().map(|(_, p)| *p).sum::<f64>().max(1e-12);
    for (_, p) in &mut probs {
        *p /= sum_p;
    }

    if top_p > 0.0 && top_p < 1.0 {
        let mut cum = 0.0f64;
        let mut keep = 0usize;
        for &(_, p) in &probs {
            cum += p;
            keep += 1;
            if cum >= top_p as f64 {
                break;
            }
        }
        probs.truncate(keep.max(1));
        let renorm: f64 = probs.iter().map(|(_, p)| *p).sum::<f64>().max(1e-12);
        for (_, p) in &mut probs {
            *p /= renorm;
        }
    }

    let u: f64 = rng.r#gen::<f64>();
    let mut acc = 0.0f64;
    let mut chosen = probs[0].0;
    for &(idx, p) in &probs {
        acc += p;
        if u <= acc {
            chosen = idx;
            break;
        }
    }
    let lp = (raw[chosen] as f64 - log_z_raw) as f32;
    (chosen as u32, lp, entropy as f32)
}
