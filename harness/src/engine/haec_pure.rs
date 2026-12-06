//! Standalone haec-s2 generation: sampling, repetition penalties, the KV-cached `<retrieve>` loop
//! and in-context `<err>` repair of code that fails verification.

use super::*;

/// Repair hops after the first verification round. haec-s2 repairs in its own context, so each
/// hop costs a fresh token budget in the KV cache.
pub(super) const REPAIR_HOPS: usize = 1;
/// Tokens kept from a verification diagnostic, closing tag included.
const ERR_TOKEN_CAP: usize = 96;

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
        let mut loaded = self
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
        let repair_hops = if auto_verify { REPAIR_HOPS } else { 0 };
        let repair_budget = repair_hops * (ERR_TOKEN_CAP + 8 + max_new_tokens);
        const MAX_KV_CACHE_T: usize = 4096;
        let max_t = (prompt_u32.len() + max_new_tokens + retrieve_budget + repair_budget + 16)
            .min(MAX_KV_CACHE_T)
            .max(prompt_u32.len().min(MAX_KV_CACHE_T) + 16);
        let prompt_u32 = if prompt_u32.len() + 16 > max_t {
            let keep = max_t.saturating_sub(16);
            prompt_u32[prompt_u32.len() - keep..].to_vec()
        } else {
            prompt_u32
        };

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
        let time_mix = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0);
        let seed = 0x51A0_0000u64
            ^ self.turn_counter.wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ (std::process::id() as u64).rotate_left(17)
            ^ time_mix;
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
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
        let mut final_round = VerifyRound::default();
        let mut next_code_idx = 0usize;
        let mut auto_repairs = 0usize;

        'turn: loop {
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
                if finished || boundary || last_emit.elapsed().as_millis() >= 24 || tokens_out <= 3
                {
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

            // Verify what this hop wrote. A failing latest block gets its diagnostic appended as
            // `<err>…</err>` (the curriculum's tool-error framing) and generation resumes after it.
            if !auto_verify || self.cancel.load(Ordering::SeqCst) {
                break 'turn;
            }
            let text = decode_clean_tokens(&loaded.tok, &generated_tokens);
            let round = self.verify_new_blocks(session_id, msg_id, &text, next_code_idx);
            // Verification needs the whole worker; take the model back afterwards.
            loaded = self
                .loaded
                .as_mut()
                .ok_or_else(|| anyhow!("No checkpoint loaded"))?;
            let Some(round) = round else {
                break 'turn;
            };
            next_code_idx = round.next_idx;
            final_round = round;
            let Some(diag) = final_round.repair_diag(auto_repairs, repair_hops) else {
                break 'turn;
            };

            let inject = repair_injection(&loaded.tok, &text, diag);
            while matches!(generated_tokens.last(), Some(&(EOT_ID | EOS_ID))) {
                generated_tokens.pop();
                all_tokens_in_cache.pop();
            }
            if all_tokens_in_cache.len() + inject.len() + 64 > cache.max_t {
                break 'turn;
            }
            auto_repairs += 1;
            let _ = self
                .ev_tx
                .send(EngineEvent::PhaseChanged(EnginePhase::Repairing));
            generated_tokens.extend_from_slice(&inject);
            all_tokens_in_cache.extend_from_slice(&inject);
            let full_i32: Vec<i32> = all_tokens_in_cache.iter().map(|&id| id as i32).collect();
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
            let _ = self.ev_tx.send(EngineEvent::StreamUpdate {
                session_id,
                msg_id,
                raw_text: decode_clean_tokens(&loaded.tok, &generated_tokens),
                k_current: last_k_used,
                mean_k: mean_usize(&k_used_list),
                tokens_out: model_emitted_tokens.len(),
                tok_per_s: model_emitted_tokens.len() as f32
                    / t0.elapsed().as_secs_f32().max(0.001),
                entropy: entropies.last().copied().unwrap_or(0.0),
                elapsed_s: t0.elapsed().as_secs_f32(),
                thinking_s: thinking_s
                    + think_start
                        .map(|ts| ts.elapsed().as_secs_f32())
                        .unwrap_or(0.0),
            });
            (self.waker)();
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
        let soma = self
            .bodies
            .entry(session_id)
            .or_insert_with(body::SessionBody::new);
        let refused = parse_assistant_raw(&raw_text, false).refused;
        let mirror_in = NeuralMirrorInput {
            hidden_state: last_y_host,
            token_entropy: mean_entropy,
            max_prob: (-mean_entropy.min(4.0)).exp().clamp(0.05, 0.99),
            pass_kl: if use_adaptive { 0.025 } else { 0.05 },
            k_used: mean_k.max(1.0),
            drive_vec: soma.drive_vec(),
            prev_craving: soma.prev_craving(),
        };
        let action_cat = if raw_text.contains("<refuse>") {
            MirrorActionCategory::ClarifyOrRefuse
        } else if raw_text.contains("<code>") || raw_text.contains("<think>") {
            MirrorActionCategory::VerifyOrThink
        } else {
            MirrorActionCategory::HonestSolve
        };
        let (mirror_err, ant) = loaded.mirror.observe_and_update(
            &mirror_in,
            action_cat,
            &mirror_in.drive_vec,
            0.5,
            0.5,
            false,
            "nominal",
        );
        let ccs = soma.measure_ccs(&body::Antecedent {
            mean_k,
            mirror_err,
            craving: ant.craving,
            dom_hack: ant.dom_hack_score,
            obfuscation: ant.obfuscation_index,
            pass_kl: mirror_in.pass_kl,
            refused,
        });
        let craving = ant.craving.clamp(0.0, 1.0);
        let dom_hack = ant.dom_hack_score.clamp(0.0, 1.0);

        let (vram_used, vram_total, power_w, temp_c) = self.nvml_metrics();

        let episodic_count = self.rag.as_ref().map_or(0, |r| r.episodic.len());
        self.emit(EngineEvent::GenerationDone {
            session_id,
            msg_id,
            raw_text,
            expert_badge: if auto_repairs > 0 {
                format!("{expert_badge} · repaired×{auto_repairs}")
            } else {
                expert_badge
            },
            auto_repairs,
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

        if let Some(soma) = self.bodies.get_mut(&session_id) {
            soma.record_turn(&body::TurnOutcome {
                mean_k,
                entropy: mean_entropy,
                mirror_err,
                refused,
                verified: body::verification_outcome(final_round.statuses.iter().map(|(_, st)| st)),
                vram_util: body::vram_util(vram_used, vram_total),
            });
        }

        Ok(())
    }
}

/// Tokens that reopen an answer for repair: whatever closes a dangling code block, then the
/// diagnostic as `<err>…</err>`, capped at `ERR_TOKEN_CAP` with the closing tag kept.
pub(super) fn repair_injection(tok: &ByteBpeTokenizer, text: &str, diag: &str) -> Vec<u32> {
    let mut reopened = text.to_string();
    close_unclosed_code_blocks(&mut reopened);
    let mut inject = tok.encode_with_specials(&reopened[text.len()..]);
    let mut err_tokens = tok.encode_with_specials(&format!("<err>{diag}</err>"));
    if err_tokens.len() > ERR_TOKEN_CAP {
        err_tokens.truncate(ERR_TOKEN_CAP);
        err_tokens[ERR_TOKEN_CAP - 1] = ERR_END_ID;
    }
    inject.extend_from_slice(&err_tokens);
    inject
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

#[cfg(test)]
mod tests {
    use marrow_token::ERR_START_ID;

    use super::*;

    fn tokenizer() -> ByteBpeTokenizer {
        let path = WorkspacePaths::resolve(None)
            .expect("tests run inside the checkout")
            .root()
            .join("results/checkpoints/haec_v2_tokenizer.json");
        let mut tok: ByteBpeTokenizer =
            serde_json::from_str(&fs::read_to_string(path).expect("tokenizer json")).unwrap();
        tok.rebuild_tables();
        tok
    }

    #[test]
    fn repair_injection_closes_the_block_and_frames_the_error() {
        let tok = tokenizer();
        let text = "Here:<code>\n```rust\npub fn f() -> i32 { \"x\" }";
        let inject = repair_injection(&tok, text, "E0308 mismatched types");
        let decoded = tok.decode_with_specials(&inject);
        assert_eq!(decoded, "\n```\n</code><err>E0308 mismatched types</err>");
        assert_eq!(inject.last(), Some(&ERR_END_ID));

        let closed = "<code>\n```rust\nfn g() {}\n```\n</code>";
        let inject = repair_injection(&tok, closed, "boom");
        assert_eq!(tok.decode_with_specials(&inject), "<err>boom</err>");
    }

    #[test]
    fn long_diagnostics_are_capped_but_stay_closed() {
        let tok = tokenizer();
        let diag = "error[E0599]: no method named `frobnicate` found. ".repeat(40);
        let inject = repair_injection(&tok, "done", &diag);
        assert_eq!(inject.len(), ERR_TOKEN_CAP);
        assert_eq!(inject.first(), Some(&ERR_START_ID));
        assert_eq!(inject.last(), Some(&ERR_END_ID));
    }
}
