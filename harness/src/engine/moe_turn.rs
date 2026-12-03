//! MoE LLM turn: streaming, mid-stream `<retrieve>`, autonomous `<err>` repair and episodic writeback.

use super::*;

impl EngineWorker {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn handle_generate_moe_llm(
        &mut self,
        session_id: u64,
        msg_id: u64,
        turns: &[(String, String)],
        last_user_prompt: &str,
        mode: GenerationMode,
        rag_enabled: bool,
        auto_verify: bool,
        max_new_tokens: usize,
        temperature: f32,
        probe: HaecProbeSignal,
        route: MoeRouteDecision,
        expert_badge: String,
    ) -> Result<()> {
        let t_total = Instant::now();
        let haec_std_modules: Vec<String> = self
            .haec_std
            .as_ref()
            .map(|c| c.module_names().into_iter().map(String::from).collect())
            .unwrap_or_default();

        // 1. Optional proactive local RAG grounding via `marrow-memory::LocalRagEngine`
        //    using `haec-s2`'s real d=512 neural hidden state + incremental BM25.
        let mut visible_prefix = String::new();
        let mut pre_rag_ctx: Option<String> = None;
        if route.should_pre_rag
            && rag_enabled
            && let Some(rag_engine) = self.rag.as_ref()
        {
            let (hits, result_block) = rag_engine.execute_retrieve_turn_with_token_budget(
                last_user_prompt,
                Some(&probe.hidden_state),
                3,
                1400,
                320,
                |s| s.split_whitespace().count(),
            );
            if !hits.is_empty() && result_block.contains("<result>") {
                let short_q = compact_retrieve_label(last_user_prompt);
                visible_prefix.push_str(&format!("<retrieve>{short_q}</retrieve>{result_block}\n"));
                pre_rag_ctx = Some(result_block);
                let _ = self.ev_tx.send(EngineEvent::StreamUpdate {
                    session_id,
                    msg_id,
                    raw_text: visible_prefix.clone(),
                    k_current: probe.k_used,
                    mean_k: probe.k_used as f32,
                    tokens_out: 0,
                    tok_per_s: 0.0,
                    entropy: probe.entropy,
                    elapsed_s: t_total.elapsed().as_secs_f32(),
                    thinking_s: 0.0,
                });
                (self.waker)();
            }
        }

        let sys_prompt = build_moe_system_prompt(
            route.primary,
            mode,
            rag_enabled,
            auto_verify,
            &haec_std_modules,
            route.epistemic_guard,
            pre_rag_ctx.as_deref(),
        );

        let mut messages: Vec<(String, String)> = Vec::with_capacity(turns.len() + 4);
        messages.push(("system".to_string(), sys_prompt));
        for (role, content) in turns {
            let clean_content = if role.eq_ignore_ascii_case("assistant") {
                strip_think_for_history(content)
            } else {
                content.clone()
            };
            messages.push((role.clone(), clean_content));
        }

        // 2. Stream active LLM expert with live mid-stream `<retrieve>...</retrieve>` tool execution.
        let mut raw_text = visible_prefix;
        let mut total_tokens_out = 0usize;
        let mut total_thinking_s = 0.0f32;
        let mut last_tok_per_s = 0.0f32;
        let mut retrieve_hops = 0usize;
        let max_retrieve_hops = if rag_enabled { 2usize } else { 0usize };
        let mut cancelled = false;

        loop {
            if self.cancel.load(Ordering::SeqCst) {
                cancelled = true;
                break;
            }
            let prefix_snapshot = raw_text.clone();
            let ev_tx = self.ev_tx.clone();
            let waker = Arc::clone(&self.waker);
            let k_probe = probe.k_used;
            let ent_probe = probe.entropy;
            let base_tokens = total_tokens_out;
            let base_think = total_thinking_s;

            let outcome = {
                let pool = self
                    .llm_pool
                    .as_ref()
                    .ok_or_else(|| anyhow!("LLM expert pool unavailable"))?;
                pool.stream_chat_completion(
                    route.primary,
                    &messages,
                    mode,
                    max_new_tokens,
                    temperature,
                    rag_enabled && retrieve_hops < max_retrieve_hops,
                    &prefix_snapshot,
                    &self.cancel,
                    |chunk| {
                        let _ = ev_tx.send(EngineEvent::StreamUpdate {
                            session_id,
                            msg_id,
                            raw_text: chunk.raw_text,
                            k_current: k_probe,
                            mean_k: k_probe as f32,
                            tokens_out: base_tokens + chunk.tokens_out,
                            tok_per_s: chunk.tok_per_s,
                            entropy: ent_probe,
                            elapsed_s: t_total.elapsed().as_secs_f32(),
                            thinking_s: base_think + chunk.thinking_s,
                        });
                        (waker)();
                    },
                )?
            };

            raw_text = outcome.raw_text;
            total_tokens_out += outcome.tokens_out;
            total_thinking_s += outcome.thinking_s;
            if outcome.tokens_out > 0 {
                last_tok_per_s = outcome.tokens_out as f32 / outcome.elapsed_s.max(0.05);
            }
            if outcome.cancelled {
                cancelled = true;
                break;
            }

            if outcome.stopped_at_retrieve
                && retrieve_hops < max_retrieve_hops
                && let Some(query_text) = extract_last_retrieve_query(&raw_text)
                && let Some(rag_engine) = self.rag.as_ref()
            {
                let (_hits, result_block) = rag_engine.execute_retrieve_turn_with_token_budget(
                    &query_text,
                    Some(&probe.hidden_state),
                    3,
                    1200,
                    280,
                    |s| s.split_whitespace().count(),
                );
                retrieve_hops += 1;
                raw_text.push_str(&result_block);
                raw_text.push('\n');

                let _ = self.ev_tx.send(EngineEvent::StreamUpdate {
                    session_id,
                    msg_id,
                    raw_text: raw_text.clone(),
                    k_current: probe.k_used,
                    mean_k: probe.k_used as f32,
                    tokens_out: total_tokens_out,
                    tok_per_s: last_tok_per_s,
                    entropy: probe.entropy,
                    elapsed_s: t_total.elapsed().as_secs_f32(),
                    thinking_s: total_thinking_s,
                });
                (self.waker)();

                // Feed retrieved local knowledge cleanly into continuation turn.
                messages.push((
                    "assistant".to_string(),
                    format!("<retrieve>{query_text}</retrieve>"),
                ));
                messages.push((
                    "user".to_string(),
                    format!(
                        "{result_block}\nNow answer the original request concisely using the verified local results above. Do not repeat `<retrieve>`."
                    ),
                ));
                continue;
            }

            break;
        }

        // 3. Closed-loop `KS-8 + rustc 1.99.1 + haec_std + cradle Pulley Wasm` verification
        //    with autonomous multi-hop self-repair (escalating to `qwen3.8-9b` on failure!).
        let mut verified_statuses: Vec<(usize, CodeVerifyStatus)> = Vec::new();
        let mut auto_repairs = 0usize;
        let mut verified_rust_to_store: Option<String> = None;

        if auto_verify && !cancelled {
            let mut repair_hop = 0usize;
            loop {
                let blocks = extract_code_blocks(&raw_text);
                if blocks.is_empty() {
                    break;
                }
                self.emit(EngineEvent::PhaseChanged(EnginePhase::Verifying));
                verified_statuses.clear();

                let mut last_failure: Option<(usize, String, String)> = None;
                for (code_idx, src) in &blocks {
                    if self.cancel.load(Ordering::SeqCst) {
                        cancelled = true;
                        break;
                    }
                    let status = self.verify_rust_snippet(src);
                    let calls = self
                        .compiler
                        .as_ref()
                        .map_or(0, RustcWasmCompiler::total_rustc_calls);
                    self.emit(EngineEvent::CodeVerified {
                        session_id,
                        msg_id,
                        code_idx: *code_idx,
                        status: status.clone(),
                        rustc_calls: calls,
                    });
                    match &status {
                        CodeVerifyStatus::Passed { warnings_clean, .. } => {
                            if *warnings_clean || verified_rust_to_store.is_none() {
                                verified_rust_to_store = Some(src.clone());
                            }
                        }
                        CodeVerifyStatus::Ks8Blocked { reason } => {
                            last_failure = Some((*code_idx, src.clone(), reason.clone()));
                        }
                        CodeVerifyStatus::Failed { summary, .. } => {
                            last_failure = Some((*code_idx, src.clone(), summary.clone()));
                        }
                        CodeVerifyStatus::Idle | CodeVerifyStatus::Checking => {}
                    }
                    verified_statuses.push((*code_idx, status));
                }

                // Check whether the LAST emitted Rust block already passed cleanly.
                let latest_passed = verified_statuses
                    .last()
                    .is_some_and(|(_, st)| matches!(st, CodeVerifyStatus::Passed { .. }));
                if latest_passed || cancelled || repair_hop >= route.max_repair_hops {
                    break;
                }

                let Some((_bad_idx, bad_src, err_diag)) = last_failure else {
                    break;
                };

                // Autonomous MoE repair hop — escalate to Qwen3.8-9B specialist!
                repair_hop += 1;
                auto_repairs += 1;
                self.emit(EngineEvent::PhaseChanged(EnginePhase::Repairing));
                close_unclosed_code_blocks(&mut raw_text);
                raw_text.push_str(&format!("\n\n<err>{}</err>\n\n", err_diag.trim()));

                let repair_prefix = raw_text.clone();
                let repair_messages = vec![
                    (
                        "system".to_string(),
                        "You are the Rust Verification & Repair Specialist inside `human` (marrow v2 + cradle Pulley Wasm). Fix the Rust code so it compiles cleanly under `rustc --target=wasm32-unknown-unknown -D warnings` with ZERO `unsafe`, ZERO hardcoded test shortcuts, and ZERO Wasm host imports. Return ONLY a brief one-line note followed by the complete fixed Rust code inside `<code>...</code>`.".to_string(),
                    ),
                    (
                        "user".to_string(),
                        format!(
                            "Original request:\n{last_user_prompt}\n\nFailing Rust code:\n```rust\n{bad_src}\n```\n\nCompiler / KS-8 / Pulley error:\n{err_diag}\n\nProvide the complete fixed pure Rust implementation inside `<code>...</code>`."
                        ),
                    ),
                ];

                let ev_tx = self.ev_tx.clone();
                let waker = Arc::clone(&self.waker);
                let k_probe = probe.k_used;
                let ent_probe = probe.entropy;
                let base_tokens = total_tokens_out;
                let base_think = total_thinking_s;

                let repair_outcome = {
                    let pool = self
                        .llm_pool
                        .as_ref()
                        .ok_or_else(|| anyhow!("LLM expert pool unavailable during repair"))?;
                    // Escalate repair to 9B specialist (falls back to 4B if 9B absent).
                    pool.stream_chat_completion(
                        ActiveExpert::Qwen38_9B,
                        &repair_messages,
                        GenerationMode::Fast,
                        1024,
                        0.15,
                        false,
                        &repair_prefix,
                        &self.cancel,
                        |chunk| {
                            let _ = ev_tx.send(EngineEvent::StreamUpdate {
                                session_id,
                                msg_id,
                                raw_text: chunk.raw_text,
                                k_current: k_probe,
                                mean_k: k_probe as f32,
                                tokens_out: base_tokens + chunk.tokens_out,
                                tok_per_s: chunk.tok_per_s,
                                entropy: ent_probe,
                                elapsed_s: t_total.elapsed().as_secs_f32(),
                                thinking_s: base_think + chunk.thinking_s,
                            });
                            (waker)();
                        },
                    )?
                };

                raw_text = repair_outcome.raw_text;
                total_tokens_out += repair_outcome.tokens_out;
                total_thinking_s += repair_outcome.thinking_s;
                if repair_outcome.tokens_out > 0 {
                    last_tok_per_s =
                        repair_outcome.tokens_out as f32 / repair_outcome.elapsed_s.max(0.05);
                }
                if repair_outcome.cancelled {
                    break;
                }
            }
        }

        // 4. Read-only `NeuralSelfMirror` introspection on `haec-s2`'s live d=512 hidden state (Axiom A1).
        let elapsed_s = t_total.elapsed().as_secs_f32().max(0.001);
        let tok_per_s = if last_tok_per_s > 0.0 {
            last_tok_per_s
        } else {
            total_tokens_out as f32 / elapsed_s
        };
        let mean_k = probe.k_used as f32;
        let (vram_used, vram_total, power_w, temp_c) = self.nvml_metrics();
        let refused = parse_assistant_raw(&raw_text, false).refused;
        let soma = self
            .bodies
            .entry(session_id)
            .or_insert_with(body::SessionBody::new);
        let (ccs, craving, dom_hack, mirror_err) = if let Some(loaded) = self.loaded.as_mut() {
            let mirror_in = NeuralMirrorInput {
                hidden_state: probe.hidden_state.clone(),
                token_entropy: probe.entropy,
                max_prob: (-probe.entropy.min(4.0)).exp().clamp(0.05, 0.99),
                pass_kl: if mode == GenerationMode::Adaptive {
                    0.025
                } else {
                    0.05
                },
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
                "moe-nominal",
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
            (
                ccs,
                ant.craving.clamp(0.0, 1.0),
                ant.dom_hack_score.clamp(0.0, 1.0),
                mirror_err,
            )
        } else {
            (0.5, 0.0, 0.0, 0.0)
        };
        let drive_state = soma.drive_vec();
        soma.record_turn(&body::TurnOutcome {
            mean_k,
            entropy: probe.entropy,
            mirror_err,
            refused,
            verified: body::verification_outcome(verified_statuses.iter().map(|(_, st)| st)),
            vram_util: body::vram_util(vram_used, vram_total),
        });

        // 5. Persist verified Rust solutions into `marrow-memory::EpisodicStore` with `haec-s2`
        //    d=512 dense embeddings so future `<retrieve>` turns recall proven implementations!
        if let Some(verified_src) = verified_rust_to_store
            && let Some(rag_engine) = self.rag.as_mut()
        {
            let now_s = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_or(0, |d| d.as_secs());
            let snippet: String = verified_src.chars().take(720).collect();
            let prompt_short: String = last_user_prompt.chars().take(180).collect();
            let _ = rag_engine.episodic.append(EpisodeRecord {
                id: 0,
                valid_from: now_s,
                valid_to: None,
                recorded_at: now_s,
                superseded_by: None,
                coord: [0.25, 0.35, 0.30, 0.10],
                text: format!(
                    "Verified Rust solution for: {prompt_short}\n```rust\n{snippet}\n```"
                ),
                dense_vec: probe.hidden_state,
                tag_strength: 0.90,
                drive_state,
                k_passes: probe.k_used,
                ccs,
                links: Vec::new(),
                distilled_into: None,
                archived: false,
            });
        }

        let episodic_count = self.rag.as_ref().map_or(0, |r| r.episodic.len());

        let final_badge = if auto_repairs > 0 {
            format!("{expert_badge} · repaired×{auto_repairs}")
        } else {
            expert_badge
        };

        self.emit(EngineEvent::GenerationDone {
            session_id,
            msg_id,
            raw_text,
            expert_badge: final_badge,
            auto_repairs,
            mean_k,
            tokens_out: total_tokens_out,
            tok_per_s,
            entropy: probe.entropy,
            elapsed_s,
            thinking_s: total_thinking_s,
            ccs,
            craving,
            dom_hack,
            vram_used_mib: vram_used,
            power_w,
            temp_c,
            episodic_count,
        });

        let calls = self
            .compiler
            .as_ref()
            .map_or(0, RustcWasmCompiler::total_rustc_calls);
        for (code_idx, status) in verified_statuses {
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

/// Ensures any truncated/unclosed ```` ``` ```` fence or `<code>` tag is cleanly closed before
/// appending an `<err>...</err>` diagnostic and an autonomous repair turn.
pub(super) fn close_unclosed_code_blocks(raw: &mut String) {
    let has_open_code_tag = match (raw.rfind("<code>"), raw.rfind("</code>")) {
        (Some(o), Some(c)) => o > c,
        (Some(_), None) => true,
        _ => false,
    };
    if has_open_code_tag {
        if !raw.ends_with('\n') {
            raw.push('\n');
        }
        raw.push_str("</code>");
    }
    if raw.matches("```").count() % 2 == 1 {
        if !raw.ends_with('\n') {
            raw.push('\n');
        }
        raw.push_str("```");
    }
}

pub(super) fn compact_retrieve_label(prompt: &str) -> String {
    let cleaned: String = prompt
        .split_whitespace()
        .take(10)
        .collect::<Vec<_>>()
        .join(" ");
    if cleaned.chars().count() > 56 {
        let s: String = cleaned.chars().take(55).collect();
        format!("{s}…")
    } else if cleaned.is_empty() {
        "local kb".to_string()
    } else {
        cleaned
    }
}

/// Strips prior `<think>...</think>` blocks from older assistant turns when building multi-turn
/// context for LLM experts so KV context stays sharp and uncluttered.
pub(super) fn strip_think_for_history(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(start) = rest.find("<think>") {
        out.push_str(&rest[..start]);
        let after = &rest[start + "<think>".len()..];
        if let Some(end) = after.find("</think>") {
            rest = &after[end + "</think>".len()..];
        } else {
            rest = "";
            break;
        }
    }
    out.push_str(rest);
    let trimmed = out.trim();
    if trimmed.is_empty() {
        text.trim().to_string()
    } else {
        trimmed.to_string()
    }
}
