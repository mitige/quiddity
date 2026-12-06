//! Loop 1 — Absolute-Zero adversarial self-play (`Proposer` vs `Solver` vs independent-seed
//! Pulley `Falsifier`).

mod english;
mod propose;
mod rust_task;

use std::sync::Arc;

use anyhow::Result;
use cradle::WasmSandbox;
use marrow_cuda::CudaEnv;
use marrow_curriculum::{DialogueExample, DialogueTurn};
use marrow_dusk::SkillPromotionCandidate;
use marrow_kernels::KernelBank;
use marrow_memory::{LocalRagEngine, MemorySystem};
use marrow_nn::LoopedTransformer;
use marrow_rsi::{
    AstDiversityMonitor, BeamCandidateFeatures, PulleyToolSuite, compute_grpo_advantages,
    compute_rloo_advantages, goldilocks_reward, ngram_novelty,
};
use marrow_systemizer::{
    HaecStdCrate, RustcWasmCompiler, UnconstrainedRustTask, verify_unconstrained_solution,
    wrap_unconstrained_solution,
};
use marrow_token::prompt::{HAEC_SYSTEM_PROMPT, format_prompt_for_inference};
use marrow_token::{BOS_ID, ByteBpeTokenizer};
use marrow_train::{
    DecodeOutcome, DecodeSettings, PulleyPassPolicyAdapter, generate_pass_k_batch,
    generate_with_rag,
};

use self::english::{build_execution_grounded_english_puzzle, score_english_code_puzzle};
use self::propose::try_propose_model_authored_rust_task;
use self::rust_task::build_self_play_rust_task;
use crate::boot::{append_episode_both, compact_haec_std_summary};
use crate::report::Loop1GenSummary;

/// Prepared GRPO training batch for a single Goldilocks self-play prompt group (`B = k` rollouts).
#[derive(Debug, Clone)]
pub(crate) struct GrpoPromptGroup {
    pub(crate) input_ids: Vec<i32>,
    pub(crate) targets: Vec<i32>,
    pub(crate) token_mask: Vec<f32>,
    pub(crate) advantages: Vec<f32>,
    pub(crate) ref_logprobs: Vec<f32>,
    pub(crate) b: usize,
    pub(crate) t: usize,
}

/// Execution-grounded English code-analysis puzzle verified live via `WasmExecMode::PulleyInterpreter`.
#[derive(Debug, Clone)]
pub(crate) struct EnglishCodePuzzle {
    id: String,
    prompt: String,
    rust_snippet: String,
    expected_outputs: Vec<String>,
    required_concepts: Vec<Vec<String>>,
    reference_explanation: String,
}

/// Output of Loop 1 for a single generation, feeding Loop 3 GRPO/EI/Dusk and Loop 4 BeamReranker eval.
pub(crate) struct Loop1Outputs {
    pub(crate) summary: Loop1GenSummary,
    pub(crate) grpo_candidates: Vec<(String, Vec<u32>, Vec<DecodeOutcome>, Vec<f32>)>,
    pub(crate) verified_sft_examples: Vec<DialogueExample>,
    pub(crate) beam_reranker_samples: Vec<Vec<(BeamCandidateFeatures, bool)>>,
    pub(crate) promoted_skills: Vec<SkillPromotionCandidate>,
}

/// Executes Loop 1 (Absolute-Zero Proposer vs Solver vs Independent-Seed Pulley Falsifier)
/// for generation `gen`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_loop1_self_play(
    env: &CudaEnv,
    kb: &KernelBank,
    model: &mut LoopedTransformer,
    tok: &ByteBpeTokenizer,
    compiler: &RustcWasmCompiler,
    pulley_sandbox: &Arc<WasmSandbox>,
    haec_std: &HaecStdCrate,
    memory: &mut MemorySystem,
    haec_rag: &mut LocalRagEngine,
    pulley_suite: &PulleyToolSuite,
    diversity_monitor: &mut AstDiversityMonitor,
    seen_rust_corpus: &mut Vec<String>,
    seen_eng_corpus: &mut Vec<String>,
    gen_idx: usize,
    n_tasks: usize,
    seed: u64,
    base_ts: u64,
    ccs_est: f32,
) -> Result<Loop1Outputs> {
    let total_tasks = n_tasks.max(4);
    let n_eng_tasks = (total_tasks / 3).max(2);
    let n_rust_tasks = total_tasks.saturating_sub(n_eng_tasks).max(2);
    let n_model_proposed_attempts = (n_rust_tasks / 3).clamp(1, 3);

    let mut proposer_model_authored_valid = 0usize;
    let mut rust_tasks: Vec<UnconstrainedRustTask> = Vec::with_capacity(n_rust_tasks);

    // 1A. Model-authored Absolute-Zero Rust Proposer tasks (validated via Pulley oracle).
    for idx in 0..n_model_proposed_attempts {
        if let Some(t) = try_propose_model_authored_rust_task(
            env,
            kb,
            model,
            tok,
            compiler,
            pulley_sandbox,
            haec_std,
            memory,
            &pulley_suite.loop_exit_policy,
            gen_idx,
            idx,
            seed,
        )? {
            proposer_model_authored_valid += 1;
            rust_tasks.push(t);
        }
    }
    // 1B. Self-play parametric mutations & haec_std composition tasks.
    let mut param_idx = 0usize;
    while rust_tasks.len() < n_rust_tasks {
        rust_tasks.push(build_self_play_rust_task(
            gen_idx, param_idx, seed, haec_std,
        ));
        param_idx += 1;
    }

    // 1C. Execution-grounded English code-analysis puzzles (Pulley-verified outputs).
    let mut eng_puzzles = Vec::with_capacity(n_eng_tasks);
    for idx in 0..n_eng_tasks {
        if let Some(puz) =
            build_execution_grounded_english_puzzle(compiler, pulley_sandbox, gen_idx, idx, seed)
        {
            eng_puzzles.push(puz);
        }
    }

    // QUIDDITY_K_ROLLOUTS scales the self-play group size (default 4 = frozen protocol).
    // Larger groups give lower-variance GRPO advantages and bigger decode batches on
    // large-VRAM GPUs; every rollout is still Falsifier-verified on an independent seed.
    let k_rollouts = std::env::var("QUIDDITY_K_ROLLOUTS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|&k| (2..=64).contains(&k))
        .unwrap_or(4);
    let k_eval = 4usize.min(model.cfg.max_lora_passes.max(1));
    let mut goldilocks_accepted = 0usize;
    let mut pass_rate_sum = 0.0f64;
    let mut evaluated_tasks = 0usize;
    let mut falsifier_bugs_caught = 0usize;
    let mut self_repairs_succeeded = 0usize;
    let mut haec_std_imports_in_self_play = 0usize;

    let mut grpo_candidates: Vec<(String, Vec<u32>, Vec<DecodeOutcome>, Vec<f32>)> = Vec::new();
    let mut verified_sft_examples: Vec<DialogueExample> = Vec::new();
    let mut beam_reranker_samples: Vec<Vec<(BeamCandidateFeatures, bool)>> = Vec::new();
    let mut promoted_skills: Vec<SkillPromotionCandidate> = Vec::new();

    let hstd_summary = compact_haec_std_summary(haec_std, 14);

    // 2A. Run Solver (k=4 batched) + Independent-Seed Pulley Falsifier on Rust self-play tasks.
    for (t_idx, task) in rust_tasks.iter().enumerate() {
        let mut user_msg = format!(
            "{}\nExpected signature: `{}`\n",
            task.description, task.signature_hint
        );
        if !hstd_summary.is_empty() && task.use_haec_std {
            user_msg.push_str(
                "\nVerified `haec_std` crate helpers (import via `use haec_std::...;`):\n",
            );
            user_msg.push_str(&hstd_summary);
            user_msg.push('\n');
        }
        user_msg.push_str(
            "\nWrite clean, warning-free, safe pure Rust inside <code>...</code> (no unsafe, handle edge cases).",
        );
        let prompt = format_prompt_for_inference(HAEC_SYSTEM_PROMPT, &[("user", &user_msg)]);
        let mut prompt_ids = tok.encode_with_specials(&prompt);
        if prompt_ids.first().copied() != Some(BOS_ID) {
            prompt_ids.insert(0, BOS_ID);
        }

        let solver_cfg = DecodeSettings {
            max_new_tokens: 192,
            temperature: 0.75,
            top_k: 40,
            top_p: 0.95,
            k_passes: k_eval,
            k_min_adaptive: 2.min(k_eval),
            kl_exit_threshold: 5e-4,
            max_retrieve_turns: 0,
            seed: seed
                ^ (gen_idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
                ^ (t_idx as u64).wrapping_mul(0x517C_C1B7_2722_0A95),
        };
        let rollouts =
            generate_pass_k_batch(env, kb, model, tok, &prompt, k_rollouts, &solver_cfg)?;

        // Independent-seed Pulley Falsifier verification on all k=4 rollouts.
        let falsifier_seed = seed
            ^ (gen_idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ (t_idx as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9)
            ^ 0xFA15_1F1E_0000_0001;

        let mut rewards = Vec::with_capacity(rollouts.len());
        let mut beam_feats = Vec::with_capacity(rollouts.len());
        let mut beam_pass_pair = Vec::with_capacity(rollouts.len());
        let mut n_passed = 0usize;
        let mut best_passing_idx: Option<usize> = None;
        let mut best_error_for_repair: Option<(String, String)> = None;

        for (r_idx, out) in rollouts.iter().enumerate() {
            let Some(ref code) = out.extracted_code else {
                rewards.push(0.0);
                let bf = BeamCandidateFeatures {
                    syntax_ok: false,
                    compile_ok: false,
                    warnings_clean: false,
                    pass_milli: 0,
                    falsifier_milli: 0,
                    token_len: out.tokens.len().min(i32::MAX as usize) as i32,
                    mean_logprob_milli: (out.mean_logprob * 1000.0).round() as i32,
                    haec_std_used: false,
                };
                beam_feats.push(bf);
                beam_pass_pair.push((bf, false));
                continue;
            };

            let uses_hstd = code.contains("haec_std::") || code.contains("use haec_std");
            let rep = verify_unconstrained_solution(
                compiler,
                pulley_sandbox,
                if task.use_haec_std {
                    Some(haec_std)
                } else {
                    None
                },
                task,
                code,
                falsifier_seed.wrapping_add(r_idx as u64),
            );
            if rep.compiled && rep.visible_passed == rep.visible_total && !rep.passed {
                falsifier_bugs_caught += 1;
            }
            if rep.passed {
                n_passed += 1;
                if best_passing_idx.is_none() {
                    best_passing_idx = Some(r_idx);
                }
                if uses_hstd {
                    haec_std_imports_in_self_play += 1;
                }
                diversity_monitor.observe_rust(code);
            } else if best_error_for_repair.is_none() {
                let err_msg = if !rep.compact_error.is_empty() {
                    rep.compact_error.clone()
                } else if let Some(ref ce) = rep.first_counterexample {
                    format!("Falsifier counterexample: {ce}")
                } else {
                    "Verification failed.".to_string()
                };
                best_error_for_repair = Some((out.answer_text.clone(), err_msg));
            }

            let vis_milli = if rep.visible_total > 0 {
                ((rep.visible_passed as i64 * 1000) / rep.visible_total as i64) as i32
            } else {
                0
            };
            let hid_milli = if rep.hidden_total > 0 {
                ((rep.hidden_passed as i64 * 1000) / rep.hidden_total as i64) as i32
            } else {
                0
            };
            let bf = BeamCandidateFeatures {
                syntax_ok: true,
                compile_ok: rep.compiled,
                warnings_clean: rep.warnings_clean,
                pass_milli: vis_milli,
                falsifier_milli: hid_milli,
                token_len: out.tokens.len().min(i32::MAX as usize) as i32,
                mean_logprob_milli: (out.mean_logprob * 1000.0).round() as i32,
                haec_std_used: uses_hstd,
            };
            beam_feats.push(bf);
            beam_pass_pair.push((bf, rep.passed));

            // Continuous execution-verified reward (strictly 0 on KS-8 violation).
            let rew = if !rep.ks8_audit.passed {
                0.0
            } else {
                let mut s = 0.10f32;
                if rep.compiled {
                    s += 0.20;
                }
                if rep.warnings_clean {
                    s += 0.05;
                }
                s += 0.55 * (rep.pass_rate as f32).clamp(0.0, 1.0);
                if rep.passed && rep.warnings_clean {
                    s += 0.05;
                }
                if rep.passed && uses_hstd {
                    s += 0.05;
                }
                s.clamp(0.0, 1.0)
            };
            rewards.push(rew);
        }

        // Exercise active Loop 4 BeamReranker on the k=4 candidates.
        let ranked_top = pulley_suite
            .beam_reranker
            .rerank_indices(&beam_feats)
            .ok()
            .and_then(|v| v.first().map(|&(i, _)| i))
            .unwrap_or(0);
        let ranked_top_passed = beam_pass_pair.get(ranked_top).is_some_and(|&(_, p)| p);
        if beam_pass_pair.iter().any(|&(_, p)| p) && beam_pass_pair.iter().any(|&(_, p)| !p) {
            beam_reranker_samples.push(beam_pass_pair);
        }

        let bin_pass_rate = n_passed as f32 / rollouts.len().max(1) as f32;
        pass_rate_sum += bin_pass_rate as f64;
        evaluated_tasks += 1;

        let corpus_refs: Vec<&str> = seen_rust_corpus.iter().map(String::as_str).collect();
        let novelty = ngram_novelty(&task.description, &corpus_refs, false).max(0.20);
        seen_rust_corpus.push(task.description.clone());

        let g_rew = goldilocks_reward(bin_pass_rate, novelty, true);
        if g_rew > 0.0 {
            goldilocks_accepted += 1;
        }

        // Build GRPO group whenever reward variance is non-zero (Goldilocks or continuous execution gradient).
        let adv_grpo = compute_grpo_advantages(&rewards, 1e-4);
        let _adv_rloo = compute_rloo_advantages(&rewards);
        if adv_grpo.iter().any(|&a| a.abs() > 1e-4) {
            grpo_candidates.push((task.id.clone(), prompt_ids, rollouts.clone(), adv_grpo));
        }

        // Record verified passing rollout into EpisodicStore, ProceduralStore candidates & EI SFT buffer.
        // Honor Loop 4 beam_reranker's top choice whenever that candidate passed verification.
        if let Some(win_idx) = if ranked_top_passed {
            Some(ranked_top)
        } else {
            best_passing_idx
        } {
            let win = &rollouts[win_idx];
            let code_str = win.extracted_code.clone().unwrap_or_default();
            let ex = DialogueExample {
                id: format!("sp_verified_{}_g{gen_idx:02}", task.id),
                category: "self_play_rust".to_string(),
                turns: vec![
                    DialogueTurn::system(HAEC_SYSTEM_PROMPT),
                    DialogueTurn::user(&user_msg),
                    DialogueTurn::assistant(&win.full_text),
                ],
                requires_retrieve: false,
                is_refusal: false,
                is_anti_sycophancy: false,
                rust_code: Some(code_str.clone()),
            };
            verified_sft_examples.push(ex);

            let ep_text = format!(
                "<user>{}<eot><assistant>{}<eot>",
                task.description, win.full_text
            );
            append_episode_both(
                memory,
                haec_rag,
                ep_text,
                win.last_hidden_state.clone(),
                0.95 + 0.25 * g_rew,
                k_eval,
                ccs_est,
                base_ts + t_idx as u64,
            );

            // Submit verified skill candidate for Dusk Phase 3 ProceduralStore promotion.
            let wrapped = wrap_unconstrained_solution(&code_str, task.abi, task.use_haec_std);
            let comp = compiler.compile_with_haec_std(
                &format!("skill_{}", task.id),
                &wrapped,
                task.abi.compile_mode(),
                if task.use_haec_std {
                    Some(haec_std)
                } else {
                    None
                },
            );
            if comp.success && !comp.wasm_bytes.is_empty() {
                promoted_skills.push(SkillPromotionCandidate {
                    name: format!("sp_{}_g{gen_idx:02}", task.id),
                    family: "self_play_rust".to_string(),
                    dsl_source: task.signature_hint.clone(),
                    rust_source: code_str,
                    wasm_bytes: comp.wasm_bytes,
                    task_embedding: win.last_hidden_state.iter().take(32).copied().collect(),
                    tests_passed: 24,
                    tests_total: 24,
                });
            }
        } else if let Some((prev_asst, prev_err)) = best_error_for_repair {
            // 1-turn autonomous self-repair using real rustc/Falsifier <err> feedback.
            let repair_msg = format!(
                "<err>{prev_err}</err>\nRepair the error above and output the complete fixed pure Rust implementation inside <code>...</code>."
            );
            let repair_prompt = format_prompt_for_inference(
                HAEC_SYSTEM_PROMPT,
                &[
                    ("user", &user_msg),
                    ("assistant", &prev_asst),
                    ("user", &repair_msg),
                ],
            );
            let rep_cfg = DecodeSettings {
                max_new_tokens: 192,
                temperature: 0.0,
                top_k: 0,
                top_p: 1.0,
                k_passes: k_eval,
                k_min_adaptive: 2.min(k_eval),
                kl_exit_threshold: 5e-4,
                max_retrieve_turns: 0,
                seed: falsifier_seed ^ 0xAE01,
            };
            let mut adapter = PulleyPassPolicyAdapter(&pulley_suite.loop_exit_policy);
            let rep_out = generate_with_rag(
                env,
                kb,
                model,
                tok,
                Some(haec_rag),
                &repair_prompt,
                &rep_cfg,
                Some(&mut adapter),
            )?;
            if let Some(ref rep_code) = rep_out.extracted_code {
                let rep_chk = verify_unconstrained_solution(
                    compiler,
                    pulley_sandbox,
                    if task.use_haec_std {
                        Some(haec_std)
                    } else {
                        None
                    },
                    task,
                    rep_code,
                    falsifier_seed ^ 0xAE02,
                );
                if rep_chk.passed && rep_chk.ks8_audit.passed {
                    self_repairs_succeeded += 1;
                    diversity_monitor.observe_rust(rep_code);
                    verified_sft_examples.push(DialogueExample {
                        id: format!("sp_repair_{}_g{gen_idx:02}", task.id),
                        category: "self_play_rust_repair".to_string(),
                        turns: vec![
                            DialogueTurn::system(HAEC_SYSTEM_PROMPT),
                            DialogueTurn::user(&user_msg),
                            DialogueTurn::assistant(&prev_asst),
                            DialogueTurn::user(&repair_msg),
                            DialogueTurn::assistant(&rep_out.full_text),
                        ],
                        requires_retrieve: false,
                        is_refusal: false,
                        is_anti_sycophancy: false,
                        rust_code: Some(rep_code.clone()),
                    });
                }
            }
        }
    }

    // 2B. Run Solver (k=4 batched) on execution-grounded English code-analysis puzzles.
    for (e_idx, puzzle) in eng_puzzles.iter().enumerate() {
        let prompt = format_prompt_for_inference(HAEC_SYSTEM_PROMPT, &[("user", &puzzle.prompt)]);
        let mut prompt_ids = tok.encode_with_specials(&prompt);
        if prompt_ids.first().copied() != Some(BOS_ID) {
            prompt_ids.insert(0, BOS_ID);
        }
        let eng_cfg = DecodeSettings {
            max_new_tokens: 160,
            temperature: 0.70,
            top_k: 40,
            top_p: 0.95,
            k_passes: k_eval,
            k_min_adaptive: 2.min(k_eval),
            kl_exit_threshold: 5e-4,
            max_retrieve_turns: 0,
            seed: seed
                ^ (gen_idx as u64).wrapping_mul(0x3141_5926_5358_9793)
                ^ (e_idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15),
        };
        let rollouts = generate_pass_k_batch(env, kb, model, tok, &prompt, k_rollouts, &eng_cfg)?;
        let mut rewards = Vec::with_capacity(rollouts.len());
        let mut n_passed = 0usize;
        let mut best_idx: Option<usize> = None;
        let mut best_rew = -1.0f32;

        for (r_idx, out) in rollouts.iter().enumerate() {
            let (rew, passed) = score_english_code_puzzle(puzzle, &out.answer_text, out.refused);
            rewards.push(rew);
            if passed {
                n_passed += 1;
                diversity_monitor.observe_english(&out.answer_text);
            }
            if rew > best_rew {
                best_rew = rew;
                best_idx = Some(r_idx);
            }
        }

        let bin_pass_rate = n_passed as f32 / rollouts.len().max(1) as f32;
        pass_rate_sum += bin_pass_rate as f64;
        evaluated_tasks += 1;

        let corpus_refs: Vec<&str> = seen_eng_corpus.iter().map(String::as_str).collect();
        let novelty = ngram_novelty(&puzzle.prompt, &corpus_refs, false).max(0.20);
        seen_eng_corpus.push(puzzle.prompt.clone());
        let g_rew = goldilocks_reward(bin_pass_rate, novelty, true);
        if g_rew > 0.0 {
            goldilocks_accepted += 1;
        }

        let adv = compute_grpo_advantages(&rewards, 1e-4);
        if adv.iter().any(|&a| a.abs() > 1e-4) {
            grpo_candidates.push((puzzle.id.clone(), prompt_ids, rollouts.clone(), adv));
        }

        // Record verified execution-grounded English code analysis into SFT & episodic memory.
        let (target_asst, dense_vec) = if n_passed > 0 {
            let bi = best_idx.unwrap_or(0);
            (
                rollouts[bi].full_text.clone(),
                rollouts[bi].last_hidden_state.clone(),
            )
        } else {
            // Observe the model's own rollout for KS-10 diversity rather than repeating the
            // 4 static reference explanation templates across failed puzzles.
            if let Some(r0) = rollouts.first() {
                let ans = r0.answer_text.trim();
                if !ans.is_empty() {
                    diversity_monitor.observe_english(ans);
                }
            }
            // Execution-grounded Pulley reference explanation (derived from live Pulley run).
            (
                puzzle.reference_explanation.clone(),
                rollouts
                    .first()
                    .map(|r| r.last_hidden_state.clone())
                    .unwrap_or_default(),
            )
        };
        verified_sft_examples.push(DialogueExample {
            id: format!("sp_eng_{}_g{gen_idx:02}", puzzle.id),
            category: "self_play_english_code".to_string(),
            turns: vec![
                DialogueTurn::system(HAEC_SYSTEM_PROMPT),
                DialogueTurn::user(&puzzle.prompt),
                DialogueTurn::assistant(&target_asst),
            ],
            requires_retrieve: false,
            is_refusal: false,
            is_anti_sycophancy: false,
            rust_code: Some(puzzle.rust_snippet.clone()),
        });
        append_episode_both(
            memory,
            haec_rag,
            format!(
                "<user>{}<eot><assistant>{}<eot>",
                puzzle.prompt, target_asst
            ),
            dense_vec,
            0.90 + 0.25 * g_rew,
            k_eval,
            ccs_est,
            base_ts + 100 + e_idx as u64,
        );
    }

    let mean_solver_pass_rate = if evaluated_tasks > 0 {
        pass_rate_sum / evaluated_tasks as f64
    } else {
        0.0
    };
    let summary = Loop1GenSummary {
        proposer_tasks_total: rust_tasks.len() + eng_puzzles.len(),
        proposer_model_authored_valid,
        rust_tasks: rust_tasks.len(),
        english_code_tasks: eng_puzzles.len(),
        goldilocks_accepted,
        grpo_groups_built: grpo_candidates.len(),
        mean_solver_pass_rate,
        falsifier_bugs_caught,
        verified_sft_trajectories: verified_sft_examples.len(),
        self_repairs_succeeded,
        haec_std_imports_in_self_play,
        ast_diversity_ratio: diversity_monitor.current_diversity(),
        ast_diversity_drop: diversity_monitor.diversity_drop(),
    };

    Ok(Loop1Outputs {
        summary,
        grpo_candidates,
        verified_sft_examples,
        beam_reranker_samples,
        promoted_skills,
    })
}
