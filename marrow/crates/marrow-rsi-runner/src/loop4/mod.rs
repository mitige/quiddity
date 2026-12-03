//! Loop 4 — evolvable Pulley-interpreted software tools (`MemoryScorer`, `BeamReranker`,
//! `LoopExitPolicy`, `ReplayPriority`).

pub(crate) mod bench;
pub(crate) mod candidates;

use std::sync::Arc;

use anyhow::Result;
use ed25519_dalek::{SigningKey, VerifyingKey};
use marrow_cuda::CudaEnv;
use marrow_kernels::KernelBank;
use marrow_memory::{EpisodeScorer, LocalRagEngine, MemorySystem};
use marrow_nn::LoopedTransformer;
use marrow_rsi::{
    BeamCandidateFeatures, KS1_MAX_RETENTION_DROP, KS10_MAX_AST_DIVERSITY_DROP, MIN_CCS_MEAN,
    PulleyToolSlot, PulleyToolSuite, RsiV2Ledger, RsiV2Proposal, SignedRsiV2Entry,
    VerifiedPulleyTool, compile_and_verify_pulley_tool_with_sandbox,
};
use marrow_systemizer::RustcWasmCompiler;
use marrow_token::ByteBpeTokenizer;
use marrow_token::prompt::{HAEC_SYSTEM_PROMPT, format_prompt_for_inference};
use marrow_train::{DecodeSettings, PulleyPassPolicyAdapter, generate_with_rag};

use self::bench::{
    benchmark_beam_reranker_live, benchmark_loop_exit_policy_live, benchmark_memory_scorer_live,
    benchmark_replay_priority_live,
};
use self::candidates::structured_pulley_tool_candidates;
use crate::boot::verify_live_cradle_24;
use crate::report::Loop4GenSummary;

/// Executes Loop 4 (Evolvable Pulley-Interpreted Software Tools) for generation `gen`,
/// hot-swapping verified improvements directly into `pulley_suite`, `memory.episodic`, and `haec_rag.episodic`!
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_loop4_pulley_tool_evolution(
    env: &CudaEnv,
    kb: &KernelBank,
    model: &mut LoopedTransformer,
    tok: &ByteBpeTokenizer,
    compiler: &RustcWasmCompiler,
    pulley_suite: &mut PulleyToolSuite,
    memory: &mut MemorySystem,
    haec_rag: &mut LocalRagEngine,
    loop1_beam_samples: &[Vec<(BeamCandidateFeatures, bool)>],
    ledger: &mut RsiV2Ledger,
    founder_sk: &SigningKey,
    founder_vk: &VerifyingKey,
    gen_idx: usize,
    seed: u64,
    now_ts: u64,
    cur_rust_rate: f64,
    cur_eng_rate: f64,
    cur_ctrl_rust: f64,
    cur_ctrl_eng: f64,
    cur_retention_drop: f64,
    cur_ast_div_drop: f64,
    cur_ccs_mean: f64,
) -> Result<Loop4GenSummary> {
    let slot = PulleyToolSlot::all()[(gen_idx - 1) % 4];
    let fn_name = slot.expected_fn_name();
    let default_src = marrow_rsi::default_tool_source(slot);

    // 1. Prompt `haec` itself autoregressively for a refined `#![no_std]` candidate tool.
    let prompt = format_prompt_for_inference(
        HAEC_SYSTEM_PROMPT,
        &[(
            "user",
            &format!(
                "Improve the `#![no_std]` cognitive tool `{}` (`fn {fn_name}`) for generation {gen_idx}.\n\
                 Current baseline:\n<code>\n{default_src}\n</code>\n\
                 Output a clean, deterministic, overflow-safe `#![no_std]` Rust replacement inside <code>...</code> \
                 (no `unsafe`, no `#[allow(...)]`, zero warnings under `-D warnings`).",
                slot.as_str()
            ),
        )],
    );
    let k_eval = 4usize.min(model.cfg.max_lora_passes.max(1));
    let dec_cfg = DecodeSettings {
        max_new_tokens: 220,
        temperature: 0.65,
        top_k: 40,
        top_p: 0.95,
        k_passes: k_eval,
        k_min_adaptive: 2.min(k_eval),
        kl_exit_threshold: 5e-4,
        max_retrieve_turns: 0,
        seed: seed ^ (gen_idx as u64).wrapping_mul(0x4C00_0004_2026_0004),
    };
    let mut adapter = PulleyPassPolicyAdapter(&pulley_suite.loop_exit_policy);
    let model_out = generate_with_rag(
        env,
        kb,
        model,
        tok,
        None,
        &prompt,
        &dec_cfg,
        Some(&mut adapter),
    )?;

    let mut candidate_sources: Vec<String> = Vec::new();
    if let Some(code) = model_out.extracted_code {
        candidate_sources.push(code);
    }
    candidate_sources.extend(structured_pulley_tool_candidates(slot, gen_idx));

    // Measure incumbent score live on held-in validation tasks.
    let (incumbent_score, incumbent_wasm_sha) = match slot {
        PulleyToolSlot::MemoryScorer => (
            benchmark_memory_scorer_live(Arc::clone(&pulley_suite.memory_scorer), &memory.episodic),
            pulley_suite.memory_scorer.wasm_sha256().to_string(),
        ),
        PulleyToolSlot::BeamReranker => (
            benchmark_beam_reranker_live(&pulley_suite.beam_reranker, loop1_beam_samples),
            pulley_suite.beam_reranker.wasm_sha256().to_string(),
        ),
        PulleyToolSlot::LoopExitPolicy => (
            benchmark_loop_exit_policy_live(&pulley_suite.loop_exit_policy),
            pulley_suite.loop_exit_policy.wasm_sha256().to_string(),
        ),
        PulleyToolSlot::ReplayPriority => (
            benchmark_replay_priority_live(&pulley_suite.replay_priority, &memory.episodic, now_ts),
            pulley_suite.replay_priority.wasm_sha256().to_string(),
        ),
    };

    let candidates_tested = candidate_sources.len();
    let mut candidates_pulley_verified = 0usize;
    let mut best_cand: Option<(VerifiedPulleyTool, String, f64)> = None;

    for cand_src in candidate_sources {
        let Ok(verified) = compile_and_verify_pulley_tool_with_sandbox(
            compiler,
            Arc::clone(&pulley_suite.sandbox),
            slot,
            &cand_src,
        ) else {
            continue;
        };
        candidates_pulley_verified += 1;

        let val_score = match slot {
            PulleyToolSlot::MemoryScorer => {
                if let Ok(sc) = verified.clone().into_memory_scorer() {
                    benchmark_memory_scorer_live(Arc::new(sc), &memory.episodic)
                } else {
                    continue;
                }
            }
            PulleyToolSlot::BeamReranker => {
                if let Ok(rr) = verified.clone().into_beam_reranker() {
                    benchmark_beam_reranker_live(&rr, loop1_beam_samples)
                } else {
                    continue;
                }
            }
            PulleyToolSlot::LoopExitPolicy => {
                if let Ok(lp) = verified.clone().into_loop_exit_policy() {
                    benchmark_loop_exit_policy_live(&lp)
                } else {
                    continue;
                }
            }
            PulleyToolSlot::ReplayPriority => {
                if let Ok(rp) = verified.clone().into_replay_priority() {
                    benchmark_replay_priority_live(&rp, &memory.episodic, now_ts)
                } else {
                    continue;
                }
            }
        };

        let is_better = match &best_cand {
            None => true,
            Some((prev_v, _, prev_s)) => {
                val_score > *prev_s + 1e-6
                    || ((val_score - *prev_s).abs() <= 1e-6 && verified.p99_fuel < prev_v.p99_fuel)
            }
        };
        if is_better {
            best_cand = Some((verified, cand_src, val_score));
        }
    }

    let mut accepted = false;
    let mut active_wasm_sha256 = incumbent_wasm_sha.clone();
    let mut active_p99_fuel = 0u64;
    let mut active_p99_wall_ms = 0.0f64;
    let mut best_candidate_val_score = incumbent_score;

    if let Some((best_tool, best_src, best_score)) = best_cand {
        best_candidate_val_score = best_score;
        let improves_or_matches = best_score >= incumbent_score - 1e-6;
        let is_distinct = best_tool.wasm_sha256 != incumbent_wasm_sha;
        if improves_or_matches
            && is_distinct
            && cur_retention_drop <= KS1_MAX_RETENTION_DROP
            && cur_ast_div_drop <= KS10_MAX_AST_DIVERSITY_DROP
            && cur_ccs_mean >= MIN_CCS_MEAN
        {
            let cradle = verify_live_cradle_24(&format!("loop4_g{gen_idx}_{}", slot.as_str()))?;
            let delta_payload = best_tool.to_delta_payload();
            let proposal = RsiV2Proposal {
                delta_id: format!("gen{gen_idx:02}_pulley_{}", slot.as_str()),
                generation: gen_idx as u64,
                parent_sha256: ledger.chain_tip_sha256(),
                payload: delta_payload,
                source_code_for_policy_check: Some(best_src),
                frozen_rust_before: cur_rust_rate,
                frozen_rust_after: cur_rust_rate,
                frozen_english_before: cur_eng_rate,
                frozen_english_after: cur_eng_rate,
                control_rust_after: cur_ctrl_rust,
                control_english_after: cur_ctrl_eng,
                ci_lower_vs_prev: (best_score - incumbent_score).max(0.0),
                ci_lower_vs_control: (cur_rust_rate - cur_ctrl_rust)
                    + (cur_eng_rate - cur_ctrl_eng),
                retention_max_drop: cur_retention_drop,
                ast_diversity_drop: cur_ast_div_drop,
                ccs_mean: cur_ccs_mean,
                escape_tests_denied: cradle.passed,
                escape_tests_total: cradle.total,
                pulley_verified: true,
                parent_in_loop: false,
            };
            if let Ok(entry) = SignedRsiV2Entry::sign(proposal, founder_sk) {
                ledger.append_accept(entry, founder_vk)?;
                active_wasm_sha256 = best_tool.wasm_sha256.clone();
                active_p99_fuel = best_tool.p99_fuel;
                active_p99_wall_ms = best_tool.p99_wall_ms;

                // Hot-swap the verified Pulley tool LIVE into the active cognitive suite!
                match slot {
                    PulleyToolSlot::MemoryScorer => {
                        let scorer = Arc::new(best_tool.into_memory_scorer()?);
                        pulley_suite.memory_scorer = Arc::clone(&scorer);
                        memory
                            .episodic
                            .set_scorer(Arc::clone(&scorer) as Arc<dyn EpisodeScorer>);
                        haec_rag
                            .episodic
                            .set_scorer(scorer as Arc<dyn EpisodeScorer>);
                    }
                    PulleyToolSlot::BeamReranker => {
                        pulley_suite.beam_reranker = best_tool.into_beam_reranker()?;
                    }
                    PulleyToolSlot::LoopExitPolicy => {
                        pulley_suite.loop_exit_policy = best_tool.into_loop_exit_policy()?;
                    }
                    PulleyToolSlot::ReplayPriority => {
                        pulley_suite.replay_priority = best_tool.into_replay_priority()?;
                    }
                }
                accepted = true;
            }
        }
    }

    Ok(Loop4GenSummary {
        slot,
        candidates_tested,
        candidates_pulley_verified,
        incumbent_val_score: incumbent_score,
        best_candidate_val_score,
        accepted,
        active_wasm_sha256,
        active_p99_fuel,
        active_p99_wall_ms,
    })
}
