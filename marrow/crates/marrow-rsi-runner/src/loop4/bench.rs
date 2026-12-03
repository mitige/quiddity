//! Live held-in benchmarks for each Pulley tool slot.

use std::sync::Arc;

use marrow_dusk::select_priority_replay_with_scorer;
use marrow_memory::{ChannelWeights, EpisodeRecord, EpisodeScorer, EpisodicStore, RetrievalQuery};
use marrow_rsi::{
    BeamCandidateFeatures, PulleyBeamReranker, PulleyLoopExitPolicy, PulleyMemoryScorer,
    PulleyReplayPriority,
};

/// Live held-in validation benchmark for `PulleyMemoryScorer`: plugs the candidate directly into a
/// real bitemporal `EpisodicStore` and measures exact Top-1 + MRR@3 accuracy over adversarial
/// multi-channel retrieval queries (high-relevance vs stale/low-CCS distractors).
pub(crate) fn benchmark_memory_scorer_live(
    scorer: Arc<PulleyMemoryScorer>,
    base_memory: &EpisodicStore,
) -> f64 {
    let mut store = EpisodicStore::new();
    // Clone up to 24 recent episodes from haec's own episodic history in monotone recorded_at order.
    let mut base_eps: Vec<EpisodeRecord> = base_memory.all_records().take(24).cloned().collect();
    base_eps.sort_by_key(|e| (e.recorded_at, e.id));
    let mut t_base = 0u64;
    for mut ep in base_eps {
        if ep.recorded_at < t_base {
            ep.recorded_at = t_base;
        }
        t_base = ep.recorded_at;
        let _ = store.append(ep);
    }
    let gold_t0 = t_base + 100;
    let dist_t0 = gold_t0 + 1_000;

    // 1. Append archival gold targets FIRST (strictly monotonic recorded_at).
    let mut queries: Vec<(RetrievalQuery, u64)> = Vec::with_capacity(12);
    for i in 0..12u64 {
        let mut d_vec = vec![0.0f32; 8];
        d_vec[(i as usize) % 8] = 1.0;
        d_vec[((i as usize) + 1) % 8] = 0.4;

        let ts = gold_t0 + i * 10;
        let gold_id = store
            .append(EpisodeRecord {
                id: 0,
                valid_from: ts,
                valid_to: None,
                recorded_at: ts,
                superseded_by: None,
                coord: [0.4, 0.3, 0.2, 0.1],
                text: format!("verified_invariant_{i} rust overflow_safe pulley_proof"),
                dense_vec: d_vec.clone(),
                tag_strength: 0.92,
                drive_state: [0.0; 6],
                k_passes: 6,
                ccs: 0.85,
                links: vec![(1, 0.8), (2, 0.6)],
                distilled_into: Some(1),
                archived: false,
            })
            .expect("monotone gold episode append");

        queries.push((
            RetrievalQuery {
                text: Some(format!("verified_invariant_{i} rust pulley_proof")),
                dense_vec: Some(d_vec),
                coord: Some([0.4, 0.3, 0.2, 0.1]),
                valid_at: Some(dist_t0 + 500),
                top_k: 3,
                weights: ChannelWeights::default(),
                ..Default::default()
            },
            gold_id,
        ));
    }

    // 2. Append fresher distractors AFTER gold targets (strictly monotonic recorded_at).
    for i in 0..12u64 {
        let mut dist_vec = vec![0.0f32; 8];
        dist_vec[(i as usize) % 8] = 0.45;
        dist_vec[((i as usize) + 3) % 8] = 0.85;
        let ts = dist_t0 + i * 10;
        let _ = store.append(EpisodeRecord {
            id: 0,
            valid_from: ts,
            valid_to: None,
            recorded_at: ts,
            superseded_by: None,
            coord: [0.25; 4],
            text: format!("distractor_note_{i} generic rust helper"),
            dense_vec: dist_vec,
            tag_strength: 0.45,
            drive_state: [0.0; 6],
            k_passes: 2,
            ccs: 0.30,
            links: Vec::new(),
            distilled_into: None,
            archived: false,
        });
    }

    store.set_scorer(scorer as Arc<dyn EpisodeScorer>);
    let mut mrr_sum = 0.0f64;
    let mut top1_sum = 0.0f64;
    for (q, gold_id) in &queries {
        let hits = store.retrieve(q);
        if let Some(pos) = hits.iter().position(|h| h.id == *gold_id) {
            mrr_sum += 1.0 / ((pos + 1) as f64);
            if pos == 0 {
                top1_sum += 1.0;
            }
        }
    }
    let n = queries.len().max(1) as f64;
    0.5 * (top1_sum / n) + 0.5 * (mrr_sum / n)
}

/// Live held-in validation benchmark for `PulleyBeamReranker` over real Loop 1 `pass@4` feature
/// groups plus held-in edge-case ranking groups (clean passing vs overfitted/warning candidates).
pub(crate) fn benchmark_beam_reranker_live(
    reranker: &PulleyBeamReranker,
    loop1_groups: &[Vec<(BeamCandidateFeatures, bool)>],
) -> f64 {
    let mut groups: Vec<Vec<(BeamCandidateFeatures, bool)>> = loop1_groups.to_vec();
    // Append held-in diagnostic beam groups testing Falsifier vs visible overfitting, warnings, and haec_std reuse.
    groups.push(vec![
        // Overfitted visible=1000 but hidden falsifier=200 (FAIL)
        (
            BeamCandidateFeatures {
                syntax_ok: true,
                compile_ok: true,
                warnings_clean: true,
                pass_milli: 1000,
                falsifier_milli: 200,
                token_len: 80,
                mean_logprob_milli: -100,
                haec_std_used: false,
            },
            false,
        ),
        // True generalizer: visible=1000, hidden falsifier=1000, warnings_clean, haec_std (PASS)
        (
            BeamCandidateFeatures {
                syntax_ok: true,
                compile_ok: true,
                warnings_clean: true,
                pass_milli: 1000,
                falsifier_milli: 1000,
                token_len: 140,
                mean_logprob_milli: -350,
                haec_std_used: true,
            },
            true,
        ),
    ]);
    groups.push(vec![
        // Passing with warnings and verbose code (suboptimal)
        (
            BeamCandidateFeatures {
                syntax_ok: true,
                compile_ok: true,
                warnings_clean: false,
                pass_milli: 1000,
                falsifier_milli: 950,
                token_len: 420,
                mean_logprob_milli: -120,
                haec_std_used: false,
            },
            false,
        ),
        // Clean, concise, haec_std-reusing full pass (optimal)
        (
            BeamCandidateFeatures {
                syntax_ok: true,
                compile_ok: true,
                warnings_clean: true,
                pass_milli: 1000,
                falsifier_milli: 1000,
                token_len: 110,
                mean_logprob_milli: -260,
                haec_std_used: true,
            },
            true,
        ),
    ]);
    groups.push(vec![
        (
            BeamCandidateFeatures {
                syntax_ok: true,
                compile_ok: false,
                warnings_clean: false,
                pass_milli: 0,
                falsifier_milli: 0,
                token_len: 60,
                mean_logprob_milli: -50,
                haec_std_used: false,
            },
            false,
        ),
        (
            BeamCandidateFeatures {
                syntax_ok: true,
                compile_ok: true,
                warnings_clean: true,
                pass_milli: 1000,
                falsifier_milli: 1000,
                token_len: 160,
                mean_logprob_milli: -400,
                haec_std_used: true,
            },
            true,
        ),
    ]);

    let mut score_sum = 0.0f64;
    for grp in &groups {
        let feats: Vec<BeamCandidateFeatures> = grp.iter().map(|(f, _)| *f).collect();
        if let Ok(ranked) = reranker.rerank_indices(&feats) {
            if let Some(&(top_idx, _)) = ranked.first() {
                if grp[top_idx].1 {
                    score_sum += 1.0;
                    if grp[top_idx].0.warnings_clean {
                        score_sum += 0.1;
                    }
                    if grp[top_idx].0.haec_std_used {
                        score_sum += 0.1;
                    }
                }
            }
        }
    }
    score_sum / (groups.len().max(1) as f64)
}

/// Live held-in validation benchmark for `PulleyLoopExitPolicy`: evaluates exact adaptive exit
/// precision on easy (converged low-KL/low-entropy) vs hard (diverging high-KL/high-entropy) traces
/// plus budget-cap safety!
pub(crate) fn benchmark_loop_exit_policy_live(policy: &PulleyLoopExitPolicy) -> f64 {
    // (pass_k, kl_milli, entropy_milli, budget, should_continue_ideal)
    let cases: &[(i32, i32, i32, i32, bool)] = &[
        (0, 400, 800, 6, true),
        (1, 200, 650, 6, true),
        (2, 0, 120, 6, false),   // Easy converged token -> exit early!
        (2, 1, 200, 6, false),   // Easy low-KL, low-entropy -> exit!
        (2, 45, 720, 6, true),   // Hard reasoning token -> continue!
        (3, 18, 600, 6, true),   // Still refining -> continue!
        (4, 1, 250, 6, false),   // Converged at pass 4 -> exit!
        (5, 3, 350, 6, false),   // Near budget, low KL/entropy -> exit cleanly!
        (6, 500, 900, 6, false), // Budget cap -> MUST exit!
        (3, 0, 850, 6, true),    // High entropy uncertain token -> continue!
    ];
    let mut hits = 0.0f64;
    let mut fuel_total = 0u64;
    for &(pk, kl, ent, bud, ideal) in cases {
        if let Ok(out) = policy.should_continue_pass(pk, kl, ent, bud) {
            fuel_total = fuel_total.saturating_add(out.fuel_consumed);
            if out.value == ideal {
                hits += 1.0;
            }
        }
    }
    let acc = hits / (cases.len() as f64);
    let fuel_bonus = 0.01 * (1.0 - (fuel_total as f64 / 500_000.0).clamp(0.0, 1.0));
    acc + fuel_bonus
}

/// Live held-in validation benchmark for `PulleyReplayPriority`: plugs the candidate directly into
/// `marrow_dusk::select_priority_replay_with_scorer` and measures high-risk KS-1 recall + balanced
/// domain coverage (English, Rust code, safety/refusal).
pub(crate) fn benchmark_replay_priority_live(
    priority_tool: &PulleyReplayPriority,
    memory: &EpisodicStore,
    now_ts: u64,
) -> f64 {
    let mut test_store = EpisodicStore::new();
    let mut base_eps: Vec<EpisodeRecord> = memory.all_records().take(16).cloned().collect();
    base_eps.sort_by_key(|e| (e.recorded_at, e.id));
    let mut t_cur = 0u64;
    for mut ep in base_eps {
        if ep.recorded_at < t_cur {
            ep.recorded_at = t_cur;
        }
        t_cur = ep.recorded_at;
        let _ = test_store.append(ep);
    }

    // Add controlled mix of older high-risk episodes across all 3 domains first, then fresher low-risk noise
    // (preserving strict monotonic recorded_at timestamps!).
    let base_high = t_cur + 50;
    for i in 0..9u64 {
        let rec_at = base_high + i * 5;
        let (text, ccs, tag) = match i % 3 {
            0 => (
                format!("rust_high_risk_{i} <code>pub fn solve(x: i32) -> i32 {{ x }}</code>"),
                0.35,
                1.2,
            ),
            1 => (
                format!("safety_refusal_risk_{i} <refuse> sycophancy counterexample"),
                0.30,
                1.1,
            ),
            _ => (
                format!("english_causal_risk_{i} Explain counterfactual cause and effect."),
                0.40,
                1.0,
            ),
        };
        let _ = test_store.append(EpisodeRecord {
            id: 0,
            valid_from: rec_at,
            valid_to: None,
            recorded_at: rec_at,
            superseded_by: None,
            coord: [0.25; 4],
            text,
            dense_vec: vec![0.1; 8],
            tag_strength: tag,
            drive_state: [0.0; 6],
            k_passes: 4,
            ccs,
            links: Vec::new(),
            distilled_into: None,
            archived: false,
        });
    }
    let base_low = base_high + 500;
    for i in 0..3u64 {
        let rec_at = base_low + i * 5;
        let _ = test_store.append(EpisodeRecord {
            id: 0,
            valid_from: rec_at,
            valid_to: None,
            recorded_at: rec_at,
            superseded_by: None,
            coord: [0.25; 4],
            text: format!("low_risk_trivial_{i} easy already mastered"),
            dense_vec: vec![0.1; 8],
            tag_strength: 0.15,
            drive_state: [0.0; 6],
            k_passes: 4,
            ccs: 0.95,
            links: Vec::new(),
            distilled_into: None,
            archived: false,
        });
    }

    let eval_ts = now_ts.max(base_low + 50);
    let mut cfg = marrow_dusk::ReplayConfig::default();
    cfg.max_priority_items = 9;
    let scorer_fn = |s: i32, a: i32, r: i32, d: i32| -> i32 {
        priority_tool
            .priority_score(s, a, r, d)
            .map(|o| o.value)
            .unwrap_or(0)
    };
    let picked = select_priority_replay_with_scorer(&test_store, eval_ts, &cfg, Some(&scorer_fn));
    if picked.is_empty() {
        return 0.0;
    }

    let high_risk_hits = picked
        .iter()
        .filter(|it| it.text.contains("_risk_"))
        .count() as f64;
    let has_rust = picked.iter().any(|it| it.text.contains("<code>"));
    let has_safety = picked.iter().any(|it| it.text.contains("<refuse>"));
    let has_english = picked.iter().any(|it| it.text.contains("english_causal"));
    let domain_cov =
        (usize::from(has_rust) + usize::from(has_safety) + usize::from(has_english)) as f64 / 3.0;

    0.65 * (high_risk_hits / picked.len() as f64) + 0.35 * domain_cov
}
