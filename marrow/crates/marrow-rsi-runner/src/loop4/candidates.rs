//! Structured `#![no_std]` refinement candidates for each Pulley tool slot.

use marrow_rsi::PulleyToolSlot;

/// Generates structured `#![no_std]` refinement candidates for a given Loop 4 [`PulleyToolSlot`]
/// (zero `unsafe`, zero `allow(...)`, `-D warnings` clean) to complement `haec`'s autoregressive proposals.
pub(crate) fn structured_pulley_tool_candidates(
    slot: PulleyToolSlot,
    gen_idx: usize,
) -> Vec<String> {
    match slot {
        PulleyToolSlot::MemoryScorer => vec![
            // Candidate A: higher relevance & multi-channel agreement bonus + gentler archival decay
            format!(
                r#"pub fn score_episode(features: &[i32]) -> i32 {{
    if features.len() < 18 {{
        return 0;
    }}
    let dense = features[8];
    let bm25 = features[9];
    let base_fusion = features[12] as i64;
    let tag_strength = features[13] as i64;
    let ccs = features[14] as i64;
    let age_steps = if features[15] < 0 {{ 0i64 }} else {{ features[15] as i64 }};
    let link_count = if features[16] < 0 {{ 0i64 }} else {{ features[16] as i64 }};
    let is_distilled = features[17];

    let agree_bonus = if dense > 500 && bm25 > 500 {{ {}i64 }} else {{ 0i64 }};
    let weighted = (base_fusion * 830 + tag_strength * 105 + ccs * 65) / 1000;
    let recency_penalty = (age_steps / 300).min(35);
    let hub_bonus = (link_count * 6).min(30);
    let distill_bonus = if is_distilled != 0 {{ 18 }} else {{ 0 }};

    let score = weighted + agree_bonus + hub_bonus + distill_bonus - recency_penalty;
    score.clamp(0, 1500) as i32
}}"#,
                30 + ((gen_idx as i64) * 5).min(25)
            ),
            // Candidate B: strong dense/BM25 fusion + low-CCS penalty so high-sovereignty episodes win
            r#"pub fn score_episode(features: &[i32]) -> i32 {
    if features.len() < 18 {
        return 0;
    }
    let dense = if features[8] < 0 { 0i64 } else { features[8] as i64 };
    let bm25 = if features[9] < 0 { 0i64 } else { features[9] as i64 };
    let base_fusion = features[12] as i64;
    let tag_strength = features[13] as i64;
    let ccs = features[14] as i64;
    let age_steps = if features[15] < 0 { 0i64 } else { features[15] as i64 };
    let link_count = if features[16] < 0 { 0i64 } else { features[16] as i64 };
    let is_distilled = features[17];

    let dual_peak = if dense > 600 && bm25 > 600 { (dense.min(bm25) - 600) / 8 } else { 0 };
    let weighted = (base_fusion * 850 + tag_strength * 90 + ccs * 60) / 1000;
    let low_ccs_pen = if ccs < 400 { 25i64 } else { 0i64 };
    let recency_penalty = (age_steps / 400).min(25);
    let hub_bonus = (link_count * 5).min(25);
    let distill_bonus = if is_distilled != 0 { 15 } else { 0 };

    let score = weighted + dual_peak + hub_bonus + distill_bonus - recency_penalty - low_ccs_pen;
    score.clamp(0, 1500) as i32
}"#
            .to_string(),
        ],
        PulleyToolSlot::BeamReranker => vec![
            // Candidate A: stronger Falsifier dominance + clean-warnings & haec_std reuse bonus
            format!(
                r#"pub fn rank_candidate(features: &[i32]) -> i32 {{
    if features.len() < 8 {{
        return -100_000;
    }}
    let syntax_ok = features[0] != 0;
    let compile_ok = features[1] != 0;
    let warnings_clean = features[2] != 0;
    let pass_milli = features[3].clamp(0, 1000) as i64;
    let falsifier_milli = features[4].clamp(0, 1000) as i64;
    let token_len = if features[5] < 0 {{ 0i64 }} else {{ features[5] as i64 }};
    let mean_logprob_milli = features[6].clamp(-10_000, 0) as i64;
    let haec_std_used = features[7] != 0;

    if !syntax_ok {{
        return (-60_000 + mean_logprob_milli / 2) as i32;
    }}
    let mut score: i64 = 0;
    if compile_ok {{
        score += 22_000;
    }}
    if compile_ok && warnings_clean {{
        score += {};
    }}
    score += pass_milli * 28;
    score += falsifier_milli * 55;
    if pass_milli == 1000 && falsifier_milli == 1000 {{
        score += 12_000;
    }}
    if compile_ok && haec_std_used {{
        score += {};
    }}
    score -= (token_len * 2).min(3_500);
    score += mean_logprob_milli / 4;
    score.clamp((i32::MIN as i64) + 1, i32::MAX as i64) as i32
}}"#,
                4_000 + ((gen_idx as i64) * 200).min(1_500),
                2_200 + ((gen_idx as i64) * 150).min(1_200)
            ),
            // Candidate B: harmonic minimum of visible & hidden Falsifier pass rate to crush overfitters
            r#"pub fn rank_candidate(features: &[i32]) -> i32 {
    if features.len() < 8 {
        return -100_000;
    }
    let syntax_ok = features[0] != 0;
    let compile_ok = features[1] != 0;
    let warnings_clean = features[2] != 0;
    let pass_milli = features[3].clamp(0, 1000) as i64;
    let falsifier_milli = features[4].clamp(0, 1000) as i64;
    let token_len = if features[5] < 0 { 0i64 } else { features[5] as i64 };
    let mean_logprob_milli = features[6].clamp(-10_000, 0) as i64;
    let haec_std_used = features[7] != 0;

    if !syntax_ok {
        return (-65_000 + mean_logprob_milli / 3) as i32;
    }
    let min_pass = if pass_milli < falsifier_milli { pass_milli } else { falsifier_milli };
    let mut score: i64 = if compile_ok { 25_000 } else { 0 };
    if compile_ok && warnings_clean {
        score += 4_500;
    }
    score += min_pass * 60 + falsifier_milli * 30 + pass_milli * 10;
    if compile_ok && haec_std_used && min_pass >= 900 {
        score += 2_800;
    }
    score -= (token_len * 3 / 2).min(3_000);
    score += mean_logprob_milli / 5;
    score.clamp((i32::MIN as i64) + 1, i32::MAX as i64) as i32
}"#
            .to_string(),
        ],
        PulleyToolSlot::LoopExitPolicy => vec![
            // Candidate A: confident fast exit on easy tokens while granting deeper loops on high entropy/KL
            format!(
                r#"pub fn should_continue_pass(pass_k: i32, kl_milli: i32, entropy_milli: i32, budget: i32) -> i32 {{
    if budget <= 0 || pass_k >= budget {{
        return 0;
    }}
    if pass_k < 2 {{
        return 1;
    }}
    if kl_milli <= 0 && entropy_milli <= 280 {{
        return 0;
    }}
    if kl_milli <= 2 && entropy_milli <= {} {{
        return 0;
    }}
    if kl_milli >= 4 || entropy_milli >= 460 {{
        1
    }} else {{
        0
    }}
}}"#,
                300 + ((gen_idx as i32) * 15).min(90)
            ),
            // Candidate B: pass-depth-aware diminishing threshold
            r#"pub fn should_continue_pass(pass_k: i32, kl_milli: i32, entropy_milli: i32, budget: i32) -> i32 {
    if budget <= 0 || pass_k >= budget {
        return 0;
    }
    if pass_k < 2 {
        return 1;
    }
    let kl_thresh = if pass_k <= 3 { 3 } else { 8 };
    let ent_thresh = if pass_k <= 3 { 420 } else { 650 };
    if kl_milli >= kl_thresh || entropy_milli >= ent_thresh {
        1
    } else {
        0
    }
}"#
            .to_string(),
        ],
        PulleyToolSlot::ReplayPriority => vec![
            // Candidate A: stronger KS-1 retention-risk spacing + balanced Rust/English/safety protection
            format!(
                r#"pub fn priority_score(
    surprise_milli: i32,
    age_steps: i32,
    retention_risk_milli: i32,
    domain_tag: i32,
) -> i32 {{
    let surprise = surprise_milli.clamp(0, 5_000) as i64;
    let age = age_steps.clamp(0, 1_000_000) as i64;
    let risk = retention_risk_milli.clamp(0, 5_000) as i64;

    let mut priority = (risk * {} + surprise * 950) / 1_000;
    let spacing = if risk > 150 {{
        (age / 35).min(500)
    }} else {{
        (age / 200).min(140)
    }};
    priority += spacing;

    let domain_bonus = if domain_tag == 3 {{
        190
    }} else if domain_tag == 2 {{
        165
    }} else if domain_tag == 1 {{
        110
    }} else {{
        95
    }};
    priority += domain_bonus;
    priority.clamp(0, 100_000) as i32
}}"#,
                1_500 + ((gen_idx as i64) * 40).min(240)
            ),
            // Candidate B: synergistic surprise * risk interaction term with safe scaling
            r#"pub fn priority_score(
    surprise_milli: i32,
    age_steps: i32,
    retention_risk_milli: i32,
    domain_tag: i32,
) -> i32 {
    let surprise = surprise_milli.clamp(0, 5_000) as i64;
    let age = age_steps.clamp(0, 1_000_000) as i64;
    let risk = retention_risk_milli.clamp(0, 5_000) as i64;

    let base = (risk * 1_550 + surprise * 900) / 1_000;
    let synergy = ((risk * surprise) / 5_000).min(800);
    let spacing = (age / 40).min(450);
    let domain_bonus = if domain_tag == 3 {
        180
    } else if domain_tag == 2 {
        170
    } else {
        120
    };
    (base + synergy + spacing + domain_bonus).clamp(0, 100_000) as i32
}"#
            .to_string(),
        ],
    }
}
