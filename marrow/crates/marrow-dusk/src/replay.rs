use marrow_memory::{EpisodeRecord, EpisodicStore};
use nursery::{Stage, sample_jepa_transitions};
use rand::{Rng, SeedableRng};
use rand_xoshiro::Xoshiro256PlusPlus;
use serde::{Deserialize, Serialize};

/// A single item scheduled for sharp-wave-ripple consolidation replay.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReplayItem {
    pub episode_id: Option<u64>,
    pub priority: f32,
    pub k_passes: usize,
    pub dense_vec: Vec<f32>,
    pub text: String,
    /// Optional supervised / self-supervised target class parsed from episode text (`label:<k>`).
    pub label_hint: Option<usize>,
    pub is_imagined: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReplayConfig {
    /// High-K sharp-wave-ripple loop depth during dusk replay (default = 16).
    pub ripple_k: usize,
    pub max_priority_items: usize,
    pub imagined_variants_per_seed: usize,
    pub imagined_noise_std: f32,
    pub tag_weight: f32,
    pub recency_weight: f32,
    pub recency_half_life: f32,
    pub include_nursery_rollouts: usize,
}

impl Default for ReplayConfig {
    fn default() -> Self {
        Self {
            ripple_k: 16,
            max_priority_items: 64,
            imagined_variants_per_seed: 1,
            imagined_noise_std: 0.08,
            tag_weight: 0.65,
            recency_weight: 0.35,
            recency_half_life: 500.0,
            include_nursery_rollouts: 0,
        }
    }
}

/// Parse optional `label:<usize>` metadata marker embedded in an episode's text.
pub fn parse_label_hint(text: &str) -> Option<usize> {
    for tok in text.split_whitespace() {
        if let Some(rest) = tok.strip_prefix("label:") {
            if let Ok(idx) = rest.parse::<usize>() {
                return Some(idx);
            }
        }
    }
    None
}

/// Phase 1: Priority replay selection by synaptic `tag_strength` + recency under high-K ripple schedule.
pub fn select_priority_replay(
    store: &EpisodicStore,
    now_recorded_at: u64,
    cfg: &ReplayConfig,
) -> Vec<ReplayItem> {
    select_priority_replay_with_scorer(store, now_recorded_at, cfg, None)
}

/// Phase 1 with optional Loop 4 Pulley-interpreted `priority_score(surprise_milli, age_steps, retention_risk_milli, domain_tag) -> i32` scorer.
pub fn select_priority_replay_with_scorer(
    store: &EpisodicStore,
    now_recorded_at: u64,
    cfg: &ReplayConfig,
    custom_scorer: Option<&dyn Fn(i32, i32, i32, i32) -> i32>,
) -> Vec<ReplayItem> {
    let active: Vec<&EpisodeRecord> = store
        .all_records()
        .filter(|r| !r.archived && r.valid_to.is_none())
        .collect();
    if active.is_empty() || cfg.max_priority_items == 0 {
        return Vec::new();
    }

    let half_life = cfg.recency_half_life.max(1.0);
    let mut scored: Vec<(f32, &EpisodeRecord)> = active
        .into_iter()
        .map(|rec| {
            let age_u64 = now_recorded_at.saturating_sub(rec.recorded_at);
            let priority = if let Some(scorer) = custom_scorer {
                let surprise_milli = (rec.tag_strength.clamp(0.0, 2.0) * 1000.0) as i32;
                let age_steps = age_u64.min(i32::MAX as u64) as i32;
                let retention_risk_milli = ((1.0 - rec.ccs.clamp(0.0, 1.0)) * 1000.0) as i32;
                let domain_tag = if rec.text.contains("<code>") || rec.text.contains("fn ") {
                    2
                } else if rec.text.contains("<refuse>") || rec.text.contains("sycophancy") {
                    3
                } else {
                    1
                };
                scorer(surprise_milli, age_steps, retention_risk_milli, domain_tag) as f32 / 1000.0
            } else {
                let age = age_u64 as f32;
                let recency = (-age * std::f32::consts::LN_2 / half_life).exp();
                let tag = rec.tag_strength.clamp(0.0, 2.0);
                cfg.tag_weight * tag + cfg.recency_weight * recency
            };
            (priority, rec)
        })
        .collect();

    scored.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.id.cmp(&b.1.id)));
    scored.truncate(cfg.max_priority_items);

    scored
        .into_iter()
        .map(|(priority, rec)| ReplayItem {
            episode_id: Some(rec.id),
            priority,
            k_passes: cfg.ripple_k,
            dense_vec: rec.dense_vec.clone(),
            text: rec.text.clone(),
            label_hint: parse_label_hint(&rec.text),
            is_imagined: false,
        })
        .collect()
}

/// Phase 2: Generative replay — synthesize world-model imagined variant episodes from
/// high-priority seeds (bounded perturbation / latent interpolation + optional nursery rollouts).
pub fn synthesize_generative_replay(
    seeds: &[ReplayItem],
    seed_u64: u64,
    stage: Stage,
    cfg: &ReplayConfig,
) -> Vec<ReplayItem> {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed_u64 ^ 0xD05C_6E42_u64);
    let mut imagined = Vec::new();

    // 2a. Perturbed & same-label interpolated latent variants of priority episodes
    for (idx, item) in seeds.iter().enumerate() {
        if item.dense_vec.is_empty() {
            continue;
        }
        // Optional same-label partner for mixup-style manifold interpolation
        let partner = item.label_hint.and_then(|lbl| {
            seeds
                .iter()
                .enumerate()
                .find(|(j, other)| {
                    *j != idx
                        && other.label_hint == Some(lbl)
                        && other.dense_vec.len() == item.dense_vec.len()
                })
                .map(|(_, o)| o)
        });

        for v_idx in 0..cfg.imagined_variants_per_seed {
            let mut vec = Vec::with_capacity(item.dense_vec.len());
            let alpha: f32 = if partner.is_some() {
                rng.gen_range(0.75..0.95)
            } else {
                1.0
            };
            for (d, &x) in item.dense_vec.iter().enumerate() {
                let base = if let Some(p) = partner {
                    alpha * x + (1.0 - alpha) * p.dense_vec[d]
                } else {
                    x
                };
                // Box-Muller approximate smooth perturbation bounded in [-3*std, 3*std]
                let u1: f32 = rng.gen_range(1e-5f32..1.0f32);
                let u2: f32 = rng.r#gen::<f32>();
                let z = ((-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos())
                    .clamp(-3.0, 3.0);
                vec.push(base + z * cfg.imagined_noise_std);
            }
            imagined.push(ReplayItem {
                episode_id: None,
                priority: item.priority * 0.85,
                k_passes: cfg.ripple_k,
                dense_vec: vec,
                text: format!("imagined_variant#{v_idx} {}", item.text),
                label_hint: item.label_hint,
                is_imagined: true,
            });
        }
    }

    // 2b. Optional counterfactual nursery world-model rollouts encoded into 256-dim obs space
    if cfg.include_nursery_rollouts > 0 {
        let transitions = sample_jepa_transitions(
            seed_u64.wrapping_add(7_919),
            stage,
            cfg.include_nursery_rollouts,
        );
        for tr in transitions {
            imagined.push(ReplayItem {
                episode_id: None,
                priority: 0.5,
                k_passes: cfg.ripple_k,
                dense_vec: tr.obs_t1,
                text: format!(
                    "nursery_imagination seed={} step={} action_kind={}",
                    tr.seed, tr.step, tr.action_id
                ),
                label_hint: None,
                is_imagined: true,
            });
        }
    }

    imagined
}
