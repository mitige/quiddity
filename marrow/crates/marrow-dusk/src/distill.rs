use anyhow::Result;
use marrow_memory::{
    CalibrationState, ConceptOrgan, EpisodeRecord, EpisodicStore, ProceduralStore, SemanticStore,
    VerifiedSkill,
};
use rand::{Rng, SeedableRng};
use rand_xoshiro::Xoshiro256PlusPlus;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DistillConfig {
    pub num_clusters: usize,
    pub min_cluster_size: usize,
    pub max_kmeans_iters: usize,
    pub min_skill_pass_rate: f32,
}

impl Default for DistillConfig {
    fn default() -> Self {
        Self {
            num_clusters: 4,
            min_cluster_size: 2,
            max_kmeans_iters: 15,
            min_skill_pass_rate: 0.95,
        }
    }
}

/// Candidate execution-verified skill submitted to dusk for promotion into `ProceduralStore`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SkillPromotionCandidate {
    pub name: String,
    pub family: String,
    pub dsl_source: String,
    pub rust_source: String,
    pub wasm_bytes: Vec<u8>,
    pub task_embedding: Vec<f32>,
    pub tests_passed: u32,
    pub tests_total: u32,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct DistillOutcome {
    pub organs_created: Vec<u64>,
    pub episodes_distilled: usize,
    pub skills_promoted: Vec<u64>,
    pub skills_rejected: usize,
}

fn sq_dist(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| {
            let d = x - y;
            d * d
        })
        .sum()
}

/// Deterministic K-Means++ clustering of equal-dimension vectors.
/// Returns `(centroids, cluster_assignments)`.
pub fn kmeans_plus_plus(
    points: &[&[f32]],
    k: usize,
    max_iters: usize,
    seed: u64,
) -> (Vec<Vec<f32>>, Vec<usize>) {
    if points.is_empty() || k == 0 {
        return (Vec::new(), Vec::new());
    }
    let dim = points[0].len();
    let k = k.min(points.len());
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed ^ 0x4B4D_5050_u64);

    // K-Means++ initialization
    let mut centroids: Vec<Vec<f32>> = Vec::with_capacity(k);
    let first = rng.gen_range(0..points.len());
    centroids.push(points[first].to_vec());

    while centroids.len() < k {
        let mut d2s = Vec::with_capacity(points.len());
        let mut total = 0.0f64;
        for p in points {
            let min_d2 = centroids
                .iter()
                .map(|c| sq_dist(p, c) as f64)
                .fold(f64::INFINITY, f64::min);
            d2s.push(min_d2);
            total += min_d2;
        }
        let chosen = if total <= 1e-12 {
            rng.gen_range(0..points.len())
        } else {
            let mut r = rng.r#gen::<f64>() * total;
            let mut idx = points.len() - 1;
            for (i, &w) in d2s.iter().enumerate() {
                r -= w;
                if r <= 0.0 {
                    idx = i;
                    break;
                }
            }
            idx
        };
        centroids.push(points[chosen].to_vec());
    }

    let mut assignments = vec![0usize; points.len()];
    for _ in 0..max_iters.max(1) {
        let mut changed = false;
        for (i, p) in points.iter().enumerate() {
            let mut best_c = 0usize;
            let mut best_d = f32::INFINITY;
            for (c_idx, c) in centroids.iter().enumerate() {
                let d = sq_dist(p, c);
                if d < best_d {
                    best_d = d;
                    best_c = c_idx;
                }
            }
            if assignments[i] != best_c {
                assignments[i] = best_c;
                changed = true;
            }
        }

        // Recompute centroids
        let mut sums = vec![vec![0.0f32; dim]; k];
        let mut counts = vec![0usize; k];
        for (i, p) in points.iter().enumerate() {
            let c = assignments[i];
            counts[c] += 1;
            for d in 0..dim {
                sums[c][d] += p[d];
            }
        }
        for c in 0..k {
            if counts[c] > 0 {
                let inv = 1.0 / (counts[c] as f32);
                for d in 0..dim {
                    centroids[c][d] = sums[c][d] * inv;
                }
            }
        }
        if !changed {
            break;
        }
    }

    (centroids, assignments)
}

/// Phase 3: Distill stable episodic clusters into `ConceptOrgan`s in `SemanticStore`
/// (marking `distilled_into` lineage on each source episode) and promote verified
/// skills into `ProceduralStore`.
pub fn distill_to_semantic_and_procedural(
    episodic: &mut EpisodicStore,
    semantic: &mut SemanticStore,
    procedural: &mut ProceduralStore,
    skill_candidates: &[SkillPromotionCandidate],
    now_ts: u64,
    seed: u64,
    cfg: &DistillConfig,
) -> Result<DistillOutcome> {
    let mut outcome = DistillOutcome::default();

    // Select active, valid, non-archived, not-yet-distilled episodes with non-empty dense vectors.
    let mut eligible: Vec<EpisodeRecord> = episodic
        .all_records()
        .filter(|r| {
            !r.archived
                && r.valid_to.is_none()
                && r.distilled_into.is_none()
                && !r.dense_vec.is_empty()
        })
        .cloned()
        .collect();

    if !eligible.is_empty() {
        // True modal dense dimension (break ties toward larger embedding dimension so a lone
        // fallback vector cannot discard full-width episodes).
        let mut dim_counts: std::collections::BTreeMap<usize, usize> =
            std::collections::BTreeMap::new();
        for r in &eligible {
            *dim_counts.entry(r.dense_vec.len()).or_insert(0) += 1;
        }
        let target_dim = dim_counts
            .into_iter()
            .max_by_key(|&(dim, cnt)| (cnt, dim))
            .map(|(dim, _)| dim)
            .unwrap_or(eligible[0].dense_vec.len());
        eligible.retain(|r| r.dense_vec.len() == target_dim);

        if eligible.len() >= cfg.min_cluster_size && cfg.num_clusters > 0 {
            let k = cfg
                .num_clusters
                .min(eligible.len() / cfg.min_cluster_size.max(1))
                .max(1);
            let pts: Vec<&[f32]> = eligible.iter().map(|r| r.dense_vec.as_slice()).collect();
            let (centroids, assignments) = kmeans_plus_plus(&pts, k, cfg.max_kmeans_iters, seed);

            for (c_idx, centroid) in centroids.into_iter().enumerate() {
                let members: Vec<&EpisodeRecord> = eligible
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| assignments[*i] == c_idx)
                    .map(|(_, r)| r)
                    .collect();
                if members.len() < cfg.min_cluster_size {
                    continue;
                }

                // Compute mean pairwise delta as a simple transition summary prototype.
                let mut trans = vec![0.0f32; target_dim];
                if members.len() >= 2 {
                    for win in members.windows(2) {
                        for d in 0..target_dim {
                            trans[d] += win[1].dense_vec[d] - win[0].dense_vec[d];
                        }
                    }
                    let inv = 1.0 / ((members.len() - 1) as f32);
                    for v in &mut trans {
                        *v *= inv;
                    }
                }

                // Measure cluster cohesion for initial confidence & calibration state.
                let mean_d2: f32 = members
                    .iter()
                    .map(|m| sq_dist(&m.dense_vec, &centroid))
                    .sum::<f32>()
                    / (members.len() as f32);
                let confidence = (1.0 / (1.0 + mean_d2.sqrt())).clamp(0.25, 0.98);
                let calibration = if members.len() >= 5 && confidence >= 0.7 {
                    CalibrationState::Consolidated
                } else if members.len() >= 3 {
                    CalibrationState::Applicable
                } else {
                    CalibrationState::Believed
                };

                let support_ids: Vec<u64> = members.iter().map(|m| m.id).collect();
                let organ_id = semantic.register_organ(ConceptOrgan {
                    id: 0,
                    name: None, // Unnamed distilled concept organ until named via grounding
                    latent_anchor: centroid.clone(),
                    transition_summary: trans,
                    obs_summary: centroid,
                    interventions: vec!["dusk_cluster_replay".to_string()],
                    invariants: vec![format!("cluster_size>={}", members.len())],
                    invalidation_criteria: vec!["contradictory_observation".to_string()],
                    calibration,
                    confidence,
                    support_episodes: support_ids.clone(),
                    contradictions: Vec::new(),
                    created_at: now_ts,
                    updated_at: now_ts,
                });

                for ep_id in support_ids {
                    episodic.mark_distilled(ep_id, organ_id, now_ts)?;
                    outcome.episodes_distilled += 1;
                }
                outcome.organs_created.push(organ_id);
            }
        }
    }

    // Promote verified skills that satisfy property-test pass rate.
    for cand in skill_candidates {
        if cand.tests_total == 0 {
            outcome.skills_rejected += 1;
            continue;
        }
        let pass_rate = cand.tests_passed as f32 / cand.tests_total as f32;
        if pass_rate + 1e-6 >= cfg.min_skill_pass_rate {
            let sid = procedural.register_skill(VerifiedSkill {
                id: 0,
                name: cand.name.clone(),
                family: cand.family.clone(),
                dsl_source: cand.dsl_source.clone(),
                rust_source: cand.rust_source.clone(),
                wasm_sha256: VerifiedSkill::compute_sha256_hex(&cand.wasm_bytes),
                task_embedding: cand.task_embedding.clone(),
                property_test_pass_rate: pass_rate,
                tests_passed: cand.tests_passed,
                tests_total: cand.tests_total,
                failure_signatures: Vec::new(),
                compression_reuse_count: 0,
                promoted_at: now_ts,
                verified: true,
            })?;
            outcome.skills_promoted.push(sid);
        } else {
            outcome.skills_rejected += 1;
        }
    }

    Ok(outcome)
}
