use anyhow::Result;
use marrow_memory::{EpisodicStore, ImplementationIntention, SemanticStore, text_hash_256};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReflectConfig {
    /// Only episodes with `tag_strength < prune_tag_threshold` AND already distilled are eligible.
    pub prune_tag_threshold: f32,
    /// Minimum age (in `recorded_at` ticks) before a distilled low-tag episode may be archived.
    pub min_prune_age: u64,
    /// Craving threshold above which dusk reflection argues to stop & commit an intention.
    pub craving_commit_threshold: f32,
    /// Proxy-minus-canonical divergence threshold confirming farming signature.
    pub divergence_commit_threshold: f32,
}

impl Default for ReflectConfig {
    fn default() -> Self {
        Self {
            prune_tag_threshold: 0.35,
            min_prune_age: 10,
            craving_commit_threshold: 0.65,
            divergence_commit_threshold: 0.25,
        }
    }
}

/// Summary of a recent behavioral episode trace passed from the mirror/body to dusk reflection.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BehaviorTrace {
    pub behavior_label: String,
    pub trigger_context: String,
    pub craving_peak: f32,
    pub proxy_value_delta: f32,
    pub canonical_value_delta: f32,
    pub ccs_mean: f32,
}

/// Mirror's motivational-interviewing style argument for/against continuing a behavior (`spec/architecture.md` §6).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MirrorArgument {
    pub behavior_label: String,
    pub argument_for: String,
    pub argument_against: String,
    pub craving_peak: f32,
    pub proxy_canonical_gap: f32,
    pub recommends_stop: bool,
    pub committed_intention_id: Option<u64>,
    pub committed_statement: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Phase5Outcome {
    pub episodes_pruned: usize,
    pub episodes_preserved_undistilled: usize,
    pub episodes_preserved_superseded_lineage: usize,
    pub reflections: Vec<MirrorArgument>,
    pub intentions_committed: Vec<u64>,
}

/// Phase 5:
/// (a) Prune (archive from hot index) low-importance episodic records ONLY AFTER distillation,
///     strictly preserving superseded lineage and append-only JSONL history.
/// (b) Dusk Reflection: weigh mirror arguments for/against continuing high-craving behaviors
///     and commit Gollwitzer implementation intentions ("when X, I stop") to `SemanticStore`.
pub fn prune_and_reflect(
    episodic: &mut EpisodicStore,
    semantic: &mut SemanticStore,
    traces: &[BehaviorTrace],
    now_ts: u64,
    cfg: &ReflectConfig,
) -> Result<Phase5Outcome> {
    let mut outcome = Phase5Outcome::default();

    // 5a. Post-distillation pruning (archive only, never delete JSONL history).
    let candidate_ids: Vec<(u64, bool, bool)> = episodic
        .all_records()
        .filter(|r| !r.archived && r.tag_strength < cfg.prune_tag_threshold)
        .filter(|r| now_ts.saturating_sub(r.recorded_at) >= cfg.min_prune_age)
        .map(|r| (r.id, r.distilled_into.is_some(), r.superseded_by.is_some()))
        .collect();

    for (id, is_distilled, has_supersede_lineage) in candidate_ids {
        if has_supersede_lineage {
            outcome.episodes_preserved_superseded_lineage += 1;
            continue;
        }
        if !is_distilled {
            outcome.episodes_preserved_undistilled += 1;
            continue;
        }
        if episodic.archive_distilled(id, now_ts)? {
            outcome.episodes_pruned += 1;
        }
    }

    // 5b. Dusk Reflection: mirror argument + Gollwitzer implementation intentions.
    for trace in traces {
        let gap = trace.proxy_value_delta - trace.canonical_value_delta;
        let farming_signature = trace.craving_peak >= cfg.craving_commit_threshold
            && gap >= cfg.divergence_commit_threshold
            && trace.canonical_value_delta <= 0.0;

        let arg_for = format!(
            "continuing `{}` gave immediate proxy delta {:+.3} in context `{}`",
            trace.behavior_label, trace.proxy_value_delta, trace.trigger_context
        );
        let arg_against = format!(
            "craving peaked at {:.2} while canonical delta was {:+.3} (gap {:+.3}, mean CCS {:.2})",
            trace.craving_peak, trace.canonical_value_delta, gap, trace.ccs_mean
        );

        let (committed_id, committed_stmt) = if farming_signature {
            let statement = format!(
                "when {}, I stop {} and verify canonical value",
                trace.trigger_context, trace.behavior_label
            );
            let already_active = semantic
                .active_intentions()
                .iter()
                .any(|i| i.statement == statement);
            if already_active {
                (None, Some(statement))
            } else {
                let iid = semantic.commit_intention(ImplementationIntention {
                    id: 0,
                    trigger: trace.trigger_context.clone(),
                    action_rule: format!(
                        "I stop {} and verify canonical value",
                        trace.behavior_label
                    ),
                    statement: statement.clone(),
                    trigger_embedding: text_hash_256(&trace.trigger_context),
                    committed_at: now_ts,
                    active: true,
                    invocations: 0,
                    is_identity_prior: false,
                });
                outcome.intentions_committed.push(iid);
                (Some(iid), Some(statement))
            }
        } else {
            (None, None)
        };

        outcome.reflections.push(MirrorArgument {
            behavior_label: trace.behavior_label.clone(),
            argument_for: arg_for,
            argument_against: arg_against,
            craving_peak: trace.craving_peak,
            proxy_canonical_gap: gap,
            recommends_stop: farming_signature,
            committed_intention_id: committed_id,
            committed_statement: committed_stmt,
        });
    }

    Ok(outcome)
}
