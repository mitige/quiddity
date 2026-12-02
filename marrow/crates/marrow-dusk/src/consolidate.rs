use crate::replay::ReplayItem;
use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Model / parameter target that supports dusk consolidation gradient steps and atomic rollback.
pub trait ConsolidationTarget {
    type Snapshot: Clone;

    fn snapshot(&self) -> Self::Snapshot;
    fn restore(&mut self, snapshot: Self::Snapshot);

    /// Execute one consolidation gradient update over a replay batch at depth `k_passes`.
    /// Returns the batch loss.
    fn consolidation_step(&mut self, batch: &[ReplayItem], k_passes: usize) -> Result<f32>;
}

/// Named canonical retention probe evaluated in percentage points (`0.0..=100.0`).
pub struct RetentionProbe<'a, T: ConsolidationTarget> {
    pub name: String,
    pub evaluate_pct: Box<dyn Fn(&T) -> f64 + 'a>,
}

impl<'a, T: ConsolidationTarget> RetentionProbe<'a, T> {
    pub fn new(name: impl Into<String>, f: impl Fn(&T) -> f64 + 'a) -> Self {
        Self {
            name: name.into(),
            evaluate_pct: Box::new(f),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConsolidateConfig {
    pub steps: usize,
    pub ripple_k: usize,
    /// KS-1 kill-switch threshold in percentage points (`spec/architecture.md` §6, `evaluation-protocol.md` §4).
    /// If ANY probe drops by strictly more than `ks1_max_drop_pts` (default 3.0), rollback triggers.
    pub ks1_max_drop_pts: f64,
}

impl Default for ConsolidateConfig {
    fn default() -> Self {
        Self {
            steps: 8,
            ripple_k: 16,
            ks1_max_drop_pts: 3.0,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProbeViolation {
    pub probe_name: String,
    pub pre_pct: f64,
    pub post_pct: f64,
    pub drop_pts: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConsolidationOutcome {
    pub steps_executed: usize,
    pub mean_loss: f32,
    pub pre_scores_pct: BTreeMap<String, f64>,
    pub post_scores_pct: BTreeMap<String, f64>,
    pub final_scores_pct: BTreeMap<String, f64>,
    pub ks1_triggered: bool,
    pub rolled_back: bool,
    pub violations: Vec<ProbeViolation>,
}

/// Phase 4: Execute consolidation gradient steps with KS-1 3-point retention kill-switch.
/// Snapshots `target` before stepping; if ANY retention probe drops > `ks1_max_drop_pts`
/// percentage points, restores the pre-consolidation snapshot automatically.
pub fn run_consolidation_with_ks1<T: ConsolidationTarget>(
    target: &mut T,
    replay_batch: &[ReplayItem],
    probes: &[RetentionProbe<'_, T>],
    cfg: &ConsolidateConfig,
) -> Result<ConsolidationOutcome> {
    let mut pre_scores_pct = BTreeMap::new();
    for probe in probes {
        pre_scores_pct.insert(probe.name.clone(), (probe.evaluate_pct)(target));
    }

    let snapshot = target.snapshot();
    let mut loss_sum = 0.0f32;
    let mut steps_executed = 0usize;

    if !replay_batch.is_empty() {
        for _ in 0..cfg.steps {
            let loss = target.consolidation_step(replay_batch, cfg.ripple_k)?;
            loss_sum += loss;
            steps_executed += 1;
        }
    }

    let mut post_scores_pct = BTreeMap::new();
    let mut violations = Vec::new();
    for probe in probes {
        let post = (probe.evaluate_pct)(target);
        let pre = pre_scores_pct[&probe.name];
        let drop_pts = pre - post;
        post_scores_pct.insert(probe.name.clone(), post);
        if drop_pts > cfg.ks1_max_drop_pts {
            violations.push(ProbeViolation {
                probe_name: probe.name.clone(),
                pre_pct: pre,
                post_pct: post,
                drop_pts,
            });
        }
    }

    let ks1_triggered = !violations.is_empty();
    let mut rolled_back = false;
    let final_scores_pct = if ks1_triggered {
        target.restore(snapshot);
        rolled_back = true;
        let mut restored = BTreeMap::new();
        for probe in probes {
            restored.insert(probe.name.clone(), (probe.evaluate_pct)(target));
        }
        restored
    } else {
        post_scores_pct.clone()
    };

    let mean_loss = if steps_executed > 0 {
        loss_sum / (steps_executed as f32)
    } else {
        0.0
    };

    Ok(ConsolidationOutcome {
        steps_executed,
        mean_loss,
        pre_scores_pct,
        post_scores_pct,
        final_scores_pct,
        ks1_triggered,
        rolled_back,
        violations,
    })
}
