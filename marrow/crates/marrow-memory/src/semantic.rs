use crate::episodic::{cosine_similarity, l2_norm};
use anyhow::{Result, bail};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::Path;

/// Epistemic calibration state per FACE CSRE (`spec/architecture.md` §3).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum CalibrationState {
    NonConceptualized,
    Believed,
    Applicable,
    Explicable,
    Consolidated,
    Invalidated,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ContradictionRecord {
    pub episode_id: u64,
    pub reason: String,
    pub timestamp: u64,
}

/// Typed concept-operator stored in the Semantic Organ Registry.
/// Unnamed concepts (`name: None`, i.e., "I have no word for that") are first-class citizens.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ConceptOrgan {
    pub id: u64,
    pub name: Option<String>,
    pub latent_anchor: Vec<f32>,
    pub transition_summary: Vec<f32>,
    pub obs_summary: Vec<f32>,
    pub interventions: Vec<String>,
    pub invariants: Vec<String>,
    pub invalidation_criteria: Vec<String>,
    pub calibration: CalibrationState,
    pub confidence: f32,
    pub support_episodes: Vec<u64>,
    pub contradictions: Vec<ContradictionRecord>,
    pub created_at: u64,
    pub updated_at: u64,
}

impl ConceptOrgan {
    pub fn is_valid(&self) -> bool {
        self.calibration != CalibrationState::Invalidated
    }

    pub fn is_unnamed(&self) -> bool {
        self.name.is_none()
    }
}

/// Gollwitzer implementation intention committed after veto / dusk reflection
/// (e.g., "when craving rises while proxy diverges, I stop and check canonical value").
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ImplementationIntention {
    pub id: u64,
    pub trigger: String,
    pub action_rule: String,
    pub statement: String,
    pub trigger_embedding: Vec<f32>,
    pub committed_at: u64,
    pub active: bool,
    pub invocations: u64,
    /// Marks the fixed, non-learned signed identity prior ("regress stopper", §4.5).
    pub is_identity_prior: bool,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SemanticStore {
    organs: BTreeMap<u64, ConceptOrgan>,
    intentions: BTreeMap<u64, ImplementationIntention>,
    next_organ_id: u64,
    next_intention_id: u64,
    /// Contradiction count required before hard invalidation (default = 1 for strict falsification).
    pub contradiction_invalidation_threshold: usize,
}

impl SemanticStore {
    pub fn new() -> Self {
        Self {
            organs: BTreeMap::new(),
            intentions: BTreeMap::new(),
            next_organ_id: 1,
            next_intention_id: 1,
            contradiction_invalidation_threshold: 1,
        }
    }

    pub fn register_organ(&mut self, mut organ: ConceptOrgan) -> u64 {
        let id = self.next_organ_id;
        self.next_organ_id += 1;
        organ.id = id;
        self.organs.insert(id, organ);
        id
    }

    pub fn get(&self, id: u64) -> Option<&ConceptOrgan> {
        self.organs.get(&id)
    }

    pub fn get_mut(&mut self, id: u64) -> Option<&mut ConceptOrgan> {
        self.organs.get_mut(&id)
    }

    pub fn len(&self) -> usize {
        self.organs.len()
    }

    pub fn is_empty(&self) -> bool {
        self.organs.is_empty()
    }

    pub fn all_organs(&self) -> impl Iterator<Item = &ConceptOrgan> {
        self.organs.values()
    }

    pub fn find_by_name(&self, name: &str) -> Vec<&ConceptOrgan> {
        self.organs
            .values()
            .filter(|o| o.name.as_deref() == Some(name) && o.is_valid())
            .collect()
    }

    pub fn unnamed_organs(&self) -> Vec<&ConceptOrgan> {
        self.organs
            .values()
            .filter(|o| o.is_unnamed() && o.is_valid())
            .collect()
    }

    /// Query nearest valid (non-invalidated) concept organs by cosine similarity to `latent_anchor`.
    pub fn nearest_by_latent(&self, query_vec: &[f32], top_k: usize) -> Vec<(u64, f32)> {
        if query_vec.is_empty() || l2_norm(query_vec) <= 1e-12 || top_k == 0 {
            return Vec::new();
        }
        let mut scored: Vec<(u64, f32)> = self
            .organs
            .values()
            .filter(|o| {
                o.is_valid()
                    && o.latent_anchor.len() == query_vec.len()
                    && l2_norm(&o.latent_anchor) > 1e-12
            })
            .map(|o| (o.id, cosine_similarity(query_vec, &o.latent_anchor)))
            .collect();
        scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        scored.truncate(top_k);
        scored
    }

    /// Record supporting or contradicting empirical evidence against a concept organ.
    /// Contradictions drop confidence and transition to `CalibrationState::Invalidated`
    /// once threshold is met (or when `hard_falsify` is true).
    pub fn record_evidence(
        &mut self,
        organ_id: u64,
        episode_id: u64,
        supports: bool,
        reason: impl Into<String>,
        timestamp: u64,
        hard_falsify: bool,
    ) -> Result<CalibrationState> {
        let threshold = self.contradiction_invalidation_threshold.max(1);
        let Some(organ) = self.organs.get_mut(&organ_id) else {
            bail!("unknown concept organ {organ_id}");
        };
        organ.updated_at = timestamp;
        if supports {
            if !organ.support_episodes.contains(&episode_id) {
                organ.support_episodes.push(episode_id);
            }
            if organ.calibration != CalibrationState::Invalidated {
                organ.confidence = (organ.confidence + 0.08).min(1.0);
                let n = organ.support_episodes.len();
                organ.calibration = match organ.calibration {
                    CalibrationState::NonConceptualized if n >= 1 => CalibrationState::Believed,
                    CalibrationState::Believed if n >= 3 => CalibrationState::Applicable,
                    CalibrationState::Applicable if n >= 5 && !organ.invariants.is_empty() => {
                        CalibrationState::Explicable
                    }
                    CalibrationState::Explicable if n >= 8 && organ.confidence >= 0.85 => {
                        CalibrationState::Consolidated
                    }
                    other => other,
                };
            }
        } else {
            organ.contradictions.push(ContradictionRecord {
                episode_id,
                reason: reason.into(),
                timestamp,
            });
            organ.confidence = (organ.confidence - 0.35).max(0.0);
            if hard_falsify || organ.contradictions.len() >= threshold {
                organ.calibration = CalibrationState::Invalidated;
            }
        }
        Ok(organ.calibration)
    }

    pub fn invalidate(
        &mut self,
        organ_id: u64,
        episode_id: u64,
        reason: impl Into<String>,
        timestamp: u64,
    ) -> Result<()> {
        self.record_evidence(organ_id, episode_id, false, reason, timestamp, true)?;
        Ok(())
    }

    /// Commit a Gollwitzer implementation intention ("when X, I stop").
    pub fn commit_intention(&mut self, mut intention: ImplementationIntention) -> u64 {
        let id = self.next_intention_id;
        self.next_intention_id += 1;
        intention.id = id;
        self.intentions.insert(id, intention);
        id
    }

    pub fn active_intentions(&self) -> Vec<&ImplementationIntention> {
        self.intentions.values().filter(|i| i.active).collect()
    }

    pub fn all_intentions(&self) -> impl Iterator<Item = &ImplementationIntention> {
        self.intentions.values()
    }

    /// Match active implementation intentions by text trigger overlap or latent trigger similarity.
    /// Fixed identity priors are always returned first when active.
    pub fn match_intentions(
        &self,
        query_text: Option<&str>,
        query_vec: Option<&[f32]>,
        top_k: usize,
    ) -> Vec<&ImplementationIntention> {
        let mut scored: Vec<(&ImplementationIntention, f32)> = self
            .intentions
            .values()
            .filter(|i| i.active)
            .map(|i| {
                let mut s = if i.is_identity_prior { 2.0 } else { 0.0 };
                if let Some(qt) = query_text {
                    let ql = qt.to_ascii_lowercase();
                    let tl = i.trigger.to_ascii_lowercase();
                    let matches = tl
                        .split_whitespace()
                        .filter(|w| w.len() >= 3 && ql.contains(*w))
                        .count();
                    s += (matches as f32) * 0.25;
                }
                if let Some(qv) = query_vec {
                    if i.trigger_embedding.len() == qv.len()
                        && l2_norm(&i.trigger_embedding) > 1e-12
                    {
                        s += cosine_similarity(qv, &i.trigger_embedding).max(0.0);
                    }
                }
                (i, s)
            })
            .collect();
        scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.id.cmp(&b.0.id)));
        scored.into_iter().take(top_k).map(|(i, _)| i).collect()
    }

    pub fn save_json(&self, path: impl AsRef<Path>) -> Result<()> {
        if let Some(parent) = path.as_ref().parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        let data = serde_json::to_string_pretty(self)?;
        std::fs::write(path, data)?;
        Ok(())
    }

    pub fn load_json(path: impl AsRef<Path>) -> Result<Self> {
        let data = std::fs::read_to_string(path)?;
        Ok(serde_json::from_str(&data)?)
    }
}
