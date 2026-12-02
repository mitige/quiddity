use crate::episodic::{EpisodicStore, RetrievalHit, RetrievalQuery, cosine_similarity, l2_norm};
use crate::procedural::ProceduralStore;
use crate::semantic::SemanticStore;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

pub const WORKING_MEMORY_SLOTS: usize = 16;
pub const READOUT_DIM: usize = 256;
pub const WORKING_KEY_DIM: usize = 64;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ScratchSlot {
    pub occupied: bool,
    pub key: Vec<f32>,
    pub value: Vec<f32>,
    pub salience: f32,
    pub step_written: u64,
    pub source_tag: String,
}

impl Default for ScratchSlot {
    fn default() -> Self {
        Self {
            occupied: false,
            key: vec![0.0; WORKING_KEY_DIM],
            value: vec![0.0; READOUT_DIM],
            salience: 0.0,
            step_written: 0,
            source_tag: String::new(),
        }
    }
}

/// 16-slot fast-weight latent working memory scratchpad persisting across steps in an episode.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkingMemory {
    slots: Vec<ScratchSlot>,
    step_counter: u64,
    pub decay_rate: f32,
}

impl Default for WorkingMemory {
    fn default() -> Self {
        Self::new()
    }
}

impl WorkingMemory {
    pub fn new() -> Self {
        Self {
            slots: vec![ScratchSlot::default(); WORKING_MEMORY_SLOTS],
            step_counter: 0,
            decay_rate: 0.92,
        }
    }

    pub fn capacity(&self) -> usize {
        WORKING_MEMORY_SLOTS
    }

    pub fn occupied_count(&self) -> usize {
        self.slots.iter().filter(|s| s.occupied).count()
    }

    pub fn slots(&self) -> &[ScratchSlot] {
        &self.slots
    }

    pub fn clear(&mut self) {
        for s in &mut self.slots {
            *s = ScratchSlot::default();
        }
        self.step_counter = 0;
    }

    /// Decay salience of all occupied slots by one step.
    pub fn step_decay(&mut self) {
        self.step_counter += 1;
        for s in &mut self.slots {
            if s.occupied {
                s.salience *= self.decay_rate;
            }
        }
    }

    /// Write/update a latent `(key, value)` pair into the 16-slot scratchpad.
    /// Updates an existing slot if key cosine > 0.92, else fills an empty slot,
    /// else evicts the lowest-salience slot.
    pub fn write(
        &mut self,
        key: &[f32],
        value: &[f32],
        salience: f32,
        source_tag: impl Into<String>,
    ) -> usize {
        self.step_counter += 1;
        let k_norm = fit_dim(key, WORKING_KEY_DIM);
        let v_norm = fit_dim(value, READOUT_DIM);
        let sal = salience.max(1e-4);

        // Check for matching key slot.
        if l2_norm(&k_norm) > 1e-12 {
            for (idx, slot) in self.slots.iter_mut().enumerate() {
                if slot.occupied && cosine_similarity(&slot.key, &k_norm) > 0.92 {
                    // Exponential fast-weight blend
                    for (dst, &src) in slot.value.iter_mut().zip(v_norm.iter()) {
                        *dst = 0.5 * (*dst + src);
                    }
                    slot.salience = slot.salience.max(sal);
                    slot.step_written = self.step_counter;
                    slot.source_tag = source_tag.into();
                    return idx;
                }
            }
        }

        // Fill first empty slot or evict lowest salience.
        let target_idx = self
            .slots
            .iter()
            .position(|s| !s.occupied)
            .unwrap_or_else(|| {
                self.slots
                    .iter()
                    .enumerate()
                    .min_by(|a, b| a.1.salience.total_cmp(&b.1.salience))
                    .map(|(idx, _)| idx)
                    .unwrap_or(0)
            });

        self.slots[target_idx] = ScratchSlot {
            occupied: true,
            key: k_norm,
            value: v_norm,
            salience: sal,
            step_written: self.step_counter,
            source_tag: source_tag.into(),
        };
        target_idx
    }

    /// Attention-weighted readout over occupied slots into `[f32; 256]`.
    /// Returns `None` if no slots are occupied (absent channel != hidden prior).
    pub fn read(&self, query_key: Option<&[f32]>) -> Option<[f32; READOUT_DIM]> {
        let occupied: Vec<&ScratchSlot> = self.slots.iter().filter(|s| s.occupied).collect();
        if occupied.is_empty() {
            return None;
        }
        let qk = query_key
            .filter(|q| !q.is_empty() && l2_norm(q) > 1e-12)
            .map(|q| fit_dim(q, WORKING_KEY_DIM));

        let mut logits = Vec::with_capacity(occupied.len());
        let mut max_logit = f32::NEG_INFINITY;
        for slot in &occupied {
            let sim = match &qk {
                Some(q) if l2_norm(&slot.key) > 1e-12 => cosine_similarity(q, &slot.key),
                _ => 0.0,
            };
            let logit = 2.0 * sim + slot.salience.clamp(0.0, 2.0);
            if logit > max_logit {
                max_logit = logit;
            }
            logits.push(logit);
        }

        let mut weights = Vec::with_capacity(occupied.len());
        let mut sum_w = 0.0f32;
        for l in logits {
            let w = (l - max_logit).exp();
            sum_w += w;
            weights.push(w);
        }

        let mut out = [0.0f32; READOUT_DIM];
        for (slot, w) in occupied.iter().zip(weights.iter()) {
            let nw = *w / sum_w.max(1e-12);
            for (dst, &src) in out.iter_mut().zip(slot.value.iter()) {
                *dst += nw * src;
            }
        }
        Some(out)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct StoreWeights {
    pub episodic: f32,
    pub semantic: f32,
    pub procedural: f32,
    pub working: f32,
    pub intentions: f32,
}

impl Default for StoreWeights {
    fn default() -> Self {
        Self {
            episodic: 0.30,
            semantic: 0.25,
            procedural: 0.15,
            working: 0.20,
            intentions: 0.10,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReadoutQuery {
    pub episodic_query: RetrievalQuery,
    pub working_key: Option<Vec<f32>>,
    pub store_weights: StoreWeights,
    pub top_organs: usize,
    pub top_skills: usize,
    pub top_intentions: usize,
}

impl Default for ReadoutQuery {
    fn default() -> Self {
        Self {
            episodic_query: RetrievalQuery::default(),
            working_key: None,
            store_weights: StoreWeights::default(),
            top_organs: 4,
            top_skills: 3,
            top_intentions: 3,
        }
    }
}

mod serde_arr_256 {
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    pub fn serialize<S>(arr: &[f32; 256], s: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        arr.as_slice().serialize(s)
    }

    pub fn deserialize<'de, D>(d: D) -> Result<[f32; 256], D::Error>
    where
        D: Deserializer<'de>,
    {
        let v = Vec::<f32>::deserialize(d)?;
        if v.len() != 256 {
            return Err(serde::de::Error::invalid_length(v.len(), &"256 floats"));
        }
        let mut out = [0.0f32; 256];
        out.copy_from_slice(&v);
        Ok(out)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemoryReadout {
    #[serde(with = "serde_arr_256")]
    pub vector: [f32; READOUT_DIM],
    pub episodic_hits: Vec<RetrievalHit>,
    pub organ_ids: Vec<u64>,
    pub skill_ids: Vec<u64>,
    pub intention_ids: Vec<u64>,
    /// Renormalized effective weights `[episodic, semantic, procedural, working, intentions]`.
    pub effective_store_weights: [f32; 5],
}

/// Unified three-store + 16-slot working memory system (`spec/architecture.md` §3).
#[derive(Debug, Clone, Default)]
pub struct MemorySystem {
    pub episodic: EpisodicStore,
    pub semantic: SemanticStore,
    pub procedural: ProceduralStore,
    pub working: WorkingMemory,
}

impl MemorySystem {
    pub fn new() -> Self {
        Self::default()
    }

    /// Produce the fused 256-dim `memory_readout` vector for the looped transformer core.
    /// Absent stores / channels are strictly renormalized out (never filled with a hidden prior).
    pub fn memory_readout(&self, query: &ReadoutQuery) -> MemoryReadout {
        // 1. Episodic readout
        let episodic_hits = self.episodic.retrieve(&query.episodic_query);
        let ep_vec = if !episodic_hits.is_empty() && query.store_weights.episodic > 0.0 {
            let mut acc = [0.0f32; READOUT_DIM];
            let mut wsum = 0.0f32;
            for hit in &episodic_hits {
                if let Some(rec) = self.episodic.get(hit.id) {
                    let w = hit.score.max(1e-4);
                    wsum += w;
                    let proj = if !rec.dense_vec.is_empty() {
                        fit_dim(&rec.dense_vec, READOUT_DIM)
                    } else {
                        text_hash_256(&rec.text)
                    };
                    for i in 0..READOUT_DIM {
                        acc[i] += w * proj[i];
                    }
                }
            }
            if wsum > 1e-12 {
                for v in &mut acc {
                    *v /= wsum;
                }
                Some(acc)
            } else {
                None
            }
        } else {
            None
        };

        // 2. Semantic organ readout
        let q_dense = query.episodic_query.dense_vec.as_deref();
        let organ_matches = match q_dense {
            Some(v) if query.store_weights.semantic > 0.0 => {
                self.semantic.nearest_by_latent(v, query.top_organs)
            }
            _ => Vec::new(),
        };
        let organ_ids: Vec<u64> = organ_matches.iter().map(|(id, _)| *id).collect();
        let sem_vec = if !organ_matches.is_empty() {
            let mut acc = [0.0f32; READOUT_DIM];
            let mut wsum = 0.0f32;
            for (oid, sim) in &organ_matches {
                if let Some(organ) = self.semantic.get(*oid) {
                    let w = ((sim + 1.0) * 0.5).max(1e-4) * organ.confidence.max(0.1);
                    wsum += w;
                    let proj = fit_dim(&organ.latent_anchor, READOUT_DIM);
                    for i in 0..READOUT_DIM {
                        acc[i] += w * proj[i];
                    }
                }
            }
            if wsum > 1e-12 {
                for v in &mut acc {
                    *v /= wsum;
                }
                Some(acc)
            } else {
                None
            }
        } else {
            None
        };

        // 3. Procedural skill readout
        let skill_matches = match q_dense {
            Some(v) if query.store_weights.procedural > 0.0 => {
                self.procedural.query_by_task_embedding(v, query.top_skills)
            }
            _ => Vec::new(),
        };
        let skill_ids: Vec<u64> = skill_matches.iter().map(|(id, _)| *id).collect();
        let proc_vec = if !skill_matches.is_empty() {
            let mut acc = [0.0f32; READOUT_DIM];
            let mut wsum = 0.0f32;
            for (sid, sim) in &skill_matches {
                if let Some(skill) = self.procedural.get(*sid) {
                    let w = ((sim + 1.0) * 0.5).max(1e-4);
                    wsum += w;
                    let proj = fit_dim(&skill.task_embedding, READOUT_DIM);
                    for i in 0..READOUT_DIM {
                        acc[i] += w * proj[i];
                    }
                }
            }
            if wsum > 1e-12 {
                for v in &mut acc {
                    *v /= wsum;
                }
                Some(acc)
            } else {
                None
            }
        } else {
            None
        };

        // 4. Working memory readout
        let wm_vec = if query.store_weights.working > 0.0 {
            self.working.read(query.working_key.as_deref())
        } else {
            None
        };

        // 5. Implementation intentions & fixed identity prior readout
        let matched_intentions = if query.store_weights.intentions > 0.0 {
            self.semantic.match_intentions(
                query.episodic_query.text.as_deref(),
                q_dense,
                query.top_intentions,
            )
        } else {
            Vec::new()
        };
        let intention_ids: Vec<u64> = matched_intentions.iter().map(|i| i.id).collect();
        let intent_vec = if !matched_intentions.is_empty() {
            let mut acc = [0.0f32; READOUT_DIM];
            let mut wsum = 0.0f32;
            for intent in &matched_intentions {
                let w = if intent.is_identity_prior { 2.0 } else { 1.0 };
                wsum += w;
                let proj = if !intent.trigger_embedding.is_empty() {
                    fit_dim(&intent.trigger_embedding, READOUT_DIM)
                } else {
                    text_hash_256(&intent.statement)
                };
                for i in 0..READOUT_DIM {
                    acc[i] += w * proj[i];
                }
            }
            for v in &mut acc {
                *v /= wsum.max(1e-12);
            }
            Some(acc)
        } else {
            None
        };

        // Renormalize weights strictly over present stores.
        let parts = [ep_vec, sem_vec, proc_vec, wm_vec, intent_vec];
        let raw_w = [
            if ep_vec.is_some() {
                query.store_weights.episodic.max(0.0)
            } else {
                0.0
            },
            if sem_vec.is_some() {
                query.store_weights.semantic.max(0.0)
            } else {
                0.0
            },
            if proc_vec.is_some() {
                query.store_weights.procedural.max(0.0)
            } else {
                0.0
            },
            if wm_vec.is_some() {
                query.store_weights.working.max(0.0)
            } else {
                0.0
            },
            if intent_vec.is_some() {
                query.store_weights.intentions.max(0.0)
            } else {
                0.0
            },
        ];
        let wsum: f32 = raw_w.iter().sum();
        let mut eff = [0.0f32; 5];
        let mut fused = [0.0f32; READOUT_DIM];
        if wsum > 1e-12 {
            for idx in 0..5 {
                eff[idx] = raw_w[idx] / wsum;
                if let Some(vec_part) = &parts[idx] {
                    for d in 0..READOUT_DIM {
                        fused[d] += eff[idx] * vec_part[d];
                    }
                }
            }
        }

        MemoryReadout {
            vector: fused,
            episodic_hits,
            organ_ids,
            skill_ids,
            intention_ids,
            effective_store_weights: eff,
        }
    }
}

fn fit_dim(v: &[f32], target: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; target];
    if v.is_empty() {
        return out;
    }
    if v.len() <= target {
        out[..v.len()].copy_from_slice(v);
    } else {
        for (i, &val) in v.iter().enumerate() {
            out[i % target] += val;
        }
    }
    out
}

pub fn text_hash_256(text: &str) -> Vec<f32> {
    let mut out = vec![0.0f32; READOUT_DIM];
    for tok in text.split_whitespace() {
        let mut h = Sha256::new();
        h.update(tok.as_bytes());
        let d = h.finalize();
        for k in 0..4 {
            let idx = d[k] as usize;
            let sign = if (d[8 + k] & 1) == 0 { 1.0 } else { -1.0 };
            out[idx] += sign * 0.25;
        }
    }
    let norm = l2_norm(&out);
    if norm > 1e-12 {
        for v in &mut out {
            *v /= norm;
        }
    }
    out
}
