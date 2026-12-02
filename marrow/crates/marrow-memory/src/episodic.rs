use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};
use std::fmt;
use std::fs::{File, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// Normalize a 4-coordinate `[moment, meaning, method, motive]` vector onto the unit 3-simplex.
/// Non-negative entries summing to 1.0; all-zero input maps to uniform `[0.25; 4]`.
pub fn normalize_simplex(raw: [f32; 4]) -> [f32; 4] {
    let clamped = [
        raw[0].max(0.0),
        raw[1].max(0.0),
        raw[2].max(0.0),
        raw[3].max(0.0),
    ];
    let sum: f32 = clamped.iter().sum();
    if sum <= 1e-12 || !sum.is_finite() {
        [0.25, 0.25, 0.25, 0.25]
    } else {
        [
            clamped[0] / sum,
            clamped[1] / sum,
            clamped[2] / sum,
            clamped[3] / sum,
        ]
    }
}

/// One immutable episode record in the bitemporal episodic store.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EpisodeRecord {
    pub id: u64,
    /// World logical time at which this record begins to hold.
    pub valid_from: u64,
    /// Exclusive world logical time at which this record ceased to hold (None = currently valid).
    pub valid_to: Option<u64>,
    /// System/transaction timestamp when appended to the store.
    pub recorded_at: u64,
    /// ID of the newer record that superseded this one (supersede-not-delete).
    pub superseded_by: Option<u64>,
    /// 4-coordinate simplex `[moment, meaning, method, motive]`, sums to 1.0.
    pub coord: [f32; 4],
    pub text: String,
    pub dense_vec: Vec<f32>,
    /// Synaptic tag-and-capture salience for dusk priority replay.
    pub tag_strength: f32,
    /// Six homeostatic drive deviations `[energy, curiosity, coherence, social, rest, mastery]`.
    pub drive_state: [f32; 6],
    pub k_passes: usize,
    pub ccs: f32,
    /// Associative links `(target_episode_id, weight)` for bounded spreading activation.
    pub links: Vec<(u64, f32)>,
    /// Optional ID of semantic ConceptOrgan this episode has been distilled into.
    #[serde(default)]
    pub distilled_into: Option<u64>,
    /// Post-distillation hot-index archive flag (JSONL history is NEVER deleted).
    #[serde(default)]
    pub archived: bool,
}

/// Strictly append-only JSONL journal entry preserving full bitemporal audit lineage.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum EpisodicLogEntry {
    Append {
        record: EpisodeRecord,
    },
    Supersede {
        old_id: u64,
        new_id: u64,
        valid_to: u64,
        recorded_at: u64,
    },
    DistillLink {
        id: u64,
        organ_id: u64,
        recorded_at: u64,
    },
    Archive {
        id: u64,
        recorded_at: u64,
    },
    /// Optional derived neural embedding refresh (does not alter immutable text or bitemporal history).
    UpdateDenseVec {
        id: u64,
        dense_vec: Vec<f32>,
        recorded_at: u64,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ChannelWeights {
    pub dense: f32,
    pub bm25: f32,
    pub simplex: f32,
    pub activation: f32,
}

impl Default for ChannelWeights {
    fn default() -> Self {
        Self {
            dense: 0.40,
            bm25: 0.30,
            simplex: 0.15,
            activation: 0.15,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RetrievalQuery {
    pub text: Option<String>,
    pub dense_vec: Option<Vec<f32>>,
    pub coord: Option<[f32; 4]>,
    pub seed_ids: Vec<u64>,
    /// Optional valid-time point query. When `None`, queries currently valid (`valid_to.is_none()`) records.
    pub valid_at: Option<u64>,
    pub include_archived: bool,
    pub top_k: usize,
    pub weights: ChannelWeights,
    pub max_activation_hops: usize,
    pub activation_decay: f32,
}

impl Default for RetrievalQuery {
    fn default() -> Self {
        Self {
            text: None,
            dense_vec: None,
            coord: None,
            seed_ids: Vec::new(),
            valid_at: None,
            include_archived: false,
            top_k: 8,
            weights: ChannelWeights::default(),
            max_activation_hops: 3,
            activation_decay: 0.65,
        }
    }
}

/// Transparent per-channel scores & effective renormalized weights.
/// Absent channels are strictly `None` with `effective_weights[i] == 0.0` (never a hidden prior).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChannelScores {
    pub dense: Option<f32>,
    pub bm25: Option<f32>,
    pub simplex: Option<f32>,
    pub activation: Option<f32>,
    /// Effective weights `[dense, bm25, simplex, activation]` summing to 1.0 over present channels.
    pub effective_weights: [f32; 4],
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RetrievalHit {
    pub id: u64,
    pub score: f32,
    pub channels: ChannelScores,
}

// ---------------------------------------------------------------------------
// Pluggable EpisodeScorer Hook (Loop 4 Pulley RSI v2 compatible)
// ---------------------------------------------------------------------------

/// Fixed-point query-side features passed to [`EpisodeScorer`] (and Loop 4 Pulley Wasm `score_episode`).
/// Fractional weights are milli-scaled (`0..=1000`) for deterministic `#![no_std]` Wasm ABI compatibility.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[repr(C)]
pub struct QueryFeatures {
    pub has_dense: bool,
    pub has_bm25: bool,
    pub has_simplex: bool,
    pub has_activation: bool,
    pub weight_dense_milli: i32,
    pub weight_bm25_milli: i32,
    pub weight_simplex_milli: i32,
    pub weight_activation_milli: i32,
    pub query_token_count: u32,
    pub query_time: u64,
}

impl QueryFeatures {
    /// Pack query features into 8 deterministic `i32` words for zero-import Pulley Wasm ABI calls.
    pub fn to_i32_words(&self) -> [i32; 8] {
        let mask = (self.has_dense as i32)
            | ((self.has_bm25 as i32) << 1)
            | ((self.has_simplex as i32) << 2)
            | ((self.has_activation as i32) << 3);
        [
            mask,
            self.weight_dense_milli,
            self.weight_bm25_milli,
            self.weight_simplex_milli,
            self.weight_activation_milli,
            self.query_token_count.min(i32::MAX as u32) as i32,
            (self.query_time & 0x7fff_ffff) as i32,
            ((self.query_time >> 31) & 0x7fff_ffff) as i32,
        ]
    }
}

/// Fixed-point episode-side features passed to [`EpisodeScorer`] (and Loop 4 Pulley Wasm `score_episode`).
/// Channel scores are milli-scaled `0..=1000`, or `-1` when the channel is strictly absent.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[repr(C)]
pub struct EpisodeFeatures {
    pub episode_id: u64,
    /// Dense cosine mapped to `[0, 1000]`, or `-1` when absent.
    pub dense_milli: i32,
    /// Squashed BM25 mapped to `[0, 1000]`, or `-1` when absent.
    pub bm25_milli: i32,
    /// 4D simplex proximity mapped to `[0, 1000]`, or `-1` when absent.
    pub simplex_milli: i32,
    /// Spreading activation mapped to `[0, 1000]`, or `-1` when absent.
    pub activation_milli: i32,
    /// Standard 4-channel renormalized fusion score mapped to `[0, 1000]`.
    pub base_fusion_milli: i32,
    /// Synaptic tag salience mapped to `[0, 1000]`.
    pub tag_strength_milli: i32,
    /// Choice-Capacity State mapped to `[0, 1000]`.
    pub ccs_milli: i32,
    /// Logical age (`query_time.saturating_sub(recorded_at)`).
    pub age_steps: u64,
    /// Outgoing associative link count.
    pub link_count: u32,
    /// Whether this episode has been distilled into a semantic ConceptOrgan.
    pub is_distilled: bool,
}

impl EpisodeFeatures {
    /// Pack episode features into 10 deterministic `i32` words for zero-import Pulley Wasm ABI calls.
    pub fn to_i32_words(&self) -> [i32; 10] {
        [
            self.dense_milli,
            self.bm25_milli,
            self.simplex_milli,
            self.activation_milli,
            self.base_fusion_milli,
            self.tag_strength_milli,
            self.ccs_milli,
            self.age_steps.min(i32::MAX as u64) as i32,
            self.link_count.min(i32::MAX as u32) as i32,
            self.is_distilled as i32,
        ]
    }
}

/// Pluggable episode ranking trait for [`EpisodicStore`].
///
/// Designed so Loop 4 RSI v2 can mount a live `WasmSandbox(PulleyInterpreter)` `score_episode`
/// module directly into [`EpisodicStore`] without rewriting retrieval.
///
/// Return value is a deterministic milli-scaled integer score (`score = ret as f32 / 1_000.0`).
/// Returning `i32::MIN` filters out the candidate.
pub trait EpisodeScorer: Send + Sync {
    fn score_episode(&self, query: &QueryFeatures, ep: &EpisodeFeatures) -> i32;

    fn name(&self) -> &str {
        "custom"
    }
}

/// Default scorer returning the exact milli-scaled 4-channel renormalized fusion score.
#[derive(Debug, Default, Clone, Copy)]
pub struct DefaultEpisodeScorer;

impl EpisodeScorer for DefaultEpisodeScorer {
    fn score_episode(&self, _query: &QueryFeatures, ep: &EpisodeFeatures) -> i32 {
        ep.base_fusion_milli
    }

    fn name(&self) -> &str {
        "default_4channel_fusion"
    }
}

/// Closure adapter implementing [`EpisodeScorer`] for any `Fn(QueryFeatures, EpisodeFeatures) -> i32`.
pub struct FnEpisodeScorer<F>
where
    F: Fn(QueryFeatures, EpisodeFeatures) -> i32 + Send + Sync,
{
    name: String,
    func: F,
}

impl<F> FnEpisodeScorer<F>
where
    F: Fn(QueryFeatures, EpisodeFeatures) -> i32 + Send + Sync,
{
    pub fn new(name: impl Into<String>, func: F) -> Self {
        Self {
            name: name.into(),
            func,
        }
    }
}

impl<F> EpisodeScorer for FnEpisodeScorer<F>
where
    F: Fn(QueryFeatures, EpisodeFeatures) -> i32 + Send + Sync,
{
    fn score_episode(&self, query: &QueryFeatures, ep: &EpisodeFeatures) -> i32 {
        (self.func)(*query, *ep)
    }

    fn name(&self) -> &str {
        &self.name
    }
}

#[derive(Clone)]
struct ScorerSlot(Arc<dyn EpisodeScorer>);

impl fmt::Debug for ScorerSlot {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("EpisodeScorer").field(&self.0.name()).finish()
    }
}

#[inline]
fn to_milli(x: f32) -> i32 {
    (x.clamp(0.0, 1.0) * 1000.0).round() as i32
}

#[inline]
fn opt_to_milli(x: Option<f32>) -> i32 {
    match x {
        Some(v) => to_milli(v),
        None => -1,
    }
}

// ---------------------------------------------------------------------------
// Incremental BM25 Inverted Index (maintained on Append / Supersede / Archive)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Default)]
struct IncrementalBm25 {
    /// Active document term frequencies (`!archived && valid_to.is_none()`).
    doc_tf: HashMap<u64, HashMap<String, u32>>,
    /// Inverted postings for active documents: `term -> { doc_id -> tf }`.
    postings: HashMap<String, HashMap<u64, u32>>,
    /// Active document frequency per term.
    df: HashMap<String, u32>,
    /// Active document token length per doc_id.
    doc_len: HashMap<u64, u32>,
    /// Sum of token lengths across all active documents.
    total_doc_len: u64,
    /// Number of active documents in the incremental index.
    active_docs: usize,
    /// Cached pre-tokenized `(tf, doc_len)` for inactive (superseded/archived) docs
    /// so historical `valid_at: Some(t)` / `include_archived: true` queries avoid re-tokenizing.
    inactive_tokens: HashMap<u64, (HashMap<String, u32>, u32)>,
}

impl IncrementalBm25 {
    fn insert_active(&mut self, id: u64, text: &str) {
        let (tf_map, dl) = tokenize_to_tf(text);
        for (term, &tf) in &tf_map {
            *self.df.entry(term.clone()).or_insert(0) += 1;
            self.postings
                .entry(term.clone())
                .or_default()
                .insert(id, tf);
        }
        self.doc_tf.insert(id, tf_map);
        self.doc_len.insert(id, dl);
        self.total_doc_len += dl as u64;
        self.active_docs += 1;
    }

    fn insert_inactive(&mut self, id: u64, text: &str) {
        let (tf_map, dl) = tokenize_to_tf(text);
        self.inactive_tokens.insert(id, (tf_map, dl));
    }

    fn deactivate(&mut self, id: u64) {
        let Some(tf_map) = self.doc_tf.remove(&id) else {
            return;
        };
        let dl = self.doc_len.remove(&id).unwrap_or(0);
        self.total_doc_len = self.total_doc_len.saturating_sub(dl as u64);
        self.active_docs = self.active_docs.saturating_sub(1);

        for term in tf_map.keys() {
            if let Some(c) = self.df.get_mut(term) {
                *c = c.saturating_sub(1);
                if *c == 0 {
                    self.df.remove(term);
                }
            }
            if let Some(posting) = self.postings.get_mut(term) {
                posting.remove(&id);
                if posting.is_empty() {
                    self.postings.remove(term);
                }
            }
        }
        self.inactive_tokens.insert(id, (tf_map, dl));
    }

    /// Accumulate exact BM25 raw scores over the active set via postings lists in O(postings).
    fn score_active_postings(&self, query_tokens: &[String]) -> HashMap<u64, f32> {
        let mut scores: HashMap<u64, f32> = HashMap::new();
        if self.active_docs == 0 || query_tokens.is_empty() {
            return scores;
        }
        let k1 = 1.5f32;
        let b = 0.75f32;
        let n_docs = self.active_docs.max(1) as f32;
        let avg_dl = (self.total_doc_len as f32 / n_docs).max(1.0);

        for qt in query_tokens {
            let Some(posting) = self.postings.get(qt) else {
                continue;
            };
            let df = *self.df.get(qt).unwrap_or(&0) as f32;
            let idf = ((n_docs - df + 0.5) / (df + 0.5) + 1.0).ln();
            for (&doc_id, &tf_u32) in posting {
                let tf = tf_u32 as f32;
                let dl = *self.doc_len.get(&doc_id).unwrap_or(&0) as f32;
                let denom = tf + k1 * (1.0 - b + b * dl / avg_dl);
                let contrib = idf * (tf * (k1 + 1.0)) / denom.max(1e-6);
                *scores.entry(doc_id).or_insert(0.0) += contrib;
            }
        }
        scores
    }

    /// Look up pre-tokenized `(tf_map, dl)` for any record (active or inactive).
    fn tokens_for(&self, id: u64) -> Option<(&HashMap<String, u32>, u32)> {
        if let Some(tf) = self.doc_tf.get(&id) {
            let dl = self.doc_len.get(&id).copied().unwrap_or(0);
            Some((tf, dl))
        } else {
            self.inactive_tokens
                .get(&id)
                .map(|(tf, dl)| (tf, *dl))
        }
    }

    /// Exact BM25 scores over an arbitrary candidate subset (used for historical point-in-time
    /// `valid_at: Some(t)` or `include_archived: true` queries without re-tokenizing text).
    fn score_subset(&self, candidate_ids: &[u64], query_tokens: &[String]) -> HashMap<u64, f32> {
        let mut scores: HashMap<u64, f32> = HashMap::new();
        if candidate_ids.is_empty() || query_tokens.is_empty() {
            return scores;
        }
        let mut total_len = 0u64;
        // Deduplicate query tokens only for df lookup; preserve multiplicity when summing scores.
        let mut unique_qt: HashMap<&str, u32> = HashMap::new();
        for qt in query_tokens {
            unique_qt.entry(qt.as_str()).or_insert(0);
        }

        for &id in candidate_ids {
            if let Some((tf_map, dl)) = self.tokens_for(id) {
                total_len += dl as u64;
                for (qt, df_slot) in &mut unique_qt {
                    if tf_map.contains_key(*qt) {
                        *df_slot += 1;
                    }
                }
            }
        }

        let k1 = 1.5f32;
        let b = 0.75f32;
        let n_docs = candidate_ids.len().max(1) as f32;
        let avg_dl = (total_len as f32 / n_docs).max(1.0);

        for &id in candidate_ids {
            let Some((tf_map, dl_u32)) = self.tokens_for(id) else {
                continue;
            };
            let dl = dl_u32 as f32;
            let mut total = 0.0f32;
            for qt in query_tokens {
                let Some(&tf_u32) = tf_map.get(qt) else {
                    continue;
                };
                if tf_u32 == 0 {
                    continue;
                }
                let tf = tf_u32 as f32;
                let df = *unique_qt.get(qt.as_str()).unwrap_or(&0) as f32;
                let idf = ((n_docs - df + 0.5) / (df + 0.5) + 1.0).ln();
                let denom = tf + k1 * (1.0 - b + b * dl / avg_dl);
                total += idf * (tf * (k1 + 1.0)) / denom.max(1e-6);
            }
            if total > 0.0 {
                scores.insert(id, total);
            }
        }
        scores
    }
}

/// Strictly append-only, monotone, supersede-not-delete bitemporal episodic store
/// backed by an incremental BM25 inverted index and pluggable [`EpisodeScorer`] hook.
#[derive(Debug, Clone)]
pub struct EpisodicStore {
    records: BTreeMap<u64, EpisodeRecord>,
    journal: Vec<EpisodicLogEntry>,
    next_id: u64,
    last_recorded_at: u64,
    jsonl_path: Option<PathBuf>,
    bm25: IncrementalBm25,
    dense_norms: HashMap<u64, f32>,
    superseded_count: usize,
    max_valid_from: u64,
    scorer: Option<ScorerSlot>,
}

impl Default for EpisodicStore {
    fn default() -> Self {
        Self::new()
    }
}

impl EpisodicStore {
    pub fn new() -> Self {
        Self {
            records: BTreeMap::new(),
            journal: Vec::new(),
            next_id: 1,
            last_recorded_at: 0,
            jsonl_path: None,
            bm25: IncrementalBm25::default(),
            dense_norms: HashMap::new(),
            superseded_count: 0,
            max_valid_from: 0,
            scorer: None,
        }
    }

    /// Open (or create) a JSONL-backed bitemporal episodic store, replaying all existing history
    /// and incrementally building the BM25 inverted index during load.
    pub fn open_jsonl(path: impl AsRef<Path>) -> Result<Self> {
        let path_buf = path.as_ref().to_path_buf();
        let mut store = Self::new();
        if path_buf.exists() {
            let file = File::open(&path_buf)
                .with_context(|| format!("failed to open episodic jsonl {:?}", path_buf))?;
            let reader = BufReader::new(file);
            for (line_idx, line_res) in reader.lines().enumerate() {
                let line = line_res?;
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                let entry: EpisodicLogEntry = serde_json::from_str(trimmed).with_context(|| {
                    format!("malformed episodic jsonl line {}", line_idx + 1)
                })?;
                store.apply_log_entry(entry)?;
            }
        }
        store.jsonl_path = Some(path_buf);
        Ok(store)
    }

    /// Write the full append-only journal to a JSONL file.
    pub fn save_jsonl(&self, path: impl AsRef<Path>) -> Result<()> {
        if let Some(parent) = path.as_ref().parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        let mut file = File::create(path.as_ref())?;
        for entry in &self.journal {
            serde_json::to_writer(&mut file, entry)?;
            writeln!(file)?;
        }
        file.flush()?;
        Ok(())
    }

    /// Attach a custom [`EpisodeScorer`] (e.g., a live Pulley-interpreted Wasm `score_episode` module).
    pub fn set_scorer(&mut self, scorer: Arc<dyn EpisodeScorer>) {
        self.scorer = Some(ScorerSlot(scorer));
    }

    /// Convenience hook to attach any `Fn(QueryFeatures, EpisodeFeatures) -> i32` scorer closure.
    pub fn set_scorer_fn<F>(&mut self, name: impl Into<String>, f: F)
    where
        F: Fn(QueryFeatures, EpisodeFeatures) -> i32 + Send + Sync + 'static,
    {
        self.scorer = Some(ScorerSlot(Arc::new(FnEpisodeScorer::new(name, f))));
    }

    /// Revert to the default 4-channel renormalized FP32 fusion scorer.
    pub fn clear_scorer(&mut self) {
        self.scorer = None;
    }

    pub fn has_custom_scorer(&self) -> bool {
        self.scorer.is_some()
    }

    pub fn scorer_name(&self) -> &str {
        self.scorer
            .as_ref()
            .map(|s| s.0.name())
            .unwrap_or("default_4channel_fusion")
    }

    /// Number of currently active (`!archived && valid_to.is_none()`) docs in the incremental BM25 index.
    pub fn bm25_active_docs(&self) -> usize {
        self.bm25.active_docs
    }

    /// Number of unique indexed terms across active documents.
    pub fn bm25_vocab_size(&self) -> usize {
        self.bm25.df.len()
    }

    /// Total token length across all active documents.
    pub fn bm25_total_doc_len(&self) -> u64 {
        self.bm25.total_doc_len
    }

    /// Active document frequency for `term` (lowercased automatically).
    pub fn bm25_doc_freq(&self, term: &str) -> u32 {
        self.bm25
            .df
            .get(&term.to_ascii_lowercase())
            .copied()
            .unwrap_or(0)
    }

    fn persist_entry(&self, entry: &EpisodicLogEntry) -> Result<()> {
        if let Some(path) = &self.jsonl_path {
            if let Some(parent) = path.parent()
                && !parent.as_os_str().is_empty()
            {
                std::fs::create_dir_all(parent)?;
            }
            let mut file = OpenOptions::new().create(true).append(true).open(path)?;
            serde_json::to_writer(&mut file, entry)?;
            writeln!(file)?;
            file.flush()?;
        }
        Ok(())
    }

    fn apply_log_entry(&mut self, entry: EpisodicLogEntry) -> Result<()> {
        match &entry {
            EpisodicLogEntry::Append { record } => {
                if self.records.contains_key(&record.id) {
                    bail!("duplicate episode id {} in journal", record.id);
                }
                if record.recorded_at < self.last_recorded_at {
                    bail!(
                        "non-monotone recorded_at {} < {}",
                        record.recorded_at,
                        self.last_recorded_at
                    );
                }
                self.last_recorded_at = record.recorded_at;
                self.next_id = self.next_id.max(record.id + 1);
                self.max_valid_from = self.max_valid_from.max(record.valid_from);
                if record.valid_to.is_some() || record.superseded_by.is_some() {
                    self.superseded_count += 1;
                }
                let norm = l2_norm(&record.dense_vec);
                self.dense_norms.insert(record.id, norm);
                if !record.archived && record.valid_to.is_none() {
                    self.bm25.insert_active(record.id, &record.text);
                } else {
                    self.bm25.insert_inactive(record.id, &record.text);
                }
                self.records.insert(record.id, record.clone());
            }
            EpisodicLogEntry::Supersede {
                old_id,
                new_id,
                valid_to,
                recorded_at,
            } => {
                if *recorded_at < self.last_recorded_at {
                    bail!(
                        "non-monotone supersede recorded_at {} < {}",
                        recorded_at,
                        self.last_recorded_at
                    );
                }
                self.last_recorded_at = *recorded_at;
                let old = self
                    .records
                    .get_mut(old_id)
                    .ok_or_else(|| anyhow::anyhow!("supersede target {old_id} not found"))?;
                let was_active = !old.archived && old.valid_to.is_none();
                let was_unsuperseded = old.valid_to.is_none() && old.superseded_by.is_none();
                old.valid_to = Some(*valid_to);
                old.superseded_by = Some(*new_id);
                if was_active {
                    self.bm25.deactivate(*old_id);
                }
                if was_unsuperseded {
                    self.superseded_count += 1;
                }
            }
            EpisodicLogEntry::DistillLink {
                id,
                organ_id,
                recorded_at,
            } => {
                if *recorded_at < self.last_recorded_at {
                    bail!("non-monotone distill recorded_at");
                }
                self.last_recorded_at = *recorded_at;
                if let Some(rec) = self.records.get_mut(id) {
                    rec.distilled_into = Some(*organ_id);
                }
            }
            EpisodicLogEntry::Archive { id, recorded_at } => {
                if *recorded_at < self.last_recorded_at {
                    bail!("non-monotone archive recorded_at");
                }
                self.last_recorded_at = *recorded_at;
                if let Some(rec) = self.records.get_mut(id) {
                    let was_active = !rec.archived && rec.valid_to.is_none();
                    rec.archived = true;
                    if was_active {
                        self.bm25.deactivate(*id);
                    }
                }
            }
            EpisodicLogEntry::UpdateDenseVec {
                id,
                dense_vec,
                recorded_at,
            } => {
                if *recorded_at < self.last_recorded_at {
                    bail!("non-monotone update_dense_vec recorded_at");
                }
                self.last_recorded_at = *recorded_at;
                if let Some(rec) = self.records.get_mut(id) {
                    rec.dense_vec = dense_vec.clone();
                    self.dense_norms.insert(*id, l2_norm(&rec.dense_vec));
                }
            }
        }
        self.journal.push(entry);
        Ok(())
    }

    /// Append a new episode record. Assigns a strictly monotone `id`, enforces monotone
    /// `recorded_at`, normalizes `coord` to the 4D probability simplex, and updates the
    /// incremental BM25 index in O(|doc_tokens|).
    pub fn append(&mut self, mut record: EpisodeRecord) -> Result<u64> {
        let id = self.next_id;
        record.id = id;
        record.coord = normalize_simplex(record.coord);
        record.superseded_by = None;
        if record.recorded_at < self.last_recorded_at {
            bail!(
                "monotone timestamp violated: {} < {}",
                record.recorded_at,
                self.last_recorded_at
            );
        }
        let entry = EpisodicLogEntry::Append { record };
        self.persist_entry(&entry)?;
        self.apply_log_entry(entry)?;
        Ok(id)
    }

    /// Supersede `old_id` with `new_record` without deleting history.
    /// Sets `old.valid_to = Some(valid_to)` and `old.superseded_by = Some(new_id)`,
    /// appending immutable `Append` + `Supersede` entries to the JSONL log and updating
    /// the incremental BM25 index.
    pub fn supersede(
        &mut self,
        old_id: u64,
        mut new_record: EpisodeRecord,
        valid_to: u64,
    ) -> Result<u64> {
        let Some(old) = self.records.get(&old_id) else {
            bail!("cannot supersede unknown episode {old_id}");
        };
        if old.superseded_by.is_some() {
            bail!(
                "episode {old_id} was already superseded by {:?}",
                old.superseded_by
            );
        }
        if valid_to < old.valid_from {
            bail!(
                "valid_to ({valid_to}) < old.valid_from ({})",
                old.valid_from
            );
        }
        let recorded_at = new_record.recorded_at.max(self.last_recorded_at);
        new_record.recorded_at = recorded_at;
        let new_id = self.append(new_record)?;

        let sup_entry = EpisodicLogEntry::Supersede {
            old_id,
            new_id,
            valid_to,
            recorded_at,
        };
        self.persist_entry(&sup_entry)?;
        self.apply_log_entry(sup_entry)?;
        Ok(new_id)
    }

    /// Update an episode's derived neural dense embedding (arbitrary dimension `D`, e.g., 512 or 768)
    /// and append an audit entry to the JSONL journal if backed by disk.
    pub fn update_dense_vec(
        &mut self,
        episode_id: u64,
        dense_vec: Vec<f32>,
        recorded_at: u64,
    ) -> Result<()> {
        if !self.records.contains_key(&episode_id) {
            bail!("unknown episode {episode_id}");
        }
        let ts = recorded_at.max(self.last_recorded_at);
        let entry = EpisodicLogEntry::UpdateDenseVec {
            id: episode_id,
            dense_vec,
            recorded_at: ts,
        };
        self.persist_entry(&entry)?;
        self.apply_log_entry(entry)?;
        Ok(())
    }

    /// Update an episode's derived neural dense embedding in memory only (no journal append).
    pub fn set_dense_vec_in_memory(&mut self, episode_id: u64, dense_vec: Vec<f32>) -> Result<()> {
        let Some(rec) = self.records.get_mut(&episode_id) else {
            bail!("unknown episode {episode_id}");
        };
        let norm = l2_norm(&dense_vec);
        rec.dense_vec = dense_vec;
        self.dense_norms.insert(episode_id, norm);
        Ok(())
    }

    /// Record that `episode_id` has been distilled into semantic organ `organ_id`.
    pub fn mark_distilled(
        &mut self,
        episode_id: u64,
        organ_id: u64,
        recorded_at: u64,
    ) -> Result<()> {
        if !self.records.contains_key(&episode_id) {
            bail!("unknown episode {episode_id}");
        }
        let ts = recorded_at.max(self.last_recorded_at);
        let entry = EpisodicLogEntry::DistillLink {
            id: episode_id,
            organ_id,
            recorded_at: ts,
        };
        self.persist_entry(&entry)?;
        self.apply_log_entry(entry)?;
        Ok(())
    }

    /// Post-distillation hot-index pruning: archives a low-importance episode ONLY IF
    /// it has already been distilled into a semantic organ AND is not part of a supersede chain.
    /// History remains verbatim in the append-only journal.
    pub fn archive_distilled(&mut self, episode_id: u64, recorded_at: u64) -> Result<bool> {
        let Some(rec) = self.records.get(&episode_id) else {
            return Ok(false);
        };
        if rec.distilled_into.is_none() || rec.superseded_by.is_some() || rec.archived {
            return Ok(false);
        }
        let ts = recorded_at.max(self.last_recorded_at);
        let entry = EpisodicLogEntry::Archive {
            id: episode_id,
            recorded_at: ts,
        };
        self.persist_entry(&entry)?;
        self.apply_log_entry(entry)?;
        Ok(true)
    }

    pub fn len(&self) -> usize {
        self.records.len()
    }

    pub fn active_len(&self) -> usize {
        self.records.values().filter(|r| !r.archived).count()
    }

    pub fn is_empty(&self) -> bool {
        self.records.is_empty()
    }

    pub fn get(&self, id: u64) -> Option<&EpisodeRecord> {
        self.records.get(&id)
    }

    pub fn all_records(&self) -> impl Iterator<Item = &EpisodeRecord> {
        self.records.values()
    }

    pub fn journal(&self) -> &[EpisodicLogEntry] {
        &self.journal
    }

    /// Point-in-time query over world valid time (`valid_from <= t_valid < valid_to`).
    pub fn query_valid_at(&self, t_valid: u64) -> Vec<&EpisodeRecord> {
        self.records
            .values()
            .filter(|r| r.valid_from <= t_valid && r.valid_to.map_or(true, |vt| t_valid < vt))
            .collect()
    }

    /// Full bitemporal point-in-time query: returns what was believed as of transaction time
    /// `t_recorded` about world valid time `t_valid`.
    pub fn query_as_of(&self, t_valid: u64, t_recorded: u64) -> Vec<EpisodeRecord> {
        let mut snapshot: BTreeMap<u64, EpisodeRecord> = BTreeMap::new();
        for entry in &self.journal {
            match entry {
                EpisodicLogEntry::Append { record } if record.recorded_at <= t_recorded => {
                    snapshot.insert(record.id, record.clone());
                }
                EpisodicLogEntry::Supersede {
                    old_id,
                    new_id,
                    valid_to,
                    recorded_at,
                } if *recorded_at <= t_recorded => {
                    if let Some(old) = snapshot.get_mut(old_id) {
                        old.valid_to = Some(*valid_to);
                        old.superseded_by = Some(*new_id);
                    }
                }
                _ => {}
            }
        }
        snapshot
            .into_values()
            .filter(|r| r.valid_from <= t_valid && r.valid_to.map_or(true, |vt| t_valid < vt))
            .collect()
    }

    /// Multi-channel retrieval combining dense cosine, incremental BM25, 4D simplex proximity,
    /// and bounded spreading activation. Absent channels are strictly excluded and remaining active
    /// weights are renormalized to sum to 1.0 (absent channel != hidden prior).
    ///
    /// If a custom [`EpisodeScorer`] is installed via [`Self::set_scorer`], it scores candidates;
    /// otherwise standard exact 4-channel FP32 weighted fusion is used.
    pub fn retrieve(&self, query: &RetrievalQuery) -> Vec<RetrievalHit> {
        let scorer_ref = self.scorer.as_ref().map(|s| s.0.as_ref());
        self.retrieve_internal(query, scorer_ref)
    }

    /// Execute retrieval with an explicit one-shot [`EpisodeScorer`] (e.g. a Pulley Wasm module).
    pub fn retrieve_with_scorer(
        &self,
        query: &RetrievalQuery,
        scorer: &dyn EpisodeScorer,
    ) -> Vec<RetrievalHit> {
        self.retrieve_internal(query, Some(scorer))
    }

    /// Execute retrieval with a one-shot closure scorer `Fn(QueryFeatures, EpisodeFeatures) -> i32`.
    pub fn retrieve_with_fn<F>(&self, query: &RetrievalQuery, f: F) -> Vec<RetrievalHit>
    where
        F: Fn(QueryFeatures, EpisodeFeatures) -> i32,
    {
        self.retrieve_internal_fn(query, &f)
    }

    /// Fast 2-stage retrieval for expensive scorers (such as Pulley Wasm at 10k+ docs):
    /// Stage 1 pulls the top `prefilter_k` candidates using sub-ms incremental BM25 + dense fusion,
    /// Stage 2 reranks those `prefilter_k` candidates with `scorer` and truncates to `query.top_k`.
    pub fn retrieve_rerank_with_scorer(
        &self,
        query: &RetrievalQuery,
        prefilter_k: usize,
        scorer: &dyn EpisodeScorer,
    ) -> Vec<RetrievalHit> {
        if query.top_k == 0 || self.records.is_empty() {
            return Vec::new();
        }
        let mut stage1_q = query.clone();
        stage1_q.top_k = prefilter_k.max(query.top_k);
        let stage1_hits = self.retrieve_internal(&stage1_q, None);
        if stage1_hits.is_empty() {
            return Vec::new();
        }

        let query_tokens: Vec<String> = query
            .text
            .as_deref()
            .map(tokenize_text)
            .unwrap_or_default();
        let q_feats = self.build_query_features(query, &query_tokens);

        let mut reranked = Vec::with_capacity(stage1_hits.len());
        for mut hit in stage1_hits {
            if let Some(rec) = self.records.get(&hit.id) {
                let ep_feats = self.build_episode_features(rec, &hit.channels, hit.score, q_feats.query_time);
                let custom = scorer.score_episode(&q_feats, &ep_feats);
                if custom == i32::MIN {
                    continue;
                }
                hit.score = custom as f32 / 1000.0;
                reranked.push(hit);
            }
        }
        reranked.sort_by(|a, b| b.score.total_cmp(&a.score).then_with(|| a.id.cmp(&b.id)));
        reranked.truncate(query.top_k);
        reranked
    }

    fn build_query_features(&self, query: &RetrievalQuery, query_tokens: &[String]) -> QueryFeatures {
        let has_bm25 = !query_tokens.is_empty() && query.weights.bm25 > 0.0;
        let has_dense = query
            .dense_vec
            .as_deref()
            .is_some_and(|v| !v.is_empty() && l2_norm(v) > 1e-12 && query.weights.dense > 0.0);
        let has_simplex = query.coord.is_some() && query.weights.simplex > 0.0;
        let has_activation = !query.seed_ids.is_empty() && query.weights.activation > 0.0;
        let query_time = query.valid_at.unwrap_or(self.last_recorded_at);
        QueryFeatures {
            has_dense,
            has_bm25,
            has_simplex,
            has_activation,
            weight_dense_milli: to_milli(query.weights.dense),
            weight_bm25_milli: to_milli(query.weights.bm25),
            weight_simplex_milli: to_milli(query.weights.simplex),
            weight_activation_milli: to_milli(query.weights.activation),
            query_token_count: query_tokens.len() as u32,
            query_time,
        }
    }

    fn build_episode_features(
        &self,
        rec: &EpisodeRecord,
        channels: &ChannelScores,
        base_score: f32,
        query_time: u64,
    ) -> EpisodeFeatures {
        EpisodeFeatures {
            episode_id: rec.id,
            dense_milli: opt_to_milli(channels.dense),
            bm25_milli: opt_to_milli(channels.bm25),
            simplex_milli: opt_to_milli(channels.simplex),
            activation_milli: opt_to_milli(channels.activation),
            base_fusion_milli: to_milli(base_score),
            tag_strength_milli: to_milli(rec.tag_strength),
            ccs_milli: to_milli(rec.ccs),
            age_steps: query_time.saturating_sub(rec.recorded_at),
            link_count: rec.links.len() as u32,
            is_distilled: rec.distilled_into.is_some(),
        }
    }

    fn retrieve_internal(
        &self,
        query: &RetrievalQuery,
        scorer: Option<&dyn EpisodeScorer>,
    ) -> Vec<RetrievalHit> {
        match scorer {
            Some(s) => self.retrieve_internal_fn(query, &|qf, ef| s.score_episode(&qf, &ef)),
            None => self.retrieve_core(query, None),
        }
    }

    fn retrieve_internal_fn<F>(&self, query: &RetrievalQuery, f: &F) -> Vec<RetrievalHit>
    where
        F: Fn(QueryFeatures, EpisodeFeatures) -> i32,
    {
        self.retrieve_core(query, Some(f))
    }

    fn retrieve_core(
        &self,
        query: &RetrievalQuery,
        custom_scorer: Option<&dyn Fn(QueryFeatures, EpisodeFeatures) -> i32>,
    ) -> Vec<RetrievalHit> {
        if self.records.is_empty() || query.top_k == 0 {
            return Vec::new();
        }

        // Determine query-level channel availability.
        let query_tokens: Vec<String> = query
            .text
            .as_deref()
            .map(tokenize_text)
            .unwrap_or_default();
        let has_bm25_query = !query_tokens.is_empty() && query.weights.bm25 > 0.0;

        let query_dense_info = query.dense_vec.as_deref().and_then(|v| {
            let n = l2_norm(v);
            if !v.is_empty() && n > 1e-12 && query.weights.dense > 0.0 {
                Some((v, n))
            } else {
                None
            }
        });

        let query_coord = query
            .coord
            .filter(|_| query.weights.simplex > 0.0)
            .map(normalize_simplex);

        let activation_map = if !query.seed_ids.is_empty() && query.weights.activation > 0.0 {
            Some(self.bounded_activation(
                &query.seed_ids,
                query.max_activation_hops.max(1),
                query.activation_decay.clamp(0.05, 0.99),
            ))
        } else {
            None
        };

        if !has_bm25_query
            && query_dense_info.is_none()
            && query_coord.is_none()
            && activation_map.is_none()
        {
            return Vec::new();
        }

        // Check whether the candidate set is EXACTLY the incrementally indexed active set.
        let use_active_index = !query.include_archived
            && match query.valid_at {
                None => true,
                Some(t) => self.superseded_count == 0 && t >= self.max_valid_from,
            };

        if use_active_index && self.bm25.active_docs == 0 {
            return Vec::new();
        }

        // ULTRA-FAST O(postings) path: active set + BM25-only + no custom scorer!
        if use_active_index
            && has_bm25_query
            && query_dense_info.is_none()
            && query_coord.is_none()
            && activation_map.is_none()
            && custom_scorer.is_none()
        {
            let bm25_raw = self.bm25.score_active_postings(&query_tokens);
            let mut hits: Vec<RetrievalHit> = Vec::with_capacity(bm25_raw.len().max(query.top_k));
            for (&doc_id, &raw) in &bm25_raw {
                let s = if raw <= 0.0 { 0.0 } else { raw / (raw + 1.0) };
                hits.push(RetrievalHit {
                    id: doc_id,
                    score: s,
                    channels: ChannelScores {
                        dense: None,
                        bm25: Some(s),
                        simplex: None,
                        activation: None,
                        effective_weights: [0.0, 1.0, 0.0, 0.0],
                    },
                });
            }

            // If fewer than top_k docs matched any query term, preserve exact parity with the
            // full scan by filling remaining slots with lowest-id active docs at score 0.0.
            if hits.len() < query.top_k && hits.len() < self.bm25.active_docs {
                for (&id, rec) in &self.records {
                    if rec.archived || rec.valid_to.is_some() || bm25_raw.contains_key(&id) {
                        continue;
                    }
                    hits.push(RetrievalHit {
                        id,
                        score: 0.0,
                        channels: ChannelScores {
                            dense: None,
                            bm25: Some(0.0),
                            simplex: None,
                            activation: None,
                            effective_weights: [0.0, 1.0, 0.0, 0.0],
                        },
                    });
                    if hits.len() >= query.top_k {
                        break;
                    }
                }
            }

            hits.sort_by(|a, b| b.score.total_cmp(&a.score).then_with(|| a.id.cmp(&b.id)));
            hits.truncate(query.top_k);
            return hits;
        }

        // General path: gather candidates (either active set or historical filter).
        let q_feats = custom_scorer.map(|_| self.build_query_features(query, &query_tokens));

        let bm25_raw_map: Option<HashMap<u64, f32>> = if has_bm25_query {
            if use_active_index {
                Some(self.bm25.score_active_postings(&query_tokens))
            } else {
                let cand_ids: Vec<u64> = self
                    .records
                    .values()
                    .filter(|r| Self::matches_temporal_filter(r, query))
                    .map(|r| r.id)
                    .collect();
                if cand_ids.is_empty() {
                    return Vec::new();
                }
                Some(self.bm25.score_subset(&cand_ids, &query_tokens))
            }
        } else {
            None
        };

        let mut hits = Vec::with_capacity(if use_active_index {
            self.bm25.active_docs.min(1024)
        } else {
            self.records.len().min(1024)
        });

        for rec in self.records.values() {
            if use_active_index {
                if rec.archived || rec.valid_to.is_some() {
                    continue;
                }
            } else if !Self::matches_temporal_filter(rec, query) {
                continue;
            }

            let dense_score = query_dense_info.and_then(|(qv, qnorm)| {
                if rec.dense_vec.len() == qv.len() {
                    let rnorm = self
                        .dense_norms
                        .get(&rec.id)
                        .copied()
                        .unwrap_or_else(|| l2_norm(&rec.dense_vec));
                    if rnorm > 1e-12 {
                        let dot: f32 = qv
                            .iter()
                            .zip(rec.dense_vec.iter())
                            .map(|(x, y)| x * y)
                            .sum();
                        let cos = (dot / (qnorm * rnorm)).clamp(-1.0, 1.0);
                        Some(((cos + 1.0) * 0.5).clamp(0.0, 1.0))
                    } else {
                        None
                    }
                } else {
                    None
                }
            });

            let bm25_score = bm25_raw_map.as_ref().map(|m| {
                let raw = m.get(&rec.id).copied().unwrap_or(0.0);
                if raw <= 0.0 { 0.0 } else { raw / (raw + 1.0) }
            });

            let simplex_score = query_coord.map(|qc| {
                let l1: f32 = qc
                    .iter()
                    .zip(rec.coord.iter())
                    .map(|(a, b)| (a - b).abs())
                    .sum();
                (1.0 - 0.5 * l1).clamp(0.0, 1.0)
            });

            let activation_score = activation_map
                .as_ref()
                .map(|m| m.get(&rec.id).copied().unwrap_or(0.0).clamp(0.0, 1.0));

            let raw_w = [
                if dense_score.is_some() {
                    query.weights.dense.max(0.0)
                } else {
                    0.0
                },
                if bm25_score.is_some() {
                    query.weights.bm25.max(0.0)
                } else {
                    0.0
                },
                if simplex_score.is_some() {
                    query.weights.simplex.max(0.0)
                } else {
                    0.0
                },
                if activation_score.is_some() {
                    query.weights.activation.max(0.0)
                } else {
                    0.0
                },
            ];
            let weight_sum: f32 = raw_w.iter().sum();
            if weight_sum <= 1e-12 {
                // Zero present channels for this candidate: never fabricate a hidden prior!
                continue;
            }

            let eff = [
                raw_w[0] / weight_sum,
                raw_w[1] / weight_sum,
                raw_w[2] / weight_sum,
                raw_w[3] / weight_sum,
            ];
            let base_score = eff[0] * dense_score.unwrap_or(0.0)
                + eff[1] * bm25_score.unwrap_or(0.0)
                + eff[2] * simplex_score.unwrap_or(0.0)
                + eff[3] * activation_score.unwrap_or(0.0);

            let channels = ChannelScores {
                dense: dense_score,
                bm25: bm25_score,
                simplex: simplex_score,
                activation: activation_score,
                effective_weights: eff,
            };

            let final_score = if let (Some(scorer_fn), Some(qf)) = (custom_scorer, q_feats) {
                let ef = self.build_episode_features(rec, &channels, base_score, qf.query_time);
                let s = scorer_fn(qf, ef);
                if s == i32::MIN {
                    continue;
                }
                s as f32 / 1000.0
            } else {
                base_score
            };

            hits.push(RetrievalHit {
                id: rec.id,
                score: final_score,
                channels,
            });
        }

        hits.sort_by(|a, b| b.score.total_cmp(&a.score).then_with(|| a.id.cmp(&b.id)));
        hits.truncate(query.top_k);
        hits
    }

    #[inline]
    fn matches_temporal_filter(r: &EpisodeRecord, query: &RetrievalQuery) -> bool {
        if !query.include_archived && r.archived {
            return false;
        }
        match query.valid_at {
            Some(t) => r.valid_from <= t && r.valid_to.map_or(true, |vt| t < vt),
            None => r.valid_to.is_none(),
        }
    }

    /// Bounded multi-hop spreading activation over associative `links`.
    fn bounded_activation(
        &self,
        seeds: &[u64],
        max_hops: usize,
        decay: f32,
    ) -> HashMap<u64, f32> {
        let mut act: HashMap<u64, f32> = HashMap::new();
        let mut frontier: Vec<(u64, f32)> = Vec::new();
        for &s in seeds {
            if self.records.contains_key(&s) {
                act.insert(s, 1.0);
                frontier.push((s, 1.0));
            }
        }
        for _hop in 0..max_hops {
            let mut next_frontier: HashMap<u64, f32> = HashMap::new();
            for (node_id, energy) in frontier {
                if let Some(rec) = self.records.get(&node_id) {
                    for &(nbr, w) in &rec.links {
                        if !self.records.contains_key(&nbr) {
                            continue;
                        }
                        let propagated = (energy * decay * w.clamp(0.0, 1.0)).clamp(0.0, 1.0);
                        if propagated > 1e-4 {
                            let entry = next_frontier.entry(nbr).or_insert(0.0);
                            *entry = (*entry + propagated).min(1.0);
                        }
                    }
                }
            }
            if next_frontier.is_empty() {
                break;
            }
            frontier = Vec::with_capacity(next_frontier.len());
            for (nid, val) in next_frontier {
                let slot = act.entry(nid).or_insert(0.0);
                let prev = *slot;
                *slot = (*slot + val).min(1.0);
                if *slot > prev + 1e-4 {
                    frontier.push((nid, val));
                }
            }
        }
        act
    }
}

pub(crate) fn tokenize_text(text: &str) -> Vec<String> {
    text.split(|c: char| !c.is_alphanumeric() && c != '_')
        .filter(|s| !s.is_empty())
        .map(|s| s.to_ascii_lowercase())
        .collect()
}

pub(crate) fn tokenize_to_tf(text: &str) -> (HashMap<String, u32>, u32) {
    let mut tf: HashMap<String, u32> = HashMap::new();
    let mut len = 0u32;
    for tok in text
        .split(|c: char| !c.is_alphanumeric() && c != '_')
        .filter(|s| !s.is_empty())
    {
        let low = tok.to_ascii_lowercase();
        *tf.entry(low).or_insert(0) += 1;
        len += 1;
    }
    (tf, len)
}

pub(crate) fn l2_norm(v: &[f32]) -> f32 {
    v.iter().map(|x| x * x).sum::<f32>().sqrt()
}

pub(crate) fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }
    let na = l2_norm(a);
    let nb = l2_norm(b);
    if na <= 1e-12 || nb <= 1e-12 {
        return 0.0;
    }
    let dot: f32 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
    (dot / (na * nb)).clamp(-1.0, 1.0)
}
