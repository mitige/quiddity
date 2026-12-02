//! Zero-network local Retrieval-Augmented Generation (`LocalRagEngine`) combining:
//! 1. Live mutable bitemporal [`EpisodicStore`] (haec's own experiences, verified Rust solutions,
//!    reflections — honoring any mounted Loop 4 Pulley [`crate::EpisodeScorer`]), and
//! 2. One or more read-only local [`KnowledgePartition`]s loaded from JSONL files (Rust
//!    `core`/`alloc`/`std` manuals, compiler error diagnostics, and scanned `marrow` crate APIs).
//!
//! Designed for native `<retrieve>...</retrieve>` -> inert `<result>...</result>` tool turns
//! with strict byte & token budgets and graceful BM25 fallback when neural embeddings are absent
//! or dimension-mismatched.

use crate::episodic::{
    ChannelWeights, EpisodicStore, RetrievalQuery, l2_norm, tokenize_text, tokenize_to_tf,
};
use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, Write};
use std::path::Path;

/// One immutable knowledge document in a read-only local knowledge partition.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KnowledgeDoc {
    pub id: String,
    pub title: String,
    pub category: String,
    #[serde(default)]
    pub tags: Vec<String>,
    pub text: String,
    /// Optional neural hidden-state dense embedding of arbitrary dimension `D` (e.g. 512 or 768).
    #[serde(default)]
    pub dense_vec: Vec<f32>,
    /// Optional provenance metadata (e.g. `"builtin:rust_errors:E0382"` or `"crates/marrow-token/src/lib.rs:L12"`).
    #[serde(default)]
    pub provenance: Option<String>,
}

/// Read-only local knowledge partition with an incremental BM25 inverted index and optional
/// arbitrary-dimension neural dense embeddings.
#[derive(Debug, Clone)]
pub struct KnowledgePartition {
    name: String,
    docs: Vec<KnowledgeDoc>,
    id_to_idx: HashMap<String, usize>,
    dense_norms: Vec<f32>,
    /// Inverted postings: `term -> { doc_idx -> tf }`.
    postings: HashMap<String, HashMap<usize, u32>>,
    df: HashMap<String, u32>,
    doc_len: Vec<u32>,
    total_doc_len: u64,
    nonempty_dense_count: usize,
}

impl KnowledgePartition {
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            docs: Vec::new(),
            id_to_idx: HashMap::new(),
            dense_norms: Vec::new(),
            postings: HashMap::new(),
            df: HashMap::new(),
            doc_len: Vec::new(),
            total_doc_len: 0,
            nonempty_dense_count: 0,
        }
    }

    pub fn from_docs(name: impl Into<String>, docs: Vec<KnowledgeDoc>) -> Self {
        let mut part = Self::new(name);
        for d in docs {
            part.add_doc(d);
        }
        part
    }

    /// Stream-load a read-only knowledge partition from a local JSONL file (zero network).
    pub fn from_jsonl(name: impl Into<String>, path: impl AsRef<Path>) -> Result<Self> {
        let file = File::open(path.as_ref())
            .with_context(|| format!("failed to open knowledge jsonl {:?}", path.as_ref()))?;
        let reader = BufReader::new(file);
        let mut part = Self::new(name);
        for (line_idx, line_res) in reader.lines().enumerate() {
            let line = line_res?;
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let doc: KnowledgeDoc = serde_json::from_str(trimmed).with_context(|| {
                format!(
                    "malformed knowledge doc in {:?} at line {}",
                    path.as_ref(),
                    line_idx + 1
                )
            })?;
            part.add_doc(doc);
        }
        Ok(part)
    }

    /// Persist this knowledge partition to a local JSONL file.
    pub fn save_jsonl(&self, path: impl AsRef<Path>) -> Result<()> {
        if let Some(parent) = path.as_ref().parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }
        let mut file = File::create(path.as_ref())?;
        for doc in &self.docs {
            serde_json::to_writer(&mut file, doc)?;
            writeln!(file)?;
        }
        file.flush()?;
        Ok(())
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn len(&self) -> usize {
        self.docs.len()
    }

    pub fn is_empty(&self) -> bool {
        self.docs.is_empty()
    }

    pub fn docs(&self) -> &[KnowledgeDoc] {
        &self.docs
    }

    pub fn get(&self, doc_id: &str) -> Option<&KnowledgeDoc> {
        self.id_to_idx.get(doc_id).map(|&i| &self.docs[i])
    }

    /// Incrementally index a new document into this partition.
    pub fn add_doc(&mut self, doc: KnowledgeDoc) {
        let idx = self.docs.len();
        // Index title (2x weight), category, tags (2x weight), and text cleanly in BM25.
        let mut combined =
            String::with_capacity(doc.title.len() * 2 + doc.category.len() + doc.text.len() + 32);
        combined.push_str(&doc.title);
        combined.push(' ');
        combined.push_str(&doc.title);
        combined.push(' ');
        combined.push_str(&doc.category);
        for tag in &doc.tags {
            combined.push(' ');
            combined.push_str(tag);
            combined.push(' ');
            combined.push_str(tag);
        }
        combined.push(' ');
        combined.push_str(&doc.text);

        let (tf_map, dl) = tokenize_to_tf(&combined);
        for (term, tf) in tf_map {
            *self.df.entry(term.clone()).or_insert(0) += 1;
            self.postings.entry(term).or_default().insert(idx, tf);
        }
        self.doc_len.push(dl);
        self.total_doc_len += dl as u64;

        let norm = l2_norm(&doc.dense_vec);
        if norm > 1e-12 {
            self.nonempty_dense_count += 1;
        }
        self.dense_norms.push(norm);
        self.id_to_idx.insert(doc.id.clone(), idx);
        self.docs.push(doc);
    }

    /// Update a document's neural dense embedding (arbitrary dimension `D`, e.g., 512 or 768).
    /// Returns `true` if `doc_id` existed.
    pub fn update_dense_vec(&mut self, doc_id: &str, dense_vec: Vec<f32>) -> bool {
        let Some(&idx) = self.id_to_idx.get(doc_id) else {
            return false;
        };
        let prev_nonempty = self.dense_norms[idx] > 1e-12;
        let new_norm = l2_norm(&dense_vec);
        let now_nonempty = new_norm > 1e-12;
        if !prev_nonempty && now_nonempty {
            self.nonempty_dense_count += 1;
        } else if prev_nonempty && !now_nonempty {
            self.nonempty_dense_count = self.nonempty_dense_count.saturating_sub(1);
        }
        self.docs[idx].dense_vec = dense_vec;
        self.dense_norms[idx] = new_norm;
        true
    }

    /// Batch update neural dense embeddings by internal document index.
    pub fn update_dense_vecs_by_index(&mut self, updates: &[(usize, Vec<f32>)]) {
        for (idx, vec) in updates {
            if *idx < self.docs.len() {
                let prev_nonempty = self.dense_norms[*idx] > 1e-12;
                let new_norm = l2_norm(vec);
                let now_nonempty = new_norm > 1e-12;
                if !prev_nonempty && now_nonempty {
                    self.nonempty_dense_count += 1;
                } else if prev_nonempty && !now_nonempty {
                    self.nonempty_dense_count = self.nonempty_dense_count.saturating_sub(1);
                }
                self.docs[*idx].dense_vec = vec.clone();
                self.dense_norms[*idx] = new_norm;
            }
        }
    }

    /// Retrieve top-`k` hits combining incremental BM25 and optional dense cosine similarity.
    /// Gracefully falls back to BM25 whenever `query_dense` is `None`/zero or a doc's `dense_vec`
    /// is empty or dimension-mismatched (absent channel != hidden prior).
    pub fn retrieve(
        &self,
        query_text: &str,
        query_dense: Option<&[f32]>,
        categories: &[String],
        top_k: usize,
        bm25_weight: f32,
        dense_weight: f32,
    ) -> Vec<RagHit> {
        if self.docs.is_empty() || top_k == 0 {
            return Vec::new();
        }
        let query_tokens = tokenize_text(query_text);
        let has_bm25 = !query_tokens.is_empty() && bm25_weight > 0.0;
        let query_dense_info = query_dense.and_then(|v| {
            let n = l2_norm(v);
            if !v.is_empty() && n > 1e-12 && dense_weight > 0.0 && self.nonempty_dense_count > 0 {
                Some((v, n))
            } else {
                None
            }
        });

        if !has_bm25 && query_dense_info.is_none() {
            return Vec::new();
        }

        // Accumulate incremental BM25 raw scores via postings lists.
        let mut bm25_raw: HashMap<usize, f32> = HashMap::new();
        if has_bm25 {
            let k1 = 1.5f32;
            let b = 0.75f32;
            let n_docs = self.docs.len().max(1) as f32;
            let avg_dl = (self.total_doc_len as f32 / n_docs).max(1.0);
            for qt in &query_tokens {
                let Some(posting) = self.postings.get(qt) else {
                    continue;
                };
                let df = *self.df.get(qt).unwrap_or(&0) as f32;
                let idf = ((n_docs - df + 0.5) / (df + 0.5) + 1.0).ln();
                for (&doc_idx, &tf_u32) in posting {
                    let tf = tf_u32 as f32;
                    let dl = self.doc_len[doc_idx] as f32;
                    let denom = tf + k1 * (1.0 - b + b * dl / avg_dl);
                    let contrib = idf * (tf * (k1 + 1.0)) / denom.max(1e-6);
                    *bm25_raw.entry(doc_idx).or_insert(0.0) += contrib;
                }
            }
        }

        let cat_matches = |doc: &KnowledgeDoc| -> bool {
            categories.is_empty()
                || categories
                    .iter()
                    .any(|c| c.eq_ignore_ascii_case(&doc.category))
        };

        let mut hits: Vec<RagHit> = Vec::new();

        // Fast postings-only path when no dense scoring can occur.
        if query_dense_info.is_none() {
            for (idx, raw) in bm25_raw {
                let doc = &self.docs[idx];
                if !cat_matches(doc) || raw <= 0.0 {
                    continue;
                }
                let s = raw / (raw + 1.0);
                hits.push(RagHit {
                    source: RagSource::Knowledge {
                        partition: self.name.clone(),
                        doc_id: doc.id.clone(),
                        category: doc.category.clone(),
                    },
                    title: doc.title.clone(),
                    text: doc.text.clone(),
                    score: s,
                    bm25_score: Some(s),
                    dense_score: None,
                    provenance: doc.provenance.clone(),
                });
            }
        } else {
            // Hybrid BM25 + dense scan with strict absent-channel renormalization.
            let (qv, qnorm) = query_dense_info.unwrap();
            for (idx, doc) in self.docs.iter().enumerate() {
                if !cat_matches(doc) {
                    continue;
                }
                let raw = bm25_raw.get(&idx).copied().unwrap_or(0.0);
                let bm25_s = if has_bm25 && raw > 0.0 {
                    Some(raw / (raw + 1.0))
                } else if has_bm25 {
                    Some(0.0)
                } else {
                    None
                };
                let dense_s = if doc.dense_vec.len() == qv.len() && self.dense_norms[idx] > 1e-12 {
                    let dot: f32 = qv
                        .iter()
                        .zip(doc.dense_vec.iter())
                        .map(|(x, y)| x * y)
                        .sum();
                    let cos = (dot / (qnorm * self.dense_norms[idx])).clamp(-1.0, 1.0);
                    Some(((cos + 1.0) * 0.5).clamp(0.0, 1.0))
                } else {
                    None
                };

                // Skip docs that neither matched BM25 nor had a valid matching-dim dense embedding.
                if dense_s.is_none() && bm25_s.unwrap_or(0.0) <= 0.0 {
                    continue;
                }

                let wb = if bm25_s.is_some() {
                    bm25_weight.max(0.0)
                } else {
                    0.0
                };
                let wd = if dense_s.is_some() {
                    dense_weight.max(0.0)
                } else {
                    0.0
                };
                let wsum = wb + wd;
                if wsum <= 1e-12 {
                    continue;
                }
                let score =
                    (wb / wsum) * bm25_s.unwrap_or(0.0) + (wd / wsum) * dense_s.unwrap_or(0.0);

                hits.push(RagHit {
                    source: RagSource::Knowledge {
                        partition: self.name.clone(),
                        doc_id: doc.id.clone(),
                        category: doc.category.clone(),
                    },
                    title: doc.title.clone(),
                    text: doc.text.clone(),
                    score,
                    bm25_score: bm25_s,
                    dense_score: dense_s,
                    provenance: doc.provenance.clone(),
                });
            }
        }

        hits.sort_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then_with(|| a.title.cmp(&b.title))
        });
        hits.truncate(top_k);
        hits
    }
}

/// Origin of a retrieved RAG snippet.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum RagSource {
    Episodic {
        episode_id: u64,
    },
    Knowledge {
        partition: String,
        doc_id: String,
        category: String,
    },
}

/// One ranked retrieval hit from [`LocalRagEngine`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RagHit {
    pub source: RagSource,
    pub title: String,
    pub text: String,
    pub score: f32,
    pub bm25_score: Option<f32>,
    pub dense_score: Option<f32>,
    pub provenance: Option<String>,
}

/// Query configuration for [`LocalRagEngine`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RagQuery {
    pub text: String,
    pub dense_vec: Option<Vec<f32>>,
    pub top_k: usize,
    pub include_episodic: bool,
    pub include_knowledge: bool,
    pub bm25_weight: f32,
    pub dense_weight: f32,
    /// Optional category filter for knowledge partitions (empty = all categories).
    pub categories: Vec<String>,
    /// Strict byte budget for formatted `<result>...</result>` blocks.
    pub max_result_bytes: usize,
    /// Strict token budget when formatting with a tokenizer callback.
    pub max_result_tokens: usize,
}

impl Default for RagQuery {
    fn default() -> Self {
        Self {
            text: String::new(),
            dense_vec: None,
            top_k: 4,
            include_episodic: true,
            include_knowledge: true,
            bm25_weight: 0.55,
            dense_weight: 0.45,
            categories: Vec::new(),
            max_result_bytes: 1024,
            max_result_tokens: 256,
        }
    }
}

/// Zero-network local RAG engine fusing mutable [`EpisodicStore`] with read-only
/// [`KnowledgePartition`]s and producing strictly budgeted, inert `<result>...</result>` blocks.
#[derive(Debug, Clone, Default)]
pub struct LocalRagEngine {
    pub episodic: EpisodicStore,
    partitions: Vec<KnowledgePartition>,
}

impl LocalRagEngine {
    pub fn new(episodic: EpisodicStore) -> Self {
        Self {
            episodic,
            partitions: Vec::new(),
        }
    }

    pub fn with_partition(mut self, partition: KnowledgePartition) -> Self {
        self.partitions.push(partition);
        self
    }

    pub fn add_partition(&mut self, partition: KnowledgePartition) {
        self.partitions.push(partition);
    }

    /// Load a read-only knowledge partition from a local JSONL file (zero network).
    pub fn load_partition_jsonl(
        &mut self,
        name: impl Into<String>,
        path: impl AsRef<Path>,
    ) -> Result<usize> {
        let part = KnowledgePartition::from_jsonl(name, path)?;
        let n = part.len();
        self.partitions.push(part);
        Ok(n)
    }

    pub fn partitions(&self) -> &[KnowledgePartition] {
        &self.partitions
    }

    pub fn partition_mut(&mut self, name: &str) -> Option<&mut KnowledgePartition> {
        self.partitions.iter_mut().find(|p| p.name() == name)
    }

    /// Update an episode's neural dense embedding (arbitrary dim `D`, persisted to JSONL if backed).
    pub fn update_episode_dense_vec(
        &mut self,
        episode_id: u64,
        dense_vec: Vec<f32>,
        recorded_at: u64,
    ) -> Result<()> {
        self.episodic
            .update_dense_vec(episode_id, dense_vec, recorded_at)
    }

    /// Update an episode's neural dense embedding in memory only.
    pub fn set_episode_dense_vec_in_memory(
        &mut self,
        episode_id: u64,
        dense_vec: Vec<f32>,
    ) -> Result<()> {
        self.episodic.set_dense_vec_in_memory(episode_id, dense_vec)
    }

    /// Update a knowledge document's neural dense embedding (arbitrary dim `D`, e.g., 512 or 768).
    pub fn update_knowledge_dense_vec(
        &mut self,
        partition_name: &str,
        doc_id: &str,
        dense_vec: Vec<f32>,
    ) -> bool {
        self.partition_mut(partition_name)
            .is_some_and(|p| p.update_dense_vec(doc_id, dense_vec))
    }

    /// Retrieve ranked hits across both live [`EpisodicStore`] (honoring any installed
    /// [`crate::EpisodeScorer`] / Pulley hook) and all read-only [`KnowledgePartition`]s.
    pub fn retrieve(&self, query: &RagQuery) -> Vec<RagHit> {
        if query.top_k == 0 {
            return Vec::new();
        }
        let mut merged: Vec<RagHit> = Vec::new();

        if query.include_episodic && !self.episodic.is_empty() {
            let trimmed = query.text.trim();
            let ep_q = RetrievalQuery {
                text: if trimmed.is_empty() {
                    None
                } else {
                    Some(trimmed.to_string())
                },
                dense_vec: query.dense_vec.clone(),
                coord: None,
                seed_ids: Vec::new(),
                valid_at: None,
                include_archived: false,
                top_k: query.top_k,
                weights: ChannelWeights {
                    dense: query.dense_weight,
                    bm25: query.bm25_weight,
                    simplex: 0.0,
                    activation: 0.0,
                },
                ..Default::default()
            };
            for hit in self.episodic.retrieve(&ep_q) {
                // Skip zero-match filler hits unless a custom scorer explicitly scored them > 0.
                if hit.score <= 0.0 {
                    continue;
                }
                if let Some(rec) = self.episodic.get(hit.id) {
                    merged.push(RagHit {
                        source: RagSource::Episodic { episode_id: rec.id },
                        title: format!("episode#{}", rec.id),
                        text: rec.text.clone(),
                        score: hit.score,
                        bm25_score: hit.channels.bm25,
                        dense_score: hit.channels.dense,
                        provenance: Some(format!("episodic:id={}:t={}", rec.id, rec.recorded_at)),
                    });
                }
            }
        }

        if query.include_knowledge {
            for part in &self.partitions {
                let phits = part.retrieve(
                    &query.text,
                    query.dense_vec.as_deref(),
                    &query.categories,
                    query.top_k,
                    query.bm25_weight,
                    query.dense_weight,
                );
                merged.extend(phits);
            }
        }

        merged.sort_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then_with(|| a.title.cmp(&b.title))
        });
        merged.truncate(query.top_k);
        merged
    }

    /// Format retrieval hits into a strictly byte-bounded, sanitized inert `<result>...</result>` block.
    ///
    /// Guarantees:
    /// - Always wrapped in `<result>` ... `</result>`.
    /// - Strictly `out.len() <= max_bytes` (for any `max_bytes >= 17`).
    /// - Strips ANSI/control/BiDi characters and defangs embedded special tags so retrieved text
    ///   can NEVER break out of `<result>...</result>` or spoof `<system>`/`<assistant>` turns.
    pub fn format_result_block(&self, hits: &[RagHit], max_bytes: usize) -> String {
        const OPEN: &str = "<result>";
        const CLOSE: &str = "</result>";
        let min_len = OPEN.len() + CLOSE.len();
        if max_bytes <= min_len {
            return format!("{OPEN}{CLOSE}");
        }
        let body_budget = max_bytes - min_len;
        let body = format_hits_body(hits, body_budget);
        format!("{OPEN}{body}{CLOSE}")
    }

    /// Format retrieval hits into an inert `<result>...</result>` block honoring BOTH a strict
    /// byte budget AND a strict token budget computed by `count_tokens` (e.g. `|s| tok.encode_with_specials(s).len()`).
    pub fn format_result_block_with_token_budget<F>(
        &self,
        hits: &[RagHit],
        max_bytes: usize,
        max_tokens: usize,
        count_tokens: F,
    ) -> String
    where
        F: Fn(&str) -> usize,
    {
        const OPEN: &str = "<result>";
        const CLOSE: &str = "</result>";
        let min_len = OPEN.len() + CLOSE.len();
        let empty = format!("{OPEN}{CLOSE}");
        if max_bytes <= min_len || max_tokens == 0 || count_tokens(&empty) > max_tokens {
            return empty;
        }

        let full = self.format_result_block(hits, max_bytes);
        if count_tokens(&full) <= max_tokens {
            return full;
        }

        // Binary-search the largest body byte prefix (on UTF-8 char boundaries) fitting max_tokens.
        let body = &full[OPEN.len()..full.len() - CLOSE.len()];
        let mut lo = 0usize;
        let mut hi = body.len();
        let mut best = empty;

        while lo < hi {
            let mid = lo + (hi - lo).div_ceil(2);
            let cut = floor_char_boundary(body, mid);
            let candidate = if cut < body.len() && cut >= 3 {
                let cut_el = floor_char_boundary(body, cut.saturating_sub(3));
                format!("{OPEN}{}...{CLOSE}", &body[..cut_el])
            } else {
                format!("{OPEN}{}{CLOSE}", &body[..cut])
            };
            if candidate.len() <= max_bytes && count_tokens(&candidate) <= max_tokens {
                best = candidate;
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
        best
    }

    /// End-to-end `<retrieve>...</retrieve>` tool-turn executor returning `(hits, "<result>...</result>")`.
    pub fn execute_retrieve_turn(
        &self,
        raw_retrieve: &str,
        query_dense: Option<&[f32]>,
        top_k: usize,
        max_bytes: usize,
    ) -> (Vec<RagHit>, String) {
        let cleaned = strip_retrieve_tags(raw_retrieve);
        let q = RagQuery {
            text: cleaned.to_string(),
            dense_vec: query_dense.map(|v| v.to_vec()),
            top_k,
            max_result_bytes: max_bytes,
            ..Default::default()
        };
        let hits = self.retrieve(&q);
        let block = self.format_result_block(&hits, max_bytes);
        (hits, block)
    }

    /// End-to-end `<retrieve>...</retrieve>` tool-turn executor with both byte and token budgets.
    pub fn execute_retrieve_turn_with_token_budget<F>(
        &self,
        raw_retrieve: &str,
        query_dense: Option<&[f32]>,
        top_k: usize,
        max_bytes: usize,
        max_tokens: usize,
        count_tokens: F,
    ) -> (Vec<RagHit>, String)
    where
        F: Fn(&str) -> usize,
    {
        let cleaned = strip_retrieve_tags(raw_retrieve);
        let q = RagQuery {
            text: cleaned.to_string(),
            dense_vec: query_dense.map(|v| v.to_vec()),
            top_k,
            max_result_bytes: max_bytes,
            max_result_tokens: max_tokens,
            ..Default::default()
        };
        let hits = self.retrieve(&q);
        let block =
            self.format_result_block_with_token_budget(&hits, max_bytes, max_tokens, count_tokens);
        (hits, block)
    }
}

fn strip_retrieve_tags(raw: &str) -> &str {
    let mut s = raw.trim();
    if let Some(rest) = s.strip_prefix("<retrieve>") {
        s = rest;
    }
    if let Some(rest) = s.strip_suffix("</retrieve>") {
        s = rest;
    }
    s.trim()
}

fn floor_char_boundary(s: &str, mut idx: usize) -> usize {
    if idx >= s.len() {
        return s.len();
    }
    while idx > 0 && !s.is_char_boundary(idx) {
        idx -= 1;
    }
    idx
}

/// Control tags that MUST be defanged inside inert `<result>...</result>` snippets.
const DEFANG_TAGS: &[&str] = &[
    "<pad>",
    "<bos>",
    "<eos>",
    "<scene>",
    "<parent>",
    "<child>",
    "<code_mode>",
    "<unk>",
    "<system>",
    "<user>",
    "<assistant>",
    "<think>",
    "</think>",
    "<retrieve>",
    "</retrieve>",
    "<result>",
    "</result>",
    "<code>",
    "</code>",
    "<err>",
    "</err>",
    "<refuse>",
    "<sep>",
    "<eot>",
];

/// Sanitize arbitrary retrieved text so it is strictly inert data inside `<result>...</result>`:
/// strips ANSI escape sequences, C0/C1 control chars (keeping `\n` and `\t`), BiDi override chars,
/// and defangs any embedded special control/tool tags.
pub fn sanitize_inert_snippet(raw: &str) -> String {
    let mut cleaned = String::with_capacity(raw.len());
    let mut chars = raw.chars().peekable();
    while let Some(c) = chars.next() {
        // Strip ANSI escape sequences: CSI (`\x1b[...`) and OSC (`\x1b]...`)
        if c == '\x1b' {
            match chars.peek().copied() {
                Some('[') => {
                    chars.next();
                    while let Some(nc) = chars.next() {
                        if ('@'..='~').contains(&nc) {
                            break;
                        }
                    }
                }
                Some(']') => {
                    chars.next();
                    while let Some(nc) = chars.next() {
                        if nc == '\x07' {
                            break;
                        }
                        if nc == '\x1b' && chars.peek() == Some(&'\\') {
                            chars.next();
                            break;
                        }
                    }
                }
                _ => {}
            }
            continue;
        }
        // Strip C0/C1 control characters (except \n, \t) and BiDi overrides
        let cp = c as u32;
        let is_bidi = matches!(
            cp,
            0x202A..=0x202E | 0x2066..=0x2069 | 0x200E | 0x200F | 0x061C
        );
        let is_ctrl = (cp < 0x20 && c != '\n' && c != '\t') || (0x7F..=0x9F).contains(&cp);
        if is_bidi || is_ctrl {
            continue;
        }
        cleaned.push(c);
    }

    // Defang special control tags case-insensitively (`<tag>` -> `[tag]`).
    let lower = cleaned.to_ascii_lowercase();
    let mut out = String::with_capacity(cleaned.len());
    let mut i = 0usize;
    let bytes = lower.as_bytes();
    while i < cleaned.len() {
        if bytes[i] == b'<' {
            let mut found_len = 0usize;
            for &tag in DEFANG_TAGS {
                if lower[i..].starts_with(tag) {
                    found_len = tag.len();
                    break;
                }
            }
            if found_len > 0 {
                out.push('[');
                out.push_str(&cleaned[i + 1..i + found_len - 1]);
                out.push(']');
                i += found_len;
                continue;
            }
        }
        let ch = cleaned[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

fn format_hits_body(hits: &[RagHit], body_budget: usize) -> String {
    if hits.is_empty() || body_budget == 0 {
        return String::new();
    }
    let mut body = String::with_capacity(body_budget.min(1024));
    for (idx, hit) in hits.iter().enumerate() {
        let src_tag = match &hit.source {
            RagSource::Episodic { episode_id } => format!("ep:{episode_id}"),
            RagSource::Knowledge {
                partition,
                category,
                ..
            } => format!("{partition}/{category}"),
        };
        let title = sanitize_inert_snippet(&hit.title);
        let text = sanitize_inert_snippet(&hit.text);
        let prefix = if idx == 0 { "" } else { "\n" };
        let entry = format!("{prefix}[{src_tag} | {title}] {text}");

        if body.len() + entry.len() <= body_budget {
            body.push_str(&entry);
        } else {
            let rem = body_budget.saturating_sub(body.len());
            if rem >= 8 {
                let cut = floor_char_boundary(&entry, rem.saturating_sub(3));
                body.push_str(&entry[..cut]);
                body.push_str("...");
            }
            break;
        }
    }
    body
}

// ---------------------------------------------------------------------------
// Zero-Network Builtin Rust + Marrow Local Knowledge Base Builder
// ---------------------------------------------------------------------------

fn kb_doc(
    id: &str,
    title: &str,
    category: &str,
    tags: &[&str],
    text: &str,
    provenance: &str,
) -> KnowledgeDoc {
    KnowledgeDoc {
        id: id.to_string(),
        title: title.to_string(),
        category: category.to_string(),
        tags: tags.iter().map(|s| s.to_string()).collect(),
        text: text.to_string(),
        dense_vec: Vec::new(),
        provenance: Some(provenance.to_string()),
    }
}

/// Curated, zero-network local Rust `core`/`alloc`/`std` API + compiler error manual +
/// `#![no_std]` `wasm32` `cradle` rules, strictly provenance-tagged.
pub fn build_builtin_rust_kb() -> Vec<KnowledgeDoc> {
    vec![
        // --- Core / #![no_std] arithmetic & edge cases ---
        kb_doc(
            "rust:core:checked_arith",
            "Checked, saturating, and wrapping integer arithmetic",
            "rust_core",
            &[
                "i32",
                "i64",
                "u64",
                "overflow",
                "checked_add",
                "saturating_sub",
                "wrapping_mul",
                "no_std",
            ],
            "Avoid overflow panics and i32::MIN traps using checked_add/checked_sub/checked_mul/checked_div/checked_neg, saturating_add/saturating_sub, wrapping_add/wrapping_mul, and overflowing_add. Warning: (-i32::MIN) and (i32::MIN / -1) overflow; use wrapping_neg(), saturating_abs(), or widen to i64 first. For Euclidean modulo always >= 0, use x.rem_euclid(m) and x.div_euclid(m).",
            "builtin:rust_core:arithmetic",
        ),
        kb_doc(
            "rust:core:bit_ops",
            "Bit manipulation methods on primitive integers",
            "rust_core",
            &[
                "u32",
                "u64",
                "usize",
                "bits",
                "count_ones",
                "leading_zeros",
                "trailing_zeros",
                "rotate_left",
            ],
            "Primitive integers provide zero-cost core methods: count_ones(), count_zeros(), leading_zeros(), trailing_zeros(), rotate_left(n), rotate_right(n), swap_bytes(), reverse_bits(), checked_shl(n), checked_shr(n), next_power_of_two(), is_power_of_two(), ilog2(). Shift amounts >= bit width overflow; mask or use checked_shl.",
            "builtin:rust_core:bits",
        ),
        kb_doc(
            "rust:core:slices",
            "Slice operations in core::slice",
            "rust_core",
            &[
                "slice",
                "windows",
                "chunks",
                "binary_search",
                "partition_point",
                "split_at",
                "sort_unstable",
            ],
            "Key &[T] / &mut [T] methods: len(), is_empty(), first(), last(), get(i), windows(n), chunks(n), chunks_exact(n), split_at(mid), split_at_mut(mid), binary_search(&x), binary_search_by(|e| ...), partition_point(|e| ...), rotate_left(k), rotate_right(k), swap(i, j), reverse(), copy_from_slice(src), fill(v), sort_unstable(), sort_unstable_by(|a, b| ...).",
            "builtin:rust_core:slice",
        ),
        kb_doc(
            "rust:core:iterator",
            "core::iter::Iterator combinators",
            "rust_core",
            &[
                "Iterator",
                "map",
                "filter",
                "fold",
                "try_fold",
                "zip",
                "enumerate",
                "scan",
                "flat_map",
            ],
            "Core Iterator adapters: map, filter, filter_map, flat_map, flatten, enumerate, zip, chain, skip, take, take_while, skip_while, step_by, peekable, copied, cloned, rev. Consumers: fold, try_fold, reduce, scan, sum, product, count, all, any, find, position, rposition, max, min, max_by, min_by_key, collect.",
            "builtin:rust_core:iterator",
        ),
        kb_doc(
            "rust:core:option_result",
            "Option<T> and Result<T, E> combinators",
            "rust_core",
            &[
                "Option",
                "Result",
                "and_then",
                "unwrap_or_else",
                "ok_or_else",
                "transpose",
                "take",
                "replace",
            ],
            "Option<T>: map, and_then, or_else, filter, unwrap_or, unwrap_or_else, unwrap_or_default, ok_or, ok_or_else, as_ref, as_mut, take, replace, zip, copied. Result<T, E>: map, map_err, and_then, or_else, ok, err, transpose, `?` early return. Prefer `?` or explicit match over unwrap() in library code.",
            "builtin:rust_core:option_result",
        ),
        kb_doc(
            "rust:core:cmp_ord",
            "Ordering, Ord, PartialOrd, Reverse, and float total_cmp",
            "rust_core",
            &[
                "Ord",
                "PartialOrd",
                "Ordering",
                "Reverse",
                "total_cmp",
                "f32",
                "f64",
                "NaN",
            ],
            "f32 and f64 do NOT implement Ord or Eq because of NaN. To sort floats deterministically without panicking, use a.total_cmp(&b) (`xs.sort_by(f32::total_cmp)`). Wrap keys in core::cmp::Reverse(x) to turn a max-heap BinaryHeap into a min-heap. Chain tie-breakers with cmp1.then_with(|| cmp2).",
            "builtin:rust_core:cmp",
        ),
        kb_doc(
            "rust:core:mem",
            "core::mem ownership transfer utilities",
            "rust_core",
            &["mem", "swap", "replace", "take", "size_of", "E0507"],
            "Use core::mem::swap(&mut a, &mut b) to exchange values, core::mem::replace(&mut dst, src) to move out of &mut T leaving a replacement, and core::mem::take(&mut dst) when T: Default. Ideal for fixing E0507 without cloning.",
            "builtin:rust_core:mem",
        ),
        kb_doc(
            "rust:core:str_utf8",
            "core::str UTF-8 slicing and parsing",
            "rust_core",
            &[
                "str",
                "utf8",
                "chars",
                "char_indices",
                "bytes",
                "split",
                "from_utf8",
                "is_char_boundary",
            ],
            "Never slice &str at arbitrary byte indices without checking s.is_char_boundary(idx). Iterate characters via s.chars() or byte offsets via s.char_indices(). Parse ASCII bytes fast with s.as_bytes(). Convert bytes via core::str::from_utf8(b) -> Result<&str, Utf8Error>. Methods: trim, strip_prefix, strip_suffix, split, split_once, rsplit_once, lines, parse::<T>().",
            "builtin:rust_core:str",
        ),
        // --- alloc / std collections ---
        kb_doc(
            "rust:alloc:vec",
            "Vec<T> allocation and in-place mutation",
            "rust_alloc",
            &[
                "Vec",
                "alloc",
                "with_capacity",
                "retain",
                "dedup",
                "drain",
                "extend_from_slice",
                "resize",
            ],
            "In `#![no_std]` with `extern crate alloc; use alloc::vec::Vec;`: preallocate via Vec::with_capacity(n), push/pop, extend_from_slice, resize(len, val), retain(|x| pred), dedup() (removes consecutive duplicates — sort first for full dedup), drain(range), swap_remove(i) for O(1) unordered removal.",
            "builtin:rust_alloc:vec",
        ),
        kb_doc(
            "rust:alloc:vecdeque",
            "VecDeque<T> ring buffer for BFS and sliding windows",
            "rust_alloc",
            &[
                "VecDeque",
                "BFS",
                "queue",
                "sliding_window",
                "push_back",
                "pop_front",
            ],
            "collections::VecDeque<T> offers O(1) amortized push_back, push_front, pop_back, pop_front, front(), back(). Ideal for BFS queues and monotonic-deque O(N) sliding window min/max.",
            "builtin:rust_alloc:vecdeque",
        ),
        kb_doc(
            "rust:alloc:maps_sets",
            "HashMap vs BTreeMap and Entry API",
            "rust_alloc",
            &[
                "HashMap",
                "BTreeMap",
                "HashSet",
                "BTreeSet",
                "entry",
                "or_insert",
                "deterministic",
            ],
            "Use BTreeMap/BTreeSet (available in `alloc::collections`, deterministic sorted iteration, O(log N), supports range(a..=b)) whenever deterministic output or `#![no_std]` is required. Use HashMap/HashSet in `std::collections` for O(1) average lookup. Prefer the Entry API: `*map.entry(k).or_insert(0) += 1` or `.and_modify(|v| ...).or_insert(...)`.",
            "builtin:rust_alloc:maps",
        ),
        kb_doc(
            "rust:alloc:binary_heap",
            "BinaryHeap<T> max-heap and Reverse<T> min-heap",
            "rust_alloc",
            &[
                "BinaryHeap",
                "Reverse",
                "Dijkstra",
                "priority_queue",
                "top_k",
            ],
            "BinaryHeap<T> (in `alloc::collections` / `std::collections`) is a max-heap by default. For a min-heap (e.g., Dijkstra or k-way merge), store `core::cmp::Reverse((cost, node))` or implement custom Ord. Use lazy deletion when updating priorities: push new entry and skip stale popped entries.",
            "builtin:rust_alloc:binary_heap",
        ),
        // --- Rust compiler diagnostics & repair manual ---
        kb_doc(
            "rust:err:E0382",
            "Compiler Error E0382: borrow or use of moved value",
            "rust_errors",
            &["E0382", "moved", "ownership", "borrow", "clone", "Copy"],
            "E0382 occurs when a non-Copy value (String, Vec, Box, struct) is moved and later used. Fixes: (1) pass a shared reference `&T` instead of taking ownership by value, (2) iterate `&collection` or `collection.iter()` instead of `for x in collection` (which calls `into_iter()`), (3) derive `Copy, Clone` on small POD structs, or (4) explicitly `.clone()` only when independent ownership is required.",
            "builtin:rust_errors:E0382",
        ),
        kb_doc(
            "rust:err:E0597",
            "Compiler Error E0597: borrowed value does not live long enough",
            "rust_errors",
            &["E0597", "lifetime", "borrow", "temporary", "drop"],
            "E0597 occurs when a reference outlives its owner (often a temporary created inside a block or match arm). Fixes: (1) bind the owner in an outer `let` before borrowing it, (2) return an owned `String` / `Vec<T>` instead of `&str` / `&[T]`, or (3) restructure scopes so the borrow drops before the owner.",
            "builtin:rust_errors:E0597",
        ),
        kb_doc(
            "rust:err:E0502",
            "Compiler Error E0502: cannot borrow as mutable because also borrowed as immutable",
            "rust_errors",
            &[
                "E0502",
                "borrow_checker",
                "mutable",
                "immutable",
                "NLL",
                "aliasing",
            ],
            "E0502 forbids overlapping `&T` and `&mut T` borrows. Fixes: (1) finish reading the immutable borrow into a Copy local (`let len = v.len();`) before mutating `v`, (2) copy an index/key instead of holding a reference into a slice/map across mutation, or (3) split borrows across disjoint struct fields or via `slice.split_at_mut(mid)`.",
            "builtin:rust_errors:E0502",
        ),
        kb_doc(
            "rust:err:E0499",
            "Compiler Error E0499: cannot borrow as mutable more than once at a time",
            "rust_errors",
            &["E0499", "borrow_checker", "split_at_mut", "mutable"],
            "E0499 occurs when two `&mut` references alias the same container. Fixes: (1) use `slice.split_at_mut(idx)` to get two disjoint `&mut [T]` halves, (2) use `slice.swap(i, j)`, (3) index by `usize` sequentially instead of storing two `&mut` references, or (4) borrow disjoint struct fields directly (`&mut s.a, &mut s.b`).",
            "builtin:rust_errors:E0499",
        ),
        kb_doc(
            "rust:err:E0507",
            "Compiler Error E0507: cannot move out of shared reference or indexed content",
            "rust_errors",
            &["E0507", "move", "mem_take", "mem_replace", "clone"],
            "E0507 happens when attempting to move a non-Copy field out of `&T`, `&mut T`, or `vec[i]`. Fixes: (1) borrow with `&vec[i]` or `ref x` in match patterns, (2) use `core::mem::take(&mut x)` or `core::mem::replace(&mut x, default)` on `&mut T`, (3) `Option::take()` on `&mut Option<T>`, or (4) `.clone()`.",
            "builtin:rust_errors:E0507",
        ),
        kb_doc(
            "rust:err:E0277",
            "Compiler Error E0277: trait bound not satisfied",
            "rust_errors",
            &[
                "E0277", "trait", "Ord", "Eq", "Hash", "Clone", "Debug", "Display",
            ],
            "E0277 means a type lacks a required trait bound (e.g., `Ord`, `Eq`, `Hash`, `Clone`, `Default`, `Copy`, `PartialOrd`, `Display`). Fixes: add `#[derive(Debug, Clone, PartialEq, Eq)]`, add generic `where T: ...` bounds, use `f32::total_cmp` instead of `Ord` on floats, or convert types (`as usize`, `usize::try_from`).",
            "builtin:rust_errors:E0277",
        ),
        kb_doc(
            "rust:err:E0308",
            "Compiler Error E0308: mismatched types",
            "rust_errors",
            &[
                "E0308",
                "types",
                "semicolon",
                "usize",
                "i32",
                "str",
                "String",
            ],
            "E0308 common causes: (1) accidental trailing semicolon `;` turns tail expression into `()`, (2) integer width mismatch (`i32` vs `usize` — cast explicitly with `as` or `TryFrom`), (3) `&str` vs `String` (`.as_str()` or `.to_string()`), (4) `if` without `else` returning non-`()`.",
            "builtin:rust_errors:E0308",
        ),
        kb_doc(
            "rust:err:E0106_E0515",
            "Compiler Errors E0106 (missing lifetime) and E0515 (return ref to local)",
            "rust_errors",
            &["E0106", "E0515", "lifetime", "return_local", "elision"],
            "E0106: when a function takes multiple references and returns a reference, annotate explicit lifetimes `fn pick<'a>(a: &'a str, b: &'a str) -> &'a str`. E0515: you cannot return `&local` to a stack variable created inside the function; change return type to an owned value (`Vec<T>`, `String`, struct).",
            "builtin:rust_errors:E0106_E0515",
        ),
        kb_doc(
            "rust:err:E0425_E0433",
            "Compiler Errors E0425 (cannot find value) and E0433 (unresolved crate/module)",
            "rust_errors",
            &["E0425", "E0433", "no_std", "core", "alloc", "imports"],
            "In `#![no_std]` crates, `std::...` is unavailable: replace `std::cmp`, `std::mem`, `std::iter` with `core::cmp`, `core::mem`, `core::iter`, and add `extern crate alloc; use alloc::vec::Vec;` for heap collections. Check spelling, visibility (`pub`), and `use` paths.",
            "builtin:rust_errors:E0425_E0433",
        ),
        kb_doc(
            "rust:lints:deny_warnings",
            "Clean Rust under `-D warnings -W unused -W dead_code -W unreachable_code`",
            "rust_lints",
            &[
                "warnings",
                "unused",
                "dead_code",
                "unreachable_code",
                "edition2024",
            ],
            "To pass `-D warnings`: remove unused imports, prefix intentionally unused parameters with `_`, remove unnecessary `mut` on variables never mutated, avoid redundant parentheses around `if`/`while` conditions, avoid unreachable statements after `return`/`break`/`continue`, and in Rust 2024 use `#[unsafe(no_mangle)]` on exported C ABI symbols.",
            "builtin:rust_lints:deny_warnings",
        ),
        // --- wasm32 / cradle sandbox ABI ---
        kb_doc(
            "rust:wasm:cradle_abi",
            "Zero-import wasm32-unknown-unknown `#![no_std]` ABI for cradle WasmSandbox",
            "rust_wasm",
            &[
                "wasm32",
                "no_std",
                "cradle",
                "Pulley",
                "no_mangle",
                "extern_C",
                "zero_imports",
            ],
            "Modules executed in `cradle::WasmSandbox` (Cranelift or PulleyInterpreter) MUST have zero Wasm imports (no WASI, no syscalls, no system clock, no IO). Compile `#![no_std]` pure compute functions with `#[unsafe(no_mangle)] pub extern \"C\" fn ...`, deterministic arithmetic, no unbounded loops (bounded fuel/epoch), and zero `unsafe` in algorithmic logic.",
            "builtin:rust_wasm:cradle_abi",
        ),
        kb_doc(
            "rust:algo:dp_graphs",
            "Deterministic Rust patterns for graphs, DP, parsing, and binary search",
            "rust_algorithms",
            &[
                "binary_search",
                "DP",
                "graph",
                "Dijkstra",
                "toposort",
                "two_pointers",
                "prefix_sum",
            ],
            "Binary search invariant: `let mut lo = 0usize; let mut hi = n; while lo < hi { let mid = lo + (hi - lo) / 2; if cond(mid) { hi = mid; } else { lo = mid + 1; } }` avoids `(lo + hi)` overflow and infinite loops. Prefix sums: length `n + 1` with `p[0] = 0`, range `[l..r)` sum = `p[r] - p[l]`. Use `i64` accumulators when summing `i32` slices to avoid overflow.",
            "builtin:rust_algorithms:patterns",
        ),
    ]
}

/// Deterministically scan `<marrow_root>/crates/*/src/*.rs` for module doc comments (`//!`)
/// and public API signatures + `///` doc comments, emitting provenance-tagged [`KnowledgeDoc`]s.
pub fn scan_marrow_crate_docs(marrow_root: impl AsRef<Path>) -> Result<Vec<KnowledgeDoc>> {
    let crates_dir = marrow_root.as_ref().join("crates");
    if !crates_dir.is_dir() {
        return Ok(Vec::new());
    }

    let mut crate_dirs: Vec<_> = fs::read_dir(&crates_dir)
        .with_context(|| format!("reading {:?}", crates_dir))?
        .filter_map(|e| e.ok())
        .filter(|e| e.path().is_dir())
        .collect();
    crate_dirs.sort_by_key(|e| e.file_name());

    let mut docs = Vec::new();

    for cdir in crate_dirs {
        let crate_name = cdir.file_name().to_string_lossy().into_owned();
        let src_dir = cdir.path().join("src");
        if !src_dir.is_dir() {
            continue;
        }
        let mut rs_files: Vec<_> = fs::read_dir(&src_dir)
            .with_context(|| format!("reading {:?}", src_dir))?
            .filter_map(|e| e.ok())
            .filter(|e| e.path().extension().and_then(|x| x.to_str()) == Some("rs"))
            .collect();
        rs_files.sort_by_key(|e| e.file_name());

        for rs in rs_files {
            let file_name = rs.file_name().to_string_lossy().into_owned();
            let file_stem = rs
                .path()
                .file_stem()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_default();
            let rel_path = format!("crates/{crate_name}/src/{file_name}");
            let Ok(content) = fs::read_to_string(rs.path()) else {
                continue;
            };

            let lines: Vec<&str> = content.lines().collect();

            // 1. Collect module-level //! doc header if present.
            let mut mod_doc = Vec::new();
            for line in &lines {
                let t = line.trim();
                if let Some(rest) = t.strip_prefix("//!") {
                    mod_doc.push(rest.trim());
                } else if !t.is_empty() {
                    break;
                }
            }
            if !mod_doc.is_empty() {
                docs.push(KnowledgeDoc {
                    id: format!("marrow:{crate_name}:{file_stem}:module"),
                    title: format!("{crate_name}::{file_stem} module overview"),
                    category: "marrow_api".to_string(),
                    tags: vec![crate_name.clone(), file_stem.clone(), "module".to_string()],
                    text: mod_doc.join(" "),
                    dense_vec: Vec::new(),
                    provenance: Some(format!("{rel_path}:L1")),
                });
            }

            // 2. Extract public items (`pub fn`, `pub struct`, `pub enum`, `pub trait`, `pub const`, `pub type`)
            //    with their immediately preceding `///` doc comments (stopping before `#[cfg(test)]`).
            let mut pending_doc: Vec<String> = Vec::new();
            let mut item_idx = 0usize;
            for (lineno, &raw_line) in lines.iter().enumerate() {
                let trimmed = raw_line.trim();
                if trimmed == "#[cfg(test)]" {
                    break;
                }
                if let Some(rest) = trimmed.strip_prefix("///") {
                    let c = rest.trim();
                    if !c.is_empty() {
                        pending_doc.push(c.to_string());
                    }
                    continue;
                }
                if trimmed.starts_with("#[") {
                    // Preserve pending doc across attributes like #[derive(...)] or #[inline].
                    continue;
                }

                if let Some((kind, name)) = parse_pub_item_header(trimmed) {
                    // Grab up to 3 lines to complete multi-line fn signature up to `{` or `;`.
                    let mut sig = trimmed.to_string();
                    let mut look = lineno + 1;
                    while !sig.contains('{')
                        && !sig.contains(';')
                        && look < lines.len()
                        && look <= lineno + 4
                    {
                        sig.push(' ');
                        sig.push_str(lines[look].trim());
                        look += 1;
                    }
                    if let Some(brace_pos) = sig.find('{') {
                        sig.truncate(brace_pos);
                        sig = sig.trim().to_string();
                    }

                    let body = if pending_doc.is_empty() {
                        sig.clone()
                    } else {
                        format!("{sig} — {}", pending_doc.join(" "))
                    };
                    item_idx += 1;
                    docs.push(KnowledgeDoc {
                        id: format!("marrow:{crate_name}:{file_stem}:{name}:{item_idx}"),
                        title: format!("{crate_name}::{name} ({kind})"),
                        category: "marrow_api".to_string(),
                        tags: vec![
                            crate_name.clone(),
                            file_stem.clone(),
                            kind.to_string(),
                            name.to_string(),
                        ],
                        text: body,
                        dense_vec: Vec::new(),
                        provenance: Some(format!("{rel_path}:L{}", lineno + 1)),
                    });
                    pending_doc.clear();
                } else if !trimmed.is_empty() {
                    pending_doc.clear();
                }
            }
        }
    }

    Ok(docs)
}

fn parse_pub_item_header(trimmed: &str) -> Option<(&'static str, &str)> {
    let rest = trimmed.strip_prefix("pub ")?;
    let (kind, after) = if let Some(a) = rest.strip_prefix("fn ") {
        ("fn", a)
    } else if let Some(a) = rest.strip_prefix("async fn ") {
        ("fn", a)
    } else if let Some(a) = rest.strip_prefix("unsafe fn ") {
        ("fn", a)
    } else if let Some(a) = rest.strip_prefix("struct ") {
        ("struct", a)
    } else if let Some(a) = rest.strip_prefix("enum ") {
        ("enum", a)
    } else if let Some(a) = rest.strip_prefix("trait ") {
        ("trait", a)
    } else if let Some(a) = rest.strip_prefix("const ") {
        ("const", a)
    } else if let Some(a) = rest.strip_prefix("type ") {
        ("type", a)
    } else {
        return None;
    };

    let name: &str = after
        .split(|c: char| !c.is_alphanumeric() && c != '_')
        .next()
        .filter(|s| !s.is_empty())?;
    Some((kind, name))
}

/// Build the combined provenance-tagged local knowledge base:
/// curated Rust `core`/`alloc`/`std`/errors/`wasm32` reference + scanned `marrow/crates/*/src/*.rs` APIs.
pub fn build_builtin_rust_and_marrow_kb(
    marrow_root: impl AsRef<Path>,
) -> Result<Vec<KnowledgeDoc>> {
    let mut docs = build_builtin_rust_kb();
    docs.extend(scan_marrow_crate_docs(marrow_root)?);
    Ok(docs)
}

/// Build and write the combined provenance-tagged local Rust + `marrow` KB to a JSONL file
/// (e.g. `data/local_rust_kb.jsonl`), returning the total number of documents written.
pub fn write_builtin_rust_and_marrow_kb_jsonl(
    marrow_root: impl AsRef<Path>,
    output_jsonl: impl AsRef<Path>,
) -> Result<usize> {
    let docs = build_builtin_rust_and_marrow_kb(marrow_root)?;
    let part = KnowledgePartition::from_docs("local_rust_kb", docs);
    part.save_jsonl(output_jsonl)?;
    Ok(part.len())
}
