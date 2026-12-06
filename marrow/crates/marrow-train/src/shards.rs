//! Zero-copy `memmap2` `u16` streaming token shards (`.qshard`) with strict frozen-eval
//! decontamination (Founder Axiom A7) and optional multi-corpus BPE tokenizer training.
//!
//! Binary `.qshard` layout (64-byte header + contiguous little-endian `u16` token IDs):
//! - `[0..8]`   : magic `b"QSHARD01"`
//! - `[8..12]`  : format version (`u32 = 1`, little-endian)
//! - `[12..16]` : `vocab_size` (`u32`, must be `<= u16::MAX as u32`)
//! - `[16..24]` : `n_tokens` (`u64`)
//! - `[24..32]` : `n_docs` (`u64`)
//! - `[32..64]` : deterministic structural `tokenizer_sha256` (`[u8; 32]`)
//!
//! Documents are strictly wrapped as `[BOS_ID, ...ordinary_tokens, EOS_ID]` so real document
//! boundaries are never lost across chunks. When sampling windows into `(inputs, targets)`,
//! transitions right after `EOS_ID` mask `target = -1` so cross-document prediction (`EOS -> BOS`)
//! receives zero spurious gradient while every document's final token learns exact `EOS_ID`.

use std::collections::{BTreeMap, HashSet};
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, bail};
use marrow_eval::{FrozenEnglishSuite, FrozenRustOodSuite};
use marrow_token::{BOS_ID, ByteBpeTokenizer, EOS_ID};
use memmap2::Mmap;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::stages::helpers::{
    collect_non_eval_marrow_rust_sources, load_local_rag, strip_special_control_tags,
    write_pretty_json,
};

pub const QSHARD_MAGIC: &[u8; 8] = b"QSHARD01";
pub const QSHARD_VERSION: u32 = 1;
pub const QSHARD_HEADER_BYTES: usize = 64;

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// Computes a formatting-independent SHA-256 over the tokenizer's version, byte offset,
/// vocab size, and exact ordered merge table so pretty-printed and compact JSON match identically.
pub fn tokenizer_structural_sha256(tok: &ByteBpeTokenizer) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(b"quiddity-tok-struct-v1\n");
    h.update(tok.version.to_le_bytes());
    h.update(tok.byte_offset.to_le_bytes());
    h.update((tok.vocab_size as u64).to_le_bytes());
    h.update((tok.merges.len() as u64).to_le_bytes());
    for &(a, b) in &tok.merges {
        h.update(a.to_le_bytes());
        h.update(b.to_le_bytes());
    }
    let digest = h.finalize();
    let mut out = [0u8; 32];
    out.copy_from_slice(&digest);
    out
}

/// Decoded 64-byte `.qshard` header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QShardHeader {
    pub version: u32,
    pub vocab_size: u32,
    pub n_tokens: u64,
    pub n_docs: u64,
    pub tokenizer_sha256: [u8; 32],
}

impl QShardHeader {
    pub fn encode(&self) -> [u8; QSHARD_HEADER_BYTES] {
        let mut buf = [0u8; QSHARD_HEADER_BYTES];
        buf[0..8].copy_from_slice(QSHARD_MAGIC);
        buf[8..12].copy_from_slice(&self.version.to_le_bytes());
        buf[12..16].copy_from_slice(&self.vocab_size.to_le_bytes());
        buf[16..24].copy_from_slice(&self.n_tokens.to_le_bytes());
        buf[24..32].copy_from_slice(&self.n_docs.to_le_bytes());
        buf[32..64].copy_from_slice(&self.tokenizer_sha256);
        buf
    }

    pub fn decode(buf: &[u8]) -> Result<Self> {
        if buf.len() < QSHARD_HEADER_BYTES {
            bail!(
                "qshard too small ({} < {QSHARD_HEADER_BYTES} bytes)",
                buf.len()
            );
        }
        if &buf[0..8] != QSHARD_MAGIC {
            bail!("invalid qshard magic header");
        }
        let version = u32::from_le_bytes(buf[8..12].try_into().unwrap());
        if version != QSHARD_VERSION {
            bail!("unsupported qshard version {version} (expected {QSHARD_VERSION})");
        }
        let vocab_size = u32::from_le_bytes(buf[12..16].try_into().unwrap());
        let n_tokens = u64::from_le_bytes(buf[16..24].try_into().unwrap());
        let n_docs = u64::from_le_bytes(buf[24..32].try_into().unwrap());
        let mut tokenizer_sha256 = [0u8; 32];
        tokenizer_sha256.copy_from_slice(&buf[32..64]);
        Ok(Self {
            version,
            vocab_size,
            n_tokens,
            n_docs,
            tokenizer_sha256,
        })
    }
}

/// Zero-copy memory-mapped `u16` token shard reader.
pub struct QShardReader {
    mmap: Mmap,
    pub header: QShardHeader,
    pub path: PathBuf,
}

impl QShardReader {
    /// Opens and validates a `.qshard` file via read-only `mmap`.
    pub fn open(path: impl AsRef<Path>, expected_tok: Option<&ByteBpeTokenizer>) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        let file =
            File::open(&path).with_context(|| format!("failed to open shard {}", path.display()))?;
        // Safety: `.qshard` files are written atomically via temp+rename and treated as immutable.
        let mmap = unsafe {
            Mmap::map(&file).with_context(|| format!("failed to mmap shard {}", path.display()))?
        };
        let header = QShardHeader::decode(&mmap)
            .with_context(|| format!("corrupt qshard header in {}", path.display()))?;
        let expected_bytes = QSHARD_HEADER_BYTES
            .checked_add((header.n_tokens as usize).saturating_mul(2))
            .ok_or_else(|| anyhow::anyhow!("qshard size overflow in {}", path.display()))?;
        if mmap.len() != expected_bytes {
            bail!(
                "qshard byte length mismatch in {}: actual {} != expected {} (n_tokens={})",
                path.display(),
                mmap.len(),
                expected_bytes,
                header.n_tokens
            );
        }
        if let Some(tok) = expected_tok {
            let actual_sha = tokenizer_structural_sha256(tok);
            if header.tokenizer_sha256 != actual_sha {
                bail!(
                    "qshard tokenizer mismatch for {}: shard vocab={} sha={}.. vs loaded vocab={} sha={}..",
                    path.display(),
                    header.vocab_size,
                    &hex::encode(header.tokenizer_sha256)[..16],
                    tok.vocab_size,
                    &hex::encode(actual_sha)[..16],
                );
            }
        }
        Ok(Self { mmap, header, path })
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.header.n_tokens as usize
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.header.n_tokens == 0
    }

    #[inline]
    pub fn get_u16(&self, idx: usize) -> u16 {
        let off = QSHARD_HEADER_BYTES + idx * 2;
        u16::from_le_bytes([self.mmap[off], self.mmap[off + 1]])
    }

    /// Reads one contiguous causal-LM training window `[start .. start + seq_len + 1]` into
    /// `inputs_out[..seq_len]` and `targets_out[..seq_len]`. Masks `target = -1` right after
    /// `EOS_ID` so cross-document `EOS -> BOS` boundaries contribute zero spurious loss.
    pub fn read_window_into(
        &self,
        start: usize,
        seq_len: usize,
        inputs_out: &mut [i32],
        targets_out: &mut [i32],
    ) -> Result<()> {
        if inputs_out.len() != seq_len || targets_out.len() != seq_len {
            bail!("read_window_into buffer len mismatch (seq_len={seq_len})");
        }
        if start.saturating_add(seq_len).saturating_add(1) > self.len() {
            bail!(
                "qshard window out of bounds: start={start}, seq_len={seq_len}, len={}",
                self.len()
            );
        }
        let mut prev = self.get_u16(start) as u32;
        for ti in 0..seq_len {
            let next = self.get_u16(start + ti + 1) as u32;
            inputs_out[ti] = prev as i32;
            targets_out[ti] = if prev == EOS_ID { -1 } else { next as i32 };
            prev = next;
        }
        Ok(())
    }

    /// Fills a rectangular `[batch, seq_len]` batch from the given starting offsets.
    pub fn read_batch_into(
        &self,
        starts: &[usize],
        seq_len: usize,
        inputs_out: &mut [i32],
        targets_out: &mut [i32],
    ) -> Result<()> {
        let b = starts.len();
        if inputs_out.len() != b * seq_len || targets_out.len() != b * seq_len {
            bail!("read_batch_into buffer mismatch for b={b}, seq_len={seq_len}");
        }
        for (bi, &st) in starts.iter().enumerate() {
            let off = bi * seq_len;
            self.read_window_into(
                st,
                seq_len,
                &mut inputs_out[off..off + seq_len],
                &mut targets_out[off..off + seq_len],
            )?;
        }
        Ok(())
    }
}

/// Fast `O(words)` n-gram & sentence decontamination index against immutable frozen evaluation
/// suites (`FrozenEnglishSuite`, `FrozenRustOodSuite`, and optional held-out BLiMP JSONL).
pub struct DecontaminationIndex {
    shingles_8: HashSet<u64>,
    blimp_shingles_7: HashSet<u64>,
    blimp_short_sentences: HashSet<u64>,
    pub indexed_english_tasks: usize,
    pub indexed_rust_tasks: usize,
    pub indexed_blimp_pairs: usize,
}

fn normalize_words(text: &str) -> Vec<String> {
    text.split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|s| !s.is_empty())
        .map(|s| s.to_ascii_lowercase())
        .collect()
}

fn hash_word_slice(words: &[String]) -> u64 {
    let mut h = 0xCBF2_9CE4_8422_2325u64;
    for w in words {
        for &b in w.as_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01B3);
        }
        h ^= 0xFF;
        h = h.wrapping_mul(0x0000_0100_0000_01B3);
    }
    splitmix64(h ^ (words.len() as u64))
}

fn insert_shingles(set: &mut HashSet<u64>, text: &str, k: usize) {
    let words = normalize_words(text);
    if words.len() < k {
        return;
    }
    for win in words.windows(k) {
        set.insert(hash_word_slice(win));
    }
}

impl DecontaminationIndex {
    /// Builds the canonical decontamination index over `FrozenEnglishSuite::canonical_v2()` (210),
    /// `FrozenRustOodSuite::canonical_v2()` (120), and optional BLiMP minimal-pair JSONL.
    pub fn build_canonical(blimp_jsonl: Option<&Path>) -> Result<Self> {
        let mut shingles_8 = HashSet::with_capacity(16_384);
        let en = FrozenEnglishSuite::canonical_v2();
        for t in &en.tasks {
            insert_shingles(&mut shingles_8, &t.prompt, 8);
            if let Some(ref p) = t.passage {
                insert_shingles(&mut shingles_8, p, 8);
            }
            insert_shingles(&mut shingles_8, &t.reference_answer, 8);
        }
        let rs = FrozenRustOodSuite::canonical_v2();
        for t in &rs.tasks {
            insert_shingles(&mut shingles_8, &t.prompt, 8);
            if let Some(ref buggy) = t.buggy_source {
                insert_shingles(&mut shingles_8, buggy, 8);
            }
        }

        let mut blimp_shingles_7 = HashSet::new();
        let mut blimp_short_sentences = HashSet::new();
        let mut indexed_blimp_pairs = 0usize;
        if let Some(bp) = blimp_jsonl
            && bp.exists()
        {
            let file =
                File::open(bp).with_context(|| format!("opening BLiMP file {}", bp.display()))?;
            for line in BufReader::new(file).lines() {
                let line = line?;
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                let v: serde_json::Value = match serde_json::from_str(trimmed) {
                    Ok(v) => v,
                    Err(_) => continue,
                };
                for key in ["sentence_good", "sentence_bad"] {
                    if let Some(s) = v.get(key).and_then(|x| x.as_str()) {
                        let w = normalize_words(s);
                        if w.len() >= 7 {
                            for win in w.windows(7) {
                                blimp_shingles_7.insert(hash_word_slice(win));
                            }
                        } else if w.len() >= 4 {
                            blimp_short_sentences.insert(hash_word_slice(&w));
                        }
                    }
                }
                indexed_blimp_pairs += 1;
            }
        }

        Ok(Self {
            shingles_8,
            blimp_shingles_7,
            blimp_short_sentences,
            indexed_english_tasks: en.tasks.len(),
            indexed_rust_tasks: rs.tasks.len(),
            indexed_blimp_pairs,
        })
    }

    /// Returns `true` if `text` shares any 8-word shingle with a frozen English/Rust suite item
    /// or any 7-word shingle / exact normalized short sentence with indexed BLiMP pairs.
    pub fn is_contaminated(&self, text: &str) -> bool {
        let words = normalize_words(text);
        if words.len() >= 8 {
            for win in words.windows(8) {
                if self.shingles_8.contains(&hash_word_slice(win)) {
                    return true;
                }
            }
        }
        if !self.blimp_shingles_7.is_empty() && words.len() >= 7 {
            for win in words.windows(7) {
                if self.blimp_shingles_7.contains(&hash_word_slice(win)) {
                    return true;
                }
            }
        }
        if !self.blimp_short_sentences.is_empty() {
            for sent in text.split(['.', '?', '!', '\n']) {
                let sw = normalize_words(sent);
                if (4..7).contains(&sw.len())
                    && self.blimp_short_sentences.contains(&hash_word_slice(&sw))
                {
                    return true;
                }
            }
        }
        false
    }
}

struct StreamingShardWriter {
    tmp_path: PathBuf,
    final_path: PathBuf,
    writer: BufWriter<File>,
    header: QShardHeader,
    byte_buf: Vec<u8>,
}

impl StreamingShardWriter {
    fn create(
        final_path: PathBuf,
        vocab_size: usize,
        tokenizer_sha256: [u8; 32],
    ) -> Result<Self> {
        if vocab_size > u16::MAX as usize {
            bail!(
                "vocab_size ({vocab_size}) exceeds u16::MAX ({}); cannot pack into u16 .qshard",
                u16::MAX
            );
        }
        if let Some(parent) = final_path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }
        let tmp_path = final_path.with_extension("qshard.tmp");
        let file = File::create(&tmp_path)
            .with_context(|| format!("creating temp shard {}", tmp_path.display()))?;
        let mut writer = BufWriter::with_capacity(4 * 1024 * 1024, file);
        let header = QShardHeader {
            version: QSHARD_VERSION,
            vocab_size: vocab_size as u32,
            n_tokens: 0,
            n_docs: 0,
            tokenizer_sha256,
        };
        writer.write_all(&header.encode())?;
        Ok(Self {
            tmp_path,
            final_path,
            writer,
            header,
            byte_buf: Vec::with_capacity(65_536),
        })
    }

    fn write_doc(&mut self, ids: &[u32]) -> Result<usize> {
        if ids.is_empty() {
            return Ok(0);
        }
        self.byte_buf.clear();
        self.byte_buf.reserve((ids.len() + 2) * 2);
        self.byte_buf
            .extend_from_slice(&(BOS_ID as u16).to_le_bytes());
        for &id in ids {
            let v = u16::try_from(id).with_context(|| format!("token id {id} exceeds u16"))?;
            self.byte_buf.extend_from_slice(&v.to_le_bytes());
        }
        self.byte_buf
            .extend_from_slice(&(EOS_ID as u16).to_le_bytes());
        self.writer.write_all(&self.byte_buf)?;
        let written = ids.len() + 2;
        self.header.n_tokens += written as u64;
        self.header.n_docs += 1;
        Ok(written)
    }

    fn finish(mut self) -> Result<QShardHeader> {
        self.writer.flush()?;
        let mut file = self.writer.into_inner()?;
        file.seek(SeekFrom::Start(0))?;
        file.write_all(&self.header.encode())?;
        file.sync_all()?;
        drop(file);
        fs::rename(&self.tmp_path, &self.final_path).with_context(|| {
            format!(
                "renaming {} -> {}",
                self.tmp_path.display(),
                self.final_path.display()
            )
        })?;
        Ok(self.header)
    }
}

/// CLI options for `marrow tokenize-shards`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TokenizeShardsOpts {
    pub input_jsonl: PathBuf,
    pub out_dir: PathBuf,
    pub prefix: String,
    pub tokenizer_path: PathBuf,
    /// Optional path to save a freshly trained general English+Rust `ByteBpeTokenizer` (`v2`).
    /// When set, the new tokenizer is trained on a deterministic sample of `input_jsonl` + local
    /// non-eval Rust sources and immediately used to encode the output shards.
    pub train_new_tokenizer: Option<PathBuf>,
    pub target_vocab: usize,
    pub tok_sample_docs: usize,
    pub tok_min_freq: usize,
    /// Optional held-out BLiMP minimal-pair JSONL to include in decontamination checks.
    pub blimp_jsonl: Option<PathBuf>,
    /// Mix in local non-eval Rust sources (`marrow/crates/*/src`) and `local_rust_kb.jsonl`.
    pub include_local_rust: bool,
    pub val_frac: f64,
    pub max_val_tokens: u64,
    pub max_docs: Option<usize>,
    pub max_tokens: Option<u64>,
    pub min_doc_chars: usize,
    pub seed: u64,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SourceShardStats {
    pub docs_kept: u64,
    pub docs_contaminated: u64,
    pub raw_bytes: u64,
    pub tokens: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TokenizeShardsReport {
    pub input_jsonl: String,
    pub train_shard: String,
    pub val_shard: String,
    pub tokenizer_used: String,
    pub tokenizer_vocab_size: usize,
    pub tokenizer_structural_sha256: String,
    pub baseline_tokenizer_chars_per_token: Option<f64>,
    pub chars_per_token: f64,
    pub bytes_per_token: f64,
    pub train_docs: u64,
    pub train_tokens: u64,
    pub val_docs: u64,
    pub val_tokens: u64,
    pub total_docs_scanned: u64,
    pub docs_skipped_short: u64,
    pub docs_decontaminated_dropped: u64,
    pub indexed_english_tasks: usize,
    pub indexed_rust_tasks: usize,
    pub indexed_blimp_pairs: usize,
    pub per_source: BTreeMap<String, SourceShardStats>,
    pub wall_s: f64,
}

fn parse_jsonl_doc(line: &str) -> Option<(String, String)> {
    let v: serde_json::Value = serde_json::from_str(line).ok()?;
    let text = v
        .get("text")
        .or_else(|| v.get("content"))
        .and_then(|x| x.as_str())?
        .to_string();
    let src = v
        .get("src")
        .or_else(|| v.get("source"))
        .and_then(|x| x.as_str())
        .unwrap_or("unknown")
        .to_string();
    Some((text, src))
}

fn measure_chars_per_token(tok: &ByteBpeTokenizer, sample: &[String]) -> f64 {
    if sample.is_empty() {
        return 0.0;
    }
    let refs: Vec<&str> = sample.iter().map(|s| s.as_str()).collect();
    let enc = tok.encode_batch(&refs);
    let chars: usize = sample.iter().map(|s| s.chars().count()).sum();
    let toks: usize = enc.iter().map(|v| v.len()).sum();
    if toks == 0 {
        0.0
    } else {
        chars as f64 / toks as f64
    }
}

/// Streams `opts.input_jsonl` (plus optional non-eval local Rust sources), decontaminates every
/// document against `FrozenEnglishSuite` (210), `FrozenRustOodSuite` (120), and optional BLiMP
/// pairs, encodes in parallel via `ByteBpeTokenizer::encode_batch`, and writes atomic zero-copy
/// `<prefix>_train.qshard`, `<prefix>_val.qshard`, and `<prefix>_shards.meta.json`.
pub fn run_tokenize_shards(
    repo_root: &Path,
    opts: &TokenizeShardsOpts,
) -> Result<TokenizeShardsReport> {
    let t0 = Instant::now();
    let decontam = DecontaminationIndex::build_canonical(opts.blimp_jsonl.as_deref())?;
    eprintln!(
        "[shards] Decontamination index ready: en_tasks={} rust_tasks={} blimp_pairs={} (8-gram={}, blimp_7={})",
        decontam.indexed_english_tasks,
        decontam.indexed_rust_tasks,
        decontam.indexed_blimp_pairs,
        decontam.shingles_8.len(),
        decontam.blimp_shingles_7.len()
    );

    let baseline_tok = if opts.tokenizer_path.exists() {
        Some(ByteBpeTokenizer::load(&opts.tokenizer_path)?)
    } else {
        None
    };

    // Optional fresh English+Rust BPE tokenizer training (v2, preserving special IDs 0..32).
    let mut baseline_cpt: Option<f64> = None;
    let (tok, tokenizer_used_path) = if let Some(ref new_tok_path) = opts.train_new_tokenizer {
        let mut sample_docs: Vec<String> = Vec::with_capacity(opts.tok_sample_docs.min(60_000));
        let mut bench_sample: Vec<String> = Vec::with_capacity(2_000);
        let f = File::open(&opts.input_jsonl)
            .with_context(|| format!("opening {}", opts.input_jsonl.display()))?;
        for line_res in BufReader::new(f).lines() {
            let line = line_res?;
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let Some((raw_text, _src)) = parse_jsonl_doc(trimmed) else {
                continue;
            };
            if raw_text.len() < opts.min_doc_chars || decontam.is_contaminated(&raw_text) {
                continue;
            }
            let cleaned = strip_special_control_tags(&raw_text);
            if cleaned.len() < opts.min_doc_chars {
                continue;
            }
            if bench_sample.len() < 1_000 {
                bench_sample.push(cleaned.clone());
            }
            // Cap very long single docs during BPE freq counting so all sources stay balanced.
            let truncated = if cleaned.len() > 8_192 {
                let mut end = 8_192;
                while !cleaned.is_char_boundary(end) {
                    end -= 1;
                }
                cleaned[..end].to_string()
            } else {
                cleaned
            };
            sample_docs.push(truncated);
            if sample_docs.len() >= opts.tok_sample_docs {
                break;
            }
        }
        // Include non-eval Rust code & KB docs so Rust syntax stays compact in the new BPE vocab!
        if opts.include_local_rust {
            if let Ok(rs_texts) = collect_non_eval_marrow_rust_sources(&repo_root.join("marrow")) {
                for s in rs_texts {
                    if !decontam.is_contaminated(&s) {
                        sample_docs.push(strip_special_control_tags(&s));
                    }
                }
            }
            if let Ok((_rag, kb_docs)) = load_local_rag(repo_root) {
                for d in kb_docs {
                    let s = format!("{}\n{}", d.title, d.text);
                    if !decontam.is_contaminated(&s) {
                        sample_docs.push(strip_special_control_tags(&s));
                    }
                }
            }
        }
        if let Some(ref btok) = baseline_tok {
            let cpt = measure_chars_per_token(btok, &bench_sample);
            baseline_cpt = Some(cpt);
            eprintln!(
                "[shards] Baseline tokenizer ({}, V={}) compression on {} docs: {:.3} chars/tok",
                opts.tokenizer_path.display(),
                btok.vocab_size,
                bench_sample.len(),
                cpt
            );
        }
        eprintln!(
            "[shards] Training fresh v2 ByteBpeTokenizer (V={}, min_freq={}) on {} clean docs...",
            opts.target_vocab,
            opts.tok_min_freq,
            sample_docs.len()
        );
        let t_tok = Instant::now();
        let refs: Vec<&str> = sample_docs.iter().map(|s| s.as_str()).collect();
        let trained = ByteBpeTokenizer::train_v2(&refs, opts.target_vocab, opts.tok_min_freq);
        let new_cpt = measure_chars_per_token(&trained, &bench_sample);
        if let Some(parent) = new_tok_path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }
        trained.save(new_tok_path)?;
        eprintln!(
            "[shards] Trained & saved {} in {:.1}s: V={}, merges={}, {:.3} chars/tok",
            new_tok_path.display(),
            t_tok.elapsed().as_secs_f64(),
            trained.vocab_size,
            trained.merges.len(),
            new_cpt
        );
        (trained, new_tok_path.clone())
    } else {
        let t = baseline_tok.ok_or_else(|| {
            anyhow::anyhow!(
                "tokenizer not found at {} and --train-new-tokenizer not set",
                opts.tokenizer_path.display()
            )
        })?;
        (t, opts.tokenizer_path.clone())
    };

    let tok_sha = tokenizer_structural_sha256(&tok);
    let tok_sha_hex = hex::encode(tok_sha);
    let train_path = opts.out_dir.join(format!("{}_train.qshard", opts.prefix));
    let val_path = opts.out_dir.join(format!("{}_val.qshard", opts.prefix));
    let meta_path = opts
        .out_dir
        .join(format!("{}_shards.meta.json", opts.prefix));

    let mut train_w = StreamingShardWriter::create(train_path.clone(), tok.vocab_size, tok_sha)?;
    let mut val_w = StreamingShardWriter::create(val_path.clone(), tok.vocab_size, tok_sha)?;

    let mut per_source: BTreeMap<String, SourceShardStats> = BTreeMap::new();
    let mut total_docs_scanned = 0u64;
    let mut docs_skipped_short = 0u64;
    let mut docs_decontaminated_dropped = 0u64;
    let mut total_chars = 0u64;
    let mut total_bytes = 0u64;
    let mut total_content_tokens = 0u64;

    let val_thresh_bps = (opts.val_frac.clamp(0.0, 0.5) * 10_000.0).round() as u64;
    const BATCH_DOCS: usize = 2_048;
    let mut pending: Vec<(u64, String, String)> = Vec::with_capacity(BATCH_DOCS);

    let flush_batch = |pending: &mut Vec<(u64, String, String)>,
                       train_w: &mut StreamingShardWriter,
                       val_w: &mut StreamingShardWriter,
                       per_source: &mut BTreeMap<String, SourceShardStats>,
                       total_chars: &mut u64,
                       total_bytes: &mut u64,
                       total_content_tokens: &mut u64|
     -> Result<bool> {
        if pending.is_empty() {
            return Ok(false);
        }
        let refs: Vec<&str> = pending.iter().map(|(_, _, t)| t.as_str()).collect();
        let encoded = tok.encode_batch(&refs);
        let mut hit_cap = false;
        for ((doc_idx, src, text), ids) in pending.drain(..).zip(encoded.into_iter()) {
            if ids.is_empty() {
                continue;
            }
            let h = splitmix64(opts.seed ^ doc_idx) % 10_000;
            let to_val = h < val_thresh_bps && val_w.header.n_tokens < opts.max_val_tokens;
            let written = if to_val {
                val_w.write_doc(&ids)?
            } else {
                train_w.write_doc(&ids)?
            };
            *total_chars += text.chars().count() as u64;
            *total_bytes += text.len() as u64;
            *total_content_tokens += ids.len() as u64;
            let st = per_source.entry(src).or_default();
            st.docs_kept += 1;
            st.raw_bytes += text.len() as u64;
            st.tokens += written as u64;

            if let Some(cap) = opts.max_tokens
                && train_w.header.n_tokens + val_w.header.n_tokens >= cap
            {
                hit_cap = true;
                break;
            }
        }
        Ok(hit_cap)
    };

    let f = File::open(&opts.input_jsonl)
        .with_context(|| format!("opening input JSONL {}", opts.input_jsonl.display()))?;
    let mut hit_cap = false;
    for line_res in BufReader::with_capacity(2 * 1024 * 1024, f).lines() {
        let line = line_res?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Some(max_d) = opts.max_docs
            && total_docs_scanned as usize >= max_d
        {
            break;
        }
        total_docs_scanned += 1;
        let Some((text, src)) = parse_jsonl_doc(trimmed) else {
            continue;
        };
        if text.trim().len() < opts.min_doc_chars {
            docs_skipped_short += 1;
            continue;
        }
        if decontam.is_contaminated(&text) {
            docs_decontaminated_dropped += 1;
            per_source.entry(src).or_default().docs_contaminated += 1;
            continue;
        }
        pending.push((total_docs_scanned, src, text));
        if pending.len() >= BATCH_DOCS {
            hit_cap = flush_batch(
                &mut pending,
                &mut train_w,
                &mut val_w,
                &mut per_source,
                &mut total_chars,
                &mut total_bytes,
                &mut total_content_tokens,
            )?;
            let tot_tok = train_w.header.n_tokens + val_w.header.n_tokens;
            if total_docs_scanned % (BATCH_DOCS as u64 * 10) < BATCH_DOCS as u64 || hit_cap {
                let dt = t0.elapsed().as_secs_f64().max(1e-6);
                eprintln!(
                    "[shards] scanned={} docs | train={:.2}M tok | val={:.2}M tok | dropped_decontam={} | {:.2}M tok/s",
                    total_docs_scanned,
                    train_w.header.n_tokens as f64 / 1e6,
                    val_w.header.n_tokens as f64 / 1e6,
                    docs_decontaminated_dropped,
                    (tot_tok as f64 / 1e6) / dt
                );
            }
            if hit_cap {
                break;
            }
        }
    }
    if !hit_cap {
        let _ = flush_batch(
            &mut pending,
            &mut train_w,
            &mut val_w,
            &mut per_source,
            &mut total_chars,
            &mut total_bytes,
            &mut total_content_tokens,
        )?;
    }

    // Optional local non-eval Rust code & KB docs (kept small & clean so Rust stays native).
    if opts.include_local_rust && !hit_cap {
        let mut local_docs: Vec<(String, String)> = Vec::new();
        if let Ok(rs_texts) = collect_non_eval_marrow_rust_sources(&repo_root.join("marrow")) {
            for s in rs_texts {
                local_docs.push(("local_rust_src".to_string(), s));
            }
        }
        if let Ok((_rag, kb_docs)) = load_local_rag(repo_root) {
            for d in kb_docs {
                local_docs.push(("local_rust_kb".to_string(), format!("{}\n{}", d.title, d.text)));
            }
        }
        for (src, text) in local_docs {
            total_docs_scanned += 1;
            if text.trim().len() < opts.min_doc_chars {
                docs_skipped_short += 1;
                continue;
            }
            if decontam.is_contaminated(&text) {
                docs_decontaminated_dropped += 1;
                per_source.entry(src).or_default().docs_contaminated += 1;
                continue;
            }
            pending.push((total_docs_scanned, src, text));
        }
        let _ = flush_batch(
            &mut pending,
            &mut train_w,
            &mut val_w,
            &mut per_source,
            &mut total_chars,
            &mut total_bytes,
            &mut total_content_tokens,
        )?;
    }

    let train_hdr = train_w.finish()?;
    let val_hdr = val_w.finish()?;
    let wall_s = t0.elapsed().as_secs_f64();
    let chars_per_token = if total_content_tokens > 0 {
        total_chars as f64 / total_content_tokens as f64
    } else {
        0.0
    };
    let bytes_per_token = if total_content_tokens > 0 {
        total_bytes as f64 / total_content_tokens as f64
    } else {
        0.0
    };

    let report = TokenizeShardsReport {
        input_jsonl: opts.input_jsonl.display().to_string(),
        train_shard: train_path.display().to_string(),
        val_shard: val_path.display().to_string(),
        tokenizer_used: tokenizer_used_path.display().to_string(),
        tokenizer_vocab_size: tok.vocab_size,
        tokenizer_structural_sha256: tok_sha_hex,
        baseline_tokenizer_chars_per_token: baseline_cpt,
        chars_per_token,
        bytes_per_token,
        train_docs: train_hdr.n_docs,
        train_tokens: train_hdr.n_tokens,
        val_docs: val_hdr.n_docs,
        val_tokens: val_hdr.n_tokens,
        total_docs_scanned,
        docs_skipped_short,
        docs_decontaminated_dropped,
        indexed_english_tasks: decontam.indexed_english_tasks,
        indexed_rust_tasks: decontam.indexed_rust_tasks,
        indexed_blimp_pairs: decontam.indexed_blimp_pairs,
        per_source,
        wall_s,
    };
    write_pretty_json(&meta_path, &report)?;
    eprintln!(
        "[shards] DONE in {:.1}s: train={} docs ({:.2}M tok), val={} docs ({:.2}M tok), {:.3} chars/tok, decontam_dropped={}",
        wall_s,
        report.train_docs,
        report.train_tokens as f64 / 1e6,
        report.val_docs,
        report.val_tokens as f64 / 1e6,
        report.chars_per_token,
        report.docs_decontaminated_dropped
    );
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qshard_header_and_window_roundtrip_masks_eos_to_bos() {
        let dir = tempfile::tempdir().unwrap();
        let tok = ByteBpeTokenizer::train_v2(&["hello world", "rust memory safety"], 320, 1);
        let sha = tokenizer_structural_sha256(&tok);
        let p = dir.path().join("unit.qshard");

        let mut w = StreamingShardWriter::create(p.clone(), tok.vocab_size, sha).unwrap();
        w.write_doc(&[40, 41, 42]).unwrap(); // [BOS, 40, 41, 42, EOS]
        w.write_doc(&[50, 51]).unwrap(); // [BOS, 50, 51, EOS]
        let hdr = w.finish().unwrap();
        assert_eq!(hdr.n_docs, 2);
        assert_eq!(hdr.n_tokens, 9);

        let r = QShardReader::open(&p, Some(&tok)).unwrap();
        assert_eq!(r.len(), 9);
        let mut inp = vec![0i32; 8];
        let mut tgt = vec![0i32; 8];
        r.read_window_into(0, 8, &mut inp, &mut tgt).unwrap();
        assert_eq!(
            inp,
            vec![BOS_ID as i32, 40, 41, 42, EOS_ID as i32, BOS_ID as i32, 50, 51]
        );
        // Position 3 predicts EOS_ID; position 4 (input == EOS_ID) MUST be masked (-1)!
        assert_eq!(
            tgt,
            vec![40, 41, 42, EOS_ID as i32, -1, 50, 51, EOS_ID as i32]
        );
    }

    #[test]
    fn decontamination_index_rejects_frozen_english_and_blimp_overlap() {
        let dir = tempfile::tempdir().unwrap();
        let bp = dir.path().join("blimp.jsonl");
        fs::write(
            &bp,
            r#"{"sentence_good":"The bright orange telescope observed distant galaxies silently.","sentence_bad":"The bright orange telescope observed distant galaxies silent."}"#,
        )
        .unwrap();

        let idx = DecontaminationIndex::build_canonical(Some(&bp)).unwrap();
        assert_eq!(idx.indexed_english_tasks, 210);
        assert_eq!(idx.indexed_rust_tasks, 120);
        assert_eq!(idx.indexed_blimp_pairs, 1);

        let sample_prompt = FrozenEnglishSuite::canonical_v2()
            .tasks
            .iter()
            .find(|t| normalize_words(&t.prompt).len() >= 8)
            .unwrap()
            .prompt
            .clone();
        assert!(idx.is_contaminated(&format!("Unrelated intro. {sample_prompt} Unrelated outro.")));
        assert!(idx.is_contaminated(
            "Yesterday the bright orange telescope observed distant galaxies silently at noon."
        ));
        assert!(!idx.is_contaminated(
            "A small wooden sailboat drifted quietly across the misty harbor before sunrise."
        ));
    }

    #[test]
    fn build_qshards_from_jsonl_streaming_splits_and_decontaminates() {
        let dir = tempfile::tempdir().unwrap();
        let tok_path = dir.path().join("tok.json");
        let tok = ByteBpeTokenizer::train_v2(
            &["The quick brown fox jumps over the lazy river bank every morning."],
            320,
            1,
        );
        tok.save(&tok_path).unwrap();

        let leak = FrozenEnglishSuite::canonical_v2()
            .tasks
            .iter()
            .find(|t| normalize_words(&t.prompt).len() >= 8)
            .unwrap()
            .prompt
            .clone();
        let in_path = dir.path().join("docs.jsonl");
        let mut lines = String::new();
        lines.push_str(&format!(
            "{}\n",
            serde_json::json!({"text": leak, "src": "leaked"})
        ));
        for i in 0..40 {
            let txt = format!(
                "Clean synthetic story number {i}: autumn rain tapped softly on warm cedar shingles."
            );
            lines.push_str(&format!(
                "{}\n",
                serde_json::json!({"text": txt, "src": "clean"})
            ));
        }
        fs::write(&in_path, lines).unwrap();

        let opts = TokenizeShardsOpts {
            input_jsonl: in_path,
            out_dir: dir.path().join("out"),
            prefix: "test".to_string(),
            tokenizer_path: tok_path,
            train_new_tokenizer: None,
            target_vocab: 320,
            tok_sample_docs: 32,
            tok_min_freq: 1,
            blimp_jsonl: None,
            include_local_rust: false,
            val_frac: 0.25,
            max_val_tokens: 100_000,
            max_docs: None,
            max_tokens: None,
            min_doc_chars: 10,
            seed: 42,
        };
        let rep = run_tokenize_shards(dir.path(), &opts).unwrap();
        assert_eq!(rep.docs_decontaminated_dropped, 1);
        assert_eq!(rep.train_docs + rep.val_docs, 40);
        assert!(rep.train_tokens > 0 && rep.val_tokens > 0);
        let _tr = QShardReader::open(&rep.train_shard, Some(&tok)).unwrap();
        let _va = QShardReader::open(&rep.val_shard, Some(&tok)).unwrap();
    }
}
