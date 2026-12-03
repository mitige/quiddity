//! Pure-Rust byte-level BPE tokenizer (`V = 8192` production Code+English v2 + legacy v1 compatibility).
//! Preserves exact byte-level fidelity for Rust code & arbitrary UTF-8 (systemizer hyper-detail).
//!
//! Token ID layout (v2, default):
//! - `0..32`   : Special control & tool-turn tokens (`0..8` identical to v1!)
//! - `32..288` : Raw bytes `0x00..=0xFF` (`BYTE_OFFSET_V2 = 32`, `BASE_VOCAB_SIZE_V2 = 288`)
//! - `288..V`  : Learned BPE merges
//!
//! Legacy v1 tokenizers (`BYTE_OFFSET_V1 = 16`, `BASE_VOCAB_SIZE_V1 = 272`) remain 100% loadable
//! via `#[serde(default)]` backward-compatible JSON deserialization.

pub mod prompt;

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::cmp::{Ordering, Reverse};
use std::collections::{BinaryHeap, HashMap};
use std::fs;
use std::path::Path;
use std::sync::RwLock;

// ---------------------------------------------------------------------------
// Special Token IDs (0..8 match v1 identically; 8..24 added in v2; 24..32 reserved)
// ---------------------------------------------------------------------------

pub const PAD_ID: u32 = 0;
pub const BOS_ID: u32 = 1;
pub const EOS_ID: u32 = 2;
pub const SCENE_ID: u32 = 3;
pub const PARENT_ID: u32 = 4;
pub const CHILD_ID: u32 = 5;
pub const CODE_ID: u32 = 6;
pub const UNK_ID: u32 = 7;

pub const SYSTEM_ID: u32 = 8;
pub const USER_ID: u32 = 9;
pub const ASSISTANT_ID: u32 = 10;
pub const THINK_START_ID: u32 = 11;
pub const THINK_END_ID: u32 = 12;
pub const RETRIEVE_START_ID: u32 = 13;
pub const RETRIEVE_END_ID: u32 = 14;
pub const RESULT_START_ID: u32 = 15;
pub const RESULT_END_ID: u32 = 16;
pub const CODE_START_ID: u32 = 17;
pub const CODE_END_ID: u32 = 18;
pub const ERR_START_ID: u32 = 19;
pub const ERR_END_ID: u32 = 20;
pub const REFUSE_ID: u32 = 21;
pub const SEP_ID: u32 = 22;
pub const EOT_ID: u32 = 23;

// Convenience `TOK_*` aliases mirroring the specification names.
pub const TOK_PAD: u32 = PAD_ID;
pub const TOK_BOS: u32 = BOS_ID;
pub const TOK_EOS: u32 = EOS_ID;
pub const TOK_SCENE: u32 = SCENE_ID;
pub const TOK_PARENT: u32 = PARENT_ID;
pub const TOK_CHILD: u32 = CHILD_ID;
pub const TOK_CODE: u32 = CODE_ID;
pub const TOK_UNK: u32 = UNK_ID;
pub const TOK_SYSTEM: u32 = SYSTEM_ID;
pub const TOK_USER: u32 = USER_ID;
pub const TOK_ASSISTANT: u32 = ASSISTANT_ID;
pub const TOK_THINK_START: u32 = THINK_START_ID;
pub const TOK_THINK_END: u32 = THINK_END_ID;
pub const TOK_RETRIEVE_START: u32 = RETRIEVE_START_ID;
pub const TOK_RETRIEVE_END: u32 = RETRIEVE_END_ID;
pub const TOK_RESULT_START: u32 = RESULT_START_ID;
pub const TOK_RESULT_END: u32 = RESULT_END_ID;
pub const TOK_CODE_START: u32 = CODE_START_ID;
pub const TOK_CODE_END: u32 = CODE_END_ID;
pub const TOK_ERR_START: u32 = ERR_START_ID;
pub const TOK_ERR_END: u32 = ERR_END_ID;
pub const TOK_REFUSE: u32 = REFUSE_ID;
pub const TOK_SEP: u32 = SEP_ID;
pub const TOK_EOT: u32 = EOT_ID;

pub const BYTE_OFFSET_V1: u32 = 16;
pub const BASE_VOCAB_SIZE_V1: usize = 16 + 256; // 272
pub const BYTE_OFFSET_V2: u32 = 32;
pub const BASE_VOCAB_SIZE_V2: usize = 32 + 256; // 288

/// Default byte offset (v2 = 32).
pub const BYTE_OFFSET: u32 = BYTE_OFFSET_V2;
/// Default base vocabulary size (`BYTE_OFFSET_V2 + 256 = 288`).
pub const BASE_VOCAB_SIZE: usize = BASE_VOCAB_SIZE_V2;
/// Default production Phase II target vocabulary size.
pub const DEFAULT_VOCAB_SIZE_V2: usize = 8192;

/// Canonical special token ID <-> tag table for v2.
/// Note: `CODE_ID = 6` uses `"<code_mode>"` so `CODE_START_ID = 17` cleanly owns `"<code>"`.
pub const SPECIAL_TOKENS: &[(u32, &str)] = &[
    (PAD_ID, "<pad>"),
    (BOS_ID, "<bos>"),
    (EOS_ID, "<eos>"),
    (SCENE_ID, "<scene>"),
    (PARENT_ID, "<parent>"),
    (CHILD_ID, "<child>"),
    (CODE_ID, "<code_mode>"),
    (UNK_ID, "<unk>"),
    (SYSTEM_ID, "<system>"),
    (USER_ID, "<user>"),
    (ASSISTANT_ID, "<assistant>"),
    (THINK_START_ID, "<think>"),
    (THINK_END_ID, "</think>"),
    (RETRIEVE_START_ID, "<retrieve>"),
    (RETRIEVE_END_ID, "</retrieve>"),
    (RESULT_START_ID, "<result>"),
    (RESULT_END_ID, "</result>"),
    (CODE_START_ID, "<code>"),
    (CODE_END_ID, "</code>"),
    (ERR_START_ID, "<err>"),
    (ERR_END_ID, "</err>"),
    (REFUSE_ID, "<refuse>"),
    (SEP_ID, "<sep>"),
    (EOT_ID, "<eot>"),
];

/// Look up the canonical string tag for a special token ID.
pub fn special_token_str(id: u32) -> Option<&'static str> {
    SPECIAL_TOKENS
        .iter()
        .find(|&&(tid, _)| tid == id)
        .map(|&(_, s)| s)
}

/// Look up the special token ID for an exact special tag string (e.g. `"<think>"`).
pub fn special_token_id(tag: &str) -> Option<u32> {
    SPECIAL_TOKENS
        .iter()
        .find(|&&(_, s)| s == tag)
        .map(|&(tid, _)| tid)
}

fn default_version_v1() -> u32 {
    1
}

fn default_byte_offset_v1() -> u32 {
    BYTE_OFFSET_V1
}

const MAX_CHUNK_CACHE_ENTRIES: usize = 32_768;

// ---------------------------------------------------------------------------
// Deterministic Code + English Pre-Tokenizer (zero regex dependency)
// ---------------------------------------------------------------------------

/// Multi-char Rust operators (longest match first).
const RUST_MULTI_OPS: &[&[u8]] = &[
    b"..=", b"<<=", b">>=", b"///", b"//!", b"->", b"::", b"=>", b"..", b"!=", b"<=", b">=", b"&&",
    b"||", b"+=", b"-=", b"*=", b"/=", b"%=", b"&=", b"|=", b"^=", b"<<", b">>", b"==", b"//",
    b"/*", b"*/",
];

#[inline]
fn match_rust_op(bytes: &[u8], pos: usize) -> Option<usize> {
    let rem = &bytes[pos..];
    if rem.len() < 2 {
        return None;
    }
    for &op in RUST_MULTI_OPS {
        if rem.len() >= op.len() && &rem[..op.len()] == op {
            return Some(op.len());
        }
    }
    None
}

/// Match English contractions (`'s`, `'t`, `'re`, `'ve`, `'m`, `'ll`, `'d`, case-insensitive)
/// ONLY when not immediately followed by an identifier char `[A-Za-z0-9_]` so Rust lifetimes
/// (`'static`, `'de`, `'a`) stay cleanly split as `["'", "static"]`.
#[inline]
fn match_contraction(bytes: &[u8], pos: usize) -> Option<usize> {
    if bytes.get(pos) != Some(&b'\'') {
        return None;
    }
    let rem = &bytes[pos + 1..];
    if rem.is_empty() {
        return None;
    }
    let b0 = rem[0].to_ascii_lowercase();
    let len = if rem.len() >= 2 {
        let b1 = rem[1].to_ascii_lowercase();
        match (b0, b1) {
            (b'r', b'e') | (b'v', b'e') | (b'l', b'l') => 3,
            _ => match b0 {
                b's' | b't' | b'm' | b'd' => 2,
                _ => return None,
            },
        }
    } else {
        match b0 {
            b's' | b't' | b'm' | b'd' => 2,
            _ => return None,
        }
    };

    if let Some(&after) = bytes.get(pos + len) {
        if after.is_ascii_alphanumeric() || after == b'_' {
            return None;
        }
    }
    Some(len)
}

#[inline]
fn is_ident_ascii(b: u8) -> bool {
    b.is_ascii_alphabetic() || b == b'_'
}

#[inline]
fn decode_utf8_char(text: &str, byte_pos: usize) -> (char, usize) {
    let ch = text[byte_pos..].chars().next().unwrap_or('\0');
    (ch, ch.len_utf8())
}

#[inline]
fn is_word_start_at(text: &str, bytes: &[u8], pos: usize) -> bool {
    if pos >= bytes.len() {
        return false;
    }
    let b = bytes[pos];
    if b < 0x80 {
        is_ident_ascii(b)
    } else {
        let (ch, _) = decode_utf8_char(text, pos);
        ch.is_alphabetic()
    }
}

#[inline]
fn consume_word(text: &str, bytes: &[u8], start: usize) -> usize {
    let mut i = start;
    while i < bytes.len() {
        let b = bytes[i];
        if b < 0x80 {
            if is_ident_ascii(b) {
                i += 1;
            } else {
                break;
            }
        } else {
            let (ch, clen) = decode_utf8_char(text, i);
            if ch.is_alphabetic() {
                i += clen;
            } else {
                break;
            }
        }
    }
    i
}

/// Deterministic Code+English v2 pre-tokenizer (pure Rust state machine, zero regex crate).
///
/// Guarantees:
/// 1. 100% lossless byte coverage (`chunks.concat() == text.as_bytes()`).
/// 2. Multi-space Rust indentation runs (`"  "`, `"    "`, `"        "`, up to 16 spaces) and
///    tab runs (`"\t"`) stay as single chunks so BPE merges 4-space & 8-space indents into 1 token.
/// 3. Leading single space attaches to English words/identifiers (`" the"`, `" fn"`, `" let"`),
///    multi-char Rust operators (`" ->"`, `" =>"`), and punctuation (`" {"`), while splitting
///    punctuation cleanly off words.
/// 4. Digits split into 1–3 digit runs (GPT-4/cl100k style) without attaching a leading space,
///    preserving uniform numeric tokens across contexts.
/// 5. English contractions (`'s`, `'t`, `'re`, `'ve`, `'m`, `'ll`, `'d`) split cleanly while
///    preserving Rust lifetimes (`'static`, `'de`, `'a`).
/// 6. Exact GPT-style boundary invariant: for ANY prompt `p` ending without trailing whitespace
///    and ANY target `t` starting with a leading space, `pretokenize_v2(p) ++ pretokenize_v2(t)
///    == pretokenize_v2(p + t)`.
pub fn pretokenize_v2(text: &str) -> Vec<&[u8]> {
    let bytes = text.as_bytes();
    let n = bytes.len();
    let mut out = Vec::with_capacity(n / 3 + 1);
    let mut i = 0usize;

    while i < n {
        let b = bytes[i];

        // 1. Newlines (\r\n, \r, or run of up to 4 \n so \n\n merges cleanly)
        if b == b'\r' {
            let end = if i + 1 < n && bytes[i + 1] == b'\n' {
                i + 2
            } else {
                i + 1
            };
            out.push(&bytes[i..end]);
            i = end;
            continue;
        }
        if b == b'\n' {
            let mut end = i + 1;
            while end < n && bytes[end] == b'\n' && (end - i) < 4 {
                end += 1;
            }
            out.push(&bytes[i..end]);
            i = end;
            continue;
        }

        // 2. Tab runs (up to 8 tabs)
        if b == b'\t' {
            let mut end = i + 1;
            while end < n && bytes[end] == b'\t' && (end - i) < 8 {
                end += 1;
            }
            out.push(&bytes[i..end]);
            i = end;
            continue;
        }

        // 3. Space handling: multi-space indentation runs vs leading single space
        if b == b' ' {
            let mut sp_end = i + 1;
            while sp_end < n && bytes[sp_end] == b' ' {
                sp_end += 1;
            }
            let n_spaces = sp_end - i;
            if n_spaces >= 2 {
                // Keep multi-space indentation runs intact (up to 16 spaces per chunk).
                let chunk_end = i + n_spaces.min(16);
                out.push(&bytes[i..chunk_end]);
                i = chunk_end;
                continue;
            }

            // Single space (`n_spaces == 1`)
            let next_pos = i + 1;
            if next_pos >= n {
                out.push(&bytes[i..next_pos]);
                i = next_pos;
                continue;
            }
            let nb = bytes[next_pos];

            // Leading single space + English word / Rust identifier
            if is_word_start_at(text, bytes, next_pos) {
                let end = consume_word(text, bytes, next_pos);
                out.push(&bytes[i..end]);
                i = end;
                continue;
            }

            // Keep digits and contractions & whitespace separate from single leading space
            if nb.is_ascii_digit()
                || nb == b'\n'
                || nb == b'\r'
                || nb == b'\t'
                || match_contraction(bytes, next_pos).is_some()
            {
                out.push(&bytes[i..next_pos]);
                i = next_pos;
                continue;
            }

            // Leading single space + Rust multi-char operator (`" ->"`, `" =>"`, `" =="`, ...)
            if let Some(op_len) = match_rust_op(bytes, next_pos) {
                let end = next_pos + op_len;
                out.push(&bytes[i..end]);
                i = end;
                continue;
            }

            // Leading single space + single punctuation / symbol UTF-8 char (`" {"`, `" |"`, ...)
            let (_, clen) = decode_utf8_char(text, next_pos);
            let end = next_pos + clen;
            out.push(&bytes[i..end]);
            i = end;
            continue;
        }

        // 4. Contractions (`'s`, `'t`, `'re`, `'ve`, `'m`, `'ll`, `'d`)
        if b == b'\'' {
            if let Some(clen) = match_contraction(bytes, i) {
                out.push(&bytes[i..i + clen]);
                i += clen;
                continue;
            }
        }

        // 5. English words / Rust identifiers
        if is_word_start_at(text, bytes, i) {
            let end = consume_word(text, bytes, i);
            out.push(&bytes[i..end]);
            i = end;
            continue;
        }

        // 6. Digits: 1–3 digit runs (GPT-4 / cl100k style)
        if b.is_ascii_digit() {
            let mut end = i + 1;
            while end < n && bytes[end].is_ascii_digit() && (end - i) < 3 {
                end += 1;
            }
            out.push(&bytes[i..end]);
            i = end;
            continue;
        }

        // 7. Rust multi-char operators
        if let Some(op_len) = match_rust_op(bytes, i) {
            out.push(&bytes[i..i + op_len]);
            i += op_len;
            continue;
        }

        // 8. Single punctuation / symbol / non-ASCII UTF-8 char
        let (_, clen) = decode_utf8_char(text, i);
        out.push(&bytes[i..i + clen]);
        i += clen;
    }

    out
}

/// Legacy v1 whitespace pre-splitter (kept so loaded v1 tokenizers remain bit-exact).
fn pretokenize_v1(text: &str) -> Vec<&[u8]> {
    let bytes = text.as_bytes();
    let mut out = Vec::new();
    if bytes.is_empty() {
        return out;
    }
    let mut start = 0usize;
    for i in 1..bytes.len() {
        if bytes[i] == b' ' || bytes[i] == b'\n' {
            out.push(&bytes[start..i]);
            start = i;
        }
    }
    if start < bytes.len() {
        out.push(&bytes[start..]);
    }
    out
}

// ---------------------------------------------------------------------------
// Fast Indexed Max-Heap BPE Trainer
// ---------------------------------------------------------------------------

#[derive(Copy, Clone, Eq, PartialEq)]
struct PairHeapEntry {
    count: i64,
    pair: (u32, u32),
}

impl Ord for PairHeapEntry {
    fn cmp(&self, other: &Self) -> Ordering {
        // Highest count wins; deterministic tie-breaker: smallest pair tuple wins.
        self.count
            .cmp(&other.count)
            .then_with(|| other.pair.cmp(&self.pair))
    }
}

impl PartialOrd for PairHeapEntry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

struct TrainWord {
    symbols: Vec<u32>,
    count: i64,
}

/// Fast O(M log P + total_merges) BPE trainer using a max-heap + pair->word inverted index.
/// Produces the exact deterministic merge sequence (highest frequency, smallest pair tie-break).
fn train_bpe_merges_indexed(
    word_counts: HashMap<Vec<u8>, usize>,
    byte_offset: u32,
    max_merges: usize,
    min_freq: usize,
) -> Vec<(u32, u32)> {
    if max_merges == 0 || word_counts.is_empty() {
        return Vec::new();
    }

    let base_vocab = byte_offset as usize + 256;
    let min_freq_i64 = min_freq.max(1) as i64;

    // Sort unique words deterministically by raw bytes.
    let mut raw_words: Vec<(Vec<u8>, usize)> = word_counts.into_iter().collect();
    raw_words.sort_unstable_by(|a, b| a.0.cmp(&b.0));

    let mut words: Vec<TrainWord> = Vec::with_capacity(raw_words.len());
    let mut pair_counts: HashMap<(u32, u32), i64> = HashMap::new();
    let mut pair_to_words: HashMap<(u32, u32), Vec<u32>> = HashMap::new();

    for (chunk_bytes, count) in raw_words {
        if chunk_bytes.len() < 2 || count == 0 {
            continue;
        }
        let wid = words.len() as u32;
        let symbols: Vec<u32> = chunk_bytes
            .iter()
            .map(|&b| byte_offset + b as u32)
            .collect();
        let cnt = count as i64;
        for w in symbols.windows(2) {
            let pair = (w[0], w[1]);
            *pair_counts.entry(pair).or_insert(0) += cnt;
            let list = pair_to_words.entry(pair).or_default();
            if list.last().copied() != Some(wid) {
                list.push(wid);
            }
        }
        words.push(TrainWord {
            symbols,
            count: cnt,
        });
    }

    let mut heap: BinaryHeap<PairHeapEntry> = BinaryHeap::with_capacity(pair_counts.len());
    for (&pair, &count) in &pair_counts {
        if count >= min_freq_i64 {
            heap.push(PairHeapEntry { count, pair });
        }
    }

    let mut merges = Vec::with_capacity(max_merges);
    let mut word_stamp: Vec<u32> = vec![u32::MAX; words.len()];
    let mut delta_counts: HashMap<(u32, u32), i64> = HashMap::new();
    let mut scratch_seq: Vec<u32> = Vec::with_capacity(64);

    for merge_idx in 0..max_merges {
        let best_pair = loop {
            let Some(entry) = heap.pop() else {
                break None;
            };
            let current = pair_counts.get(&entry.pair).copied().unwrap_or(0);
            if current != entry.count {
                continue;
            }
            if current < min_freq_i64 {
                break None;
            }
            break Some(entry.pair);
        };

        let Some((a, b)) = best_pair else {
            break;
        };

        let new_id = (base_vocab + merge_idx) as u32;
        merges.push((a, b));

        let Some(affected_words) = pair_to_words.remove(&(a, b)) else {
            pair_counts.remove(&(a, b));
            continue;
        };

        delta_counts.clear();
        let stamp = merge_idx as u32;

        for wid in affected_words {
            let widx = wid as usize;
            if word_stamp[widx] == stamp {
                continue;
            }
            word_stamp[widx] = stamp;

            let word = &mut words[widx];
            if word.symbols.len() < 2 {
                continue;
            }

            // Fast scan: verify (a, b) is still adjacent in this word.
            let mut has_pair = false;
            for k in 0..(word.symbols.len() - 1) {
                if word.symbols[k] == a && word.symbols[k + 1] == b {
                    has_pair = true;
                    break;
                }
            }
            if !has_pair {
                continue;
            }

            let w_cnt = word.count;

            // Subtract all old adjacent pairs from delta_counts (exact even on overlapping runs like "aaaa").
            for w in word.symbols.windows(2) {
                *delta_counts.entry((w[0], w[1])).or_insert(0) -= w_cnt;
            }

            // Greedy left-to-right merge into scratch_seq.
            scratch_seq.clear();
            let mut k = 0usize;
            let slen = word.symbols.len();
            while k < slen {
                if k + 1 < slen && word.symbols[k] == a && word.symbols[k + 1] == b {
                    scratch_seq.push(new_id);
                    k += 2;
                } else {
                    scratch_seq.push(word.symbols[k]);
                    k += 1;
                }
            }

            // Add all new adjacent pairs to delta_counts and register newly formed pairs in inverted index.
            for w in scratch_seq.windows(2) {
                let p = (w[0], w[1]);
                *delta_counts.entry(p).or_insert(0) += w_cnt;
                if p.0 == new_id || p.1 == new_id {
                    let list = pair_to_words.entry(p).or_default();
                    if list.last().copied() != Some(wid) {
                        list.push(wid);
                    }
                }
            }

            word.symbols.clear();
            word.symbols.extend_from_slice(&scratch_seq);
        }

        // Apply net deltas and push updated counts to max-heap.
        pair_counts.remove(&(a, b));
        for (&pair, &delta) in &delta_counts {
            if delta == 0 || pair == (a, b) {
                continue;
            }
            let entry = pair_counts.entry(pair).or_insert(0);
            *entry += delta;
            let new_c = *entry;
            if new_c <= 0 {
                pair_counts.remove(&pair);
            } else if new_c >= min_freq_i64 {
                heap.push(PairHeapEntry { count: new_c, pair });
            }
        }
    }

    merges
}

// ---------------------------------------------------------------------------
// ByteBpeTokenizer
// ---------------------------------------------------------------------------

#[derive(Debug, Serialize, Deserialize)]
pub struct ByteBpeTokenizer {
    /// Format version (`1` = legacy whitespace v1, `2` = Code+English v2).
    #[serde(default = "default_version_v1")]
    pub version: u32,
    /// Raw byte token ID offset (`16` for v1, `32` for v2).
    #[serde(default = "default_byte_offset_v1")]
    pub byte_offset: u32,
    pub vocab_size: usize,
    /// Ordered merge pairs: merge index `i` maps `(a, b) -> (base_vocab_size() + i) as u32`.
    pub merges: Vec<(u32, u32)>,
    #[serde(skip)]
    merge_rank: HashMap<(u32, u32), (usize, u32)>,
    #[serde(skip)]
    token_bytes: Vec<Vec<u8>>,
    #[serde(skip)]
    special_tags_longest_first: Vec<(&'static str, u32)>,
    #[serde(skip)]
    chunk_cache: RwLock<HashMap<Vec<u8>, Vec<u32>>>,
}

impl Clone for ByteBpeTokenizer {
    fn clone(&self) -> Self {
        Self {
            version: self.version,
            byte_offset: self.byte_offset,
            vocab_size: self.vocab_size,
            merges: self.merges.clone(),
            merge_rank: self.merge_rank.clone(),
            token_bytes: self.token_bytes.clone(),
            special_tags_longest_first: self.special_tags_longest_first.clone(),
            chunk_cache: RwLock::new(HashMap::new()),
        }
    }
}

impl ByteBpeTokenizer {
    /// Byte-only v2 tokenizer (`byte_offset = 32`, `base_vocab = 288`, zero learned merges).
    pub fn byte_level_only(vocab_size: usize) -> Self {
        let mut tok = Self {
            version: 2,
            byte_offset: BYTE_OFFSET_V2,
            vocab_size: vocab_size.max(BASE_VOCAB_SIZE_V2),
            merges: Vec::new(),
            merge_rank: HashMap::new(),
            token_bytes: Vec::new(),
            special_tags_longest_first: Vec::new(),
            chunk_cache: RwLock::new(HashMap::new()),
        };
        tok.rebuild_tables();
        tok
    }

    /// Legacy v1 byte-only tokenizer (`byte_offset = 16`, `base_vocab = 272`, zero learned merges).
    pub fn byte_level_only_v1(vocab_size: usize) -> Self {
        let mut tok = Self {
            version: 1,
            byte_offset: BYTE_OFFSET_V1,
            vocab_size: vocab_size.max(BASE_VOCAB_SIZE_V1),
            merges: Vec::new(),
            merge_rank: HashMap::new(),
            token_bytes: Vec::new(),
            special_tags_longest_first: Vec::new(),
            chunk_cache: RwLock::new(HashMap::new()),
        };
        tok.rebuild_tables();
        tok
    }

    /// Base vocabulary size (`byte_offset + 256`: `288` for v2, `272` for legacy v1).
    pub fn base_vocab_size(&self) -> usize {
        self.byte_offset as usize + 256
    }

    /// Train a v2 Code+English byte-level BPE tokenizer (`byte_offset = 32`, `base_vocab = 288`)
    /// using the fast indexed max-heap trainer.
    pub fn train(texts: &[&str], target_vocab: usize, min_freq: usize) -> Self {
        Self::train_v2(texts, target_vocab, min_freq)
    }

    /// Deterministically train a production v2 Code+English byte-level BPE tokenizer
    /// (`BYTE_OFFSET_V2 = 32`, `BASE_VOCAB_SIZE_V2 = 288`, e.g., `target_vocab = 8192`)
    /// via an indexed max-heap + pair->word inverted index.
    pub fn train_v2(texts: &[&str], target_vocab: usize, min_freq: usize) -> Self {
        let target_vocab = target_vocab.max(BASE_VOCAB_SIZE_V2);
        let max_merges = target_vocab - BASE_VOCAB_SIZE_V2;

        let mut word_counts: HashMap<Vec<u8>, usize> = HashMap::new();
        for text in texts {
            for chunk in pretokenize_v2(text) {
                if !chunk.is_empty() {
                    if let Some(c) = word_counts.get_mut(chunk) {
                        *c += 1;
                    } else {
                        word_counts.insert(chunk.to_vec(), 1);
                    }
                }
            }
        }

        let merges = train_bpe_merges_indexed(word_counts, BYTE_OFFSET_V2, max_merges, min_freq);

        let mut tok = Self {
            version: 2,
            byte_offset: BYTE_OFFSET_V2,
            vocab_size: target_vocab,
            merges,
            merge_rank: HashMap::new(),
            token_bytes: Vec::new(),
            special_tags_longest_first: Vec::new(),
            chunk_cache: RwLock::new(HashMap::new()),
        };
        tok.rebuild_tables();
        tok
    }

    /// Deterministically train a legacy v1 tokenizer (`BYTE_OFFSET_V1 = 16`, v1 whitespace split)
    /// using the fast indexed max-heap trainer.
    pub fn train_v1(texts: &[&str], target_vocab: usize, min_freq: usize) -> Self {
        let target_vocab = target_vocab.max(BASE_VOCAB_SIZE_V1);
        let max_merges = target_vocab - BASE_VOCAB_SIZE_V1;

        let mut word_counts: HashMap<Vec<u8>, usize> = HashMap::new();
        for text in texts {
            for chunk in pretokenize_v1(text) {
                if !chunk.is_empty() {
                    if let Some(c) = word_counts.get_mut(chunk) {
                        *c += 1;
                    } else {
                        word_counts.insert(chunk.to_vec(), 1);
                    }
                }
            }
        }

        let merges = train_bpe_merges_indexed(word_counts, BYTE_OFFSET_V1, max_merges, min_freq);

        let mut tok = Self {
            version: 1,
            byte_offset: BYTE_OFFSET_V1,
            vocab_size: target_vocab,
            merges,
            merge_rank: HashMap::new(),
            token_bytes: Vec::new(),
            special_tags_longest_first: Vec::new(),
            chunk_cache: RwLock::new(HashMap::new()),
        };
        tok.rebuild_tables();
        tok
    }

    pub fn rebuild_tables(&mut self) {
        self.merge_rank.clear();
        self.token_bytes.clear();
        let base_vocab = self.base_vocab_size();
        self.token_bytes.reserve(base_vocab + self.merges.len());
        self.merge_rank.reserve(self.merges.len());

        for _ in 0..self.byte_offset {
            self.token_bytes.push(Vec::new());
        }
        for b in 0u8..=255 {
            self.token_bytes.push(vec![b]);
        }
        for (i, &(a, b)) in self.merges.iter().enumerate() {
            let new_id = (base_vocab + i) as u32;
            self.merge_rank.insert((a, b), (i, new_id));
            let mut bytes = self.token_bytes[a as usize].clone();
            bytes.extend_from_slice(&self.token_bytes[b as usize]);
            self.token_bytes.push(bytes);
        }

        self.special_tags_longest_first = SPECIAL_TOKENS
            .iter()
            .filter(|&&(id, _)| id < self.byte_offset)
            .map(|&(id, tag)| (tag, id))
            .collect();
        self.special_tags_longest_first
            .sort_by(|a, b| b.0.len().cmp(&a.0.len()).then_with(|| a.1.cmp(&b.1)));

        if let Ok(mut cache) = self.chunk_cache.write() {
            cache.clear();
        }
    }

    pub fn active_vocab_size(&self) -> usize {
        self.base_vocab_size() + self.merges.len()
    }

    /// Raw bytes represented by `token_id`, or `None` if out of range (empty slice for specials).
    pub fn token_bytes(&self, token_id: u32) -> Option<&[u8]> {
        self.token_bytes
            .get(token_id as usize)
            .map(|v| v.as_slice())
    }

    /// Compute BPE tokens for a single pre-tokenized chunk without touching any cache.
    fn encode_chunk_uncached(&self, chunk_bytes: &[u8], dst: &mut Vec<u32>) {
        let n = chunk_bytes.len();
        if n == 0 {
            return;
        }
        if n == 1 || self.merges.is_empty() {
            for &b in chunk_bytes {
                dst.push(self.byte_offset + b as u32);
            }
            return;
        }

        // Fast zero-allocation path for typical chunks (len <= 24).
        if n <= 24 {
            let mut buf = [0u32; 24];
            for (k, &b) in chunk_bytes.iter().enumerate() {
                buf[k] = self.byte_offset + b as u32;
            }
            let mut len = n;
            while len >= 2 {
                let mut best_rank = usize::MAX;
                let mut best_a = 0u32;
                let mut best_b = 0u32;
                let mut best_new = 0u32;
                for k in 0..(len - 1) {
                    let a = buf[k];
                    let b = buf[k + 1];
                    if let Some(&(rank, new_id)) = self.merge_rank.get(&(a, b))
                        && rank < best_rank
                    {
                        best_rank = rank;
                        best_a = a;
                        best_b = b;
                        best_new = new_id;
                    }
                }
                if best_rank == usize::MAX {
                    break;
                }
                let mut w = 0usize;
                let mut r = 0usize;
                while r < len {
                    if r + 1 < len && buf[r] == best_a && buf[r + 1] == best_b {
                        buf[w] = best_new;
                        w += 1;
                        r += 2;
                    } else {
                        buf[w] = buf[r];
                        w += 1;
                        r += 1;
                    }
                }
                len = w;
            }
            dst.extend_from_slice(&buf[..len]);
            return;
        }

        self.encode_chunk_dll(chunk_bytes, dst);
    }

    /// O(L log L) doubly-linked priority-merge chunk encoder for longer chunks.
    fn encode_chunk_dll(&self, chunk_bytes: &[u8], dst: &mut Vec<u32>) {
        let n = chunk_bytes.len();
        let mut sym: Vec<u32> = chunk_bytes
            .iter()
            .map(|&b| self.byte_offset + b as u32)
            .collect();
        let mut prev: Vec<i32> = (0..n).map(|i| i as i32 - 1).collect();
        let mut next: Vec<i32> = (0..n)
            .map(|i| if i + 1 < n { (i + 1) as i32 } else { -1 })
            .collect();
        let mut alive = vec![true; n];

        let mut heap: BinaryHeap<Reverse<(usize, usize, u32, u32)>> = BinaryHeap::with_capacity(n);
        for i in 0..(n - 1) {
            if let Some(&(rank, _)) = self.merge_rank.get(&(sym[i], sym[i + 1])) {
                heap.push(Reverse((rank, i, sym[i], sym[i + 1])));
            }
        }

        while let Some(Reverse((rank, left, exp_a, exp_b))) = heap.pop() {
            if !alive[left] {
                continue;
            }
            let right_i = next[left];
            if right_i < 0 {
                continue;
            }
            let right = right_i as usize;
            if !alive[right] || sym[left] != exp_a || sym[right] != exp_b {
                continue;
            }
            let Some(&(cur_rank, new_id)) = self.merge_rank.get(&(exp_a, exp_b)) else {
                continue;
            };
            if cur_rank != rank {
                continue;
            }

            sym[left] = new_id;
            alive[right] = false;
            let after_i = next[right];
            next[left] = after_i;
            if after_i >= 0 {
                prev[after_i as usize] = left as i32;
                let after = after_i as usize;
                if let Some(&(r, _)) = self.merge_rank.get(&(sym[left], sym[after])) {
                    heap.push(Reverse((r, left, sym[left], sym[after])));
                }
            }
            let before_i = prev[left];
            if before_i >= 0 {
                let before = before_i as usize;
                if let Some(&(r, _)) = self.merge_rank.get(&(sym[before], sym[left])) {
                    heap.push(Reverse((r, before, sym[before], sym[left])));
                }
            }
        }

        let mut cur = 0i32;
        while cur >= 0 {
            let idx = cur as usize;
            if alive[idx] {
                dst.push(sym[idx]);
            }
            cur = next[idx];
        }
    }

    fn encode_ordinary_into(
        &self,
        text: &str,
        out: &mut Vec<u32>,
        local_cache: Option<&mut HashMap<Vec<u8>, Vec<u32>>>,
    ) {
        if text.is_empty() {
            return;
        }
        if self.merges.is_empty() {
            out.extend(text.as_bytes().iter().map(|&b| self.byte_offset + b as u32));
            return;
        }

        let chunks = if self.version >= 2 {
            pretokenize_v2(text)
        } else {
            pretokenize_v1(text)
        };

        if let Some(lcache) = local_cache {
            let mut tmp = Vec::with_capacity(16);
            for chunk in chunks {
                if chunk.len() == 1 {
                    out.push(self.byte_offset + chunk[0] as u32);
                    continue;
                }
                if let Some(cached) = lcache.get(chunk) {
                    out.extend_from_slice(cached);
                } else {
                    tmp.clear();
                    self.encode_chunk_uncached(chunk, &mut tmp);
                    out.extend_from_slice(&tmp);
                    if lcache.len() < MAX_CHUNK_CACHE_ENTRIES {
                        lcache.insert(chunk.to_vec(), tmp.clone());
                    }
                }
            }
            return;
        }

        // Use shared RwLock chunk cache for single-call encode()
        let mut misses: Vec<(Vec<u8>, Vec<u32>)> = Vec::new();
        {
            let guard = self.chunk_cache.read().ok();
            let mut tmp = Vec::with_capacity(16);
            for chunk in chunks {
                if chunk.len() == 1 {
                    out.push(self.byte_offset + chunk[0] as u32);
                    continue;
                }
                if let Some(cached) = guard.as_ref().and_then(|g| g.get(chunk)) {
                    out.extend_from_slice(cached);
                } else {
                    tmp.clear();
                    self.encode_chunk_uncached(chunk, &mut tmp);
                    out.extend_from_slice(&tmp);
                    let cache_len = guard.as_ref().map_or(MAX_CHUNK_CACHE_ENTRIES, |g| g.len());
                    if cache_len + misses.len() < MAX_CHUNK_CACHE_ENTRIES {
                        misses.push((chunk.to_vec(), tmp.clone()));
                    }
                }
            }
        }
        if !misses.is_empty()
            && let Ok(mut wguard) = self.chunk_cache.write()
        {
            for (k, v) in misses {
                if wguard.len() >= MAX_CHUNK_CACHE_ENTRIES {
                    break;
                }
                wguard.entry(k).or_insert(v);
            }
        }
    }

    /// Encode ordinary text (does NOT convert `<think>`, `<code>`, etc. into special token IDs).
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::with_capacity(text.len() / 2 + 1);
        self.encode_ordinary_into(text, &mut out, None);
        out
    }

    /// Encode text while recognizing special control/tool tags (`<think>`, `</think>`,
    /// `<retrieve>`, `</retrieve>`, `<result>`, `</result>`, `<code>`, `</code>`, `<err>`,
    /// `</err>`, `<refuse>`, `<system>`, `<user>`, `<assistant>`, `<sep>`, `<eot>`, etc.)
    /// as atomic single token IDs.
    pub fn encode_with_specials(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::with_capacity(text.len() / 2 + 1);
        self.encode_with_specials_into(text, &mut out, None);
        out
    }

    fn encode_with_specials_into(
        &self,
        text: &str,
        out: &mut Vec<u32>,
        mut local_cache: Option<&mut HashMap<Vec<u8>, Vec<u32>>>,
    ) {
        if text.is_empty() {
            return;
        }
        let bytes = text.as_bytes();
        let mut seg_start = 0usize;
        let mut i = 0usize;

        while i < bytes.len() {
            if bytes[i] == b'<' {
                let mut matched = None;
                for &(tag, tid) in &self.special_tags_longest_first {
                    let tb = tag.as_bytes();
                    if bytes.len() - i >= tb.len() && &bytes[i..i + tb.len()] == tb {
                        matched = Some((tb.len(), tid));
                        break;
                    }
                }
                if let Some((tag_len, tid)) = matched {
                    if i > seg_start {
                        self.encode_ordinary_into(
                            &text[seg_start..i],
                            out,
                            local_cache.as_deref_mut(),
                        );
                    }
                    out.push(tid);
                    i += tag_len;
                    seg_start = i;
                    continue;
                }
            }
            i += 1;
        }

        if seg_start < bytes.len() {
            self.encode_ordinary_into(&text[seg_start..], out, local_cache);
        }
    }

    /// Multi-core parallel batch encoding of ordinary strings using lock-free per-worker chunk caches.
    pub fn encode_batch(&self, texts: &[&str]) -> Vec<Vec<u32>> {
        self.encode_batch_impl(texts, false)
    }

    /// Multi-core parallel batch encoding recognizing special tags as atomic token IDs.
    pub fn encode_batch_with_specials(&self, texts: &[&str]) -> Vec<Vec<u32>> {
        self.encode_batch_impl(texts, true)
    }

    fn encode_batch_impl(&self, texts: &[&str], with_specials: bool) -> Vec<Vec<u32>> {
        if texts.is_empty() {
            return Vec::new();
        }
        let n_threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .min(texts.len());

        // Small batches stay single-threaded with a single local cache to avoid thread spawn overhead.
        if n_threads <= 1 || texts.len() < 32 {
            let mut lcache: HashMap<Vec<u8>, Vec<u32>> = HashMap::with_capacity(1024);
            return texts
                .iter()
                .map(|&t| {
                    let mut out = Vec::with_capacity(t.len() / 2 + 1);
                    if with_specials {
                        self.encode_with_specials_into(t, &mut out, Some(&mut lcache));
                    } else {
                        self.encode_ordinary_into(t, &mut out, Some(&mut lcache));
                    }
                    out
                })
                .collect();
        }

        let chunk_sz = texts.len().div_ceil(n_threads);
        let mut results: Vec<Vec<u32>> = vec![Vec::new(); texts.len()];
        std::thread::scope(|s| {
            for (in_slice, out_slice) in texts.chunks(chunk_sz).zip(results.chunks_mut(chunk_sz)) {
                s.spawn(move || {
                    let mut lcache: HashMap<Vec<u8>, Vec<u32>> = HashMap::with_capacity(2048);
                    for (&t, dst) in in_slice.iter().zip(out_slice.iter_mut()) {
                        dst.reserve(t.len() / 2 + 1);
                        if with_specials {
                            self.encode_with_specials_into(t, dst, Some(&mut lcache));
                        } else {
                            self.encode_ordinary_into(t, dst, Some(&mut lcache));
                        }
                    }
                });
            }
        });
        results
    }

    /// Decode token IDs to UTF-8, omitting special control token IDs (`< byte_offset`).
    pub fn decode(&self, ids: &[u32]) -> String {
        let mut bytes = Vec::with_capacity(ids.len() * 3);
        for &id in ids {
            if (id as usize) < self.token_bytes.len() {
                bytes.extend_from_slice(&self.token_bytes[id as usize]);
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    /// Decode token IDs to UTF-8, rendering special control/tool token IDs back to their
    /// canonical string tags (`<think>`, `</think>`, `<retrieve>`, `<code>`, etc.).
    pub fn decode_with_specials(&self, ids: &[u32]) -> String {
        let mut out = String::with_capacity(ids.len() * 4);
        let mut buf: Vec<u8> = Vec::with_capacity(64);

        for &id in ids {
            if id < self.byte_offset {
                if !buf.is_empty() {
                    out.push_str(&String::from_utf8_lossy(&buf));
                    buf.clear();
                }
                if let Some(tag) = special_token_str(id) {
                    out.push_str(tag);
                }
            } else if (id as usize) < self.token_bytes.len() {
                buf.extend_from_slice(&self.token_bytes[id as usize]);
            }
        }
        if !buf.is_empty() {
            out.push_str(&String::from_utf8_lossy(&buf));
        }
        out
    }

    pub fn sha256_hex(&self) -> Result<String> {
        let json = serde_json::to_vec(self)?;
        let mut h = Sha256::new();
        h.update(&json);
        Ok(hex::encode(h.finalize()))
    }

    pub fn save(&self, path: impl AsRef<Path>) -> Result<()> {
        let json = serde_json::to_string_pretty(self)?;
        fs::write(path.as_ref(), json)
            .with_context(|| format!("writing tokenizer {:?}", path.as_ref()))
    }

    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        let raw = fs::read_to_string(path.as_ref())?;
        let mut tok: Self = serde_json::from_str(&raw)?;
        tok.rebuild_tables();
        Ok(tok)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    /// Reference O(M * W * L) naive BPE trainer for exactness verification against the indexed heap trainer.
    fn train_merges_naive_ref(
        texts: &[&str],
        byte_offset: u32,
        max_merges: usize,
        min_freq: usize,
    ) -> Vec<(u32, u32)> {
        let base_vocab = byte_offset as usize + 256;
        let mut word_counts: HashMap<Vec<u32>, usize> = HashMap::new();
        for text in texts {
            for chunk in pretokenize_v2(text) {
                if !chunk.is_empty() {
                    let seq: Vec<u32> = chunk.iter().map(|&b| byte_offset + b as u32).collect();
                    *word_counts.entry(seq).or_insert(0) += 1;
                }
            }
        }
        let mut words: Vec<(Vec<u32>, usize)> = word_counts.into_iter().collect();
        words.sort_by(|a, b| a.0.cmp(&b.0));

        let mut merges = Vec::new();
        for merge_idx in 0..max_merges {
            let mut pair_counts: HashMap<(u32, u32), usize> = HashMap::new();
            for (seq, count) in &words {
                for w in seq.windows(2) {
                    *pair_counts.entry((w[0], w[1])).or_insert(0) += *count;
                }
            }
            let best = pair_counts
                .into_iter()
                .filter(|&(_, c)| c >= min_freq)
                .max_by(|a, b| a.1.cmp(&b.1).then_with(|| b.0.cmp(&a.0)));
            let Some(((a, b), _)) = best else {
                break;
            };
            let new_id = (base_vocab + merge_idx) as u32;
            merges.push((a, b));
            for (seq, _) in &mut words {
                if seq.len() < 2 {
                    continue;
                }
                let mut i = 0;
                let mut out = Vec::with_capacity(seq.len());
                while i < seq.len() {
                    if i + 1 < seq.len() && seq[i] == a && seq[i + 1] == b {
                        out.push(new_id);
                        i += 2;
                    } else {
                        out.push(seq[i]);
                        i += 1;
                    }
                }
                *seq = out;
            }
        }
        merges
    }

    #[test]
    fn test_byte_bpe_roundtrip_code_and_english() {
        let corpus = [
            "the red ball is on the big box. the child pushes the red ball.",
            "pub fn add_pair(a: i32, b: i32) -> i32 { a + b }",
            "the blue cube is inside the box. give the child the blue cube.",
            "pub fn sum_slice(xs: &[i32]) -> i32 { xs.iter().sum() }",
        ];
        let tok = ByteBpeTokenizer::train(&corpus, 512, 2);
        assert_eq!(tok.version, 2);
        assert_eq!(tok.byte_offset, BYTE_OFFSET_V2);
        assert_eq!(tok.base_vocab_size(), BASE_VOCAB_SIZE_V2);
        for s in &corpus {
            let ids = tok.encode(s);
            let dec = tok.decode(&ids);
            assert_eq!(&dec, s);
            assert!(ids.len() < s.len(), "BPE should compress repeated patterns");
        }
        let weird = "fn f(x: &[u8]) -> bool { x == b\"αβγ!@#\" }";
        assert_eq!(tok.decode(&tok.encode(weird)), weird);
    }

    #[test]
    fn test_indexed_heap_trainer_matches_naive_reference_bit_exact() {
        let corpus = [
            "    pub fn foo(x: i32) -> i32 {\n        let aaaa = x + 1;\n        aaaa\n    }\n",
            "    pub fn bar(y: i32) -> i32 {\n        let aaaa = y + 2;\n        aaaa\n    }\n",
            "        if x != 0 && y <= 100 && z >= 123456 { x += 1; }\n",
            "I don't think they're going; it's a 'static str and we've got 999999 items.\n",
            "the quick brown fox jumps over the lazy dog; the quick brown fox!\n",
        ];
        let tok = ByteBpeTokenizer::train_v2(&corpus, 420, 2);
        let ref_merges =
            train_merges_naive_ref(&corpus, BYTE_OFFSET_V2, 420 - BASE_VOCAB_SIZE_V2, 2);
        assert_eq!(
            tok.merges, ref_merges,
            "indexed max-heap trainer must produce BIT-EXACT identical merges to naive reference"
        );
    }

    #[test]
    fn test_pretokenizer_code_english_rules_and_gpt_boundary_invariant() {
        let code = "    pub fn add(a: i32, b: i32) -> i32 {\n        a += b; // sum\n    }";
        let chunks: Vec<&str> = pretokenize_v2(code)
            .into_iter()
            .map(|b| std::str::from_utf8(b).unwrap())
            .collect();
        assert_eq!(chunks[0], "    ", "4-space indent must remain atomic chunk");
        assert!(
            chunks.contains(&"        "),
            "8-space indent must remain atomic chunk"
        );
        assert!(
            chunks.contains(&" fn"),
            "leading single space attaches to identifier"
        );
        assert!(chunks.contains(&" ->"), "Rust arrow operator preserved");
        assert!(chunks.contains(&" +="), "Rust += operator preserved");
        assert!(chunks.contains(&" //"), "Rust // comment prefix preserved");

        let ops = "a::b => c..=d && e || f != g <= h >= i << j >> k -= l *= m /= n..o";
        let op_chunks: Vec<&str> = pretokenize_v2(ops)
            .into_iter()
            .map(|b| std::str::from_utf8(b).unwrap())
            .collect();
        for expected in [
            "::", " =>", "..=", " &&", " ||", " !=", " <=", " >=", " <<", " >>", " -=", " *=",
            " /=", "..",
        ] {
            assert!(
                op_chunks.contains(&expected),
                "expected operator chunk {expected:?} in {op_chunks:?}"
            );
        }

        // Digits 1-3 runs + contractions vs Rust lifetimes
        let mixed = "don't won't they're we've I'm you'll she'd 1234567 &'static &'de";
        let m_chunks: Vec<&str> = pretokenize_v2(mixed)
            .into_iter()
            .map(|b| std::str::from_utf8(b).unwrap())
            .collect();
        for exp in [
            "'t", "'re", "'ve", "'m", "'ll", "'d", "123", "456", "7", "static", "de",
        ] {
            assert!(
                m_chunks.contains(&exp),
                "expected chunk {exp:?} in {m_chunks:?}"
            );
        }

        // GPT-style boundary invariant: prompt ending without trailing space + target starting with leading space
        let train_corpus = [
            "S: box red | U: push red => PUSH red | I pushed the red ball.",
            "S: cube blue | U: give cube => GIVE cube | Here is the blue cube.",
            "pub fn f(x: i32) -> i32 {\n    if x != 0 { x + 1 } else { 0 }\n}",
            "Question: what does E0382 mean? Answer: use of moved value in Rust.",
        ];
        let tok = ByteBpeTokenizer::train_v2(&train_corpus, 512, 2);

        let pairs = [
            (
                "S: box red | U: push red =>",
                " PUSH red | I pushed the red ball.",
            ),
            ("pub fn f(x: i32)", " -> i32 { x + 1 }"),
            ("if a == b", " && c != d { return 42; }"),
            ("Question: why?", " Because ownership moved."),
            ("let sum =", " 123456 + 789;"),
            ("fn main() {", "\n    println!(\"hi\");\n}"),
            ("fn g() {", "    let x = 1;"),
            ("it's", " don't stop"),
            ("0..", " 100"),
            ("let s: &'a", " str = \"hello\";"),
        ];
        for (p, t) in pairs {
            let mut concat_ids = tok.encode(p);
            concat_ids.extend(tok.encode(t));
            let joint_ids = tok.encode(&format!("{p}{t}"));
            assert_eq!(
                concat_ids, joint_ids,
                "GPT boundary invariant violated for p={p:?}, t={t:?}"
            );
        }
    }

    #[test]
    fn test_special_tokens_atomic_encode_decode_and_v1_compat() {
        let corpus = [
            "fn main() { let x = 42; }",
            "Use borrow checker rules for E0382.",
            "The quick brown fox jumps over the lazy dog.",
        ];
        let tok = ByteBpeTokenizer::train_v2(&corpus, 512, 2);

        let turn = "<system>You are haec.<eot><user>Fix E0382<eot><assistant><think>Let me look up E0382.</think><retrieve>Rust E0382 moved value</retrieve><result>E0382: borrow or clone.</result><code>fn f(v: &Vec<i32>) -> usize { v.len() }</code><err>none</err><refuse><sep><eot>";
        let ids = tok.encode_with_specials(turn);

        // Verify atomic single-token IDs appear for every tag
        for expected_id in [
            SYSTEM_ID,
            EOT_ID,
            USER_ID,
            ASSISTANT_ID,
            THINK_START_ID,
            THINK_END_ID,
            RETRIEVE_START_ID,
            RETRIEVE_END_ID,
            RESULT_START_ID,
            RESULT_END_ID,
            CODE_START_ID,
            CODE_END_ID,
            ERR_START_ID,
            ERR_END_ID,
            REFUSE_ID,
            SEP_ID,
        ] {
            assert!(
                ids.contains(&expected_id),
                "expected special token id {expected_id} in encoded output"
            );
        }

        // Lossless special round-trip (including Rust generics Vec<i32> inside <code>!)
        assert_eq!(tok.decode_with_specials(&ids), turn);

        // Ordinary encode must NOT hijack <think> into THINK_START_ID
        let ord_ids = tok.encode("<think>literal</think>");
        assert!(!ord_ids.contains(&THINK_START_ID));
        assert_eq!(tok.decode(&ord_ids), "<think>literal</think>");

        // Verify legacy v1 JSON deserialization without `version` or `byte_offset`
        let v1_json = r#"{"vocab_size":300,"merges":[[116,120],[272,116]]}"#;
        let mut v1_tok: ByteBpeTokenizer = serde_json::from_str(v1_json).unwrap();
        v1_tok.rebuild_tables();
        assert_eq!(v1_tok.version, 1);
        assert_eq!(v1_tok.byte_offset, BYTE_OFFSET_V1);
        assert_eq!(v1_tok.base_vocab_size(), BASE_VOCAB_SIZE_V1);
        assert_eq!(v1_tok.active_vocab_size(), BASE_VOCAB_SIZE_V1 + 2);
        let sample = "dhd hello world";
        assert_eq!(v1_tok.decode(&v1_tok.encode(sample)), sample);

        // Save/load + sha256 determinism
        let tmp = std::env::temp_dir().join(format!("marrow_tok_test_{}.json", std::process::id()));
        let h1 = tok.sha256_hex().unwrap();
        tok.save(&tmp).unwrap();
        let loaded = ByteBpeTokenizer::load(&tmp).unwrap();
        let h2 = loaded.sha256_hex().unwrap();
        assert_eq!(h1, h2, "sha256_hex must be deterministic across save/load");
        assert_eq!(loaded.encode_with_specials(turn), ids);
        let _ = fs::remove_file(&tmp);
    }

    #[test]
    fn test_dll_encoder_matches_short_encoder_and_100_tricky_roundtrips() {
        let corpus = [
            "    pub fn compute_sum(xs: &[i32]) -> i64 { xs.iter().map(|&x| x as i64).sum() }\n",
            "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\n",
            "abababababababababababababababababababababababababababababab\n",
            "The quick brown fox jumps over the lazy dog 0123456789.\n",
        ];
        let tok = ByteBpeTokenizer::train_v2(&corpus, 512, 2);

        // Compare short-path vs DLL-path on chunks of length 1..=24
        for s in [
            "a",
            "aa",
            "aaa",
            "aaaa",
            "aaaaa",
            "ababababab",
            "compute_sum",
            "        ",
            "wrapping_add",
        ] {
            let mut a = Vec::new();
            let mut b = Vec::new();
            tok.encode_chunk_uncached(s.as_bytes(), &mut a);
            tok.encode_chunk_dll(s.as_bytes(), &mut b);
            assert_eq!(a, b, "short path vs DLL mismatch on {s:?}");
        }

        // 100+ tricky Rust + English + UTF-8 + special tag strings
        let mut tricky: Vec<String> = vec![
            String::new(),
            " ".into(),
            "  ".into(),
            "    ".into(),
            "        ".into(),
            "            ".into(),
            "                ".into(),
            "                    ".into(),
            "\t".into(),
            "\t\t\t".into(),
            "\n".into(),
            "\n\n".into(),
            "\r\n\r\n".into(),
            "fn main() {}".into(),
            "pub fn f<'a, T: Clone + Send + Sync>(x: &'a [T]) -> Option<&'a T> { x.first() }"
                .into(),
            "#![no_std]\nextern crate alloc;\nuse alloc::vec::Vec;".into(),
            "match x { 0..=10 => a << 2, 11..20 => b >> 1, _ => c != d && e || f }".into(),
            "x += 1; y -= 2; z *= 3; w /= 4; r %= 5; m &= 6; n |= 7; k ^= 8;".into(),
            "let s = \"escaped \\\"quotes\\\" and \\n newlines\";".into(),
            "let raw = r#\"raw \"string\" with <think> & </result>\"#;".into(),
            "let bytes = b\"\\x00\\xffhello\";".into(),
            "let greek = \"αβγδεζηθικλμνξοπρστυφχψω\";".into(),
            "let math = \"∀x∈ℝ: x² ≥ 0 ∧ √(x²) = |x| → true\";".into(),
            "let emoji = \"🦀🚀🧠✨🔥\";".into(),
            "let cjk = \"日本語テスト 中文测试 한국어\";".into(),
            "let mixed_utf8 = \"café naïve résumé über façade\";".into(),
            "I don't know if they're sure it's what we've said; I'm sure you'll see she'd agree."
                .into(),
            "DON'T WON'T THEY'RE WE'VE I'M YOU'LL SHE'D".into(),
            "0 1 12 123 1234 12345 123456 1234567 1234567890 0xDEADBEEF 0b1010_0101".into(),
            "Vec<HashMap<String, Option<Result<(u64, f32), &'static str>>>>".into(),
            "/// Doc comment\n//! Inner doc\n// Line comment\n/* block /* nested */ */".into(),
            "    if a <= b && c >= d {\n        return Ok(());\n    }\n".into(),
            "a".repeat(128),
            "ab".repeat(64),
            "    ".repeat(10),
            "<think>plan</think><retrieve>q</retrieve><result>r</result><code>c</code>".into(),
            "edge <not_a_tag> <think > </think> <result>x</result> <refuse>".into(),
            "null\0byte and bell\x07 and tab\t!".into(),
            "''' 'a' '\\n' '\\'' 'static 'de 's 't".into(),
            ".... ... ..= .. .".into(),
            "::: :: : ;;; ;; ;".into(),
            "<<< <<= << < >>> >>= >> >".into(),
        ];

        // Generate 70 more diverse programmatic Rust + English test strings (total > 110)
        for idx in 0..70usize {
            let indent = "    ".repeat(idx % 5);
            tricky.push(format!(
                "{indent}pub fn task_{idx}(v: &[i32]) -> i32 {{ // iter {idx}\n{indent}    let acc = {};\n{indent}    if acc != {} {{ acc + {} }} else {{ 0 }}\n{indent}}}",
                idx * 17 + 3,
                idx * 1001,
                idx % 997
            ));
        }
        assert!(tricky.len() >= 110);

        // Single-call ordinary + special round-trips
        for s in &tricky {
            let ids = tok.encode(s);
            assert_eq!(&tok.decode(&ids), s, "ordinary roundtrip failed on {s:?}");
            let sids = tok.encode_with_specials(s);
            assert_eq!(
                &tok.decode_with_specials(&sids),
                s,
                "special roundtrip failed on {s:?}"
            );
        }

        // Batch encoding must match single-call encoding bit-for-bit!
        let refs: Vec<&str> = tricky.iter().map(|s| s.as_str()).collect();
        let batch_ord = tok.encode_batch(&refs);
        let batch_spc = tok.encode_batch_with_specials(&refs);
        for (i, s) in refs.iter().enumerate() {
            assert_eq!(batch_ord[i], tok.encode(s), "encode_batch mismatch at {i}");
            assert_eq!(
                batch_spc[i],
                tok.encode_with_specials(s),
                "encode_batch_with_specials mismatch at {i}"
            );
        }
    }

    #[test]
    fn bench_v8192_training_speed_and_compression_on_real_marrow_rust_plus_english() {
        // Gather real Rust source files from the local marrow workspace + synthetic English prose
        // to measure real V=8192 BPE training speed, chars/token compression, and 4-space indent compression.
        let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
        let crates_dir = manifest_dir.parent().unwrap();
        let mut docs: Vec<String> = Vec::new();
        let mut crate_entries: Vec<_> = fs::read_dir(crates_dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .collect();
        crate_entries.sort_by_key(|e| e.file_name());

        for entry in crate_entries {
            let src_dir = entry.path().join("src");
            if !src_dir.is_dir() {
                continue;
            }
            let mut rs_files: Vec<_> = fs::read_dir(&src_dir)
                .unwrap()
                .filter_map(|e| e.ok())
                .filter(|e| e.path().extension().and_then(|x| x.to_str()) == Some("rs"))
                .collect();
            rs_files.sort_by_key(|e| e.file_name());
            for f in rs_files {
                if let Ok(content) = fs::read_to_string(f.path()) {
                    docs.push(content);
                }
            }
        }

        // Add diverse English dialogue, reasoning, and documentation text (~2 MB total mixed corpus)
        let english_samples = [
            "When a function borrows a slice immutably, the compiler guarantees that no mutable alias can modify the underlying buffer while the borrow remains active.",
            "Before answering a technical question, check whether the premise holds; if critical information is missing, explicitly state what is unknown rather than guessing.",
            "The child placed the wooden block on the shelf, noticed it tilted toward the edge, and slid it back to the center so it would stay balanced.",
            "In Rust, integer overflow panics in debug builds and wraps in release builds unless you explicitly choose checked_add, saturating_add, or wrapping_add.",
            "Recursive refinement lets a compact network revisit intermediate representations across multiple passes, trading compute depth for higher compositional accuracy.",
            "Because memory retrieval must remain honest, absent channels are strictly excluded and the remaining weights are renormalized to sum to one.",
        ];
        for i in 0..4000usize {
            let a = english_samples[i % english_samples.len()];
            let b = english_samples[(i * 7 + 3) % english_samples.len()];
            docs.push(format!(
                "Example {i}: {a} Furthermore, don't forget that {b} (step {i}, ratio 0.{:02}).\n",
                i % 100
            ));
        }

        // Duplicate to ~10 MB to benchmark realistic multi-MB V=8192 training throughput!
        let mut big_docs: Vec<&str> = Vec::new();
        let mut total_bytes = 0usize;
        while total_bytes < 10 * 1024 * 1024 {
            for d in &docs {
                big_docs.push(d.as_str());
                total_bytes += d.len();
                if total_bytes >= 10 * 1024 * 1024 {
                    break;
                }
            }
        }

        let t0 = Instant::now();
        let tok = ByteBpeTokenizer::train_v2(&big_docs, DEFAULT_VOCAB_SIZE_V2, 2);
        let train_s = t0.elapsed().as_secs_f64();

        // Measure strictly UNSEEN Rust and UNSEEN English compression ratios (Axiom A7: never test on training lines!)
        let rust_probe = "    pub fn binary_search_first(xs: &[i32], target: i32) -> Option<usize> {\n        let mut lo = 0usize;\n        let mut hi = xs.len();\n        while lo < hi {\n            let mid = lo + (hi - lo) / 2;\n            if xs[mid] < target {\n                lo = mid + 1;\n            } else {\n                hi = mid;\n            }\n        }\n        if lo < xs.len() && xs[lo] == target { Some(lo) } else { None }\n    }\n";
        let unseen_eng_probe = "Modern compilers verify memory ownership statically so programs cannot read freed buffers or create data races across threads. When an explanation feels uncertain, a careful engineer inspects the exact error message and tests every boundary condition before shipping a fix.";

        let rust_ids = tok.encode(rust_probe);
        let eng_ids = tok.encode(unseen_eng_probe);
        assert_eq!(tok.decode(&rust_ids), rust_probe);
        assert_eq!(tok.decode(&eng_ids), unseen_eng_probe);

        let rust_cpt = rust_probe.chars().count() as f64 / rust_ids.len() as f64;
        let eng_cpt = unseen_eng_probe.chars().count() as f64 / eng_ids.len() as f64;
        let indent4_toks = tok.encode("    ").len();
        let indent8_toks = tok.encode("        ").len();

        // Measure parallel encode_batch throughput on the collected docs
        let t1 = Instant::now();
        let refs: Vec<&str> = docs.iter().map(|s| s.as_str()).collect();
        let batch_out = tok.encode_batch(&refs);
        let batch_s = t1.elapsed().as_secs_f64();
        let raw_bytes: usize = refs.iter().map(|s| s.len()).sum();
        let total_toks: usize = batch_out.iter().map(|v| v.len()).sum();

        println!(
            "[marrow-token bench] corpus={:.2} MiB, active_vocab={}, train_v8192={:.3}s, unseen_rust_chars/tok={:.2}, unseen_eng_chars/tok={:.2}, indent4_toks={}, indent8_toks={}, batch_encode={:.2} MiB/s ({} toks in {:.3}s)",
            total_bytes as f64 / (1024.0 * 1024.0),
            tok.active_vocab_size(),
            train_s,
            rust_cpt,
            eng_cpt,
            indent4_toks,
            indent8_toks,
            (raw_bytes as f64 / (1024.0 * 1024.0)) / batch_s.max(1e-9),
            total_toks,
            batch_s,
        );

        assert!(
            train_s < 5.0,
            "V=8192 BPE training on ~10 MiB exceeded 5s target: {train_s:.3}s"
        );
        assert_eq!(indent4_toks, 1, "4-space indent must compress to 1 token");
        assert_eq!(indent8_toks, 1, "8-space indent must compress to 1 token");
        assert!(
            rust_cpt >= 2.8,
            "Unseen Rust compression ratio too low: {rust_cpt:.2}"
        );
        assert!(
            eng_cpt >= 2.8,
            "Unseen English compression ratio too low: {eng_cpt:.2}"
        );
    }
}
