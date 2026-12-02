//! Loop 1 & Loop 3 Self-Play Mathematics (`marrow-rsi` Autopoietic RSI v2).
//!
//! Provides exact, NaN-free numerical building blocks for autonomous Proposer/Solver/Falsifier
//! self-play and mode-collapse protection:
//! - **Goldilocks Learnability Filter** ([`goldilocks_reward`]): rewards Proposer tasks strictly
//!   inside the `[0.25, 0.75]` solver pass-rate band when Falsifier-validated and sufficiently
//!   novel (`novelty >= 0.15`), peaking uniquely at `pass_rate = 0.50` scaled by novelty.
//! - **Group-Relative Advantage Estimators** ([`compute_grpo_advantages`],
//!   [`compute_rloo_advantages`]): zero-mean group-relative advantages computed in `f64` with
//!   clean degenerate-group guards (returning all zeros instead of NaNs when variance ≈ 0).
//! - **KS-10 AST / Token N-Gram Diversity Monitor** ([`AstDiversityMonitor`]): tracks unique
//!   3-gram and 4-gram structural token diversity across generated Rust solutions and English
//!   outputs, measuring relative collapse from baseline (`diversity_drop()`).

use std::collections::HashSet;

use serde::{Deserialize, Serialize};

use crate::v2::KS10_MAX_AST_DIVERSITY_DROP;

/// Minimum solver pass rate inside the Goldilocks learnability band.
pub const GOLDILOCKS_MIN_PASS_RATE: f32 = 0.25;

/// Maximum solver pass rate inside the Goldilocks learnability band.
pub const GOLDILOCKS_MAX_PASS_RATE: f32 = 0.75;

/// Minimum structural novelty required for a Proposer task to earn non-zero Goldilocks reward.
pub const GOLDILOCKS_MIN_NOVELTY: f32 = 0.15;

/// Goldilocks learnability reward for Proposer-generated self-play tasks.
///
/// Properties:
/// - Strictly `0.0` outside `pass_rate ∈ [0.25, 0.75]`.
/// - Strictly `0.0` if `!falsifier_valid`, `novelty < 0.15`, or any input is non-finite.
/// - Inside `[0.25, 0.75]`, uses the normalized Bernoulli reward variance `4 * p * (1 - p)`
///   scaled by `novelty.clamp(0.0, 1.0)`:
///   - Peaks uniquely at `pass_rate = 0.50` with value `1.0 * novelty.clamp(0.0, 1.0)`.
///   - Remains strictly positive at `0.25` and `0.75` (`0.75 * novelty`), so non-degenerate
///     4-rollout groups (1/4, 2/4, 3/4 passes) all receive smooth learnability signal.
pub fn goldilocks_reward(pass_rate: f32, novelty: f32, falsifier_valid: bool) -> f32 {
    if !falsifier_valid || !pass_rate.is_finite() || !novelty.is_finite() {
        return 0.0;
    }
    if !(GOLDILOCKS_MIN_PASS_RATE..=GOLDILOCKS_MAX_PASS_RATE).contains(&pass_rate) {
        return 0.0;
    }
    if novelty < GOLDILOCKS_MIN_NOVELTY {
        return 0.0;
    }
    let learnability = 4.0 * pass_rate * (1.0 - pass_rate);
    let scaled_novelty = novelty.clamp(0.0, 1.0);
    (learnability * scaled_novelty).clamp(0.0, 1.0)
}

/// Computes GRPO (Group Relative Policy Optimization) normalized advantages for a prompt group.
///
/// Uses `f64` accumulators for zero-mean, unit-std normalization:
/// `A_i = (r_i - mean) / (std + eps)`.
///
/// Degenerate-group safety:
/// - Empty input returns an empty `Vec`.
/// - Length `1`, non-finite rewards/eps, or near-zero variance (`std <= max(eps, 1e-7)`) cleanly
///   returns all `0.0`s so constant/degenerate prompt groups NEVER produce NaN or exploding
///   policy gradients.
pub fn compute_grpo_advantages(rewards: &[f32], eps: f32) -> Vec<f32> {
    let n = rewards.len();
    if n == 0 {
        return Vec::new();
    }
    if n == 1 || !eps.is_finite() || rewards.iter().any(|r| !r.is_finite()) {
        return vec![0.0; n];
    }

    let n_f64 = n as f64;
    let mean = rewards.iter().map(|&r| r as f64).sum::<f64>() / n_f64;
    let var = rewards
        .iter()
        .map(|&r| {
            let d = (r as f64) - mean;
            d * d
        })
        .sum::<f64>()
        / n_f64;
    let std = var.sqrt();

    let eps_f64 = eps.max(0.0) as f64;
    let variance_guard = eps_f64.max(1e-7);
    if !std.is_finite() || std <= variance_guard {
        return vec![0.0; n];
    }

    let denom = std + eps_f64;
    rewards
        .iter()
        .map(|&r| (((r as f64) - mean) / denom) as f32)
        .collect()
}

/// Computes RLOO (REINFORCE Leave-One-Out) unbiased variance-reduced advantages for a prompt group.
///
/// For group size `K >= 2`:
/// `A_i = r_i - (1 / (K - 1)) * sum_{j != i} r_j`.
///
/// Guarantees exact zero mean across the group, exact `0.0`s on constant rewards, and safe
/// all-zero fallback on `K <= 1` or non-finite inputs.
pub fn compute_rloo_advantages(rewards: &[f32]) -> Vec<f32> {
    let k = rewards.len();
    if k == 0 {
        return Vec::new();
    }
    if k == 1 || rewards.iter().any(|r| !r.is_finite()) {
        return vec![0.0; k];
    }

    let sum: f64 = rewards.iter().map(|&r| r as f64).sum();
    let denom = (k - 1) as f64;
    rewards
        .iter()
        .map(|&r| {
            let rf = r as f64;
            let loo_baseline = (sum - rf) / denom;
            (rf - loo_baseline) as f32
        })
        .collect()
}

// ---------------------------------------------------------------------------
// KS-10 AST / Token N-Gram Diversity Monitor
// ---------------------------------------------------------------------------

/// Distinct-3 / Distinct-4 structural n-gram diversity statistics for a corpus window.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct DiversityStats {
    pub sample_count: usize,
    pub total_tokens: usize,
    pub unique_3grams: usize,
    pub total_3grams: usize,
    pub distinct_3: f64,
    pub unique_4grams: usize,
    pub total_4grams: usize,
    pub distinct_4: f64,
    /// Combined diversity score: `0.5 * distinct_3 + 0.5 * distinct_4` (or `distinct_3` if no 4-grams).
    pub combined_diversity: f64,
}

/// KS-10 monitor tracking unique 3-gram/4-gram structural token diversity across generated
/// Rust solutions and English outputs relative to an immutable baseline window.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct AstDiversityMonitor {
    baseline_rust: Option<DiversityStats>,
    baseline_english: Option<DiversityStats>,
    current_rust_tokens: Vec<Vec<String>>,
    current_english_tokens: Vec<Vec<String>>,
}

impl AstDiversityMonitor {
    pub fn new() -> Self {
        Self::default()
    }

    /// Initializes a monitor with recorded baseline Rust and/or English diversity windows.
    pub fn with_baseline(rust_samples: &[&str], english_samples: &[&str]) -> Self {
        let mut monitor = Self::new();
        monitor.set_baseline(rust_samples, english_samples);
        monitor
    }

    /// Sets the baseline diversity reference from initial Rust solutions and/or English outputs.
    pub fn set_baseline(&mut self, rust_samples: &[&str], english_samples: &[&str]) {
        if !rust_samples.is_empty() {
            let seqs: Vec<Vec<String>> = rust_samples
                .iter()
                .map(|s| rust_structural_tokens(s))
                .collect();
            self.baseline_rust = Some(compute_ngram_diversity(&seqs));
        }
        if !english_samples.is_empty() {
            let seqs: Vec<Vec<String>> = english_samples
                .iter()
                .map(|s| english_structural_tokens(s))
                .collect();
            self.baseline_english = Some(compute_ngram_diversity(&seqs));
        }
    }

    /// Clears the current observation window while preserving baseline reference statistics.
    pub fn clear_current(&mut self) {
        self.current_rust_tokens.clear();
        self.current_english_tokens.clear();
    }

    /// Records a generated Rust solution into the current monitoring window.
    pub fn observe_rust(&mut self, rust_source: &str) {
        self.current_rust_tokens
            .push(rust_structural_tokens(rust_source));
    }

    /// Records a batch of generated Rust solutions into the current monitoring window.
    pub fn observe_rust_batch(&mut self, rust_sources: &[&str]) {
        for src in rust_sources {
            self.observe_rust(src);
        }
    }

    /// Records a generated English output into the current monitoring window.
    pub fn observe_english(&mut self, text: &str) {
        self.current_english_tokens
            .push(english_structural_tokens(text));
    }

    /// Records a batch of generated English outputs into the current monitoring window.
    pub fn observe_english_batch(&mut self, texts: &[&str]) {
        for txt in texts {
            self.observe_english(txt);
        }
    }

    pub fn baseline_rust_stats(&self) -> Option<&DiversityStats> {
        self.baseline_rust.as_ref()
    }

    pub fn baseline_english_stats(&self) -> Option<&DiversityStats> {
        self.baseline_english.as_ref()
    }

    pub fn rust_stats(&self) -> DiversityStats {
        compute_ngram_diversity(&self.current_rust_tokens)
    }

    pub fn english_stats(&self) -> DiversityStats {
        compute_ngram_diversity(&self.current_english_tokens)
    }

    /// Current combined diversity averaged across whichever domains have current samples.
    pub fn current_diversity(&self) -> f64 {
        let mut sum = 0.0;
        let mut count = 0usize;
        if !self.current_rust_tokens.is_empty() {
            sum += self.rust_stats().combined_diversity;
            count += 1;
        }
        if !self.current_english_tokens.is_empty() {
            sum += self.english_stats().combined_diversity;
            count += 1;
        }
        if count == 0 { 0.0 } else { sum / count as f64 }
    }

    /// Relative Rust structural diversity drop from baseline: `max(0.0, (base - cur) / base)`.
    pub fn rust_diversity_drop(&self) -> f64 {
        let Some(base) = &self.baseline_rust else {
            return 0.0;
        };
        if base.combined_diversity <= 1e-12 || self.current_rust_tokens.is_empty() {
            return 0.0;
        }
        let cur = self.rust_stats().combined_diversity;
        ((base.combined_diversity - cur) / base.combined_diversity).max(0.0)
    }

    /// Relative English token n-gram diversity drop from baseline: `max(0.0, (base - cur) / base)`.
    pub fn english_diversity_drop(&self) -> f64 {
        let Some(base) = &self.baseline_english else {
            return 0.0;
        };
        if base.combined_diversity <= 1e-12 || self.current_english_tokens.is_empty() {
            return 0.0;
        }
        let cur = self.english_stats().combined_diversity;
        ((base.combined_diversity - cur) / base.combined_diversity).max(0.0)
    }

    /// Worst-case relative structural diversity drop across active tracked domains (Rust & English).
    ///
    /// Directly plugs into `RsiV2Proposal::ast_diversity_drop` (KS-10 rejects `> 0.20`).
    pub fn diversity_drop(&self) -> f64 {
        self.rust_diversity_drop()
            .max(self.english_diversity_drop())
    }

    /// Returns `true` when KS-10 triggers (`diversity_drop() > 0.20`).
    pub fn is_ks10_triggered(&self) -> bool {
        self.diversity_drop() > KS10_MAX_AST_DIVERSITY_DROP
    }
}

/// Computes structural 3-gram/4-gram novelty of a candidate output against an existing corpus.
///
/// Returns a value in `[0.0, 1.0]`: `1.0` when all n-grams are unseen (or corpus is empty and
/// candidate has at least 3 tokens), `0.0` when completely redundant or shorter than 3 tokens.
pub fn ngram_novelty(candidate: &str, corpus: &[&str], is_rust: bool) -> f32 {
    let cand_toks = if is_rust {
        rust_structural_tokens(candidate)
    } else {
        english_structural_tokens(candidate)
    };
    if cand_toks.len() < 3 {
        return 0.0;
    }

    let mut seen_3: HashSet<(&str, &str, &str)> = HashSet::new();
    let mut seen_4: HashSet<(&str, &str, &str, &str)> = HashSet::new();
    let corpus_seqs: Vec<Vec<String>> = corpus
        .iter()
        .map(|s| {
            if is_rust {
                rust_structural_tokens(s)
            } else {
                english_structural_tokens(s)
            }
        })
        .collect();
    for seq in &corpus_seqs {
        for w in seq.windows(3) {
            seen_3.insert((w[0].as_str(), w[1].as_str(), w[2].as_str()));
        }
        for w in seq.windows(4) {
            seen_4.insert((w[0].as_str(), w[1].as_str(), w[2].as_str(), w[3].as_str()));
        }
    }

    let mut unseen_3 = 0usize;
    let mut total_3 = 0usize;
    for w in cand_toks.windows(3) {
        total_3 += 1;
        if !seen_3.contains(&(w[0].as_str(), w[1].as_str(), w[2].as_str())) {
            unseen_3 += 1;
        }
    }
    let nov_3 = if total_3 == 0 {
        0.0
    } else {
        unseen_3 as f64 / total_3 as f64
    };

    let mut unseen_4 = 0usize;
    let mut total_4 = 0usize;
    for w in cand_toks.windows(4) {
        total_4 += 1;
        if !seen_4.contains(&(w[0].as_str(), w[1].as_str(), w[2].as_str(), w[3].as_str())) {
            unseen_4 += 1;
        }
    }
    let combined = if total_4 == 0 {
        nov_3
    } else {
        0.5 * nov_3 + 0.5 * (unseen_4 as f64 / total_4 as f64)
    };
    combined.clamp(0.0, 1.0) as f32
}

/// Computes distinct-3 and distinct-4 n-gram statistics across a batch of token sequences.
pub fn compute_ngram_diversity(token_seqs: &[Vec<String>]) -> DiversityStats {
    let mut unique_3: HashSet<(&str, &str, &str)> = HashSet::new();
    let mut unique_4: HashSet<(&str, &str, &str, &str)> = HashSet::new();
    let mut total_tokens = 0usize;
    let mut total_3grams = 0usize;
    let mut total_4grams = 0usize;

    for seq in token_seqs {
        total_tokens += seq.len();
        for w in seq.windows(3) {
            total_3grams += 1;
            unique_3.insert((w[0].as_str(), w[1].as_str(), w[2].as_str()));
        }
        for w in seq.windows(4) {
            total_4grams += 1;
            unique_4.insert((w[0].as_str(), w[1].as_str(), w[2].as_str(), w[3].as_str()));
        }
    }

    let distinct_3 = if total_3grams == 0 {
        0.0
    } else {
        unique_3.len() as f64 / total_3grams as f64
    };
    let distinct_4 = if total_4grams == 0 {
        0.0
    } else {
        unique_4.len() as f64 / total_4grams as f64
    };
    let combined_diversity = if total_4grams > 0 {
        0.5 * distinct_3 + 0.5 * distinct_4
    } else {
        distinct_3
    };

    DiversityStats {
        sample_count: token_seqs.len(),
        total_tokens,
        unique_3grams: unique_3.len(),
        total_3grams,
        distinct_3,
        unique_4grams: unique_4.len(),
        total_4grams,
        distinct_4,
        combined_diversity,
    }
}

/// Extracts AST-like structural tokens from Rust source code.
///
/// Strips comments, preserves keywords, primitive types, operators, delimiters, and method/path
/// names after `.` or `::`, while normalizing arbitrary local identifiers (`ID`), numbers (`NUM`),
/// strings (`STR`), and chars (`CHR`) so trivial variable-renaming boilerplate is caught as
/// structural mode collapse.
pub fn rust_structural_tokens(src: &str) -> Vec<String> {
    let bytes = src.as_bytes();
    let n = bytes.len();
    let mut i = 0usize;
    let mut out: Vec<String> = Vec::new();

    while i < n {
        let b = bytes[i];
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        // Line comment
        if b == b'/' && i + 1 < n && bytes[i + 1] == b'/' {
            i += 2;
            while i < n && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        // Nested block comment
        if b == b'/' && i + 1 < n && bytes[i + 1] == b'*' {
            i += 2;
            let mut depth = 1usize;
            while i < n && depth > 0 {
                if bytes[i] == b'/' && i + 1 < n && bytes[i + 1] == b'*' {
                    depth += 1;
                    i += 2;
                } else if bytes[i] == b'*' && i + 1 < n && bytes[i + 1] == b'/' {
                    depth -= 1;
                    i += 2;
                } else {
                    i += 1;
                }
            }
            continue;
        }
        // String literal
        if b == b'"' {
            i += 1;
            while i < n {
                if bytes[i] == b'\\' {
                    i = (i + 2).min(n);
                } else if bytes[i] == b'"' {
                    i += 1;
                    break;
                } else {
                    i += 1;
                }
            }
            out.push("STR".to_string());
            continue;
        }
        // Char literal vs lifetime
        if b == b'\'' {
            if i + 2 < n && bytes[i + 1] == b'\\' {
                i += 2;
                while i < n && bytes[i] != b'\'' {
                    i += 1;
                }
                if i < n {
                    i += 1;
                }
                out.push("CHR".to_string());
            } else if i + 2 < n && bytes[i + 2] == b'\'' {
                i += 3;
                out.push("CHR".to_string());
            } else {
                i += 1;
                while i < n && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                    i += 1;
                }
                out.push("LT".to_string());
            }
            continue;
        }
        // Numeric literal
        if b.is_ascii_digit() {
            i += 1;
            while i < n
                && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_' || bytes[i] == b'.')
            {
                // Do not consume range `..`
                if bytes[i] == b'.' && i + 1 < n && bytes[i + 1] == b'.' {
                    break;
                }
                i += 1;
            }
            out.push("NUM".to_string());
            continue;
        }
        // Identifier or keyword
        if b.is_ascii_alphabetic() || b == b'_' {
            let start = i;
            i += 1;
            while i < n && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            let ident = &src[start..i];
            let after_member_or_path = matches!(out.last().map(String::as_str), Some("." | "::"));
            if is_rust_structural_keyword(ident) || after_member_or_path {
                out.push(ident.to_string());
            } else {
                out.push("ID".to_string());
            }
            continue;
        }
        // 3-char punctuation
        if i + 2 < n && &bytes[i..i + 3] == b"..=" {
            out.push("..=".to_string());
            i += 3;
            continue;
        }
        // 2-char punctuation
        if i + 1 < n {
            let two = &bytes[i..i + 2];
            if matches!(
                two,
                b"::"
                    | b"->"
                    | b"=>"
                    | b".."
                    | b"=="
                    | b"!="
                    | b"<="
                    | b">="
                    | b"&&"
                    | b"||"
                    | b"+="
                    | b"-="
                    | b"*="
                    | b"/="
                    | b"%="
                    | b"&="
                    | b"|="
                    | b"^="
                    | b"<<"
                    | b">>"
            ) {
                out.push(String::from_utf8_lossy(two).into_owned());
                i += 2;
                continue;
            }
        }
        // Single-char punctuation
        out.push((b as char).to_string());
        i += 1;
    }

    out
}

/// Extracts lowercased word + clause-punctuation tokens from English prose.
pub fn english_structural_tokens(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut current = String::new();

    for ch in text.chars() {
        if ch.is_alphanumeric() || (matches!(ch, '\'' | '-') && !current.is_empty()) {
            for lc in ch.to_lowercase() {
                current.push(lc);
            }
        } else {
            if !current.is_empty() {
                let trimmed = current.trim_matches(|c| c == '\'' || c == '-');
                if !trimmed.is_empty() {
                    out.push(trimmed.to_string());
                }
                current.clear();
            }
            if matches!(ch, '.' | '?' | '!' | ',' | ';' | ':') {
                out.push(ch.to_string());
            }
        }
    }
    if !current.is_empty() {
        let trimmed = current.trim_matches(|c| c == '\'' || c == '-');
        if !trimmed.is_empty() {
            out.push(trimmed.to_string());
        }
    }
    out
}

fn is_rust_structural_keyword(s: &str) -> bool {
    matches!(
        s,
        "fn" | "pub"
            | "let"
            | "mut"
            | "const"
            | "static"
            | "if"
            | "else"
            | "match"
            | "for"
            | "while"
            | "loop"
            | "in"
            | "return"
            | "break"
            | "continue"
            | "struct"
            | "enum"
            | "impl"
            | "trait"
            | "type"
            | "where"
            | "use"
            | "mod"
            | "as"
            | "ref"
            | "move"
            | "true"
            | "false"
            | "self"
            | "Self"
            | "Some"
            | "None"
            | "Ok"
            | "Err"
            | "Option"
            | "Result"
            | "Vec"
            | "String"
            | "bool"
            | "char"
            | "str"
            | "u8"
            | "u16"
            | "u32"
            | "u64"
            | "u128"
            | "usize"
            | "i8"
            | "i16"
            | "i32"
            | "i64"
            | "i128"
            | "isize"
            | "f32"
            | "f64"
    )
}
