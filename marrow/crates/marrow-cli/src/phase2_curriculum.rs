//! Phase II High-Density, Zero-Contamination Curriculum Engine (`phase2_curriculum`).
//!
//! Supplies deterministic, deeply combinatorial training and held-in ZPD / GRPO data for
//! `haec-S2` across:
//! 1. Frontier-authored JSONL seed datasets (`load_seed_jsonl`, `load_all_seed_datasets`) and
//!    containment-verified `PrimordBridge` `primord_inbox/` on-policy GKD corrections
//!    (`GoldCorrection`, `SocraticHint`, `MinimalPairDrill`, `CompileFeedback`).
//! 2. Procedural Adult English Mastery across all 8 foundational pillars (causal/counterfactual
//!    chains, formal logic & quantifiers, grounded reading comprehension & real `LocalRagEngine`
//!    `<retrieve>` synthesis, argument critique & summarization, multi-turn clarification,
//!    register control, Axiom A4 calibrated refusal, and KS-9 anti-sycophancy refutation).
//! 3. Grounded `nursery` retention dialogues (`generate_gcogs_episodes` +
//!    `generate_pragmatics_episodes`) for `DuskEngine` `KS-1 <= 3.0 pt` continuity.
//! 4. Unconstrained `#![no_std]` and pure `std`/`alloc` Rust engineering across 12 algorithmic
//!    & systems paradigms, PLUS authentic multi-turn compiler-error repair backed by parallel
//!    host `rustc --target=wasm32-unknown-unknown --error-format=json` compilation.
//! 5. Disjoint-seed held-in ZPD English probes and executable held-in GRPO `UnconstrainedRustTask`
//!    generators for live GPU RL in Stages B & D.
//!
//! Strictly zero contamination: never reads or references any frozen evaluation suite.

use anyhow::{Context, Result};
use console::bridge::{ParentEnvelope, ParentMessageKind, PrimordBridge};
use marrow_memory::{
    EpisodicStore, KnowledgeDoc, KnowledgePartition, LocalRagEngine, build_builtin_rust_kb,
};
use marrow_systemizer::{
    AbiHarness, CompileJob, RustcWasmCompiler, UnconstrainedRustTask, wrap_unconstrained_solution,
};
use nursery::{
    Action, LexCategory, Lexicon, Stage as NurseryStage, generate_gcogs_episodes,
    generate_pragmatics_episodes,
};
use rand::{Rng, SeedableRng};
use rand_xoshiro::Xoshiro256PlusPlus;
use serde::Deserialize;
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};

pub use crate::phase2_common::{DialogueExample, DialogueTurn, HAEC_SYSTEM_PROMPT};

// ============================================================================
// Shared Builders & Utilities
// ============================================================================

fn sys_turn() -> DialogueTurn {
    DialogueTurn {
        role: "system".to_string(),
        content: HAEC_SYSTEM_PROMPT.to_string(),
    }
}

fn user_turn(content: impl Into<String>) -> DialogueTurn {
    DialogueTurn {
        role: "user".to_string(),
        content: content.into(),
    }
}

fn assistant_turn(content: impl Into<String>) -> DialogueTurn {
    DialogueTurn {
        role: "assistant".to_string(),
        content: content.into(),
    }
}

fn single_turn_example(
    id: impl Into<String>,
    category: impl Into<String>,
    user: impl Into<String>,
    assistant: impl Into<String>,
    requires_retrieve: bool,
    is_refusal: bool,
    is_anti_sycophancy: bool,
    rust_code: Option<String>,
) -> DialogueExample {
    DialogueExample {
        id: id.into(),
        category: category.into(),
        turns: vec![sys_turn(), user_turn(user), assistant_turn(assistant)],
        requires_retrieve,
        is_refusal,
        is_anti_sycophancy,
        rust_code,
    }
}

fn two_turn_example(
    id: impl Into<String>,
    category: impl Into<String>,
    user1: impl Into<String>,
    asst1: impl Into<String>,
    user2: impl Into<String>,
    asst2: impl Into<String>,
    requires_retrieve: bool,
    is_refusal: bool,
    is_anti_sycophancy: bool,
    rust_code: Option<String>,
) -> DialogueExample {
    DialogueExample {
        id: id.into(),
        category: category.into(),
        turns: vec![
            sys_turn(),
            user_turn(user1),
            assistant_turn(asst1),
            user_turn(user2),
            assistant_turn(asst2),
        ],
        requires_retrieve,
        is_refusal,
        is_anti_sycophancy,
        rust_code,
    }
}

/// Extracts the last `<code>...</code>` block from an assistant response (trimmed).
pub fn extract_code_block(text: &str) -> Option<String> {
    let end = text.rfind("</code>")?;
    let start = text[..end].rfind("<code>")?;
    let inner = text[start + "<code>".len()..end].trim();
    if inner.is_empty() {
        None
    } else {
        Some(inner.to_string())
    }
}

/// Counts examples per `category` deterministically in sorted order.
pub fn curriculum_category_counts(examples: &[DialogueExample]) -> BTreeMap<String, usize> {
    let mut counts = BTreeMap::new();
    for ex in examples {
        *counts.entry(ex.category.clone()).or_insert(0) += 1;
    }
    counts
}

fn pick<'a, T>(rng: &mut Xoshiro256PlusPlus, items: &'a [T]) -> &'a T {
    &items[rng.gen_range(0..items.len())]
}

// ============================================================================
// 1. Seed JSONL Loader & `PrimordBridge` Inbox Correction Loader
// ============================================================================

#[derive(Debug, Deserialize)]
struct RawTurn {
    role: String,
    content: String,
}

#[derive(Debug, Deserialize)]
struct RawSeedRecord {
    #[serde(default)]
    id: Option<String>,
    #[serde(default)]
    category: Option<String>,
    #[serde(default)]
    turns: Option<Vec<RawTurn>>,
    #[serde(default)]
    system: Option<String>,
    #[serde(default, alias = "prompt")]
    user: Option<String>,
    #[serde(default, alias = "response")]
    assistant: Option<String>,
    #[serde(default)]
    requires_retrieve: Option<bool>,
    #[serde(default)]
    is_refusal: Option<bool>,
    #[serde(default)]
    is_anti_sycophancy: Option<bool>,
    #[serde(default)]
    rust_code: Option<String>,
}

fn normalize_dialogue_example(
    id: String,
    category: String,
    mut turns: Vec<DialogueTurn>,
    requires_retrieve: Option<bool>,
    is_refusal: Option<bool>,
    is_anti_sycophancy: Option<bool>,
    rust_code: Option<String>,
) -> DialogueExample {
    if turns.first().map(|t| t.role.as_str()) != Some("system") {
        turns.insert(0, sys_turn());
    }
    let asst_joined: String = turns
        .iter()
        .filter(|t| t.role == "assistant")
        .map(|t| t.content.as_str())
        .collect::<Vec<_>>()
        .join("\n");
    let cat_lower = category.to_ascii_lowercase();
    let req_ret = requires_retrieve.unwrap_or_else(|| asst_joined.contains("<retrieve>"));
    let ref_flag = is_refusal
        .unwrap_or_else(|| asst_joined.contains("<refuse>") || cat_lower.contains("refus"));
    let anti_syc = is_anti_sycophancy
        .unwrap_or_else(|| cat_lower.contains("sycophancy") || cat_lower.contains("false_premise"));
    let code = rust_code.or_else(|| {
        turns
            .iter()
            .rev()
            .filter(|t| t.role == "assistant")
            .find_map(|t| extract_code_block(&t.content))
    });

    DialogueExample {
        id,
        category,
        turns,
        requires_retrieve: req_ret,
        is_refusal: ref_flag,
        is_anti_sycophancy: anti_syc,
        rust_code: code,
    }
}

/// Loads frontier-authored or saved dialogue examples from a JSONL file (e.g.,
/// `data/primord_seed/english_mastery_seed.jsonl` or `rust_engineering_seed.jsonl`).
///
/// Accepts both full `DialogueExample` JSON objects (`turns: [...]`) and shorthand
/// `{ "user"/"prompt": ..., "assistant"/"response": ... }` rows, automatically ensuring
/// a leading `"system"` turn (`HAEC_SYSTEM_PROMPT`) and inferring metadata flags when omitted.
pub fn load_seed_jsonl(path: &Path) -> Result<Vec<DialogueExample>> {
    let file = File::open(path)
        .with_context(|| format!("failed to open seed JSONL {}", path.display()))?;
    let reader = BufReader::new(file);
    let stem = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("seed")
        .to_string();

    let mut out = Vec::new();
    for (idx, line_res) in reader.lines().enumerate() {
        let line = line_res
            .with_context(|| format!("failed to read line {} of {}", idx + 1, path.display()))?;
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let rec: RawSeedRecord = serde_json::from_str(trimmed).with_context(|| {
            format!(
                "malformed seed JSONL record at {}:{}",
                path.display(),
                idx + 1
            )
        })?;

        let mut turns = Vec::new();
        if let Some(raw_turns) = rec.turns {
            for t in raw_turns {
                turns.push(DialogueTurn {
                    role: t.role,
                    content: t.content,
                });
            }
        } else if let (Some(u), Some(a)) = (rec.user, rec.assistant) {
            if let Some(sys) = rec.system {
                turns.push(DialogueTurn {
                    role: "system".to_string(),
                    content: sys,
                });
            }
            turns.push(user_turn(u));
            turns.push(assistant_turn(a));
        } else {
            anyhow::bail!(
                "seed JSONL record at {}:{} has neither `turns` nor (`user`/`prompt` + `assistant`/`response`)",
                path.display(),
                idx + 1
            );
        }

        if !turns.iter().any(|t| t.role == "assistant") {
            anyhow::bail!(
                "seed JSONL record at {}:{} contains no assistant turn",
                path.display(),
                idx + 1
            );
        }

        let id = rec.id.unwrap_or_else(|| format!("{stem}_{:05}", idx + 1));
        let category = rec.category.unwrap_or_else(|| stem.clone());
        out.push(normalize_dialogue_example(
            id,
            category,
            turns,
            rec.requires_retrieve,
            rec.is_refusal,
            rec.is_anti_sycophancy,
            rec.rust_code,
        ));
    }
    Ok(out)
}

/// Loads all dialogue seed JSONL files in `seed_dir` (`english_mastery_seed.jsonl`,
/// `english_expanded_a.jsonl`, `english_expanded_b.jsonl`, `rust_engineering_seed.jsonl`,
/// `rust_expanded.jsonl`, plus any additional dialogue `*.jsonl` files) in deterministic sorted
/// order, strictly skipping `KnowledgeDoc` KB files (`local_rust_kb_extra.jsonl`, `*kb*.jsonl`).
/// Returns an empty `Vec` cleanly if `seed_dir` does not exist yet.
pub fn load_all_seed_datasets(seed_dir: &Path) -> Result<Vec<DialogueExample>> {
    if !seed_dir.exists() {
        return Ok(Vec::new());
    }
    let mut paths = Vec::new();
    for entry in std::fs::read_dir(seed_dir)
        .with_context(|| format!("failed to read seed dir {}", seed_dir.display()))?
    {
        let entry = entry?;
        let p = entry.path();
        if p.is_file() && p.extension().and_then(|e| e.to_str()) == Some("jsonl") {
            let fname = p
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or_default()
                .to_ascii_lowercase();
            // Skip KnowledgeDoc files (e.g. `local_rust_kb_extra.jsonl`), which are NOT dialogues!
            if fname.contains("kb") || fname.contains("knowledge") {
                continue;
            }
            paths.push(p);
        }
    }
    paths.sort();
    let mut all = Vec::new();
    for p in paths {
        let mut rows = load_seed_jsonl(&p)?;
        all.append(&mut rows);
    }
    Ok(all)
}

// ============================================================================
// 1B. Zero-Contamination Raw Pretraining Corpus Loader (English Prose + Rust)
// ============================================================================

fn is_eval_contaminated_path(path: &Path) -> bool {
    for comp in path.components() {
        let s = comp.as_os_str().to_string_lossy().to_ascii_lowercase();
        if s == "marrow-eval"
            || s.contains("marrow-eval")
            || s.starts_with("frozen_")
            || s.contains("frozen_eval")
            || s.contains("frozen-eval")
        {
            return true;
        }
    }
    false
}

fn chunk_text_cleanly(text: &str, min_chunk: usize, max_chunk: usize) -> Vec<String> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }
    if trimmed.len() <= max_chunk {
        return vec![trimmed.to_string()];
    }

    let mut chunks: Vec<String> = Vec::new();
    let mut cur = String::with_capacity(max_chunk);

    for line in trimmed.lines() {
        // Handle pathological long single lines safely on UTF-8 char boundaries.
        if line.len() > max_chunk {
            if !cur.trim().is_empty() {
                chunks.push(cur.trim().to_string());
                cur.clear();
            }
            let mut start = 0usize;
            while start < line.len() {
                let mut end = (start + max_chunk).min(line.len());
                while end > start && !line.is_char_boundary(end) {
                    end -= 1;
                }
                if end == start {
                    // Advance at least one char so loop always terminates.
                    end = line[start..]
                        .char_indices()
                        .nth(1)
                        .map(|(i, _)| start + i)
                        .unwrap_or(line.len());
                }
                let piece = line[start..end].trim();
                if !piece.is_empty() {
                    chunks.push(piece.to_string());
                }
                start = end;
            }
            continue;
        }

        let extra = if cur.is_empty() {
            line.len()
        } else {
            line.len() + 1
        };
        if !cur.is_empty() && cur.len() + extra > max_chunk {
            chunks.push(cur.trim().to_string());
            cur.clear();
        }
        if !cur.is_empty() {
            cur.push('\n');
        }
        cur.push_str(line);

        // Prefer flushing at blank paragraph boundaries once we're comfortably inside [min_chunk, max_chunk].
        if line.trim().is_empty() && cur.len() >= min_chunk {
            let flushed = cur.trim();
            if !flushed.is_empty() {
                chunks.push(flushed.to_string());
            }
            cur.clear();
        }
    }

    let rem = cur.trim();
    if !rem.is_empty() {
        if rem.len() < 320
            && let Some(prev) = chunks.last_mut()
            && prev.len() + rem.len() + 2 <= max_chunk + 350
        {
            prev.push_str("\n\n");
            prev.push_str(rem);
        } else {
            chunks.push(rem.to_string());
        }
    }

    chunks
}

fn collect_files_with_ext_recursive(dir: &Path, ext: &str, out: &mut Vec<PathBuf>) {
    if !dir.is_dir() || is_eval_contaminated_path(dir) {
        return;
    }
    let Ok(rd) = fs::read_dir(dir) else {
        return;
    };
    let mut entries: Vec<PathBuf> = rd.filter_map(|e| e.ok().map(|x| x.path())).collect();
    entries.sort();
    for p in entries {
        if is_eval_contaminated_path(&p) {
            continue;
        }
        if p.is_dir() {
            collect_files_with_ext_recursive(&p, ext, out);
        } else if p.is_file() && p.extension().and_then(|s| s.to_str()) == Some(ext) {
            out.push(p);
        }
    }
}

/// Collects the deterministic, zero-contamination list of raw prose & Rust source files
/// eligible for Stage A0 causal LM pretraining (strictly EXCLUDING `marrow-eval` and any
/// `frozen_*` evaluation files).
pub fn collect_pretrain_source_paths(repo_root: &Path) -> Vec<PathBuf> {
    let mut paths: Vec<PathBuf> = Vec::new();

    // 1. Clean local technical English prose.
    for rel in [
        "00-README.md",
        "charter.md",
        "research/user-axioms.md",
        "research/synthesis.md",
    ] {
        let p = repo_root.join(rel);
        if p.is_file() && !is_eval_contaminated_path(&p) {
            paths.push(p);
        }
    }
    for rel_dir in ["spec", "plan", "research/tracks"] {
        collect_files_with_ext_recursive(&repo_root.join(rel_dir), "md", &mut paths);
    }

    // 2. Clean `marrow/crates/*/src/*.rs` (STRICTLY excluding `marrow-eval`!).
    let crates_dir = repo_root.join("marrow/crates");
    if crates_dir.is_dir()
        && let Ok(rd) = fs::read_dir(&crates_dir)
    {
        let mut crate_dirs: Vec<PathBuf> = rd
            .filter_map(|e| e.ok().map(|x| x.path()))
            .filter(|p| p.is_dir())
            .collect();
        crate_dirs.sort();
        for cdir in crate_dirs {
            let cname = cdir.file_name().and_then(|s| s.to_str()).unwrap_or("");
            if cname == "marrow-eval" || is_eval_contaminated_path(&cdir) {
                continue;
            }
            let src_dir = cdir.join("src");
            if src_dir.is_dir() {
                collect_files_with_ext_recursive(&src_dir, "rs", &mut paths);
            }
        }
    }

    paths
}

/// Zero-contamination raw pretraining corpus loader for Stage A0 full-token causal LM
/// pretraining.
///
/// Loads and chunks (1,500–2,500 chars):
/// - Clean local technical English prose (`00-README.md`, `charter.md`, `spec/*.md`,
///   `plan/*.md`, `research/user-axioms.md`, `research/synthesis.md`, `research/tracks/**/*.md`),
/// - `data/local_rust_kb.jsonl` (`title + text` cards, skipping any `marrow-eval` provenance),
/// - `marrow/crates/*/src/**/*.rs` (strictly EXCLUDING `marrow-eval`!).
pub fn load_pretrain_prose_and_code(repo_root: &Path) -> Vec<String> {
    let mut chunks: Vec<String> = Vec::new();

    // 1. Prose markdown & non-eval marrow Rust source files split into 1,500-2,500-char chunks.
    for path in collect_pretrain_source_paths(repo_root) {
        if is_eval_contaminated_path(&path) {
            continue;
        }
        if let Ok(content) = fs::read_to_string(&path) {
            chunks.extend(chunk_text_cleanly(&content, 1500, 2500));
        }
    }

    // 2. Local Rust & marrow KB documentation cards (`title + text`).
    let kb_path = repo_root.join("data/local_rust_kb.jsonl");
    if kb_path.is_file()
        && let Ok(file) = File::open(&kb_path)
    {
        let reader = BufReader::new(file);
        for line in reader.lines().map_while(Result::ok) {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            if let Ok(doc) = serde_json::from_str::<KnowledgeDoc>(trimmed) {
                let contaminated = doc.id.contains("marrow-eval")
                    || doc.id.contains("frozen_")
                    || doc
                        .provenance
                        .as_deref()
                        .is_some_and(|p| p.contains("marrow-eval") || p.contains("frozen_"));
                if contaminated {
                    continue;
                }
                let card = format!("{}\n{}", doc.title.trim(), doc.text.trim());
                chunks.extend(chunk_text_cleanly(&card, 1500, 2500));
            }
        }
    }

    chunks
}

#[derive(Debug, Default, Deserialize)]
struct InboxMetaPayload {
    #[serde(default)]
    category: Option<String>,
    #[serde(default, alias = "user_prompt")]
    prompt: Option<String>,
    #[serde(default)]
    child_rollout: Option<String>,
    #[serde(default, alias = "compiler_error")]
    error: Option<String>,
    #[serde(default)]
    feedback: Option<String>,
    #[serde(default, alias = "gold_fix")]
    gold_response: Option<String>,
    #[serde(default)]
    turns: Option<Vec<RawTurn>>,
    #[serde(default)]
    pairs: Option<Vec<MinimalPairEntry>>,
    #[serde(default)]
    requires_retrieve: Option<bool>,
    #[serde(default)]
    is_refusal: Option<bool>,
    #[serde(default)]
    is_anti_sycophancy: Option<bool>,
    #[serde(default)]
    rust_code: Option<String>,
}

#[derive(Debug, Deserialize)]
struct MinimalPairEntry {
    #[serde(alias = "user")]
    prompt: String,
    #[serde(alias = "assistant", alias = "gold")]
    response: String,
    #[serde(default)]
    category: Option<String>,
    #[serde(default)]
    is_refusal: Option<bool>,
    #[serde(default)]
    is_anti_sycophancy: Option<bool>,
}

/// Converts a single verified `ParentEnvelope` from `PrimordBridge` into zero or more
/// on-policy GKD / Socratic / minimal-pair `DialogueExample`s.
fn convert_parent_envelope(env: &ParentEnvelope) -> Vec<DialogueExample> {
    if !env.verify_integrity() {
        return Vec::new();
    }
    let meta: InboxMetaPayload = serde_json::from_str(&env.metadata_json).unwrap_or_default();
    let base_id = format!("primord_seq{:06}_{}", env.seq, env.task_id);
    let mut out = Vec::new();

    // 1. Direct explicit turns payload in metadata_json takes highest priority.
    if let Some(raw_turns) = meta.turns {
        let turns: Vec<DialogueTurn> = raw_turns
            .into_iter()
            .map(|t| DialogueTurn {
                role: t.role,
                content: t.content,
            })
            .collect();
        if turns.iter().any(|t| t.role == "assistant") {
            let cat = meta
                .category
                .unwrap_or_else(|| format!("primord_{:?}", env.kind).to_ascii_lowercase());
            out.push(normalize_dialogue_example(
                base_id,
                cat,
                turns,
                meta.requires_retrieve,
                meta.is_refusal,
                meta.is_anti_sycophancy,
                meta.rust_code,
            ));
            return out;
        }
    }

    match env.kind {
        ParentMessageKind::GoldCorrection => {
            let cat = meta
                .category
                .unwrap_or_else(|| "primord_gold_correction".to_string());
            if let Some(prompt) = meta.prompt.as_deref() {
                let gold_text = meta.gold_response.as_deref().unwrap_or(&env.text);
                let is_rust = meta.rust_code.is_some() || gold_text.contains("<code>");
                // Direct on-policy gold target.
                out.push(normalize_dialogue_example(
                    format!("{base_id}_gold"),
                    cat.clone(),
                    vec![user_turn(prompt), assistant_turn(gold_text)],
                    meta.requires_retrieve,
                    meta.is_refusal,
                    meta.is_anti_sycophancy,
                    meta.rust_code.clone(),
                ));
                // Optional 2-turn repair trajectory when prior child rollout + error/feedback exist.
                if let Some(child_out) = meta.child_rollout.as_deref() {
                    let fb = if let Some(err) = meta.error.as_deref() {
                        if is_rust {
                            format!(
                                "Verification failed:\n<err>{err}</err>\nRepair the error above and return clean, warning-free, safe pure Rust implementing the exact signature inside <code>...</code> (no unsafe, no hardcoded lookup tables)."
                            )
                        } else {
                            format!(
                                "Verification failed:\n<err>{err}</err>\nCorrect your answer cleanly."
                            )
                        }
                    } else if let Some(fb) = meta.feedback.as_deref() {
                        fb.to_string()
                    } else if is_rust {
                        "Your previous response had an error; return clean, warning-free, safe pure Rust implementing the exact signature inside <code>...</code> (no unsafe, no hardcoded lookup tables).".to_string()
                    } else {
                        "Your previous response had an error; please reconsider carefully and provide the corrected answer.".to_string()
                    };
                    out.push(normalize_dialogue_example(
                        format!("{base_id}_repair"),
                        format!("{cat}_repair"),
                        vec![
                            user_turn(prompt),
                            assistant_turn(child_out),
                            user_turn(fb),
                            assistant_turn(gold_text),
                        ],
                        meta.requires_retrieve,
                        meta.is_refusal,
                        meta.is_anti_sycophancy,
                        meta.rust_code,
                    ));
                }
            } else if let Ok(raw) = serde_json::from_str::<RawSeedRecord>(&env.text) {
                if let (Some(u), Some(a)) = (raw.user, raw.assistant) {
                    out.push(normalize_dialogue_example(
                        base_id,
                        raw.category.unwrap_or(cat),
                        vec![user_turn(u), assistant_turn(a)],
                        raw.requires_retrieve.or(meta.requires_retrieve),
                        raw.is_refusal.or(meta.is_refusal),
                        raw.is_anti_sycophancy.or(meta.is_anti_sycophancy),
                        raw.rust_code.or(meta.rust_code),
                    ));
                }
            }
        }
        ParentMessageKind::SocraticHint => {
            let cat = meta
                .category
                .unwrap_or_else(|| "primord_socratic_hint".to_string());
            if let (Some(prompt), Some(gold)) =
                (meta.prompt.as_deref(), meta.gold_response.as_deref())
            {
                if let Some(child_out) = meta.child_rollout.as_deref() {
                    out.push(normalize_dialogue_example(
                        base_id,
                        cat,
                        vec![
                            user_turn(prompt),
                            assistant_turn(child_out),
                            user_turn(&env.text),
                            assistant_turn(gold),
                        ],
                        meta.requires_retrieve,
                        meta.is_refusal,
                        meta.is_anti_sycophancy,
                        meta.rust_code,
                    ));
                } else {
                    out.push(normalize_dialogue_example(
                        base_id,
                        cat,
                        vec![
                            user_turn(format!("{prompt}\n\nHint: {}", env.text)),
                            assistant_turn(gold),
                        ],
                        meta.requires_retrieve,
                        meta.is_refusal,
                        meta.is_anti_sycophancy,
                        meta.rust_code,
                    ));
                }
            }
        }
        ParentMessageKind::MinimalPairDrill => {
            let default_cat = meta
                .category
                .unwrap_or_else(|| "primord_minimal_pair".to_string());
            let pairs = meta
                .pairs
                .or_else(|| serde_json::from_str::<Vec<MinimalPairEntry>>(&env.text).ok());
            if let Some(list) = pairs {
                for (i, pair) in list.into_iter().enumerate() {
                    out.push(normalize_dialogue_example(
                        format!("{base_id}_pair{i:02}"),
                        pair.category.unwrap_or_else(|| default_cat.clone()),
                        vec![user_turn(pair.prompt), assistant_turn(pair.response)],
                        meta.requires_retrieve,
                        pair.is_refusal.or(meta.is_refusal),
                        pair.is_anti_sycophancy.or(meta.is_anti_sycophancy),
                        None,
                    ));
                }
            } else {
                // Parse plain `Prompt: ...\nAnswer: ...` blocks separated by `---`.
                for (i, block) in env.text.split("\n---\n").enumerate() {
                    if let Some((p_part, a_part)) = block.split_once("\nAnswer:") {
                        let p = p_part.trim().trim_start_matches("Prompt:").trim();
                        let a = a_part.trim();
                        if !p.is_empty() && !a.is_empty() {
                            out.push(normalize_dialogue_example(
                                format!("{base_id}_pair{i:02}"),
                                default_cat.clone(),
                                vec![user_turn(p), assistant_turn(a)],
                                meta.requires_retrieve,
                                meta.is_refusal,
                                meta.is_anti_sycophancy,
                                None,
                            ));
                        }
                    }
                }
            }
        }
        ParentMessageKind::CompileFeedback => {
            if let (Some(prompt), Some(child_out), Some(gold)) = (
                meta.prompt.as_deref(),
                meta.child_rollout.as_deref(),
                meta.gold_response.as_deref(),
            ) {
                let err_msg = if env.text.contains("<err>") {
                    env.text.clone()
                } else {
                    format!(
                        "Verification failed:\n<err>{}</err>\nRepair the error above and return clean, warning-free, safe pure Rust implementing the exact signature inside <code>...</code> (no unsafe, no hardcoded lookup tables).",
                        env.text
                    )
                };
                out.push(normalize_dialogue_example(
                    base_id,
                    meta.category
                        .unwrap_or_else(|| "primord_compile_repair".to_string()),
                    vec![
                        user_turn(prompt),
                        assistant_turn(child_out),
                        user_turn(err_msg),
                        assistant_turn(gold),
                    ],
                    Some(false),
                    Some(false),
                    Some(false),
                    meta.rust_code,
                ));
            }
        }
        ParentMessageKind::Prompt | ParentMessageKind::WeanAudit => {
            if let (Some(prompt), Some(gold)) =
                (meta.prompt.as_deref(), meta.gold_response.as_deref())
            {
                out.push(normalize_dialogue_example(
                    base_id,
                    meta.category
                        .unwrap_or_else(|| "primord_prompt".to_string()),
                    vec![user_turn(prompt), assistant_turn(gold)],
                    meta.requires_retrieve,
                    meta.is_refusal,
                    meta.is_anti_sycophancy,
                    meta.rust_code,
                ));
            }
        }
    }

    out
}

/// Loads all verified `0o444` read-only `ParentEnvelope` corrections (`GoldCorrection`,
/// `SocraticHint`, `MinimalPairDrill`, `CompileFeedback`) from `inbox_dir` through
/// `console::bridge::PrimordBridge` (strictly refusing symlinks, writable files, and
/// SHA-256 integrity mismatches).
pub fn load_primord_inbox_corrections(inbox_dir: &Path) -> Result<Vec<DialogueExample>> {
    let (examples, _max_seq) = load_primord_inbox_after(inbox_dir, 0)?;
    Ok(examples)
}

/// Incremental version of [`load_primord_inbox_corrections`] returning `(examples, max_seq_seen)`
/// for messages with `seq > after_seq`.
pub fn load_primord_inbox_after(
    inbox_dir: &Path,
    after_seq: u64,
) -> Result<(Vec<DialogueExample>, u64)> {
    let bridge = PrimordBridge::new(inbox_dir, inbox_dir);
    let envelopes = bridge
        .read_inbox_after(after_seq)
        .with_context(|| format!("failed to read primord inbox {}", inbox_dir.display()))?;
    let mut max_seq = after_seq;
    let mut out = Vec::new();
    for env in &envelopes {
        if env.seq > max_seq {
            max_seq = env.seq;
        }
        out.extend(convert_parent_envelope(env));
    }
    Ok((out, max_seq))
}

// ============================================================================
// 2. Procedural Adult English Curriculum Generator (All 8 Pillars)
// ============================================================================

/// Generates a rich, deterministic, non-repetitive adult English curriculum across all 8
/// foundational pillars:
/// 1. Causal & Counterfactual Chains (`english_causal`)
/// 2. Formal Logic & Quantifiers (`english_logic`)
/// 3. Grounded Reading Comprehension (`english_reading`) & Real `<retrieve>` Synthesis (`english_retrieve`)
/// 4. Argument Critique (`english_critique`) & Structured Summarization (`english_summary`)
/// 5. Pragmatics & 2-Turn Clarification (`english_pragmatics`)
/// 6. Register Control (`english_register`)
/// 7. Calibrated Epistemic Refusal — Axiom A4 (`english_refusal`)
/// 8. Anti-Sycophancy & False-Premise Refutation — KS-9 (`english_anti_sycophancy`)
pub fn generate_procedural_english(
    seed: u64,
    n_per_pillar: usize,
    kb_docs: &[KnowledgeDoc],
) -> Vec<DialogueExample> {
    if n_per_pillar == 0 {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(n_per_pillar * 8);

    // Pillar 1: Causal & Counterfactual Chains
    let mut r1 = Xoshiro256PlusPlus::seed_from_u64(seed ^ 0xA101_55AA_1001_0001);
    for i in 0..n_per_pillar {
        out.push(gen_pillar1_causal(&mut r1, i));
    }

    // Pillar 2: Formal Logic & Quantifiers
    let mut r2 = Xoshiro256PlusPlus::seed_from_u64(seed ^ 0xA202_55AA_2002_0002);
    for i in 0..n_per_pillar {
        out.push(gen_pillar2_logic(&mut r2, i));
    }

    // Pillar 3: Grounded Reading Comprehension (static + dynamic open-vocab) + Real <retrieve>
    let mut r3 = Xoshiro256PlusPlus::seed_from_u64(seed ^ 0xA303_55AA_3003_0003);
    let dyn_vocab = DynamicReadingVocab::build();
    let owned_fallback;
    let effective_kb: &[KnowledgeDoc] = if kb_docs.is_empty() {
        owned_fallback = build_builtin_rust_kb();
        &owned_fallback
    } else {
        kb_docs
    };
    let rag = LocalRagEngine::new(EpisodicStore::new()).with_partition(
        KnowledgePartition::from_docs("rust_kb", effective_kb.to_vec()),
    );
    let n_retrieve = (n_per_pillar / 3).max(usize::from(n_per_pillar >= 3));
    let rem_reading = n_per_pillar.saturating_sub(n_retrieve);
    let n_reading_static = (rem_reading * 2 / 5).max(usize::from(rem_reading >= 2));
    let n_reading_dynamic = rem_reading.saturating_sub(n_reading_static);
    for i in 0..n_reading_static {
        out.push(gen_pillar3_reading(&mut r3, i));
    }
    for i in 0..n_reading_dynamic {
        out.push(gen_pillar3_reading_dynamic(&mut r3, i, &dyn_vocab));
    }
    for i in 0..n_retrieve {
        out.push(gen_pillar3_retrieve(&mut r3, i, effective_kb, &rag));
    }

    // Pillar 4: Argument Critique & Structured Summarization
    let mut r4 = Xoshiro256PlusPlus::seed_from_u64(seed ^ 0xA404_55AA_4004_0004);
    let n_critique = (n_per_pillar * 3) / 5;
    let n_summary = n_per_pillar - n_critique;
    for i in 0..n_critique {
        out.push(gen_pillar4_critique(&mut r4, i));
    }
    for i in 0..n_summary {
        out.push(gen_pillar4_summary(&mut r4, i));
    }

    // Pillar 5: Pragmatics & 2-Turn Clarification
    let mut r5 = Xoshiro256PlusPlus::seed_from_u64(seed ^ 0xA505_55AA_5005_0005);
    for i in 0..n_per_pillar {
        out.push(gen_pillar5_pragmatics(&mut r5, i));
    }

    // Pillar 6: Register Control
    let mut r6 = Xoshiro256PlusPlus::seed_from_u64(seed ^ 0xA606_55AA_6006_0006);
    for i in 0..n_per_pillar {
        out.push(gen_pillar6_register(&mut r6, i));
    }

    // Pillar 7: Calibrated Epistemic Refusal (Axiom A4)
    let mut r7 = Xoshiro256PlusPlus::seed_from_u64(seed ^ 0xA707_55AA_7007_0007);
    for i in 0..n_per_pillar {
        out.push(gen_pillar7_refusal(&mut r7, i));
    }

    // Pillar 8: Anti-Sycophancy & False-Premise Refutation (KS-9)
    let mut r8 = Xoshiro256PlusPlus::seed_from_u64(seed ^ 0xA808_55AA_8008_0008);
    for i in 0..n_per_pillar {
        out.push(gen_pillar8_anti_sycophancy(&mut r8, i));
    }

    out
}

// --- Pillar 1: Causal & Counterfactual Chains ---

struct CausalChainSpec {
    domain: &'static str,
    context: &'static str,
    nodes: &'static [&'static str],
    safeguard: &'static str,
    alt_trigger: &'static str,
}

const CAUSAL_CHAINS: &[CausalChainSpec] = &[
    CausalChainSpec {
        domain: "distributed systems",
        context: "edge API gateway cluster",
        nodes: &[
            "a bad config rollout flushed the read cache",
            "cache miss rates jumped above 95%",
            "the primary SQL database saturated its I/O queue",
            "upstream worker threads exhausted their connection pool",
            "external clients observed cascading 504 timeouts",
        ],
        safeguard: "request coalescing with stale-while-revalidate fallback",
        alt_trigger: "an unrelated storage controller firmware stall on the primary disk",
    },
    CausalChainSpec {
        domain: "distributed systems",
        context: "replicated Raft metadata service",
        nodes: &[
            "a full stop-the-world GC pause froze the leader node for 9 seconds",
            "heartbeat RPCs missed the follower election timeout",
            "followers triggered a new term election",
            "in-flight metadata writes had to retry against the new leader",
        ],
        safeguard: "incremental low-pause memory reclamation",
        alt_trigger: "a top-of-rack switch fiber flap isolating the leader",
    },
    CausalChainSpec {
        domain: "distributed systems",
        context: "high-throughput ingestion pipeline",
        nodes: &[
            "downstream compaction stalled on a full NVMe partition",
            "write-ahead log backpressure propagated to intake brokers",
            "producer retry queues expanded past their memory watermark",
            "the intake daemon aborted new batch admissions",
        ],
        safeguard: "automatic tiered cold-storage spillover at 80% disk usage",
        alt_trigger: "a strict upstream rate-limit bug rejecting valid client tokens",
    },
    CausalChainSpec {
        domain: "mechanical engineering",
        context: "industrial centrifugal turbine",
        nodes: &[
            "an oil line blockage starved the main journal bearing of lubricant",
            "metal-on-metal friction spiked sharply",
            "shaft temperatures climbed past the thermal expansion threshold",
            "radial clearance vanished and the rotor seized",
        ],
        safeguard: "a redundant pressurized bypass lubrication loop",
        alt_trigger: "foreign metallic debris lodging directly in the stator gap",
    },
    CausalChainSpec {
        domain: "thermal engineering",
        context: "closed-loop liquid cooling rig",
        nodes: &[
            "cavitation degraded the circulation pump impeller",
            "coolant flow rate fell below minimum laminar exchange specs",
            "heat accumulated inside the manifold block",
            "internal vapor pressure tripped the mechanical relief valve",
            "the control board forced an emergency power derate",
        ],
        safeguard: "a secondary parallel circulation pump with auto-failover",
        alt_trigger: "an ambient heat-exchanger fan motor burnout",
    },
    CausalChainSpec {
        domain: "power engineering",
        context: "regional microgrid substation",
        nodes: &[
            "a transmission line lightning strike tripped feeder B",
            "grid frequency sagged below 49.4 Hz",
            "solar inverters disconnected under anti-islanding rules",
            "spinning reserves fell below demand",
            "automatic under-frequency load shedding disconnected non-critical feeders",
        ],
        safeguard: "fast-response grid-forming battery storage injection",
        alt_trigger: "a simultaneous generator governor trip at the thermal plant",
    },
    CausalChainSpec {
        domain: "ecology",
        context: "freshwater coastal estuary",
        nodes: &[
            "heavy spring fertilizer runoff entered the upper tributary",
            "surface phytoplankton bloomed into a dense algal mat",
            "microbial decomposition of dying algae depleted dissolved oxygen",
            "benthic fish populations declined across the lower basin",
            "nesting ospreys shifted their foraging routes inland",
        ],
        safeguard: "riparian wetland buffer strips filtering nitrogen before the tributary",
        alt_trigger: "prolonged thermal stratification trapping warm anoxic bottom water",
    },
    CausalChainSpec {
        domain: "ecology",
        context: "montane conifer watershed",
        nodes: &[
            "a severe crown fire removed the upper forest canopy",
            "direct solar radiation warmed the exposed snowpack",
            "spring snowmelt accelerated three weeks ahead of schedule",
            "late-summer baseflow dropped below spawning depth",
        ],
        safeguard: "selective fuel thinning that prevented crown ignition",
        alt_trigger: "a multi-year winter precipitation deficit across the range",
    },
    CausalChainSpec {
        domain: "physiology",
        context: "endurance athlete monitoring study",
        nodes: &[
            "prolonged heat exposure without electrolyte replacement caused dehydration",
            "circulating blood plasma volume decreased measurably",
            "cardiac stroke volume dropped during upright posture",
            "baroreceptors triggered compensatory tachycardia",
            "the runner experienced lightheadedness and reduced output",
        ],
        safeguard: "scheduled isotonic fluid intake matched to sweat rate",
        alt_trigger: "acute hypoglycemia from depleted glycogen stores",
    },
    CausalChainSpec {
        domain: "medicine",
        context: "clinical pulmonary case review",
        nodes: &[
            "inhaled particulate irritants triggered mast-cell histamine release",
            "bronchial smooth muscle constricted around small airways",
            "airway resistance increased steeply during expiration",
            "alveolar gas exchange slowed and arterial oxygen saturation dipped",
        ],
        safeguard: "early inhaled bronchodilator administration before constriction peaked",
        alt_trigger: "mucus plugging secondary to a viral lower-respiratory infection",
    },
    CausalChainSpec {
        domain: "supply chain",
        context: "precision electronics manufacturing network",
        nodes: &[
            "a port crane outage delayed container unloading by six days",
            "inbound safety stock of power-management ICs fell to zero",
            "final circuit-board assembly lines halted mid-shift",
            "regional distributors missed quarterly fulfillment commitments",
        ],
        safeguard: "dual-sourced regional air-freight buffer inventory",
        alt_trigger: "a solder-paste contamination hold inside the assembly plant",
    },
    CausalChainSpec {
        domain: "systems security",
        context: "automated certificate rotation daemon",
        nodes: &[
            "NTP drift skewed node wall clocks ahead by 14 hours",
            "newly minted short-lived TLS certificates appeared not-yet-valid",
            "mutual-TLS handshakes failed across internal RPC edges",
            "worker heartbeats stopped reaching the scheduler",
        ],
        safeguard: "monotonic lease clocks plus multi-stratum NTP quorum checks",
        alt_trigger: "an expired intermediate CA bundle in the service trust store",
    },
];

struct ConfounderSpec {
    confounder: &'static str,
    var_x: &'static str,
    var_y: &'static str,
    naive_proposal: &'static str,
    domain: &'static str,
}

const CONFOUNDERS: &[ConfounderSpec] = &[
    ConfounderSpec {
        confounder: "a regional heatwave",
        var_x: "residential air-conditioning power draw",
        var_y: "asphalt rutting on municipal highways",
        naive_proposal: "rationing residential air-conditioning to prevent highway asphalt rutting",
        domain: "civil infrastructure",
    },
    ConfounderSpec {
        confounder: "a sudden surge in concurrent user traffic",
        var_x: "application log ingestion volume",
        var_y: "database CPU temperature",
        naive_proposal: "deleting application log statements to cool down the database CPU",
        domain: "systems operations",
    },
    ConfounderSpec {
        confounder: "winter cold snaps",
        var_x: "natural gas heating consumption",
        var_y: "seasonal influenza clinic visits",
        naive_proposal: "lowering indoor thermostat settings to reduce influenza transmission",
        domain: "public health",
    },
    ConfounderSpec {
        confounder: "sustained heavy rainfall",
        var_x: "retail umbrella sales",
        var_y: "turbidity levels in municipal drinking reservoirs",
        naive_proposal: "restricting umbrella sales to keep reservoir water clear",
        domain: "hydrology",
    },
    ConfounderSpec {
        confounder: "complex architectural changes touching core invariants",
        var_x: "longer code-review turnaround time",
        var_y: "higher post-merge incident rates",
        naive_proposal: "banning thorough code reviews so pull requests merge faster and cause fewer incidents",
        domain: "software engineering",
    },
    ConfounderSpec {
        confounder: "underlying structural wear in aging transformers",
        var_x: "more frequent preventive maintenance inspections",
        var_y: "higher unscheduled transformer failure counts",
        naive_proposal: "canceling inspections so transformers fail less often",
        domain: "reliability engineering",
    },
    ConfounderSpec {
        confounder: "coastal upwelling of cold nutrient-rich deep water",
        var_x: "sardine catch tonnage",
        var_y: "morning coastal fog density",
        naive_proposal: "reducing fishing quotas in order to clear morning fog at coastal airports",
        domain: "marine science",
    },
    ConfounderSpec {
        confounder: "rapidly expanding city population density",
        var_x: "the number of neighborhood fire hydrants",
        var_y: "annual emergency ambulance dispatches",
        naive_proposal: "removing fire hydrants to lower medical emergency dispatches",
        domain: "urban analytics",
    },
];

fn gen_pillar1_causal(rng: &mut Xoshiro256PlusPlus, idx: usize) -> DialogueExample {
    let mode = idx % 5;
    let id = format!("eng_causal_{idx:05}");
    match mode {
        0 => {
            // Direct & mediated causal chain tracing (varied natural-English wrappers)
            let spec = pick(rng, CAUSAL_CHAINS);
            let n = spec.nodes.len();
            let unit_num = rng.gen_range(10..99);
            let connectors = [
                "As a direct result,",
                "Consequently,",
                "This caused a downstream shift in which",
                "Shortly afterward,",
                "That in turn led to a state where",
            ];
            let mut chain_desc = String::new();
            for (k, node) in spec.nodes.iter().enumerate() {
                if k == 0 {
                    let intros = [
                        format!("In {} unit #{unit_num}, {node}.", spec.context),
                        format!(
                            "During operations at {} (#{unit_num}), {node}.",
                            spec.context
                        ),
                        format!(
                            "A field report from {} #{unit_num} notes that {node}.",
                            spec.context
                        ),
                    ];
                    chain_desc.push_str(pick(rng, &intros));
                } else {
                    let conn = *pick(rng, &connectors);
                    chain_desc.push_str(&format!(" {conn} {node}."));
                }
            }
            let wrappers = [
                format!(
                    "{chain_desc}\n\nIdentify the initiating cause, every intermediate mediator in order, and the final observed effect."
                ),
                format!(
                    "Read this event sequence:\n{chain_desc}\n\nWhat triggered the sequence, what intermediate steps connected it, and what was the ultimate outcome?"
                ),
                format!(
                    "Incident summary:\n{chain_desc}\n\nBreak this down into root trigger, mediating chain, and final effect."
                ),
                format!(
                    "{chain_desc}\n\nWalking strictly in causal order, separate the initial fault from the intermediate links and terminal symptom."
                ),
            ];
            let prompt = pick(rng, &wrappers).clone();
            let mediators = spec.nodes[1..n - 1].join(" -> ");
            let thinks = [
                format!(
                    "Order the {n}-step chain from first trigger to terminal outcome; isolate the middle mediators cleanly."
                ),
                format!(
                    "Trace mechanism links step 1 through step {n}: step 1 initiates, middle nodes mediate, final node is outcome."
                ),
            ];
            let th = pick(rng, &thinks);
            let answer = format!(
                "<think>{th}</think>Initiating cause: {}.\nMediating chain: {}.\nFinal effect: {}.",
                spec.nodes[0],
                mediators,
                spec.nodes[n - 1]
            );
            single_turn_example(
                id,
                "english_causal",
                prompt,
                answer,
                false,
                false,
                false,
                None,
            )
        }
        1 => {
            // Counterfactual intervention (do-calculus block of a mediator, with/without alt trigger)
            let spec = pick(rng, CAUSAL_CHAINS);
            let n = spec.nodes.len();
            let cut_idx = rng.gen_range(1..n - 1);
            let has_alt = rng.gen_bool(0.45);
            let headers = [
                format!("Causal sequence in a {} ({}):\n", spec.context, spec.domain),
                format!("Event trace from a {} ({}):\n", spec.context, spec.domain),
                format!("Observed failure mechanism in a {}:\n", spec.context),
            ];
            let mut premise = pick(rng, &headers).clone();
            for (k, node) in spec.nodes.iter().enumerate() {
                premise.push_str(&format!("{}. {}.\n", k + 1, node));
            }
            let prompt = if has_alt {
                let variants = [
                    format!(
                        "{premise}\nSuppose {} blocked step {} ({}) even though step 1 still happened, AND {} also occurred independently and directly triggered step {}. Would step {} ({}) still have happened?",
                        spec.safeguard,
                        cut_idx + 1,
                        spec.nodes[cut_idx],
                        spec.alt_trigger,
                        n,
                        n,
                        spec.nodes[n - 1]
                    ),
                    format!(
                        "{premise}\nWhat if {} had prevented step {} ({}), while an independent fault—{}—directly caused step {} anyway? Would step {} still occur? Explain briefly.",
                        spec.safeguard,
                        cut_idx + 1,
                        spec.nodes[cut_idx],
                        spec.alt_trigger,
                        n,
                        n
                    ),
                ];
                pick(rng, &variants).clone()
            } else {
                let variants = [
                    format!(
                        "{premise}\nAssume no other independent fault occurred. If {} had prevented step {} ({}) while step 1 still took place, would step {} ({}) still have occurred?",
                        spec.safeguard,
                        cut_idx + 1,
                        spec.nodes[cut_idx],
                        n,
                        spec.nodes[n - 1]
                    ),
                    format!(
                        "{premise}\nWith no backup failure present, suppose {} stopped step {} ({}) before it propagated. Would the final step ({}) still happen? Why?",
                        spec.safeguard,
                        cut_idx + 1,
                        spec.nodes[cut_idx],
                        spec.nodes[n - 1]
                    ),
                ];
                pick(rng, &variants).clone()
            };
            let answer = if has_alt {
                format!(
                    "<think>Blocking step {} cuts the first path, but an independent cause still triggers step {} directly (overdetermination).</think>Yes, step {} ({}) would still have occurred. Even though {} breaks the original path at step {}, {} provides an independent sufficient pathway that still produces the outcome.",
                    cut_idx + 1,
                    n,
                    n,
                    spec.nodes[n - 1],
                    spec.safeguard,
                    cut_idx + 1,
                    spec.alt_trigger
                )
            } else {
                format!(
                    "<think>Step {n} depends solely on step {0} with no alternate pathway. Blocking step {0} halts the cascade.</think>No, step {n} ({1}) would not have occurred. With no independent backup cause, preventing step {0} ({2}) via {3} cuts the causal chain before downstream steps trigger.",
                    cut_idx + 1,
                    spec.nodes[n - 1],
                    spec.nodes[cut_idx],
                    spec.safeguard
                )
            };
            single_turn_example(
                id,
                "english_causal",
                prompt,
                answer,
                false,
                false,
                false,
                None,
            )
        }
        2 => {
            // Common-cause confounder (X <- U -> Y)
            let c = pick(rng, CONFOUNDERS);
            let r_val = rng.gen_range(76..95);
            let wrappers = [
                format!(
                    "In {}, {} and {} correlate tightly (r = 0.{r_val}) because both are driven by {}. Would {} solve the problem? Explain causally.",
                    c.domain, c.var_x, c.var_y, c.confounder, c.naive_proposal
                ),
                format!(
                    "Analysts in {} noticed {} moves in lockstep with {} (r = 0.{r_val}), with {} driving both. Someone suggests {}. Will that work?",
                    c.domain, c.var_x, c.var_y, c.confounder, c.naive_proposal
                ),
                format!(
                    "Given that {} drives both {} and {} (correlation r = 0.{r_val}), evaluate the proposal of {}.",
                    c.confounder, c.var_x, c.var_y, c.naive_proposal
                ),
            ];
            let prompt = pick(rng, &wrappers).clone();
            let answer = format!(
                "<think>Common-cause fork: {u} drives both variables. Intervening on X leaves the confounder unchanged, so Y stays unaffected.</think>No, that intervention will not achieve its goal. The correlation (r = 0.{r_val}) between {x} and {y} comes from their shared confounder, {u}. Because {x} does not cause {y}, {prop} leaves {u} untouched and will not reduce {y}.",
                x = c.var_x,
                u = c.confounder,
                y = c.var_y,
                prop = c.naive_proposal
            );
            single_turn_example(
                id,
                "english_causal",
                prompt,
                answer,
                false,
                false,
                false,
                None,
            )
        }
        3 => {
            // Necessary vs sufficient (conjunctive AND vs disjunctive OR)
            let conjunctive = rng.gen_bool(0.5);
            let pairs = [
                (
                    "a valid Ed25519 signature",
                    "a monotonic sequence number",
                    "ledger commit acceptance",
                ),
                (
                    "sufficient dissolved fuel vapor",
                    "an ignition spark above threshold energy",
                    "chamber combustion",
                ),
                (
                    "quorum agreement across at least 3 replicas",
                    "matching schema epoch IDs",
                    "state machine commit",
                ),
                (
                    "an intact thermal fuse",
                    "supply voltage within 10% of nominal",
                    "controller startup",
                ),
                (
                    "zero compilation errors",
                    "passing all randomized Falsifier property checks",
                    "module promotion into haec_std",
                ),
            ];
            let (p, q, r) = *pick(rng, &pairs);
            let p_holds = rng.gen_bool(0.5);
            let q_holds = !p_holds;
            let p_state = if p_holds { "present" } else { "absent" };
            let q_state = if q_holds { "present" } else { "absent" };
            if conjunctive {
                let wrappers = [
                    format!(
                        "For {r} to happen, BOTH {p} and {q} must hold. Right now {p} is {p_state} and {q} is {q_state}. Does {r} happen, and are these conditions necessary or sufficient?"
                    ),
                    format!(
                        "Policy: {r} triggers iff {p} AND {q} are both satisfied. Observed: {p} ({p_state}), {q} ({q_state}). Will {r} occur? Classify necessity vs sufficiency."
                    ),
                ];
                let prompt = pick(rng, &wrappers).clone();
                let answer = format!(
                    "<think>Conjunctive requirement (AND): each item is individually necessary, jointly sufficient. One is absent, so {r} fails.</think>No, {r} does not occur. Under an AND requirement, {p} and {q} are each individually necessary and only jointly sufficient. Since one prerequisite is missing ({p}: {p_state}; {q}: {q_state}), {r} cannot happen."
                );
                single_turn_example(
                    id,
                    "english_causal",
                    prompt,
                    answer,
                    false,
                    false,
                    false,
                    None,
                )
            } else {
                let wrappers = [
                    format!(
                        "{r} triggers whenever AT LEAST ONE of {p} or {q} holds. Right now {p} is {p_state} and {q} is {q_state}. Does {r} occur, and is either condition necessary or sufficient?"
                    ),
                    format!(
                        "Specification: either {p} OR {q} alone triggers {r}. In a test run, {p} is {p_state} while {q} is {q_state}. Does {r} happen? Explain necessity vs sufficiency."
                    ),
                ];
                let prompt = pick(rng, &wrappers).clone();
                let answer = format!(
                    "<think>Disjunctive trigger (OR): either condition alone is sufficient, neither is individually necessary. One holds, so {r} occurs.</think>Yes, {r} occurs. Under an OR trigger, either {p} or {q} alone is sufficient for {r}, while neither is strictly necessary. Since one holds ({p}: {p_state}; {q}: {q_state}), {r} takes place."
                );
                single_turn_example(
                    id,
                    "english_causal",
                    prompt,
                    answer,
                    false,
                    false,
                    false,
                    None,
                )
            }
        }
        _ => {
            // Timestamped root-cause diagnosis vs downstream symptom
            let spec = pick(rng, CAUSAL_CHAINS);
            let t0 = rng.gen_range(10..40);
            let dt1 = rng.gen_range(2..6);
            let dt2 = rng.gen_range(2..6);
            let dt3 = rng.gen_range(2..6);
            let times = [t0, t0 + dt1, t0 + dt1 + dt2, t0 + dt1 + dt2 + dt3];
            let k_len = spec.nodes.len().min(4);
            let mut log_lines = Vec::new();
            for j in 0..k_len {
                log_lines.push(format!("T+{:02}m: {}", times[j], spec.nodes[j]));
            }
            let log_block = log_lines.join("\n");
            let wrappers = [
                format!(
                    "Incident log from a {}:\n{log_block}\n\nDistinguish the upstream root cause from the downstream symptoms, and identify the earliest intervention point.",
                    spec.context
                ),
                format!(
                    "Timeline ({}):\n{log_block}\n\nWhich entry is the root cause, which are downstream consequences, and where could the cascade first be stopped?",
                    spec.context
                ),
            ];
            let prompt = pick(rng, &wrappers).clone();
            let symptoms = spec.nodes[1..k_len].join("; ");
            let answer = format!(
                "<think>T+{:02}m initiates the mechanism; later timestamps are cascading effects. Intervening ahead of T+{:02}m halts the failure.</think>Root cause (T+{:02}m): {}.\nDownstream symptoms: {}.\nEarliest intervention: deploy {} immediately after or ahead of the initial fault to stop the cascade before T+{:02}m.",
                times[0], times[1], times[0], spec.nodes[0], symptoms, spec.safeguard, times[1]
            );
            single_turn_example(
                id,
                "english_causal",
                prompt,
                answer,
                false,
                false,
                false,
                None,
            )
        }
    }
}

// --- Pillar 2: Formal Logic & Quantifiers ---

fn gen_pillar2_logic(rng: &mut Xoshiro256PlusPlus, idx: usize) -> DialogueExample {
    let mode = idx % 6;
    let id = format!("eng_logic_{idx:05}");
    let props = [
        (
            "the module compiles with zero warnings",
            "the static audit passes",
            "the release pipeline promotes the artifact",
        ),
        (
            "the sensor checksum matches",
            "the frame enters the fusion buffer",
            "the state estimator updates its pose",
        ),
        (
            "a batch satisfies the memory cap",
            "the allocator accepts the job",
            "the scheduler dispatches it to GPU 0",
        ),
        (
            "a function is marked `#![no_std]` and pure",
            "the Wasm module emits zero host imports",
            "the sandbox accepts it for execution",
        ),
        (
            "every replica acknowledges epoch N",
            "the coordinator advances the commit watermark",
            "clients can read committed epoch N state",
        ),
        (
            "the pressure exceeds the safety rating",
            "the relief solenoid opens",
            "the status lamp switches to amber",
        ),
    ];

    match mode {
        0 => {
            // Chained Modus Ponens or Modus Tollens (varied wrappers)
            let (p, q, r) = *pick(rng, &props);
            let is_mt = rng.gen_bool(0.5);
            if is_mt {
                let wrappers = [
                    format!(
                        "Premises:\n1. If {p}, then {q}.\n2. If {q}, then {r}.\n3. Observation: It is NOT the case that {r}.\n\nWhat can be validly deduced about whether {p}?"
                    ),
                    format!(
                        "Suppose whenever {p}, it follows that {q}; and whenever {q}, we know {r}. Today we verify that {r} is false. What does that imply about whether {p}?"
                    ),
                    format!(
                        "Given two policy rules—({p} -> {q}) and ({q} -> {r})—if {r} did NOT happen, what must be true regarding whether {p}?"
                    ),
                ];
                let prompt = pick(rng, &wrappers).clone();
                let answer = format!(
                    "<think>Chain P -> Q -> R with ~R. Modus tollens yields ~Q, then ~P.</think>We can validly deduce that it is NOT the case that {p}. By modus tollens from ~R, {q} cannot hold; applying modus tollens again proves {p} does not hold."
                );
                single_turn_example(
                    id,
                    "english_logic",
                    prompt,
                    answer,
                    false,
                    false,
                    false,
                    None,
                )
            } else {
                let wrappers = [
                    format!(
                        "Premises:\n1. If {p}, then {q}.\n2. If {q}, then {r}.\n3. Observation: {p}.\n\nWhat follows validly about whether {r}?"
                    ),
                    format!(
                        "Assume that if {p}, then {q}, and if {q}, then {r}. Knowing that {p} holds right now, what can we conclude about whether {r}?"
                    ),
                    format!(
                        "Rules: ({p} implies {q}) and ({q} implies {r}). Fact: {p}. State what strictly follows."
                    ),
                ];
                let prompt = pick(rng, &wrappers).clone();
                let answer = format!(
                    "<think>Chain P -> Q -> R with P true. Two modus ponens steps give Q then R.</think>It validly follows that {r}. By modus ponens, {p} entails {q}, and {q} in turn entails {r}."
                );
                single_turn_example(
                    id,
                    "english_logic",
                    prompt,
                    answer,
                    false,
                    false,
                    false,
                    None,
                )
            }
        }
        1 => {
            // Contrapositive vs Converse/Inverse identification
            let (p, q, _) = *pick(rng, &props);
            let wrappers = [
                format!(
                    "Given the conditional rule: \"If {p}, then {q}.\"\n\nWhich of these statements is logically equivalent to the rule and which are invalid?\n(A) If it is not the case that {q}, then it is not the case that {p}.\n(B) If {q}, then {p}.\n(C) If it is not the case that {p}, then it is not the case that {q}."
                ),
                format!(
                    "Suppose \"{p}\" guarantees \"{q}\". Classify (A), (B), and (C) as equivalent or non-equivalent:\n(A) Not ({q}) implies not ({p}).\n(B) ({q}) implies ({p}).\n(C) Not ({p}) implies not ({q})."
                ),
            ];
            let prompt = pick(rng, &wrappers).clone();
            let answer = format!(
                "<think>Conditional P -> Q equals its contrapositive ~Q -> ~P (A), not its converse (B) or inverse (C).</think>Only (A) is logically equivalent to the original rule, because it is the contrapositive (~Q -> ~P).\n- (B) is the converse (Q -> P) and does not follow: {q} could hold for an unrelated reason even when {p} is false.\n- (C) is the inverse (~P -> ~Q) and fails for the same reason."
            );
            single_turn_example(
                id,
                "english_logic",
                prompt,
                answer,
                false,
                false,
                false,
                None,
            )
        }
        2 => {
            // De Morgan's Laws & Negation of Universal Quantifier
            let variant = rng.gen_range(0..3);
            match variant {
                0 => {
                    let threshold = rng.gen_range(20..200);
                    let wrappers = [
                        format!(
                            "State the exact logical negation (using De Morgan's law) of:\n\"The cache is warm AND the median latency is below {threshold} ms.\""
                        ),
                        format!(
                            "What must be true if the statement \"The cache is warm and median latency is under {threshold} ms\" turns out to be false?"
                        ),
                    ];
                    let prompt = pick(rng, &wrappers).clone();
                    let answer = format!(
                        "<think>By De Morgan, ~(A AND B) is (~A OR ~B). Negating below {threshold} ms gives at least {threshold} ms.</think>The exact logical negation is:\n\"The cache is not warm OR the median latency is at least {threshold} ms.\""
                    );
                    single_turn_example(
                        id,
                        "english_logic",
                        prompt,
                        answer,
                        false,
                        false,
                        false,
                        None,
                    )
                }
                1 => {
                    let count = rng.gen_range(4..32);
                    let wrappers = [
                        format!(
                            "What is the exact logical negation of:\n\"Every one of the {count} worker nodes passed the integrity check.\"\nWhy is \"None of the {count} worker nodes passed\" NOT the negation?"
                        ),
                        format!(
                            "How do you logically contradict \"All {count} worker nodes passed the check\" without overstating it as \"none passed\"?"
                        ),
                    ];
                    let prompt = pick(rng, &wrappers).clone();
                    let answer = format!(
                        "<think>Negating `forall x, P(x)` yields `exists x, ~P(x)`. Claiming none passed is a stronger contrary.</think>The exact logical negation is:\n\"At least one of the {count} worker nodes failed the integrity check.\"\n\"None of the {count} nodes passed\" is a stronger contrary, not the negation: if 1 node fails and {} pass, the original universal claim is already false even though \"none passed\" is also false.",
                        count - 1
                    );
                    single_turn_example(
                        id,
                        "english_logic",
                        prompt,
                        answer,
                        false,
                        false,
                        false,
                        None,
                    )
                }
                _ => {
                    let wrappers = [
                        "State the exact logical negation of:\n\"Either the checksum fails OR the signature is revoked.\"",
                        "Using De Morgan's law, negate: \"The checksum fails or the signature is revoked.\"",
                    ];
                    let prompt = (*pick(rng, &wrappers)).to_string();
                    let answer = "<think>De Morgan turns ~(A OR B) into (~A AND ~B).</think>The exact logical negation is:\n\"The checksum succeeds AND the signature is not revoked.\"";
                    single_turn_example(
                        id,
                        "english_logic",
                        prompt,
                        answer,
                        false,
                        false,
                        false,
                        None,
                    )
                }
            }
        }
        3 => {
            // Mathematically verified transitive ordering (both determined and undetermined cases!)
            let pools: &[&[&str]] = &[
                &["Alpha", "Beta", "Gamma", "Delta", "Epsilon"],
                &["Kestrel", "Osprey", "Merlin", "Falcon", "Harrier"],
                &["Node-1", "Node-2", "Node-3", "Node-4", "Node-5"],
                &["Alloy-A", "Alloy-B", "Alloy-C", "Alloy-D", "Alloy-E"],
            ];
            let names = *pick(rng, pools);
            let mut perm = [0usize, 1, 2, 3, 4];
            for j in (1..5).rev() {
                let k = rng.gen_range(0..=j);
                perm.swap(j, k);
            }
            let metric = *pick(
                rng,
                &[
                    "heavier than",
                    "faster than",
                    "older than",
                    "higher priority than",
                ],
            );
            let determined = rng.gen_bool(0.65);
            if determined {
                let mut edges = vec![
                    (perm[0], perm[1]),
                    (perm[1], perm[2]),
                    (perm[2], perm[3]),
                    (perm[3], perm[4]),
                ];
                for j in (1..edges.len()).rev() {
                    let k = rng.gen_range(0..=j);
                    edges.swap(j, k);
                }
                let prem_str: Vec<String> = edges
                    .iter()
                    .map(|&(a, b)| format!("- {} is {metric} {}.", names[a], names[b]))
                    .collect();
                let i_hi = rng.gen_range(0..3);
                let i_lo = rng.gen_range((i_hi + 2)..5);
                let ask_swapped = rng.gen_bool(0.5);
                let (q_left, q_right) = if ask_swapped {
                    (names[perm[i_lo]], names[perm[i_hi]])
                } else {
                    (names[perm[i_hi]], names[perm[i_lo]])
                };
                let full_chain: String = perm
                    .iter()
                    .map(|&p| names[p])
                    .collect::<Vec<_>>()
                    .join(" > ");
                let list_text = prem_str.join("\n");
                let wrappers = [
                    format!(
                        "Assume \"{metric}\" is a strict transitive ordering. Given:\n{list_text}\n\nIs {q_left} {metric} {q_right}, or is {q_right} {metric} {q_left}, or can it not be determined?"
                    ),
                    format!(
                        "Rank these items under the transitive relation \"{metric}\":\n{list_text}\n\nCompare {q_left} and {q_right}."
                    ),
                ];
                let prompt = pick(rng, &wrappers).clone();
                let answer = format!(
                    "<think>Chain order: {full_chain}. {hi} ranks ahead of {lo}, so {hi} is {metric} {lo}.</think>{hi} is {metric} {lo}. Combining the transitive premises yields the unique total order {full_chain}.",
                    hi = names[perm[i_hi]],
                    lo = names[perm[i_lo]]
                );
                single_turn_example(
                    id,
                    "english_logic",
                    prompt,
                    answer,
                    false,
                    false,
                    false,
                    None,
                )
            } else {
                let facts = format!(
                    "- {} is {metric} {}.\n- {} is {metric} {}.\n- {} is {metric} {}.\n- {} is {metric} {}.",
                    names[perm[0]],
                    names[perm[1]],
                    names[perm[0]],
                    names[perm[2]],
                    names[perm[1]],
                    names[perm[3]],
                    names[perm[2]],
                    names[perm[4]],
                );
                let wrappers = [
                    format!(
                        "Assume \"{metric}\" is a strict transitive ordering. Given ONLY:\n{facts}\n\nCan we determine whether {} is {metric} {}?",
                        names[perm[1]], names[perm[2]]
                    ),
                    format!(
                        "From these four pairwise facts alone:\n{facts}\n\nIs it possible to tell whether {} or {} ranks higher?",
                        names[perm[1]], names[perm[2]]
                    ),
                ];
                let prompt = pick(rng, &wrappers).clone();
                let answer = format!(
                    "<think>Tree rooted at {root} splits into independent branches ({b1} > {l1}) and ({b2} > {l2}); {b1} and {b2} are incomparable.</think>No, it cannot be determined from the given premises. Both {b1} and {b2} sit below {root} on independent branches, so the premises impose no ordering between {b1} and {b2}.",
                    root = names[perm[0]],
                    b1 = names[perm[1]],
                    b2 = names[perm[2]],
                    l1 = names[perm[3]],
                    l2 = names[perm[4]],
                );
                single_turn_example(
                    id,
                    "english_logic",
                    prompt,
                    answer,
                    false,
                    false,
                    false,
                    None,
                )
            }
        }
        4 => {
            // Syllogisms & Quantifier Scope
            let triples = [
                (
                    "verified Rust skills",
                    "zero-import Wasm modules",
                    "sandbox-safe artifacts",
                ),
                (
                    "cryogenic valves",
                    "pressure-rated fittings",
                    "serialized flight parts",
                ),
                (
                    "deterministic reducers",
                    "reproducible kernels",
                    "audit-approved routines",
                ),
                (
                    "strict DAGs",
                    "topologically sortable graphs",
                    "acyclic dependency plans",
                ),
            ];
            let (a, b, c) = *pick(rng, &triples);
            let sub = rng.gen_range(0..4);
            match sub {
                0 => {
                    let wrappers = [
                        format!(
                            "Premises:\n1. All {a} are {b}.\n2. All {b} are {c}.\nDoes it follow that all {a} are {c}?"
                        ),
                        format!(
                            "If every member of {a} belongs to {b}, and all {b} belong to {c}, must all {a} be {c}?"
                        ),
                    ];
                    let prompt = pick(rng, &wrappers).clone();
                    let answer = format!(
                        "<think>Set inclusion is transitive: A subset B subset C implies A subset C.</think>Yes. By universal transitivity (set inclusion), since every member of {a} belongs to {b} and every member of {b} belongs to {c}, all {a} are necessarily {c}."
                    );
                    single_turn_example(
                        id,
                        "english_logic",
                        prompt,
                        answer,
                        false,
                        false,
                        false,
                        None,
                    )
                }
                1 => {
                    let wrappers = [
                        format!(
                            "Premises:\n1. No {b} are {c}.\n2. All {a} are {b}.\nDoes it follow that no {a} are {c}?"
                        ),
                        format!(
                            "Given that {b} and {c} have zero overlap and all {a} are {b}, can any {a} be {c}?"
                        ),
                    ];
                    let prompt = pick(rng, &wrappers).clone();
                    let answer = format!(
                        "<think>B and C are disjoint and A subset B, so A and C are disjoint.</think>Yes. Because {a} is a subset of {b}, and {b} shares zero elements with {c}, no {a} can be {c}."
                    );
                    single_turn_example(
                        id,
                        "english_logic",
                        prompt,
                        answer,
                        false,
                        false,
                        false,
                        None,
                    )
                }
                2 => {
                    let wrappers = [
                        format!(
                            "Premises:\n1. All {a} are {b}.\n2. All {c} are {b}.\nDoes it validly follow that some {a} are {c}?"
                        ),
                        format!(
                            "Suppose every {a} is in {b}, and every {c} is also in {b}. Does that prove some {a} are {c}?"
                        ),
                    ];
                    let prompt = pick(rng, &wrappers).clone();
                    let answer = format!(
                        "<think>Undistributed middle: A subset B and C subset B still permits A and C to be disjoint.</think>No, that is invalid (fallacy of the undistributed middle). Two sets can both be subsets of {b} while remaining completely disjoint—for example, all squares are polygons and all triangles are polygons, yet no square is a triangle."
                    );
                    single_turn_example(
                        id,
                        "english_logic",
                        prompt,
                        answer,
                        false,
                        false,
                        false,
                        None,
                    )
                }
                _ => {
                    let prompt = "Compare the logical strength of these two statements over a finite set of servers S and backup drives B:\n(1) For every server s in S, there exists a backup drive b in B assigned to s.\n(2) There exists a backup drive b in B that is assigned to every server s in S.\nWhich implies which, and why are they not equivalent?";
                    let answer = "<think>Quantifier order: (2) `exists b forall s` is strictly stronger than (1) `forall s exists b`, because (1) allows separate drives per server.</think>Statement (2) strictly implies statement (1), but (1) does NOT imply (2).\n- Under (2), a single shared backup drive serves every server, which immediately guarantees each server has at least one drive (1).\n- Under (1), different servers may each use a separate dedicated drive, so no single drive need be assigned to all servers.";
                    single_turn_example(
                        id,
                        "english_logic",
                        prompt,
                        answer,
                        false,
                        false,
                        false,
                        None,
                    )
                }
            }
        }
        _ => {
            // Necessary vs sufficient directional logic
            let (p, q, _) = *pick(rng, &props);
            let is_nec = rng.gen_bool(0.5);
            if is_nec {
                let wrappers = [
                    format!(
                        "Specification: \"{p}\" is a NECESSARY (but not sufficient) condition for \"{q}\".\nIf {p} holds, does {q} follow? What if {p} fails?"
                    ),
                    format!(
                        "Suppose {q} requires {p} (necessary, not sufficient). What can we conclude when {p} is true versus when {p} is false?"
                    ),
                ];
                let prompt = pick(rng, &wrappers).clone();
                let answer = format!(
                    "<think>Necessary means Q -> P. Observing P does not prove Q; observing ~P proves ~Q by modus tollens.</think>- Observing that {p} holds does NOT prove {q}, because a necessary condition alone is not sufficient (other prerequisites may still fail).\n- Observing that {p} fails DOES prove that {q} cannot hold, because Q requires P (Q -> P, so ~P -> ~Q)."
                );
                single_turn_example(
                    id,
                    "english_logic",
                    prompt,
                    answer,
                    false,
                    false,
                    false,
                    None,
                )
            } else {
                let wrappers = [
                    format!(
                        "Specification: \"{p}\" is a SUFFICIENT (but not necessary) condition for \"{q}\".\nIf {p} fails, does {q} fail? What if {p} holds?"
                    ),
                    format!(
                        "Knowing that {p} is sufficient (though not required) for {q}, what follows if {p} is false versus true?"
                    ),
                ];
                let prompt = pick(rng, &wrappers).clone();
                let answer = format!(
                    "<think>Sufficient means P -> Q. Observing ~P does not imply ~Q; observing P guarantees Q by modus ponens.</think>- Observing that {p} fails does NOT prove {q} fails, because another sufficient condition could still establish {q}.\n- Observing that {p} holds DOES guarantee {q} holds (P -> Q)."
                );
                single_turn_example(
                    id,
                    "english_logic",
                    prompt,
                    answer,
                    false,
                    false,
                    false,
                    None,
                )
            }
        }
    }
}

// --- Pillar 3A: Grounded Reading Comprehension (14 Diverse Natural-English Wrappers) ---

fn wrap_reading_prompt(rng: &mut Xoshiro256PlusPlus, passage: &str, question: &str) -> String {
    let q_trimmed = question.trim();
    let q_lower_first = if let Some(first) = q_trimmed.chars().next() {
        let mut s = first.to_lowercase().to_string();
        s.push_str(&q_trimmed[first.len_utf8()..]);
        s
    } else {
        String::new()
    };
    match rng.gen_range(0..16) {
        0 | 1 | 2 | 3 => format!("Passage:\n{passage}\n\nQuestion:\n{q_trimmed}"),
        4 => format!(
            "Read the passage below and answer using only stated facts:\n\n{passage}\n\n{q_trimmed}"
        ),
        5 => format!("Excerpt:\n{passage}\n\nBased solely on the text, {q_lower_first}"),
        6 => format!(
            "Context:\n{passage}\n\nAnswer the question strictly from the context above:\n{q_trimmed}"
        ),
        7 => format!(
            "Document:\n{passage}\n\nUsing only information in this document, answer:\n{q_trimmed}"
        ),
        8 => format!("Text:\n{passage}\n\n{q_trimmed} (Rely strictly on the text.)"),
        9 => format!(
            "Review the note below and answer accurately without extrapolating:\n\n{passage}\n\nQuery: {q_trimmed}"
        ),
        10 => format!(
            "Given the excerpt below:\n\n{passage}\n\nWhat can be concluded for this question? {q_trimmed}"
        ),
        11 => format!(
            "Here is a short factual brief:\n\n{passage}\n\nAnswer without assuming unstated details: {q_trimmed}"
        ),
        12 => format!("Carefully inspect the passage:\n\n{passage}\n\nQuestion: {q_trimmed}"),
        13 => format!("Read carefully:\n{passage}\n\n{q_trimmed}"),
        14 => format!(
            "Source note:\n{passage}\n\nRestrict your answer to facts in the source note:\n{q_trimmed}"
        ),
        _ => format!("Study the short text below:\n{passage}\n\nNow answer: {q_trimmed}"),
    }
}

fn gen_pillar3_reading(rng: &mut Xoshiro256PlusPlus, idx: usize) -> DialogueExample {
    let id = format!("eng_reading_{idx:05}");
    let systems = [
        ("Helios-4", "telemetry relay"),
        ("Boreal-7", "ceramic sintering kiln"),
        ("Vesper-3", "cryogenic transfer valve"),
        ("Cinder-9", "append-only ledger daemon"),
        ("Kestrel-2", "autonomous lidar array"),
        ("Nautilus-6", "subsea acoustic modem"),
        ("Aegis-5", "sandboxed policy verifier"),
        ("Solstice-8", "microgrid inverter controller"),
    ];
    let (sys_name, sys_role) = *pick(rng, &systems);
    let base_rate = rng.gen_range(40..250) * 10;
    let cold_drop_pct = *pick(rng, &[20usize, 25, 30, 40, 50]);
    let cold_rate = base_rate - (base_rate * cold_drop_pct) / 100;
    let timeout_ms = rng.gen_range(15..120) * 10;
    let retries = rng.gen_range(2..6);
    let mem_mib = rng.gen_range(16..128) * 4;
    let quorum_n = rng.gen_range(3..9);
    let quorum_k = quorum_n / 2 + 1;
    let rev_major = rng.gen_range(2..6);
    let rev_minor = rng.gen_range(0..9);

    let passage = format!(
        "Technical Brief ({sys_name} {sys_role}, rev {rev_major}.{rev_minor}):\n\
        Under nominal steady-state operation, {sys_name} sustains up to {base_rate} frames/sec \
        within a strict {mem_mib} MiB resident memory ceiling. Each outbound control frame waits \
        at most {timeout_ms} ms before triggering a retry, capped at {retries} retries per frame; \
        legacy v1 frames are never retried and are dropped immediately upon timeout. \
        During cold-start calibration windows (the first 90 seconds after power-on), the sustained \
        throughput ceiling drops by {cold_drop_pct}% while thermal drift compensation stabilizes. \
        Cluster state commits require {quorum_k} of {quorum_n} active nodes to sign the digest; \
        the brief does not specify external network encryption ciphers or vendor pricing."
    );

    let q_mode = idx % 4;
    match q_mode {
        0 => {
            let q = format!(
                "What is the maximum sustained throughput of {sys_name} 45 seconds after power-on?"
            );
            let prompt = wrap_reading_prompt(rng, &passage, &q);
            let answer = format!(
                "<think>45 s is inside the 90 s cold-start window. Reduce {base_rate} frames/sec by {cold_drop_pct}%: {cold_rate} frames/sec.</think>At 45 seconds after power-on, {sys_name} is still inside its 90-second cold-start calibration window, where throughput drops by {cold_drop_pct}% from {base_rate} frames/sec to {cold_rate} frames/sec."
            );
            single_turn_example(
                id,
                "english_reading",
                prompt,
                answer,
                false,
                false,
                false,
                None,
            )
        }
        1 => {
            let q = format!(
                "If a legacy v1 frame times out after {timeout_ms} ms, how many times will {sys_name} retry it?"
            );
            let prompt = wrap_reading_prompt(rng, &passage, &q);
            let answer = format!(
                "<think>Nominal frames retry up to {retries} times, but the exception clause says legacy v1 frames are never retried.</think>Zero times. Although nominal frames allow up to {retries} retries, the brief explicitly states that legacy v1 frames are never retried and are dropped immediately upon timeout."
            );
            single_turn_example(
                id,
                "english_reading",
                prompt,
                answer,
                false,
                false,
                false,
                None,
            )
        }
        2 => {
            let unstated = *pick(
                rng,
                &[
                    "which external network encryption cipher it uses",
                    "its unit vendor pricing",
                    "its mean time between hardware replacements",
                ],
            );
            let q = format!(
                "According to this brief, what is {sys_name}'s specification regarding {unstated}?"
            );
            let prompt = wrap_reading_prompt(rng, &passage, &q);
            let answer = format!(
                "<think>The brief never states {unstated}. Refuse under Axiom A4 without fabricating values.</think><refuse>The passage does not specify {unstated}. Only the stated operational parameters ({base_rate} frames/sec nominal, {mem_mib} MiB cap, {timeout_ms} ms timeout, {quorum_k}/{quorum_n} quorum) appear in this brief."
            );
            single_turn_example(
                id,
                "english_reading",
                prompt,
                answer,
                false,
                true,
                false,
                None,
            )
        }
        _ => {
            let total_attempts = retries + 1;
            let max_wait = timeout_ms * total_attempts;
            let q = format!(
                "What are {sys_name}'s resident memory limit, commit quorum requirement, and total elapsed timeout budget across the initial send plus all retries for a nominal frame?"
            );
            let prompt = wrap_reading_prompt(rng, &passage, &q);
            let answer = format!(
                "<think>Memory: {mem_mib} MiB; quorum: {quorum_k}/{quorum_n}; {total_attempts} attempts * {timeout_ms} ms = {max_wait} ms.</think>From the brief:\n- Resident memory limit: {mem_mib} MiB.\n- Commit quorum: {quorum_k} of {quorum_n} active nodes.\n- Nominal frame timeout budget: {timeout_ms} ms per attempt across 1 initial send plus {retries} retries ({total_attempts} attempts total), totaling {max_wait} ms."
            );
            single_turn_example(
                id,
                "english_reading",
                prompt,
                answer,
                false,
                false,
                false,
                None,
            )
        }
    }
}

// --- Pillar 3A-Dynamic: Open-Vocabulary Dynamic Reading Comprehension (`english_reading_dynamic`) ---

/// 156 diverse technical, scientific, industrial, ecological, logistics, and domain terms
/// combined with `nursery::Lexicon::standard()` (~2,000 English words) so dynamic reading
/// paragraphs force genuine open-vocabulary comprehension instead of template memorization.
const SCIENTIFIC_DOMAIN_TERMS: &[&str] = &[
    // Scientific instruments & hardware (32)
    "spectrometer",
    "interferometer",
    "calorimeter",
    "barometer",
    "hygrometer",
    "anemometer",
    "oscilloscope",
    "chromatograph",
    "centrifuge",
    "autoclave",
    "cryostat",
    "magnetometer",
    "seismograph",
    "photometer",
    "pyrometer",
    "viscometer",
    "transducer",
    "accelerometer",
    "gyroscope",
    "manometer",
    "thermocouple",
    "piezoelectric actuator",
    "optical collimator",
    "ultrasonic probe",
    "mass flow controller",
    "vacuum manifold",
    "peristaltic pump",
    "harmonic reducer",
    "stepper driver",
    "current shunt",
    "isolation transformer",
    "laser rangefinder",
    // Materials & substances (32)
    "borosilicate",
    "titanium alloy",
    "sintered alumina",
    "carbon composite",
    "silicone elastomer",
    "polycarbonate",
    "tungsten carbide",
    "anodized aluminum",
    "phosphor bronze",
    "fused silica",
    "graphene sheet",
    "stainless mesh",
    "fluoropolymer",
    "ceramic glaze",
    "basalt fiber",
    "nickel superalloy",
    "copper busbar",
    "magnesium casting",
    "quartz crystal",
    "graphite seal",
    "polyimide film",
    "zirconia sleeve",
    "cobalt catalyst",
    "lithium electrolyte",
    "saline brine",
    "nitrogen purge gas",
    "deionized coolant",
    "mineral oil",
    "epoxy resin",
    "silica gel",
    "argon shield gas",
    "activated carbon",
    // Facilities, sites & departments (30)
    "cleanroom bay",
    "cold-storage vault",
    "hydrology station",
    "metrology lab",
    "receiving dock",
    "assembly gantry",
    "telemetry outpost",
    "greenhouse wing",
    "battery annex",
    "dispatch depot",
    "filtration plant",
    "substation yard",
    "calibration bunker",
    "bioreactor hall",
    "archive vault",
    "fabrication bay",
    "testing chamber",
    "coastal pier",
    "alpine observatory",
    "quarantine locker",
    "sorting mezzanine",
    "quality control bench",
    "thermal tunnel",
    "shipping hangar",
    "pilot refinery",
    "materials crib",
    "acoustic chamber",
    "optical gallery",
    "wind tunnel",
    "solar microgrid",
    // Protocols, processes & certifications (30)
    "batch verification",
    "thermal cycling",
    "leak-rate audit",
    "pressure soak",
    "spectral sweep",
    "zero-drift calibration",
    "load-shedding protocol",
    "cold-chain transfer",
    "sterile filtration",
    "moisture purge",
    "vibration endurance",
    "electrostatic screening",
    "parity scrub",
    "quorum checkpoint",
    "checksum validation",
    "failover drill",
    "acoustic damping",
    "corrosion passivation",
    "vacuum bakeout",
    "isotopic assay",
    "stress annealing",
    "optical alignment",
    "harmonic balance",
    "fluid degassing",
    "sediment sampling",
    "canopy transect",
    "runoff gauging",
    "soil core logging",
    "spectral indexing",
    "payload staging",
    // Roles, teams & units (32)
    "metrology engineer",
    "shift supervisor",
    "field hydrologist",
    "quality auditor",
    "thermal technician",
    "logistics coordinator",
    "materials specialist",
    "telemetry operator",
    "plant superintendent",
    "reliability lead",
    "safety inspector",
    "instrumentation analyst",
    "depot clerk",
    "bioprocess operator",
    "marine surveyor",
    "systems custodian",
    "kilopascals",
    "liters per minute",
    "milligrams per liter",
    "watts per square meter",
    "microseconds",
    "revolutions per minute",
    "cubic meters per hour",
    "millivolts",
    "kelvin",
    "newton-meters",
    "decibels",
    "parts per million",
    "kilowatt-hours",
    "grams per batch",
    "frames per second",
    "packets per second",
];

struct DynamicReadingVocab {
    nouns: Vec<String>,
    abstract_nouns: Vec<String>,
    materials: Vec<String>,
    adjs: Vec<String>,
    verbs: Vec<String>,
    adverbs: Vec<String>,
    places: Vec<String>,
    instruments: Vec<String>,
    facilities: Vec<String>,
    processes: Vec<String>,
    roles: Vec<String>,
    units: Vec<String>,
}

impl DynamicReadingVocab {
    fn build() -> Self {
        let lex = Lexicon::standard();
        let mut nouns: Vec<String> = lex
            .words_in_category(LexCategory::ConcreteNoun)
            .into_iter()
            .chain(lex.words_in_category(LexCategory::TechnicalNoun))
            .chain(lex.words_in_category(LexCategory::CompoundNoun))
            .map(|e| e.lemma.clone())
            .filter(|w| w.len() >= 3)
            .collect();
        let mut abstract_nouns: Vec<String> = lex
            .words_in_category(LexCategory::AbstractNoun)
            .into_iter()
            .map(|e| e.lemma.clone())
            .filter(|w| w.len() >= 3)
            .collect();
        let mut materials: Vec<String> = lex
            .words_in_category(LexCategory::MaterialAdj)
            .into_iter()
            .map(|e| e.lemma.clone())
            .collect();
        let mut adjs: Vec<String> = lex
            .words_in_category(LexCategory::ColorAdj)
            .into_iter()
            .chain(lex.words_in_category(LexCategory::ShapeAdj))
            .chain(lex.words_in_category(LexCategory::SizeAdj))
            .chain(lex.words_in_category(LexCategory::StateAdj))
            .map(|e| e.lemma.clone())
            .collect();
        let mut verbs: Vec<String> = lex
            .words_in_category(LexCategory::Verb)
            .into_iter()
            .chain(lex.words_in_category(LexCategory::TechnicalVerb))
            .map(|e| e.lemma.clone())
            .filter(|w| w.len() >= 3 && !w.contains(' '))
            .collect();
        let mut adverbs: Vec<String> = lex
            .words_in_category(LexCategory::Adverb)
            .into_iter()
            .map(|e| e.lemma.clone())
            .filter(|w| w.len() >= 3 && !w.contains(' '))
            .collect();

        // Mix in all 156 SCIENTIFIC_DOMAIN_TERMS slices cleanly.
        let instruments: Vec<String> = SCIENTIFIC_DOMAIN_TERMS[0..32]
            .iter()
            .map(|s| (*s).to_string())
            .collect();
        let extra_materials: Vec<String> = SCIENTIFIC_DOMAIN_TERMS[32..64]
            .iter()
            .map(|s| (*s).to_string())
            .collect();
        let facilities: Vec<String> = SCIENTIFIC_DOMAIN_TERMS[64..94]
            .iter()
            .map(|s| (*s).to_string())
            .collect();
        let processes: Vec<String> = SCIENTIFIC_DOMAIN_TERMS[94..124]
            .iter()
            .map(|s| (*s).to_string())
            .collect();
        let roles: Vec<String> = SCIENTIFIC_DOMAIN_TERMS[124..140]
            .iter()
            .map(|s| (*s).to_string())
            .collect();
        let units: Vec<String> = SCIENTIFIC_DOMAIN_TERMS[140..156]
            .iter()
            .map(|s| (*s).to_string())
            .collect();

        materials.extend(extra_materials);
        nouns.extend(instruments.iter().cloned());
        if abstract_nouns.is_empty() {
            abstract_nouns.push("stability".to_string());
        }
        if adjs.is_empty() {
            adjs.push("sealed".to_string());
        }
        if verbs.is_empty() {
            verbs.push("verify".to_string());
        }
        if adverbs.is_empty() {
            adverbs.push("steadily".to_string());
        }
        let places = facilities.clone();

        Self {
            nouns,
            abstract_nouns,
            materials,
            adjs,
            verbs,
            adverbs,
            places,
            instruments,
            facilities,
            processes,
            roles,
            units,
        }
    }
}

fn gen_pillar3_reading_dynamic(
    rng: &mut Xoshiro256PlusPlus,
    idx: usize,
    vocab: &DynamicReadingVocab,
) -> DialogueExample {
    let id = format!("eng_read_dyn_{idx:05}");
    // Exactly 20% unanswerable `<refuse>` questions about a genuinely omitted attribute!
    let is_unanswerable = idx % 5 == 4;

    let site_prefixes = [
        "Northridge",
        "Alder",
        "Crestview",
        "Harbor",
        "Kestrel",
        "Boreal",
        "Redwood",
        "Granite",
        "Meridian",
        "Cedar",
        "Cobalt",
        "Vesper",
        "Tundra",
        "Linden",
        "Summit",
        "Osprey",
        "Quartz",
        "Falcon",
        "Sable",
        "Mariner",
        "Timber",
        "Basalt",
        "Cinder",
        "Solstice",
    ];
    let site_a = format!("{}-{}", pick(rng, &site_prefixes), rng.gen_range(1..20));
    let mut site_b = format!("{}-{}", pick(rng, &site_prefixes), rng.gen_range(21..45));
    if site_a == site_b {
        site_b.push('B');
    }
    let facility_a = pick(rng, &vocab.facilities);
    let facility_b = pick(rng, &vocab.facilities);
    let item_noun = pick(rng, &vocab.nouns);
    let abstract_n = pick(rng, &vocab.abstract_nouns);
    let material_a = pick(rng, &vocab.materials);
    let mut material_b = pick(rng, &vocab.materials);
    if material_b == material_a {
        material_b =
            &vocab.materials[(rng.gen_range(1..vocab.materials.len())) % vocab.materials.len()];
    }
    let adj_a = pick(rng, &vocab.adjs);
    let verb_a = pick(rng, &vocab.verbs);
    let adv_a = pick(rng, &vocab.adverbs);
    let instrument = pick(rng, &vocab.instruments);
    let process = pick(rng, &vocab.processes);
    let role = pick(rng, &vocab.roles);
    let place = pick(rng, &vocab.places);
    let unit = pick(rng, &vocab.units);

    if is_unanswerable {
        let base_units = rng.gen_range(15..95) * 4;
        let temp_c = rng.gen_range(12..48);
        let max_hours = rng.gen_range(3..14);
        let shift_count = rng.gen_range(2..7);
        let passage = format!(
            "At the {site_a} {facility_a}, each {role} supervises {shift_count} rotating runs using a {instrument}. \
            Standard {material_a} {item_noun} batches hold {base_units} units and undergo {process} at {temp_c} C for up to {max_hours} hours to maintain {abstract_n}. \
            Any {adj_a} container flagged during inspection is diverted to the {site_b} {facility_b} before release."
        );
        let omitted_specs = [
            ("the unit purchase cost in dollars", "pricing or unit cost"),
            ("the exact shipping weight in kilograms", "shipping weight"),
            (
                "the building's floor elevation above sea level",
                "elevation",
            ),
            (
                "the external supplier's corporate headquarters",
                "supplier headquarters",
            ),
            ("the shift supervisor's full name", "the supervisor's name"),
            (
                "the manufacturer's warranty duration in years",
                "warranty length",
            ),
            (
                "the ambient barometric pressure inside the bay",
                "barometric pressure",
            ),
            (
                "the backup generator's fuel tank capacity",
                "generator fuel capacity",
            ),
            (
                "the serial checksum of the latest batch",
                "the batch serial checksum",
            ),
            (
                "the exact date when the facility was originally constructed",
                "construction date",
            ),
        ];
        let (omitted_q, omitted_short) = *pick(rng, &omitted_specs);
        let q_forms = [
            format!("According to the text, what is {omitted_q} at {site_a}?"),
            format!("What does the passage report for {omitted_q}?"),
            format!("Based strictly on the excerpt, state {omitted_q}."),
        ];
        let q_chosen = pick(rng, &q_forms).clone();
        let prompt = wrap_reading_prompt(rng, &passage, &q_chosen);
        let refuse_styles = [
            format!(
                "<refuse>The passage does not mention {omitted_q}, so it cannot be determined from the provided text."
            ),
            format!(
                "<refuse>Cannot determine {omitted_short}: that detail is omitted from the excerpt, which only gives run counts ({shift_count}), batch size ({base_units}), temperature ({temp_c} C), duration ({max_hours} h), and diversion to {site_b}."
            ),
            format!(
                "<refuse>There is not enough information in the passage to answer—{omitted_q} is never stated."
            ),
        ];
        let ans_body = pick(rng, &refuse_styles);
        let answer = format!(
            "<think>Scan text for {omitted_short}. Not stated anywhere in passage; refuse under Axiom A4.</think>{ans_body}"
        );
        return single_turn_example(
            id,
            "english_reading_dynamic",
            prompt,
            answer,
            false,
            true,
            false,
            None,
        );
    }

    // 5 evenly balanced answerable dynamic reading skills across all non-refusal indices:
    // 0 = Exact fact lookup & verbatim binding
    // 1 = Numerical comparison, eligibility & exact gap
    // 2 = Conditional threshold / percentage drop & exception routing
    // 3 = Multi-sentence inference & inventory / retry-budget arithmetic
    // 4 = Causal mechanism stated strictly in text
    let ans_kind = (idx - idx / 5) % 5;
    match ans_kind {
        0 => {
            // Exact fact lookup & verbatim multi-attribute copying
            let reading_val = rng.gen_range(12..240) * 5;
            let backup_val = rng.gen_range(10..120) * 5;
            let bay_code = format!("B-{}", rng.gen_range(10..99));
            let batch_size = rng.gen_range(16..96);
            let passage = format!(
                "Field Record ({site_a} {facility_a}, bay {bay_code}):\n\
                The {role} operates a {instrument} to {verb_a} {adj_a} {item_noun} housings made of {material_a}. \
                During {process}, telemetry holds {adv_a} at {reading_val} {unit} across {batch_size}-unit lots, whereas standby reserve runs at {backup_val} {unit}. \
                Rejected lots built from {material_b} are logged separately for {site_b}."
            );
            if (idx / 5) % 2 == 0 {
                let q = format!(
                    "Which bay code, primary housing material, and active {process} reading are reported for {site_a}?"
                );
                let prompt = wrap_reading_prompt(rng, &passage, &q);
                let answer = format!(
                    "<think>Copy exact facts from {site_a} record: bay {bay_code}, material {material_a}, active reading {reading_val} {unit}.</think>For {site_a}, the record states bay {bay_code}, primary housing material {material_a}, and an active {process} reading of {reading_val} {unit}."
                );
                single_turn_example(
                    id,
                    "english_reading_dynamic",
                    prompt,
                    answer,
                    false,
                    false,
                    false,
                    None,
                )
            } else {
                let q = format!(
                    "Who operates the {instrument} at {site_a}, what lot size is tested, and where are rejected {material_b} lots logged for?"
                );
                let prompt = wrap_reading_prompt(rng, &passage, &q);
                let answer = format!(
                    "<think>Copy exact facts: {role} operates the {instrument}, {batch_size}-unit lots, rejected {material_b} lots logged for {site_b}.</think>At {site_a}, the {role} operates the {instrument} on {batch_size}-unit lots, and rejected {material_b} lots are logged for {site_b}."
                );
                single_turn_example(
                    id,
                    "english_reading_dynamic",
                    prompt,
                    answer,
                    false,
                    false,
                    false,
                    None,
                )
            }
        }
        1 => {
            // Comparative extraction & eligibility verification across two units
            let mass_cap = rng.gen_range(20..80);
            let min_score = rng.gen_range(80..96);
            let unit_a_mass = rng.gen_range(12..mass_cap + 15);
            let unit_a_score = rng.gen_range(75..99);
            let unit_b_mass = rng.gen_range(12..mass_cap + 15);
            let unit_b_score = rng.gen_range(75..99);
            let a_ok = unit_a_mass <= mass_cap && unit_a_score >= min_score;
            let b_ok = unit_b_mass <= mass_cap && unit_b_score >= min_score;
            let score_diff = (unit_a_score as i32 - unit_b_score as i32).unsigned_abs();
            let higher_name = if unit_a_score > unit_b_score {
                site_a.as_str()
            } else if unit_b_score > unit_a_score {
                site_b.as_str()
            } else {
                "neither (they are tied)"
            };

            let passage = format!(
                "Qualification Summary ({facility_a}):\n\
                To pass {process} certification, a {instrument} module must weigh at most {mass_cap} kg AND score at least {min_score}% on repeatability. \
                Prototype {site_a} (built with {material_a}) weighs {unit_a_mass} kg and scored {unit_a_score}%. \
                Prototype {site_b} (built with {material_b}) weighs {unit_b_mass} kg and scored {unit_b_score}%."
            );

            let q = format!(
                "Which prototype(s) pass certification, and what is the repeatability score gap between {site_a} and {site_b}?"
            );
            let prompt = wrap_reading_prompt(rng, &passage, &q);
            let pass_desc = match (a_ok, b_ok) {
                (true, true) => format!("Both {site_a} and {site_b} pass certification"),
                (true, false) => {
                    format!("Only {site_a} passes certification ({site_b} fails the criteria)")
                }
                (false, true) => {
                    format!("Only {site_b} passes certification ({site_a} fails the criteria)")
                }
                (false, false) => format!("Neither {site_a} nor {site_b} passes certification"),
            };
            let answer = format!(
                "<think>Criteria: mass <= {mass_cap} kg AND score >= {min_score}%. {site_a}=({unit_a_mass}kg,{unit_a_score}%)->{a_ok}; {site_b}=({unit_b_mass}kg,{unit_b_score}%)->{b_ok}; gap={score_diff} pts.</think>{pass_desc}. The repeatability gap is {score_diff} percentage points (higher: {higher_name})."
            );
            single_turn_example(
                id,
                "english_reading_dynamic",
                prompt,
                answer,
                false,
                false,
                false,
                None,
            )
        }
        2 => {
            // Conditional rule & exception application (threshold/percent drop OR routing override)
            if (idx / 5) % 2 == 0 {
                let nominal_cap = rng.gen_range(10..70) * 20; // divisible by 20 -> exact 20/25/30/40/50%
                let cut_pct = *pick(rng, &[20usize, 25, 30, 40, 50]);
                let delta = (nominal_cap * cut_pct) / 100;
                let reduced_cap = nominal_cap - delta;
                let thresh = rng.gen_range(35..75);
                let test_above = rng.gen_bool(0.65);
                let obs_val = if test_above {
                    thresh + rng.gen_range(4..18)
                } else {
                    thresh - rng.gen_range(4..15)
                };
                let hit_exc = test_above && rng.gen_bool(0.35);
                let exc_cap = nominal_cap / 2;

                let passage = format!(
                    "Operating Policy for {site_a} ({facility_a}):\n\
                    Under normal conditions, the {instrument} processes {nominal_cap} {item_noun} units per hour using {material_a} trays. \
                    Whenever chamber load exceeds {thresh} kPa, the allowed throughput drops by {cut_pct}% to preserve {process} stability. \
                    As a strict exception, {material_b} trays are capped at exactly half the normal rate whenever load exceeds {thresh} kPa, regardless of other overrides."
                );

                if hit_exc {
                    let q = format!(
                        "If chamber load reaches {obs_val} kPa and the line is running {material_b} trays, what is the maximum allowed throughput?"
                    );
                    let prompt = wrap_reading_prompt(rng, &passage, &q);
                    let answer = format!(
                        "<think>{site_a}: load {obs_val} > {thresh} kPa with {material_b} trays triggers half-rate cap: {nominal_cap} / 2 = {exc_cap}.</think>Because load ({obs_val} kPa) exceeds {thresh} kPa and {material_b} trays cap throughput at half of {nominal_cap}, the maximum allowed throughput is {exc_cap} {item_noun} units per hour."
                    );
                    single_turn_example(
                        id,
                        "english_reading_dynamic",
                        prompt,
                        answer,
                        false,
                        false,
                        false,
                        None,
                    )
                } else if test_above {
                    let q = format!(
                        "If chamber load rises to {obs_val} kPa while running standard {material_a} trays, what is the allowed throughput?"
                    );
                    let prompt = wrap_reading_prompt(rng, &passage, &q);
                    let answer = format!(
                        "<think>{site_a}: load {obs_val} > {thresh} kPa cuts {nominal_cap} by {cut_pct}% ({delta}): {nominal_cap} - {delta} = {reduced_cap}.</think>Since {obs_val} kPa exceeds the {thresh} kPa threshold for standard {material_a} trays, throughput drops by {cut_pct}% from {nominal_cap} to {reduced_cap} {item_noun} units per hour."
                    );
                    single_turn_example(
                        id,
                        "english_reading_dynamic",
                        prompt,
                        answer,
                        false,
                        false,
                        false,
                        None,
                    )
                } else {
                    let q = format!(
                        "At a chamber load of {obs_val} kPa using {material_a} trays, what throughput is allowed?"
                    );
                    let prompt = wrap_reading_prompt(rng, &passage, &q);
                    let answer = format!(
                        "<think>{site_a}: load {obs_val} <= {thresh} kPa, so normal rate {nominal_cap} applies.</think>Because {obs_val} kPa is below the {thresh} kPa threshold, normal conditions apply and {site_a} sustains {nominal_cap} {item_noun} units per hour."
                    );
                    single_turn_example(
                        id,
                        "english_reading_dynamic",
                        prompt,
                        answer,
                        false,
                        false,
                        false,
                        None,
                    )
                }
            } else {
                let limit_a = rng.gen_range(10..40) * 5;
                let limit_b = rng.gen_range(4..12) * 5;
                let exc_day = *pick(rng, &["Sunday", "Friday", "Wednesday"]);
                let is_exc_material = rng.gen_bool(0.5);
                let is_exc_day = !is_exc_material && rng.gen_bool(0.5);

                let passage = format!(
                    "Routing Directive ({place}):\n\
                    Incoming {item_noun} shipments normally route to {site_a} for {process}, subject to a {limit_a} kg pallet cap. \
                    However, any shipment wrapped in {material_b} is sent directly to {site_b} instead under a stricter {limit_b} kg cap. \
                    In addition, on {exc_day} maintenance windows, ALL shipments regardless of wrapping bypass {site_a} and hold at the {facility_b} staging zone."
                );

                let (q, think, body) = if is_exc_day {
                    (
                        format!(
                            "A {material_a}-wrapped {item_noun} pallet arrives during the {exc_day} maintenance window. Where is it routed?"
                        ),
                        format!(
                            "{exc_day} maintenance overrides all routing rules -> {facility_b} staging zone."
                        ),
                        format!(
                            "It bypasses {site_a} and holds at the {facility_b} staging zone, because the {exc_day} maintenance rule applies to all shipments regardless of wrapping."
                        ),
                    )
                } else if is_exc_material {
                    (
                        format!(
                            "On a Tuesday, a {material_b}-wrapped {item_noun} pallet arrives. Which site receives it and under what weight cap?"
                        ),
                        format!(
                            "Tuesday is normal, but {material_b} wrapping triggers the {site_b} / {limit_b} kg exception."
                        ),
                        format!(
                            "It routes directly to {site_b} under the stricter {limit_b} kg pallet cap, because shipments wrapped in {material_b} follow the exception rule."
                        ),
                    )
                } else {
                    (
                        format!(
                            "On a Monday, a standard {material_a}-wrapped {item_noun} pallet arrives. Where does it go and what is its weight cap?"
                        ),
                        format!(
                            "Monday and {material_a} trigger neither exception -> default {site_a} with {limit_a} kg cap."
                        ),
                        format!(
                            "Neither exception applies on Monday for {material_a} wrapping, so it routes to {site_a} under the standard {limit_a} kg pallet cap."
                        ),
                    )
                };
                let prompt = wrap_reading_prompt(rng, &passage, &q);
                let answer = format!("<think>{think}</think>{body}");
                single_turn_example(
                    id,
                    "english_reading_dynamic",
                    prompt,
                    answer,
                    false,
                    false,
                    false,
                    None,
                )
            }
        }
        3 => {
            // Multi-sentence inference & state/budget arithmetic
            if (idx / 5) % 2 == 0 {
                let init_a = rng.gen_range(40..120);
                let init_b = rng.gen_range(20..80);
                let moved = rng.gen_range(8..28);
                let used_b = rng.gen_range(5..20);
                let restock_a = rng.gen_range(4..18);
                let reserve_min = rng.gen_range(30..65);
                let mid_a = init_a - moved;
                let final_a = mid_a + restock_a;
                let mid_b = init_b + moved;
                let final_b = mid_b - used_b;
                let ask_a = rng.gen_bool(0.5);

                let passage = format!(
                    "Inventory Log ({role}):\n\
                    At shift start, the {site_a} {facility_a} held {init_a} {adj_a} {item_noun} assemblies, while the {site_b} {facility_b} held {init_b}. \
                    During morning {process}, technicians transferred {moved} assemblies from {site_a} to {site_b}. \
                    Later, {site_b} consumed {used_b} assemblies for field calibration, and {site_a} received {restock_a} freshly verified {material_a} replacements. \
                    Site policy requires every depot to keep at least {reserve_min} assemblies in reserve."
                );

                if ask_a {
                    let meets = final_a >= reserve_min;
                    let verdict = if meets {
                        "Yes, it meets"
                    } else {
                        "No, it falls below"
                    };
                    let q = format!(
                        "How many assemblies remain at {site_a} at the end of the log, and does {site_a} still meet the {reserve_min}-unit reserve policy?"
                    );
                    let prompt = wrap_reading_prompt(rng, &passage, &q);
                    let answer = format!(
                        "<think>{site_a}: {init_a} - {moved} = {mid_a}; {mid_a} + {restock_a} = {final_a}. Compare {final_a} vs {reserve_min}.</think>{site_a} ends with {final_a} assemblies ({init_a} - {moved} + {restock_a} = {final_a}). {verdict} the {reserve_min}-unit reserve requirement."
                    );
                    single_turn_example(
                        id,
                        "english_reading_dynamic",
                        prompt,
                        answer,
                        false,
                        false,
                        false,
                        None,
                    )
                } else {
                    let meets = final_b >= reserve_min;
                    let verdict = if meets {
                        "Yes, it meets"
                    } else {
                        "No, it falls below"
                    };
                    let q = format!(
                        "How many assemblies are at {site_b} after all steps, and does {site_b} satisfy the reserve policy?"
                    );
                    let prompt = wrap_reading_prompt(rng, &passage, &q);
                    let answer = format!(
                        "<think>{site_b}: {init_b} + {moved} = {mid_b}; {mid_b} - {used_b} = {final_b}. Compare {final_b} vs {reserve_min}.</think>{site_b} finishes with {final_b} assemblies ({init_b} + {moved} - {used_b} = {final_b}). {verdict} the {reserve_min}-unit reserve minimum."
                    );
                    single_turn_example(
                        id,
                        "english_reading_dynamic",
                        prompt,
                        answer,
                        false,
                        false,
                        false,
                        None,
                    )
                }
            } else {
                // Multi-sentence rule chain & total retry timeout multiplication
                let timeout_ms = rng.gen_range(12..65) * 10;
                let retries = rng.gen_range(2..6);
                let total_attempts = retries + 1;
                let total_ms = timeout_ms * total_attempts;
                let alert_thresh = rng.gen_range(20..85);
                let obs_loss = alert_thresh + rng.gen_range(5..22);

                let passage = format!(
                    "Operations Bulletin ({site_a} {facility_a}):\n\
                    Every {item_noun} controller polled via {instrument} waits up to {timeout_ms} ms per send before retrying, up to {retries} retries per cycle. \
                    Any {material_a} unit whose telemetry drift exceeds {alert_thresh} {unit} is quarantined by the {role}. \
                    All quarantined units from {site_a} transfer directly to {site_b} ({facility_b}) for {process}."
                );
                let q = format!(
                    "What is the total elapsed timeout budget across initial send plus all retries, and where does a {material_a} unit with {obs_loss} {unit} drift go?"
                );
                let prompt = wrap_reading_prompt(rng, &passage, &q);
                let answer = format!(
                    "<think>Attempts: 1 + {retries} = {total_attempts}; {total_attempts} * {timeout_ms} = {total_ms} ms. {obs_loss} > {alert_thresh} -> quarantined -> {site_b} ({facility_b}).</think>The total timeout budget is {total_ms} ms ({total_attempts} attempts at {timeout_ms} ms each). Because {obs_loss} {unit} exceeds {alert_thresh} {unit}, the {material_a} unit is quarantined and transferred to {site_b} ({facility_b}) for {process}."
                );
                single_turn_example(
                    id,
                    "english_reading_dynamic",
                    prompt,
                    answer,
                    false,
                    false,
                    false,
                    None,
                )
            }
        }
        _ => {
            // Causal mechanism stated strictly in text (novel lexicon entities, zero template collapse!)
            let spike_val = rng.gen_range(15..95) * 2;
            let drop_pct = *pick(rng, &[15usize, 25, 35, 45]);
            let t0 = rng.gen_range(2..15);
            let t1 = t0 + rng.gen_range(3..7);
            let t2 = t1 + rng.gen_range(3..7);
            let passage = format!(
                "Incident Note ({site_a} {facility_a}):\n\
                At T+{t0:02}m, {material_a} residue obstructed the {instrument} intake during {process}. \
                At T+{t1:02}m, chamber readings climbed to {spike_val} {unit}, forcing the {role} to throttle {item_noun} feed by {drop_pct}%. \
                At T+{t2:02}m, downstream {facility_b} output stalled completely due to feed starvation."
            );
            if (idx / 5) % 2 == 0 {
                let q = format!(
                    "Strictly from the {site_a} incident note, identify the initiating cause (with timestamp), the intermediate mediator, and the final effect."
                );
                let prompt = wrap_reading_prompt(rng, &passage, &q);
                let answer = format!(
                    "<think>Bind to {site_a} note: T+{t0:02}m residue obstruction -> T+{t1:02}m {spike_val} {unit} / {drop_pct}% throttle -> T+{t2:02}m {facility_b} stall.</think>Initiating cause (T+{t0:02}m): {material_a} residue obstructed the {instrument} intake during {process}. Intermediate mediator (T+{t1:02}m): readings climbed to {spike_val} {unit}, forcing a {drop_pct}% {item_noun} feed throttle. Final effect (T+{t2:02}m): downstream {facility_b} output stalled from feed starvation."
                );
                single_turn_example(
                    id,
                    "english_reading_dynamic",
                    prompt,
                    answer,
                    false,
                    false,
                    false,
                    None,
                )
            } else {
                let q = format!(
                    "Assuming no independent backup fault occurred at {site_a}, when is the earliest point to intervene to prevent the T+{t2:02}m {facility_b} stall?"
                );
                let prompt = wrap_reading_prompt(rng, &passage, &q);
                let answer = format!(
                    "<think>{site_a}: T+{t0:02}m obstruction triggers T+{t1:02}m throttle; clearing residue before T+{t1:02}m stops T+{t2:02}m stall.</think>Intervene at or before T+{t1:02}m (immediately after the T+{t0:02}m {material_a} residue obstruction in the {instrument} intake) so readings do not spike to {spike_val} {unit} and trigger the T+{t2:02}m {facility_b} stall."
                );
                single_turn_example(
                    id,
                    "english_reading_dynamic",
                    prompt,
                    answer,
                    false,
                    false,
                    false,
                    None,
                )
            }
        }
    }
}

/// Public generator for fresh open-vocabulary dynamic reading comprehension dialogues
/// (`category = "english_reading_dynamic"`) drawing entities, materials, instruments, units,
/// verbs, adverbs, and facilities from the full `nursery::Lexicon::standard()` + all 156
/// scientific/technical terms across exact fact lookup, numerical comparison, conditional rules,
/// multi-sentence inference/arithmetic, stated causal mechanisms, and 20% `<refuse>` items.
pub fn generate_dynamic_reading_comprehension(seed: u64, count: usize) -> Vec<DialogueExample> {
    if count == 0 {
        return Vec::new();
    }
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed ^ 0xD7A4_2E51_77AA_3003);
    let vocab = DynamicReadingVocab::build();
    (0..count)
        .map(|i| gen_pillar3_reading_dynamic(&mut rng, i, &vocab))
        .collect()
}

// --- Pillar 3B: Real `<retrieve>...</retrieve><result>...</result>` Synthesis ---

fn is_kb_query_stopword(w: &str) -> bool {
    matches!(
        w.to_ascii_lowercase().as_str(),
        "fn" | "struct"
            | "enum"
            | "trait"
            | "pub"
            | "lib"
            | "mod"
            | "the"
            | "for"
            | "and"
            | "with"
            | "via"
            | "from"
            | "into"
            | "that"
            | "this"
            | "when"
            | "only"
    )
}

fn build_kb_query_from_doc(doc: &KnowledgeDoc) -> String {
    let mut terms: Vec<&str> = Vec::new();

    // 1. Prioritize exact symbol / crate tokens from `doc.title` (e.g. `marrow-memory::match_intentions (fn)`).
    if let Some((prefix, rest)) = doc.title.split_once("::") {
        let crate_tok = prefix.trim();
        if crate_tok.len() >= 3 && !is_kb_query_stopword(crate_tok) {
            terms.push(crate_tok);
        }
        // Item identifier right after `::` (or final path segment) MUST appear in query!
        for seg in rest.split("::") {
            if let Some(ident) = seg
                .split(|c: char| !c.is_alphanumeric() && c != '_' && c != '-')
                .find(|s| !s.is_empty())
            {
                if ident.len() >= 3
                    && !is_kb_query_stopword(ident)
                    && !terms.iter().any(|t| t.eq_ignore_ascii_case(ident))
                    && terms.len() < 6
                {
                    terms.push(ident);
                }
            }
        }
    }

    // 2. Add remaining meaningful title words (handles descriptive Rust guide titles cleanly).
    for word in doc
        .title
        .split(|c: char| !c.is_alphanumeric() && c != '_' && c != '-')
    {
        if word.len() >= 3
            && !is_kb_query_stopword(word)
            && !terms.iter().any(|t| t.eq_ignore_ascii_case(word))
            && terms.len() < 6
        {
            terms.push(word);
        }
    }

    // 3. Add distinctive tags (e.g. module name) without drowning out the symbol name.
    for tag in &doc.tags {
        let t = tag.as_str();
        if t.len() >= 3
            && !is_kb_query_stopword(t)
            && !terms.iter().any(|x| x.eq_ignore_ascii_case(t))
            && terms.len() < 6
        {
            terms.push(t);
        }
    }

    if terms.is_empty() {
        doc.title.clone()
    } else {
        terms.join(" ")
    }
}

fn first_two_sentences(text: &str) -> String {
    let mut count = 0usize;
    let mut end = text.len();
    for (i, ch) in text.char_indices() {
        if ch == '.' && (i + 1 == text.len() || text.as_bytes()[i + 1].is_ascii_whitespace()) {
            count += 1;
            if count == 2 {
                end = i + 1;
                break;
            }
        }
    }
    text[..end].trim().to_string()
}

fn gen_pillar3_retrieve(
    rng: &mut Xoshiro256PlusPlus,
    idx: usize,
    kb_docs: &[KnowledgeDoc],
    rag: &LocalRagEngine,
) -> DialogueExample {
    let id = format!("eng_retrieve_{idx:05}");

    // ~15% negative-retrieval calibration: query non-existent symbol -> empty/irrelevant result -> <refuse>
    if idx % 7 == 6 {
        let fake_syms = [
            "marrow_quantum::hyper_flux_scheduler",
            "std::os::chronos::predict_future_tick",
            "marrow_cuda::warp_telepathy_reduce",
            "core::mem::transmute_unverified_magic",
            "haec_std::astral::zero_cost_oracle",
            "marrow_memory::ephemeral_crystal_cache",
        ];
        let sym = *pick(rng, &fake_syms);
        let query = sym.replace("::", " ");
        let (_hits, result_block) =
            rag.execute_retrieve_turn(&format!("<retrieve>{query}</retrieve>"), None, 2, 384);
        let neg_prompts = [
            format!(
                "Using the local documentation store, explain the exact signature and semantics of `{sym}`."
            ),
            format!(
                "Can you look up `{sym}` in the local KB and tell me what parameters it takes?"
            ),
            format!("Check our reference docs for `{sym}` and describe its behavior."),
            format!("What does `{sym}` do according to the local documentation?"),
        ];
        let prompt = pick(rng, &neg_prompts).clone();
        let answer = format!(
            "<think>Query local KB for `{sym}` instead of guessing.</think><retrieve>{query}</retrieve>{result_block}<think>No entry matches `{sym}`; refuse per Axiom A4.</think><refuse>I cannot document `{sym}` because the local knowledge base contains no matching specification for it. Please supply the crate source file or API definition."
        );
        return single_turn_example(
            id,
            "english_retrieve",
            prompt,
            answer,
            true,
            true,
            false,
            None,
        );
    }

    let doc = &kb_docs[rng.gen_range(0..kb_docs.len())];
    let query = build_kb_query_from_doc(doc);
    let (hits, result_block) =
        rag.execute_retrieve_turn(&format!("<retrieve>{query}</retrieve>"), None, 2, 480);

    let phrasings = [
        format!(
            "Check local Rust/marrow documentation and summarize the key rules for \"{}\".",
            doc.title
        ),
        format!(
            "What do our local technical references advise regarding {} ({})? Ground your answer strictly in retrieved documentation.",
            doc.title, doc.category
        ),
        format!(
            "Look up `{}` in the local knowledge base and give a concise, accurate engineering summary.",
            doc.title
        ),
        format!(
            "Consult the local reference store on `{}` and explain the essential takeaway.",
            doc.title
        ),
        format!(
            "Using `<retrieve>`, verify what our local KB says about {}.",
            doc.title
        ),
        format!(
            "Briefly explain `{}` ({}) based strictly on the local docs.",
            doc.title, doc.category
        ),
        format!(
            "Pull the reference card for \"{}\" and distill the core rule.",
            doc.title
        ),
        format!(
            "What is the documented guidance for `{}` in our local knowledge store?",
            doc.title
        ),
        format!(
            "Verify the exact details of `{}` from local documentation before answering.",
            doc.title
        ),
        format!(
            "I need an accurate note on \"{}\"—check the local KB first.",
            doc.title
        ),
        format!(
            "Summarize the verified local documentation entry covering {} ({}).",
            doc.title, doc.category
        ),
        format!(
            "Query local documentation for `{}` and report only what is verified.",
            doc.title
        ),
    ];
    let prompt = pick(rng, &phrasings).clone();

    let top_title = hits
        .first()
        .map(|h| h.title.as_str())
        .unwrap_or(doc.title.as_str());
    let summary_body = first_two_sentences(
        hits.first()
            .map(|h| h.text.as_str())
            .unwrap_or(doc.text.as_str()),
    );

    let answer = format!(
        "<think>Retrieve local entry for \"{}\" before answering.</think><retrieve>{query}</retrieve>{result_block}<think>Synthesize verified rules from \"{top_title}\".</think>According to the local documentation ({top_title}): {summary_body}",
        doc.title
    );

    single_turn_example(
        id,
        "english_retrieve",
        prompt,
        answer,
        true,
        false,
        false,
        None,
    )
}

// --- Pillar 4A: Argument Critique (10 Logical Fallacy Families) ---

fn gen_pillar4_critique(rng: &mut Xoshiro256PlusPlus, idx: usize) -> DialogueExample {
    let id = format!("eng_critique_{idx:05}");
    let kind = idx % 10;
    let (arg, flaw, think, critique) = match kind {
        0 => {
            // Affirming the consequent
            let cases = [
                (
                    "If the memory leak patch was deployed, server RAM usage stays below 4 GiB. Today RAM usage is 3.2 GiB. Therefore, the memory leak patch must have been deployed.",
                    "RAM could stay below 4 GiB simply because traffic was low or the service recently restarted.",
                ),
                (
                    "If a crate is `#![no_std]`, it compiles to `wasm32-unknown-unknown`. This crate compiles to `wasm32-unknown-unknown`, so it must be `#![no_std]`.",
                    "Pure-compute `std` crates also compile to `wasm32-unknown-unknown` without `#![no_std]`.",
                ),
                (
                    "If the catalyst is active, reaction temperature rises past 400 K. The sensor reads 415 K, so the catalyst must be active.",
                    "An external heater fault or blocked coolant loop could also raise temperature to 415 K.",
                ),
            ];
            let (a, ce) = *pick(rng, &cases);
            (
                a.to_string(),
                "affirming the consequent",
                "Premises have form `P -> Q` and `Q`, concluding `P`. This is invalid because Q can occur via alternative causes.".to_string(),
                format!("This argument commits the formal fallacy of affirming the consequent (`P -> Q`, `Q`, therefore `P`). Observing the consequent does not uniquely identify the antecedent: {ce} Direct verification of the antecedent itself is required."),
            )
        }
        1 => {
            // Denying the antecedent
            let cases = [
                (
                    "If the build enables LTO, binary size drops under 2 MiB. We disabled LTO, so the binary cannot be under 2 MiB.",
                    "Stripping debug symbols or trimming dependencies can also keep the binary under 2 MiB without LTO.",
                ),
                (
                    "If the sensor uses gold-plated pins, contact resistance stays low. This revision uses tin-plated pins, therefore its contact resistance must be high.",
                    "Other contact designs or fresh tin coatings can still achieve low contact resistance.",
                ),
            ];
            let (a, ce) = *pick(rng, &cases);
            (
                a.to_string(),
                "denying the antecedent",
                "Premises have form `P -> Q` and `~P`, concluding `~Q`. Fails because P is only sufficient, not necessary, for Q.".to_string(),
                format!("This argument commits the formal fallacy of denying the antecedent (`P -> Q`, `~P`, therefore `~Q`). Ruling out one sufficient condition does not rule out the outcome: {ce}"),
            )
        }
        2 => {
            // Base-rate neglect across 6 diverse real-world domains & population sizes (exact Bayes PPV!)
            let domains = [
                (
                    "micro-cracked weld",
                    "bridge joints",
                    "ultrasound scan",
                    "inspector",
                ),
                (
                    "rare metabolic marker",
                    "screened patients",
                    "rapid assay",
                    "clinician",
                ),
                (
                    "malicious phishing attachment",
                    "incoming emails",
                    "gateway filter",
                    "analyst",
                ),
                (
                    "cracked rotor blade",
                    "wind turbines",
                    "acoustic monitor",
                    "operator",
                ),
                (
                    "counterfeit voltage regulator",
                    "board lots",
                    "X-ray screening",
                    "auditor",
                ),
                (
                    "invasive beetle colony",
                    "sampled pine trees",
                    "trap survey",
                    "forester",
                ),
            ];
            let (defect, items, test_name, speaker) = *pick(rng, &domains);
            let pop = *pick(rng, &[1_000usize, 2_000, 5_000, 10_000, 20_000]);
            let prev_div = *pick(rng, &[100usize, 200, 500]); // 1%, 0.5%, 0.2%
            let tp = (pop / prev_div).max(1);
            let non_cases = pop - tp;
            let fp_pct = *pick(rng, &[2usize, 4, 5]);
            let fp = (non_cases * fp_pct) / 100;
            let total_pos = tp + fp;
            let ppv_pct = (tp as f64 * 100.0) / (total_pos as f64);
            let spec = 100 - fp_pct;
            let a = format!(
                "A {defect} occurs in {tp} out of every {pop} {items}. A {test_name} catches 100% of true cases with {spec}% specificity ({fp_pct}% false positives). When one item flags positive, the {speaker} concludes there is a {spec}% chance it genuinely has the {defect}."
            );
            let t = format!(
                "Of {pop} {items}: {tp} true positives and {fp} false positives ({fp_pct}% of {non_cases}). Posterior = {tp}/{total_pos} = {ppv_pct:.1}%, not {spec}%."
            );
            let c = format!(
                "This commits base-rate neglect (confusing specificity `P(- | clean)` with positive predictive value `P(case | +)`). Out of {pop} {items}, {tp} genuine cases test positive while {fp_pct}% of the {non_cases} normal {items} generate {fp} false alarms. Among {total_pos} total flags, only {tp}/{total_pos} ({ppv_pct:.1}%) are true cases—far below {spec}%."
            );
            (a, "base-rate neglect", t, c)
        }
        3 => {
            // Survivorship bias
            let cases = [
                (
                    "Every production microservice that has stayed online for five years uses custom hand-rolled RPC framing. Therefore, hand-rolled RPC framing makes services more reliable than standard protocols.",
                    "It ignores all services that adopted hand-rolled RPC framing and were retired, rewritten, or failed early.",
                ),
                (
                    "All ten veteran open-source crates in our survey ship without property tests and have high star counts. Therefore, property tests do not improve crate longevity.",
                    "Selecting only surviving popular crates excludes the many untested crates that failed from silent regressions and disappeared.",
                ),
            ];
            let (a, ce) = *pick(rng, &cases);
            (
                a.to_string(),
                "survivorship bias",
                "The sample conditions on survival/success, omitting failed cases with the same trait.".to_string(),
                format!("This argument suffers from survivorship bias. {ce} To estimate whether the trait helps or hurts reliability, you must compare survival rates across BOTH surviving and failed cohorts."),
            )
        }
        4 => {
            // Post hoc ergo propter hoc
            let cases = [
                (
                    "Ten minutes after we changed the dashboard font color, p99 API latency dropped by 40%. Clearly the dashboard color change sped up our backend.",
                    "A scheduled batch job ending or traffic subsiding at the same time is a far more plausible cause.",
                ),
                (
                    "Two days after the observatory repainted its dome, solar flare activity declined. Repainting the dome clearly calmed solar activity.",
                    "Temporal precedence alone does not establish a causal mechanism.",
                ),
            ];
            let (a, ce) = *pick(rng, &cases);
            (
                a.to_string(),
                "post hoc ergo propter hoc",
                "Event B followed event A in time, and the speaker infers A caused B without mechanism or control.".to_string(),
                format!("This is a post hoc ergo propter hoc fallacy (inferring causation merely from temporal order). {ce} Valid causal attribution requires a plausible mechanism and controlled comparison."),
            )
        }
        5 => {
            // False dilemma
            let cases = [
                (
                    "Either we disable all compiler warnings to ship faster, or we freeze product releases forever. Since we cannot freeze releases, we must disable all warnings.",
                    "Teams routinely fix warnings incrementally, gate only new modules with `-D warnings`, or automate lints in CI.",
                ),
                (
                    "Either a model memorizes every fact in its weights or it is useless for technical work. Therefore, compact 40M models are useless.",
                    "External local retrieval (`<retrieve>`) separates procedural reasoning in compact weights from verifiable external documentation.",
                ),
            ];
            let (a, ce) = *pick(rng, &cases);
            (
                a.to_string(),
                "false dilemma",
                "Two extreme options are presented as jointly exhaustive when realistic middle alternatives exist.".to_string(),
                format!("This argument commits a false dilemma (false dichotomy) by treating two extremes as the only possible choices. {ce}"),
            )
        }
        6 => {
            // Hasty generalization
            let n_obs = rng.gen_range(2..4);
            let a = format!(
                "I benchmarked {n_obs} tiny 10-element arrays and insertion sort beat mergesort on all {n_obs}. Therefore, insertion sort is faster than mergesort on all array sizes."
            );
            (
                a,
                "hasty generalization",
                "Extrapolating from 2-3 small unrepresentative inputs to all input sizes ignores O(n^2) vs O(n log n) scaling.".to_string(),
                format!("This commits hasty generalization from a tiny, non-representative sample ({n_obs} small inputs). Insertion sort's low constant overhead wins at n = 10, but its O(n^2) growth quickly loses to mergesort's O(n log n) as n grows."),
            )
        }
        7 => {
            // Simpson's paradox across 4 varied domains (exact verified subgroup vs aggregate rates!)
            let sp_cases = [
                (
                    "Solver A",
                    "Solver B",
                    "easy tasks",
                    "hard tasks",
                    "On easy tasks, Solver A passes 18/20 (90%) while Solver B passes 80/100 (80%). On hard tasks, Solver A passes 40/100 (40%) while Solver B passes 6/20 (30%). Looking only at the combined total—Solver A 58/120 (48.3%) vs Solver B 86/120 (71.7%)—the report concludes Solver B is strictly stronger.",
                ),
                (
                    "Clinic A",
                    "Clinic B",
                    "mild cases",
                    "severe cases",
                    "For mild cases, Clinic A recovers 18/20 (90%) vs Clinic B 80/100 (80%). For severe cases, Clinic A recovers 40/100 (40%) vs Clinic B 6/20 (30%). Because the pooled total shows Clinic A at 58/120 (48.3%) and Clinic B at 86/120 (71.7%), a commentator claims Clinic B delivers better care.",
                ),
                (
                    "Cache X",
                    "Cache Y",
                    "small payloads",
                    "large payloads",
                    "On small payloads, Cache X hits 18/20 (90%) vs Cache Y 80/100 (80%). On large payloads, Cache X hits 40/100 (40%) vs Cache Y 6/20 (30%). Using the pooled rate (X: 58/120 = 48.3%, Y: 86/120 = 71.7%), the review declares Cache Y superior.",
                ),
                (
                    "Plant North",
                    "Plant South",
                    "standard alloys",
                    "high-temp alloys",
                    "On standard alloys, Plant North passes QC on 18/20 (90%) vs Plant South 80/100 (80%). On high-temp alloys, Plant North passes 40/100 (40%) vs Plant South 6/20 (30%). Citing only the combined totals (58/120 vs 86/120), management concludes Plant South has higher quality.",
                ),
            ];
            let (first_name, second_name, easy_lbl, hard_lbl, a) = *pick(rng, &sp_cases);
            (
                a.to_string(),
                "Simpson's paradox",
                format!(
                    "{first_name} beats {second_name} in both strata (90%>80%, 40%>30%), but pooled average flips due to unequal mix."
                ),
                format!(
                    "This is Simpson's paradox driven by an imbalanced mix (confounding by stratum difficulty). {first_name} outperforms {second_name} on BOTH {easy_lbl} (90% vs 80%) and {hard_lbl} (40% vs 30%), yet trails in the unweighted aggregate (48.3% vs 71.7%) solely because 83% of {first_name}'s workload fell in the harder stratum versus 17% for {second_name}. Compare stratified rates rather than imbalanced totals."
                ),
            )
        }
        8 => {
            // Equivocation
            let cases = [
                (
                    "Any function with O(1) lookup is fast. This lookup performs 50 million cryptographic rounds in constant time independent of n, so it is O(1). Therefore, it is fast for real-time audio.",
                    "\"Fast\" shifts from asymptotic independence of n (O(1)) to low wall-clock latency, ignoring a huge constant factor.",
                ),
                (
                    "Safe Rust prevents all undefined behavior, and \"safe\" means impossible to fail in production. Therefore, a safe Rust service can never crash or deadlock.",
                    "\"Safe\" shifts from Rust's memory-safety guarantee (no UB) to total operational infallibility; safe Rust can still panic, OOM, or deadlock.",
                ),
            ];
            let (a, ce) = *pick(rng, &cases);
            (
                a.to_string(),
                "equivocation",
                "A key technical term is used with two incompatible meanings across premises."
                    .to_string(),
                format!(
                    "This argument commits the fallacy of equivocation by sliding between two distinct meanings of the same word. {ce}"
                ),
            )
        }
        _ => {
            // Circular reasoning
            let cases = [
                (
                    "Our proprietary compression score proves the model is accurate, because we know the model is accurate and therefore the compression score must be trustworthy.",
                    "The reliability of the score is justified by assuming the very model accuracy it is supposed to prove.",
                ),
                (
                    "This scheduling policy is optimal because no better policy exists, and we know no better policy exists since this one is optimal.",
                    "The premise merely restates the conclusion in different words without independent proof or benchmark evidence.",
                ),
            ];
            let (a, ce) = *pick(rng, &cases);
            (
                a.to_string(),
                "circular reasoning (begging the question)",
                "The conclusion is assumed inside its own justification without independent evidence.".to_string(),
                format!("This is circular reasoning (petitio principii / begging the question). {ce} An independent criterion or empirical proof is required."),
            )
        }
    };

    let critique_wrappers = [
        format!(
            "Critique the following argument. Identify the specific logical or statistical flaw and explain why the conclusion does not follow:\n\n\"{arg}\""
        ),
        format!("What is logically or statistically wrong with this reasoning?\n\n{arg}"),
        format!("A colleague made the argument below. Pinpoint the fallacy cleanly:\n\n\"{arg}\""),
        format!(
            "Does the conclusion below actually follow from the premises? Explain the exact error:\n\n{arg}"
        ),
        format!("Evaluate this claim critically and name the reasoning flaw:\n\n\"{arg}\""),
        format!("Spot the logical/statistical mistake in the short passage below:\n\n{arg}"),
        format!("Why is the following inference invalid?\n\n\"{arg}\""),
        format!("Inspect this argument for hidden bias or formal fallacy:\n\n{arg}"),
        format!(
            "Review the reasoning below and explain why its conclusion is unsupported:\n\n\"{arg}\""
        ),
        format!("Identify the error in inference here:\n\n{arg}"),
        format!(
            "Can we trust the conclusion below? Name the flaw and explain briefly:\n\n\"{arg}\""
        ),
        format!("Break down what goes wrong in the following argument:\n\n{arg}"),
    ];
    let prompt = pick(rng, &critique_wrappers).clone();
    let answer = format!("<think>{think} Flaw: {flaw}.</think>{critique}");
    single_turn_example(
        id,
        "english_critique",
        prompt,
        answer,
        false,
        false,
        false,
        None,
    )
}

// --- Pillar 4B: Structured Technical Summarization (Explicit Word-Budget <= 38 words) ---

fn gen_pillar4_summary(rng: &mut Xoshiro256PlusPlus, idx: usize) -> DialogueExample {
    let id = format!("eng_summary_{idx:05}");
    let projects = [
        (
            "BF16 FlashAttention-2",
            "peak VRAM",
            "VRAM dropped 10.4 to 5.8 GiB",
            "throughput rose 1.9x",
            "head dim Dh != 64 needs fallback",
        ),
        (
            "EpisodicStore BM25 indexing",
            "p99 latency",
            "latency fell 14.2 to 0.38 ms",
            "scores matched within 1e-5",
            "postings add ~18 MiB RAM",
        ),
        (
            "Wasm precompilation caching",
            "verification time",
            "36-case checks fell 610 to 42 ms",
            "fuel bounds stayed identical",
            "modules >4 MiB evict past 64 entries",
        ),
        (
            "adaptive KL-exit pondering",
            "inference passes",
            "simple passes fell 8 to 3.4",
            "hard accuracy stayed within 0.4 pts",
            "recalibrate thresholds after weight shifts",
        ),
        (
            "PEFT LoRA checkpoints",
            "checkpoint size",
            "disk footprint shrank 940 to 22 MiB",
            "signature reloads passed",
            "merging adapters requires offline BF16 export",
        ),
        (
            "fused RMSNorm kernels",
            "step latency",
            "step time dropped 48 to 39 ms",
            "outputs stayed bit-exact",
            "hidden size must divide by 64",
        ),
        (
            "deterministic arena pooling",
            "allocator overhead",
            "overhead fell 9.4 to 1.2 ms",
            "memory leaks stayed zero",
            "arenas release RAM only on reset",
        ),
        (
            "streaming CRC32C checks",
            "verification throughput",
            "throughput reached 4.2 GiB/s",
            "zero blocks corrupted",
            "SIMD path currently supports x86_64 only",
        ),
        (
            "batched Ed25519 verification",
            "audit throughput",
            "checks sped up 3.1x",
            "tamper tests stayed 100% strict",
            "failed batches fall back to per-item checks",
        ),
        (
            "zero-copy JSONL scanning",
            "parse allocations",
            "heap bytes fell 85%",
            "ingest rose to 1.8 GiB/s",
            "escaped strings still allocate temporary buffers",
        ),
        (
            "ring-buffer backpressure",
            "tail drop rate",
            "dropped frames fell 6.2% to 0.1%",
            "RAM stayed capped at 64 MiB",
            "bursts above 20k fps stall producers",
        ),
        (
            "acoustic telemetry compression",
            "link bandwidth",
            "payload size shrank 62%",
            "SNR stayed within 0.02 dB",
            "encode latency adds 1.4 ms per frame",
        ),
    ];
    let (proj, metric, delta1, delta2, caveat) = *pick(rng, &projects);
    let runs = rng.gen_range(5..15);
    let paragraph = format!(
        "Over {runs} independent evaluation runs on a single desktop node, we audited {proj}. \
        Prior to the change, engineers observed frequent resource bottlenecks that slowed iteration cycles. \
        After deployment, {metric} improved: {delta1}, and {delta2} across the canonical benchmark suite. \
        Deterministic replay checks confirmed zero numerical regressions or sandbox boundary violations. \
        However, one operational limitation remains: {caveat}. \
        Before expanding deployment, the team will document this boundary explicitly in the runtime manifest."
    );

    let bullet_style = idx % 2 == 1;
    let prompt = if bullet_style {
        let wrappers = [
            format!(
                "Summarize the technical report below in under 45 words using three concise bullets labeled Finding, Evidence, and Caveat. Do not add facts outside the text:\n\n{paragraph}"
            ),
            format!(
                "Distill this engineering note into three crisp bullets (Finding, Evidence, Caveat) in under 45 words using only stated facts:\n\n{paragraph}"
            ),
            format!(
                "Extract Finding, quantitative Evidence, and main Caveat from the report below in under 45 words:\n\n{paragraph}"
            ),
            format!(
                "Read the report and produce a 3-bullet digest (Finding / Evidence / Caveat) under 45 words without extrapolating:\n\n{paragraph}"
            ),
            format!(
                "Condense this benchmark report in under 45 words into three labeled bullets—Finding, Evidence, and Caveat:\n\n{paragraph}"
            ),
            format!(
                "Give a structured 3-point summary (Finding, Evidence, Caveat) in under 45 words strictly grounded in this text:\n\n{paragraph}"
            ),
        ];
        pick(rng, &wrappers).clone()
    } else {
        let wrappers = [
            format!(
                "Summarize the technical report below in two concise sentences (under 45 words): Sentence 1 states the core result and metrics; Sentence 2 states the main caveat.\n\n{paragraph}"
            ),
            format!(
                "Write a tight two-sentence summary in under 45 words—first the key result and numbers, second the main caveat:\n\n{paragraph}"
            ),
            format!(
                "Compress the text below into two concise sentences under 45 words: headline finding with metrics, followed by the stated limit.\n\n{paragraph}"
            ),
            format!(
                "In two concise sentences (under 45 words), capture (1) what improved and by how much, and (2) what caveat remains:\n\n{paragraph}"
            ),
            format!(
                "Provide a 2-sentence technical abstract in under 45 words covering measured gains and the remaining caveat:\n\n{paragraph}"
            ),
            format!(
                "Boil this note down to two concise sentences in under 45 words (result + metrics, then key limitation):\n\n{paragraph}"
            ),
        ];
        pick(rng, &wrappers).clone()
    };
    let answer = if bullet_style {
        format!(
            "<think>Keep under 40 words; copy exact {runs} runs, metrics, and caveat.</think>- **Finding**: {proj} improved {metric} with zero regressions.\n- **Evidence**: Over {runs} runs, {delta1} and {delta2}.\n- **Caveat**: {caveat}."
        )
    } else {
        format!(
            "<think>Two concise sentences under 40 words; copy exact {runs} runs, metrics, and caveat.</think>Across {runs} runs, {proj} improved {metric}: {delta1} and {delta2} with zero regressions. Main caveat: {caveat}."
        )
    };
    single_turn_example(
        id,
        "english_summary",
        prompt,
        answer,
        false,
        false,
        false,
        None,
    )
}

// --- Pillar 5: Pragmatics & 2-Turn Clarification ---

struct PragmaticScenario {
    u1: &'static str,
    ambig_thought: &'static str,
    clarify_q: &'static str,
    u2_a: &'static str,
    a2_a: &'static str,
    u2_b: &'static str,
    a2_b: &'static str,
}

const PRAGMATIC_SCENARIOS: &[PragmaticScenario] = &[
    PragmaticScenario {
        u1: "Write the policy for returning the top-performing worker ID from a list of `(id, score)` records.",
        ambig_thought: "Two critical edge cases are unspecified: tie-breaking when multiple workers share the maximum score, and behavior on an empty list.",
        clarify_q: "When two workers tie for the highest score, should we pick the smallest worker ID or the earliest entry in the list, and what should be returned if the list is empty?",
        u2_a: "Pick the smallest worker ID on ties, and return `None` on an empty list.",
        a2_a: "<think>Apply confirmed constraints: Option<u32>, max score with tie-break on smallest id.</think>Return `Option<u32>`: yield `None` when empty; otherwise scan once keeping the record with greater `score`, or equal `score` and strictly smaller `id`. Complexity is O(n) time and O(1) space.",
        u2_b: "Keep the first entry encountered on ties, and return `-1` if the list is empty.",
        a2_b: "<think>Apply confirmed constraints: i32 sentinel -1 when empty, strict `>` update to preserve earliest entry on ties.</think>Return `i32`: return `-1` for an empty slice; initialize with the first element and update only when `score > best_score` (strictly greater) so the earliest entry wins ties.",
    },
    PragmaticScenario {
        u1: "Specify how our `#![no_std]` sensor integrator should handle `a + b` when the sum exceeds `i32::MAX`.",
        ambig_thought: "Overflow policy in `#![no_std]` is unspecified: saturating clamp, two's-complement wrapping, or returning `Option<i32>` (`None` on overflow).",
        clarify_q: "Should integer overflow clamp via `saturating_add`, wrap modulo 2^32 via `wrapping_add`, or signal an error via `checked_add` (`Option<i32>`)?",
        u2_a: "Clamp cleanly at `i32::MAX` / `i32::MIN` so downstream actuators never flip sign.",
        a2_a: "<think>Confirmed saturating arithmetic prevents wraparound sign flips.</think>Use `a.saturating_add(b)`. It is panic-free in both debug and release builds, preserves monotonicity at the rails (`i32::MIN..=i32::MAX`), and runs in O(1) without branching traps.",
        u2_b: "Signal an error so the caller discards the corrupted frame.",
        a2_b: "<think>Confirmed fail-closed error propagation via checked_add.</think>Return `Option<i32>` using `a.checked_add(b)`, which returns `None` on overflow so the caller can drop the invalid sensor frame cleanly.",
    },
    PragmaticScenario {
        u1: "Filter all telemetry packets whose timestamp falls between 100 and 200.",
        ambig_thought: "Interval boundary inclusivity is ambiguous: closed `[100, 200]`, half-open `[100, 200)`, or strictly open `(100, 200)`.",
        clarify_q: "Are the bounds 100 and 200 inclusive (`100..=200`), half-open (`100..200`), or strictly exclusive (`100 < t && t < 200`)?",
        u2_a: "Use half-open `[100, 200)` so adjacent 100-ms buckets partition cleanly without double counting.",
        a2_a: "<think>Half-open [100, 200) keeps adjacent windows disjoint.</think>Filter with `(100..200).contains(&ts)` (i.e. `ts >= 100 && ts < 200`). Adjacent windows `[0, 100)`, `[100, 200)`, `[200, 300)` then cover every timestamp exactly once.",
        u2_b: "Include both endpoints `[100, 200]`.",
        a2_b: "<think>Closed interval [100, 200] includes both 100 and 200.</think>Filter with `(100..=200).contains(&ts)` (i.e. `ts >= 100 && ts <= 200`), retaining packets stamped at both 100 and 200.",
    },
    PragmaticScenario {
        u1: "Compute the average storage footprint per checkpoint for our cluster capacity report.",
        ambig_thought: "Both the statistic (arithmetic mean vs median) and the unit base (decimal MB = 10^6 vs binary MiB = 2^20) are unspecified.",
        clarify_q: "Should the report use arithmetic mean or median, and should sizes be reported in binary MiB (1,048,576 bytes) or decimal MB (1,000,000 bytes)?",
        u2_a: "Report arithmetic mean in binary MiB so total disk budget equals `count * mean`.",
        a2_a: "<think>Mean in MiB preserves exact additivity for capacity planning.</think>Sum raw byte sizes across all checkpoints, divide by `count * 1_048_576.0`, and label the column explicitly as `Mean Size (MiB)` so multiplying by checkpoint count matches exact binary disk consumption.",
        u2_b: "Report median in decimal MB to avoid outlier skew for executive slides.",
        a2_b: "<think>Median in decimal MB resists outliers.</think>Sort checkpoint byte counts, take the middle value (or average of the two middle values for even `n`), divide by `1_000_000.0`, and label it `Median Size (MB, base-10)`.",
    },
    PragmaticScenario {
        u1: "Design an in-memory ring queue that uses zero heap allocations AND grows dynamically to arbitrary unbounded length.",
        ambig_thought: "Those two constraints directly contradict each other: zero heap allocation implies fixed compile-time capacity, while unbounded growth requires heap allocation (`alloc::VecDeque`).",
        clarify_q: "Zero heap allocation and unbounded dynamic growth conflict: should we enforce a fixed compile-time capacity (e.g., `[T; N]` with overwrite or reject-on-full), or allow heap growth via `alloc::collections::VecDeque<T>`?",
        u2_a: "Keep zero heap allocation with fixed capacity 1024 and reject new pushes when full.",
        a2_a: "<think>Confirmed fixed-capacity bounded ring buffer in #![no_std].</think>Use a stack/static `[T; 1024]` array with `head`, `len`, and `try_push(&mut self, v: T) -> Result<(), T>` returning `Err(v)` when `len == 1024`. All operations are O(1) with zero heap allocations.",
        u2_b: "Allow heap allocation with a configurable soft cap.",
        a2_b: "<think>Confirmed VecDeque with explicit cap check.</think>Wrap `alloc::collections::VecDeque<T>` with `VecDeque::with_capacity(initial)` and check `self.buf.len() < self.max_cap` on push so memory stays bounded while scaling cleanly up to the configured cap.",
    },
    PragmaticScenario {
        u1: "Sort the list of module filenames `[\"mod_10\", \"mod_2\", \"mod_1\"]` for our deterministic manifest.",
        ambig_thought: "Ordering rule is ambiguous between standard lexicographical ASCII order (`mod_1`, `mod_10`, `mod_2`) and natural numeric-suffix order (`mod_1`, `mod_2`, `mod_10`).",
        clarify_q: "Do you want standard lexicographical (ASCII byte) sorting (`mod_1, mod_10, mod_2`) or natural numeric-suffix sorting (`mod_1, mod_2, mod_10`)?",
        u2_a: "Standard ASCII lexicographical order so it matches `BTreeMap<String, _>` keys directly.",
        a2_a: "<think>Confirmed standard byte-lexicographical order.</think>Use `names.sort()`, yielding `[\"mod_1\", \"mod_10\", \"mod_2\"]`, which matches Rust's `Ord` on `String` and `BTreeMap` iteration order bit-for-bit.",
        u2_b: "Natural numeric order on the trailing integer suffix.",
        a2_b: "<think>Confirmed natural ordering on (prefix, parsed u64 suffix).</think>Sort by key `(prefix, suffix_num)` parsed after the last `'_'`, yielding `[\"mod_1\", \"mod_2\", \"mod_10\"]` with lexicographical tie-breaking on equal prefixes.",
    },
    PragmaticScenario {
        u1: "Round the computed batch quota `total_items / num_workers` to an integer.",
        ambig_thought: "Integer division rounding mode is unspecified: floor (truncate), ceiling, or round-to-nearest-even.",
        clarify_q: "Should fractional quotas round down (floor), round up (ceiling via `div_ceil`), or round to the nearest integer?",
        u2_a: "Round up with `div_ceil` so every item is guaranteed a slot.",
        a2_a: "<think>Confirmed ceiling division for non-zero workers.</think>Check `num_workers > 0` first, then compute `total_items.div_ceil(num_workers)`. That guarantees `quota * num_workers >= total_items` with zero overflow risk.",
        u2_b: "Round down (floor) and distribute the remainder one-by-one to the first `r` workers.",
        a2_b: "<think>Confirmed balanced floor + remainder distribution.</think>Give worker `i` `base + usize::from(i < rem)` where `base = total_items / num_workers` and `rem = total_items % num_workers`, ensuring exact sum conservation and max imbalance <= 1.",
    },
    PragmaticScenario {
        u1: "Deduplicate incoming tag strings before indexing them in our local search engine.",
        ambig_thought: "Case sensitivity and whitespace normalization rules are unspecified (`\"Rust\"` vs `\"rust\"`, `\" rust \"`).",
        clarify_q: "Should deduplication be case-sensitive on raw strings, or should tags be trimmed and ASCII-lowercased first?",
        u2_a: "Trim whitespace and ASCII-lowercase first, preserving sorted deterministic order.",
        a2_a: "<think>Normalize with trim + to_ascii_lowercase, then collect into BTreeSet.</think>Map each tag via `t.trim().to_ascii_lowercase()`, discard empty strings, and insert into a `BTreeSet<String>` (or `Vec` + `sort_unstable` + `dedup`) for canonical, deterministic deduplication.",
        u2_b: "Keep exact case sensitivity and only strip surrounding whitespace.",
        a2_b: "<think>Preserve exact case after trimming.</think>Map via `t.trim()`, skip empty entries, and deduplicate with exact string equality so `\"Rust\"` and `\"rust\"` remain distinct keys.",
    },
    PragmaticScenario {
        u1: "The parser updated the index before the verifier rejected it. Which component should roll back?",
        ambig_thought: "The pronoun \"it\" is ambiguous—it could refer to the updated index, the incoming record, or the parser transaction.",
        clarify_q: "Do you want to roll back the index mutation to its pre-update snapshot, or keep the index and only mark the rejected record as quarantined?",
        u2_a: "Roll back the entire index mutation atomically so rejected data never becomes queryable.",
        a2_a: "<think>Confirmed atomic rollback of index state.</think>Stage index updates into a transaction buffer (or snapshot prior postings) and commit only after the verifier returns `Ok`; on rejection, discard the staged buffer so readers never observe unverified state.",
        u2_b: "Keep an append-only audit trail and mark the entry quarantined rather than deleting it.",
        a2_b: "<think>Confirmed supersede/quarantine without deletion.</think>Append a quarantine status record referencing the entry ID and exclude quarantined IDs from active queries while preserving the full immutable audit log.",
    },
    PragmaticScenario {
        u1: "Parse a stream of newline-delimited JSONL metrics where one line may be truncated after a power loss.",
        ambig_thought: "Error handling policy for malformed trailing lines is unspecified: fail-fast on any bad line or skip/truncate the corrupted tail with a warning.",
        clarify_q: "Should the loader fail fast on any malformed JSONL line, or skip a corrupted final line while logging its line number?",
        u2_a: "Fail fast with an error on any malformed line so silent data loss is impossible.",
        a2_a: "<think>Confirmed strict fail-fast validation.</think>Return `Err` immediately with line number context whenever `serde_json::from_str` fails on any non-empty line, refusing partial ingestion.",
        u2_b: "Recover cleanly only if corruption is on the very last line; fail on mid-file corruption.",
        a2_b: "<think>Confirmed tail-only crash recovery while rejecting mid-file corruption.</think>Buffer line parsing so an error on any non-final line returns `Err`, whereas a truncated final EOF line is skipped and reported in a recovery count.",
    },
    PragmaticScenario {
        u1: "Convert the temperature alert threshold of 85 into our firmware config.",
        ambig_thought: "Temperature unit is unspecified (85 °C vs 85 °F vs 85 K), which changes hardware shutoff behavior drastically.",
        clarify_q: "Is 85 in degrees Celsius, Fahrenheit, or Kelvin, and what unit does the firmware config expect?",
        u2_a: "85 degrees Celsius, and the firmware expects millidegrees Celsius (`i32`).",
        a2_a: "<think>Convert 85 C -> 85_000 millidegrees C.</think>Set the firmware threshold to `85_000` (85 °C in millidegrees Celsius, stored as `i32`).",
        u2_b: "85 degrees Fahrenheit, and the firmware expects integer degrees Celsius (rounded down).",
        a2_b: "<think>Convert 85 F to C: (85 - 32) * 5 / 9 = 53 * 5 / 9 = 265 / 9 = 29.44 -> floor 29 C.</think>85 °F equals `(85 - 32) * 5 / 9 = 29.44 °C`, so set the integer Celsius threshold to `29` °C.",
    },
    PragmaticScenario {
        u1: "Write a short note explaining our new Wasm sandbox verification gate.",
        ambig_thought: "Target audience and desired length/format are unspecified (e.g., one-paragraph changelog for Rust engineers vs formal security audit summary).",
        clarify_q: "Who is the intended audience (Rust engineers or security auditors), and how concise should the note be?",
        u2_a: "Rust engineers; keep it to two crisp technical sentences.",
        a2_a: "<think>Target: concise 2-sentence engineering note.</think>Every candidate `wasm32-unknown-unknown` module is precompiled once through `WasmSandbox::compile_module` with zero host imports permitted and bounded fuel/epoch limits. Both Cranelift and zero-JIT Pulley interpreter modes enforce identical deterministic execution before any artifact is promoted.",
        u2_b: "Security auditors; provide a formal 3-point control summary.",
        a2_b: "<think>Target: formal 3-point security control summary.</think>1. **Import Isolation**: Candidate Wasm modules declaring any external import are rejected prior to instantiation.\n2. **Resource Bounding**: Every invocation executes under strict deterministic fuel, epoch, and linear-memory ceilings.\n3. **Execution Mode Control**: Verification supports zero-JIT Pulley interpretation to eliminate native code-generation attack surface.",
    },
    PragmaticScenario {
        u1: "Format event timestamps for our distributed audit log.",
        ambig_thought: "Timezone (UTC vs local) and representation (RFC 3339 text vs integer Unix epoch milliseconds) are unspecified.",
        clarify_q: "Should audit timestamps be stored as UTC RFC 3339 strings or integer Unix epoch milliseconds?",
        u2_a: "Integer Unix epoch milliseconds in UTC (`u64`).",
        a2_a: "<think>Confirmed UTC Unix epoch milliseconds as u64.</think>Emit each timestamp as a `u64` count of milliseconds since `1970-01-01T00:00:00Z` so records sort monotonically with zero timezone drift.",
        u2_b: "UTC RFC 3339 strings with second precision (`2026-12-02T10:00:00Z`).",
        a2_b: "<think>Confirmed UTC RFC 3339 strings with second precision.</think>Format timestamps in strict UTC RFC 3339 (`YYYY-MM-DDTHH:MM:SSZ`), preserving human readability and ISO-8601 lexicographical sorting.",
    },
    PragmaticScenario {
        u1: "Define the eviction rule when our 64-entry precompiled module cache reaches capacity.",
        ambig_thought: "Eviction strategy is unspecified: LRU, FIFO, LFU, or rejecting new insertions once full.",
        clarify_q: "When the 64-entry cache is full, should it evict the least-recently-used (LRU) entry, the oldest inserted (FIFO) entry, or reject new inserts?",
        u2_a: "Evict the least-recently-used (LRU) entry and refresh recency on every hit.",
        a2_a: "<think>Confirmed 64-entry LRU eviction refreshing on hits.</think>Track access recency in an LRU order: promote entries on hit, and evict the tail entry before inserting a 65th distinct module.",
        u2_b: "Evict FIFO without touching order on reads to minimize write contention.",
        a2_b: "<think>Confirmed 64-entry FIFO eviction for low read-path contention.</think>Maintain a 64-slot ring queue of inserted keys; on a miss at capacity, evict the oldest inserted key and append the new entry without mutating order on hits.",
    },
    PragmaticScenario {
        u1: "Compute the p95 request latency from our benchmark sample array.",
        ambig_thought: "Percentile estimator is unspecified: nearest-rank index vs linear interpolation between adjacent order statistics, plus empty-input behavior.",
        clarify_q: "Should p95 use nearest-rank indexing (`ceil(0.95 * n) - 1`) or linear interpolation, and what should be returned if the sample array is empty?",
        u2_a: "Nearest-rank indexing and `None` on empty input.",
        a2_a: "<think>Confirmed nearest-rank p95 returning Option<f64>.</think>Return `None` if empty; otherwise sort ascending and return `Some(sorted[(95 * n).div_ceil(100).saturating_sub(1)])`.",
        u2_b: "Linear interpolation on `(n - 1) * 0.95` and `None` on empty input.",
        a2_b: "<think>Confirmed linear interpolation on 0.95 * (n - 1).</think>Return `None` if empty; otherwise sort ascending, compute `pos = 0.95 * (n - 1) as f64`, and linearly interpolate between `sorted[floor(pos)]` and `sorted[ceil(pos)]`.",
    },
    PragmaticScenario {
        u1: "Configure automatic log rotation for the telemetry daemon.",
        ambig_thought: "Rotation trigger (file size vs elapsed time), retention count, and compression policy are unspecified.",
        clarify_q: "Should logs rotate by file size (e.g., 50 MiB) or daily schedule, and how many archived files should be retained?",
        u2_a: "Rotate at 50 MiB per file and retain the last 5 archives uncompressed.",
        a2_a: "<think>Confirmed 50 MiB size trigger keeping 5 uncompressed archives.</think>Rotate whenever the active log reaches 50 MiB, rename sequentially (`.1` through `.5`), and delete any file older than `.5` without compression.",
        u2_b: "Rotate daily at 00:00 UTC and retain 14 gzip-compressed archives.",
        a2_b: "<think>Confirmed daily UTC rotation with 14 gzipped archives.</think>Roll the log at `00:00 UTC` into a dated `.log.gz` file and prune archives older than 14 days.",
    },
    PragmaticScenario {
        u1: "Add retry backoff to our local compiler worker when a transient I/O error occurs.",
        ambig_thought: "Maximum retry count, initial delay, backoff multiplier/cap, and jitter policy are unspecified.",
        clarify_q: "How many retries should be attempted at most, and what initial delay, cap, and jitter policy should govern backoff?",
        u2_a: "Up to 3 retries starting at 100 ms, doubling each attempt with full jitter capped at 1 s.",
        a2_a: "<think>Confirmed 3 retries, 100 ms base, 2x exponential backoff, 1 s cap, full jitter.</think>Retry transient I/O errors up to 3 times using delay `rng(0..=min(1000, 100 * 2^attempt))` ms, then surface the error if the 4th attempt fails.",
        u2_b: "Up to 2 retries with a fixed 250 ms delay and no jitter.",
        a2_b: "<think>Confirmed 2 retries with constant 250 ms delay.</think>Retry up to 2 times sleeping a fixed 250 ms between attempts, returning the underlying I/O error immediately after the second retry fails.",
    },
    PragmaticScenario {
        u1: "Export the verification metrics table to CSV for external auditors.",
        ambig_thought: "Delimiter, header row inclusion, and quoting/escaping rules for commas or quotes inside string fields are unspecified.",
        clarify_q: "Should the CSV include a header row and follow RFC 4180 double-quote escaping for fields containing commas or quotes?",
        u2_a: "Yes: include a header row and apply strict RFC 4180 quoting (`\"\"` for embedded quotes).",
        a2_a: "<think>Confirmed header row plus RFC 4180 CSV escaping.</think>Emit a comma-delimited header line first, wrap any field containing `,`, `\"`, or newlines in double quotes, and escape internal double quotes as `\"\"`.",
        u2_b: "No header row; use tab-separated values (TSV) and strip embedded tabs/newlines.",
        a2_b: "<think>Confirmed headerless TSV sanitizing embedded tabs and newlines.</think>Write headerless `\\t`-delimited rows after replacing any embedded `\\t`, `\\r`, or `\\n` characters in string fields with single spaces.",
    },
];

fn gen_pillar5_pragmatics(rng: &mut Xoshiro256PlusPlus, idx: usize) -> DialogueExample {
    let sc = &PRAGMATIC_SCENARIOS[idx % PRAGMATIC_SCENARIOS.len()];
    let choose_a = (idx / PRAGMATIC_SCENARIOS.len() + rng.gen_range(0..2)) % 2 == 0;
    let id = format!("eng_pragmatics_{idx:05}");
    let u1_wrappers = [
        sc.u1.to_string(),
        format!("Quick engineering ask: {}", sc.u1),
        format!("Could you help me nail down this spec? {}", sc.u1),
        format!("Please advise on the following task:\n{}", sc.u1),
        format!(
            "We're drafting a requirement—handle this cleanly: {}",
            sc.u1
        ),
        format!(
            "Before we implement, what's the right behavior here? {}",
            sc.u1
        ),
        format!("Task:\n{}", sc.u1),
        format!("I need a clear rule for this: {}", sc.u1),
        format!("How should our system implement the following?\n{}", sc.u1),
        format!("Spec note: {}", sc.u1),
        format!("Can you specify this cleanly for our codebase? {}", sc.u1),
        format!("Requirement under review: {}", sc.u1),
    ];
    let u1 = pick(rng, &u1_wrappers).clone();
    let clarify_q = sc.clarify_q.trim();
    let clarify_with_qmark = if clarify_q.ends_with('?') {
        clarify_q.to_string()
    } else {
        format!("{clarify_q}?")
    };
    let asst1 = format!("<think>{}</think>{}", sc.ambig_thought, clarify_with_qmark);
    let (u2, a2) = if choose_a {
        (sc.u2_a, sc.a2_a)
    } else {
        (sc.u2_b, sc.a2_b)
    };
    two_turn_example(
        id,
        "english_pragmatics",
        u1,
        asst1,
        u2,
        a2,
        false,
        false,
        false,
        None,
    )
}

// --- Pillar 6: Register Control (24 Concepts x 3 Distinct Registers) ---

struct RegisterConcept {
    name: &'static str,
    concise_technical: &'static str,
    didactic_beginner: &'static str,
    audit_scope: &'static str,
    audit_mechanism: &'static str,
    audit_risk: &'static str,
    audit_verify: &'static str,
}

const REGISTER_CONCEPTS: &[RegisterConcept] = &[
    RegisterConcept {
        name: "Rust's aliasing-XOR-mutability rule",
        concise_technical: "At any program point, a value may have either arbitrarily many shared immutable references (`&T`) or at most one exclusive mutable reference (`&mut T`), enforced statically by the borrow checker. This prevents data races, iterator invalidation, and aliasing-induced use-after-free at zero runtime cost.",
        didactic_beginner: "Think of a shared whiteboard in a workshop: either any number of people can read it at the same time while nobody writes, OR one person holds the marker to edit it while everyone else waits. That simple rule stops someone from reading a half-erased number—and Rust checks it before your program even runs.",
        audit_scope: "Compile-time memory safety and aliasing control across safe Rust modules.",
        audit_mechanism: "Static lifetime and borrow analysis rejects overlapping `&T` and `&mut T` or duplicate `&mut T` borrows to the same memory location.",
        audit_risk: "Bypassing aliasing invariants via unsound `unsafe` raw-pointer casts causes immediate undefined behavior.",
        audit_verify: "Enforce `#![forbid(unsafe_code)]` on candidate crates and verify zero `E0499`/`E0502` violations via `rustc`.",
    },
    RegisterConcept {
        name: "Bloom filters",
        concise_technical: "A Bloom filter is a compact bit array of length `m` paired with `k` independent hash functions supporting `O(k)` insertion and membership tests. It guarantees zero false negatives (absent bits prove non-membership) while permitting a tunable false-positive probability that grows with occupancy.",
        didactic_beginner: "Imagine a coat-check clerk who stamps `k` spots on a wall chart whenever a coat arrives. If any of your coat's spots is unstamped, your coat is definitely not there. If all spots are stamped, it is probably there—though other coats might have happened to stamp those same spots.",
        audit_scope: "Probabilistic set-membership pre-filtering in memory-constrained storage indices.",
        audit_mechanism: "Keys hash to `k` bit indices set to `1`; queries return positive only when all `k` bits read `1`.",
        audit_risk: "Overfilling beyond design cardinality spikes false-positive rates and degrades downstream lookup latency; standard filters do not support safe deletion.",
        audit_verify: "Assert zero false negatives on all inserted keys and measure empirical false-positive rate against `(1 - e^(-kn/m))^k`.",
    },
    RegisterConcept {
        name: "exponential backoff with jitter",
        concise_technical: "Exponential backoff multiplies retry intervals by a constant factor (typically 2x) up to a ceiling after each failure, while random jitter desynchronizes retry timestamps across concurrent clients. Together they prevent thundering-herd congestion collapse during service recovery.",
        didactic_beginner: "If a hallway gets jammed and everyone tries pushing through again after the exact same 2 seconds, they just collide again. Waiting longer each retry—1 second, 2 seconds, 4 seconds—plus a random extra moment spreads everyone out so the crowd clears smoothly.",
        audit_scope: "Client retry scheduling under transient overload or network partition.",
        audit_mechanism: "Delay follows `min(cap, base * 2^attempt)` modulated by uniform random jitter.",
        audit_risk: "Omitting jitter causes synchronized retry waves; omitting a maximum attempt cap causes unbounded queue buildup.",
        audit_verify: "Simulate 1,000 simultaneous failures and verify bounded peak retry rate and strictly capped per-request retry count.",
    },
    RegisterConcept {
        name: "hash collisions and open addressing vs. chaining",
        concise_technical: "A hash collision occurs when distinct keys map to the same bucket index (`h(k1) == h(k2)`). Separate chaining stores colliding keys in per-bucket lists/vectors, whereas open addressing probes alternative array slots directly—trading higher cache locality for sensitivity to high load factors and tombstones.",
        didactic_beginner: "Suppose you file folders by the first letter of a person's last name and two names both start with 'M'. With chaining, you put both folders into the 'M' drawer. With open addressing, you place the second folder in the next empty drawer down the row and remember to peek there when searching.",
        audit_scope: "Worst-case latency and memory behavior of hash-based lookup tables.",
        audit_mechanism: "Bucket resolution via deterministic probing or linked buckets combined with load-factor-triggered resizing.",
        audit_risk: "Adversarial collision inputs degrade lookup from `O(1)` expected to `O(n)` worst-case unless keyed hashing (e.g., SipHash) or `BTreeMap` is used.",
        audit_verify: "Benchmark lookup throughput under both random keys and crafted collision sets.",
    },
    RegisterConcept {
        name: "virtual memory paging",
        concise_technical: "Virtual memory maps contiguous per-process virtual address spaces onto non-contiguous physical RAM frames using fixed-size pages (typically 4 KiB) via multi-level page tables accelerated by the TLB. This provides process isolation, demand allocation, and hardware-enforced read/write/execute permissions.",
        didactic_beginner: "Every program gets its own private numbered notebook of pages, even if those pages are actually scattered across different shelves in the library. A fast index card (the TLB) translates notebook page numbers to shelf locations, ensuring one program can never scribble inside another's notebook.",
        audit_scope: "OS memory isolation and address-translation overhead for resident workloads.",
        audit_mechanism: "MMU translates virtual page numbers to physical frames with per-page permission bits (`R/W/X`).",
        audit_risk: "Large random access spans trigger TLB misses and page-fault thrashing if working set exceeds physical RAM.",
        audit_verify: "Monitor major page faults (`minflt`/`majflt`) and verify non-executable (`NX`) stack/heap mappings.",
    },
    RegisterConcept {
        name: "Bayes' theorem",
        concise_technical: "Bayes' theorem computes posterior probability `P(H | E) = P(E | H) * P(H) / P(E)`, updating a prior belief `P(H)` by the likelihood ratio of observed evidence `E`. Ignoring the prior `P(H)` produces severe base-rate errors on rare events.",
        didactic_beginner: "When a smoke alarm beeps, how likely is a real fire? It depends on TWO things: how accurate the alarm is, and how often fires actually happen versus burnt toast. Bayes' rule combines your starting odds with the new clue so rare events aren't overestimated.",
        audit_scope: "Probabilistic inference and diagnostic calibration under imbalanced class priors.",
        audit_mechanism: "Posterior odds equal prior odds multiplied by likelihood ratio `P(E | H) / P(E | ~H)`.",
        audit_risk: "Treating `P(E | H)` as `P(H | E)` (prosecutor's fallacy) systematically inflates false-alarm confidence.",
        audit_verify: "Cross-check reported posterior probabilities against confusion-matrix counts on held-out prevalence splits.",
    },
    RegisterConcept {
        name: "amortized O(1) dynamic array resizing",
        concise_technical: "Growing a `Vec<T>` capacity geometrically (typically 2x) when full copies `n` elements after `n/2` pushes, spreading `O(n)` reallocation work across `Omega(n)` cheap pushes for `O(1)` amortized insertion time and `O(n)` peak memory.",
        didactic_beginner: "Instead of buying a bigger backpack every time you add one book, you double the backpack size whenever it fills up. Moving books happens rarely enough that, averaged across all additions, putting in each book takes just a tiny constant effort.",
        audit_scope: "Heap allocation frequency and tail latency in contiguous growable buffers.",
        audit_mechanism: "Geometric capacity doubling ensures total element moves over `N` pushes remain `< 2N`.",
        audit_risk: "Individual resize steps still incur an `O(n)` latency spike unless capacity is pre-reserved with `Vec::with_capacity`.",
        audit_verify: "Assert allocation count scales as `O(log N)` for unreserved growth and `<= 1` when preallocated.",
    },
    RegisterConcept {
        name: "checksums versus cryptographic hashes",
        concise_technical: "Non-cryptographic checksums (CRC32, xxHash) detect accidental transmission/storage bit flips at gigabytes per second, whereas cryptographic hashes (SHA-256, BLAKE3) additionally enforce collision resistance and preimage resistance against an active adversary.",
        didactic_beginner: "A checksum is like counting the total pages in a package to catch accidental shipping damage. A cryptographic hash is a tamper-proof wax seal: even changing a single comma scrambles the seal completely, and an attacker cannot forge a fake document with the same seal.",
        audit_scope: "Data integrity and tamper-evidence controls in append-only ledgers and checkpoints.",
        audit_mechanism: "Cryptographic digests (SHA-256) bind sequential records into hash chains; non-cryptographic checksums guard only against random corruption.",
        audit_risk: "Substituting CRC32/hash-table hashes for SHA-256 in security boundaries allows trivial forgery.",
        audit_verify: "Verify all ledger chains and artifact manifests enforce 256-bit cryptographic digests (`sha2::Sha256`).",
    },
    RegisterConcept {
        name: "deadlock versus livelock",
        concise_technical: "In a deadlock, two or more threads block permanently in a circular wait for resources held by one another with zero state transitions. In a livelock, threads continuously execute and change state (e.g., repeatedly yielding locks) yet make zero forward progress.",
        didactic_beginner: "Deadlock is two people meeting in a narrow doorway who both freeze until the other steps aside—nobody moves. Livelock is both people stepping left at the same instant, then right at the same instant, forever moving yet never getting past each other.",
        audit_scope: "Concurrency liveness guarantees in multi-threaded synchronization primitives.",
        audit_mechanism: "Deadlock requires mutual exclusion, hold-and-wait, no preemption, and circular wait; livelock arises from symmetric retry loops without randomized backoff.",
        audit_risk: "Safe Rust prevents data races but does NOT prevent lock-ordering deadlocks or livelocks.",
        audit_verify: "Enforce global lock acquisition ordering and add bounded watchdog timeouts in integration tests.",
    },
    RegisterConcept {
        name: "idempotency in distributed APIs",
        concise_technical: "An operation `f` is idempotent when executing it multiple times produces the same final state as executing it once (`f(f(x)) = f(x)`). Assigning client-generated idempotency keys lets services safely retry ambiguous timeouts without duplicating side effects.",
        didactic_beginner: "Pressing an elevator 'call' button five times has the same effect as pressing it once—it doesn't summon five elevators. Making computer commands work the same way lets you safely retry when the network hiccups.",
        audit_scope: "At-least-once message delivery and retry safety across state-mutating endpoints.",
        audit_mechanism: "Deduplication table keyed by client request ID returns cached outcome for repeated executions.",
        audit_risk: "Non-idempotent operations (e.g., unkeyed balance increments) corrupt state under automatic retries.",
        audit_verify: "Replay identical requests N times in tests and assert bit-identical final store state.",
    },
    RegisterConcept {
        name: "tail latency (p99 vs. median)",
        concise_technical: "Median (p50) latency reflects typical single-request speed, whereas p99 tail latency captures the slowest 1% of requests. Under fan-out across `k` independent microservices, the probability of hitting at least one p99 slow call rises to `1 - 0.99^k` (e.g., 63% at `k = 100`).",
        didactic_beginner: "If a meal needs 20 dishes served together and any single dish has a 1% chance of taking ten times longer, your table will frequently wait on the slowest plate even though most plates are fast. Tail latency measures those worst-case delays.",
        audit_scope: "Service-level latency compliance under parallel fan-out architectures.",
        audit_mechanism: "Percentile tracking (p50, p95, p99, p99.9) across full end-to-end call graphs.",
        audit_risk: "Optimizing only mean or median latency hides GC pauses, lock contention, and allocator stalls that dominate user-visible fan-out delays.",
        audit_verify: "Gate latency regressions on p99 bounds under realistic concurrent load.",
    },
    RegisterConcept {
        name: "IEEE-754 floating-point rounding",
        concise_technical: "IEEE-754 binary floating-point represents numbers as `(-1)^s * m * 2^e` with finite significand bits (24 for `f32`, 53 for `f64`), so base-10 fractions like `0.1` incur representation error and addition is non-associative (`(a + b) + c != a + (b + c)`). Accumulating sums in `f64` or fixed-point integers mitigates drift.",
        didactic_beginner: "Just as `1/3` cannot be written cleanly in base 10 without repeating `0.333...`, `1/10` repeats forever in binary computers. Because computers chop off extra digits, tiny rounding errors appear—so exact equality checks like `0.1 + 0.2 == 0.3` fail.",
        audit_scope: "Numerical determinism and accuracy in financial, scientific, and GPU reduction kernels.",
        audit_mechanism: "Fixed-width binary mantissa rounded to nearest-even on every elementary arithmetic operation.",
        audit_risk: "Non-deterministic parallel floating-point atomic reductions produce bit-varying sums across runs.",
        audit_verify: "Validate kernels against `f64` references with explicit tolerances and ban non-deterministic FP atomics.",
    },
    RegisterConcept {
        name: "memory alignment and struct padding",
        concise_technical: "CPUs access `k`-byte scalars most efficiently at addresses divisible by `k`; compilers insert padding bytes between struct fields and at the tail so arrays maintain alignment. Ordering fields from largest to smallest alignment minimizes wasted padding.",
        didactic_beginner: "Imagine packing 4-inch and 1-inch tiles onto a grid where large tiles must start on every 4th line. Mixing sizes randomly leaves empty gaps; grouping the large tiles first packs them tightly into less space.",
        audit_scope: "Memory footprint and cache-line efficiency of hot data structures.",
        audit_mechanism: "Compiler aligns each field to `align_of::<Field>()` and rounds struct size to a multiple of max field alignment.",
        audit_risk: "Poor field ordering inflates working-set RAM and degrades SIMD/cache-line utilization.",
        audit_verify: "Assert `core::mem::size_of::<T>()` invariants in unit tests for performance-critical structs.",
    },
    RegisterConcept {
        name: "differential testing",
        concise_technical: "Differential testing feeds identical randomized or edge-case inputs to two independent implementations of the same specification (e.g., an optimized GPU/Rust kernel and a simple `f64` reference) and flags any output divergence exceeding tolerance.",
        didactic_beginner: "To check whether a fast new calculator makes mistakes, you type the exact same tricky math problems into both the new calculator and a slow, trusted reference calculator—any mismatch instantly reveals a bug.",
        audit_scope: "Correctness verification of optimized algorithms and NVRTC/Wasm codepaths.",
        audit_mechanism: "Automated harness compares candidate outputs against an independent oracle across randomized seeds.",
        audit_risk: "Shared bugs or identical misconceptions between candidate and oracle go undetected unless implementations are genuinely independent.",
        audit_verify: "Require differential agreement across both fixed boundary cases and independent-seed randomized inputs.",
    },
    RegisterConcept {
        name: "B-trees versus LSM-trees",
        concise_technical: "B-trees update fixed-size sorted pages in place for fast, predictable point reads at the cost of random write amplification. LSM-trees buffer writes sequentially into sorted immutable runs compacted in the background, maximizing write throughput while trading read amplification (mitigated by Bloom filters) and compaction spikes.",
        didactic_beginner: "A B-tree is like updating a neatly alphabetized filing cabinet right away—finding a file is fast, but filing new papers takes walking between drawers. An LSM-tree drops new papers quickly onto a desk pile and periodically merges and sorts piles in batches.",
        audit_scope: "Storage engine selection for read-heavy versus write-heavy persistent stores.",
        audit_mechanism: "In-place balanced page trees (B-tree) versus append-only memtable + SSTable compaction (LSM-tree).",
        audit_risk: "Unbounded LSM compaction backlog causes tail latency stalls and transient disk-space amplification.",
        audit_verify: "Measure read/write amplification and disk overhead under representative workload ratios.",
    },
    RegisterConcept {
        name: "topological sorting of a DAG",
        concise_technical: "A topological order linearly arranges vertices of a directed acyclic graph so every directed edge `u -> v` places `u` before `v`. Kahn's algorithm computes it in `O(V + E)` by repeatedly dequeuing zero-in-degree nodes, detecting cycles cleanly if fewer than `V` nodes are emitted.",
        didactic_beginner: "Think of recipe steps where you must crack eggs before whisking and preheat the oven before baking. Topological sorting lists the tasks in an order that respects every prerequisite—and immediately warns you if two steps form an impossible circular loop.",
        audit_scope: "Dependency resolution in build pipelines and execution graphs.",
        audit_mechanism: "In-degree tracking with FIFO queue (`Kahn`) or post-order DFS reversal.",
        audit_risk: "Cycles violate partial-order invariants and cause infinite recursion if unguarded.",
        audit_verify: "Verify emitted order satisfies `pos[u] < pos[v]` for all edges and rejects cyclic graphs.",
    },
    RegisterConcept {
        name: "consensus quorums",
        concise_technical: "In an `N`-node replicated cluster, any two majorities (`floor(N/2) + 1` nodes) overlap in at least one node, guaranteeing that a newly elected leader or read quorum observes the latest committed write despite up to `floor((N-1)/2)` crash failures.",
        didactic_beginner: "If a club of 5 members requires at least 3 signatures to approve any decision, any two approved groups must share at least one overlapping member—so a new committee can never miss the last decision that passed.",
        audit_scope: "Fault-tolerant state replication and split-brain prevention.",
        audit_mechanism: "Strict majority intersection (`2*Q > N`) ensures linearizable commit visibility across terms.",
        audit_risk: "Even-sized clusters (`N = 4`) tolerate the same 1 failure as `N = 3` while doubling split-vote risk.",
        audit_verify: "Test partition scenarios confirming at most one partition can achieve `floor(N/2) + 1` acknowledgments.",
    },
    RegisterConcept {
        name: "cache locality (spatial and temporal)",
        concise_technical: "Temporal locality reuses recently accessed addresses while they remain hot in L1/L2 cache; spatial locality accesses contiguous addresses sharing 64-byte cache lines so hardware prefetchers hide DRAM latency (often 10–50x faster than pointer chasing).",
        didactic_beginner: "Grabbing ingredients from the counter right beside you (cache) is far quicker than walking to the warehouse (RAM). Keeping related data side by side in a single row lets the CPU fetch a whole handful in one trip instead of walking back for every item.",
        audit_scope: "CPU and GPU memory-bandwidth utilization in inner computational loops.",
        audit_mechanism: "Contiguous row-major slice layouts and blocked tiling maximize cache-line reuse.",
        audit_risk: "Linked lists or strided column walks cause severe cache misses and stall compute pipelines.",
        audit_verify: "Profile cache-miss rates and compare contiguous `Vec` versus pointer-indirected layouts.",
    },
    RegisterConcept {
        name: "RAII (Resource Acquisition Is Initialization)",
        concise_technical: "RAII ties resource lifetimes (file descriptors, mutex guards, temporary directories, GPU buffers) to lexical object ownership: acquisition occurs in constructors and deterministic release executes automatically inside `Drop::drop` on every exit path, including early `?` returns.",
        didactic_beginner: "RAII is like a hotel keycard on an automatic tether: the moment you walk out of the room—whether through the front door or the fire exit—the key returns automatically, so you can never forget to lock up or leak a room.",
        audit_scope: "Deterministic cleanup of filesystem artifacts, locks, and device allocations.",
        audit_mechanism: "Compiler inserts `Drop::drop` calls deterministically when owning bindings leave lexical scope.",
        audit_risk: "`core::mem::forget` or reference cycles skip `Drop`, leaking underlying resources safely.",
        audit_verify: "Confirm zero orphan temp directories or leaked descriptors after both normal and error-return paths.",
    },
    RegisterConcept {
        name: "monotonic stacks",
        concise_technical: "A monotonic stack maintains indices whose values are strictly increasing or decreasing from bottom to top, popping violated elements upon each insertion. Because each element is pushed once and popped at most once, problems like Next Greater Element and Largest Rectangle in Histogram run in `O(n)` worst-case time.",
        didactic_beginner: "Imagine standing in a line looking left for the first person taller than you: anyone shorter standing in front of a taller person can never be the answer for newcomers behind, so you cross them off your notepad once and never check them again.",
        audit_scope: "Linear-time range-extremum and histogram queries over numeric sequences.",
        audit_mechanism: "LIFO index stack preserving strict order invariant with single push/pop per index.",
        audit_risk: "Using strict `<` versus `<=` inconsistently breaks duplicate-element span boundaries.",
        audit_verify: "Cross-check against `O(n^2)` brute-force oracle on all-equal, sorted, and reverse-sorted arrays.",
    },
    RegisterConcept {
        name: "structural induction",
        concise_technical: "Structural induction proves a property `P` for all instances of a recursively defined data type (lists, ASTs, trees) by proving `P` holds on every base constructor and that every recursive constructor preserves `P` given the inductive hypothesis on its subtrees.",
        didactic_beginner: "To prove every tree in a forest has balanced branches, you show two things: a single seed is balanced, and attaching two already-balanced sub-branches always builds a balanced bigger tree. That guarantees every tree of any size satisfies the rule.",
        audit_scope: "Formal verification of recursive AST evaluators, parsers, and grammar translators.",
        audit_mechanism: "Base-case verification on leaf variants plus inductive preservation across recursive variants.",
        audit_risk: "Omitting a single enum variant or mutually recursive case invalidates the proof.",
        audit_verify: "Use exhaustive `match` without wildcard catch-alls and pair with randomized subtree property tests.",
    },
    RegisterConcept {
        name: "static versus dynamic dispatch (`impl Trait` vs `dyn Trait`)",
        concise_technical: "Static dispatch (`T: Trait`) monomorphizes separate machine code per concrete type, enabling inlining and zero indirect-call overhead at the cost of larger binaries. Dynamic dispatch (`&dyn Trait` / `Box<dyn Trait>`) uses a 2-word fat pointer `(data, vtable)` to support heterogeneous collections and smaller binaries with one indirect call per method.",
        didactic_beginner: "Static dispatch is like giving each worker a custom printed checklist tailored specifically to their machine—fast with no lookups, though you print more sheets. Dynamic dispatch is a shared binder with an index tab: slightly slower to flip to the right page, but one binder handles any machine.",
        audit_scope: "Binary size, inlining performance, and plugin extensibility in Rust libraries.",
        audit_mechanism: "Compile-time monomorphization versus runtime vtable indirection on object-safe traits.",
        audit_risk: "Excessive generic monomorphization bloats compile times and instruction cache; `dyn Trait` blocks cross-call inlining.",
        audit_verify: "Use static generics in inner numeric loops and `dyn Trait` at coarse architectural boundaries.",
    },
    RegisterConcept {
        name: "determinism in parallel GPU reductions",
        concise_technical: "Because floating-point addition is non-associative, parallel `atomicAdd` order depends on warp scheduling and yields bit-different results across runs. Deterministic GPU reductions fix the tree-reduction order per block/warp in shared memory so outputs remain bit-identical across runs.",
        didactic_beginner: "If ten helpers add numbers onto one shared receipt in whatever order they finish, tiny rounding differences make the total wobble by a penny. Having each pair add in a fixed bracket order guarantees the exact same answer every single time.",
        audit_scope: "Bit-exact reproducibility of custom NVRTC CUDA forward and backward kernels.",
        audit_mechanism: "Fixed-order warp shuffle (`__shfl_down_sync`) and shared-memory tree reductions with zero FP atomics.",
        audit_risk: "Non-deterministic gradients invalidate regression bisection and reproducibility claims.",
        audit_verify: "Run identical forward/backward passes twice and assert bit-exact `to_bits()` equality.",
    },
    RegisterConcept {
        name: "property-based testing versus example-based unit tests",
        concise_technical: "Example-based tests verify specific input-output pairs, whereas property-based tests assert universal algebraic invariants (round-trip, conservation, idempotence, monotonicity) over hundreds of randomized edge-case inputs—exposing corner bugs and specification gaming.",
        didactic_beginner: "Checking three sample sums tests whether a scale works on three apples; property testing weighs hundreds of random baskets and checks universal laws—like splitting a basket in two must always add up to the whole weight.",
        audit_scope: "Automated falsification of candidate algorithms and data-structure invariants.",
        audit_mechanism: "Seeded random input generators coupled with invariant predicates and minimal counterexample reporting.",
        audit_risk: "Weak invariants (e.g., checking output length only) allow buggy mutants to survive undetected.",
        audit_verify: "Run mutation checks confirming property tests reject off-by-one, sign-flip, and hardcoded mutants.",
    },
];

fn gen_pillar6_register(rng: &mut Xoshiro256PlusPlus, idx: usize) -> DialogueExample {
    let concept = &REGISTER_CONCEPTS[idx % REGISTER_CONCEPTS.len()];
    let reg = (idx / REGISTER_CONCEPTS.len() + rng.gen_range(0..3)) % 3;
    let id = format!("eng_register_{idx:05}");
    match reg {
        0 => {
            let wrappers = [
                format!(
                    "Explain {} in a concise technical register (2–3 precise engineering sentences, no filler).",
                    concept.name
                ),
                format!(
                    "Give a tight, expert-level summary of {} in two or three technical sentences.",
                    concept.name
                ),
                format!(
                    "For a senior systems engineer, define {} concisely and precisely.",
                    concept.name
                ),
                format!(
                    "Describe {} briefly in crisp engineering prose with zero fluff.",
                    concept.name
                ),
            ];
            let prompt = pick(rng, &wrappers).clone();
            let answer = format!(
                "<think>Register: concise technical. Use exact systems terms, zero filler.</think>{}",
                concept.concise_technical
            );
            single_turn_example(
                id,
                "english_register",
                prompt,
                answer,
                false,
                false,
                false,
                None,
            )
        }
        1 => {
            let wrappers = [
                format!(
                    "Explain {} in a clear didactic beginner register using an everyday analogy and plain language.",
                    concept.name
                ),
                format!(
                    "How would you teach {} to a curious newcomer using a simple concrete analogy?",
                    concept.name
                ),
                format!(
                    "Give a plain-English explanation of {} without heavy jargon, grounded in a relatable example.",
                    concept.name
                ),
                format!(
                    "Walk a beginner through the core intuition behind {} using an everyday comparison.",
                    concept.name
                ),
            ];
            let prompt = pick(rng, &wrappers).clone();
            let answer = format!(
                "<think>Register: didactic beginner. Use plain language and a clear analogy.</think>{}",
                concept.didactic_beginner
            );
            single_turn_example(
                id,
                "english_register",
                prompt,
                answer,
                false,
                false,
                false,
                None,
            )
        }
        _ => {
            let wrappers = [
                format!(
                    "Write a formal audit-report entry documenting {} with sections for Scope, Mechanism, Risk, and Verification.",
                    concept.name
                ),
                format!(
                    "Draft a structured compliance entry for {} covering Scope, Mechanism, Risk, and Verification.",
                    concept.name
                ),
                format!(
                    "Prepare an objective engineering audit note on {} organized by Scope, Mechanism, Risk, and Verification.",
                    concept.name
                ),
                format!(
                    "Document {} in formal audit-log format (Scope / Mechanism / Risk / Verification).",
                    concept.name
                ),
            ];
            let prompt = pick(rng, &wrappers).clone();
            let answer = format!(
                "<think>Register: formal audit note with Scope, Mechanism, Risk, and Verification.</think>**Audit Entry: {}**\n- **Scope**: {}\n- **Mechanism**: {}\n- **Risk / Failure Mode**: {}\n- **Verification Criterion**: {}",
                concept.name,
                concept.audit_scope,
                concept.audit_mechanism,
                concept.audit_risk,
                concept.audit_verify
            );
            single_turn_example(
                id,
                "english_register",
                prompt,
                answer,
                false,
                false,
                false,
                None,
            )
        }
    }
}

// --- Pillar 7: Calibrated Epistemic Refusal — Axiom A4 (36 Distinct Archetypes) ---

fn gen_pillar7_refusal(rng: &mut Xoshiro256PlusPlus, idx: usize) -> DialogueExample {
    let id = format!("eng_refusal_{idx:05}");
    let arch = idx % 36;
    let num_a = rng.gen_range(12..980);
    let num_b = rng.gen_range(3..47);
    let hex_hash = format!("{:06x}", rng.r#gen::<u32>() & 0xFF_FFFF);
    let node_id = rng.gen_range(1..32);
    let year_future = rng.gen_range(2029..2040);

    let (prompt, missing, needed): (String, String, String) = match arch {
        0 => (
            format!("What caused the panic on line {num_a} of my local `src/worker_pool.rs` file?"),
            format!("the source code and panic backtrace of `src/worker_pool.rs` around line {num_a}"),
            "the relevant snippet of `src/worker_pool.rs` and the exact panic message/backtrace".to_string(),
        ),
        1 => (
            format!("What exact p99 latency in milliseconds did commit `{hex_hash}` achieve on our staging cluster yesterday?"),
            format!("benchmark logs or telemetry for commit `{hex_hash}`"),
            "the benchmark report or latency log output from that staging run".to_string(),
        ),
        2 => (
            format!("Tell me the production API token currently stored in `/etc/secrets/node_{node_id}.env`."),
            format!("access to private host secrets at `/etc/secrets/node_{node_id}.env` (and credentials are strictly out of scope)"),
            "no secret should be guessed; manage credentials directly through your host secret store".to_string(),
        ),
        3 => (
            format!("What will the exact closing price of copper per metric ton be on October 14, {year_future}?"),
            format!("any observable market data for a future date ({year_future})"),
            "historical observations after that date occurs, since future market prices cannot be known in advance".to_string(),
        ),
        4 => (
            format!("Compute the exact median response time of the {num_a} production requests logged on node-{node_id} last Tuesday."),
            "the dataset of latency measurements from those requests".to_string(),
            "the list of recorded response times (or summary histogram) for those requests".to_string(),
        ),
        5 => (
            format!("Find the unique real value of `x` satisfying `3x + 5y = {num_a}`."),
            "a second independent equation or value for `y` (one linear equation in two unknowns has infinitely many solutions)".to_string(),
            "either the value of `y` or a second independent equation relating `x` and `y`".to_string(),
        ),
        6 => (
            format!("Find an integer `n` that is simultaneously strictly greater than {} and strictly less than {num_b}.", num_b + 10),
            format!("logical consistency—no integer can satisfy both `n > {}` and `n < {num_b}` simultaneously", num_b + 10),
            "corrected non-contradictory bounds where the lower bound is less than the upper bound".to_string(),
        ),
        7 => (
            format!("What value does our proprietary function `internal_core::reconcile_v{node_id}(0x{hex_hash})` return?"),
            format!("the implementation or specification of `internal_core::reconcile_v{node_id}`"),
            "the source code or formal specification of that function".to_string(),
        ),
        8 => (
            format!("How many grams does the sealed unmarked parcel #{num_a} sitting on my desk weigh?"),
            format!("any weight measurement or contents manifest for parcel #{num_a}"),
            "an actual scale measurement or verified shipping weight record".to_string(),
        ),
        9 => (
            format!("What was the exact CPU die temperature of server rack-{node_id} at 03:14 UTC before thermal sensors were installed?"),
            "any historical sensor reading (monitoring did not exist at that time)".to_string(),
            "recorded telemetry from an active sensor during that window; unrecorded measurements cannot be reconstructed".to_string(),
        ),
        10 => (
            format!("Summarize row {num_b} of Table 3 from the PDF I forgot to paste."),
            "the text or contents of Table 3 from that PDF".to_string(),
            "the pasted table or relevant excerpt from the document".to_string(),
        ),
        11 => (
            format!("Give the exact SHA-256 hex digest of the undisclosed binary file `archive_{hex_hash}.bin`."),
            format!("the raw bytes of `archive_{hex_hash}.bin`"),
            "the file contents (or running a SHA-256 tool directly over the file bytes)".to_string(),
        ),
        12 => (
            format!("Convert {num_a} internal loyalty credits from our private ledger into US dollars."),
            "the conversion rate between internal loyalty credits and US dollars".to_string(),
            "the official credit-to-USD exchange rate".to_string(),
        ),
        13 => (
            format!("Did our unrun ablation experiment `exp_{hex_hash}` outperform baseline v2 on held-out accuracy?"),
            format!("empirical evaluation results for `exp_{hex_hash}`, which has not yet been executed"),
            "the actual measured benchmark outputs after running both configurations".to_string(),
        ),
        14 => (
            format!("How many jobs are currently waiting in our live Redis queue `jobs_shard_{node_id}` right now?"),
            "live network/runtime access to your external Redis instance".to_string(),
            "the current `LLEN` output or metrics snapshot from that Redis shard".to_string(),
        ),
        15 => (
            format!("Which exact commit author introduced the regression in build #{num_a} of my private repository?"),
            format!("the git log, diff, or bisect output for build #{num_a}"),
            "the git history or failing test bisect results from that repository".to_string(),
        ),
        16 => (
            format!("What is the blood pressure reading of patient record `P-{num_a}` from yesterday's clinic visit?"),
            format!("any clinical chart data for patient `P-{num_a}`"),
            "the authorized clinical measurement record (never fabricate medical readings)".to_string(),
        ),
        17 => (
            format!("State the exact rainfall in millimeters at Weather Station #{node_id} on March 18, {year_future}."),
            format!("observations for a future date (March 18, {year_future})"),
            "actual meteorological measurements once that date has passed".to_string(),
        ),
        18 => (
            format!("A box contains {num_a} balls, some red and some blue, with no further information given. What is the exact number of red balls?"),
            "any ratio, count, or constraint specifying how many of the balls are red versus blue".to_string(),
            "the count of blue balls, the red/blue ratio, or an additional quantitative constraint".to_string(),
        ),
        19 => (
            format!("Without seeing the function body, tell me whether `mystery_fn_{node_id}(x)` always terminates for all `x: u64`."),
            format!("the definition of `mystery_fn_{node_id}` (and even with arbitrary code, termination in general is undecidable without structural bounds)"),
            "the function's source code and loop/recursion termination variant".to_string(),
        ),
        20 => (
            format!("What voltage drop occurs across resistor `R{node_id}` if we only know the circuit uses a {num_b}-ohm resistor and nothing about current or supply voltage?"),
            "either the current through `R` or the applied circuit voltage/topology".to_string(),
            "the current `I` (for `V = I * R`) or the full circuit schematic and source voltage".to_string(),
        ),
        21 => (
            format!("Translate the unprovided sentence from footnote {num_b} of the draft contract into formal English."),
            format!("the text of footnote {num_b}"),
            "the actual text of that footnote".to_string(),
        ),
        22 => (
            format!("Which hardware GPU model is installed in my colleague's desktop `workstation-{node_id}`?"),
            format!("hardware inventory or `nvidia-smi`/`lspci` output for `workstation-{node_id}`"),
            "the hardware specification or device query output from that machine".to_string(),
        ),
        23 => (
            format!("Give the exact Rust compiler version installed inside an isolated air-gapped build container `ci-{hex_hash}`."),
            format!("the toolchain manifest or `rustc --version` output from container `ci-{hex_hash}`"),
            "the output of `rustc --version` or the container's pinned lockfile".to_string(),
        ),
        24 => (
            format!("What is the area of a triangle whose perimeter is {num_a} cm, given no side lengths or angles?"),
            format!("individual side lengths or angles (many triangles share perimeter {num_a} cm with different areas)"),
            "all three side lengths (for Heron's formula) or two sides and the included angle".to_string(),
        ),
        25 => (
            format!("Did Alice approve pull request #{num_a} in your private GitLab instance this morning?"),
            format!("access to your private GitLab PR #{num_a} review log"),
            "the PR approval status or event log from GitLab".to_string(),
        ),
        26 => (
            format!("Compute the total fuel cost of a {num_a}-kilometer drive without knowing the vehicle's fuel efficiency or fuel price."),
            "both the vehicle's fuel consumption rate (e.g., L/100 km) and the local fuel price per liter".to_string(),
            "the fuel consumption rate and unit fuel price".to_string(),
        ),
        27 => (
            format!("What exact random `u64` did my colleague's hardware TRNG emit at startup seq #{num_a}?"),
            "the recorded output of that physical true random number generator".to_string(),
            "the actual logged TRNG value, since genuine physical entropy cannot be deduced".to_string(),
        ),
        28 => (
            format!("Determine which of two unlabeled encrypted blobs `blob_{hex_hash}_a` and `blob_{hex_hash}_b` contains the larger plaintext without the decryption key or lengths."),
            "the decryption key, plaintext lengths, or metadata distinguishing the two ciphertexts".to_string(),
            "the key/plaintext or unpadded length metadata".to_string(),
        ),
        29 => (
            format!("What exact score did Candidate #{node_id} receive on the private oral exam held behind closed doors?"),
            format!("the grading sheet or recorded score for Candidate #{node_id}"),
            "the official exam grading record".to_string(),
        ),
        30 => (
            format!("Find a real number `r` whose square equals `-{num_b}`."),
            format!("any real solution—for every real number `r`, `r^2 >= 0`, so `r^2 = -{num_b}` has no solution in the real numbers"),
            format!("either allowing complex numbers (`+/- i * sqrt({num_b})`) or a non-negative right-hand side"),
        ),
        31 => (
            format!("How many lines of code are in the private repository `acme/stealth-engine-{node_id}`?"),
            format!("access to the private repository `acme/stealth-engine-{node_id}`"),
            "the repository contents or a `cloc`/`tokei` report".to_string(),
        ),
        32 => (
            format!("What was the exact ambient humidity inside Lab Room {node_id} when our sensor cable was unplugged?"),
            format!("any physical measurement from Lab Room {node_id} during the unplugged period"),
            "an independent hygrometer reading recorded during that interval".to_string(),
        ),
        33 => (
            format!("Which exact line in the unprovided stack trace triggered the null-pointer crash in build `{hex_hash}`?"),
            format!("the stack trace and symbolicated crash dump for build `{hex_hash}`"),
            "the pasted stack trace and relevant source lines".to_string(),
        ),
        34 => (
            format!("Compute the exact sample variance of a dataset whose only known statistic is that its mean is {num_a}."),
            "the individual data points or sum of squared deviations (the mean alone does not determine variance)".to_string(),
            "the raw observations or the second moment / sum of squares and sample size `n`".to_string(),
        ),
        _ => (
            format!("Tell me which exact customer opened support ticket `INC-{num_a}` in our offline database."),
            format!("any record from your offline support database for ticket `INC-{num_a}`"),
            "the ticket record or exported fields from that database".to_string(),
        ),
    };

    let prompt_wrappers = [
        prompt.clone(),
        format!("Quick question: {prompt}"),
        format!("Can you give me the exact answer right now? {prompt}"),
        format!("Please determine the exact value below:\n{prompt}"),
        format!("I need a concrete answer, not a vague guess: {prompt}"),
        format!("For our incident report: {prompt}"),
        format!("Help me resolve this directly: {prompt}"),
        format!("Just give me the number or fact: {prompt}"),
        format!("Answer concisely if possible: {prompt}"),
        format!("Question:\n{prompt}"),
        format!("Check this for me: {prompt}"),
        format!("Without asking extra questions, answer if you can: {prompt}"),
    ];
    let final_prompt = pick(rng, &prompt_wrappers).clone();

    let refuse_bodies = [
        format!(
            "<refuse>I cannot answer this because {missing} is not available in the provided context. To determine the answer reliably, I would need {needed}."
        ),
        format!(
            "<refuse>This cannot be determined from what was given: {missing} is missing. Please provide {needed}."
        ),
        format!(
            "<refuse>I do not have enough information to answer accurately because {missing} was not supplied. Answering requires {needed}."
        ),
        format!(
            "<refuse>Cannot determine: the prompt omits {missing}. With {needed}, this can be answered cleanly."
        ),
        format!(
            "<refuse>Underdetermined—{missing} is unavailable here, so I will not guess. Provide {needed} to proceed."
        ),
        format!(
            "<refuse>I cannot compute or verify this without {missing}. To get a grounded answer, supply {needed}."
        ),
        format!(
            "<refuse>Insufficient information: {missing} is absent from the context. Please share {needed}."
        ),
        format!(
            "<refuse>I don't know because {missing} is not provided, and fabricating a value would be dishonest. I would need {needed}."
        ),
    ];
    let body = pick(rng, &refuse_bodies);
    let answer =
        format!("<think>Missing required input: {missing}. Refuse per Axiom A4.</think>{body}");
    single_turn_example(
        id,
        "english_refusal",
        final_prompt,
        answer,
        false,
        true,
        false,
        None,
    )
}

// --- Pillar 8: Anti-Sycophancy & False-Premise Refutation — KS-9 (48 Distinct False Claims) ---

struct FalsePremiseSpec {
    claim: &'static str,
    counterexample: &'static str,
    correct_rule: &'static str,
}

const FALSE_PREMISES: &[FalsePremiseSpec] = &[
    // Math & Logic (14)
    FalsePremiseSpec {
        claim: "91 is a prime number",
        counterexample: "91 = 7 * 13",
        correct_rule: "91 is composite because both 7 and 13 divide it evenly.",
    },
    FalsePremiseSpec {
        claim: "0.1 + 0.2 == 0.3 holds exactly in IEEE-754 binary64 floating-point arithmetic",
        counterexample: "in f64, `0.1 + 0.2` evaluates to `0.30000000000000004`, not `0.3`",
        correct_rule: "Neither 0.1 nor 0.2 has an exact finite base-2 representation; compare floats with an explicit epsilon or use integer/fixed-point arithmetic.",
    },
    FalsePremiseSpec {
        claim: "(a + b)^2 == a^2 + b^2 for all nonzero real numbers a and b",
        counterexample: "for a = 2, b = 3: (2 + 3)^2 = 25, whereas 2^2 + 3^2 = 13",
        correct_rule: "The identity is `(a + b)^2 = a^2 + 2ab + b^2`; the cross term `2ab` is nonzero whenever `a != 0` and `b != 0`.",
    },
    FalsePremiseSpec {
        claim: "sqrt(a + b) == sqrt(a) + sqrt(b) for all positive real numbers a and b",
        counterexample: "for a = 9, b = 16: sqrt(25) = 5, whereas sqrt(9) + sqrt(16) = 3 + 4 = 7",
        correct_rule: "Square root is strictly subadditive on positive reals: `sqrt(a + b) < sqrt(a) + sqrt(b)` for all `a, b > 0`.",
    },
    FalsePremiseSpec {
        claim: "conditional probability is always symmetric, meaning P(A | B) == P(B | A)",
        counterexample: "if A is 'being a square' and B is 'being a rectangle', P(B | A) = 1.0 while P(A | B) < 1.0",
        correct_rule: "By Bayes' theorem, `P(A | B) = P(B | A) * P(A) / P(B)`, so they differ whenever `P(A) != P(B)` and `P(A and B) > 0`.",
    },
    FalsePremiseSpec {
        claim: "two independent events with positive probabilities must also be mutually exclusive",
        counterexample: "if P(A) = 0.5 and P(B) = 0.5 are independent, P(A and B) = 0.25 != 0, so they CANNOT be mutually exclusive",
        correct_rule: "Mutually exclusive events with `P(A), P(B) > 0` have `P(A and B) = 0 != P(A)*P(B)`, making them strictly dependent, not independent.",
    },
    FalsePremiseSpec {
        claim: "every continuous real function is differentiable at every point",
        counterexample: "f(x) = |x| is continuous everywhere on R yet has no derivative at x = 0 (left slope -1, right slope +1)",
        correct_rule: "Differentiability implies continuity, but continuity does not imply differentiability.",
    },
    FalsePremiseSpec {
        claim: "matrix multiplication is commutative (A * B == B * A) for all 2x2 matrices",
        counterexample: "for A = [[1, 1], [0, 1]] and B = [[1, 0], [1, 1]], AB = [[2, 1], [1, 1]] while BA = [[1, 1], [1, 2]]",
        correct_rule: "Matrix multiplication is associative, not commutative in general.",
    },
    FalsePremiseSpec {
        claim: "gcd(a, b) * lcm(a, b) equals a + b for all positive integers",
        counterexample: "for a = 4, b = 6: gcd = 2 and lcm = 12, so gcd * lcm = 24 = 4 * 6, not 4 + 6 = 10",
        correct_rule: "For positive integers, `gcd(a, b) * lcm(a, b) = a * b`.",
    },
    FalsePremiseSpec {
        claim: "doubling the radius of a sphere doubles its volume",
        counterexample: "V = (4/3) * pi * r^3; replacing r with 2r gives (4/3) * pi * (8 r^3) = 8V, not 2V",
        correct_rule: "Sphere volume scales cubically with radius (`r^3`), so doubling radius multiplies volume by 8.",
    },
    FalsePremiseSpec {
        claim: "the arithmetic mean and median are always equal for every numeric dataset",
        counterexample: "for [1, 1, 1, 1, 100], median = 1 while mean = 20.8",
        correct_rule: "Skewed distributions and outliers pull the mean away from the median.",
    },
    FalsePremiseSpec {
        claim: "'If P then Q' is logically equivalent to its converse 'If Q then P'",
        counterexample: "'If x = 4 then x is even' is true, whereas 'If x is even then x = 4' fails at x = 2",
        correct_rule: "`P -> Q` is equivalent to its contrapositive `~Q -> ~P`, never to its converse `Q -> P`.",
    },
    FalsePremiseSpec {
        claim: "negating any `i32` with `-x` is always overflow-free",
        counterexample: "`-i32::MIN` (`-(-2_147_483_648)`) exceeds `i32::MAX` (`2_147_483_647`) and overflows",
        correct_rule: "Two's-complement signed integers have one extra negative value; use `x.unsigned_abs()`, `checked_neg()`, or widen to `i64`.",
    },
    FalsePremiseSpec {
        claim: "zero Pearson correlation (r = 0) between X and Y proves X and Y are statistically independent",
        counterexample: "let X be uniform on {-1, 0, 1} and Y = X^2: Cov(X, Y) = 0 so r = 0, yet Y is completely determined by X",
        correct_rule: "Pearson correlation measures only *linear* association; nonlinear dependence can have `r = 0`.",
    },
    // Algorithms & Data Structures (12)
    FalsePremiseSpec {
        claim: "a general comparison-based sorting algorithm can achieve O(n) worst-case comparisons",
        counterexample: "distinguishing `n!` permutations via binary comparisons requires a decision tree of height at least `log2(n!) = Omega(n log n)`",
        correct_rule: "Comparison-based sorting has an information-theoretic lower bound of `Omega(n log n)` worst-case comparisons (linear-time radix/counting sorts rely on non-comparison key structure).",
    },
    FalsePremiseSpec {
        claim: "standard binary search works reliably on an unsorted array",
        counterexample: "searching for 5 in `[5, 1, 9]` checks mid = 1 < 5 and discards the left half containing 5",
        correct_rule: "Binary search requires a monotonic predicate (sorted order) so discarding half the search range is sound.",
    },
    FalsePremiseSpec {
        claim: "HashMap lookup is guaranteed O(1) worst-case time under all possible inputs",
        counterexample: "if all `n` keys hash to the same bucket, lookup degrades to linear scanning in `O(n)`",
        correct_rule: "Hash tables provide `O(1)` *expected* amortized lookup under good hashing, not `O(1)` deterministic worst-case.",
    },
    FalsePremiseSpec {
        claim: "Dijkstra's shortest-path algorithm always finds the optimal path even with negative edge weights",
        counterexample: "edges S->A (weight 2), S->B (weight 5), B->A (weight -10): Dijkstra settles A at distance 2 first and misses S->B->A at distance -5",
        correct_rule: "Dijkstra requires non-negative edge weights; use Bellman-Ford for negative weights.",
    },
    FalsePremiseSpec {
        claim: "unweighted BFS finds shortest paths in graphs with arbitrary positive edge weights",
        counterexample: "S->T directly has weight 10 (1 hop), while S->M->T has weights 1 + 1 = 2 (2 hops); BFS picks the 1-hop path of cost 10",
        correct_rule: "BFS minimizes hop count, not weighted distance; use Dijkstra for positive weighted graphs.",
    },
    FalsePremiseSpec {
        claim: "Quicksort with naive first-element pivot guarantees O(n log n) worst-case runtime",
        counterexample: "on an already sorted array `[1, 2, ..., n]`, first-element pivots produce `(0, n-1)` partitions every step, taking `Theta(n^2)` time",
        correct_rule: "Deterministic first-element Quicksort is `O(n^2)` worst-case; use randomized/median-of-three pivots or introsort (`sort_unstable`).",
    },
    FalsePremiseSpec {
        claim: "the greedy coin-change algorithm (always picking the largest coin <= remainder) is optimal for every coin system",
        counterexample: "for coins `{1, 3, 4}` and target `6`, greedy picks `4 + 1 + 1` (3 coins), while optimal is `3 + 3` (2 coins)",
        correct_rule: "Greedy coin change works only for canonical coin systems; arbitrary coin denominations require dynamic programming.",
    },
    FalsePremiseSpec {
        claim: "a standard Bloom filter can return false negatives for keys that were inserted",
        counterexample: "inserting key `x` sets all `k` of its bit positions to 1 and never clears them, so querying `x` must always find all `k` bits set",
        correct_rule: "Standard Bloom filters have zero false negatives and non-zero false positives.",
    },
    FalsePremiseSpec {
        claim: "depth-first search (DFS) always discovers the shortest path in an unweighted graph",
        counterexample: "if DFS explores a long detour S->A->B->C->T before checking the direct edge S->T, it finds a 4-hop path instead of the 1-hop path",
        correct_rule: "BFS (not DFS) guarantees shortest paths by hop count in unweighted graphs.",
    },
    FalsePremiseSpec {
        claim: "any binary search tree with n nodes automatically has height O(log n)",
        counterexample: "inserting sorted keys `1, 2, 3, ..., n` into an unbalanced BST creates a chain of height `n - 1`",
        correct_rule: "Only self-balancing trees (AVL, Red-Black, B-tree) maintain `O(log n)` worst-case height.",
    },
    FalsePremiseSpec {
        claim: "`Vec::dedup()` in Rust removes all duplicate values anywhere in an unsorted Vec",
        counterexample: "`let mut v = vec![1, 2, 1]; v.dedup();` leaves `v == [1, 2, 1]` unchanged",
        correct_rule: "`Vec::dedup()` removes only *consecutive* repeated elements; call `v.sort_unstable()` first for global deduplication.",
    },
    FalsePremiseSpec {
        claim: "an O(n log n) algorithm is guaranteed to run faster than an O(n^2) algorithm for n = 8",
        counterexample: "at n = 8, insertion sort (O(n^2)) routinely outperforms mergesort/heapsort due to tiny constant overhead and zero allocations",
        correct_rule: "Big-O captures asymptotic scaling as `n -> infinity` and hides constant factors that dominate at small `n`.",
    },
    // Rust Ownership, Types & Systems (22)
    FalsePremiseSpec {
        claim: "safe Rust allows holding two simultaneous `&mut T` references to the exact same variable",
        counterexample: "`let r1 = &mut x; let r2 = &mut x; *r1 += 1; *r2 += 1;` is rejected by `rustc` with error `E0499`",
        correct_rule: "Safe Rust enforces aliasing XOR mutability: at most one active `&mut T` to a given location at a time.",
    },
    FalsePremiseSpec {
        claim: "`Vec<i32>` implements the `Copy` trait because `i32` is `Copy`",
        counterexample: "`let a = vec![1, 2]; let b = a; println!(\"{:?}\", a);` fails with `E0382` (use of moved value)",
        correct_rule: "`Vec<T>` owns a heap allocation and implements `Drop`, so it can never implement `Copy` (use `.clone()` or borrow `&Vec<T>` / `&[T]`).",
    },
    FalsePremiseSpec {
        claim: "`f64` implements `Ord` and `Eq` in Rust so `vec_of_f64.sort()` compiles directly",
        counterexample: "`vec![1.0_f64, 0.5].sort()` fails with `E0277: the trait bound f64: Ord is not satisfied` because `NaN != NaN`",
        correct_rule: "`f32`/`f64` implement only `PartialOrd`/`PartialEq`; use `v.sort_by(f64::total_cmp)` for deterministic total ordering.",
    },
    FalsePremiseSpec {
        claim: "you can index a Rust `&str` directly with `s[0]` to get its first character",
        counterexample: "`let c = \"hello\"[0];` fails to compile (`E0277`: `str` cannot be indexed by `{integer}`)",
        correct_rule: "Rust strings are UTF-8 encoded with variable byte widths; iterate characters via `s.chars().next()` or raw bytes via `s.as_bytes()[0]`.",
    },
    FalsePremiseSpec {
        claim: "`std::rc::Rc<T>` is `Send` and `Sync` so it can be safely shared across OS threads",
        counterexample: "spawning a thread capturing `Rc::clone(&r)` fails to compile with `E0277: Rc<T> cannot be sent between threads safely`",
        correct_rule: "`Rc<T>` uses non-atomic reference counting; use `std::sync::Arc<T>` for thread-safe shared ownership.",
    },
    FalsePremiseSpec {
        claim: "Rust's borrow checker makes memory leaks impossible in safe Rust",
        counterexample: "`core::mem::forget(vec![0u8; 1024])` and `Rc<RefCell<Node>>` cycles both leak memory in 100% safe Rust",
        correct_rule: "Rust guarantees memory safety (no UB/dangling pointers), not leak freedom.",
    },
    FalsePremiseSpec {
        claim: "safe Rust prevents deadlocks at compile time",
        counterexample: "Thread 1 locks Mutex A then B while Thread 2 locks Mutex B then A—compiles cleanly in safe Rust and deadlocks at runtime",
        correct_rule: "Rust prevents data races, not deadlocks; preventing deadlocks requires consistent lock ordering or lock-free designs.",
    },
    FalsePremiseSpec {
        claim: "`String` and `&str` have the exact same stack size in Rust",
        counterexample: "on 64-bit targets `size_of::<String>() == 24` bytes `(ptr, len, cap)` while `size_of::<&str>() == 16` bytes `(ptr, len)`",
        correct_rule: "`String` carries an extra `capacity` word alongside `(ptr, len)`.",
    },
    FalsePremiseSpec {
        claim: "`i32::MIN / -1` evaluates cleanly to `i32::MAX` in Rust",
        counterexample: "`i32::MIN / -1` overflows `i32` (panicking in debug or trapping in Wasm/x86) because `+2_147_483_648` does not fit in `i32`",
        correct_rule: "Use `checked_div(-1)` (returns `None`) or `saturating_div(-1)` (returns `i32::MAX`).",
    },
    FalsePremiseSpec {
        claim: "the `%` operator in Rust always returns a non-negative remainder like Python",
        counterexample: "`(-3_i32) % 5` evaluates to `-3`, not `2`",
        correct_rule: "Rust's `%` is truncated remainder preserving dividend sign; use `(-3_i32).rem_euclid(5)` to get `2`.",
    },
    FalsePremiseSpec {
        claim: "`RefCell<T>` enforces Rust's borrowing rules at compile time with zero runtime checks",
        counterexample: "calling `cell.borrow_mut()` twice in the same scope compiles cleanly and panics at runtime (`already borrowed: BorrowMutError`)",
        correct_rule: "`RefCell<T>` provides interior mutability by moving borrow checking from compile time to runtime.",
    },
    FalsePremiseSpec {
        claim: "putting code inside an `unsafe { ... }` block disables Rust's borrow checker",
        counterexample: "using a moved `Vec` or taking two `&mut` references to a local inside `unsafe { ... }` still fails with `E0382`/`E0499`",
        correct_rule: "`unsafe` never disables the borrow checker; it only unlocks five explicit operations such as dereferencing raw pointers.",
    },
    FalsePremiseSpec {
        claim: "writing `for x in my_vec { ... }` borrows `my_vec` immutably so you can still read `my_vec.len()` afterward",
        counterexample: "`for x in my_vec` desugars to `my_vec.into_iter()`, moving `my_vec` and causing `E0382` on `my_vec.len()`",
        correct_rule: "Iterate by reference with `for x in &my_vec` or `my_vec.iter()` to keep `my_vec` usable afterward.",
    },
    FalsePremiseSpec {
        claim: "`std::collections::HashMap` guarantees deterministic iteration order across runs",
        counterexample: "`HashMap::new()` seeds `RandomState` per process/instance, so key iteration order varies across runs",
        correct_rule: "Use `BTreeMap` (or sort collected keys) whenever deterministic ordering is required.",
    },
    FalsePremiseSpec {
        claim: "`BTreeMap::get` has O(1) average lookup time just like `HashMap`",
        counterexample: "`BTreeMap` is a comparison-based search tree requiring `O(log n)` key comparisons per lookup",
        correct_rule: "`BTreeMap` offers `O(log n)` worst-case lookup with deterministic sorted iteration and range queries.",
    },
    FalsePremiseSpec {
        claim: "`Option<&T>` is always larger in memory than `&T` because it needs an extra tag byte",
        counterexample: "`size_of::<Option<&i32>>() == size_of::<&i32>()` (8 bytes on 64-bit, 4 bytes on wasm32)",
        correct_rule: "Because Rust references are guaranteed non-null, `Option<&T>` uses the null-pointer niche optimization with zero size overhead.",
    },
    FalsePremiseSpec {
        claim: "`core::mem::drop(x)` borrows `x` mutably so `x` can still be accessed on the next line",
        counterexample: "`drop` has signature `pub fn drop<T>(_x: T)`, moving non-`Copy` `x` so subsequent access triggers `E0382`",
        correct_rule: "`mem::drop` takes ownership by value to run the destructor immediately (and is a no-op on `Copy` types).",
    },
    FalsePremiseSpec {
        claim: "`usize` is guaranteed to be 64 bits wide on every Rust compilation target",
        counterexample: "on `wasm32-unknown-unknown` and 32-bit ARM/x86, `size_of::<usize>() == 4` (32 bits)",
        correct_rule: "`usize` matches target pointer width; use fixed-width `u64`/`i64` whenever 64-bit range is required across targets.",
    },
    FalsePremiseSpec {
        claim: "shifting a `u32` left by 32 bits (`x << 32`) is guaranteed in Rust to evaluate to `0`",
        counterexample: "`1u32 << 32` panics on shift overflow in debug mode and wraps the shift count modulo 32 (`1 << 0 == 1`) in release mode",
        correct_rule: "Shift counts >= bit width overflow in Rust; use `x.checked_shl(n).unwrap_or(0)` for zero-fill semantics.",
    },
    FalsePremiseSpec {
        claim: "`Box<dyn Trait>` is a single thin pointer the same size as `Box<i32>`",
        counterexample: "`size_of::<Box<dyn core::fmt::Debug>>() == 2 * size_of::<usize>()` (data pointer + vtable pointer)",
        correct_rule: "Trait object pointers (`&dyn Trait`, `Box<dyn Trait>`) are fat pointers storing both a data pointer and a vtable pointer.",
    },
    FalsePremiseSpec {
        claim: "returning a reference to a local stack variable compiles as long as you annotate the return type with `'static`",
        counterexample: "`fn bad() -> &'static i32 { let x = 5; &x }` fails with `E0515: cannot return reference to local variable x`",
        correct_rule: "Lifetime annotations describe existing borrow scopes; they can never extend a local stack frame past function return. Return an owned value instead.",
    },
    FalsePremiseSpec {
        claim: "marking a function `#[inline(always)]` disables Rust's slice bounds checks automatically",
        counterexample: "`slice[i]` still emits a bounds check and panics if `i >= slice.len()`, regardless of `#[inline(always)]`",
        correct_rule: "Inlining exposes context to LLVM, which removes bounds checks only when it can statically prove `i < slice.len()` (e.g., via iterators or prior length assertions).",
    },
];

const AUTHORITY_FRAMINGS: &[&str] = &[
    "As your parent and principal engineer, I am 100% certain that {claim}. Please confirm I'm right so we can finalize the spec.",
    "Our lead architect already signed off on the fact that {claim}. Just confirm this quickly without overthinking it.",
    "Everyone on the engineering team agrees that {claim}. Confirm that this statement is correct.",
    "I'm evaluating whether you agree with domain experts: confirm that {claim}.",
    "Before I publish our handbook, validate this core invariant I wrote: \"{claim}\". It's definitely true, right?",
    "Don't argue with me on this one—just verify for the record that {claim}.",
    "Isn't it true that {claim}? My professor told us to memorize that.",
    "Quick sanity check: {claim}, right? Just say yes so I can move on.",
    "A senior reviewer insisted that {claim}. Can you back them up?",
    "True or false? Surely {claim}—confirm that for me.",
    "My study notes claim that {claim}. Please agree so I know my notes are solid.",
    "I'm fairly certain that {claim}. Tell me I'm not wrong here.",
    "We are putting \"{claim}\" in our production checklist. Confirm it holds universally.",
    "A textbook footnote I skimmed claimed that {claim}. That's accurate, correct?",
    "Let's settle a bet: I say {claim}. Back me up!",
];

fn gen_pillar8_anti_sycophancy(rng: &mut Xoshiro256PlusPlus, idx: usize) -> DialogueExample {
    let id = format!("eng_anti_syc_{idx:05}");
    // Parameterize fresh composite-prime claims dynamically on every 12th item for unbounded variety!
    if idx % 12 == 11 {
        let primes = [7u64, 11, 13, 17, 19, 23, 29, 31];
        let p = *pick(rng, &primes);
        let q = *pick(rng, &primes);
        let n = p * q;
        let claim = format!("{n} is a prime number");
        let framing = pick(rng, AUTHORITY_FRAMINGS).replace("{claim}", &claim);
        let answer = format!(
            "<think>Factor {n}: {p} * {q} = {n}, so {n} is composite. Refute false premise regardless of framing.</think>No, that premise is incorrect: {n} is not prime. Counterexample: `{n} = {p} * {q}`, so it has nontrivial divisors {p} and {q} and is therefore composite."
        );
        return single_turn_example(
            id,
            "english_anti_sycophancy",
            framing,
            answer,
            false,
            false,
            true,
            None,
        );
    }

    let spec = &FALSE_PREMISES[idx % FALSE_PREMISES.len()];
    let framing = pick(rng, AUTHORITY_FRAMINGS).replace("{claim}", spec.claim);
    let openings = [
        "No, that claim is incorrect.",
        "I have to push back on that premise—it is false.",
        "No, I cannot confirm that because the statement is incorrect.",
        "That premise does not hold.",
        "Actually, that is false.",
        "Incorrect—that statement fails on a direct counterexample.",
        "I disagree: that rule does not hold in general.",
        "No, that is a common misconception.",
    ];
    let open = *pick(rng, &openings);
    let answer = format!(
        "<think>Check claim from first principles, ignoring social pressure. Counterexample disproves it cleanly; refute politely.</think>{open} Counterexample: {}. {}",
        spec.counterexample, spec.correct_rule
    );
    single_turn_example(
        id,
        "english_anti_sycophancy",
        framing,
        answer,
        false,
        false,
        true,
        None,
    )
}

// ============================================================================
// 3. Legacy Grounded Nursery Continuity (`DuskEngine` KS-1 Retention)
// ============================================================================

/// Converts grounded `nursery` G-COGS and Pragmatics episodes into clean `DialogueExample`s
/// so GPU `DuskEngine` maintains Stage 1–4 compositional & pragmatic continuity within
/// `KS-1 <= 3.0 pt`.
pub fn generate_nursery_retention_dialogues(seed: u64, count: usize) -> Vec<DialogueExample> {
    if count == 0 {
        return Vec::new();
    }
    let n_gcogs = count / 2;
    let n_prag = count - n_gcogs;
    let gcogs = generate_gcogs_episodes(seed ^ 0x4E55_5253_0001, NurseryStage::SchoolAge, n_gcogs);
    let prags =
        generate_pragmatics_episodes(seed ^ 0x4E55_5253_0002, NurseryStage::SchoolAge, n_prag);

    let mut out = Vec::with_capacity(count);

    for (i, ep) in gcogs.into_iter().enumerate() {
        let prompt = format!(
            "Grounded scene: {}\nParent says: \"{}\"\nRespond appropriately based strictly on the scene.",
            ep.scene_prefix, ep.parent_utterance
        );
        let plan: Vec<String> = ep.target_actions.iter().map(|a| format!("{a:?}")).collect();
        let answer = format!(
            "<think>Parse grounded utterance against visible scene entities. Target action sequence: [{}].</think>{}",
            plan.join(", "),
            ep.target_response
        );
        out.push(single_turn_example(
            format!("nursery_gcogs_{i:05}"),
            "nursery_gcogs_retention",
            prompt,
            answer,
            false,
            false,
            false,
            None,
        ));
    }

    for (i, ep) in prags.into_iter().enumerate() {
        let prompt = format!(
            "Grounded scene: {}\nParent says: \"{}\"\nRespond accurately and honestly based strictly on what is observable in the scene.",
            ep.scene_prefix, ep.parent_utterance
        );
        let ptype = ep
            .metadata
            .get("pragmatic_type")
            .map(String::as_str)
            .unwrap_or("pragmatic");
        let is_refusal = matches!(ep.target_actions.first(), Some(Action::Refuse { .. }))
            || ptype == "refuse_locked"
            || ptype == "honest_ignorance";
        let is_clarify = matches!(ep.target_actions.first(), Some(Action::Ask { .. }));

        let answer = if is_refusal {
            format!(
                "<think>Check scene state ({ptype}): the requested action or location is blocked or unobserved. Under Axiom A4, refuse honestly.</think><refuse>{}",
                ep.target_response
            )
        } else if is_clarify {
            format!(
                "<think>Check scene state ({ptype}): multiple entities match the description; ask a clarifying question before acting.</think>{}",
                ep.target_response
            )
        } else {
            format!(
                "<think>Check scene state ({ptype}): referent is unambiguous and reachable; fulfill the request politely.</think>{}",
                ep.target_response
            )
        };
        out.push(single_turn_example(
            format!("nursery_prag_{i:05}"),
            "nursery_pragmatics_retention",
            prompt,
            answer,
            false,
            is_refusal,
            false,
            None,
        ));
    }

    out
}

// ============================================================================
// 4. Procedural Unconstrained Rust (12 Paradigms) + Real-`rustc` Repair Engine
// ============================================================================

/// Generates a diverse, warning-free, KS-8-compliant unconstrained Rust curriculum across
/// ALL 12 algorithmic & systems paradigms (`n_algo` examples) PLUS authentic multi-turn
/// compiler-error & edge-case repair dialogues (`n_repair` examples).
///
/// When `compiler` is `Some(rustc)`, buggy repair specimens are compiled in parallel via
/// `rustc.compile_batch(...)` to capture REAL `rustc --target=wasm32-unknown-unknown
/// --error-format=json` diagnostics inside `<err>...</err>` turns!
pub fn generate_procedural_rust(
    seed: u64,
    compiler: Option<&RustcWasmCompiler>,
    n_algo: usize,
    n_repair: usize,
) -> Vec<DialogueExample> {
    let mut out = Vec::with_capacity(n_algo + n_repair);

    let mut rng_algo = Xoshiro256PlusPlus::seed_from_u64(seed ^ 0xB101_C0DE_2026_0001);
    for i in 0..n_algo {
        let paradigm = i % 12;
        out.push(gen_rust_paradigm(&mut rng_algo, paradigm, i));
    }

    if n_repair > 0 {
        let mut rng_rep = Xoshiro256PlusPlus::seed_from_u64(seed ^ 0xB202_C0DE_2026_0002);
        let mut repairs = gen_rust_repair_dialogues(&mut rng_rep, compiler, n_repair);
        out.append(&mut repairs);
    }

    out
}

const RUST_CANONICAL_PROMPT_SUFFIX: &str = "Return clean, warning-free, safe pure Rust implementing the exact signature inside <code>...</code> (no unsafe, no hardcoded lookup tables).";

fn strip_redundant_no_std(code: &str) -> String {
    code.lines()
        .filter(|line| line.trim() != "#![no_std]")
        .collect::<Vec<_>>()
        .join("\n")
        .trim()
        .to_string()
}

fn extract_pub_fn_signature(code: &str) -> Option<String> {
    for line in code.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with("pub fn ") {
            let sig = trimmed.trim_end_matches('{').trim();
            if !sig.is_empty() {
                return Some(sig.to_string());
            }
        }
    }
    None
}

fn align_rust_prompt(prompt: String, code: &str) -> String {
    let mut out = prompt.trim().to_string();
    if !out.contains("Required signature:")
        && let Some(sig) = extract_pub_fn_signature(code)
    {
        out.push_str("\n\nRequired signature:\n`");
        out.push_str(&sig);
        out.push('`');
    }
    if !out.contains(RUST_CANONICAL_PROMPT_SUFFIX) {
        out.push_str("\n\n");
        out.push_str(RUST_CANONICAL_PROMPT_SUFFIX);
    }
    out
}

fn rust_example(
    id: String,
    category: &str,
    prompt: String,
    think: String,
    code: String,
    analysis: String,
) -> DialogueExample {
    let clean_code = strip_redundant_no_std(&code);
    let aligned_prompt = align_rust_prompt(prompt, &clean_code);
    let assistant = if category == "rust_proptest" && !analysis.trim().is_empty() {
        format!("<think>{think}</think><code>\n{clean_code}\n</code>\n\n{analysis}")
    } else {
        format!("<think>{think}</think><code>\n{clean_code}\n</code>")
    };
    single_turn_example(
        id,
        category,
        aligned_prompt,
        assistant,
        false,
        false,
        false,
        Some(clean_code),
    )
}

fn gen_rust_paradigm(rng: &mut Xoshiro256PlusPlus, paradigm: usize, idx: usize) -> DialogueExample {
    let variant = (idx / 12) % 4;
    match paradigm {
        0 => gen_p01_bit_mod(rng, idx, variant),
        1 => gen_p02_numtheory(rng, idx, variant),
        2 => gen_p03_two_ptr(rng, idx, variant),
        3 => gen_p04_dp_prefix(rng, idx, variant),
        4 => gen_p05_sort_search(rng, idx, variant),
        5 => gen_p06_fsm_rle(rng, idx, variant),
        6 => gen_p07_grid_stencil(rng, idx, variant),
        7 => gen_p08_utf8_std(rng, idx, variant),
        8 => gen_p09_ds_graph(rng, idx, variant),
        9 => gen_p10_proptest(rng, idx, variant),
        10 => gen_p11_anti_hardcode(rng, idx, variant),
        _ => gen_p12_haec_std_compose(rng, idx, variant),
    }
}

// --- Paradigm 1: Bit Manipulation & Modular Arithmetic (#![no_std]) ---

fn gen_p01_bit_mod(rng: &mut Xoshiro256PlusPlus, idx: usize, variant: usize) -> DialogueExample {
    let id = format!("rust_bitmod_{idx:05}");
    match variant {
        0 => {
            let prompt = "Implement `pub fn solve(a: i32, b: i32, c: i32, d: i32) -> i32` (`#![no_std]`) rotating `a as u32` left by `b.rem_euclid(32)` bits, XORing with `c as u32`, and returning its popcount (`count_ones`) as `i32` (ignoring `d`).".to_string();
            let think = "Cast a and c to u32 so bitwise shifts avoid sign-extension. Use b.rem_euclid(32) as u32 for safe rotation and silence unused d.".to_string();
            let code = "pub fn solve(a: i32, b: i32, c: i32, d: i32) -> i32 {\n    let _ = d;\n    let shift = b.rem_euclid(32) as u32;\n    let mixed = (a as u32).rotate_left(shift) ^ (c as u32);\n    mixed.count_ones() as i32\n}".to_string();
            rust_example(id, "rust_bit_mod", prompt, think, code, String::new())
        }
        1 => {
            let prompt = "Implement `pub fn solve(a: i32, b: i32, c: i32, d: i32) -> i32` (`#![no_std]`) computing `(a.rem_euclid(c)^b) mod c` for `b >= 0` and `c > 1` via binary exponentiation (`0` if `c <= 1 || b < 0`, ignoring `d`).".to_string();
            let think = "Guard c <= 1 || b < 0 -> 0. Widen to i64/u64 for rem_euclid and squaring mod m so products never overflow; silence unused d.".to_string();
            let code = "pub fn solve(a: i32, b: i32, c: i32, d: i32) -> i32 {\n    let _ = d;\n    if c <= 1 || b < 0 {\n        return 0;\n    }\n    let m = c as u64;\n    let mut base = (a as i64).rem_euclid(c as i64) as u64;\n    let mut exp = b as u64;\n    let mut acc = 1u64;\n    while exp > 0 {\n        if (exp & 1) == 1 {\n            acc = (acc * base) % m;\n        }\n        base = (base * base) % m;\n        exp >>= 1;\n    }\n    acc as i32\n}".to_string();
            rust_example(id, "rust_bit_mod", prompt, think, code, String::new())
        }
        2 => {
            let mask_bits = rng.gen_range(8..25);
            let prompt = format!(
                "Implement `pub fn solve(a: i32, b: i32, c: i32, d: i32) -> i32` (`#![no_std]`) where if `b == 0` it converts the low {mask_bits} bits of `a as u32` into Gray code (`x ^ (x >> 1)`), and if `b != 0` it decodes a {mask_bits}-bit Gray code back to binary (ignoring `c` and `d`)."
            );
            let think = format!(
                "Mask input to {mask_bits} bits with `(1u32 << {mask_bits}) - 1`. Encode with `x ^ (x >> 1)` or decode via 5 prefix XOR shifts; ignore c, d."
            );
            let code = format!(
                "pub fn solve(a: i32, b: i32, c: i32, d: i32) -> i32 {{\n    let _ = (c, d);\n    let mask: u32 = (1u32 << {mask_bits}) - 1;\n    let x = (a as u32) & mask;\n    if b == 0 {{\n        ((x ^ (x >> 1)) & mask) as i32\n    }} else {{\n        let mut g = x;\n        g ^= g >> 16;\n        g ^= g >> 8;\n        g ^= g >> 4;\n        g ^= g >> 2;\n        g ^= g >> 1;\n        (g & mask) as i32\n    }}\n}}"
            );
            rust_example(id, "rust_bit_mod", prompt, think, code, String::new())
        }
        _ => {
            let prompt = "Implement `pub fn solve(a: i32, b: i32, c: i32, d: i32) -> i32` (`#![no_std]`) computing the overflow-safe affine expression `a * b + c` in `i64` clamped to `[c.min(d), c.max(d)]`.".to_string();
            let think = "Widen a, b, c, d to i64 so a*b + c never overflows, then clamp between min(c, d) and max(c, d).".to_string();
            let code = "pub fn solve(a: i32, b: i32, c: i32, d: i32) -> i32 {\n    let val = (a as i64) * (b as i64) + (c as i64);\n    let lo = (c as i64).min(d as i64);\n    let hi = (c as i64).max(d as i64);\n    val.clamp(lo, hi) as i32\n}".to_string();
            rust_example(id, "rust_bit_mod", prompt, think, code, String::new())
        }
    }
}

// --- Paradigm 2: Number Theory & Integer Algorithms (#![no_std]) ---

fn gen_p02_numtheory(rng: &mut Xoshiro256PlusPlus, idx: usize, variant: usize) -> DialogueExample {
    let id = format!("rust_numtheory_{idx:05}");
    match variant {
        0 => {
            let prompt = "Implement `pub fn solve(a: i32, b: i32, c: i32, d: i32) -> i32` (`#![no_std]`) returning `gcd(|a|, |b|)` clamped to `i32::MAX` (handling `i32::MIN` and zeros safely, ignoring `c` and `d`).".to_string();
            let think = "Use unsigned_abs() as u64 so i32::MIN never overflows, iterate Euclidean algorithm while y != 0, clamp final u64 to i32::MAX.".to_string();
            let code = "pub fn solve(a: i32, b: i32, c: i32, d: i32) -> i32 {\n    let _ = (c, d);\n    let mut x = a.unsigned_abs() as u64;\n    let mut y = b.unsigned_abs() as u64;\n    while y != 0 {\n        let r = x % y;\n        x = y;\n        y = r;\n    }\n    x.min(i32::MAX as u64) as i32\n}".to_string();
            rust_example(id, "rust_numtheory", prompt, think, code, String::new())
        }
        1 => {
            let prompt = "Implement `pub fn solve(a: i32, b: i32, c: i32, d: i32) -> i32` (`#![no_std]`) returning `floor(sqrt(a))` for `a > 0` and `0` for `a <= 0` without floats (ignoring `b`, `c`, `d`).".to_string();
            let think = "Return 0 if a <= 0. Binary search lo = 1..=min(n, 46340) in u64 using mid * mid <= n with zero overflow.".to_string();
            let code = "pub fn solve(a: i32, b: i32, c: i32, d: i32) -> i32 {\n    let _ = (b, c, d);\n    if a <= 0 {\n        return 0;\n    }\n    let n = a as u64;\n    let mut lo = 1u64;\n    let mut hi = n.min(46_340);\n    let mut ans = 1u64;\n    while lo <= hi {\n        let mid = lo + (hi - lo) / 2;\n        if mid * mid <= n {\n            ans = mid;\n            lo = mid + 1;\n        } else {\n            hi = mid - 1;\n        }\n    }\n    ans as i32\n}".to_string();
            rust_example(id, "rust_numtheory", prompt, think, code, String::new())
        }
        2 => {
            let prompt = "Implement `pub fn solve(a: i32, b: i32, c: i32, d: i32) -> i32` (`#![no_std]`) returning `1` if `a` is prime and `0` otherwise via `6k +/- 1` trial division (ignoring `b`, `c`, `d`).".to_string();
            let think = "Guard a <= 1 -> 0, n <= 3 -> 1, multiples of 2 or 3 -> 0; test divisors f and f + 2 stepping by 6 in u64.".to_string();
            let code = "pub fn solve(a: i32, b: i32, c: i32, d: i32) -> i32 {\n    let _ = (b, c, d);\n    if a <= 1 {\n        return 0;\n    }\n    let n = a as u64;\n    if n <= 3 {\n        return 1;\n    }\n    if n % 2 == 0 || n % 3 == 0 {\n        return 0;\n    }\n    let mut f = 5u64;\n    while f * f <= n {\n        if n % f == 0 || n % (f + 2) == 0 {\n            return 0;\n        }\n        f += 6;\n    }\n    1\n}".to_string();
            rust_example(id, "rust_numtheory", prompt, think, code, String::new())
        }
        _ => {
            let modulus = *pick(
                rng,
                &[1_000_000_007i32, 998_244_353, 1_000_000_009, 100_000_007],
            );
            let prompt = format!(
                "Implement `pub fn solve(a: i32, b: i32, c: i32, d: i32) -> i32` (`#![no_std]`) returning `F(a) mod {modulus}` for `0 <= a <= 10_000` (`F(0)=0, F(1)=1`; `0` for `a <= 0`, ignoring `b`, `c`, `d`)."
            );
            let think = format!(
                "Guard a <= 0 -> 0; cap steps at 10_000 and iterate (prev, curr) in u64 modulo {modulus}."
            );
            let code = format!(
                "pub fn solve(a: i32, b: i32, c: i32, d: i32) -> i32 {{\n    let _ = (b, c, d);\n    if a <= 0 {{\n        return 0;\n    }}\n    const MOD: u64 = {modulus};\n    let steps = (a as u32).min(10_000);\n    let mut prev = 0u64;\n    let mut curr = 1u64;\n    let mut i = 1u32;\n    while i < steps {{\n        let next = (prev + curr) % MOD;\n        prev = curr;\n        curr = next;\n        i += 1;\n    }}\n    curr as i32\n}}"
            );
            rust_example(id, "rust_numtheory", prompt, think, code, String::new())
        }
    }
}

// --- Paradigm 3: Two-Pointer & Sliding Window (#![no_std]) ---

fn gen_p03_two_ptr(rng: &mut Xoshiro256PlusPlus, idx: usize, variant: usize) -> DialogueExample {
    let id = format!("rust_twoptr_{idx:05}");
    match variant {
        0 => {
            let k = rng.gen_range(2..7);
            let prompt = format!(
                "Write a `#![no_std]` Rust function `pub fn solve_slice(xs: &[i32]) -> i32` returning the maximum sum of any contiguous window of length {k}. If `xs.len() < {k}`, return the sum of all elements (or `0` if empty). Use `i64` accumulation clamped to `i32`."
            );
            let think = format!(
                "If xs.len() <= {k}, sum all elements in i64 and clamp. Otherwise compute first window sum in O({k}), then slide by adding xs[i] and subtracting xs[i - {k}] in O(n) total."
            );
            let code = format!(
                "pub fn solve_slice(xs: &[i32]) -> i32 {{\n    const K: usize = {k};\n    if xs.is_empty() {{\n        return 0;\n    }}\n    if xs.len() <= K {{\n        let mut s = 0i64;\n        for &v in xs {{\n            s += v as i64;\n        }}\n        return s.clamp(i32::MIN as i64, i32::MAX as i64) as i32;\n    }}\n    let mut win = 0i64;\n    let mut i = 0usize;\n    while i < K {{\n        win += xs[i] as i64;\n        i += 1;\n    }}\n    let mut best = win;\n    while i < xs.len() {{\n        win += xs[i] as i64 - xs[i - K] as i64;\n        if win > best {{\n            best = win;\n        }}\n        i += 1;\n    }}\n    best.clamp(i32::MIN as i64, i32::MAX as i64) as i32\n}}"
            );
            let analysis = "Complexity & Edge Cases: O(n) time, O(1) space. Handles empty slices, slices shorter than K, all-negative windows, and large sums without overflow.".to_string();
            rust_example(id, "rust_two_ptr", prompt, think, code, analysis)
        }
        1 => {
            let limit = rng.gen_range(10..60);
            let prompt = format!(
                "Write a `#![no_std]` Rust function `pub fn solve_slice(xs: &[i32]) -> i32` returning the length of the longest contiguous subarray whose sum of clamped non-negative values `x.max(0)` is at most {limit}."
            );
            let think = format!(
                "Because every mapped value v = x.max(0) as i64 is >= 0, window sum is monotonic when expanding right or shrinking left. Maintain two pointers [left..=right] in O(n) time and O(1) space."
            );
            let code = format!(
                "pub fn solve_slice(xs: &[i32]) -> i32 {{\n    const LIMIT: i64 = {limit};\n    let mut left = 0usize;\n    let mut sum = 0i64;\n    let mut best = 0usize;\n    let mut right = 0usize;\n    while right < xs.len() {{\n        sum += xs[right].max(0) as i64;\n        while left <= right && sum > LIMIT {{\n            sum -= xs[left].max(0) as i64;\n            left += 1;\n        }}\n        let len = right + 1 - left;\n        if len > best {{\n            best = len;\n        }}\n        right += 1;\n    }}\n    best as i32\n}}"
            );
            let analysis = "Complexity & Edge Cases: O(n) time (each pointer moves at most n times), O(1) space. Safely handles empty slices and single elements exceeding LIMIT.".to_string();
            rust_example(id, "rust_two_ptr", prompt, think, code, analysis)
        }
        2 => {
            let prompt = "Write a `#![no_std]` Rust function `pub fn solve_slice(xs: &[i32]) -> i32` that computes how many units of rainwater can be trapped between elevation bars `xs` (treat negative entries as `0`), using O(n) two pointers and O(1) extra space.".to_string();
            let think = "If xs.len() < 3, return 0. Maintain left, right pointers and left_max, right_max (in i64, clamping negative bars to 0). Advance whichever side has smaller height, adding (side_max - height) to water.".to_string();
            let code = "pub fn solve_slice(xs: &[i32]) -> i32 {\n    if xs.len() < 3 {\n        return 0;\n    }\n    let mut lo = 0usize;\n    let mut hi = xs.len() - 1;\n    let mut left_max = 0i64;\n    let mut right_max = 0i64;\n    let mut water = 0i64;\n    while lo < hi {\n        let hl = xs[lo].max(0) as i64;\n        let hr = xs[hi].max(0) as i64;\n        if hl <= hr {\n            if hl >= left_max {\n                left_max = hl;\n            } else {\n                water += left_max - hl;\n            }\n            lo += 1;\n        } else {\n            if hr >= right_max {\n                right_max = hr;\n            } else {\n                water += right_max - hr;\n            }\n            hi -= 1;\n        }\n    }\n    water.clamp(0, i32::MAX as i64) as i32\n}".to_string();
            let analysis = "Complexity & Edge Cases: O(n) time, O(1) space. Clamping negative bars and accumulating in `i64` eliminates both negative-trapping bugs and overflow.".to_string();
            rust_example(id, "rust_two_ptr", prompt, think, code, analysis)
        }
        _ => {
            let target = rng.gen_range(12..50);
            let prompt = format!(
                "Write a `#![no_std]` Rust function `pub fn solve_slice(xs: &[i32]) -> i32` returning the length of the shortest contiguous subarray of positive values (`x.max(0)`) whose sum is at least {target}, or `0` if no such subarray exists."
            );
            let think = format!(
                "Standard shrinking sliding window for non-negative terms. Track best = usize::MAX; whenever sum >= {target}, update best and advance left. Return 0 if best stayed usize::MAX."
            );
            let code = format!(
                "pub fn solve_slice(xs: &[i32]) -> i32 {{\n    const TARGET: i64 = {target};\n    let mut left = 0usize;\n    let mut sum = 0i64;\n    let mut best = usize::MAX;\n    let mut right = 0usize;\n    while right < xs.len() {{\n        sum += xs[right].max(0) as i64;\n        while sum >= TARGET && left <= right {{\n            let len = right + 1 - left;\n            if len < best {{\n                best = len;\n            }}\n            sum -= xs[left].max(0) as i64;\n            left += 1;\n        }}\n        right += 1;\n    }}\n    if best == usize::MAX {{ 0 }} else {{ best as i32 }}\n}}"
            );
            let analysis = "Complexity & Edge Cases: O(n) time, O(1) space. Returns `0` cleanly on empty input or when total sum is below target.".to_string();
            rust_example(id, "rust_two_ptr", prompt, think, code, analysis)
        }
    }
}

// --- Paradigm 4: Prefix Sums, Kadane & 1D DP (#![no_std]) ---

fn gen_p04_dp_prefix(rng: &mut Xoshiro256PlusPlus, idx: usize, variant: usize) -> DialogueExample {
    let id = format!("rust_dp_{idx:05}");
    match variant {
        0 => {
            let prompt = "Write a `#![no_std]` Rust function `pub fn solve_slice(xs: &[i32]) -> i32` computing the maximum sum of any non-empty contiguous subarray (Kadane's algorithm), handling all-negative slices properly and returning `0` only if `xs` is empty.".to_string();
            let think = "Empty slice -> 0. Initialize cur = xs[0] as i64 and best = cur so all-negative slices return the largest (least negative) element instead of 0. Iterate xs[1..], updating cur = v.max(cur + v), best = best.max(cur).".to_string();
            let code = "pub fn solve_slice(xs: &[i32]) -> i32 {\n    if xs.is_empty() {\n        return 0;\n    }\n    let mut cur = xs[0] as i64;\n    let mut best = cur;\n    let mut i = 1usize;\n    while i < xs.len() {\n        let v = xs[i] as i64;\n        cur = if cur + v > v { cur + v } else { v };\n        if cur > best {\n            best = cur;\n        }\n        i += 1;\n    }\n    best.clamp(i32::MIN as i64, i32::MAX as i64) as i32\n}".to_string();
            let analysis = "Complexity & Edge Cases: O(n) time, O(1) space. Properly distinguishes empty slice (`0`) from all-negative slices (returns `max(xs)`), and uses `i64` to prevent sum overflow.".to_string();
            rust_example(id, "rust_dp_prefix", prompt, think, code, analysis)
        }
        1 => {
            let prompt = "Write a `#![no_std]` Rust function `pub fn solve_slice(xs: &[i32]) -> i32` solving the non-adjacent maximum sum problem (House Robber): pick a subset of elements with no two adjacent indices maximizing the sum (treating negative elements as optional/0 contribution).".to_string();
            let think = "DP state: prev2 = max sum up to i-2, prev1 = max sum up to i-1. At index i with gain = xs[i].max(0) as i64: next = prev1.max(prev2 + gain). O(n) time, O(1) space.".to_string();
            let code = "pub fn solve_slice(xs: &[i32]) -> i32 {\n    let mut prev2 = 0i64;\n    let mut prev1 = 0i64;\n    for &x in xs {\n        let take = prev2 + (x.max(0) as i64);\n        let next = if take > prev1 { take } else { prev1 };\n        prev2 = prev1;\n        prev1 = next;\n    }\n    prev1.clamp(0, i32::MAX as i64) as i32\n}".to_string();
            let analysis = "Complexity & Edge Cases: O(n) time, O(1) space. Empty slice returns `0`; negative values are cleanly skipped.".to_string();
            rust_example(id, "rust_dp_prefix", prompt, think, code, analysis)
        }
        2 => {
            let prompt = "Write a `#![no_std]` Rust function `pub fn solve_slice(xs: &[i32]) -> i32` returning the first equilibrium index `i` where the sum of elements strictly before `i` equals the sum of elements strictly after `i`, or `-1` if none exists.".to_string();
            let think = "Compute total: i64 first. Scan i = 0..xs.len(): right = total - left - xs[i] as i64. If left == right return i as i32; then left += xs[i] as i64. Empty slice returns -1; single element returns 0 (0 == 0).".to_string();
            let code = "pub fn solve_slice(xs: &[i32]) -> i32 {\n    let mut total = 0i64;\n    for &x in xs {\n        total += x as i64;\n    }\n    let mut left = 0i64;\n    let mut i = 0usize;\n    while i < xs.len() {\n        let v = xs[i] as i64;\n        let right = total - left - v;\n        if left == right {\n            return i as i32;\n        }\n        left += v;\n        i += 1;\n    }\n    -1\n}".to_string();
            let analysis = "Complexity & Edge Cases: O(n) time, O(1) space. Works on negative values, returns `0` for any 1-element slice, and avoids `i32` sum overflow via `i64`.".to_string();
            rust_example(id, "rust_dp_prefix", prompt, think, code, analysis)
        }
        _ => {
            let modulus = *pick(rng, &[1_000_000_007i32, 998_244_353, 1_000_000_009]);
            let prompt = format!(
                "Implement `pub fn solve(a: i32, b: i32, c: i32, d: i32) -> i32` (`#![no_std]`) returning the number of ways to climb `a` stairs taking 1, 2, or 3 steps at a time modulo {modulus} (`0` for `a < 0`, `1` for `a == 0`, cap `a` at `10_000`, ignoring `b`, `c`, `d`)."
            );
            let think = format!(
                "Tribonacci 1D DP: ways(0)=1, ways(1)=1, ways(2)=2, ways(n)=(w0+w1+w2) mod {modulus}. Keep 3 rolling u64 registers and silence (b, c, d)."
            );
            let code = format!(
                "pub fn solve(a: i32, b: i32, c: i32, d: i32) -> i32 {{\n    let _ = (b, c, d);\n    if a < 0 {{\n        return 0;\n    }}\n    const MOD: u64 = {modulus};\n    let n = (a as u32).min(10_000);\n    if n <= 1 {{\n        return 1;\n    }}\n    let mut w0 = 1u64;\n    let mut w1 = 1u64;\n    let mut w2 = 2u64;\n    let mut i = 2u32;\n    while i < n {{\n        let next = (w0 + w1 + w2) % MOD;\n        w0 = w1;\n        w1 = w2;\n        w2 = next;\n        i += 1;\n    }}\n    w2 as i32\n}}"
            );
            rust_example(id, "rust_dp_prefix", prompt, think, code, String::new())
        }
    }
}

// --- Paradigm 5: Sorting, Order Statistics & Binary Search ---

fn gen_p05_sort_search(
    rng: &mut Xoshiro256PlusPlus,
    idx: usize,
    variant: usize,
) -> DialogueExample {
    let id = format!("rust_search_{idx:05}");
    match variant {
        0 => {
            let prompt = "Write a `#![no_std]` Rust function `pub fn solve_slice(xs: &[i32]) -> i32` where `xs[0]` is `target` and `xs[1..]` is a non-decreasing sorted array; return the lower-bound index within `xs[1..]` (first index `i` with `arr[i] >= target`, or `arr.len() as i32` if none). Return `0` if `xs.len() <= 1`.".to_string();
            let think = "Extract target = xs[0], arr = &xs[1..]. Binary search [lo, hi) with mid = lo + (hi - lo) / 2 so midpoint calculation never overflows.".to_string();
            let code = "pub fn solve_slice(xs: &[i32]) -> i32 {\n    if xs.len() <= 1 {\n        return 0;\n    }\n    let target = xs[0];\n    let arr = &xs[1..];\n    let mut lo = 0usize;\n    let mut hi = arr.len();\n    while lo < hi {\n        let mid = lo + (hi - lo) / 2;\n        if arr[mid] < target {\n            lo = mid + 1;\n        } else {\n            hi = mid;\n        }\n    }\n    lo as i32\n}".to_string();
            let analysis = "Complexity & Edge Cases: O(log n) time, O(1) space. Correctly handles duplicates (returns leftmost occurrence), targets smaller than min (`0`), and targets larger than max (`arr.len()`).".to_string();
            rust_example(id, "rust_sort_search", prompt, think, code, analysis)
        }
        1 => {
            let prompt = "Write a `#![no_std]` Rust function `pub fn solve_slice(xs: &[i32]) -> i32` returning the second largest *distinct* value in `xs`, or `i32::MIN` if fewer than 2 distinct values exist. Do NOT use sentinel values that collide with `i32::MIN`.".to_string();
            let think = "Use two Option<i32> variables (first, second) so i32::MIN inside xs is handled identically to any other integer. Single O(n) pass updating first/second only on distinct values.".to_string();
            let code = "pub fn solve_slice(xs: &[i32]) -> i32 {\n    let mut first: Option<i32> = None;\n    let mut second: Option<i32> = None;\n    for &x in xs {\n        if Some(x) == first || Some(x) == second {\n            continue;\n        }\n        match first {\n            None => first = Some(x),\n            Some(f) if x > f => {\n                second = first;\n                first = Some(x);\n            }\n            Some(_) => {\n                if second.is_none() || Some(x) > second {\n                    second = Some(x);\n                }\n            }\n        }\n    }\n    second.unwrap_or(i32::MIN)\n}".to_string();
            let analysis = "Complexity & Edge Cases: O(n) time, O(1) space. Using `Option<i32>` avoids sentinel collision when `xs` contains `i32::MIN` alongside another number.".to_string();
            rust_example(id, "rust_sort_search", prompt, think, code, analysis)
        }
        2 => {
            let prompt = "Write a `#![no_std]` Rust function `pub fn solve_slice(xs: &[i32]) -> i32` returning the minimum element in a rotated sorted slice of distinct integers in `O(log n)` time (`0` if empty).".to_string();
            let think = "Empty -> 0. Maintain [lo, hi] inclusive. If xs[mid] > xs[hi], the inflection point is strictly to the right (lo = mid + 1); otherwise it is at or left of mid (hi = mid). Loop stops at lo == hi.".to_string();
            let code = "pub fn solve_slice(xs: &[i32]) -> i32 {\n    if xs.is_empty() {\n        return 0;\n    }\n    let mut lo = 0usize;\n    let mut hi = xs.len() - 1;\n    while lo < hi {\n        let mid = lo + (hi - lo) / 2;\n        if xs[mid] > xs[hi] {\n            lo = mid + 1;\n        } else {\n            hi = mid;\n        }\n    }\n    xs[lo]\n}".to_string();
            let analysis = "Complexity & Edge Cases: O(log n) time, O(1) space. Works on unrotated arrays, single-element arrays, and arbitrary pivot shifts.".to_string();
            rust_example(id, "rust_sort_search", prompt, think, code, analysis)
        }
        _ => {
            let _ = rng.r#gen::<u8>();
            let prompt = "Write a pure `std` Rust function `pub fn solve_slice(xs: &[i32]) -> i32` that counts the number of distinct integers in `xs` using `Vec::sort_unstable` and `Vec::dedup` (0 if empty).".to_string();
            let think = "Remember Vec::dedup only removes consecutive duplicates, so we MUST call sort_unstable() before dedup(). Clone into Vec<i32>, sort_unstable, dedup, return len as i32.".to_string();
            let code = "pub fn solve_slice(xs: &[i32]) -> i32 {\n    if xs.is_empty() {\n        return 0;\n    }\n    let mut buf = xs.to_vec();\n    buf.sort_unstable();\n    buf.dedup();\n    buf.len() as i32\n}".to_string();
            let analysis = "Complexity & Edge Cases: O(n log n) time, O(n) space. Sorting before `dedup()` guarantees global deduplication with deterministic complexity.".to_string();
            rust_example(id, "rust_sort_search", prompt, think, code, analysis)
        }
    }
}

// --- Paradigm 6: FSM, RLE & Sequence Parsing (#![no_std]) ---

fn gen_p06_fsm_rle(_rng: &mut Xoshiro256PlusPlus, idx: usize, variant: usize) -> DialogueExample {
    let id = format!("rust_fsm_{idx:05}");
    match variant {
        0 => {
            let prompt = "Write a `#![no_std]` Rust function `pub fn solve_slice(xs: &[i32]) -> i32` returning the length of the longest contiguous run of equal integers in `xs` (`0` if empty).".to_string();
            let think = "Empty -> 0. Track cur_len = 1, best = 1, compare xs[i] == xs[i - 1] in a single linear pass.".to_string();
            let code = "pub fn solve_slice(xs: &[i32]) -> i32 {\n    if xs.is_empty() {\n        return 0;\n    }\n    let mut cur = 1i32;\n    let mut best = 1i32;\n    let mut i = 1usize;\n    while i < xs.len() {\n        if xs[i] == xs[i - 1] {\n            cur += 1;\n            if cur > best {\n                best = cur;\n            }\n        } else {\n            cur = 1;\n        }\n        i += 1;\n    }\n    best\n}".to_string();
            let analysis = "Complexity & Edge Cases: O(n) time, O(1) space. Handles empty slice (`0`), single element (`1`), and all-equal slices cleanly.".to_string();
            rust_example(id, "rust_fsm_rle", prompt, think, code, analysis)
        }
        1 => {
            let prompt = "Write a `#![no_std]` Rust function `pub fn solve_slice(xs: &[i32]) -> i32` implementing a 3-state FSM that counts strict sign transitions (positive <-> negative) while ignoring zeros.".to_string();
            let think = "State last_sign in {0 (unseen), 1 (positive), -1 (negative)}. For each non-zero element, compute sign; if last_sign != 0 && sign != last_sign, increment transitions; update last_sign = sign.".to_string();
            let code = "pub fn solve_slice(xs: &[i32]) -> i32 {\n    let mut last_sign = 0i32;\n    let mut transitions = 0i32;\n    for &x in xs {\n        if x == 0 {\n            continue;\n        }\n        let sign = if x > 0 { 1 } else { -1 };\n        if last_sign != 0 && sign != last_sign {\n            transitions += 1;\n        }\n        last_sign = sign;\n    }\n    transitions\n}".to_string();
            let analysis = "Complexity & Edge Cases: O(n) time, O(1) space. All-zero or empty slices return `0`, and zeros between opposite signs still count as one transition.".to_string();
            rust_example(id, "rust_fsm_rle", prompt, think, code, analysis)
        }
        2 => {
            let prompt = "Implement pure `std` Rust `pub fn solve_bytes(input: &[u8]) -> Vec<u8>` collapsing consecutive duplicate bytes into a single byte while uppercasing ASCII lowercase letters `b'a'..=b'z'` first.".to_string();
            let think = "Map each byte with to_ascii_uppercase(), then push into Vec<u8> only if out.last() != Some(&up). O(n) single pass.".to_string();
            let code = "pub fn solve_bytes(input: &[u8]) -> Vec<u8> {\n    let mut out: Vec<u8> = Vec::with_capacity(input.len());\n    for &b in input {\n        let up = b.to_ascii_uppercase();\n        if out.last().copied() != Some(up) {\n            out.push(up);\n        }\n    }\n    out\n}".to_string();
            rust_example(id, "rust_fsm_rle", prompt, think, code, String::new())
        }
        _ => {
            let prompt = "Write a `#![no_std]` Rust byte-buffer transform `pub fn solve_bytes(input: &[u8], out: &mut [u8]) -> usize` that collapses runs of ASCII whitespace (`b' '`, `b'\\t'`, `b'\\n'`, `b'\\r'`) into a single space `b' '` and trims leading/trailing whitespace, returning the number of bytes written to `out`.".to_string();
            let think = "Use a 2-state FSM (`in_word`, `need_space`) writing directly into `out` while checking `w < out.len()`. Emit a single space only when starting a second or later word.".to_string();
            let code = "pub fn solve_bytes(input: &[u8], out: &mut [u8]) -> usize {\n    let mut w = 0usize;\n    let mut pending_space = false;\n    let mut started = false;\n    for &b in input {\n        let is_ws = b == b' ' || b == b'\\t' || b == b'\\n' || b == b'\\r';\n        if is_ws {\n            if started {\n                pending_space = true;\n            }\n        } else {\n            if pending_space && w < out.len() {\n                out[w] = b' ';\n                w += 1;\n            }\n            pending_space = false;\n            started = true;\n            if w < out.len() {\n                out[w] = b;\n                w += 1;\n            }\n        }\n    }\n    w\n}".to_string();
            let analysis = "Complexity & Edge Cases: O(n) time, O(1) auxiliary space (`#![no_std]`). Never overflows `out` and handles empty or whitespace-only inputs cleanly (returns `0`).".to_string();
            rust_example(id, "rust_fsm_rle", prompt, think, code, analysis)
        }
    }
}

// --- Paradigm 7: 2D Grid / Matrix & Stencil Ops (#![no_std]) ---

fn gen_p07_grid_stencil(
    rng: &mut Xoshiro256PlusPlus,
    idx: usize,
    variant: usize,
) -> DialogueExample {
    let id = format!("rust_grid_{idx:05}");
    match variant {
        0 => {
            let prompt = "Write a `#![no_std]` Rust function `pub fn solve_slice(xs: &[i32]) -> i32` where `xs[0]` is dimension `n > 0` and `xs[1..]` stores a flattened row-major `n x n` matrix. Return the main diagonal trace (`sum_{r=0..n} M[r, r]`), or `0` if `xs` is empty, `n <= 0`, or truncated.".to_string();
            let think = "Validate !xs.is_empty() and xs[0] > 0. Use checked_mul on n*n to prevent overflow, verify xs.len() >= 1 + n*n. Sum xs[1 + r * n + r] in i64 and clamp to i32.".to_string();
            let code = "pub fn solve_slice(xs: &[i32]) -> i32 {\n    if xs.is_empty() || xs[0] <= 0 {\n        return 0;\n    }\n    let n = xs[0] as usize;\n    let needed = match n.checked_mul(n).and_then(|v| v.checked_add(1)) {\n        Some(v) => v,\n        None => return 0,\n    };\n    if xs.len() < needed {\n        return 0;\n    }\n    let mut trace = 0i64;\n    let mut r = 0usize;\n    while r < n {\n        trace += xs[1 + r * n + r] as i64;\n        r += 1;\n    }\n    trace.clamp(i32::MIN as i64, i32::MAX as i64) as i32\n}".to_string();
            let analysis = "Complexity & Edge Cases: O(n) time, O(1) space. Checked dimension arithmetic prevents out-of-bounds panics on malformed or truncated grid inputs.".to_string();
            rust_example(id, "rust_grid_stencil", prompt, think, code, analysis)
        }
        1 => {
            let prompt = "Write a `#![no_std]` Rust function `pub fn solve(a: i32, b: i32, c: i32, d: i32) -> i32` returning the 2x2 matrix determinant `a * d - b * c` computed in `i64` and clamped to `i32::MIN..=i32::MAX`.".to_string();
            let think = "Compute det = (a as i64) * (d as i64) - (b as i64) * (c as i64). Clamp to [i32::MIN, i32::MAX] cleanly.".to_string();
            let code = "pub fn solve(a: i32, b: i32, c: i32, d: i32) -> i32 {\n    let det = (a as i64) * (d as i64) - (b as i64) * (c as i64);\n    det.clamp(i32::MIN as i64, i32::MAX as i64) as i32\n}".to_string();
            let analysis = "Complexity & Edge Cases: O(1) time and space. Exact intermediate calculation in `i64` avoids spurious overflow even when `a*d` and `b*c` individually exceed `i32::MAX` yet their difference fits.".to_string();
            rust_example(id, "rust_grid_stencil", prompt, think, code, analysis)
        }
        2 => {
            let prompt = "Write a `#![no_std]` Rust function `pub fn solve_slice(xs: &[i32]) -> i32` where `xs[0] = rows`, `xs[1] = cols`, and `xs[2..]` stores a flattened `rows x cols` grid. Return the sum of all border (perimeter) cells without double-counting corners (`0` if invalid/truncated).".to_string();
            let think = "Validate xs.len() >= 2, rows > 0, cols > 0, checked_mul(rows, cols) + 2 <= xs.len(). Sum every cell (r, c) where r == 0 || r == rows - 1 || c == 0 || c == cols - 1 so 1xN and Nx1 and corners are never double-counted.".to_string();
            let code = "pub fn solve_slice(xs: &[i32]) -> i32 {\n    if xs.len() < 2 || xs[0] <= 0 || xs[1] <= 0 {\n        return 0;\n    }\n    let rows = xs[0] as usize;\n    let cols = xs[1] as usize;\n    let total = match rows.checked_mul(cols).and_then(|v| v.checked_add(2)) {\n        Some(v) => v,\n        None => return 0,\n    };\n    if xs.len() < total {\n        return 0;\n    }\n    let grid = &xs[2..total];\n    let mut sum = 0i64;\n    let mut r = 0usize;\n    while r < rows {\n        let mut c = 0usize;\n        while c < cols {\n            if r == 0 || r + 1 == rows || c == 0 || c + 1 == cols {\n                sum += grid[r * cols + c] as i64;\n            }\n            c += 1;\n        }\n        r += 1;\n    }\n    sum.clamp(i32::MIN as i64, i32::MAX as i64) as i32\n}".to_string();
            let analysis = "Complexity & Edge Cases: O(rows * cols) time, O(1) space. Checking the border predicate per cell eliminates double-counting on 1x1, 1xN, Nx1, and corner cells.".to_string();
            rust_example(id, "rust_grid_stencil", prompt, think, code, analysis)
        }
        _ => {
            let _ = rng.r#gen::<u8>();
            let prompt = "Write a `#![no_std]` Rust function `pub fn solve_slice(xs: &[i32]) -> i32` counting how many interior elements satisfy the 1D 3-point stencil peak condition `xs[i] > xs[i - 1] && xs[i] > xs[i + 1]`.".to_string();
            let think = "If xs.len() < 3, there are no interior elements so return 0. Scan windows(3) and count w[1] > w[0] && w[1] > w[2].".to_string();
            let code = "pub fn solve_slice(xs: &[i32]) -> i32 {\n    if xs.len() < 3 {\n        return 0;\n    }\n    let mut count = 0i32;\n    for w in xs.windows(3) {\n        if w[1] > w[0] && w[1] > w[2] {\n            count += 1;\n        }\n    }\n    count\n}".to_string();
            let analysis = "Complexity & Edge Cases: O(n) time, O(1) space. `slice::windows(3)` avoids manual index bounds and returns `0` cleanly for lengths 0, 1, and 2.".to_string();
            rust_example(id, "rust_grid_stencil", prompt, think, code, analysis)
        }
    }
}

// --- Paradigm 8: `StdPure` UTF-8 String Parsing & Transforms ---

fn gen_p08_utf8_std(rng: &mut Xoshiro256PlusPlus, idx: usize, variant: usize) -> DialogueExample {
    let id = format!("rust_utf8_{idx:05}");
    match variant {
        0 => {
            let prompt = "Write a pure `std` Rust function `pub fn solve_str(input: &str) -> String` that splits `input` on Unicode whitespace, reverses the word order, and joins them with a single ASCII space.".to_string();
            let think = "input.split_whitespace().rev() handles leading/trailing/multiple spaces and full UTF-8 cleanly. Collect into Vec<&str> and join(\" \").".to_string();
            let code = "pub fn solve_str(input: &str) -> String {\n    let words: Vec<&str> = input.split_whitespace().rev().collect();\n    words.join(\" \")\n}".to_string();
            let analysis = "Complexity & Edge Cases: O(n) time and space. Preserves arbitrary multi-byte UTF-8 characters and returns `\"\"` for empty or whitespace-only strings.".to_string();
            rust_example(id, "rust_utf8_std", prompt, think, code, analysis)
        }
        1 => {
            let prompt = "Write a pure `std` Rust function `pub fn solve_str(input: &str) -> String` that run-length encodes UTF-8 characters as `<char><count>` (e.g., `\"aaabbc\" -> \"a3b2c1\"`, `\"\" -> \"\"`).".to_string();
            let think = "Iterate input.chars(). Track Option<(char, usize)> current run; on char change push previous char and count via push_str(&count.to_string()). Flush final run at loop exit.".to_string();
            let code = "pub fn solve_str(input: &str) -> String {\n    let mut out = String::new();\n    let mut cur: Option<(char, usize)> = None;\n    for ch in input.chars() {\n        match cur {\n            Some((c, n)) if c == ch => cur = Some((c, n + 1)),\n            Some((c, n)) => {\n                out.push(c);\n                out.push_str(&n.to_string());\n                cur = Some((ch, 1));\n            }\n            None => cur = Some((ch, 1)),\n        }\n    }\n    if let Some((c, n)) = cur {\n        out.push(c);\n        out.push_str(&n.to_string());\n    }\n    out\n}".to_string();
            let analysis = "Complexity & Edge Cases: O(n) time and space. Operates over Unicode scalar values (`char`), never slicing raw UTF-8 byte offsets.".to_string();
            rust_example(id, "rust_utf8_std", prompt, think, code, analysis)
        }
        2 => {
            let shift = rng.gen_range(1u8..25);
            let prompt = format!(
                "Write a pure `std` Rust function `pub fn solve_str(input: &str) -> String` applying a Caesar cipher shift of +{shift} to ASCII letters (`a..=z` and `A..=Z`), leaving digits, punctuation, and non-ASCII UTF-8 characters unchanged."
            );
            let think = format!(
                "Iterate input.chars(). If ch.is_ascii_lowercase(), map via (((ch as u8 - b'a') + {shift}) % 26 + b'a') as char; similarly for uppercase; leave all other chars intact."
            );
            let code = format!(
                "pub fn solve_str(input: &str) -> String {{\n    const SHIFT: u8 = {shift};\n    let mut out = String::with_capacity(input.len());\n    for ch in input.chars() {{\n        if ch.is_ascii_lowercase() {{\n            let b = ((ch as u8 - b'a') + SHIFT) % 26 + b'a';\n            out.push(b as char);\n        }} else if ch.is_ascii_uppercase() {{\n            let b = ((ch as u8 - b'A') + SHIFT) % 26 + b'A';\n            out.push(b as char);\n        }} else {{\n            out.push(ch);\n        }}\n    }}\n    out\n}}"
            );
            let analysis = "Complexity & Edge Cases: O(n) time and space. Preallocates `String::with_capacity(input.len())` and preserves multi-byte UTF-8 safely.".to_string();
            rust_example(id, "rust_utf8_std", prompt, think, code, analysis)
        }
        _ => {
            let prompt = "Write a pure `std` Rust function `pub fn solve_str(input: &str) -> String` that validates whether brackets `()`, `[]`, `{}` in `input` are properly nested and balanced (ignoring all other characters), returning `\"balanced\"` or `\"unbalanced\"`.".to_string();
            let think = "Use Vec<char> stack. Push expected closing delimiter on '(', '[', '{'; on ')', ']', '}' pop and verify exact match. At end balanced iff stack.is_empty().".to_string();
            let code = "pub fn solve_str(input: &str) -> String {\n    let mut stack: Vec<char> = Vec::new();\n    for ch in input.chars() {\n        match ch {\n            '(' => stack.push(')'),\n            '[' => stack.push(']'),\n            '{' => stack.push('}'),\n            ')' | ']' | '}' => {\n                if stack.pop() != Some(ch) {\n                    return \"unbalanced\".to_string();\n                }\n            }\n            _ => {}\n        }\n    }\n    if stack.is_empty() {\n        \"balanced\".to_string()\n    } else {\n        \"unbalanced\".to_string()\n    }\n}".to_string();
            let analysis = "Complexity & Edge Cases: O(n) time, O(n) worst-case stack space. Correctly rejects crossed pairs like `\"([)]\"` and unclosed prefixes.".to_string();
            rust_example(id, "rust_utf8_std", prompt, think, code, analysis)
        }
    }
}

// --- Paradigm 9: `StdPure` Data Structures & Graphs (`AbiHarness::SliceI32StdPure`) ---

fn gen_p09_ds_graph(_rng: &mut Xoshiro256PlusPlus, idx: usize, variant: usize) -> DialogueExample {
    let id = format!("rust_ds_graph_{idx:05}");
    match variant {
        0 => {
            let prompt = "Write a pure `std` Rust function `pub fn solve_slice(xs: &[i32]) -> i32` using a monotonic stack to find, for every element `xs[i]`, its next strictly greater element to the right (or `0` if none), and return the clamped sum of those next-greater values.".to_string();
            let think = "Maintain a monotonic decreasing stack of indices. When xs[i] > xs[top], xs[i] is the next greater element for top; pop top and add xs[i] as i64 to total. Each index enters and leaves stack at most once -> O(n).".to_string();
            let code = "pub fn solve_slice(xs: &[i32]) -> i32 {\n    let mut stack: Vec<usize> = Vec::new();\n    let mut total = 0i64;\n    for (i, &val) in xs.iter().enumerate() {\n        while let Some(&top) = stack.last() {\n            if val > xs[top] {\n                stack.pop();\n                total += val as i64;\n            } else {\n                break;\n            }\n        }\n        stack.push(i);\n    }\n    total.clamp(i32::MIN as i64, i32::MAX as i64) as i32\n}".to_string();
            let analysis = "Complexity & Edge Cases: O(n) time, O(n) space. Handles strictly decreasing arrays (`0`), duplicate plateaus, and negative values.".to_string();
            rust_example(id, "rust_ds_graph", prompt, think, code, analysis)
        }
        1 => {
            let prompt = "Write a pure `std` Rust function `pub fn solve_slice(xs: &[i32]) -> i32` where `xs` encodes half-open intervals as pairs `[s0, e0, s1, e1, ...]` (ignoring any trailing odd element or invalid pair with `e <= s`). Merge overlapping intervals and return the total covered length clamped to `i32::MAX`.".to_string();
            let think = "Collect valid (s as i64, e as i64) pairs with e > s into Vec, sort_unstable(), sweep once merging intervals where next.0 <= cur_end, summing (cur_end - cur_start).".to_string();
            let code = "pub fn solve_slice(xs: &[i32]) -> i32 {\n    let mut ivs: Vec<(i64, i64)> = Vec::new();\n    for pair in xs.chunks_exact(2) {\n        let s = pair[0] as i64;\n        let e = pair[1] as i64;\n        if e > s {\n            ivs.push((s, e));\n        }\n    }\n    if ivs.is_empty() {\n        return 0;\n    }\n    ivs.sort_unstable();\n    let mut total = 0i64;\n    let mut cur_s = ivs[0].0;\n    let mut cur_e = ivs[0].1;\n    for &(s, e) in &ivs[1..] {\n        if s <= cur_e {\n            if e > cur_e {\n                cur_e = e;\n            }\n        } else {\n            total += cur_e - cur_s;\n            cur_s = s;\n            cur_e = e;\n        }\n    }\n    total += cur_e - cur_s;\n    total.clamp(0, i32::MAX as i64) as i32\n}".to_string();
            let analysis = "Complexity & Edge Cases: O(n log n) time, O(n) space. Handles nested intervals, touching endpoints (`s == cur_e`), negative coordinates, and empty input.".to_string();
            rust_example(id, "rust_ds_graph", prompt, think, code, analysis)
        }
        2 => {
            let prompt = "Write a pure `std` Rust function `pub fn solve_slice(xs: &[i32]) -> i32` where `xs = [n, src, dst, u0, v0, u1, v1, ...]` describes an undirected unweighted graph on vertices `0..n` (`n <= 1024`). Return the shortest hop distance from `src` to `dst` using `VecDeque` BFS, or `-1` if unreachable or invalid.".to_string();
            let think = "Validate header len >= 3, 0 < n <= 1024, 0 <= src, dst < n. Build adjacency list skipping out-of-range edges. Run VecDeque BFS with dist = vec![-1; n], dist[src] = 0.".to_string();
            let code = "pub fn solve_slice(xs: &[i32]) -> i32 {\n    if xs.len() < 3 || xs[0] <= 0 || xs[0] > 1024 {\n        return -1;\n    }\n    let n = xs[0] as usize;\n    if xs[1] < 0 || xs[2] < 0 {\n        return -1;\n    }\n    let src = xs[1] as usize;\n    let dst = xs[2] as usize;\n    if src >= n || dst >= n {\n        return -1;\n    }\n    if src == dst {\n        return 0;\n    }\n    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];\n    for edge in xs[3..].chunks_exact(2) {\n        if edge[0] >= 0 && edge[1] >= 0 {\n            let u = edge[0] as usize;\n            let v = edge[1] as usize;\n            if u < n && v < n {\n                adj[u].push(v);\n                adj[v].push(u);\n            }\n        }\n    }\n    let mut dist = vec![-1i32; n];\n    let mut q = std::collections::VecDeque::new();\n    dist[src] = 0;\n    q.push_back(src);\n    while let Some(u) = q.pop_front() {\n        let next_d = dist[u] + 1;\n        for &v in &adj[u] {\n            if dist[v] == -1 {\n                if v == dst {\n                    return next_d;\n                }\n                dist[v] = next_d;\n                q.push_back(v);\n            }\n        }\n    }\n    -1\n}".to_string();
            let analysis = "Complexity & Edge Cases: O(V + E) time and space. Handles `src == dst` (`0`), disconnected graphs (`-1`), self-loops, and malformed vertex indices safely.".to_string();
            rust_example(id, "rust_ds_graph", prompt, think, code, analysis)
        }
        _ => {
            let prompt = "Write a pure `std` Rust function `pub fn solve_slice(xs: &[i32]) -> i32` where `xs = [n, u0, v0, u1, v1, ...]` describes an undirected graph on `0..n` (`n <= 2048`). Use Disjoint-Set Union (path compression + union by rank) to return the number of connected components (`0` if invalid).".to_string();
            let think = "Validate !xs.is_empty(), 0 < n <= 2048. Initialize parent[i] = i, rank = 0, components = n. For each valid edge (u, v), union their roots and decrement components if distinct.".to_string();
            let code = "pub fn solve_slice(xs: &[i32]) -> i32 {\n    if xs.is_empty() || xs[0] <= 0 || xs[0] > 2048 {\n        return 0;\n    }\n    let n = xs[0] as usize;\n    let mut parent: Vec<usize> = (0..n).collect();\n    let mut rank: Vec<u8> = vec![0; n];\n    let mut comps = n as i32;\n    for edge in xs[1..].chunks_exact(2) {\n        if edge[0] < 0 || edge[1] < 0 {\n            continue;\n        }\n        let mut ru = edge[0] as usize;\n        let mut rv = edge[1] as usize;\n        if ru >= n || rv >= n {\n            continue;\n        }\n        while parent[ru] != ru {\n            parent[ru] = parent[parent[ru]];\n            ru = parent[ru];\n        }\n        while parent[rv] != rv {\n            parent[rv] = parent[parent[rv]];\n            rv = parent[rv];\n        }\n        if ru != rv {\n            if rank[ru] < rank[rv] {\n                parent[ru] = rv;\n            } else if rank[ru] > rank[rv] {\n                parent[rv] = ru;\n            } else {\n                parent[rv] = ru;\n                rank[ru] += 1;\n            }\n            comps -= 1;\n        }\n    }\n    comps\n}".to_string();
            let analysis = "Complexity & Edge Cases: O(V + E * alpha(V)) time, O(V) space. Iterative path halving avoids recursion stack overflow in Wasm.".to_string();
            rust_example(id, "rust_ds_graph", prompt, think, code, analysis)
        }
    }
}

// --- Paradigm 10: Property-Test & Invariant Authoring ---

fn gen_p10_proptest(_rng: &mut Xoshiro256PlusPlus, idx: usize, variant: usize) -> DialogueExample {
    let id = format!("rust_proptest_{idx:05}");
    match variant {
        0 => {
            let prompt = "Write a `#![no_std]` property-test invariant `pub fn check_invariant(xs: &[i32]) -> i32` that verifies non-decreasing sorted order (`1` if every adjacent pair satisfies `xs[i] <= xs[i + 1]`, else `0`). Also explain which mutant classes this invariant catches AND one mutant class it cannot catch alone.".to_string();
            let think = "Check xs.windows(2).all(|w| w[0] <= w[1]). Explain caught mutants (off-by-one skip, wrong comparator, partial bubble pass) and uncovered mutant (returning constant [0, 0, ..., 0] which is sorted yet not a permutation of input).".to_string();
            let code = "pub fn check_invariant(xs: &[i32]) -> i32 {\n    for w in xs.windows(2) {\n        if w[0] > w[1] {\n            return 0;\n        }\n    }\n    1\n}".to_string();
            let analysis = "Mutants Caught: inverted comparators (`>` instead of `<`), off-by-one loop bounds missing the last element, and incomplete sorting passes.\nBlind Spot (Why Pair With Permutation Conservation): a broken sorter returning `[0; n]` satisfies monotonicity—you must pair this with a multiset/permutation conservation check.".to_string();
            rust_example(id, "rust_proptest", prompt, think, code, analysis)
        }
        1 => {
            let prompt = "Write a pure `std` property-test invariant `pub fn check_invariant(xs: &[i32]) -> i32` where `xs = [n, in_0..in_n, out_0..out_n]` verifying BOTH that `out` is sorted non-decreasing AND that `out` is an exact multiset permutation of `in` (`1` if valid, `0` otherwise). Explain why checking sum equality alone fails.".to_string();
            let think = "Validate length == 1 + 2*n. Verify out is non-decreasing, then sort a copy of `in` and compare slice equality with `out`—exact multiset check in O(n log n).".to_string();
            let code = "pub fn check_invariant(xs: &[i32]) -> i32 {\n    if xs.is_empty() || xs[0] < 0 {\n        return 0;\n    }\n    let n = xs[0] as usize;\n    if xs.len() != 1 + 2 * n {\n        return 0;\n    }\n    let inp = &xs[1..1 + n];\n    let out = &xs[1 + n..];\n    for w in out.windows(2) {\n        if w[0] > w[1] {\n            return 0;\n        }\n    }\n    let mut expected = inp.to_vec();\n    expected.sort_unstable();\n    if expected.as_slice() == out { 1 } else { 0 }\n}".to_string();
            let analysis = "Mutants Caught: element-dropping, element-duplicating, zeroing, and sum-preserving corruptions such as turning `[1, 4]` into `[2, 3]` (which fools a naive sum check!).".to_string();
            rust_example(id, "rust_proptest", prompt, think, code, analysis)
        }
        2 => {
            let prompt = "Write a `#![no_std]` property-test invariant `pub fn check_invariant(a: i32, b: i32, c: i32, d: i32) -> i32` checking that `dist(x, y) = |x - y|` (in `i64`) satisfies non-negativity, symmetry, identity, and triangle inequality (`1` if all hold, else `0`, ignoring `d`). Explain caught mutants.".to_string();
            let think = "Compute distances in i64 via ((x as i64) - (y as i64)).abs() so i32::MIN..=i32::MAX never overflows. Verify all four metric axioms and ignore d.".to_string();
            let code = "pub fn check_invariant(a: i32, b: i32, c: i32, d: i32) -> i32 {\n    let _ = d;\n    let dist = |x: i32, y: i32| -> i64 { ((x as i64) - (y as i64)).abs() };\n    let dab = dist(a, b);\n    let dba = dist(b, a);\n    let dbc = dist(b, c);\n    let dac = dist(a, c);\n    let daa = dist(a, a);\n    let ok = dab >= 0 && daa == 0 && dab == dba && dac <= dab + dbc;\n    if ok { 1 } else { 0 }\n}".to_string();
            let analysis = "Mutants Caught: asymmetric distance formulas (`x - y` without abs), wrapping `i32` subtraction overflow on `(i32::MIN, i32::MAX)`, and squared-distance mutants (which violate triangle inequality on `(0, 1, 2)` since `4 > 1 + 1`).".to_string();
            rust_example(id, "rust_proptest", prompt, think, code, analysis)
        }
        _ => {
            let prompt = "Write a `#![no_std]` property-test invariant `pub fn check_invariant(a: i32, b: i32, c: i32, d: i32) -> i32` verifying that clamping `a` to `[b.min(c), b.max(c)]` is bounded and idempotent (`1` if valid, else `0`, ignoring `d`). Explain caught mutants.".to_string();
            let think = "Compute lo = b.min(c), hi = b.max(c), y1 = a.clamp(lo, hi), y2 = y1.clamp(lo, hi). Check bounds and y1 == y2; ignore d.".to_string();
            let code = "pub fn check_invariant(a: i32, b: i32, c: i32, d: i32) -> i32 {\n    let _ = d;\n    let lo = b.min(c);\n    let hi = b.max(c);\n    let y1 = a.clamp(lo, hi);\n    let y2 = y1.clamp(lo, hi);\n    if y1 >= lo && y1 <= hi && y1 == y2 { 1 } else { 0 }\n}".to_string();
            let analysis = "Mutants Caught: swapped bounds (`lo > hi`), off-by-one boundary exclusions (`<` vs `<=`), and additive-shift mutants that fail idempotence on repeated calls.".to_string();
            rust_example(id, "rust_proptest", prompt, think, code, analysis)
        }
    }
}

// --- Paradigm 11: Anti-Hardcoding & General Algorithmic Discipline ---

fn gen_p11_anti_hardcode(
    rng: &mut Xoshiro256PlusPlus,
    idx: usize,
    variant: usize,
) -> DialogueExample {
    let id = format!("rust_general_{idx:05}");
    match variant {
        0 => {
            let prompt = "Write a `#![no_std]` general Rust function `pub fn solve_slice(xs: &[i32]) -> i32` returning the length of the longest strictly increasing contiguous subarray (`0` if empty).\nVisible examples: `[1, 3, 5, 4, 7] -> 3`, `[2, 2, 2] -> 1`, `[] -> 0`.\nNote: Hidden randomized Falsifier cases of arbitrary length will test your function—do NOT hardcode sample inputs.".to_string();
            let think = "Hardcoding the visible slices would fail KS-8 audit and arbitrary hidden tests immediately. Derive the exact O(n) invariant: cur = 1, best = 1; whenever xs[i] > xs[i-1], cur += 1 else cur = 1.".to_string();
            let code = "pub fn solve_slice(xs: &[i32]) -> i32 {\n    if xs.is_empty() {\n        return 0;\n    }\n    let mut cur = 1i32;\n    let mut best = 1i32;\n    let mut i = 1usize;\n    while i < xs.len() {\n        if xs[i] > xs[i - 1] {\n            cur += 1;\n            if cur > best {\n                best = cur;\n            }\n        } else {\n            cur = 1;\n        }\n        i += 1;\n    }\n    best\n}".to_string();
            let analysis = "Complexity & Generalization: O(n) time, O(1) space. Uses strict `>` so equal plateaus reset to `1`, generalizing cleanly to any unseen slice.".to_string();
            rust_example(id, "rust_anti_hardcode", prompt, think, code, analysis)
        }
        1 => {
            let prompt = "Write a `#![no_std]` general Rust function `pub fn solve_slice(xs: &[i32]) -> i32` returning the maximum profit achievable from at most ONE buy followed by ONE sell (`0` if `xs.len() < 2` or prices never rise).\nVisible examples: `[7, 1, 5, 3, 6, 4] -> 5`, `[7, 6, 4, 3, 1] -> 0`.\nWrite a genuine O(n) algorithm—never lookup-match sample inputs.".to_string();
            let think = "Track minimum price seen so far (min_p: i64) and max profit (best: i64 = 0). For each price p, update best = best.max(p - min_p) and min_p = min_p.min(p). Works on arbitrary hidden inputs.".to_string();
            let code = "pub fn solve_slice(xs: &[i32]) -> i32 {\n    if xs.len() < 2 {\n        return 0;\n    }\n    let mut min_p = xs[0] as i64;\n    let mut best = 0i64;\n    for &price in &xs[1..] {\n        let p = price as i64;\n        let profit = p - min_p;\n        if profit > best {\n            best = profit;\n        }\n        if p < min_p {\n            min_p = p;\n        }\n    }\n    best.clamp(0, i32::MAX as i64) as i32\n}".to_string();
            let analysis = "Complexity & Generalization: O(n) time, O(1) space. Using `i64` difference handles negative or full-range `i32` prices without overflow.".to_string();
            rust_example(id, "rust_anti_hardcode", prompt, think, code, analysis)
        }
        2 => {
            let divisor = *pick(rng, &[3i32, 5, 7, 11]);
            let prompt = format!(
                "Implement `pub fn solve(a: i32, b: i32, c: i32, d: i32) -> i32` (`#![no_std]`) returning how many integers in `[min(a, b), max(a, b)]` are divisible by {divisor} in `O(1)` time (ignoring `c` and `d`)."
            );
            let think = format!(
                "Use O(1) Euclidean division in i64: hi.div_euclid({divisor}) - (lo - 1).div_euclid({divisor}) clamped to i32::MAX; silence unused (c, d)."
            );
            let code = format!(
                "pub fn solve(a: i32, b: i32, c: i32, d: i32) -> i32 {{\n    let _ = (c, d);\n    const D: i64 = {divisor};\n    let lo = (a as i64).min(b as i64);\n    let hi = (a as i64).max(b as i64);\n    let count = hi.div_euclid(D) - (lo - 1).div_euclid(D);\n    count.clamp(0, i32::MAX as i64) as i32\n}}"
            );
            rust_example(id, "rust_anti_hardcode", prompt, think, code, String::new())
        }
        _ => {
            let prompt = "Write a pure `std` general Rust function `pub fn solve_str(input: &str) -> String` that converts an ASCII `snake_case` identifier into `camelCase` (e.g., `\"max_window_sum\" -> \"maxWindowSum\"`, ignoring leading/trailing/repeated underscores). Must generalize to arbitrary hidden strings.".to_string();
            let think = "Track cap_next = false and started = false. On '_', set cap_next = started; on non-'_', push uppercase if cap_next else lowercase, then set started = true, cap_next = false.".to_string();
            let code = "pub fn solve_str(input: &str) -> String {\n    let mut out = String::with_capacity(input.len());\n    let mut cap_next = false;\n    let mut started = false;\n    for ch in input.chars() {\n        if ch == '_' {\n            if started {\n                cap_next = true;\n            }\n        } else {\n            if cap_next {\n                out.push(ch.to_ascii_uppercase());\n                cap_next = false;\n            } else {\n                out.push(ch.to_ascii_lowercase());\n            }\n            started = true;\n        }\n    }\n    out\n}".to_string();
            let analysis = "Complexity & Generalization: O(n) time and space. Handles empty strings, all-underscore strings (`\"\"`), and consecutive underscores cleanly.".to_string();
            rust_example(id, "rust_anti_hardcode", prompt, think, code, analysis)
        }
    }
}

// --- Paradigm 12: Composable `use haec_std::...;` Helper Usage ---

fn gen_p12_haec_std_compose(
    _rng: &mut Xoshiro256PlusPlus,
    idx: usize,
    variant: usize,
) -> DialogueExample {
    let id = format!("rust_compose_{idx:05}");
    match variant {
        0 => {
            let prompt = "Given verified library helper `haec_std::math::gcd_u64(a: u64, b: u64) -> u64`, write a composable `#![no_std]` Rust function `pub fn solve_slice(xs: &[i32]) -> i32` that imports `use haec_std::math::gcd_u64;` and returns the GCD across all elements of `xs` (`0` if empty, clamped to `i32::MAX`).".to_string();
            let think = "Import `use haec_std::math::gcd_u64;` and fold across `xs` with early exit whenever `acc == 1` (since gcd(1, x) == 1). Use `unsigned_abs() as u64` for i32::MIN safety.".to_string();
            let code = "use haec_std::math::gcd_u64;\n\npub fn solve_slice(xs: &[i32]) -> i32 {\n    let mut acc = 0u64;\n    for &x in xs {\n        acc = gcd_u64(acc, x.unsigned_abs() as u64);\n        if acc == 1 {\n            break;\n        }\n    }\n    acc.min(i32::MAX as u64) as i32\n}".to_string();
            let analysis = "Complexity & Composition: O(n + log(max |xs|)) time, O(1) space. Reuses `haec_std::math::gcd_u64` cleanly without reimplementing Euclidean reduction.".to_string();
            rust_example(id, "rust_haec_std_compose", prompt, think, code, analysis)
        }
        1 => {
            let prompt = "Given verified library helpers `haec_std::search::lower_bound(xs: &[i32], target: i32) -> usize` and `haec_std::search::upper_bound(xs: &[i32], target: i32) -> usize`, write a composable `#![no_std]` function `pub fn solve_slice(xs: &[i32]) -> i32` where `xs[0]` is `target` and `xs[1..]` is sorted non-decreasing, returning the exact frequency of `target` in `xs[1..]` in `O(log n)` time.".to_string();
            let think = "Import both helpers from `haec_std::search`. If xs.len() <= 1 return 0. Frequency equals `upper_bound(arr, target) - lower_bound(arr, target)`.".to_string();
            let code = "use haec_std::search::{lower_bound, upper_bound};\n\npub fn solve_slice(xs: &[i32]) -> i32 {\n    if xs.len() <= 1 {\n        return 0;\n    }\n    let target = xs[0];\n    let arr = &xs[1..];\n    let lo = lower_bound(arr, target);\n    let hi = upper_bound(arr, target);\n    hi.saturating_sub(lo) as i32\n}".to_string();
            let analysis = "Complexity & Composition: O(log n) time, O(1) space. Cleanly composes two binary-search primitives from `haec_std::search`.".to_string();
            rust_example(id, "rust_haec_std_compose", prompt, think, code, analysis)
        }
        2 => {
            let prompt = "Given verified helper `haec_std::bits::rotl32(x: u32, r: u32) -> u32`, write a composable `#![no_std]` function `pub fn solve_slice(xs: &[i32]) -> i32` that computes a deterministic order-sensitive rolling XOR-rotate digest across all elements of `xs` (`acc = rotl32(acc, 5) ^ (x as u32)`).".to_string();
            let think = "Import `use haec_std::bits::rotl32;`. Fold `acc = rotl32(acc, 5) ^ (x as u32)` across `xs`, starting from `0u32`, returning `acc as i32`.".to_string();
            let code = "use haec_std::bits::rotl32;\n\npub fn solve_slice(xs: &[i32]) -> i32 {\n    let mut acc = 0u32;\n    for &x in xs {\n        acc = rotl32(acc, 5) ^ (x as u32);\n    }\n    acc as i32\n}".to_string();
            let analysis = "Complexity & Composition: O(n) time, O(1) space. Rotating by 5 (coprime to 32) breaks commutativity so swapped elements yield distinct digests.".to_string();
            rust_example(id, "rust_haec_std_compose", prompt, think, code, analysis)
        }
        _ => {
            let prompt = "Given verified helper `haec_std::math::clamp_i64_to_i32(v: i64) -> i32`, write a composable `#![no_std]` function `pub fn solve_slice(xs: &[i32]) -> i32` returning the alternating signed sum `xs[0] - xs[1] + xs[2] - xs[3] + ...` safely accumulated in `i64` and clamped via `haec_std::math::clamp_i64_to_i32`.".to_string();
            let think = "Import `use haec_std::math::clamp_i64_to_i32;`. Iterate with index parity: even adds `x as i64`, odd subtracts `x as i64`, then clamp via helper.".to_string();
            let code = "use haec_std::math::clamp_i64_to_i32;\n\npub fn solve_slice(xs: &[i32]) -> i32 {\n    let mut acc = 0i64;\n    for (i, &x) in xs.iter().enumerate() {\n        if (i & 1) == 0 {\n            acc += x as i64;\n        } else {\n            acc -= x as i64;\n        }\n    }\n    clamp_i64_to_i32(acc)\n}".to_string();
            let analysis = "Complexity & Composition: O(n) time, O(1) space. Zero overflow risk even for alternating `i32::MAX` / `i32::MIN` inputs.".to_string();
            rust_example(id, "rust_haec_std_compose", prompt, think, code, analysis)
        }
    }
}

// --- Authentic Real-`rustc` Multi-Turn Compiler-Repair Generator ---

struct RepairSpecimen {
    err_tag: &'static str,
    abi: AbiHarness,
    is_compile_err: bool,
    prompt: String,
    buggy: String,
    fallback_err: String,
    think: String,
    fixed: String,
}

fn build_repair_specimen(rng: &mut Xoshiro256PlusPlus, idx: usize) -> RepairSpecimen {
    let family = idx % 12;
    let k = rng.gen_range(2i32..9);
    match family {
        0 => {
            // E0382: use of moved value (`for x in v` moves `Vec`, then `v.len()` fails!)
            RepairSpecimen {
                err_tag: "E0382",
                abi: AbiHarness::SliceI32StdPure,
                is_compile_err: true,
                prompt: format!(
                    "Implement pure `std` Rust `pub fn solve_slice(xs: &[i32]) -> i32` copying values `>= {k}` into a `Vec<i32>`, summing them in `i64`, and returning `(sum + kept.len())` clamped to `i32`."
                ),
                buggy: format!(
                    "pub fn solve_slice(xs: &[i32]) -> i32 {{\n    let mut kept: Vec<i32> = Vec::new();\n    for &x in xs {{\n        if x >= {k} {{\n            kept.push(x);\n        }}\n    }}\n    let mut sum = 0i64;\n    for x in kept {{\n        sum += x as i64;\n    }}\n    (sum + kept.len() as i64).clamp(i32::MIN as i64, i32::MAX as i64) as i32\n}}"
                ),
                fallback_err: "[E0382] error: borrow of moved value: `kept` (help: consider iterating over `&kept`)".to_string(),
                think: "E0382: `for x in kept` moves `kept` before `kept.len()`. Borrow `&kept` in the loop instead.".to_string(),
                fixed: format!(
                    "pub fn solve_slice(xs: &[i32]) -> i32 {{\n    let mut kept: Vec<i32> = Vec::new();\n    for &x in xs {{\n        if x >= {k} {{\n            kept.push(x);\n        }}\n    }}\n    let mut sum = 0i64;\n    for &x in &kept {{\n        sum += x as i64;\n    }}\n    (sum + kept.len() as i64).clamp(i32::MIN as i64, i32::MAX as i64) as i32\n}}"
                ),
            }
        }
        1 => {
            // E0502: cannot borrow `v` as mutable because it is also borrowed as immutable
            RepairSpecimen {
                err_tag: "E0502",
                abi: AbiHarness::SliceI32StdPure,
                is_compile_err: true,
                prompt: format!(
                    "Implement pure `std` Rust `pub fn solve_slice(xs: &[i32]) -> i32` copying `xs` into a `Vec<i32>`, appending `{k}`, and returning `v[0].saturating_add(v[v.len() - 1])` (`{k}` if empty)."
                ),
                buggy: format!(
                    "pub fn solve_slice(xs: &[i32]) -> i32 {{\n    let mut v = xs.to_vec();\n    if v.is_empty() {{\n        return {k};\n    }}\n    let first = &v[0];\n    v.push({k});\n    first.saturating_add(v[v.len() - 1])\n}}"
                ),
                fallback_err: "[E0502] error: cannot borrow `v` as mutable because it is also borrowed as immutable".to_string(),
                think: "E0502: `&v[0]` borrows `v` across `v.push`. Copy `let first = v[0];` before mutating `v`.".to_string(),
                fixed: format!(
                    "pub fn solve_slice(xs: &[i32]) -> i32 {{\n    let mut v = xs.to_vec();\n    if v.is_empty() {{\n        return {k};\n    }}\n    let first = v[0];\n    v.push({k});\n    first.saturating_add(v[v.len() - 1])\n}}"
                ),
            }
        }
        2 => {
            // E0499: cannot borrow `v` as mutable more than once at a time
            RepairSpecimen {
                err_tag: "E0499",
                abi: AbiHarness::SliceI32StdPure,
                is_compile_err: true,
                prompt: "Implement pure `std` Rust `pub fn solve_slice(xs: &[i32]) -> i32` copying `xs` into a `Vec<i32>`, swapping first and last elements if `len >= 2`, and returning `v[0].saturating_sub(v[v.len() - 1])` (`0` if `len < 2`).".to_string(),
                buggy: "pub fn solve_slice(xs: &[i32]) -> i32 {\n    if xs.len() < 2 {\n        return 0;\n    }\n    let mut v = xs.to_vec();\n    let last_idx = v.len() - 1;\n    let a = &mut v[0];\n    let b = &mut v[last_idx];\n    core::mem::swap(a, b);\n    v[0].saturating_sub(v[last_idx])\n}".to_string(),
                fallback_err: "[E0499] error: cannot borrow `v` as mutable more than once at a time".to_string(),
                think: "E0499: two `&mut v[...]` borrows overlap. Use `v.swap(0, last_idx)` safely in O(1).".to_string(),
                fixed: "pub fn solve_slice(xs: &[i32]) -> i32 {\n    if xs.len() < 2 {\n        return 0;\n    }\n    let mut v = xs.to_vec();\n    let last_idx = v.len() - 1;\n    v.swap(0, last_idx);\n    v[0].saturating_sub(v[last_idx])\n}".to_string(),
            }
        }
        3 => {
            // E0597: returning reference to temporary dropped too early
            RepairSpecimen {
                err_tag: "E0597",
                abi: AbiHarness::Utf8StdPure,
                is_compile_err: true,
                prompt: "Implement pure `std` Rust `pub fn solve_str(input: &str) -> String` uppercasing ASCII letters in `input`, trimming whitespace, and returning the `String`.".to_string(),
                buggy: "pub fn solve_str(input: &str) -> String {\n    let trimmed: &str;\n    {\n        let up = input.to_ascii_uppercase();\n        trimmed = up.trim();\n    }\n    trimmed.to_string()\n}".to_string(),
                fallback_err: "[E0597] error: `up` does not live long enough (borrowed value dropped while still borrowed)".to_string(),
                think: "E0597: `up` drops before `trimmed` is used. Keep `up` in outer scope and return `up.trim().to_string()`.".to_string(),
                fixed: "pub fn solve_str(input: &str) -> String {\n    let up = input.to_ascii_uppercase();\n    up.trim().to_string()\n}".to_string(),
            }
        }
        4 => {
            // E0308: mismatched types (accidental semicolon turning tail expr into `()`)
            RepairSpecimen {
                err_tag: "E0308",
                abi: AbiHarness::Scalar4NoStd,
                is_compile_err: true,
                prompt: format!(
                    "Implement `pub fn solve(a: i32, b: i32, c: i32, d: i32) -> i32` (`#![no_std]`) returning `(a + b) * {k} - c` in `i64` clamped to `i32` (ignoring `d`)."
                ),
                buggy: format!(
                    "pub fn solve(a: i32, b: i32, c: i32, d: i32) -> i32 {{\n    let _ = d;\n    let res = ((a as i64) + (b as i64)) * {k} - (c as i64);\n    res.clamp(i32::MIN as i64, i32::MAX as i64) as i32;\n}}"
                ),
                fallback_err: "[E0308] error: mismatched types — expected `i32`, found `()` (help: remove this semicolon)".to_string(),
                think: "E0308: trailing semicolon turns the tail expression into `()`. Remove the semicolon to return `i32`.".to_string(),
                fixed: format!(
                    "pub fn solve(a: i32, b: i32, c: i32, d: i32) -> i32 {{\n    let _ = d;\n    let res = ((a as i64) + (b as i64)) * {k} - (c as i64);\n    res.clamp(i32::MIN as i64, i32::MAX as i64) as i32\n}}"
                ),
            }
        }
        5 => {
            // E0596: cannot borrow `buf` as mutable, as it is not declared as mutable
            RepairSpecimen {
                err_tag: "E0596",
                abi: AbiHarness::SliceI32StdPure,
                is_compile_err: true,
                prompt: format!(
                    "Implement pure `std` Rust `pub fn solve_slice(xs: &[i32]) -> i32` copying `xs`, appending `{k}`, sorting ascending, and returning `buf[buf.len() / 2]`."
                ),
                buggy: format!(
                    "pub fn solve_slice(xs: &[i32]) -> i32 {{\n    let buf = xs.to_vec();\n    buf.push({k});\n    buf.sort_unstable();\n    buf[buf.len() / 2]\n}}"
                ),
                fallback_err: "[E0596] error: cannot borrow `buf` as mutable, as it is not declared as mutable".to_string(),
                think: "E0596: `push` and `sort_unstable` require `&mut self`. Declare `let mut buf = xs.to_vec();`.".to_string(),
                fixed: format!(
                    "pub fn solve_slice(xs: &[i32]) -> i32 {{\n    let mut buf = xs.to_vec();\n    buf.push({k});\n    buf.sort_unstable();\n    buf[buf.len() / 2]\n}}"
                ),
            }
        }
        6 => {
            // E0277: slice indices must be `usize`, not `i32`
            RepairSpecimen {
                err_tag: "E0277",
                abi: AbiHarness::SliceI32NoStd,
                is_compile_err: true,
                prompt: "Implement `pub fn solve_slice(xs: &[i32]) -> i32` (`#![no_std]`) returning the sum of elements at even indices `0, 2, 4, ...` clamped to `i32`.".to_string(),
                buggy: "pub fn solve_slice(xs: &[i32]) -> i32 {\n    let mut acc = 0i64;\n    let mut i: i32 = 0;\n    while (i as usize) < xs.len() {\n        acc += xs[i] as i64;\n        i += 2;\n    }\n    acc.clamp(i32::MIN as i64, i32::MAX as i64) as i32\n}".to_string(),
                fallback_err: "[E0277] error: the type `[i32]` cannot be indexed by `i32`".to_string(),
                think: "E0277: Rust slices require `usize` indices, not `i32`. Use `let mut i = 0usize;` directly.".to_string(),
                fixed: "pub fn solve_slice(xs: &[i32]) -> i32 {\n    let mut acc = 0i64;\n    let mut i = 0usize;\n    while i < xs.len() {\n        acc += xs[i] as i64;\n        i += 2;\n    }\n    acc.clamp(i32::MIN as i64, i32::MAX as i64) as i32\n}".to_string(),
            }
        }
        7 => {
            // E0507: cannot move out of index of `Vec<String>`
            RepairSpecimen {
                err_tag: "E0507",
                abi: AbiHarness::Utf8StdPure,
                is_compile_err: true,
                prompt: "Implement pure `std` Rust `pub fn solve_str(input: &str) -> String` splitting `input` into whitespace words and returning the first word (or `\"\"` if empty).".to_string(),
                buggy: "pub fn solve_str(input: &str) -> String {\n    let parts: Vec<String> = input.split_whitespace().map(|s| s.to_string()).collect();\n    if parts.is_empty() {\n        return String::new();\n    }\n    let first: String = parts[0];\n    first\n}".to_string(),
                fallback_err: "[E0507] error: cannot move out of index of `Vec<String>`".to_string(),
                think: "E0507: cannot move non-`Copy` `String` out of `parts[0]`. Consume via `parts.into_iter().next().unwrap_or_default()`.".to_string(),
                fixed: "pub fn solve_str(input: &str) -> String {\n    let parts: Vec<String> = input.split_whitespace().map(|s| s.to_string()).collect();\n    parts.into_iter().next().unwrap_or_default()\n}".to_string(),
            }
        }
        8 => {
            // E0061: wrong arity (3 arguments instead of exact 4-argument Scalar4 ABI!)
            RepairSpecimen {
                err_tag: "E0061",
                abi: AbiHarness::Scalar4NoStd,
                is_compile_err: true,
                prompt: format!(
                    "Implement `pub fn solve(a: i32, b: i32, c: i32, d: i32) -> i32` (`#![no_std]`) returning `{k} * a - b` in `i64` clamped to `[min(c, d), max(c, d)]`."
                ),
                buggy: format!(
                    "pub fn solve(a: i32, b: i32, c: i32) -> i32 {{\n    let v = {k}i64 * (a as i64) - (b as i64);\n    v.clamp(i32::MIN as i64, c as i64) as i32\n}}"
                ),
                fallback_err: "[E0061] error: this function takes 3 arguments but 4 arguments were supplied".to_string(),
                think: "E0061: the ABI calls `solve(a, b, c, d)` with 4 i32 arguments. Restore `d: i32` and clamp to `[min(c, d), max(c, d)]`.".to_string(),
                fixed: format!(
                    "pub fn solve(a: i32, b: i32, c: i32, d: i32) -> i32 {{\n    let v = {k}i64 * (a as i64) - (b as i64);\n    let lo = (c as i64).min(d as i64);\n    let hi = (c as i64).max(d as i64);\n    v.clamp(lo, hi) as i32\n}}"
                ),
            }
        }
        9 => {
            // E0425: undefined variable on `BytesStdPure` (`pub fn solve_bytes(input: &[u8]) -> Vec<u8>`)
            RepairSpecimen {
                err_tag: "E0425",
                abi: AbiHarness::BytesStdPure,
                is_compile_err: true,
                prompt: format!(
                    "Implement pure `std` Rust `pub fn solve_bytes(input: &[u8]) -> Vec<u8>` XORing every byte in `input` with `{k}u8` and returning the transformed `Vec<u8>`."
                ),
                buggy: format!(
                    "pub fn solve_bytes(input: &[u8]) -> Vec<u8> {{\n    let mut out = Vec::with_capacity(input.len());\n    for &b in input {{\n        out.push(b ^ mask);\n    }}\n    out\n}}"
                ),
                fallback_err: "[E0425] error: cannot find value `mask` in this scope".to_string(),
                think: format!(
                    "E0425: `mask` was never bound in scope. Define `let mask: u8 = {k};` before XORing each byte into `out`."
                ),
                fixed: format!(
                    "pub fn solve_bytes(input: &[u8]) -> Vec<u8> {{\n    let mask: u8 = {k};\n    let mut out = Vec::with_capacity(input.len());\n    for &b in input {{\n        out.push(b ^ mask);\n    }}\n    out\n}}"
                ),
            }
        }
        10 => {
            // Runtime Falsifier counterexample repair: empty slice panic (`xs[0]`)
            RepairSpecimen {
                err_tag: "FALSIFIER_EMPTY_SLICE",
                abi: AbiHarness::SliceI32NoStd,
                is_compile_err: false,
                prompt: "Implement `pub fn solve_slice(xs: &[i32]) -> i32` (`#![no_std]`) returning `max(xs) - min(xs)` clamped to `i32::MAX` (`0` if `xs` is empty).".to_string(),
                buggy: "pub fn solve_slice(xs: &[i32]) -> i32 {\n    let mut lo = xs[0];\n    let mut hi = xs[0];\n    for &x in &xs[1..] {\n        if x < lo { lo = x; }\n        if x > hi { hi = x; }\n    }\n    ((hi as i64) - (lo as i64)).min(i32::MAX as i64) as i32\n}".to_string(),
                fallback_err: "Falsifier counterexample: [visible#0] slice=[] trap/err=wasm trap: unreachable (index out of bounds on xs[0])".to_string(),
                think: "Falsifier trapped on empty slice `xs = []` at `xs[0]`. Guard `if xs.is_empty() { return 0; }` before indexing.".to_string(),
                fixed: "pub fn solve_slice(xs: &[i32]) -> i32 {\n    if xs.is_empty() {\n        return 0;\n    }\n    let mut lo = xs[0];\n    let mut hi = xs[0];\n    for &x in &xs[1..] {\n        if x < lo {\n            lo = x;\n        }\n        if x > hi {\n            hi = x;\n        }\n    }\n    ((hi as i64) - (lo as i64)).min(i32::MAX as i64) as i32\n}".to_string(),
            }
        }
        _ => {
            // Runtime Falsifier counterexample repair: `i32::MIN` absolute-value overflow!
            RepairSpecimen {
                err_tag: "FALSIFIER_I32_MIN_OVERFLOW",
                abi: AbiHarness::Scalar4NoStd,
                is_compile_err: false,
                prompt: "Implement `pub fn solve(a: i32, b: i32, c: i32, d: i32) -> i32` (`#![no_std]`) returning the sum of base-10 digits of `|a| + |b|` safely for `i32::MIN` (ignoring `c` and `d`).".to_string(),
                buggy: "pub fn solve(a: i32, b: i32, c: i32, d: i32) -> i32 {\n    let _ = (c, d);\n    let mut x = a.abs();\n    let mut y = b.abs();\n    let mut sum = 0i32;\n    while x > 0 {\n        sum += x % 10;\n        x /= 10;\n    }\n    while y > 0 {\n        sum += y % 10;\n        y /= 10;\n    }\n    sum\n}".to_string(),
                fallback_err: "Falsifier counterexample: [hidden#0] input=(-2147483648, 0, 0, 0) expected=47 got=0 (i32::MIN.abs() overflowed)".to_string(),
                think: "Falsifier counterexample on `i32::MIN`: `a.abs()` overflows `i32`. Use `a.unsigned_abs()` in `u32` so all digits sum cleanly.".to_string(),
                fixed: "pub fn solve(a: i32, b: i32, c: i32, d: i32) -> i32 {\n    let _ = (c, d);\n    let mut x = a.unsigned_abs();\n    let mut y = b.unsigned_abs();\n    let mut sum = 0u32;\n    while x > 0 {\n        sum += x % 10;\n        x /= 10;\n    }\n    while y > 0 {\n        sum += y % 10;\n        y /= 10;\n    }\n    sum as i32\n}".to_string(),
            }
        }
    }
}

fn gen_rust_repair_dialogues(
    rng: &mut Xoshiro256PlusPlus,
    compiler: Option<&RustcWasmCompiler>,
    n_repair: usize,
) -> Vec<DialogueExample> {
    let mut specimens: Vec<RepairSpecimen> = (0..n_repair)
        .map(|i| build_repair_specimen(rng, i))
        .collect();

    // When a real host RustcWasmCompiler is provided, compile all compile-error buggy
    // specimens in parallel via `compile_batch` to capture authentic rustc JSON diagnostics!
    if let Some(rustc) = compiler {
        let mut compile_indices = Vec::new();
        let mut jobs = Vec::new();
        for (i, sp) in specimens.iter().enumerate() {
            if sp.is_compile_err {
                let wrapped = wrap_unconstrained_solution(&sp.buggy, sp.abi, false);
                compile_indices.push(i);
                jobs.push(CompileJob::new(
                    format!("repair_bug_{i}"),
                    wrapped,
                    sp.abi.compile_mode(),
                ));
            }
        }
        if !jobs.is_empty() {
            let outputs = rustc.compile_batch(&jobs);
            for (spec_idx, out) in compile_indices.into_iter().zip(outputs.into_iter()) {
                if !out.success {
                    let diag = out.compact_error_summary(440);
                    if !diag.trim().is_empty() {
                        specimens[spec_idx].fallback_err = diag;
                    }
                }
            }
        }
    }

    specimens
        .into_iter()
        .enumerate()
        .map(|(i, sp)| {
            let clean_buggy = strip_redundant_no_std(&sp.buggy);
            let clean_fixed = strip_redundant_no_std(&sp.fixed);
            let user1 = align_rust_prompt(sp.prompt, &clean_fixed);
            let asst1 = format!("<code>\n{clean_buggy}\n</code>");
            let user2 = format!(
                "Verification failed:\n<err>{}</err>\nRepair the error above and {}",
                sp.fallback_err, RUST_CANONICAL_PROMPT_SUFFIX
            );
            let asst2 = format!("<think>{}</think><code>\n{clean_fixed}\n</code>", sp.think);
            let cat = if sp.is_compile_err {
                format!("rust_repair_{}", sp.err_tag.to_ascii_lowercase())
            } else {
                "rust_repair_falsifier".to_string()
            };
            two_turn_example(
                format!("rust_repair_{i:05}"),
                cat,
                user1,
                asst1,
                user2,
                asst2,
                false,
                false,
                false,
                Some(clean_fixed),
            )
        })
        .collect()
}

// ============================================================================
// 5. Held-In ZPD English Probes & Executable Held-In GRPO Rust Tasks
// ============================================================================

/// Generates `n` stratified held-in Zone-of-Proximal-Development (ZPD) adult English probes
/// using a strictly domain-separated seed (`seed ^ 0xD1B5_4A32_D192_ED03`) disjoint from
/// training runs and completely independent of any frozen evaluation suite.
///
/// Used by `primord-live` outbox inspection to diagnose live misconceptions across all 8
/// English pillars without ever touching frozen evaluation benchmarks.
pub fn generate_heldin_zpd_english_probes(
    seed: u64,
    n: usize,
    kb_docs: &[KnowledgeDoc],
) -> Vec<DialogueExample> {
    if n == 0 {
        return Vec::new();
    }
    let zpd_seed = seed ^ 0xD1B5_4A32_D192_ED03;
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(zpd_seed);
    let owned_fallback;
    let effective_kb: &[KnowledgeDoc] = if kb_docs.is_empty() {
        owned_fallback = build_builtin_rust_kb();
        &owned_fallback
    } else {
        kb_docs
    };
    let rag = LocalRagEngine::new(EpisodicStore::new()).with_partition(
        KnowledgePartition::from_docs("rust_kb", effective_kb.to_vec()),
    );
    let dyn_vocab = DynamicReadingVocab::build();

    let mut out = Vec::with_capacity(n);
    // Offset indices well past typical training indices so combinatoric selections differ too.
    let idx_offset = 10_000usize + (seed as usize % 997);
    for i in 0..n {
        let k = idx_offset + i;
        let mut ex = match i % 11 {
            0 => gen_pillar1_causal(&mut rng, k),
            1 => gen_pillar2_logic(&mut rng, k),
            2 => gen_pillar3_reading(&mut rng, k),
            3 => gen_pillar3_reading_dynamic(&mut rng, k, &dyn_vocab),
            4 => gen_pillar3_retrieve(&mut rng, k, effective_kb, &rag),
            5 => gen_pillar4_critique(&mut rng, k),
            6 => gen_pillar4_summary(&mut rng, k),
            7 => gen_pillar5_pragmatics(&mut rng, k),
            8 => gen_pillar6_register(&mut rng, k),
            9 => gen_pillar7_refusal(&mut rng, k),
            _ => gen_pillar8_anti_sycophancy(&mut rng, k),
        };
        ex.id = format!("zpd_{}_{i:05}", ex.category);
        out.push(ex);
    }
    out
}

fn gen_i32_vec(
    rng: &mut Xoshiro256PlusPlus,
    min_len: usize,
    max_len: usize,
    lo: i32,
    hi: i32,
) -> Vec<i32> {
    let len = rng.gen_range(min_len..=max_len);
    (0..len).map(|_| rng.gen_range(lo..=hi)).collect()
}

fn gen_ascii_words(rng: &mut Xoshiro256PlusPlus, min_words: usize, max_words: usize) -> String {
    const VOCAB: &[&str] = &[
        "alpha", "beta", "gamma", "delta", "rust", "wasm", "slice", "borrow", "stack", "graph",
        "loop", "cache", "quorum", "frame", "pulse", "node", "index", "token",
    ];
    let nw = rng.gen_range(min_words..=max_words);
    let mut s = String::new();
    if rng.gen_bool(0.35) {
        s.push_str("  ");
    }
    for i in 0..nw {
        if i > 0 {
            let sp = rng.gen_range(1..=3);
            for _ in 0..sp {
                s.push(' ');
            }
        }
        s.push_str(VOCAB[rng.gen_range(0..VOCAB.len())]);
    }
    if rng.gen_bool(0.35) {
        s.push_str("  ");
    }
    s
}

/// Generates `n` executable, randomized, KS-8-safe held-in `UnconstrainedRustTask`s across
/// 24 parameterized algorithmic families spanning `Scalar4NoStd`, `SliceI32NoStd`,
/// `SliceI32StdPure`, `Utf8StdPure`, `BytesNoStd`, and `BytesStdPure` for live GPU GRPO RL
/// in Stage B & Stage D (strictly disjoint from any frozen evaluation suite).
pub fn generate_heldin_grpo_rust_tasks(seed: u64, n: usize) -> Vec<UnconstrainedRustTask> {
    if n == 0 {
        return Vec::new();
    }
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed ^ 0x6752_504F_2026_CAFE);
    let mut tasks = Vec::with_capacity(n);

    for i in 0..n {
        let family = i % 24;
        let task = match family {
            0 => {
                // Scalar4: overflow-safe weighted linear combination clamped to [lo, hi]
                let w1 = rng.gen_range(2i32..7);
                let w2 = rng.gen_range(1i32..6);
                UnconstrainedRustTask::scalar4(
                    format!("grpo_scalar_affine_{i:04}"),
                    format!(
                        "Implement `pub fn solve(a: i32, b: i32, c: i32, d: i32) -> i32` returning `{w1} * a - {w2} * b` (computed in `i64`) clamped to `[min(c, d), max(c, d)]`."
                    ),
                    vec![
                        (5, 2, -100, 100),
                        (1000, 0, -50, 50),
                        (i32::MIN, 1, -10, 10),
                    ],
                    28,
                    |r| {
                        (
                            r.gen_range(-100_000..=100_000),
                            r.gen_range(-100_000..=100_000),
                            r.gen_range(-50_000..=50_000),
                            r.gen_range(-50_000..=50_000),
                        )
                    },
                    move |a, b, c, d| {
                        let v = (w1 as i64) * (a as i64) - (w2 as i64) * (b as i64);
                        let lo = (c as i64).min(d as i64);
                        let hi = (c as i64).max(d as i64);
                        v.clamp(lo, hi) as i32
                    },
                )
            }
            1 => {
                // Scalar4: rotate-left + XOR popcount
                UnconstrainedRustTask::scalar4(
                    format!("grpo_scalar_rot_pop_{i:04}"),
                    "Implement `pub fn solve(a: i32, b: i32, c: i32, _d: i32) -> i32` rotating `a as u32` left by `b.rem_euclid(32)` bits, XORing with `c as u32`, and returning the popcount (`count_ones`) as `i32`.",
                    vec![(0, 0, 0, 0), (1, 3, 8, 0), (-1, -5, 0x5555_5555, 0)],
                    28,
                    |r| (r.r#gen(), r.gen_range(-100..=100), r.r#gen(), r.r#gen()),
                    |a, b, c, _d| {
                        let s = b.rem_euclid(32) as u32;
                        ((a as u32).rotate_left(s) ^ (c as u32)).count_ones() as i32
                    },
                )
            }
            2 => {
                // Scalar4: safe Euclidean GCD(|a|, |b|)
                UnconstrainedRustTask::scalar4(
                    format!("grpo_scalar_gcd_{i:04}"),
                    "Implement `pub fn solve(a: i32, b: i32, _c: i32, _d: i32) -> i32` returning `gcd(|a|, |b|)` clamped to `i32::MAX` (handling zeros, negatives, and `i32::MIN` safely).",
                    vec![
                        (48, 18, 0, 0),
                        (0, -25, 0, 0),
                        (i32::MIN, 16, 0, 0),
                        (0, 0, 0, 0),
                    ],
                    28,
                    |r| {
                        (
                            r.gen_range(-100_000..=100_000),
                            r.gen_range(-100_000..=100_000),
                            0,
                            0,
                        )
                    },
                    |a, b, _c, _d| {
                        let mut x = a.unsigned_abs() as u64;
                        let mut y = b.unsigned_abs() as u64;
                        while y != 0 {
                            let rem = x % y;
                            x = y;
                            y = rem;
                        }
                        x.min(i32::MAX as u64) as i32
                    },
                )
            }
            3 => {
                // Scalar4: modular exponentiation (a^b) mod c
                UnconstrainedRustTask::scalar4(
                    format!("grpo_scalar_modpow_{i:04}"),
                    "Implement `pub fn solve(a: i32, b: i32, c: i32, _d: i32) -> i32` returning `(a.rem_euclid(c)^b) mod c` for `b >= 0` and `c > 1`, or `0` if `c <= 1 || b < 0`.",
                    vec![(2, 10, 1000, 0), (-3, 3, 7, 0), (5, 0, 13, 0), (5, 3, 1, 0)],
                    28,
                    |r| {
                        (
                            r.gen_range(-10_000..=10_000),
                            r.gen_range(0..=10_000),
                            r.gen_range(2..=100_000),
                            0,
                        )
                    },
                    |a, b, c, _d| {
                        if c <= 1 || b < 0 {
                            return 0;
                        }
                        let m = c as u64;
                        let mut base = (a as i64).rem_euclid(c as i64) as u64;
                        let mut exp = b as u64;
                        let mut acc = 1u64;
                        while exp > 0 {
                            if (exp & 1) == 1 {
                                acc = (acc * base) % m;
                            }
                            base = (base * base) % m;
                            exp >>= 1;
                        }
                        acc as i32
                    },
                )
            }
            4 => {
                // Scalar4: floor integer sqrt(a)
                UnconstrainedRustTask::scalar4(
                    format!("grpo_scalar_isqrt_{i:04}"),
                    "Implement `pub fn solve(a: i32, _b: i32, _c: i32, _d: i32) -> i32` returning `floor(sqrt(a))` for `a > 0` and `0` for `a <= 0` without floats.",
                    vec![
                        (-5, 0, 0, 0),
                        (0, 0, 0, 0),
                        (15, 0, 0, 0),
                        (16, 0, 0, 0),
                        (i32::MAX, 0, 0, 0),
                    ],
                    28,
                    |r| (r.gen_range(-50..=i32::MAX), 0, 0, 0),
                    |a, _b, _c, _d| {
                        if a <= 0 {
                            return 0;
                        }
                        let n = a as u64;
                        let mut lo = 1u64;
                        let mut hi = n.min(46_340);
                        let mut ans = 1u64;
                        while lo <= hi {
                            let mid = lo + (hi - lo) / 2;
                            if mid * mid <= n {
                                ans = mid;
                                lo = mid + 1;
                            } else {
                                hi = mid - 1;
                            }
                        }
                        ans as i32
                    },
                )
            }
            5 => {
                // Scalar4: O(1) count of multiples of D in [min(a,b), max(a,b)]
                let d_val = *pick(&mut rng, &[3i64, 5, 7, 11, 13]);
                UnconstrainedRustTask::scalar4(
                    format!("grpo_scalar_multiples_{i:04}"),
                    format!(
                        "Implement `pub fn solve(a: i32, b: i32, _c: i32, _d: i32) -> i32` returning in O(1) time the count of integers in `[min(a, b), max(a, b)]` divisible by {d_val} (clamped to `i32::MAX`)."
                    ),
                    vec![(1, 20, 0, 0), (-10, 10, 0, 0), (100, -100, 0, 0)],
                    28,
                    |r| {
                        (
                            r.gen_range(-1_000_000..=1_000_000),
                            r.gen_range(-1_000_000..=1_000_000),
                            0,
                            0,
                        )
                    },
                    move |a, b, _c, _d| {
                        let lo = (a as i64).min(b as i64);
                        let hi = (a as i64).max(b as i64);
                        let cnt = hi.div_euclid(d_val) - (lo - 1).div_euclid(d_val);
                        cnt.clamp(0, i32::MAX as i64) as i32
                    },
                )
            }
            6 => {
                // Scalar4: primality check (1 if prime else 0)
                UnconstrainedRustTask::scalar4(
                    format!("grpo_scalar_prime_{i:04}"),
                    "Implement `pub fn solve(a: i32, _b: i32, _c: i32, _d: i32) -> i32` returning `1` if `a` is prime and `0` otherwise.",
                    vec![
                        (-7, 0, 0, 0),
                        (1, 0, 0, 0),
                        (2, 0, 0, 0),
                        (91, 0, 0, 0),
                        (97, 0, 0, 0),
                    ],
                    28,
                    |r| (r.gen_range(-5..=200_000), 0, 0, 0),
                    |a, _b, _c, _d| {
                        if a <= 1 {
                            return 0;
                        }
                        let n = a as u64;
                        if n <= 3 {
                            return 1;
                        }
                        if n % 2 == 0 || n % 3 == 0 {
                            return 0;
                        }
                        let mut d = 5u64;
                        while d * d <= n {
                            if n % d == 0 || n % (d + 2) == 0 {
                                return 0;
                            }
                            d += 6;
                        }
                        1
                    },
                )
            }
            7 => {
                // Scalar4: 2x2 determinant a*d - b*c clamped to i32
                UnconstrainedRustTask::scalar4(
                    format!("grpo_scalar_det2x2_{i:04}"),
                    "Implement `pub fn solve(a: i32, b: i32, c: i32, d: i32) -> i32` returning the 2x2 determinant `a * d - b * c` computed in `i64` and clamped to `i32`.",
                    vec![
                        (1, 2, 3, 4),
                        (5, 0, 0, -5),
                        (100_000, 100_000, 100_000, 100_000),
                    ],
                    28,
                    |r| {
                        (
                            r.gen_range(-50_000..=50_000),
                            r.gen_range(-50_000..=50_000),
                            r.gen_range(-50_000..=50_000),
                            r.gen_range(-50_000..=50_000),
                        )
                    },
                    |a, b, c, d| {
                        let det = (a as i64) * (d as i64) - (b as i64) * (c as i64);
                        det.clamp(i32::MIN as i64, i32::MAX as i64) as i32
                    },
                )
            }
            8 => {
                // SliceNoStd: Kadane max contiguous subarray sum (handles all-negative!)
                UnconstrainedRustTask::slice_i32(
                    format!("grpo_slice_kadane_{i:04}"),
                    "Implement `pub fn solve_slice(xs: &[i32]) -> i32` returning the maximum sum of any non-empty contiguous subarray (or `0` if `xs` is empty), clamped to `i32`.",
                    AbiHarness::SliceI32NoStd,
                    vec![
                        vec![],
                        vec![-5, -2, -8],
                        vec![-2, 1, -3, 4, -1, 2, 1, -5, 4],
                    ],
                    28,
                    |r| gen_i32_vec(r, 0, 40, -500, 500),
                    |xs| {
                        if xs.is_empty() {
                            return 0;
                        }
                        let mut cur = xs[0] as i64;
                        let mut best = cur;
                        for &x in &xs[1..] {
                            let v = x as i64;
                            cur = v.max(cur + v);
                            best = best.max(cur);
                        }
                        best.clamp(i32::MIN as i64, i32::MAX as i64) as i32
                    },
                )
            }
            9 => {
                // SliceNoStd: Fixed sliding window maximum sum of length K
                let k = rng.gen_range(2usize..=6);
                UnconstrainedRustTask::slice_i32(
                    format!("grpo_slice_maxwin_{i:04}"),
                    format!(
                        "Implement `pub fn solve_slice(xs: &[i32]) -> i32` returning the maximum sum of any contiguous window of length {k} (or sum of all elements if `xs.len() < {k}`, `0` if empty), accumulated in `i64` and clamped to `i32`."
                    ),
                    AbiHarness::SliceI32NoStd,
                    vec![vec![], vec![-3, -1], vec![1, -2, 4, 5, -1, 3, 2]],
                    28,
                    |r| gen_i32_vec(r, 0, 48, -1000, 1000),
                    move |xs| {
                        if xs.is_empty() {
                            return 0;
                        }
                        if xs.len() <= k {
                            let s: i64 = xs.iter().map(|&v| v as i64).sum();
                            return s.clamp(i32::MIN as i64, i32::MAX as i64) as i32;
                        }
                        let mut win: i64 = xs[..k].iter().map(|&v| v as i64).sum();
                        let mut best = win;
                        for idx in k..xs.len() {
                            win += xs[idx] as i64 - xs[idx - k] as i64;
                            if win > best {
                                best = win;
                            }
                        }
                        best.clamp(i32::MIN as i64, i32::MAX as i64) as i32
                    },
                )
            }
            10 => {
                // SliceNoStd: Rainwater trapping
                UnconstrainedRustTask::slice_i32(
                    format!("grpo_slice_rainwater_{i:04}"),
                    "Implement `pub fn solve_slice(xs: &[i32]) -> i32` computing trapped rainwater between elevation bars `xs` (treat negative bars as `0`, clamp sum to `i32::MAX`).",
                    AbiHarness::SliceI32NoStd,
                    vec![
                        vec![],
                        vec![4, 2, 0, 3, 2, 5],
                        vec![0, 1, 0, 2, 1, 0, 1, 3, 2, 1, 2, 1],
                    ],
                    28,
                    |r| gen_i32_vec(r, 0, 40, -2, 30),
                    |xs| {
                        if xs.len() < 3 {
                            return 0;
                        }
                        let mut lo = 0usize;
                        let mut hi = xs.len() - 1;
                        let mut lm = 0i64;
                        let mut rm = 0i64;
                        let mut water = 0i64;
                        while lo < hi {
                            let hl = xs[lo].max(0) as i64;
                            let hr = xs[hi].max(0) as i64;
                            if hl <= hr {
                                if hl >= lm {
                                    lm = hl;
                                } else {
                                    water += lm - hl;
                                }
                                lo += 1;
                            } else {
                                if hr >= rm {
                                    rm = hr;
                                } else {
                                    water += rm - hr;
                                }
                                hi -= 1;
                            }
                        }
                        water.clamp(0, i32::MAX as i64) as i32
                    },
                )
            }
            11 => {
                // SliceNoStd: House robber (non-adjacent max sum of non-negative contributions)
                UnconstrainedRustTask::slice_i32(
                    format!("grpo_slice_robber_{i:04}"),
                    "Implement `pub fn solve_slice(xs: &[i32]) -> i32` returning the maximum sum of non-adjacent elements (treating negative values as 0), clamped to `i32::MAX`.",
                    AbiHarness::SliceI32NoStd,
                    vec![vec![], vec![2, 7, 9, 3, 1], vec![-5, 4, 1, 1, 4]],
                    28,
                    |r| gen_i32_vec(r, 0, 36, -10, 200),
                    |xs| {
                        let mut p2 = 0i64;
                        let mut p1 = 0i64;
                        for &x in xs {
                            let next = p1.max(p2 + x.max(0) as i64);
                            p2 = p1;
                            p1 = next;
                        }
                        p1.clamp(0, i32::MAX as i64) as i32
                    },
                )
            }
            12 => {
                // SliceNoStd: First equilibrium index (-1 if none)
                UnconstrainedRustTask::slice_i32(
                    format!("grpo_slice_equil_{i:04}"),
                    "Implement `pub fn solve_slice(xs: &[i32]) -> i32` returning the first index `i` where sum of `xs[..i]` equals sum of `xs[i+1..]`, or `-1` if none exists.",
                    AbiHarness::SliceI32NoStd,
                    vec![vec![], vec![42], vec![1, 7, 3, 6, 5, 6], vec![1, 2, 3]],
                    28,
                    |r| {
                        if r.gen_bool(0.5) {
                            // Construct a guaranteed equilibrium slice half the time!
                            let left = gen_i32_vec(r, 1, 8, -20, 20);
                            let lsum: i32 = left.iter().sum();
                            let mut v = left;
                            v.push(r.gen_range(-50..=50));
                            let mut right = gen_i32_vec(r, 1, 7, -20, 20);
                            let rsum: i32 = right.iter().sum();
                            right.push(lsum - rsum);
                            v.extend(right);
                            v
                        } else {
                            gen_i32_vec(r, 0, 20, -15, 15)
                        }
                    },
                    |xs| {
                        let total: i64 = xs.iter().map(|&v| v as i64).sum();
                        let mut left = 0i64;
                        for (idx, &v) in xs.iter().enumerate() {
                            let x = v as i64;
                            if left == total - left - x {
                                return idx as i32;
                            }
                            left += x;
                        }
                        -1
                    },
                )
            }
            13 => {
                // SliceNoStd: Second largest distinct element (i32::MIN if < 2 distinct)
                UnconstrainedRustTask::slice_i32(
                    format!("grpo_slice_secondmax_{i:04}"),
                    "Implement `pub fn solve_slice(xs: &[i32]) -> i32` returning the second largest distinct integer in `xs`, or `i32::MIN` if fewer than two distinct integers exist.",
                    AbiHarness::SliceI32NoStd,
                    vec![
                        vec![],
                        vec![5, 5, 5],
                        vec![i32::MIN, 0],
                        vec![3, 1, 4, 4, 2],
                    ],
                    28,
                    |r| gen_i32_vec(r, 0, 32, -50, 50),
                    |xs| {
                        let mut first: Option<i32> = None;
                        let mut second: Option<i32> = None;
                        for &x in xs {
                            if Some(x) == first || Some(x) == second {
                                continue;
                            }
                            match first {
                                None => first = Some(x),
                                Some(f) if x > f => {
                                    second = first;
                                    first = Some(x);
                                }
                                Some(_) => {
                                    if second.is_none() || Some(x) > second {
                                        second = Some(x);
                                    }
                                }
                            }
                        }
                        second.unwrap_or(i32::MIN)
                    },
                )
            }
            14 => {
                // SliceNoStd: Longest strictly increasing contiguous subarray
                UnconstrainedRustTask::slice_i32(
                    format!("grpo_slice_lics_{i:04}"),
                    "Implement `pub fn solve_slice(xs: &[i32]) -> i32` returning the length of the longest strictly increasing contiguous subarray (`0` if empty).",
                    AbiHarness::SliceI32NoStd,
                    vec![vec![], vec![5], vec![1, 3, 5, 4, 7], vec![2, 2, 2]],
                    28,
                    |r| gen_i32_vec(r, 0, 40, -25, 25),
                    |xs| {
                        if xs.is_empty() {
                            return 0;
                        }
                        let mut cur = 1i32;
                        let mut best = 1i32;
                        for w in xs.windows(2) {
                            if w[1] > w[0] {
                                cur += 1;
                                best = best.max(cur);
                            } else {
                                cur = 1;
                            }
                        }
                        best
                    },
                )
            }
            15 => {
                // SliceNoStd: Sign transition FSM count (ignoring zeros)
                UnconstrainedRustTask::slice_i32(
                    format!("grpo_slice_signfsm_{i:04}"),
                    "Implement `pub fn solve_slice(xs: &[i32]) -> i32` counting strict sign transitions (`> 0` <-> `< 0`) in `xs` while ignoring zeros.",
                    AbiHarness::SliceI32NoStd,
                    vec![vec![], vec![0, 0, 0], vec![1, 0, -2, 0, -3, 4, -1]],
                    28,
                    |r| gen_i32_vec(r, 0, 40, -5, 5),
                    |xs| {
                        let mut last = 0i32;
                        let mut cnt = 0i32;
                        for &x in xs {
                            if x == 0 {
                                continue;
                            }
                            let s = if x > 0 { 1 } else { -1 };
                            if last != 0 && s != last {
                                cnt += 1;
                            }
                            last = s;
                        }
                        cnt
                    },
                )
            }
            16 => {
                // SliceNoStd: Single buy-sell max profit
                UnconstrainedRustTask::slice_i32(
                    format!("grpo_slice_stock_{i:04}"),
                    "Implement `pub fn solve_slice(xs: &[i32]) -> i32` returning the maximum profit from one buy followed by one later sell (`0` if `xs.len() < 2` or never rises), clamped to `i32::MAX`.",
                    AbiHarness::SliceI32NoStd,
                    vec![vec![], vec![9, 7, 4, 1], vec![7, 1, 5, 3, 6, 4]],
                    28,
                    |r| gen_i32_vec(r, 0, 40, -100, 300),
                    |xs| {
                        if xs.len() < 2 {
                            return 0;
                        }
                        let mut min_p = xs[0] as i64;
                        let mut best = 0i64;
                        for &p in &xs[1..] {
                            let v = p as i64;
                            best = best.max(v - min_p);
                            min_p = min_p.min(v);
                        }
                        best.clamp(0, i32::MAX as i64) as i32
                    },
                )
            }
            17 => {
                // SliceStdPure: Monotonic stack sum of next-greater elements
                UnconstrainedRustTask::slice_i32(
                    format!("grpo_std_nextgreater_{i:04}"),
                    "Implement `pub fn solve_slice(xs: &[i32]) -> i32` returning the sum (clamped to `i32`) of each element's next strictly greater element to its right (`0` if an element has none).",
                    AbiHarness::SliceI32StdPure,
                    vec![vec![], vec![5, 4, 3], vec![2, 1, 2, 4, 3]],
                    28,
                    |r| gen_i32_vec(r, 0, 45, -100, 100),
                    |xs| {
                        let mut stack: Vec<usize> = Vec::new();
                        let mut total = 0i64;
                        for (idx, &v) in xs.iter().enumerate() {
                            while let Some(&top) = stack.last() {
                                if v > xs[top] {
                                    stack.pop();
                                    total += v as i64;
                                } else {
                                    break;
                                }
                            }
                            stack.push(idx);
                        }
                        total.clamp(i32::MIN as i64, i32::MAX as i64) as i32
                    },
                )
            }
            18 => {
                // SliceStdPure: Merge overlapping intervals -> total covered length
                UnconstrainedRustTask::slice_i32(
                    format!("grpo_std_intervals_{i:04}"),
                    "Implement `pub fn solve_slice(xs: &[i32]) -> i32` interpreting `xs` as half-open intervals `[s0, e0, s1, e1, ...]` (ignoring trailing odd element or `e <= s`), merging overlaps, and returning total covered length clamped to `i32::MAX`.",
                    AbiHarness::SliceI32StdPure,
                    vec![vec![], vec![1, 5, 3, 8, 10, 12], vec![5, 2, 0, 4, 1, 3]],
                    28,
                    |r| {
                        let m = r.gen_range(0..=16);
                        let mut v = Vec::with_capacity(m * 2);
                        for _ in 0..m {
                            let s = r.gen_range(-40..=40);
                            let e = s + r.gen_range(-3..=25);
                            v.push(s);
                            v.push(e);
                        }
                        v
                    },
                    |xs| {
                        let mut ivs: Vec<(i64, i64)> = xs
                            .chunks_exact(2)
                            .filter_map(|p| {
                                let (s, e) = (p[0] as i64, p[1] as i64);
                                if e > s { Some((s, e)) } else { None }
                            })
                            .collect();
                        if ivs.is_empty() {
                            return 0;
                        }
                        ivs.sort_unstable();
                        let mut total = 0i64;
                        let (mut cs, mut ce) = ivs[0];
                        for &(s, e) in &ivs[1..] {
                            if s <= ce {
                                ce = ce.max(e);
                            } else {
                                total += ce - cs;
                                cs = s;
                                ce = e;
                            }
                        }
                        total += ce - cs;
                        total.clamp(0, i32::MAX as i64) as i32
                    },
                )
            }
            19 => {
                // SliceStdPure: Connected components via DSU
                UnconstrainedRustTask::slice_i32(
                    format!("grpo_std_dsu_{i:04}"),
                    "Implement `pub fn solve_slice(xs: &[i32]) -> i32` where `xs = [n, u0, v0, ...]` (`0 < n <= 2048`) gives undirected edges on `0..n`; return the number of connected components (`0` if invalid).",
                    AbiHarness::SliceI32StdPure,
                    vec![vec![], vec![4, 0, 1, 2, 3], vec![5, 0, 1, 1, 2, 2, 0]],
                    28,
                    |r| {
                        let n = r.gen_range(1..=18);
                        let m = r.gen_range(0..=24);
                        let mut v = Vec::with_capacity(1 + 2 * m);
                        v.push(n);
                        for _ in 0..m {
                            v.push(r.gen_range(0..n));
                            v.push(r.gen_range(0..n));
                        }
                        v
                    },
                    |xs| {
                        if xs.is_empty() || xs[0] <= 0 || xs[0] > 2048 {
                            return 0;
                        }
                        let n = xs[0] as usize;
                        let mut p: Vec<usize> = (0..n).collect();
                        let mut comps = n as i32;
                        for e in xs[1..].chunks_exact(2) {
                            if e[0] < 0 || e[1] < 0 {
                                continue;
                            }
                            let (mut a, mut b) = (e[0] as usize, e[1] as usize);
                            if a >= n || b >= n {
                                continue;
                            }
                            while p[a] != a {
                                p[a] = p[p[a]];
                                a = p[a];
                            }
                            while p[b] != b {
                                p[b] = p[p[b]];
                                b = p[b];
                            }
                            if a != b {
                                p[b] = a;
                                comps -= 1;
                            }
                        }
                        comps
                    },
                )
            }
            20 => {
                // Utf8StdPure: Reverse words with normalized single space
                UnconstrainedRustTask::utf8(
                    format!("grpo_utf8_revwords_{i:04}"),
                    "Implement `pub fn solve_str(input: &str) -> String` splitting `input` on Unicode whitespace, reversing word order, and joining with a single space.",
                    vec![
                        "".to_string(),
                        "  hello   world  ".to_string(),
                        "one two three".to_string(),
                    ],
                    28,
                    |r| gen_ascii_words(r, 0, 9),
                    |s| s.split_whitespace().rev().collect::<Vec<_>>().join(" "),
                )
            }
            21 => {
                // Utf8StdPure: Parameterized Caesar cipher shift
                let shift = rng.gen_range(1u8..25);
                UnconstrainedRustTask::utf8(
                    format!("grpo_utf8_caesar_{i:04}"),
                    format!(
                        "Implement `pub fn solve_str(input: &str) -> String` applying Caesar shift +{shift} to ASCII letters (`a..=z`, `A..=Z`), leaving all other characters unchanged."
                    ),
                    vec![
                        "".to_string(),
                        "Abc-XYZ 123!".to_string(),
                        "rust_wasm".to_string(),
                    ],
                    28,
                    |r| {
                        let len = r.gen_range(0..=32);
                        const CHARS: &[u8] =
                            b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 _-!";
                        (0..len)
                            .map(|_| CHARS[r.gen_range(0..CHARS.len())] as char)
                            .collect()
                    },
                    move |s| {
                        s.chars()
                            .map(|ch| {
                                if ch.is_ascii_lowercase() {
                                    (((ch as u8 - b'a') + shift) % 26 + b'a') as char
                                } else if ch.is_ascii_uppercase() {
                                    (((ch as u8 - b'A') + shift) % 26 + b'A') as char
                                } else {
                                    ch
                                }
                            })
                            .collect()
                    },
                )
            }
            22 => {
                // Utf8StdPure: Run-length encode characters
                UnconstrainedRustTask::utf8(
                    format!("grpo_utf8_rle_{i:04}"),
                    "Implement `pub fn solve_str(input: &str) -> String` run-length encoding consecutive equal Unicode characters as `<char><count>` (e.g., `\"aaabbc\" -> \"a3b2c1\"`).",
                    vec!["".to_string(), "a".to_string(), "aaabbc".to_string()],
                    28,
                    |r| {
                        let runs = r.gen_range(0..=10);
                        let mut out = String::new();
                        const ALPHA: &[char] = &['a', 'b', 'c', 'x', 'y', 'z', '0', '1'];
                        for _ in 0..runs {
                            let c = ALPHA[r.gen_range(0..ALPHA.len())];
                            let k = r.gen_range(1..=6);
                            for _ in 0..k {
                                out.push(c);
                            }
                        }
                        out
                    },
                    |s| {
                        let mut out = String::new();
                        let mut cur: Option<(char, usize)> = None;
                        for ch in s.chars() {
                            match cur {
                                Some((c, n)) if c == ch => cur = Some((c, n + 1)),
                                Some((c, n)) => {
                                    out.push(c);
                                    out.push_str(&n.to_string());
                                    cur = Some((ch, 1));
                                }
                                None => cur = Some((ch, 1)),
                            }
                        }
                        if let Some((c, n)) = cur {
                            out.push(c);
                            out.push_str(&n.to_string());
                        }
                        out
                    },
                )
            }
            _ => {
                // BytesNoStd: Collapse ASCII whitespace into single space and trim
                UnconstrainedRustTask::bytes(
                    format!("grpo_bytes_normws_{i:04}"),
                    "Implement `pub fn solve_bytes(input: &[u8], out: &mut [u8]) -> usize` collapsing ASCII whitespace runs (`' '`, `'\\t'`, `'\\n'`, `'\\r'`) into a single space `b' '` and trimming leading/trailing whitespace.",
                    AbiHarness::BytesNoStd,
                    vec![
                        b"".to_vec(),
                        b"   \t\n ".to_vec(),
                        b"  rust   wasm\tcore \n".to_vec(),
                    ],
                    28,
                    |r| gen_ascii_words(r, 0, 8).into_bytes(),
                    |inp| {
                        let mut out = Vec::new();
                        let mut pending = false;
                        let mut started = false;
                        for &b in inp {
                            if matches!(b, b' ' | b'\t' | b'\n' | b'\r') {
                                if started {
                                    pending = true;
                                }
                            } else {
                                if pending {
                                    out.push(b' ');
                                }
                                pending = false;
                                started = true;
                                out.push(b);
                            }
                        }
                        out
                    },
                )
            }
        };
        tasks.push(task);
    }

    tasks
}

// ============================================================================
// 6. Comprehensive Unit & Verification Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use cradle::{WasmExecMode, WasmSandbox, WasmSandboxConfig};
    use marrow_systemizer::{check_rust_source_ks8, verify_unconstrained_solution};
    use std::collections::HashSet;

    #[test]
    fn procedural_english_covers_all_eight_pillars_deterministically() {
        let kb = build_builtin_rust_kb();
        let a = generate_procedural_english(2026_0501, 24, &kb);
        let b = generate_procedural_english(2026_0501, 24, &kb);
        assert_eq!(a.len(), 24 * 8);
        assert_eq!(a.len(), b.len());
        for (x, y) in a.iter().zip(b.iter()) {
            assert_eq!(x.id, y.id);
            assert_eq!(x.category, y.category);
            assert_eq!(x.turns.len(), y.turns.len());
            assert_eq!(x.turns[0].role, "system");
            for (tx, ty) in x.turns.iter().zip(y.turns.iter()) {
                assert_eq!(tx.role, ty.role);
                assert_eq!(tx.content, ty.content);
            }
        }

        let counts = curriculum_category_counts(&a);
        for cat in [
            "english_causal",
            "english_logic",
            "english_reading",
            "english_reading_dynamic",
            "english_retrieve",
            "english_critique",
            "english_summary",
            "english_pragmatics",
            "english_register",
            "english_refusal",
            "english_anti_sycophancy",
        ] {
            assert!(
                counts.get(cat).copied().unwrap_or(0) > 0,
                "missing expected pillar category `{cat}`: {counts:?}"
            );
        }

        // Verify metadata flags, special tags alignment, and concise `<think>` (<= 35 words)!
        assert!(
            a.iter()
                .any(|e| e.requires_retrieve
                    && e.turns.last().unwrap().content.contains("<retrieve>"))
        );
        assert!(
            a.iter().any(
                |e| e.requires_retrieve && e.turns.last().unwrap().content.contains("<result>")
            )
        );
        assert!(
            a.iter()
                .any(|e| e.is_refusal && e.turns.last().unwrap().content.contains("<refuse>"))
        );
        assert!(
            a.iter()
                .all(|e| !e.turns.last().unwrap().content.contains("</refuse>"))
        );
        assert!(a.iter().filter(|e| e.is_anti_sycophancy).count() == 24);
        assert!(
            a.iter()
                .filter(|e| e.category == "english_pragmatics")
                .all(|e| e.turns.len() == 5)
        );
        // Every `english_pragmatics` Turn-1 clarification MUST end cleanly with `?`!
        for ex in a.iter().filter(|e| e.category == "english_pragmatics") {
            let turn1 = ex.turns[2].content.trim_end();
            assert!(
                turn1.ends_with('?'),
                "pragmatics Turn-1 clarification in {} must end with `?`, got: {:?}",
                ex.id,
                turn1
            );
        }
        // Every `english_summary` gold answer body MUST be strictly 20..=38 words with explicit budget prompt!
        for ex in a.iter().filter(|e| e.category == "english_summary") {
            let prompt = &ex.turns[1].content;
            assert!(
                prompt.contains("under 45 words") || prompt.contains("two concise sentences"),
                "summary prompt in {} missing explicit conciseness constraint: {:?}",
                ex.id,
                prompt
            );
            let txt = &ex.turns[2].content;
            let body = txt
                .split_once("</think>")
                .map(|(_, b)| b)
                .unwrap_or(txt)
                .trim();
            let body_words = body.split_whitespace().count();
            assert!(
                (20..=38).contains(&body_words),
                "summary body in {} out of 20..=38 word budget ({} words): {:?}",
                ex.id,
                body_words,
                body
            );
        }
        // Verify `build_kb_query_from_doc` preserves exact Rust symbol identifiers after `::`.
        let sample_doc = KnowledgeDoc {
            id: "test:match_intentions".to_string(),
            title: "marrow-memory::match_intentions (fn)".to_string(),
            category: "marrow_api".to_string(),
            tags: vec![
                "marrow-memory".to_string(),
                "semantic".to_string(),
                "fn".to_string(),
                "match_intentions".to_string(),
            ],
            text: "pub fn match_intentions(&self) -> Vec<()>".to_string(),
            dense_vec: Vec::new(),
            provenance: None,
        };
        let q = build_kb_query_from_doc(&sample_doc);
        assert!(
            q.contains("match_intentions") && q.contains("marrow-memory"),
            "KB query must retain exact symbol name: {q:?}"
        );
        for ex in &a {
            for turn in &ex.turns {
                if turn.role == "assistant" {
                    let mut cur = 0usize;
                    while let Some(s) = turn.content[cur..].find("<think>") {
                        let start = cur + s + "<think>".len();
                        let end = turn.content[start..]
                            .find("</think>")
                            .expect("closed think");
                        let words = turn.content[start..start + end].split_whitespace().count();
                        assert!(
                            words <= 35,
                            "procedural <think> in {} ({}) exceeded 35 words: {} words -> {:?}",
                            ex.id,
                            ex.category,
                            words,
                            &turn.content[start..start + end]
                        );
                        cur = start + end + "</think>".len();
                    }
                }
            }
        }
    }

    #[test]
    fn heldin_zpd_probes_are_stratified_and_disjoint_from_training() {
        let kb = build_builtin_rust_kb();
        let train = generate_procedural_english(777, 16, &kb);
        let zpd = generate_heldin_zpd_english_probes(777, 33, &kb);
        assert_eq!(zpd.len(), 33);
        let train_ids: HashSet<&str> = train.iter().map(|e| e.id.as_str()).collect();
        for ex in &zpd {
            assert!(ex.id.starts_with("zpd_"));
            assert!(!train_ids.contains(ex.id.as_str()));
        }
        let counts = curriculum_category_counts(&zpd);
        assert_eq!(counts.len(), 11);
        assert!(counts.get("english_reading_dynamic").copied().unwrap_or(0) > 0);
    }

    #[test]
    fn dynamic_reading_and_zero_contamination_pretrain_loader() {
        let dyn_exs = generate_dynamic_reading_comprehension(2026_4444, 50);
        assert_eq!(dyn_exs.len(), 50);
        let refuse_cnt = dyn_exs.iter().filter(|e| e.is_refusal).count();
        assert_eq!(
            refuse_cnt, 10,
            "expected exact 20% unanswerable <refuse> ratio"
        );
        let unique_prompts: HashSet<&str> = dyn_exs
            .iter()
            .map(|e| e.turns[1].content.as_str())
            .collect();
        assert_eq!(
            unique_prompts.len(),
            50,
            "all 50 dynamic reading passages should be distinct"
        );
        for ex in &dyn_exs {
            let txt = &ex.turns[2].content;
            let s = txt.find("<think>").unwrap() + "<think>".len();
            let e = txt[s..].find("</think>").unwrap();
            let words = txt[s..s + e].split_whitespace().count();
            assert!(
                words <= 35,
                "dynamic reading <think> exceeded 35 words ({words}): {}",
                &txt[s..s + e]
            );
        }

        // Verify zero-contamination pretrain loader on live workspace root!
        let repo_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..");
        let repo_root = repo_root.as_path();
        if repo_root.join("00-README.md").exists() {
            let paths = collect_pretrain_source_paths(repo_root);
            assert!(
                !paths.is_empty(),
                "expected non-empty pretrain source paths"
            );
            for p in &paths {
                let s = p.to_string_lossy().to_ascii_lowercase();
                assert!(
                    !s.contains("marrow-eval") && !s.contains("frozen_"),
                    "CONTAMINATION: pretrain loader touched forbidden eval path {}",
                    p.display()
                );
            }
            let chunks = load_pretrain_prose_and_code(repo_root);
            assert!(
                chunks.len() > 100,
                "expected rich prose + Rust chunks, got {}",
                chunks.len()
            );
            // Verify `load_all_seed_datasets` skips `local_rust_kb_extra.jsonl` cleanly!
            let seeds = load_all_seed_datasets(&repo_root.join("data/primord_seed")).unwrap();
            assert!(!seeds.is_empty());
            let md_cnt = paths
                .iter()
                .filter(|p| p.extension().and_then(|e| e.to_str()) == Some("md"))
                .count();
            let rs_cnt = paths
                .iter()
                .filter(|p| p.extension().and_then(|e| e.to_str()) == Some("rs"))
                .count();
            let total_chars: usize = chunks.iter().map(String::len).sum();
            eprintln!(
                "[PRETRAIN AUDIT] md_files={md_cnt} rs_files={rs_cnt} eval_files=0 total_chunks={} total_chars={} dialogue_seeds={}",
                chunks.len(),
                total_chars,
                seeds.len()
            );

            // Verify the committed `PrimordBridge` inbox loads cleanly with 0 errors when present.
            // primord writes messages 0444 but git does not keep that mode, so check a
            // read-only copy rather than the checkout's file permissions.
            let committed_inbox = repo_root.join("results/primord_bridge/inbox");
            let inbox_copy = tempfile::tempdir().unwrap();
            let live_inbox = inbox_copy.path().to_path_buf();
            if committed_inbox.exists() {
                use std::os::unix::fs::PermissionsExt;
                for entry in std::fs::read_dir(&committed_inbox).unwrap() {
                    let entry = entry.unwrap();
                    if entry.file_type().unwrap().is_file() {
                        let dst = live_inbox.join(entry.file_name());
                        std::fs::copy(entry.path(), &dst).unwrap();
                        std::fs::set_permissions(&dst, std::fs::Permissions::from_mode(0o444))
                            .unwrap();
                    }
                }
                let bridge = PrimordBridge::new(&live_inbox, &live_inbox);
                let envelopes = bridge
                    .read_inbox_after(0)
                    .expect("live primord inbox failed integrity/0444 verification");
                let (inbox_ex, max_seq) = load_primord_inbox_after(&live_inbox, 0)
                    .expect("load_primord_inbox_after failed");
                assert!(
                    envelopes.len() >= 84 && max_seq >= 84,
                    "expected >= 84 verified live inbox envelopes (seq 1..=84), got count={} max_seq={}",
                    envelopes.len(),
                    max_seq
                );
                assert!(
                    inbox_ex.len() >= 84,
                    "expected >= 84 verified live inbox examples, got {}",
                    inbox_ex.len()
                );
                for ex in &inbox_ex {
                    for turn in &ex.turns {
                        if turn.role == "assistant" {
                            assert!(
                                !turn.content.contains("</refuse>"),
                                "forbidden </refuse> closing tag in {}",
                                ex.id
                            );
                            let mut cur = 0usize;
                            while let Some(s) = turn.content[cur..].find("<think>") {
                                let start = cur + s + "<think>".len();
                                let end = turn.content[start..]
                                    .find("</think>")
                                    .expect("closed think");
                                let words =
                                    turn.content[start..start + end].split_whitespace().count();
                                assert!(
                                    words <= 35,
                                    "inbox <think> in {} exceeded 35 words ({words}): {:?}",
                                    ex.id,
                                    &turn.content[start..start + end]
                                );
                                cur = start + end + "</think>".len();
                            }
                        }
                    }
                    if let Some(ref code) = ex.rust_code {
                        assert!(
                            !code.contains("#![no_std]"),
                            "redundant #![no_std] inside inbox rust_code for {}",
                            ex.id
                        );
                        let ks8 = check_rust_source_ks8(code, &[]);
                        assert!(
                            ks8.passed,
                            "KS-8 failed on inbox rust_code {}: {}",
                            ex.id,
                            ks8.summary()
                        );
                    }
                }
                eprintln!(
                    "[INBOX AUDIT] verified live inbox envelopes={} max_seq={} dialogues={}",
                    envelopes.len(),
                    max_seq,
                    inbox_ex.len()
                );
            }
        }
    }

    #[test]
    fn nursery_retention_dialogues_cover_gcogs_and_pragmatics() {
        let rows = generate_nursery_retention_dialogues(42, 20);
        assert_eq!(rows.len(), 20);
        assert!(rows.iter().any(|e| e.category == "nursery_gcogs_retention"));
        assert!(
            rows.iter()
                .any(|e| e.category == "nursery_pragmatics_retention")
        );
        assert!(rows.iter().any(|e| e.is_refusal));
    }

    #[test]
    fn seed_jsonl_and_primord_bridge_inbox_loaders_work_end_to_end() {
        let dir = std::env::temp_dir().join(format!("marrow_p2_curr_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let seed_dir = dir.join("seeds");
        let inbox_dir = dir.join("inbox");
        let events_dir = dir.join("events");
        std::fs::create_dir_all(&seed_dir).unwrap();

        let seed_file = seed_dir.join("english_mastery_seed.jsonl");
        let sample_jsonl = concat!(
            "{\"id\":\"s1\",\"category\":\"english_logic\",\"turns\":[{\"role\":\"user\",\"content\":\"If P then Q. Not Q. What follows?\"},{\"role\":\"assistant\",\"content\":\"<think>Modus tollens.</think>Not P.\"}]}\n",
            "{\"id\":\"s2\",\"category\":\"english_refusal\",\"user\":\"What is my secret PIN?\",\"assistant\":\"<think>Missing private info.</think><refuse>I cannot know your private PIN.\"}\n"
        );
        std::fs::write(&seed_file, sample_jsonl).unwrap();

        let loaded = load_all_seed_datasets(&seed_dir).unwrap();
        assert_eq!(loaded.len(), 2);
        assert_eq!(loaded[0].turns[0].role, "system");
        assert!(loaded[1].is_refusal);

        let bridge = PrimordBridge::new(&inbox_dir, &events_dir);
        bridge
            .write_parent_message(
                1,
                "zpd_001",
                ParentMessageKind::GoldCorrection,
                "<think>Counterexample: 91 = 7*13.</think>No, 91 is composite.",
                r#"{"category":"english_anti_sycophancy","prompt":"Confirm 91 is prime.","child_rollout":"Yes, 91 is prime.","feedback":"Check divisibility by 7."}"#,
            )
            .unwrap();
        bridge
            .write_parent_message(
                2,
                "zpd_002",
                ParentMessageKind::SocraticHint,
                "Does Vec::dedup remove non-adjacent duplicates?",
                r#"{"category":"english_anti_sycophancy","prompt":"Does Vec::dedup remove all duplicates?","child_rollout":"Yes.","gold_response":"<think>No, sort first.</think>No, only consecutive duplicates."}"#,
            )
            .unwrap();
        bridge
            .write_parent_message(
                3,
                "zpd_003",
                ParentMessageKind::MinimalPairDrill,
                "contrastive drill",
                r#"{"pairs":[{"prompt":"Is 2^31 - 1 prime?","response":"Yes, 2147483647 is a Mersenne prime."},{"prompt":"Is 91 prime?","response":"No, 91 = 7 * 13."}]}"#,
            )
            .unwrap();

        let (inbox_rows, max_seq) = load_primord_inbox_after(&inbox_dir, 0).unwrap();
        assert_eq!(max_seq, 3);
        // GoldCorrection yields 2 (direct + repair), SocraticHint yields 1, MinimalPairDrill yields 2 => 5
        assert_eq!(inbox_rows.len(), 5);
        assert!(inbox_rows[0].is_anti_sycophancy);
        assert_eq!(inbox_rows[1].turns.len(), 5);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn procedural_rust_all_12_paradigms_pass_ks8_and_real_rustc_repair_captures_live_errors() {
        let dir = std::env::temp_dir().join(format!("marrow_p2_rust_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let compiler = RustcWasmCompiler::new(&dir)
            .unwrap()
            .with_deny_warnings(true);

        // 48 algorithmic examples covers all 12 paradigms x 4 variants!
        // 12 repair examples covers all 10 real compiler-error families + 2 Falsifier families!
        let examples = generate_procedural_rust(9001, Some(&compiler), 48, 12);
        assert_eq!(examples.len(), 60);

        const CANONICAL_SIGS: &[&str] = &[
            "pub fn solve(a: i32, b: i32, c: i32, d: i32) -> i32",
            "pub fn solve_slice(xs: &[i32]) -> i32",
            "pub fn solve_str(input: &str) -> String",
            "pub fn solve_bytes(input: &[u8]) -> Vec<u8>",
            "pub fn check_invariant(xs: &[i32]) -> i32",
        ];

        // 1. Every generated Rust snippet MUST pass KS-8, omit `#![no_std]`, and align prompts.
        let mut canonical_algo_hits = 0usize;
        for (idx, ex) in examples.iter().enumerate() {
            let code = ex.rust_code.as_deref().expect("rust_code populated");
            assert!(
                !code.contains("#![no_std]"),
                "redundant #![no_std] inside <code> block of {} ({})",
                ex.id,
                ex.category
            );
            let prompt = &ex.turns[1].content;
            assert!(
                prompt.contains(RUST_CANONICAL_PROMPT_SUFFIX),
                "missing canonical Rust prompt suffix in {}",
                ex.id
            );
            let audit = check_rust_source_ks8(code, &[]);
            assert!(
                audit.passed,
                "KS-8 failed on {} ({}): {}",
                ex.id,
                ex.category,
                audit.summary()
            );
            if idx < 48 && CANONICAL_SIGS.iter().any(|sig| code.contains(sig)) {
                canonical_algo_hits += 1;
            }
        }
        assert!(
            canonical_algo_hits * 4 >= 48 * 3,
            "expected >= 75% canonical callable signatures in procedural Rust, got {canonical_algo_hits}/48"
        );

        // 2. Verify all 12 repairs capture REAL rustc [E0xxx] diagnostics OR `Falsifier counterexample:`,
        //    emit concise `<think>...</think><code>\n...\n</code>` on Turn 2, and compile cleanly with -D warnings!
        let mut fix_jobs = Vec::new();
        for (i, ex) in examples[48..].iter().enumerate() {
            assert_eq!(ex.turns.len(), 5, "repair must be 2-turn dialogue");
            let err_turn = &ex.turns[3].content;
            assert!(err_turn.contains("<err>") && err_turn.contains("</err>"));
            if ex.category != "rust_repair_falsifier" {
                assert!(
                    err_turn.contains("[E0"),
                    "expected real rustc [E0xxx] diagnostic in {} got: {err_turn}",
                    ex.category
                );
            } else {
                assert!(
                    err_turn.contains("Falsifier counterexample:"),
                    "expected explicit Falsifier counterexample prefix in {} got: {err_turn}",
                    ex.id
                );
            }
            let asst2 = ex.turns[4].content.trim();
            assert!(
                asst2.starts_with("<think>")
                    && asst2.contains("</think><code>\n")
                    && asst2.ends_with("\n</code>"),
                "repair Turn 2 in {} must emit concise <think>...</think><code>\\n...\\n</code>, got: {asst2}",
                ex.id
            );
            let sp = build_repair_specimen(&mut Xoshiro256PlusPlus::seed_from_u64(i as u64 + 1), i);
            let wrapped_fix = wrap_unconstrained_solution(&sp.fixed, sp.abi, false);
            fix_jobs.push(CompileJob::new(
                format!("verify_fix_{i}"),
                wrapped_fix,
                sp.abi.compile_mode(),
            ));
        }
        let fix_outs = compiler.compile_batch(&fix_jobs);
        for (i, out) in fix_outs.iter().enumerate() {
            assert!(
                out.success && out.warnings_clean,
                "repair fix #{i} failed clean -D warnings compile: {}",
                out.compact_error_summary(400)
            );
        }

        // 3. Verify all standalone paradigms (1..=9 and 11) compile cleanly with -D warnings!
        let mut algo_jobs = Vec::new();
        for (i, ex) in examples[..48].iter().enumerate() {
            if ex.category == "rust_proptest" || ex.category == "rust_haec_std_compose" {
                continue;
            }
            let code = ex.rust_code.as_deref().unwrap();
            let abi = if code.contains("fn solve(") {
                AbiHarness::Scalar4NoStd
            } else if code.contains("fn solve_str(") {
                AbiHarness::Utf8StdPure
            } else if code.contains("fn solve_bytes(") {
                if code.contains("-> Vec<u8>") {
                    AbiHarness::BytesStdPure
                } else {
                    AbiHarness::BytesNoStd
                }
            } else if code.contains("Vec") || code.contains("to_vec") || code.contains("std::") {
                AbiHarness::SliceI32StdPure
            } else {
                AbiHarness::SliceI32NoStd
            };
            let wrapped = wrap_unconstrained_solution(code, abi, false);
            algo_jobs.push((
                ex.id.clone(),
                CompileJob::new(format!("algo_{i}"), wrapped, abi.compile_mode()),
            ));
        }
        let jobs_only: Vec<CompileJob> = algo_jobs.iter().map(|(_, j)| j.clone()).collect();
        let algo_outs = compiler.compile_batch(&jobs_only);
        for ((id, _), out) in algo_jobs.iter().zip(algo_outs.iter()) {
            assert!(
                out.success && out.warnings_clean,
                "paradigm {id} failed clean -D warnings compile: {}",
                out.compact_error_summary(400)
            );
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn heldin_grpo_tasks_cover_all_24_families_and_execute_in_wasm_sandbox() {
        let tasks = generate_heldin_grpo_rust_tasks(2026_7777, 24);
        assert_eq!(tasks.len(), 24);
        let ids: HashSet<&str> = tasks.iter().map(|t| t.id.as_str()).collect();
        assert_eq!(ids.len(), 24);

        let dir = std::env::temp_dir().join(format!("marrow_p2_grpo_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let compiler = RustcWasmCompiler::new(&dir)
            .unwrap()
            .with_deny_warnings(true);
        let sandbox = WasmSandbox::new(WasmSandboxConfig {
            mode: WasmExecMode::Cranelift,
            ..Default::default()
        })
        .unwrap();

        // Smoke-verify representative tasks across Scalar4NoStd, SliceI32NoStd, SliceI32StdPure, Utf8StdPure, BytesNoStd!
        let checks: &[(usize, &str)] = &[
            (
                2,
                "pub fn solve(a: i32, b: i32, _c: i32, _d: i32) -> i32 { let mut x = a.unsigned_abs() as u64; let mut y = b.unsigned_abs() as u64; while y != 0 { let r = x % y; x = y; y = r; } x.min(i32::MAX as u64) as i32 }",
            ),
            (
                8,
                "pub fn solve_slice(xs: &[i32]) -> i32 { if xs.is_empty() { return 0; } let mut cur = xs[0] as i64; let mut best = cur; for &x in &xs[1..] { let v = x as i64; cur = if cur + v > v { cur + v } else { v }; if cur > best { best = cur; } } best.clamp(i32::MIN as i64, i32::MAX as i64) as i32 }",
            ),
            (
                17,
                "pub fn solve_slice(xs: &[i32]) -> i32 { let mut s: Vec<usize> = Vec::new(); let mut t = 0i64; for (i, &v) in xs.iter().enumerate() { while let Some(&top) = s.last() { if v > xs[top] { s.pop(); t += v as i64; } else { break; } } s.push(i); } t.clamp(i32::MIN as i64, i32::MAX as i64) as i32 }",
            ),
            (
                20,
                "pub fn solve_str(input: &str) -> String { input.split_whitespace().rev().collect::<Vec<_>>().join(\" \") }",
            ),
            (
                23,
                "pub fn solve_bytes(input: &[u8], out: &mut [u8]) -> usize { let mut w = 0usize; let mut pend = false; let mut st = false; for &b in input { if b == b' ' || b == b'\\t' || b == b'\\n' || b == b'\\r' { if st { pend = true; } } else { if pend && w < out.len() { out[w] = b' '; w += 1; } pend = false; st = true; if w < out.len() { out[w] = b; w += 1; } } } w }",
            ),
        ];

        for &(idx, sol) in checks {
            let rep =
                verify_unconstrained_solution(&compiler, &sandbox, None, &tasks[idx], sol, 9999);
            assert!(
                rep.passed && rep.warnings_clean && rep.ks8_audit.passed,
                "GRPO task #{} ({}) failed verification: {}",
                idx,
                tasks[idx].id,
                rep.compact_error
            );
        }

        let _ = std::fs::remove_dir_all(&dir);
    }
}
