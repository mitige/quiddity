//! Frontier-authored JSONL seed datasets and containment-verified `PrimordBridge`
//! `primord_inbox/` on-policy GKD corrections.

use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

use anyhow::{Context, Result};
use console::bridge::{ParentEnvelope, ParentMessageKind, PrimordBridge};
use serde::Deserialize;

use crate::builders::{assistant_turn, sys_turn, user_turn};
use crate::{DialogueExample, DialogueTurn, extract_code_block};

#[derive(Debug, Deserialize)]
pub(crate) struct RawTurn {
    role: String,
    content: String,
}

#[derive(Debug, Deserialize)]
pub(crate) struct RawSeedRecord {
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

pub(crate) fn normalize_dialogue_example(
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

#[derive(Debug, Default, Deserialize)]
pub(crate) struct InboxMetaPayload {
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
pub(crate) struct MinimalPairEntry {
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
pub(crate) fn convert_parent_envelope(env: &ParentEnvelope) -> Vec<DialogueExample> {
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
                            crate::builders::assistant_masked_turn(child_out),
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
                            crate::builders::assistant_masked_turn(child_out),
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
                        crate::builders::assistant_masked_turn(child_out),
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
