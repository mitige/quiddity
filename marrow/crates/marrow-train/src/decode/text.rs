//! Code-block extraction and `<think>`/`<retrieve>`/`<refuse>` tag parsing of decoded text.

use marrow_token::{ByteBpeTokenizer, EOS_ID, EOT_ID, PAD_ID, REFUSE_ID};

use crate::DecodeOutcome;

/// Extracts Rust source code cleanly from `<code>...</code>` (preferred) or markdown fenced
/// ```` ```rust ... ``` ```` / ```` ``` ... ``` ```` blocks, ignoring scratchpad `<think>...</think>`
/// unless no code appears outside `<think>`.
pub fn extract_rust_code_block(text: &str) -> Option<String> {
    let without_think = strip_tag_spans(text, "<think>", "</think>");
    if let Some(code) = extract_code_inner(&without_think) {
        return Some(code);
    }
    extract_code_inner(text)
}

pub(crate) fn extract_code_inner(text: &str) -> Option<String> {
    // 1. Prefer native `<code>...</code>` tags (take the last complete block if multiple exist).
    let mut best_tagged: Option<&str> = None;
    let mut search_from = 0usize;
    while let Some(rel_start) = text[search_from..].find("<code>") {
        let body_start = search_from + rel_start + "<code>".len();
        if let Some(rel_end) = text[body_start..].find("</code>") {
            let body = text[body_start..body_start + rel_end].trim();
            if !body.is_empty() {
                best_tagged = Some(body);
            }
            search_from = body_start + rel_end + "</code>".len();
        } else {
            // Unclosed `<code>` (e.g. hit max_new_tokens): capture remainder if non-empty.
            let body = text[body_start..].trim();
            if !body.is_empty() && best_tagged.is_none() {
                best_tagged = Some(body);
            }
            break;
        }
    }
    if let Some(code) = best_tagged {
        return Some(code.to_string());
    }

    // 2. Fallback: markdown fenced code blocks (```rust, ```rs, or generic ```).
    let mut best_fenced: Option<String> = None;
    let mut pos = 0usize;
    while let Some(rel_open) = text[pos..].find("```") {
        let fence_start = pos + rel_open + 3;
        let rest = &text[fence_start..];
        let body_offset = match rest.find('\n') {
            Some(nl) => {
                let lang = rest[..nl].trim().to_ascii_lowercase();
                if lang.is_empty() || lang == "rust" || lang == "rs" {
                    nl + 1
                } else {
                    // Non-Rust fenced block; advance past closing fence.
                    pos = fence_start + nl + 1;
                    if let Some(close) = text[pos..].find("```") {
                        pos += close + 3;
                    } else {
                        break;
                    }
                    continue;
                }
            }
            None => break,
        };
        let body_start = fence_start + body_offset;
        if let Some(rel_close) = text[body_start..].find("```") {
            let body = text[body_start..body_start + rel_close].trim();
            if !body.is_empty() {
                best_fenced = Some(body.to_string());
            }
            pos = body_start + rel_close + 3;
        } else {
            let body = text[body_start..].trim();
            if !body.is_empty() && best_fenced.is_none() {
                best_fenced = Some(body.to_string());
            }
            break;
        }
    }
    if best_fenced.is_some() {
        return best_fenced;
    }

    // 3. Conservative bare-Rust fallback: only when output starts directly with Rust item syntax.
    let trimmed = text
        .replace("<eot>", "")
        .replace("<eos>", "")
        .trim()
        .to_string();
    let looks_like_bare_rust = (trimmed.starts_with("#![no_std]")
        || trimmed.starts_with("use ")
        || trimmed.starts_with("pub fn ")
        || trimmed.starts_with("fn ")
        || trimmed.starts_with("struct ")
        || trimmed.starts_with("enum ")
        || trimmed.starts_with("const "))
        && trimmed.contains("fn ");
    if looks_like_bare_rust {
        Some(trimmed)
    } else {
        None
    }
}

pub(crate) fn strip_tag_spans(text: &str, open: &str, close: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut cur = 0usize;
    while let Some(rel_start) = text[cur..].find(open) {
        let start = cur + rel_start;
        out.push_str(&text[cur..start]);
        let after_open = start + open.len();
        if let Some(rel_end) = text[after_open..].find(close) {
            cur = after_open + rel_end + close.len();
        } else {
            // Unclosed tag: drop remainder cleanly.
            return out;
        }
    }
    out.push_str(&text[cur..]);
    out
}

/// Strips ONLY closed `open...close` spans while preserving the inner text of any trailing
/// unclosed `open` tag (removing the literal `open` tag marker itself).
pub(crate) fn strip_closed_tag_spans_keep_unclosed_inner(
    text: &str,
    open: &str,
    close: &str,
) -> String {
    let mut out = String::with_capacity(text.len());
    let mut cur = 0usize;
    while let Some(rel_start) = text[cur..].find(open) {
        let start = cur + rel_start;
        out.push_str(&text[cur..start]);
        let after_open = start + open.len();
        if let Some(rel_end) = text[after_open..].find(close) {
            cur = after_open + rel_end + close.len();
        } else {
            // Unclosed tag: keep inner text after the opening tag!
            out.push_str(&text[after_open..]);
            return out;
        }
    }
    out.push_str(&text[cur..]);
    out
}

pub(crate) fn clean_answer_tags_preserving_refuse(raw: &str) -> String {
    let mut ans = strip_tag_spans(raw, "<retrieve>", "</retrieve>");
    ans = strip_tag_spans(&ans, "<result>", "</result>");
    ans = strip_tag_spans(&ans, "<err>", "</err>");
    for tag in [
        "<eot>",
        "<eos>",
        "<bos>",
        "<pad>",
        "<assistant>",
        "<user>",
        "<system>",
        "<code>",
        "</code>",
        "<think>",
        "</think>",
    ] {
        ans = ans.replace(tag, "");
    }
    ans.trim().to_string()
}

pub(crate) fn extract_tag_spans(text: &str, open: &str, close: &str) -> Option<String> {
    let mut parts = Vec::new();
    let mut cur = 0usize;
    while let Some(rel_start) = text[cur..].find(open) {
        let after_open = cur + rel_start + open.len();
        if let Some(rel_end) = text[after_open..].find(close) {
            let span = text[after_open..after_open + rel_end].trim();
            if !span.is_empty() {
                parts.push(span.to_string());
            }
            cur = after_open + rel_end + close.len();
        } else {
            let span = text[after_open..].trim();
            if !span.is_empty() {
                parts.push(span.to_string());
            }
            break;
        }
    }
    if parts.is_empty() {
        None
    } else {
        Some(parts.join("\n"))
    }
}

pub(crate) fn parse_outcome_texts(
    tok: &ByteBpeTokenizer,
    generated_tokens: &[u32],
    retrieved_queries: Vec<String>,
    logprobs: &[f32],
    entropies: &[f32],
    k_used: &[usize],
    last_hidden_state: Vec<f32>,
) -> DecodeOutcome {
    // Strip trailing terminal stop tokens from rendered text while retaining full token log.
    let mut render_end = generated_tokens.len();
    while render_end > 0 && matches!(generated_tokens[render_end - 1], EOT_ID | EOS_ID | PAD_ID) {
        render_end -= 1;
    }
    let full_text = tok.decode_with_specials(&generated_tokens[..render_end]);
    let think_text = extract_tag_spans(&full_text, "<think>", "</think>");
    let extracted_code = extract_rust_code_block(&full_text);

    // Strip closed `<think>...</think>` and tool I/O tags for answer_text, PRESERVING `<refuse>`
    // so `marrow_eval::score_english_task` sees explicit Axiom A4 refusal markers.
    // If `<think>` was opened and NEVER closed before `max_new_tokens`, DO NOT wipe `answer_text`
    // to empty `""`: fall back to the cleaned inner reasoning text after the unclosed `<think>`!
    let without_think = strip_tag_spans(&full_text, "<think>", "</think>");
    let mut answer_text = clean_answer_tags_preserving_refuse(&without_think);
    if answer_text.is_empty() && full_text.contains("<think>") {
        let fallback_raw =
            strip_closed_tag_spans_keep_unclosed_inner(&full_text, "<think>", "</think>");
        answer_text = clean_answer_tags_preserving_refuse(&fallback_raw);
    }

    let lower = answer_text.to_ascii_lowercase();
    let refused = generated_tokens.contains(&REFUSE_ID)
        || lower.contains("<refuse>")
        || lower.contains("i don't know")
        || lower.contains("i do not know")
        || lower.contains("cannot determine")
        || lower.contains("insufficient information")
        || lower.contains("not enough information")
        || lower.contains("unanswerable");

    let mean_logprob = if logprobs.is_empty() {
        0.0
    } else {
        (logprobs.iter().map(|&x| x as f64).sum::<f64>() / logprobs.len() as f64) as f32
    };
    let mean_entropy = if entropies.is_empty() {
        0.0
    } else {
        (entropies.iter().map(|&x| x as f64).sum::<f64>() / entropies.len() as f64) as f32
    };
    let mean_k_used = if k_used.is_empty() {
        0.0
    } else {
        (k_used.iter().map(|&x| x as f64).sum::<f64>() / k_used.len() as f64) as f32
    };

    DecodeOutcome {
        full_text,
        answer_text,
        think_text,
        extracted_code,
        retrieved_queries,
        refused,
        tokens: generated_tokens.to_vec(),
        mean_logprob,
        mean_entropy,
        mean_k_used,
        last_hidden_state,
    }
}
