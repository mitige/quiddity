//! Incremental, streaming-safe parser for `haec` v2 special tags:
//! `<think>...</think>`, `<retrieve>...</retrieve>`, `<result>...</result>`,
//! `<code>...</code>` (plus markdown fenced code blocks), `<err>...</err>`, and `<refuse>`.

use crate::state::MessageSegment;

#[derive(Debug, Clone)]
pub struct ParsedMessage {
    pub segments: Vec<MessageSegment>,
    pub refused: bool,
}

const KNOWN_OPENERS: &[&str] = &[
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
    "<eot>",
    "<eos>",
    "<bos>",
    "<pad>",
    "<assistant>",
    "<user>",
    "<system>",
];

const CONTROL_NOISE: &[&str] = &[
    "<eot>",
    "<eos>",
    "<bos>",
    "<pad>",
    "<assistant>",
    "<user>",
    "<system>",
];

/// Parses raw streamed or completed `haec` output into structured UI segments.
///
/// While `streaming == true`, any incomplete trailing tag prefix (e.g. `</thi`) is cleanly held
/// back so partial tag syntax never flickers in the chat stream.
pub fn parse_assistant_raw(raw: &str, streaming: bool) -> ParsedMessage {
    let trimmed_input = if streaming {
        trim_partial_tag_tail(raw)
    } else {
        raw
    };

    let mut segments: Vec<MessageSegment> = Vec::new();
    let mut refused = false;
    let mut code_idx = 0usize;
    let mut retrieve_idx = 0usize;
    let mut cursor = 0usize;

    while cursor < trimmed_input.len() {
        let rest = &trimmed_input[cursor..];
        let Some((rel_pos, kind)) = find_next_marker(rest) else {
            push_prose(&mut segments, rest, &mut refused);
            break;
        };

        if rel_pos > 0 {
            push_prose(&mut segments, &rest[..rel_pos], &mut refused);
            cursor += rel_pos;
            continue;
        }

        match kind {
            Marker::Noise(len) => {
                cursor += len;
            }
            Marker::Refuse => {
                refused = true;
                cursor += "<refuse>".len();
            }
            Marker::Think => {
                let after = cursor + "<think>".len();
                if let Some(close_rel) = trimmed_input[after..].find("</think>") {
                    let body = clean_control_noise(&trimmed_input[after..after + close_rel]);
                    if !body.trim().is_empty() {
                        segments.push(MessageSegment::Think {
                            text: body.trim().to_string(),
                            open: false,
                        });
                    }
                    cursor = after + close_rel + "</think>".len();
                } else {
                    let body = clean_control_noise(&trimmed_input[after..]);
                    segments.push(MessageSegment::Think {
                        text: body.trim().to_string(),
                        open: streaming,
                    });
                    break;
                }
            }
            Marker::Retrieve => {
                let after = cursor + "<retrieve>".len();
                if let Some(close_rel) = trimmed_input[after..].find("</retrieve>") {
                    let query = clean_control_noise(&trimmed_input[after..after + close_rel])
                        .trim()
                        .to_string();
                    let next_pos = after + close_rel + "</retrieve>".len();
                    let ws_skip = trimmed_input[next_pos..]
                        .find(|c: char| !c.is_whitespace())
                        .unwrap_or(trimmed_input.len() - next_pos);
                    let maybe_res = next_pos + ws_skip;

                    let (result, doc_count, advance_to) =
                        if trimmed_input[maybe_res..].starts_with("<result>") {
                            let res_after = maybe_res + "<result>".len();
                            if let Some(res_close) = trimmed_input[res_after..].find("</result>") {
                                let res_body = clean_control_noise(
                                    &trimmed_input[res_after..res_after + res_close],
                                )
                                .trim()
                                .to_string();
                                let cnt = count_result_docs(&res_body);
                                (
                                    Some(res_body),
                                    cnt,
                                    res_after + res_close + "</result>".len(),
                                )
                            } else {
                                let res_body = clean_control_noise(&trimmed_input[res_after..])
                                    .trim()
                                    .to_string();
                                let cnt = count_result_docs(&res_body);
                                (Some(res_body), cnt, trimmed_input.len())
                            }
                        } else {
                            (None, 0, next_pos)
                        };

                    segments.push(MessageSegment::Retrieve {
                        idx: retrieve_idx,
                        query,
                        result,
                        doc_count,
                    });
                    retrieve_idx += 1;
                    cursor = advance_to;
                } else {
                    let query = clean_control_noise(&trimmed_input[after..])
                        .trim()
                        .to_string();
                    segments.push(MessageSegment::Retrieve {
                        idx: retrieve_idx,
                        query,
                        result: None,
                        doc_count: 0,
                    });
                    break;
                }
            }
            Marker::Result => {
                // Standalone `<result>...</result>` without an immediately preceding `<retrieve>`
                let after = cursor + "<result>".len();
                if let Some(close_rel) = trimmed_input[after..].find("</result>") {
                    let res_body = clean_control_noise(&trimmed_input[after..after + close_rel])
                        .trim()
                        .to_string();
                    let cnt = count_result_docs(&res_body);
                    segments.push(MessageSegment::Retrieve {
                        idx: retrieve_idx,
                        query: "local kb".to_string(),
                        result: Some(res_body),
                        doc_count: cnt,
                    });
                    retrieve_idx += 1;
                    cursor = after + close_rel + "</result>".len();
                } else {
                    cursor = trimmed_input.len();
                }
            }
            Marker::CodeTag => {
                let after = cursor + "<code>".len();
                if let Some(close_rel) = trimmed_input[after..].find("</code>") {
                    let source = unwrap_nested_code_fence(&strip_outer_code_newlines(
                        &trimmed_input[after..after + close_rel],
                    ));
                    if !source.trim().is_empty() {
                        segments.push(MessageSegment::Code {
                            code_idx,
                            lang: "rust".to_string(),
                            source,
                        });
                        code_idx += 1;
                    }
                    cursor = after + close_rel + "</code>".len();
                } else {
                    let source = unwrap_nested_code_fence(&strip_outer_code_newlines(
                        &trimmed_input[after..],
                    ));
                    if !source.trim().is_empty() || streaming {
                        segments.push(MessageSegment::Code {
                            code_idx,
                            lang: "rust".to_string(),
                            source,
                        });
                    }
                    break;
                }
            }
            Marker::CodeFence => {
                let after_ticks = cursor + 3;
                let line_end = trimmed_input[after_ticks..]
                    .find('\n')
                    .map(|p| after_ticks + p)
                    .unwrap_or(trimmed_input.len());
                let raw_lang = trimmed_input[after_ticks..line_end].trim();
                let lang = if raw_lang.is_empty() {
                    "rust".to_string()
                } else {
                    raw_lang.to_ascii_lowercase()
                };
                let body_start = (line_end + 1).min(trimmed_input.len());
                if let Some(close_rel) = trimmed_input[body_start..].find("```") {
                    let source = strip_outer_code_newlines(
                        &trimmed_input[body_start..body_start + close_rel],
                    );
                    if !source.trim().is_empty() {
                        segments.push(MessageSegment::Code {
                            code_idx,
                            lang,
                            source,
                        });
                        code_idx += 1;
                    }
                    cursor = body_start + close_rel + 3;
                } else {
                    let source = strip_outer_code_newlines(&trimmed_input[body_start..]);
                    if !source.trim().is_empty() || streaming {
                        segments.push(MessageSegment::Code {
                            code_idx,
                            lang,
                            source,
                        });
                    }
                    break;
                }
            }
            Marker::ErrTag => {
                let after = cursor + "<err>".len();
                if let Some(close_rel) = trimmed_input[after..].find("</err>") {
                    let body = clean_control_noise(&trimmed_input[after..after + close_rel])
                        .trim()
                        .to_string();
                    if !body.is_empty() {
                        segments.push(MessageSegment::ErrNote(body));
                    }
                    cursor = after + close_rel + "</err>".len();
                } else {
                    let body = clean_control_noise(&trimmed_input[after..])
                        .trim()
                        .to_string();
                    if !body.is_empty() {
                        segments.push(MessageSegment::ErrNote(body));
                    }
                    break;
                }
            }
            Marker::StrayClose(len) => {
                cursor += len;
            }
        }
    }

    // Without an explicit `<refuse>` tag, only an answer that *opens* with a refusal counts
    // (Axiom A4); prose that merely discusses refusal later on must not be stamped as refused.
    if !refused {
        refused = opens_with_implicit_refusal(&segments);
    }

    ParsedMessage { segments, refused }
}

const IMPLICIT_REFUSAL_PHRASES: &[&str] = &[
    "i don't know",
    "i do not know",
    "cannot determine",
    "insufficient information",
    "not enough information",
    "unanswerable",
];

/// Returns `true` when the first sentence of the answer prose (outside quotes and inline code)
/// contains an implicit refusal phrase.
fn opens_with_implicit_refusal(segments: &[MessageSegment]) -> bool {
    let Some(prose) = segments.iter().find_map(|seg| match seg {
        MessageSegment::Text(t) if !t.trim().is_empty() => Some(t.trim_start()),
        _ => None,
    }) else {
        return false;
    };
    let sentence_end = prose.find(['.', '!', '?', '\n']).unwrap_or(prose.len());
    let unquoted = strip_quoted_spans(&prose[..sentence_end]);
    let low = unquoted.to_lowercase().replace('\u{2019}', "'");
    IMPLICIT_REFUSAL_PHRASES.iter().any(|p| low.contains(p))
}

/// Drops text between paired `"…"`, `“…”`, `` `…` `` and `«…»` delimiters.
fn strip_quoted_spans(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut closer: Option<char> = None;
    for ch in s.chars() {
        match closer {
            Some(c) if ch == c => closer = None,
            Some(_) => {}
            None => match ch {
                '"' => closer = Some('"'),
                '`' => closer = Some('`'),
                '\u{201C}' => closer = Some('\u{201D}'),
                '\u{00AB}' => closer = Some('\u{00BB}'),
                _ => out.push(ch),
            },
        }
    }
    out
}

/// Extracts all non-empty Rust code block sources in order from raw text.
pub fn extract_code_blocks(raw: &str) -> Vec<(usize, String)> {
    let parsed = parse_assistant_raw(raw, false);
    parsed
        .segments
        .into_iter()
        .filter_map(|seg| match seg {
            MessageSegment::Code {
                code_idx,
                lang,
                source,
            } if (lang == "rust" || lang == "rs") && !source.trim().is_empty() => {
                Some((code_idx, source))
            }
            _ => None,
        })
        .collect()
}

#[derive(Debug, Clone, Copy)]
enum Marker {
    Think,
    Retrieve,
    Result,
    CodeTag,
    CodeFence,
    ErrTag,
    Refuse,
    Noise(usize),
    StrayClose(usize),
}

fn find_next_marker(s: &str) -> Option<(usize, Marker)> {
    let candidates: &[(&str, Marker)] = &[
        ("<think>", Marker::Think),
        ("<retrieve>", Marker::Retrieve),
        ("<result>", Marker::Result),
        ("<code>", Marker::CodeTag),
        ("```", Marker::CodeFence),
        ("<err>", Marker::ErrTag),
        ("<refuse>", Marker::Refuse),
        ("</think>", Marker::StrayClose("</think>".len())),
        ("</retrieve>", Marker::StrayClose("</retrieve>".len())),
        ("</result>", Marker::StrayClose("</result>".len())),
        ("</code>", Marker::StrayClose("</code>".len())),
        ("</err>", Marker::StrayClose("</err>".len())),
    ];

    let mut best: Option<(usize, Marker)> = None;
    for &(pat, kind) in candidates {
        if let Some(pos) = s.find(pat)
            && best.is_none_or(|(bpos, _)| pos < bpos)
        {
            best = Some((pos, kind));
        }
    }
    for &noise in CONTROL_NOISE {
        if let Some(pos) = s.find(noise)
            && best.is_none_or(|(bpos, _)| pos < bpos)
        {
            best = Some((pos, Marker::Noise(noise.len())));
        }
    }
    best
}

fn push_prose(segments: &mut Vec<MessageSegment>, chunk: &str, refused: &mut bool) {
    let cleaned = clean_control_noise(chunk);
    if cleaned.contains("<refuse>") {
        *refused = true;
    }
    let cleaned = cleaned.replace("<refuse>", "");
    let trimmed = cleaned.trim();
    if trimmed.is_empty() {
        return;
    }
    if let Some(MessageSegment::Text(prev)) = segments.last_mut() {
        if !prev.ends_with('\n') && !trimmed.starts_with('\n') {
            prev.push('\n');
        }
        prev.push_str(trimmed);
    } else {
        segments.push(MessageSegment::Text(trimmed.to_string()));
    }
}

fn clean_control_noise(s: &str) -> String {
    let mut out = s.to_string();
    for &tag in CONTROL_NOISE {
        if out.contains(tag) {
            out = out.replace(tag, "");
        }
    }
    out
}

fn strip_outer_code_newlines(s: &str) -> String {
    let s = s.strip_prefix('\r').unwrap_or(s);
    let s = s.strip_prefix('\n').unwrap_or(s);
    let s = s.strip_suffix('\n').unwrap_or(s);
    let s = s.strip_suffix('\r').unwrap_or(s);
    s.to_string()
}

/// Unwraps accidental markdown ```rust ... ``` fences nested inside `<code>...</code>`.
fn unwrap_nested_code_fence(s: &str) -> String {
    let trimmed = s.trim();
    if let Some(after) = trimmed.strip_prefix("```") {
        let body_start = after.find('\n').map(|i| i + 1).unwrap_or(after.len());
        let body = &after[body_start..];
        let body = body.trim_end().strip_suffix("```").unwrap_or(body);
        return strip_outer_code_newlines(body);
    }
    s.to_string()
}

fn trim_partial_tag_tail(raw: &str) -> &str {
    // Hold back a trailing `<...` only if it is a strict prefix of a known special tag.
    if let Some(lt_pos) = raw.rfind('<') {
        let tail = &raw[lt_pos..];
        if !tail.contains('>') && tail.len() <= 16 {
            for &tag in KNOWN_OPENERS {
                if tag.starts_with(tail) && tail.len() < tag.len() {
                    return &raw[..lt_pos];
                }
            }
        }
    }
    raw
}

fn count_result_docs(result: &str) -> usize {
    let bracket_hits = result.matches("[doc ").count()
        + result.matches("[1]").count()
        + result.matches("[2]").count()
        + result.matches("[3]").count();
    if bracket_hits > 0 {
        bracket_hits.min(12)
    } else if result.trim().is_empty() {
        0
    } else {
        result
            .lines()
            .filter(|l| !l.trim().is_empty())
            .count()
            .clamp(1, 6)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_think_retrieve_code_and_prose() {
        let raw = "<think>Check bounds.</think><retrieve>binary_search</retrieve><result>[doc 1] slice::binary_search</result>Answer:\n<code>pub fn f(x: i32) -> i32 { x + 1 }</code>\nDone.<eot>";
        let parsed = parse_assistant_raw(raw, false);
        assert!(!parsed.refused);
        assert_eq!(parsed.segments.len(), 5);
        assert!(matches!(
            &parsed.segments[0],
            MessageSegment::Think { text, open: false } if text == "Check bounds."
        ));
        assert!(matches!(
            &parsed.segments[1],
            MessageSegment::Retrieve { query, result: Some(_), doc_count: 1, .. } if query == "binary_search"
        ));
        assert!(matches!(&parsed.segments[2], MessageSegment::Text(t) if t == "Answer:"));
        assert!(matches!(
            &parsed.segments[3],
            MessageSegment::Code { code_idx: 0, lang, source } if lang == "rust" && source.contains("pub fn f")
        ));
        assert!(matches!(&parsed.segments[4], MessageSegment::Text(t) if t == "Done."));
    }

    #[test]
    fn handles_streaming_unclosed_think_and_partial_tag_prefix() {
        let raw = "<think>Step one</thi";
        let parsed = parse_assistant_raw(raw, true);
        assert_eq!(parsed.segments.len(), 1);
        assert!(matches!(
            &parsed.segments[0],
            MessageSegment::Think { text, open: true } if text == "Step one"
        ));
    }

    #[test]
    fn detects_refusal_tag_and_strips_it() {
        let raw = "<think>Future price is unknowable.</think><refuse>I cannot determine a future stock price.";
        let parsed = parse_assistant_raw(raw, false);
        assert!(parsed.refused);
        assert!(
            parsed
                .segments
                .iter()
                .any(|s| matches!(s, MessageSegment::Text(t) if !t.contains("<refuse>")))
        );
    }

    #[test]
    fn implicit_refusal_only_in_opening_sentence() {
        assert!(parse_assistant_raw("I don't know who will win the 2030 election.", false).refused);
        assert!(parse_assistant_raw("<think>Future.</think>I don\u{2019}t know.", false).refused);
        assert!(
            parse_assistant_raw("That is unanswerable from the given data. Sorry.", false).refused
        );
    }

    #[test]
    fn explaining_refusal_is_not_a_refusal() {
        let later = "Axiom A4 governs refusals. A model should say \"I don't know\" when a question is unanswerable.";
        assert!(!parse_assistant_raw(later, false).refused);
        let quoted = "Replying \"I don't know\" is what Axiom A4 asks for here.";
        assert!(!parse_assistant_raw(quoted, false).refused);
        let code = "The `cannot determine` branch returns None.";
        assert!(!parse_assistant_raw(code, false).refused);
        let in_code_block = "Here:\n<code>// i don't know yet\npub fn f() {}</code>";
        assert!(!parse_assistant_raw(in_code_block, false).refused);
    }

    /// Tags that must never leak verbatim into a prose `Text` segment.
    const STRUCTURAL: &[&str] = &[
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
        "<eot>",
        "<eos>",
        "<bos>",
        "<pad>",
        "<assistant>",
        "<user>",
        "<system>",
        "```",
    ];

    /// Building blocks for fuzzed model output: every tag, broken tag fragments, unclosed and
    /// nested fences, and multi-byte UTF-8 (2-, 3- and 4-byte scalars, a combining mark).
    const PIECES: &[&str] = &[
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
        "<eot>",
        "<eos>",
        "<pad>",
        "<user>",
        "```",
        "```rust\n",
        "\n```",
        "<",
        ">",
        "</",
        "<thi",
        "</cod",
        "<re",
        "`",
        "\n",
        " ",
        "x < y",
        "a > b",
        "[doc 1]",
        "pub fn f() {}",
        "I don't know",
        "é",
        "日本語",
        "🦀",
        "e\u{301}",
        "Ω≈ç",
        "ok.",
        "\r\n",
    ];

    fn fuzz_input(rng: &mut rand_xoshiro::Xoshiro256PlusPlus) -> String {
        use rand::Rng;
        let n = rng.gen_range(0..24);
        (0..n)
            .map(|_| PIECES[rng.gen_range(0..PIECES.len())])
            .collect()
    }

    fn check_invariants(input: &str, parsed: &ParsedMessage, streaming: bool) {
        let mut next_code_idx = 0usize;
        for seg in &parsed.segments {
            match seg {
                MessageSegment::Text(t) => {
                    for tag in STRUCTURAL {
                        assert!(
                            !t.contains(tag),
                            "{tag:?} leaked into prose {t:?} (input {input:?}, streaming {streaming})"
                        );
                    }
                }
                MessageSegment::Code { code_idx, .. } => {
                    assert_eq!(
                        *code_idx, next_code_idx,
                        "code indices skip (input {input:?})"
                    );
                    next_code_idx += 1;
                }
                _ => {}
            }
        }
        // A trailing strict prefix of a known tag is held back: the stream must render exactly
        // as if those bytes had not arrived yet.
        if streaming
            && let Some(lt) = input.rfind('<')
            && KNOWN_OPENERS
                .iter()
                .any(|tag| tag.len() > input.len() - lt && tag.starts_with(&input[lt..]))
            && trim_partial_tag_tail(&input[..lt]) == &input[..lt]
        {
            let held = parse_assistant_raw(&input[..lt], true);
            assert_eq!(
                format!("{:?}", parsed.segments),
                format!("{:?}", held.segments),
                "partial tag {:?} changed the render (input {input:?})",
                &input[lt..]
            );
        }
    }

    #[test]
    fn fuzzed_streams_never_panic_or_leak_tags() {
        use rand::SeedableRng;
        let mut rng = rand_xoshiro::Xoshiro256PlusPlus::seed_from_u64(0x5eed_a4);
        for _ in 0..3_000 {
            let input = fuzz_input(&mut rng);
            check_invariants(&input, &parse_assistant_raw(&input, false), false);
            for (cut, _) in input.char_indices().skip(1) {
                let prefix = &input[..cut];
                check_invariants(prefix, &parse_assistant_raw(prefix, true), true);
            }
            check_invariants(&input, &parse_assistant_raw(&input, true), true);
        }
    }

    #[test]
    fn unwraps_nested_markdown_fence_inside_code_tag_and_skips_empty() {
        let raw = "<code></code>\n<code>\n```rust\npub fn str_len(s: &str) -> usize { s.len() }\n```\n</code>";
        let blocks = extract_code_blocks(raw);
        assert_eq!(blocks.len(), 1);
        assert_eq!(blocks[0].1, "pub fn str_len(s: &str) -> usize { s.len() }");
    }
}
