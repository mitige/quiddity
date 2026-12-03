//! DeepSeek-inspired main chat viewport:
//! - Centered hero + composer + starter chips when the session is empty
//! - Centered scroll thread (`ScrollSpec::stick_bottom()`) with right-aligned user bubbles,
//!   unboxed assistant responses, collapsible `<think>` drawer, collapsible `<retrieve>` cards,
//!   and verified monospace `<code>` blocks with one-click `verify` / `auto-repair` / `copy`.

use rune::{Cursor, El, ScrollSpec, col, el, row, spacer, text};

use crate::state::{
    AppState, CodeVerifyStatus, EnginePhase, Message, MessageSegment, Role, STARTER_PROMPTS,
};
use crate::theme::{
    CONTENT_MAX_W, FONT_BODY, FONT_CODE, FONT_HERO, FONT_LABEL, FONT_MICRO, FONT_MONO_MICRO,
    FONT_SMALL, FONT_THINK, Palette,
};
use crate::views::composer::composer_card;

pub fn chat_area(state: &AppState, p: &Palette) -> El {
    let is_empty = state.active_session().is_none_or(|s| s.messages.is_empty());

    if is_empty {
        empty_hero_view(state, p)
    } else {
        conversation_view(state, p)
    }
}

fn empty_hero_view(state: &AppState, p: &Palette) -> El {
    let t = &state.telemetry;
    let subtitle = match &t.phase {
        EnginePhase::Ready if t.moe_active => format!(
            "haec-moe · {} + haec-s2 {:.1}m · {} · {}",
            t.moe_status,
            t.params_m,
            t.active_short,
            if t.checkpoint_signed {
                "ed25519"
            } else {
                "unsigned"
            }
        ),
        EnginePhase::Ready => format!(
            "haec-s2 · {:.1}m bf16 · {} · {}",
            t.params_m,
            t.active_short,
            if t.checkpoint_signed {
                "ed25519"
            } else {
                "unsigned"
            }
        ),
        other => format!("haec-moe · {}", other.label()),
    };

    let mut row_top = row().w_full().gap(8.0);
    let mut row_bot = row().w_full().gap(8.0);

    for (idx, sp) in STARTER_PROMPTS.iter().enumerate() {
        let prompt_text = sp.prompt.to_string();
        let card = col()
            .key(format!("starter-{idx}"))
            .grow(1.0)
            .shrink()
            .px(14.0)
            .py(11.0)
            .gap(4.0)
            .radius(12.0)
            .fill(p.canvas)
            .border(1.0, p.hairline)
            .hover_fill(p.surface)
            .hover_border(p.border)
            .cursor(Cursor::Pointer)
            .child(text(sp.tag).font(FONT_MONO_MICRO).color(p.ink_faint))
            .child(text(sp.title).font(FONT_SMALL).color(p.ink_mid).wrap())
            .on_press_tx(move |s: &mut AppState, tx| {
                if !s.telemetry.phase.is_busy() {
                    s.submit_prompt(Some(prompt_text.clone()));
                } else {
                    s.composer.text = prompt_text.clone();
                    tx.focus("composer-input", false);
                }
            });
        if idx < 2 {
            row_top = row_top.child(card);
        } else {
            row_bot = row_bot.child(card);
        }
    }

    let mut center_stack = col()
        .w_full()
        .max_w(CONTENT_MAX_W)
        .items_center()
        .gap(22.0)
        .child(
            col()
                .items_center()
                .gap(6.0)
                .child(text("human").font(FONT_HERO).color(p.ink))
                .child(text(subtitle).font(FONT_MONO_MICRO).color(p.ink_dim)),
        )
        .child(composer_card(state, p))
        .child(col().w_full().gap(8.0).child(row_top).child(row_bot));

    if let Some(err) = &state.status_banner {
        center_stack = center_stack.child(error_strip(err, p));
    }

    col()
        .key("empty-hero")
        .w_full()
        .grow(1.0)
        .min_h(0.0)
        .px(28.0)
        .pb(44.0)
        .center()
        .child(center_stack)
}

fn conversation_view(state: &AppState, p: &Palette) -> El {
    let mut thread = col()
        .w_full()
        .max_w(CONTENT_MAX_W)
        .pt(22.0)
        .pb(28.0)
        .gap(24.0);

    if let Some(sess) = state.active_session() {
        let last_id = sess.messages.last().map(|m| m.id);
        for msg in &sess.messages {
            let is_last = Some(msg.id) == last_id;
            let el_msg = match msg.role {
                Role::User => user_message_view(msg, p),
                Role::Assistant => assistant_message_view(state, msg, is_last, p),
            };
            thread = thread.child(el_msg);
        }
    }

    let scroll = col()
        .key("chat-scroll")
        .w_full()
        .grow(1.0)
        .min_h(0.0)
        .shrink()
        .px(28.0)
        .items_center()
        .scroll(ScrollSpec { stick_bottom: true })
        .child(thread);

    let mut bottom_dock = col()
        .w_full()
        .px(28.0)
        .pt(8.0)
        .pb(18.0)
        .gap(8.0)
        .items_center();

    if let Some(err) = &state.status_banner {
        bottom_dock = bottom_dock.child(error_strip(err, p));
    }
    bottom_dock = bottom_dock.child(composer_card(state, p));

    col()
        .w_full()
        .grow(1.0)
        .min_h(0.0)
        .child(scroll)
        .child(bottom_dock)
}

fn user_message_view(msg: &Message, p: &Palette) -> El {
    row()
        .key(format!("msg-{}", msg.id))
        .w_full()
        .justify_end()
        .child(
            col()
                .max_w(560.0)
                .px(16.0)
                .py(11.0)
                .radius(16.0)
                .fill(p.user_bubble)
                .border(1.0, p.hairline)
                .child(
                    text(msg.raw.clone())
                        .font(FONT_BODY)
                        .color(p.ink)
                        .wrap()
                        .selectable(true),
                ),
        )
}

fn assistant_message_view(state: &AppState, msg: &Message, is_last: bool, p: &Palette) -> El {
    let msg_id = msg.id;

    let mut header = row()
        .w_full()
        .gap(8.0)
        .items_center()
        .child(el().size(6.0, 6.0).radius(999.0).fill(if msg.streaming {
            p.ink
        } else {
            p.ink_dim
        }))
        .child(text("haec").font(FONT_LABEL).color(p.ink_mid))
        .child(
            text(if msg.expert_badge.is_empty() {
                msg.mode_used.label().to_string()
            } else {
                msg.expert_badge.clone()
            })
            .font(FONT_MONO_MICRO)
            .color(p.ink_faint),
        );

    if msg.refused {
        header = header.child(
            el().px(7.0)
                .py(2.0)
                .radius(999.0)
                .fill(p.surface)
                .border(1.0, p.border)
                .child(
                    text("axiom a4 · refused")
                        .font(FONT_MONO_MICRO)
                        .color(p.ink_mid),
                ),
        );
    }

    let mut body = col().w_full().gap(11.0);

    if msg.segments.is_empty() && msg.streaming {
        let wait_text = if state.telemetry.phase == EnginePhase::Routing {
            format!("routing moe via haec-s2 · k={}…", state.telemetry.k_current)
        } else if !msg.expert_badge.is_empty() {
            format!("{}…", msg.expert_badge)
        } else {
            format!("thinking · k={}…", state.telemetry.k_current)
        };
        body = body.child(
            row()
                .gap(7.0)
                .items_center()
                .py(2.0)
                .child(text(wait_text).font(FONT_THINK).color(p.ink_dim)),
        );
    }

    for (seg_idx, seg) in msg.segments.iter().enumerate() {
        match seg {
            MessageSegment::Think {
                text: thought,
                open,
            } => {
                body = body.child(think_drawer_view(msg, thought, *open, seg_idx, p));
            }
            MessageSegment::Retrieve {
                idx,
                query,
                result,
                doc_count,
            } => {
                let expanded = msg.retrieve_expanded.get(idx).copied().unwrap_or(false);
                body = body.child(retrieve_card_view(
                    msg_id,
                    *idx,
                    query,
                    result.as_deref(),
                    *doc_count,
                    expanded,
                    p,
                ));
            }
            MessageSegment::Code {
                code_idx,
                lang,
                source,
            } => {
                let status = msg
                    .code_verifies
                    .get(code_idx)
                    .cloned()
                    .unwrap_or(CodeVerifyStatus::Idle);
                body = body.child(code_card_view(
                    state, msg_id, *code_idx, lang, source, &status, p,
                ));
            }
            MessageSegment::Text(prose) => {
                body = body.child(
                    text(prose.clone())
                        .font(FONT_BODY)
                        .color(p.ink)
                        .w_full()
                        .wrap()
                        .selectable(true),
                );
            }
            MessageSegment::ErrNote(err_body) => {
                body = body.child(
                    col()
                        .w_full()
                        .px(12.0)
                        .py(9.0)
                        .radius(10.0)
                        .fill(p.code_bg)
                        .border(1.0, p.border)
                        .child(
                            text(err_body.clone())
                                .font(FONT_CODE)
                                .color(p.ink_mid)
                                .w_full()
                                .wrap()
                                .selectable(true),
                        ),
                );
            }
        }
    }

    let mut container = col()
        .key(format!("msg-{msg_id}"))
        .w_full()
        .gap(9.0)
        .child(header)
        .child(body);

    if !msg.streaming {
        let copy_key = format!("copy-msg-{msg_id}");
        let copied = state.is_copied(&copy_key);
        let payload = msg.copyable_text();
        let copy_key_cb = copy_key.clone();

        let stats_text = if msg.tokens_out > 0 {
            format!(
                "{} tok · {:.1} tok/s · k̄={:.1}",
                msg.tokens_out, msg.tok_per_s, msg.mean_k
            )
        } else {
            String::new()
        };

        let mut footer = row()
            .w_full()
            .pt(2.0)
            .gap(8.0)
            .items_center()
            .child(text(stats_text).font(FONT_MONO_MICRO).color(p.ink_faint))
            .child(spacer())
            .child(
                el().key(copy_key)
                    .px(8.0)
                    .py(3.0)
                    .radius(6.0)
                    .hover_fill(p.surface)
                    .cursor(Cursor::Pointer)
                    .child(
                        text(if copied { "copied" } else { "copy" })
                            .font(FONT_MICRO)
                            .color(if copied { p.ink } else { p.ink_dim }),
                    )
                    .on_press_tx(move |s: &mut AppState, tx| {
                        tx.copy(payload.clone());
                        s.mark_copied(copy_key_cb.clone());
                    }),
            );

        if is_last && !state.telemetry.phase.is_busy() {
            footer = footer.child(
                el().key(format!("regen-{msg_id}"))
                    .px(8.0)
                    .py(3.0)
                    .radius(6.0)
                    .hover_fill(p.surface)
                    .cursor(Cursor::Pointer)
                    .child(text("retry").font(FONT_MICRO).color(p.ink_dim))
                    .on_press(|s: &mut AppState| s.regenerate_last()),
            );
        }

        container = container.child(footer);
    }

    container
}

fn think_drawer_view(
    msg: &Message,
    thought: &str,
    open_stream: bool,
    seg_idx: usize,
    p: &Palette,
) -> El {
    let msg_id = msg.id;
    let collapsed = msg.think_collapsed && !open_stream;
    let chevron = if collapsed { "→" } else { "↓" };
    let heading = if open_stream {
        format!("thinking · {:.1}s · k̄={:.1}", msg.thinking_s, msg.mean_k)
    } else if msg.thinking_s >= 0.05 {
        format!("thought for {:.1}s · k̄={:.1}", msg.thinking_s, msg.mean_k)
    } else {
        format!("thought · k̄={:.1}", msg.mean_k)
    };

    let trigger = row()
        .key(format!("think-toggle-{msg_id}-{seg_idx}"))
        .w_fit()
        .px(10.0)
        .py(5.0)
        .gap(7.0)
        .items_center()
        .radius(8.0)
        .fill(p.surface)
        .border(1.0, p.hairline)
        .hover_fill(p.surface_hover)
        .cursor(Cursor::Pointer)
        .child(text(heading).font(FONT_MICRO).color(p.ink_mid))
        .child(text(chevron).font(FONT_MICRO).color(p.ink_dim))
        .on_press(move |s: &mut AppState| s.toggle_think(msg_id));

    let mut drawer = col().w_full().gap(8.0).child(trigger);

    if !collapsed && !thought.is_empty() {
        drawer = drawer.child(
            col()
                .w_full()
                .pl(13.0)
                .py(2.0)
                .border_sides([0.0, 0.0, 0.0, 2.0], p.think_rail)
                .child(
                    text(thought.to_string())
                        .font(FONT_THINK)
                        .color(p.ink_dim)
                        .w_full()
                        .wrap()
                        .selectable(true),
                ),
        );
    }

    drawer
}

fn retrieve_card_view(
    msg_id: u64,
    ret_idx: usize,
    query: &str,
    result: Option<&str>,
    doc_count: usize,
    expanded: bool,
    p: &Palette,
) -> El {
    let short_q: String = if query.chars().count() > 48 {
        let s: String = query.chars().take(47).collect();
        format!("{s}…")
    } else {
        query.to_string()
    };
    let doc_label = if result.is_some() {
        format!(
            " · {} {}",
            doc_count.max(1),
            if doc_count == 1 { "doc" } else { "docs" }
        )
    } else {
        " · searching…".to_string()
    };
    let chevron = if expanded { "↓" } else { "→" };

    let header = row()
        .key(format!("ret-toggle-{msg_id}-{ret_idx}"))
        .w_fit()
        .px(10.0)
        .py(5.0)
        .gap(6.0)
        .items_center()
        .radius(8.0)
        .fill(p.code_head)
        .border(1.0, p.hairline)
        .hover_fill(p.surface_hover)
        .cursor(Cursor::Pointer)
        .child(text("retrieve").font(FONT_MONO_MICRO).color(p.ink_dim))
        .child(
            text(format!("\"{short_q}\"{doc_label}"))
                .font(FONT_MICRO)
                .color(p.ink_mid),
        )
        .child(text(chevron).font(FONT_MICRO).color(p.ink_dim))
        .on_press(move |s: &mut AppState| s.toggle_retrieve(msg_id, ret_idx));

    let mut box_el = col().w_full().gap(6.0).child(header);
    if expanded && let Some(res_text) = result {
        box_el = box_el.child(
            col()
                .w_full()
                .px(12.0)
                .py(9.0)
                .radius(10.0)
                .fill(p.code_bg)
                .border(1.0, p.hairline)
                .child(
                    text(res_text.to_string())
                        .font(FONT_MONO_MICRO)
                        .color(p.ink_dim)
                        .w_full()
                        .wrap()
                        .selectable(true),
                ),
        );
    }
    box_el
}

fn code_card_view(
    state: &AppState,
    msg_id: u64,
    code_idx: usize,
    lang: &str,
    source: &str,
    status: &CodeVerifyStatus,
    p: &Palette,
) -> El {
    let copy_key = format!("copy-code-{msg_id}-{code_idx}");
    let copied = state.is_copied(&copy_key);
    let src_copy = source.to_string();
    let src_verify = source.to_string();
    let copy_key_cb = copy_key.clone();

    let (status_badge, diag_note, repair_err) = match status {
        CodeVerifyStatus::Idle => (None, None, None),
        CodeVerifyStatus::Checking => (Some("checking rustc+pulley…".to_string()), None, None),
        CodeVerifyStatus::Passed {
            compile_ms,
            wasm_bytes,
            warnings_clean,
            mode,
            tests_passed,
        } => {
            let warn_tag = if *warnings_clean { "0w" } else { "warn" };
            let tests = match tests_passed {
                0 => String::new(),
                1 => " · 1 test".to_string(),
                n => format!(" · {n} tests"),
            };
            (
                Some(format!(
                    "verified · {mode}{tests} · {wasm_bytes}b · {warn_tag} · {:.0}ms",
                    compile_ms
                )),
                None,
                None,
            )
        }
        CodeVerifyStatus::Ks8Blocked { reason } => (
            Some("ks-8 blocked".to_string()),
            Some(reason.clone()),
            Some(reason.clone()),
        ),
        CodeVerifyStatus::Failed {
            summary,
            compile_ms,
        } => (
            Some(format!("verify failed · {:.0}ms", compile_ms)),
            Some(summary.clone()),
            Some(summary.clone()),
        ),
    };

    let mut head_left = row().gap(8.0).items_center().child(
        text(lang.to_string())
            .font(FONT_MONO_MICRO)
            .color(p.ink_dim),
    );

    if let Some(badge) = status_badge {
        let bright = matches!(status, CodeVerifyStatus::Passed { .. });
        head_left = head_left.child(
            el().px(7.0)
                .py(2.0)
                .radius(999.0)
                .fill(if bright { p.pill_on } else { p.surface })
                .border(1.0, if bright { p.border_strong } else { p.hairline })
                .child(text(badge).font(FONT_MONO_MICRO).color(if bright {
                    p.ink
                } else {
                    p.ink_mid
                })),
        );
    }

    let mut head_right = row().gap(5.0).items_center();

    if let Some(err_str) = repair_err
        && !state.telemetry.phase.is_busy()
    {
        head_right = head_right.child(
            el().key(format!("repair-{msg_id}-{code_idx}"))
                .px(8.0)
                .py(3.0)
                .radius(6.0)
                .fill(p.pill_on)
                .border(1.0, p.pill_on_border)
                .hover_fill(p.surface_active)
                .cursor(Cursor::Pointer)
                .child(text("auto-repair").font(FONT_MICRO).color(p.ink))
                .on_press(move |s: &mut AppState| s.trigger_auto_repair(&err_str)),
        );
    }

    if lang == "rust" && !matches!(status, CodeVerifyStatus::Checking) {
        head_right = head_right.child(
            el().key(format!("verify-{msg_id}-{code_idx}"))
                .px(8.0)
                .py(3.0)
                .radius(6.0)
                .hover_fill(p.surface_hover)
                .cursor(Cursor::Pointer)
                .child(text("verify").font(FONT_MICRO).color(p.ink_dim))
                .on_press(move |s: &mut AppState| {
                    s.trigger_verify_code(msg_id, code_idx, src_verify.clone())
                }),
        );
    }

    head_right = head_right.child(
        el().key(copy_key)
            .px(8.0)
            .py(3.0)
            .radius(6.0)
            .hover_fill(p.surface_hover)
            .cursor(Cursor::Pointer)
            .child(
                text(if copied { "copied" } else { "copy" })
                    .font(FONT_MICRO)
                    .color(if copied { p.ink } else { p.ink_dim }),
            )
            .on_press_tx(move |s: &mut AppState, tx| {
                tx.copy(src_copy.clone());
                s.mark_copied(copy_key_cb.clone());
            }),
    );

    let header = row()
        .w_full()
        .px(12.0)
        .py(7.0)
        .items_center()
        .justify_between()
        .fill(p.code_head)
        .border_sides([0.0, 0.0, 1.0, 0.0], p.hairline)
        .child(head_left)
        .child(head_right);

    let mut card = col()
        .key(format!("code-card-{msg_id}-{code_idx}"))
        .w_full()
        .radius(12.0)
        .clip_rounded(12.0)
        .fill(p.code_bg)
        .border(1.0, p.border)
        .child(header)
        .child(
            col().w_full().px(14.0).py(12.0).child(
                text(source.to_string())
                    .font(FONT_CODE)
                    .color(p.ink)
                    .w_full()
                    .wrap()
                    .selectable(true),
            ),
        );

    if let Some(diag) = diag_note {
        card = card.child(
            col()
                .w_full()
                .px(14.0)
                .py(9.0)
                .fill(p.code_head)
                .border_sides([1.0, 0.0, 0.0, 0.0], p.hairline)
                .child(
                    text(diag)
                        .font(FONT_MONO_MICRO)
                        .color(p.ink_mid)
                        .w_full()
                        .wrap()
                        .selectable(true),
                ),
        );
    }

    card
}

fn error_strip(msg: &str, p: &Palette) -> El {
    row()
        .key("status-banner")
        .w_full()
        .max_w(CONTENT_MAX_W)
        .px(13.0)
        .py(8.0)
        .gap(10.0)
        .items_center()
        .justify_between()
        .radius(10.0)
        .fill(p.surface)
        .border(1.0, p.border_strong)
        .child(
            text(msg.to_string())
                .font(FONT_MONO_MICRO)
                .color(p.ink_mid)
                .grow(1.0)
                .wrap(),
        )
        .child(
            el().key("banner-dismiss")
                .px(6.0)
                .py(2.0)
                .radius(5.0)
                .hover_fill(p.surface_hover)
                .cursor(Cursor::Pointer)
                .child(text("×").font(FONT_SMALL).color(p.ink_dim))
                .on_press(|s: &mut AppState| s.status_banner = None),
        )
}
