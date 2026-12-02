//! Minimal collapsible left sidebar: wordmark, `+ new chat`, session history,
//! and live founder-signed BF16 checkpoint selector.

use rune::{Cursor, El, ScrollSpec, col, el, row, spacer, text};

use crate::state::AppState;
use crate::theme::{
    FONT_LABEL, FONT_MICRO, FONT_MONO_MICRO, FONT_SMALL, FONT_WORDMARK, Palette, SIDEBAR_W,
};

pub fn sidebar_view(state: &AppState, p: &Palette) -> El {
    let header = row()
        .w_full()
        .h(46.0)
        .px(14.0)
        .items_center()
        .justify_between()
        .child(
            row()
                .gap(7.0)
                .items_center()
                .child(
                    el()
                        .size(7.0, 7.0)
                        .radius(999.0)
                        .fill(p.ink),
                )
                .child(text("human").font(FONT_WORDMARK).color(p.ink)),
        )
        .child(
            el()
                .key("sidebar-close")
                .label("Collapse sidebar")
                .h(26.0)
                .px(8.0)
                .center()
                .radius(6.0)
                .cursor(Cursor::Pointer)
                .hover_fill(p.surface_hover)
                .child(text("←").font(FONT_SMALL).color(p.ink_dim))
                .on_press(|s: &mut AppState| s.sidebar_open = false),
        );

    let new_chat_btn = row()
        .key("sidebar-new-chat")
        .label("New chat")
        .w_full()
        .h(36.0)
        .px(12.0)
        .gap(8.0)
        .items_center()
        .radius(10.0)
        .fill(p.surface)
        .border(1.0, p.border)
        .hover_fill(p.surface_hover)
        .cursor(Cursor::Pointer)
        .child(text("+").font(FONT_LABEL).color(p.ink))
        .child(text("new chat").font(FONT_LABEL).color(p.ink))
        .child(spacer())
        .child(text("ctrl n").font(FONT_MONO_MICRO).color(p.ink_faint))
        .on_press_tx(|s: &mut AppState, tx| {
            s.new_chat();
            tx.focus("composer-input", false);
        });

    let mut sessions_col = col().w_full().gap(2.0);
    for sess in &state.sessions {
        let is_active = sess.id == state.active_session_id;
        let sid = sess.id;
        let has_msgs = !sess.messages.is_empty();
        let bg = if is_active { p.surface } else { p.sidebar };
        let fg = if is_active { p.ink } else { p.ink_mid };

        let mut item = row()
            .key(format!("sess-{sid}"))
            .w_full()
            .h(32.0)
            .px(10.0)
            .gap(6.0)
            .items_center()
            .radius(8.0)
            .fill(bg)
            .hover_fill(p.surface_hover)
            .cursor(Cursor::Pointer)
            .child(
                text(sess.title.clone())
                    .font(FONT_SMALL)
                    .color(fg)
                    .grow(1.0)
                    .shrink(),
            )
            .on_press(move |s: &mut AppState| s.select_session(sid));

        if is_active && has_msgs {
            item = item.child(
                el()
                    .key(format!("sess-del-{sid}"))
                    .label("Delete session")
                    .size(20.0, 20.0)
                    .center()
                    .radius(5.0)
                    .hover_fill(p.surface_active)
                    .cursor(Cursor::Pointer)
                    .child(text("×").font(FONT_SMALL).color(p.ink_dim))
                    .on_press(move |s: &mut AppState| s.delete_session(sid)),
            );
        }

        sessions_col = sessions_col.child(item);
    }

    let sessions_scroll = col()
        .key("sidebar-sessions-scroll")
        .w_full()
        .grow(1.0)
        .min_h(0.0)
        .shrink()
        .scroll(ScrollSpec { stick_bottom: false })
        .child(sessions_col);

    // Compact checkpoint selector section.
    let mut ckpt_list = col().w_full().gap(2.0);
    for ckpt in state.checkpoints.iter().take(5) {
        let is_active = ckpt.name == state.telemetry.active_checkpoint;
        let name = ckpt.name.clone();
        let fg = if is_active { p.ink } else { p.ink_dim };
        let bg = if is_active { p.surface } else { p.sidebar };
        let dot_el = if is_active {
            el().size(6.0, 6.0).radius(999.0).fill(p.ink)
        } else {
            el().size(6.0, 6.0).radius(999.0).border(1.0, p.ink_dim)
        };

        let row_el = row()
            .key(format!("ckpt-{}", ckpt.name))
            .w_full()
            .h(28.0)
            .px(9.0)
            .gap(8.0)
            .items_center()
            .radius(7.0)
            .fill(bg)
            .hover_fill(p.surface_hover)
            .cursor(Cursor::Pointer)
            .child(dot_el)
            .child(
                text(ckpt.short_label.clone())
                    .font(FONT_MONO_MICRO)
                    .color(fg)
                    .grow(1.0),
            )
            .child(
                text(if ckpt.signed { "sig" } else { "raw" })
                    .font(FONT_MONO_MICRO)
                    .color(p.ink_faint),
            )
            .on_press(move |s: &mut AppState| s.request_load_checkpoint(name.clone()));

        ckpt_list = ckpt_list.child(row_el);
    }

    let ckpt_section = col()
        .w_full()
        .pt(10.0)
        .gap(5.0)
        .border_sides([1.0, 0.0, 0.0, 0.0], p.hairline)
        .child(
            row()
                .w_full()
                .px(4.0)
                .justify_between()
                .items_center()
                .child(text("checkpoints").font(FONT_MICRO).color(p.ink_faint))
                .child(
                    text(format!("{:.1}m bf16", state.telemetry.params_m))
                        .font(FONT_MONO_MICRO)
                        .color(p.ink_faint),
                ),
        )
        .child(ckpt_list);

    let footer = col()
        .w_full()
        .pt(10.0)
        .px(4.0)
        .gap(3.0)
        .border_sides([1.0, 0.0, 0.0, 0.0], p.hairline)
        .child(
            text(format!("moe · {}", state.telemetry.moe_status))
                .font(FONT_MONO_MICRO)
                .color(p.ink_dim),
        )
        .child(
            text(format!("{} · zero-escape", state.telemetry.gpu_name))
                .font(FONT_MONO_MICRO)
                .color(p.ink_faint),
        );

    col()
        .key("sidebar")
        .w(SIDEBAR_W)
        .h_full()
        .shrink()
        .fill(p.sidebar)
        .border_sides([0.0, 1.0, 0.0, 0.0], p.hairline)
        .child(header)
        .child(
            col()
                .w_full()
                .grow(1.0)
                .min_h(0.0)
                .px(10.0)
                .pb(12.0)
                .gap(12.0)
                .child(new_chat_btn)
                .child(
                    col()
                        .w_full()
                        .grow(1.0)
                        .min_h(0.0)
                        .gap(5.0)
                        .child(
                            text("recent")
                                .font(FONT_MICRO)
                                .color(p.ink_faint)
                                .px(6.0),
                        )
                        .child(sessions_scroll),
                )
                .child(ckpt_section)
                .child(footer),
        )
}
