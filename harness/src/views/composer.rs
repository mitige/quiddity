//! Signature DeepSeek-inspired floating monochrome prompt composer card:
//! multi-line auto-grow text field (`Enter` sends, `Shift+Enter` newline),
//! left capability pills (`deepthink`, `rag`, `verify`), and right circular send/stop button.

use rune::{Cursor, El, Key, KeyEvent, Tx, auto_grow, col, el, row, spacer, text, text_input};

use crate::moe::ExpertPolicy;
use crate::state::{AppState, GenerationMode};
use crate::theme::{
    CONTENT_MAX_W, FONT_INPUT, FONT_LABEL, FONT_MICRO, FONT_MONO_MICRO, Palette,
};

fn toggle_pill(
    key: &'static str,
    label: String,
    sub: Option<&'static str>,
    active: bool,
    p: &Palette,
    on_click: impl Fn(&mut AppState) + 'static,
) -> El {
    let fill = if active { p.pill_on } else { p.pill_off };
    let border = if active { p.pill_on_border } else { p.border };
    let fg = if active { p.ink } else { p.ink_dim };

    let mut pill = row()
        .key(key)
        .h(28.0)
        .px(11.0)
        .gap(5.0)
        .items_center()
        .radius(999.0)
        .fill(fill)
        .border(1.0, border)
        .hover_fill(p.surface_hover)
        .cursor(Cursor::Pointer)
        .child(text(label).font(FONT_MICRO).color(fg));

    if let Some(detail) = sub {
        pill = pill.child(
            text(detail)
                .font(FONT_MONO_MICRO)
                .color(if active { p.ink_mid } else { p.ink_faint }),
        );
    }

    pill.on_press(on_click)
}

pub fn composer_card(state: &AppState, p: &Palette) -> El {
    let busy = state.telemetry.phase.is_busy();
    let generating = state.is_generating();
    let can_send = !busy && !state.composer.text.trim().is_empty();

    let field = text_input(&state.composer, FONT_INPUT)
        .key("composer-input")
        .label("Message haec")
        .placeholder("ask haec anything — rust, logic, local kb…", p.ink_faint)
        .color(p.ink)
        .w_full()
        .on_edit(|s: &mut AppState| &mut s.composer)
        .on_input_key(|s: &mut AppState, ev: &KeyEvent, tx: &mut Tx| match ev.key {
            Key::Enter if !ev.mods.shift && !ev.mods.alt => {
                if s.submit_prompt(None) {
                    tx.focus("composer-input", false);
                }
                true
            }
            Key::Escape if s.is_generating() => {
                s.stop_generation();
                true
            }
            _ => false,
        });

    let input_area = auto_grow(field, 1, 6);

    let expert_active = state.expert_policy != ExpertPolicy::HaecPure && state.telemetry.moe_active;
    let expert_pill = toggle_pill(
        "pill-expert",
        state.expert_policy.label().to_string(),
        Some(state.expert_policy.detail()),
        expert_active,
        p,
        |s| s.expert_policy = s.expert_policy.next(),
    );

    let mode_active = state.mode != GenerationMode::Fast;
    let mode_pill = toggle_pill(
        "pill-mode",
        state.mode.label().to_string(),
        Some(state.mode.detail()),
        mode_active,
        p,
        |s| s.mode = s.mode.next(),
    );

    let rag_pill = toggle_pill(
        "pill-rag",
        "rag".to_string(),
        None,
        state.rag_enabled,
        p,
        |s| s.rag_enabled = !s.rag_enabled,
    );

    let verify_pill = toggle_pill(
        "pill-verify",
        "verify".to_string(),
        None,
        state.verify_enabled,
        p,
        |s| s.verify_enabled = !s.verify_enabled,
    );

    let action_btn = if generating {
        el()
            .key("composer-stop")
            .label("Stop generation")
            .size(30.0, 30.0)
            .center()
            .radius(999.0)
            .fill(p.btn_primary_bg)
            .cursor(Cursor::Pointer)
            .child(
                el()
                    .size(9.0, 9.0)
                    .radius(2.0)
                    .fill(p.btn_primary_fg),
            )
            .on_press(|s: &mut AppState| s.stop_generation())
    } else {
        let bg = if can_send {
            p.btn_primary_bg
        } else {
            p.btn_disabled_bg
        };
        let fg = if can_send {
            p.btn_primary_fg
        } else {
            p.btn_disabled_fg
        };
        let mut btn = el()
            .key("composer-send")
            .label("Send message")
            .size(30.0, 30.0)
            .center()
            .radius(999.0)
            .fill(bg)
            .child(text("↑").font(FONT_LABEL).color(fg));
        if can_send {
            btn = btn
                .cursor(Cursor::Pointer)
                .on_press_tx(|s: &mut AppState, tx| {
                    if s.submit_prompt(None) {
                        tx.focus("composer-input", false);
                    }
                });
        }
        btn
    };

    let right_hint = if generating {
        if state.telemetry.tok_per_s > 0.1 {
            format!(
                "k={} · {:.0} tok/s",
                state.telemetry.k_current, state.telemetry.tok_per_s
            )
        } else {
            state.telemetry.phase.label()
        }
    } else if busy {
        state.telemetry.phase.label()
    } else {
        "shift+enter ↵".to_string()
    };

    let toolbar = row()
        .w_full()
        .items_center()
        .gap(6.0)
        .child(expert_pill)
        .child(mode_pill)
        .child(rag_pill)
        .child(verify_pill)
        .child(spacer())
        .child(text(right_hint).font(FONT_MONO_MICRO).color(p.ink_faint))
        .child(action_btn);

    col()
        .key("composer-card")
        .w_full()
        .max_w(CONTENT_MAX_W)
        .px(16.0)
        .pt(14.0)
        .pb(11.0)
        .gap(12.0)
        .radius(18.0)
        .fill(p.surface)
        .border(1.0, p.border)
        .child(input_area)
        .child(toolbar)
}
