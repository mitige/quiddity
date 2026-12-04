//! Monochrome prompt composer (thrive-token re-skin): multi-line auto-grow text field
//! (`Enter` sends, `Shift+Enter` newline), capability pills, and a circular send/stop button.
//! Generic over `ChatHost` so it lives inside the unified shell's chat column.

use quiddity_ui::tokens::lc;
use rune::{Cursor, El, Key, KeyEvent, Tx, auto_grow, col, el, row, spacer, text, text_input};

use crate::moe::ExpertPolicy;
use crate::state::{AppState, GenerationMode};
use crate::theme::{CONTENT_MAX_W, FONT_INPUT, FONT_LABEL, FONT_MICRO, FONT_MONO_MICRO, Palette};
use crate::views::{ChatHost, action, action_tx};

fn toggle_pill<S: ChatHost>(
    key: &'static str,
    label: String,
    sub: Option<&'static str>,
    active: bool,
    p: &Palette,
    on_click: impl Fn(&mut AppState) + 'static,
) -> El {
    let fill = if active { p.pill_on } else { p.pill_off };
    let border = if active { p.pill_on_border } else { p.border };
    let fg = if active { p.ink_inverse } else { p.ink_dim };

    let mut pill = row()
        .key(key)
        .h(24.0)
        .px(9.0)
        .gap(5.0)
        .center_y()
        .radius(7.0)
        .fill(fill)
        .border(1.0, border)
        .hover(fill)
        .cursor(Cursor::Pointer)
        .child(text(lc(&label)).font(FONT_MICRO).color(fg));

    if let Some(detail) = sub {
        pill = pill.child(text(lc(detail)).font(FONT_MONO_MICRO).color(if active {
            p.ink_inverse
        } else {
            p.ink_faint
        }));
    }

    action::<S>(pill, on_click)
}

pub fn composer_card<S: ChatHost>(state: &AppState, p: &Palette) -> El {
    let busy = state.telemetry.phase.is_busy();
    let generating = state.is_generating();
    let can_send = !busy && !state.composer.text.trim().is_empty();

    let field = text_input(&state.composer, FONT_INPUT)
        .key("composer-input")
        .label("message haec")
        .placeholder("ask haec anything — rust, logic, local kb…", p.ink_faint)
        .color(p.ink)
        .w_full()
        .on_edit(|s: &mut S| &mut s.app_mut().composer)
        .on_input_key(|s: &mut S, ev: &KeyEvent, tx: &mut Tx| match ev.key {
            Key::Enter if !ev.mods.shift && !ev.mods.alt => {
                if s.app_mut().submit_prompt(None) {
                    tx.focus("composer-input", false);
                }
                true
            }
            Key::Escape if s.app_mut().is_generating() => {
                s.app_mut().stop_generation();
                true
            }
            _ => false,
        });

    let input_area = auto_grow(field, 1, 6);

    let expert_active = state.expert_policy != ExpertPolicy::HaecPure && state.telemetry.moe_active;
    let expert_pill = toggle_pill::<S>(
        "pill-expert",
        state.expert_policy.label().to_string(),
        Some(state.expert_policy.detail()),
        expert_active,
        p,
        |s| s.expert_policy = s.expert_policy.next(),
    );

    let mode_active = state.mode != GenerationMode::Fast;
    let mode_pill = toggle_pill::<S>(
        "pill-mode",
        state.mode.label().to_string(),
        Some(state.mode.detail()),
        mode_active,
        p,
        |s| s.mode = s.mode.next(),
    );

    let rag_pill = toggle_pill::<S>("pill-rag", "rag".to_string(), None, state.rag_enabled, p, |s| {
        s.rag_enabled = !s.rag_enabled
    });

    let verify_pill =
        toggle_pill::<S>("pill-verify", "verify".to_string(), None, state.verify_enabled, p, |s| {
            s.verify_enabled = !s.verify_enabled
        });

    let action_btn = if generating {
        action::<S>(
            el().key("composer-stop")
                .label("stop generation")
                .size(30.0, 30.0)
                .center()
                .radius(999.0)
                .fill(p.btn_primary_bg)
                .cursor(Cursor::Pointer)
                .child(el().size(9.0, 9.0).radius(2.0).fill(p.btn_primary_fg)),
            |s| s.stop_generation(),
        )
    } else {
        let bg = if can_send { p.btn_primary_bg } else { p.btn_disabled_bg };
        let fg = if can_send { p.btn_primary_fg } else { p.btn_disabled_fg };
        let btn = el()
            .key("composer-send")
            .label("send message")
            .size(30.0, 30.0)
            .center()
            .radius(999.0)
            .fill(bg)
            .child(text("↑").font(FONT_LABEL).color(fg));
        if can_send {
            action_tx::<S>(btn.cursor(Cursor::Pointer), |s, tx| {
                if s.submit_prompt(None) {
                    tx.focus("composer-input", false);
                }
            })
        } else {
            btn.disabled(true).cursor(Cursor::NotAllowed)
        }
    };

    let right_hint = if generating {
        if state.telemetry.tok_per_s > 0.1 {
            format!("k={}  {:.0} tok/s", state.telemetry.k_current, state.telemetry.tok_per_s)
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
        .center_y()
        .gap(6.0)
        .child(expert_pill)
        .child(mode_pill)
        .child(rag_pill)
        .child(verify_pill)
        .child(spacer())
        .child(text(lc(&right_hint)).font(FONT_MONO_MICRO).color(p.ink_faint))
        .child(action_btn);

    col()
        .key("composer-card")
        .w_full()
        .max_w(CONTENT_MAX_W)
        .px(14.0)
        .pt(12.0)
        .pb(10.0)
        .gap(10.0)
        .radius(12.0)
        .fill(p.surface)
        .border(1.0, p.border)
        .child(input_area)
        .child(toolbar)
}
