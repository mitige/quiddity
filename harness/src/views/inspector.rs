//! Optional slim telemetry bar displaying honest live neural & hardware state
//! (Axiom A1: read-only antecedent metrics, zero optimization).

use rune::{El, row, spacer, text};

use crate::state::AppState;
use crate::theme::{FONT_MICRO, FONT_MONO_MICRO, Palette};

fn metric(label: &str, value: String, p: &Palette) -> El {
    row()
        .gap(5.0)
        .items_center()
        .child(text(label).font(FONT_MICRO).color(p.ink_faint))
        .child(text(value).font(FONT_MONO_MICRO).color(p.ink_mid))
}

fn sep(p: &Palette) -> El {
    text("·").font(FONT_MICRO).color(p.ink_faint)
}

pub fn telemetry_bar(state: &AppState, p: &Palette) -> El {
    let t = &state.telemetry;
    let vram_str = if t.vram_used_mib > 0.0 {
        format!(
            "{:.1}/{:.1}g",
            t.vram_used_mib / 1024.0,
            t.vram_total_mib / 1024.0
        )
    } else {
        "n/a".to_string()
    };
    let pwr_str = if t.power_w > 0.0 {
        format!("{:.0}w {}°c", t.power_w, t.temp_c)
    } else {
        "idle".to_string()
    };

    row()
        .key("telemetry-bar")
        .w_full()
        .h(34.0)
        .px(18.0)
        .gap(10.0)
        .items_center()
        .fill(p.sidebar)
        .border_sides([0.0, 0.0, 1.0, 0.0], p.hairline)
        .child(metric("k", format!("{}/{}", t.k_current, t.k_max), p))
        .child(sep(p))
        .child(metric("speed", format!("{:.1} tok/s", t.tok_per_s), p))
        .child(sep(p))
        .child(metric("H", format!("{:.2}", t.entropy), p))
        .child(sep(p))
        .child(metric("ccs", format!("{:.2}", t.ccs), p))
        .child(sep(p))
        .child(metric("crav", format!("{:.2}", t.craving), p))
        .child(sep(p))
        .child(metric("vram", vram_str, p))
        .child(sep(p))
        .child(metric("gpu", pwr_str, p))
        .child(spacer())
        .child(
            text(format!(
                "kb {} · ep {} · std {} · {}",
                t.rag_docs, t.episodic_count, t.haec_std_mods, t.moe_status
            ))
            .font(FONT_MONO_MICRO)
            .color(p.ink_faint),
        )
}
