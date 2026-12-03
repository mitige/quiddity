#![forbid(unsafe_code)]

//! `haec-harness` — Minimalistic DeepSeek-style full-Rust Rune UI desktop harness
//! directly coupled to the `marrow` v2 full-CUDA Rust engine (`LoopedKvCache`,
//! `LocalRagEngine`, `RustcWasmCompiler` + `cradle::WasmSandbox(Pulley)`, `NeuralSelfMirror`,
//! and `NvmlMonitor`).

mod engine;
mod moe;
mod parser;
mod state;
mod storage;
mod theme;
#[cfg(test)]
mod ui_tests;
mod views;

use rune::{App, AppSpec, Cursor, Cx, El, Key, KeyEvent, Tx, col, el, row, spacer, text};

use crate::engine::spawn_engine;
use crate::moe::ExpertPolicy;
use crate::state::{
    AppState, EngineCmd, EnginePhase, populate_demo_conversation, populate_demo_empty,
};
use crate::theme::{FONT_LABEL, FONT_MICRO, FONT_MONO_MICRO, Palette, palette};
use crate::views::chat::chat_area;
use crate::views::inspector::telemetry_bar;
use crate::views::sidebar::sidebar_view;

fn top_bar(state: &AppState, p: &Palette) -> El {
    let t = &state.telemetry;
    let dot_color = match t.phase {
        EnginePhase::Ready => p.dot_ready,
        EnginePhase::Error(_) => p.dot_warn,
        _ => p.dot_busy,
    };

    let mut left = row().gap(8.0).items_center();

    if !state.sidebar_open {
        left = left
            .child(
                el().key("topbar-sidebar-open")
                    .label("Open sidebar")
                    .h(28.0)
                    .px(9.0)
                    .center()
                    .radius(7.0)
                    .hover_fill(p.surface)
                    .cursor(Cursor::Pointer)
                    .child(
                        col()
                            .gap(3.0)
                            .items_center()
                            .child(el().size(13.0, 1.5).radius(1.0).fill(p.ink_mid))
                            .child(el().size(13.0, 1.5).radius(1.0).fill(p.ink_mid))
                            .child(el().size(13.0, 1.5).radius(1.0).fill(p.ink_mid)),
                    )
                    .on_press(|s: &mut AppState| s.sidebar_open = true),
            )
            .child(
                el().key("topbar-new-chat")
                    .label("New chat")
                    .h(28.0)
                    .px(9.0)
                    .center()
                    .radius(7.0)
                    .hover_fill(p.surface)
                    .cursor(Cursor::Pointer)
                    .child(text("+ new").font(FONT_MICRO).color(p.ink_mid))
                    .on_press_tx(|s: &mut AppState, tx| {
                        s.new_chat();
                        tx.focus("composer-input", false);
                    }),
            );
    }

    let model_tag = if t.moe_active && state.expert_policy != ExpertPolicy::HaecPure {
        format!("haec-moe · {} · {}", t.moe_status, t.active_short,)
    } else {
        format!(
            "haec-s2 · {}{}",
            t.active_short,
            if t.checkpoint_signed { " · sig" } else { "" }
        )
    };
    left = left.child(
        row()
            .gap(7.0)
            .items_center()
            .px(8.0)
            .py(4.0)
            .radius(8.0)
            .child(el().size(6.0, 6.0).radius(999.0).fill(dot_color))
            .child(text(model_tag).font(FONT_LABEL).color(p.ink_mid))
            .child(
                text(t.phase.label())
                    .font(FONT_MONO_MICRO)
                    .color(p.ink_faint),
            ),
    );

    let telemetry_btn = el()
        .key("topbar-telemetry-toggle")
        .label("Toggle telemetry")
        .h(28.0)
        .px(10.0)
        .center()
        .radius(7.0)
        .fill(if state.inspector_open {
            p.surface
        } else {
            p.canvas
        })
        .border(
            1.0,
            if state.inspector_open {
                p.border
            } else {
                p.hairline
            },
        )
        .hover_fill(p.surface_hover)
        .cursor(Cursor::Pointer)
        .child(
            text("telemetry")
                .font(FONT_MICRO)
                .color(if state.inspector_open {
                    p.ink
                } else {
                    p.ink_dim
                }),
        )
        .on_press(|s: &mut AppState| s.inspector_open = !s.inspector_open);

    row()
        .key("topbar")
        .w_full()
        .h(46.0)
        .px(16.0)
        .items_center()
        .border_sides([0.0, 0.0, 1.0, 0.0], p.hairline)
        .child(left)
        .child(spacer())
        .child(telemetry_btn)
}

fn view(state: &AppState, cx: &mut Cx<AppState>) -> El {
    let p = palette();
    let [top, right, bottom, left] = cx.safe_area();

    let mut main_pane = col()
        .key("main-pane")
        .grow(1.0)
        .min_w(0.0)
        .h_full()
        .fill(p.canvas)
        .child(top_bar(state, &p));

    if state.inspector_open {
        main_pane = main_pane.child(telemetry_bar(state, &p));
    }

    main_pane = main_pane.child(chat_area(state, &p));

    let mut root = row()
        .key("root")
        .w_full()
        .h_full()
        .pt(top)
        .pr(right)
        .pb(bottom)
        .pl(left)
        .fill(p.canvas);

    if state.sidebar_open {
        root = root.child(sidebar_view(state, &p));
    }

    root.child(main_pane)
}

fn on_key(state: &mut AppState, ev: &KeyEvent, tx: &mut Tx) -> bool {
    let primary = ev.mods.ctrl || ev.mods.cmd;
    match &ev.key {
        Key::Text(s) if primary && s.eq_ignore_ascii_case("n") => {
            state.new_chat();
            tx.focus("composer-input", false);
            true
        }
        Key::Text(s) if primary && s.eq_ignore_ascii_case("b") => {
            state.sidebar_open = !state.sidebar_open;
            true
        }
        Key::Text(s) if primary && s.eq_ignore_ascii_case("i") => {
            state.inspector_open = !state.inspector_open;
            true
        }
        Key::Escape if state.is_generating() => {
            state.stop_generation();
            true
        }
        _ => false,
    }
}

fn poll(state: &mut AppState, clock: f64, tx: &mut Tx) -> bool {
    state.clock = clock;
    let mut changed = state.drain_engine_events();

    if let Some((_, until)) = &state.copied_feedback {
        if clock >= *until {
            state.copied_feedback = None;
            changed = true;
        } else {
            tx.wake_at(*until);
        }
    }

    changed
}

fn main() {
    // Must run before Rune or the GPU engine spawn any thread (P0-2).
    if let Err(e) = marrow_cuda::ensure_deterministic_cublas_env() {
        eprintln!("warning: {e:#}");
    }
    rune::set_app_id("human");

    let mut spec = AppSpec::new("human", (1180.0, 780.0), AppState::new, view);
    spec.min_size = Some((720.0, 520.0));
    spec.scenes = &[
        ("empty", populate_demo_empty),
        ("conversation", populate_demo_conversation),
    ];
    spec.setup = Some(|state: &mut AppState, waker| {
        if !rune::is_headless() {
            state.engine = Some(spawn_engine(waker));
        }
    });
    spec.poll = Some(poll);
    spec.on_key = Some(on_key);

    let app = App::new(spec);
    let handle = app.handle();
    app.on_ready(move |_| {
        if !rune::is_headless() {
            handle.update(|s, tx| {
                tx.focus("composer-input", false);
                if let Some(eng) = &s.engine {
                    let _ = eng.tx.send(EngineCmd::Boot);
                }
            });
        }
    })
    .run();
}
