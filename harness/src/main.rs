#![forbid(unsafe_code)]

//! `haec-harness` (app id `human`) — the single unified quiddity Rune UI.
//!
//! Launches the thrive-identical twelve-panel monochrome shell (`quiddity-ui`) with the
//! chat column in workspace 1's center, directly coupled to the marrow v2 full-CUDA Rust
//! engine (`LoopedKvCache`, `LocalRagEngine`, `RustcWasmCompiler` + `cradle::WasmSandbox`,
//! `NeuralSelfMirror`, `NvmlMonitor`) and the option-B subprocess job runner that drives
//! every `marrow` CLI training/eval/research round from the train/eval panels.

mod engine;
mod moe;
mod parser;
mod shell;
mod state;
mod storage;
mod theme;
#[cfg(test)]
mod ui_tests;
mod views;

use quiddity_ui::state::QuiddityUiState;
use quiddity_ui::telemetry::UiSnapshot;
use quiddity_ui::tokens::{MIN_H, MIN_W, VIEWPORT_H, VIEWPORT_W};
use quiddity_ui::view::view_for_state;
use rune::{App, AppSpec, Cx, El, KeyEvent, Tx};

use crate::engine::spawn_engine;
use crate::shell::HarnessShell;
use crate::state::{EngineCmd, populate_demo_conversation, populate_demo_empty};

fn view(shell: &HarnessShell, _cx: &mut Cx<HarnessShell>) -> El {
    view_for_state::<HarnessShell>(shell)
}

fn scene_empty(s: &mut HarnessShell) {
    populate_demo_empty(&mut s.app);
    s.ui = QuiddityUiState::from_snapshot(UiSnapshot::idle());
}

fn scene_conversation(s: &mut HarnessShell) {
    populate_demo_conversation(&mut s.app);
    s.ui = QuiddityUiState::from_snapshot(UiSnapshot::turn());
}

fn main() {
    // Must run before Rune or the GPU engine spawn any thread (P0-2).
    if let Err(e) = marrow_cuda::ensure_deterministic_cublas_env() {
        eprintln!("warning: {e:#}");
    }
    rune::set_app_id("human");

    let mut spec = AppSpec::new("human", (VIEWPORT_W, VIEWPORT_H), HarnessShell::new, view);
    spec.min_size = Some((MIN_W, MIN_H));
    spec.scenes = &[
        ("empty", scene_empty),
        ("conversation", scene_conversation),
        ("idle", |s| s.ui = QuiddityUiState::named_scene("idle")),
        ("turn", |s| s.ui = QuiddityUiState::named_scene("turn")),
        ("verify", |s| s.ui = QuiddityUiState::named_scene("verify")),
        ("rsi", |s| s.ui = QuiddityUiState::named_scene("rsi")),
        ("dusk", |s| s.ui = QuiddityUiState::named_scene("dusk")),
        ("workspace", |s| s.ui = QuiddityUiState::named_scene("workspace")),
        ("minimized", |s| s.ui = QuiddityUiState::named_scene("minimized")),
        ("dark", |s| s.ui = QuiddityUiState::named_scene("dark")),
        ("light", |s| s.ui = QuiddityUiState::named_scene("light")),
    ];
    spec.setup = Some(|state: &mut HarnessShell, waker| {
        if !rune::is_headless() {
            state.app.engine = Some(spawn_engine(waker));
        }
    });
    spec.poll = Some(|s: &mut HarnessShell, clock: f64, tx: &mut Tx| s.poll(clock, tx));
    spec.on_key = Some(|s: &mut HarnessShell, ev: &KeyEvent, tx: &mut Tx| s.on_key(ev, tx));

    let app = App::new(spec);
    let handle = app.handle();
    app.on_ready(move |_| {
        if !rune::is_headless() {
            handle.update(|s, tx| {
                tx.focus("composer-input", false);
                if let Some(eng) = &s.app.engine {
                    let _ = eng.tx.send(EngineCmd::Boot);
                }
            });
        }
    })
    .run();
}
