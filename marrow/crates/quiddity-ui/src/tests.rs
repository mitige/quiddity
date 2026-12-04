#![forbid(unsafe_code)]

//! Comprehensive automated `rune::Runtime` layout, zero-chroma `OKLab`, lowercase,
//! zero-chrome, floating panel drag/clamp/Escape-rollback, workspace carry,
//! telemetry slot, software trace PNG snapshot, job coverage-matrix, and ergonomics
//! audit tests for `quiddity-ui`. Ported from `thrive-ui` tests.rs (frozen `104e92e`);
//! all GPU-free (the trace rasterizer is software; full-GUI shots are `#[ignore]`).

use crate::adapter::{AdapterEvent, UiAdapter, vram_gate_ok};
use crate::host::{
    DesktopShell, build_desktop_app, coalesce_intents, load_layout, render_trace_rgba,
    save_layout, write_png,
};
use crate::state::{
    CAMERA_FOV_RANGE, EVENT_FILTER_ALL, ORBIT_DIST_RANGE, PANEL_MIN_H, PANEL_MIN_W, PanelKind,
    QuiddityUiState, UiLayout,
};
use crate::telemetry::{
    BoundedLatestSlot, ControlPolicy, FUEL_RANGE, GenerationMode, InspectorCameraMode, JobKind,
    MotorProfileMode, PlantedTrap, ProbePreset, UiEventEntry, UiEventKind, UiIntent,
    UiIntentQueue, UiSnapshot,
};
use crate::tokens::{MonoTheme, TOP_BAR_H, VIEWPORT_H, VIEWPORT_W, lc};
use crate::view::view_for;
use rune::{Color, Cx, Env, Key, KeyEvent, Mods, Runtime};
use std::path::PathBuf;
use std::sync::Arc;

/// The 8 quiddity demo scenes (thrive's names are kept as aliases in `named_scene`).
const ALL_NAMED_SCENES: [&str; 8] = [
    "empty",
    "idle",
    "turn",
    "verify",
    "rsi",
    "dusk",
    "workspace",
    "minimized",
];

fn runtime(state: QuiddityUiState) -> Runtime<QuiddityUiState> {
    let mut rt = Runtime::new(
        state,
        |s, _cx: &mut Cx<QuiddityUiState>| view_for(s),
        (VIEWPORT_W, VIEWPORT_H),
        Env::new(true, 1.0),
    );
    rt.on_key = Some(|s, ev, _tx| s.handle_key_event(ev));
    rt.frame(0.0);
    rt.frame(0.016);
    rt
}

fn settle(rt: &mut Runtime<QuiddityUiState>) {
    thread_local! {
        static CLOCK: std::cell::Cell<f64> = const { std::cell::Cell::new(1.0) };
    }
    for _ in 0..20 {
        let now = CLOCK.with(|c| {
            c.set(c.get() + 1.0 / 60.0);
            c.get()
        });
        rt.frame(now);
    }
}

fn press(rt: &mut Runtime<QuiddityUiState>, key: &str) {
    let (x, y) = rt
        .find(key)
        .unwrap_or_else(|| panic!("expected interactive element key `{key}`"));
    rt.pointer_move(x, y);
    rt.pointer_down(x, y);
    rt.pointer_up(x, y);
    settle(rt);
}

fn assert_zero_chroma_color(c: Color, context: &str) {
    assert!(
        (c.r - c.g).abs() < 1e-4 && (c.g - c.b).abs() < 1e-4,
        "chromatic RGB color in {context}: {c:?}"
    );
    let lab = c.to_oklab();
    assert!(
        lab[1].abs() < 1e-4 && lab[2].abs() < 1e-4,
        "non-zero OKLab chroma in {context}: lab={lab:?} rgba={c:?}"
    );
}

#[test]
fn monochrome_oklab_tokens_and_all_8_scenes_are_strictly_zero_chroma() {
    for dark in [true, false] {
        let theme = MonoTheme::for_appearance(dark);
        for (idx, c) in theme.all_colors().into_iter().enumerate() {
            assert_zero_chroma_color(c, &format!("theme dark={dark} token[{idx}]"));
        }
    }

    for scene_name in ALL_NAMED_SCENES {
        for force_dark in [true, false] {
            let mut st = QuiddityUiState::named_scene(scene_name);
            st.dark = force_dark;
            let rt = runtime(st);
            let elements = rt.elements();
            assert!(
                !elements.is_empty(),
                "scene `{scene_name}` dark={force_dark} rendered zero elements"
            );
            for e in &elements {
                assert_zero_chroma_color(
                    e.fill,
                    &format!("scene={scene_name} dark={force_dark} key={:?} fill", e.key),
                );
                if let Some(bc) = e.border_color {
                    assert_zero_chroma_color(
                        bc,
                        &format!("scene={scene_name} dark={force_dark} key={:?} border_color", e.key),
                    );
                }
                if let Some(tc) = e.text_color {
                    assert_zero_chroma_color(
                        tc,
                        &format!("scene={scene_name} dark={force_dark} key={:?} text_color", e.key),
                    );
                }
            }
        }
    }
}

#[test]
fn lowercase_everywhere_and_zero_middle_dots_across_all_8_scenes() {
    assert_eq!(lc("QUIDDITY · P1 · Status"), "quiddity   p1   status");

    for scene_name in ALL_NAMED_SCENES {
        let rt = runtime(QuiddityUiState::named_scene(scene_name));
        for e in rt.elements() {
            for s in [e.text.as_deref(), e.label.as_deref()].into_iter().flatten() {
                assert!(
                    !s.chars().any(|ch| ch.is_uppercase()),
                    "uppercase char found in scene={scene_name} key={:?}: {s:?}",
                    e.key
                );
                assert!(
                    !s.contains('·'),
                    "middle-dot separator found in scene={scene_name} key={:?}: {s:?}",
                    e.key
                );
            }
        }
    }
}

#[test]
fn zero_panel_meta_zero_double_titles_and_zero_status_footer() {
    // ws1 (arena/choice/population/mind), ws2 (league/system), ws3 (sandbox/events/view),
    // ws4 (train/eval), ws5 (research).
    for ws in [0usize, 1, 2, 3, 4] {
        let mut st = QuiddityUiState::named_scene("turn");
        st.switch_workspace(ws);
        let rt = runtime(st);

        assert!(
            rt.find("dock-bar").is_none(),
            "dock-bar must be completely absent on workspace {ws} when nothing is minimized"
        );

        let elements = rt.elements();
        let expected_panels: &[PanelKind] = match ws {
            0 => &[PanelKind::Arena, PanelKind::Choice, PanelKind::Population, PanelKind::Mind],
            1 => &[PanelKind::League, PanelKind::System],
            2 => &[PanelKind::Sandbox, PanelKind::Events, PanelKind::View],
            3 => &[PanelKind::Train, PanelKind::Eval],
            _ => &[PanelKind::Research],
        };

        for &kind in expected_panels {
            let header_key = format!("drag-{}", kind.title());
            let (header_idx, _) = elements
                .iter()
                .enumerate()
                .find(|(_, e)| e.key.as_deref() == Some(header_key.as_str()))
                .unwrap_or_else(|| panic!("missing header `{header_key}`"));

            let direct_children: Vec<_> = elements
                .iter()
                .filter(|e| e.parent == Some(header_idx))
                .collect();
            assert_eq!(
                direct_children.len(),
                2,
                "panel header `{header_key}` must contain strictly 2 children, got {:?}",
                direct_children.iter().map(|c| (&c.key, &c.text)).collect::<Vec<_>>()
            );
            assert_eq!(direct_children[0].text.as_deref(), Some(kind.title()));
            assert_eq!(
                direct_children[1].key.as_deref(),
                Some(format!("min-{}", kind.title()).as_str())
            );

            let scroll_key = format!("scroll-{}", kind.title());
            let scroll_idx = elements
                .iter()
                .position(|e| e.key.as_deref() == Some(scroll_key.as_str()))
                .unwrap_or_else(|| panic!("missing scroll body `{scroll_key}`"));

            for (idx, elem) in elements.iter().enumerate() {
                if idx == scroll_idx {
                    continue;
                }
                let mut cur = elem.parent;
                let mut inside_body = false;
                while let Some(p) = cur {
                    if p == scroll_idx {
                        inside_body = true;
                        break;
                    }
                    cur = elements[p].parent;
                }
                if inside_body
                    && let Some(ref txt) = elem.text
                {
                    assert_ne!(
                        txt.trim(),
                        kind.title(),
                        "double title `{}` inside body of panel `{}` (key={:?})",
                        txt,
                        kind.title(),
                        elem.key
                    );
                }
            }
        }
    }
}

#[test]
fn zero_pairwise_overlap_on_all_workspaces_with_open_center_viewport() {
    for (ws, expected) in [
        (0usize, vec![PanelKind::Arena, PanelKind::Choice, PanelKind::Population, PanelKind::Mind]),
        (1usize, vec![PanelKind::League, PanelKind::System]),
        (2usize, vec![PanelKind::Sandbox, PanelKind::Events, PanelKind::View]),
        (3usize, vec![PanelKind::Train, PanelKind::Eval]),
        (4usize, vec![PanelKind::Research]),
    ] {
        let mut st = QuiddityUiState::named_scene("turn");
        st.switch_workspace(ws);
        let rt = runtime(st);
        let elements = rt.elements();

        let top_bar = elements
            .iter()
            .find(|e| e.key.as_deref() == Some("top-bar"))
            .expect("top-bar present");
        assert!(top_bar.rect[1].abs() < 1.0);
        assert!((top_bar.rect[3] - TOP_BAR_H).abs() < 1.0);

        let mut rects = Vec::new();
        for kind in expected {
            let e = elements
                .iter()
                .find(|e| e.key.as_deref() == Some(kind.key_id()))
                .unwrap_or_else(|| panic!("missing {} on workspace {ws}", kind.key_id()));
            assert!(
                e.rect[0] >= 0.0
                    && e.rect[1] >= TOP_BAR_H
                    && e.rect[0] + e.rect[2] <= VIEWPORT_W + 0.5
                    && e.rect[1] + e.rect[3] <= VIEWPORT_H + 0.5,
                "{:?} out of bounds on workspace {ws}: {:?}",
                kind,
                e.rect
            );
            rects.push((kind, e.rect));
        }

        for i in 0..rects.len() {
            for j in (i + 1)..rects.len() {
                let (ka, a) = rects[i];
                let (kb, b) = rects[j];
                let overlap_x = a[0] < b[0] + b[2] && a[0] + a[2] > b[0];
                let overlap_y = a[1] < b[1] + b[3] && a[1] + a[3] > b[1];
                assert!(
                    !(overlap_x && overlap_y),
                    "panels {ka:?} ({a:?}) and {kb:?} ({b:?}) overlap on workspace {ws}"
                );
            }
        }

        if ws == 0 {
            let left_edge = rects
                .iter()
                .filter(|(k, _)| matches!(k, PanelKind::Arena | PanelKind::Choice))
                .map(|(_, r)| r[0] + r[2])
                .fold(0.0_f32, f32::max);
            let right_edge = rects
                .iter()
                .filter(|(k, _)| matches!(k, PanelKind::Population | PanelKind::Mind))
                .map(|(_, r)| r[0])
                .fold(VIEWPORT_W, f32::min);
            assert!(
                right_edge - left_edge >= 500.0,
                "center trace opening too narrow: left={left_edge}, right={right_edge}"
            );
        }
    }
}

/// thrive's exact 9 default rects must be preserved (spec §1.2 / §6a).
#[test]
fn default_panels_keep_thrive_exact_nine_rects() {
    let panels = QuiddityUiState::default_panels();
    let want: [(PanelKind, usize, (f32, f32, f32, f32)); 9] = [
        (PanelKind::Arena, 0, (16.0, 56.0, 316.0, 334.0)),
        (PanelKind::Choice, 0, (16.0, 402.0, 316.0, 342.0)),
        (PanelKind::Population, 0, (948.0, 56.0, 316.0, 334.0)),
        (PanelKind::Mind, 0, (948.0, 402.0, 316.0, 342.0)),
        (PanelKind::League, 1, (16.0, 56.0, 616.0, 688.0)),
        (PanelKind::System, 1, (648.0, 56.0, 616.0, 688.0)),
        (PanelKind::Sandbox, 2, (16.0, 56.0, 316.0, 688.0)),
        (PanelKind::Events, 2, (948.0, 56.0, 316.0, 420.0)),
        (PanelKind::View, 2, (948.0, 488.0, 316.0, 256.0)),
    ];
    for (kind, ws, rect) in want {
        let p = panels.iter().find(|p| p.kind == kind).unwrap();
        assert_eq!(p.workspace, ws, "{kind:?} workspace");
        assert_eq!((p.x, p.y, p.w, p.h), rect, "{kind:?} rect");
    }
    // New panels: train/eval on ws4 (idx3), research on ws5 (idx4).
    let train = panels.iter().find(|p| p.kind == PanelKind::Train).unwrap();
    assert_eq!((train.workspace, train.x, train.y, train.w, train.h), (3, 16.0, 56.0, 616.0, 688.0));
    let eval = panels.iter().find(|p| p.kind == PanelKind::Eval).unwrap();
    assert_eq!((eval.workspace, eval.x, eval.y, eval.w, eval.h), (3, 648.0, 56.0, 616.0, 688.0));
    let research = panels.iter().find(|p| p.kind == PanelKind::Research).unwrap();
    assert_eq!((research.workspace, research.x, research.y, research.w, research.h), (4, 16.0, 56.0, 1248.0, 688.0));
    assert_eq!(panels.len(), 12);
}

#[test]
fn mouse_drag_clamping_escape_rollback_z_order_and_dock_minimize_restore() {
    let mut rt = runtime(QuiddityUiState::named_scene("turn"));

    let initial_z_mind = rt.state.panel(PanelKind::Mind).z_order;
    rt.state.focus_panel(PanelKind::Arena);
    assert_eq!(rt.state.focused_panel, PanelKind::Arena);
    assert!(rt.state.panel(PanelKind::Arena).z_order > initial_z_mind);

    let orig_x = rt.state.panel(PanelKind::Choice).x;
    let orig_y = rt.state.panel(PanelKind::Choice).y;
    let (hx, hy) = rt.find("drag-choice").expect("drag-choice handle");
    rt.pointer_move(hx, hy);
    rt.pointer_down(hx, hy);
    rt.pointer_move(hx + 64.0, hy - 32.0);
    rt.pointer_up(hx + 64.0, hy - 32.0);
    settle(&mut rt);

    let moved = rt.state.panel(PanelKind::Choice);
    assert!(
        (moved.x - (orig_x + 64.0)).abs() < 2.0 && (moved.y - (orig_y - 32.0)).abs() < 2.0,
        "expected drag delta (+64, -32), got ({orig_x}, {orig_y}) -> ({}, {})",
        moved.x, moved.y
    );
    assert_eq!(rt.state.focused_panel, PanelKind::Choice);

    let (hx2, hy2) = rt.find("drag-choice").expect("drag-choice handle");
    rt.pointer_move(hx2, hy2);
    rt.pointer_down(hx2, hy2);
    rt.pointer_move(hx2 - 2000.0, hy2 - 2000.0);
    rt.pointer_up(hx2 - 2000.0, hy2 - 2000.0);
    settle(&mut rt);

    let clamped = rt.state.panel(PanelKind::Choice);
    assert!(
        (clamped.x - 8.0).abs() < 1.0 && (clamped.y - (TOP_BAR_H + 4.0)).abs() < 1.0,
        "panel must clamp to top-left safe bounds, got ({}, {})",
        clamped.x, clamped.y
    );

    let pre_esc_x = rt.state.panel(PanelKind::Population).x;
    let pre_esc_y = rt.state.panel(PanelKind::Population).y;
    let (px, py) = rt.find("drag-population").expect("drag-population handle");
    rt.pointer_move(px, py);
    rt.pointer_down(px, py);
    rt.pointer_move(px - 140.0, py + 90.0);
    rt.frame(2.0);
    assert!(
        (rt.state.panel(PanelKind::Population).x - pre_esc_x).abs() > 20.0,
        "panel should have moved before Escape cancel"
    );
    rt.key(KeyEvent { key: Key::Escape, mods: Mods::default() });
    rt.pointer_up(px - 140.0, py + 90.0);
    settle(&mut rt);

    let rolled = rt.state.panel(PanelKind::Population);
    assert!(
        (rolled.x - pre_esc_x).abs() < 1.0 && (rolled.y - pre_esc_y).abs() < 1.0,
        "Escape during drag must roll back to ({pre_esc_x}, {pre_esc_y}), got ({}, {})",
        rolled.x, rolled.y
    );

    assert!(rt.find("dock-bar").is_none());
    press(&mut rt, "min-choice");
    assert!(rt.state.panel(PanelKind::Choice).minimized);
    assert!(rt.find("panel-choice").is_none());
    assert!(rt.find("dock-bar").is_some());
    assert!(rt.find("dock-choice").is_some());

    press(&mut rt, "min-arena");
    assert!(rt.state.panel(PanelKind::Arena).minimized);
    assert!(rt.find("dock-arena").is_some());

    press(&mut rt, "dock-choice");
    assert!(!rt.state.panel(PanelKind::Choice).minimized);
    assert!(rt.find("panel-choice").is_some());
    assert!(rt.find("dock-bar").is_some());

    press(&mut rt, "dock-arena");
    assert!(!rt.state.panel(PanelKind::Arena).minimized);
    assert!(rt.find("panel-arena").is_some());
    assert!(rt.find("dock-bar").is_none());
}

#[test]
fn super_alt_arrow_and_fallback_carry_focused_panel_and_create_workspace() {
    let tel = Arc::new(BoundedLatestSlot::with_initial(UiSnapshot::turn()));
    let intents = Arc::new(UiIntentQueue::default());
    let mut rt = build_desktop_app(tel, intents, false)
        .headless_runtime((VIEWPORT_W, VIEWPORT_H), Env::new(true, 1.0));
    rt.frame(0.0);

    // Default has Workspaces [1, 2, 3, 4, 5]. Switch to Workspace 2 (idx 1), focus `system`.
    rt.state.ui.switch_workspace(1);
    rt.state.ui.focus_panel(PanelKind::System);
    rt.frame(0.016);
    assert_eq!(rt.state.ui.workspaces, vec![1, 2, 3, 4, 5]);
    assert_eq!(rt.state.ui.active_workspace, 1);

    // Super + Alt + Right carries `system` into Workspace 3.
    rt.key(KeyEvent { key: Key::Right, mods: Mods { logo: true, alt: true, ..Mods::default() } });
    rt.frame(0.032);
    assert_eq!(rt.state.ui.active_workspace, 2);
    assert_eq!(rt.state.ui.panel(PanelKind::System).workspace, 2);
    assert_eq!(rt.state.ui.panel(PanelKind::League).workspace, 1);
    assert!(rt.find("panel-system").is_some());
    assert!(rt.find("panel-league").is_none());

    // Super + Alt + Left carries `system` back to Workspace 2.
    rt.key(KeyEvent { key: Key::Left, mods: Mods { logo: true, alt: true, ..Mods::default() } });
    rt.frame(0.048);
    assert_eq!(rt.state.ui.active_workspace, 1);
    assert_eq!(rt.state.ui.panel(PanelKind::System).workspace, 1);
    assert!(rt.find("panel-league").is_some());

    // Fallback Ctrl + Alt + Shift + Right carries `system` into Workspace 3.
    rt.key(KeyEvent { key: Key::Right, mods: Mods { ctrl: true, alt: true, shift: true, ..Mods::default() } });
    rt.frame(0.064);
    assert_eq!(rt.state.ui.active_workspace, 2);
    assert_eq!(rt.state.ui.panel(PanelKind::System).workspace, 2);

    // Carry to the last workspace (idx 4), then Super + Alt + Right creates Workspace 6.
    rt.state.ui.switch_workspace(4);
    rt.state.ui.focus_panel(PanelKind::System);
    rt.state.ui.panel_mut(PanelKind::System).workspace = 4;
    rt.frame(0.080);
    rt.key(KeyEvent { key: Key::Right, mods: Mods { logo: true, alt: true, ..Mods::default() } });
    rt.frame(0.096);
    assert_eq!(rt.state.ui.workspaces, vec![1, 2, 3, 4, 5, 6]);
    assert_eq!(rt.state.ui.panel(PanelKind::System).workspace, 5);
}

#[test]
fn top_bar_and_panel_controls_emit_intents_and_mutate_state() {
    let mut rt = runtime(QuiddityUiState::named_scene("rsi"));

    press(&mut rt, "btn-train");
    press(&mut rt, "btn-dusk");
    press(&mut rt, "btn-motor");
    press(&mut rt, "btn-3d-mode");
    press(&mut rt, "btn-theme");
    press(&mut rt, "cam-loops");
    press(&mut rt, "ov-fov");
    let (bx, by) = rt.find("scroll-arena").expect("arena body");
    rt.wheel_xy(bx, by, 0.0, -400.0);
    settle(&mut rt);
    press(&mut rt, "arena-next");
    press(&mut rt, "fmt-fast");
    press(&mut rt, "trap-p1");

    // training_active is host-owned (job runner): btn-train emits StopJob, no optimistic flip.
    assert!(rt.state.training_active);
    assert_eq!(rt.state.motor_profile, MotorProfileMode::Machine);
    assert!(!rt.state.monochrome_3d);
    assert!(!rt.state.dark);
    assert_eq!(rt.state.snapshot.arena.arena_idx, 1);
    assert_eq!(rt.state.snapshot.arena.team_format, GenerationMode::Fast);
    assert_eq!(rt.state.snapshot.arena.camera_mode, InspectorCameraMode::Loops);
    assert!(!rt.state.snapshot.arena.show_fov_cone);
    assert_eq!(rt.state.snapshot.choice.active_trap, PlantedTrap::P1);

    press(&mut rt, "ws-1");
    assert_eq!(rt.state.active_workspace, 1);
    press(&mut rt, "btn-experts");
    press(&mut rt, "btn-ckpt-verify");
    // Only the host may report a live bridge or a verified checkpoint: no optimistic fake.
    assert!(rt.state.snapshot.league.experts_connected);

    let intents = rt.state.drain_intents();
    assert!(intents.contains(&UiIntent::StopJob));
    assert!(intents.contains(&UiIntent::RunDusk));
    assert!(intents.contains(&UiIntent::SetMotorProfile(MotorProfileMode::Machine)));
    assert!(intents.contains(&UiIntent::SetMonochrome3d(false)));
    assert!(intents.contains(&UiIntent::SelectArena(1)));
    assert!(intents.contains(&UiIntent::SetTeamFormat(GenerationMode::Fast)));
    assert!(intents.contains(&UiIntent::SetCameraMode(InspectorCameraMode::Loops)));
    assert!(intents.contains(&UiIntent::SelectPlantedTrap(PlantedTrap::P1)));
    assert!(intents.contains(&UiIntent::SetRlBotBridge(false)));
    assert!(intents.contains(&UiIntent::SaveAndVerifyCheckpoint));
}

#[test]
fn bounded_latest_slot_and_intent_queue_sync_cleanly_through_desktop_shell() {
    let slot = Arc::new(BoundedLatestSlot::new());
    let queue = Arc::new(UiIntentQueue::new(16));

    assert!(slot.latest().is_none());
    let seq1 = slot.publish(UiSnapshot::empty());
    let seq2 = slot.publish(UiSnapshot::verify());
    assert!(seq2 > seq1);

    let mut shell = DesktopShell::new(Arc::clone(&slot), Arc::clone(&queue), false);
    assert!(shell.ui.snapshot.choice.veto_active);

    slot.publish(UiSnapshot::dusk());
    shell.ui.toggle_sim_paused();
    assert!(shell.poll_step());
    assert!(shell.ui.snapshot.mind.dusk_active);
    let drained = queue.drain();
    assert_eq!(drained, vec![UiIntent::SetSimPaused(true)]);
}

/// GPU-free software trace PNG snapshots with zero-chroma pixels (replaces thrive's 3D golden).
#[test]
fn software_trace_snapshots_render_pngs_with_zero_chroma_pixels() {
    let out_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../../results/ui_snapshots");
    std::fs::create_dir_all(&out_dir).expect("create results/ui_snapshots directory");

    for scene_name in ALL_NAMED_SCENES {
        let ui = QuiddityUiState::named_scene(scene_name);
        let (w, h) = (640u32, 360u32);
        let rgba = render_trace_rgba(&ui.snapshot.arena.scene, w, h, true, true);
        let path = out_dir.join(format!("trace-{scene_name}.png"));
        write_png(&path, w, h, &rgba).unwrap_or_else(|e| panic!("write {}: {e:#}", path.display()));

        let file = std::fs::File::open(&path).expect("reopen snapshot png");
        let decoder = png::Decoder::new(std::io::BufReader::new(file));
        let mut reader = decoder.read_info().expect("valid png header");
        let mut decoded = vec![0u8; reader.output_buffer_size().expect("png buffer size")];
        let info = reader.next_frame(&mut decoded).expect("decode png frame");
        assert_eq!((info.width, info.height), (w, h));

        let mut min_luma = 255u8;
        let mut max_luma = 0u8;
        for px in decoded[..info.buffer_size()].chunks_exact(4) {
            let (r, g, b, a) = (px[0], px[1], px[2], px[3]);
            assert_eq!(a, 255, "opaque alpha expected in trace-{scene_name}.png");
            assert!(
                (r as i32 - g as i32).abs() <= 1 && (g as i32 - b as i32).abs() <= 1,
                "chromatic pixel in trace-{scene_name}.png: ({r},{g},{b},{a})"
            );
            min_luma = min_luma.min(r);
            max_luma = max_luma.max(r);
        }
        assert!(
            max_luma.saturating_sub(min_luma) >= 20,
            "trace-{scene_name}.png needs visible contrast ({min_luma}..={max_luma})"
        );
    }
}

// ---------------------------------------------------------------- sandbox / events / view

/// Turn snapshot plus a live cradle readout (exec rows, mixed-case events).
fn live_snapshot() -> UiSnapshot {
    let mut snap = UiSnapshot::turn();
    let sb = &mut snap.sandbox;
    sb.live = true;
    sb.sandbox_available = true;
    sb.elapsed_s = 12.5;
    sb.rustc_calls = 3;
    sb.tests_passed = 24;
    sb.events = (0..20)
        .map(|i| UiEventEntry {
            seq: i,
            time: i as f32 * 0.5,
            kind: UiEventKind::ALL[i as usize % UiEventKind::ALL.len()],
            text: format!("Event Number {i} With CAPS"),
        })
        .collect();
    sb.total_events = 20;
    snap
}

fn live_state_on_ws3() -> QuiddityUiState {
    let mut st = QuiddityUiState::from_snapshot(live_snapshot());
    st.switch_workspace(2);
    st
}

fn rect_of(rt: &Runtime<QuiddityUiState>, key: &str) -> [f32; 4] {
    rt.elements()
        .iter()
        .find(|e| e.key.as_deref() == Some(key))
        .unwrap_or_else(|| panic!("missing element `{key}`"))
        .rect
}

#[test]
fn workspace_3_panels_are_zero_chroma_and_lowercase_in_both_themes() {
    for dark in [true, false] {
        let mut st = live_state_on_ws3();
        st.dark = dark;
        st.status_note = "Saved Capture To /Tmp/X.PNG".into();
        let rt = runtime(st);
        for key in ["panel-sandbox", "panel-events", "panel-view", "slider-fuel", "slider-fov"] {
            assert!(rt.find(key).is_some(), "missing `{key}` on workspace 3");
        }
        for e in rt.elements() {
            assert_zero_chroma_color(e.fill, &format!("ws3 key={:?} fill", e.key));
            if let Some(c) = e.border_color {
                assert_zero_chroma_color(c, &format!("ws3 key={:?} border", e.key));
            }
            if let Some(c) = e.text_color {
                assert_zero_chroma_color(c, &format!("ws3 key={:?} text", e.key));
            }
            for txt in [e.text.as_deref(), e.label.as_deref()].into_iter().flatten() {
                assert!(
                    !txt.chars().any(char::is_uppercase) && !txt.contains('·'),
                    "ws3 text not sober (key={:?}): {txt:?}",
                    e.key
                );
            }
        }
    }
}

#[test]
fn sandbox_panel_controls_emit_host_intents() {
    let mut rt = runtime(live_state_on_ws3());
    for key in [
        "sb-play", "sb-step", "sb-kickoff", "sb-reset-match",
        "policy-static-only", "fuel-tight", "sb-boost",
        "launch-search", "launch-spin", "exec-row-2",
    ] {
        press(&mut rt, key);
    }
    assert_eq!(rt.state.exec_inspect, Some(3));
    assert_eq!(rt.state.snapshot.sandbox.policy, ControlPolicy::StaticOnly);
    assert!(rt.state.snapshot.sandbox.ignore_wall_cap);
    let intents = rt.state.drain_intents();
    for want in [
        UiIntent::SetSimPaused(true),
        UiIntent::StepSim,
        UiIntent::ResetKickoff,
        UiIntent::ResetMatch,
        UiIntent::SetControlPolicy(ControlPolicy::StaticOnly),
        UiIntent::SetUnlimitedBoost(true),
        UiIntent::LaunchBall(ProbePreset::BinarySearch),
        UiIntent::LaunchBall(ProbePreset::SpinLoop),
    ] {
        assert!(intents.contains(&want), "missing {want:?} in {intents:?}");
    }
    assert!(intents.iter().any(|i| matches!(i, UiIntent::SetGravity(g) if (*g - 10_000.0).abs() < 1.0)));
}

#[test]
fn disabled_sandbox_policy_chips_never_act() {
    let mut snap = live_snapshot();
    snap.sandbox.sandbox_available = false;
    let mut st = QuiddityUiState::from_snapshot(snap);
    st.switch_workspace(2);
    let mut rt = runtime(st);
    let before = format!("{:?}", rt.state.snapshot.sandbox.policy);
    press(&mut rt, "policy-pulley");
    press(&mut rt, "policy-cranelift");
    assert_eq!(format!("{:?}", rt.state.snapshot.sandbox.policy), before);
    assert!(
        !rt.state.drain_intents().iter().any(|i| matches!(i, UiIntent::SetControlPolicy(_))),
        "disabled policy chips must not emit intents"
    );
}

#[test]
fn slider_drag_sets_value_across_its_track_and_wheel_nudges() {
    let mut rt = runtime(live_state_on_ws3());
    let r = rect_of(&rt, "slider-fuel");
    let y = r[1] + r[3] * 0.5;
    rt.pointer_move(r[0] + 1.0, y);
    rt.pointer_down(r[0] + 1.0, y);
    rt.frame(3.0);
    let g_left = rt.state.snapshot.sandbox.fuel;
    assert!(g_left <= 10_000.0, "left end should be ~min fuel, got {g_left}");
    rt.pointer_move(r[0] + r[2] - 1.0, y);
    rt.pointer_up(r[0] + r[2] - 1.0, y);
    settle(&mut rt);
    let g_right = rt.state.snapshot.sandbox.fuel;
    assert!(g_right >= 5_000_000.0, "right end should be ~max fuel, got {g_right}");
    let intents = rt.state.drain_intents();
    assert!(intents.iter().all(|i| matches!(i, UiIntent::SetGravity(_))));
    assert!(intents.len() >= 2);

    let before = rt.state.snapshot.sandbox.fuel;
    rt.wheel_xy(r[0] + r[2] * 0.5, y, 0.0, -40.0);
    settle(&mut rt);
    let after = rt.state.snapshot.sandbox.fuel;
    assert!(after <= FUEL_RANGE.1 && after < before, "wheel down must reduce fuel ({before} -> {after})");

    // FOV slider is UI-local: changes the view rig, emits nothing.
    let r = rect_of(&rt, "slider-fov");
    rt.pointer_move(r[0] + 1.0, r[1] + r[3] * 0.5);
    rt.pointer_down(r[0] + 1.0, r[1] + r[3] * 0.5);
    rt.pointer_up(r[0] + 1.0, r[1] + r[3] * 0.5);
    settle(&mut rt);
    assert!((rt.state.camera_fov - CAMERA_FOV_RANGE.0).abs() < 2.0);
    assert!((rt.state.snapshot.arena.scene.camera.fov_deg - rt.state.camera_fov).abs() < 1e-3);
}

#[test]
fn resize_grip_resizes_clamps_and_escape_rolls_back() {
    let mut rt = runtime(live_state_on_ws3());
    let (w0, h0) = {
        let p = rt.state.panel(PanelKind::Events);
        (p.w, p.h)
    };
    let (gx, gy) = rt.find("resize-events").expect("resize grip");
    rt.pointer_move(gx, gy);
    rt.pointer_down(gx, gy);
    rt.pointer_move(gx - 40.0, gy + 30.0);
    rt.pointer_up(gx - 40.0, gy + 30.0);
    settle(&mut rt);
    let p = rt.state.panel(PanelKind::Events);
    assert!((p.w - (w0 - 40.0)).abs() < 2.0 && (p.h - (h0 + 30.0)).abs() < 2.0, "got {}x{}", p.w, p.h);

    let (gx, gy) = rt.find("resize-events").unwrap();
    rt.pointer_move(gx, gy);
    rt.pointer_down(gx, gy);
    rt.pointer_move(gx - 2000.0, gy - 2000.0);
    rt.pointer_up(gx - 2000.0, gy - 2000.0);
    settle(&mut rt);
    let p = rt.state.panel(PanelKind::Events);
    assert!((p.w - PANEL_MIN_W).abs() < 1.0 && (p.h - PANEL_MIN_H).abs() < 1.0);

    let (w1, h1) = (p.w, p.h);
    let (gx, gy) = rt.find("resize-events").unwrap();
    rt.pointer_move(gx, gy);
    rt.pointer_down(gx, gy);
    rt.pointer_move(gx + 120.0, gy + 80.0);
    rt.frame(5.0);
    assert!(rt.state.panel(PanelKind::Events).w > w1 + 50.0);
    rt.key(KeyEvent { key: Key::Escape, mods: Mods::default() });
    rt.pointer_up(gx + 120.0, gy + 80.0);
    settle(&mut rt);
    let p = rt.state.panel(PanelKind::Events);
    assert!((p.w - w1).abs() < 1.0 && (p.h - h1).abs() < 1.0);
    assert!(p.resize_origin.is_none());
}

#[test]
fn maximize_toggle_restores_the_exact_rect() {
    let mut st = live_state_on_ws3();
    let before = {
        let p = st.panel(PanelKind::Sandbox);
        (p.x, p.y, p.w, p.h)
    };
    st.toggle_maximize(PanelKind::Sandbox);
    let p = st.panel(PanelKind::Sandbox);
    assert!(p.w > before.2 + 200.0 && p.h > before.3);
    assert!(p.x >= 0.0 && p.y >= TOP_BAR_H && p.x + p.w <= VIEWPORT_W && p.y + p.h <= VIEWPORT_H);
    st.toggle_maximize(PanelKind::Sandbox);
    let p = st.panel(PanelKind::Sandbox);
    assert_eq!((p.x, p.y, p.w, p.h), before);
}

#[test]
fn viewport_drag_pans_and_wheel_zooms_the_trace() {
    let mut rt = runtime(live_state_on_ws3());
    let (cx, cy) = (VIEWPORT_W * 0.5, VIEWPORT_H * 0.5);
    let yaw0 = rt.state.orbit_yaw;
    rt.pointer_move(cx, cy);
    rt.pointer_down(cx, cy);
    rt.pointer_move(cx + 120.0, cy + 40.0);
    rt.pointer_up(cx + 120.0, cy + 40.0);
    settle(&mut rt);
    assert_eq!(rt.state.snapshot.arena.camera_mode, InspectorCameraMode::Orbit);
    assert!((rt.state.orbit_yaw - yaw0).abs() > 0.1, "drag must pan");
    assert!(rt.state.orbit_drag_origin.is_none());

    let d0 = rt.state.orbit_dist;
    rt.wheel_xy(cx, cy, 0.0, 120.0);
    settle(&mut rt);
    let d1 = rt.state.orbit_dist;
    assert!((d1 - d0).abs() > 10.0, "wheel must zoom ({d0} -> {d1})");
    rt.wheel_xy(cx, cy, 0.0, -120.0);
    settle(&mut rt);
    assert!((rt.state.orbit_dist - d0).abs() < 1.0, "opposite wheel must undo the zoom");

    // The orbit eye sits orbit_dist away from its target (thrive's verbatim rig math).
    let cam = &rt.state.snapshot.arena.scene.camera;
    let d = [
        cam.eye[0] - cam.target[0],
        cam.eye[1] - cam.target[1],
        cam.eye[2] - cam.target[2],
    ];
    let dist = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
    assert!((dist - rt.state.orbit_dist).abs() < 1.0, "eye distance {dist} vs {}", rt.state.orbit_dist);
    for _ in 0..200 {
        rt.state.zoom_camera(500.0);
    }
    assert!(rt.state.orbit_dist <= ORBIT_DIST_RANGE.1);
}

#[test]
fn keyboard_shortcuts_drive_sandbox_view_and_workspaces() {
    let mut st = QuiddityUiState::from_snapshot(live_snapshot());
    let k = |t: &str| KeyEvent { key: Key::Text(t.into()), mods: Mods::default() };
    assert!(st.handle_key_event(&k(" ")));
    assert!(st.snapshot.sandbox.paused);
    assert!(st.handle_key_event(&k(".")));
    assert!(st.handle_key_event(&k("r")));
    assert!(st.handle_key_event(&KeyEvent {
        key: Key::Text("R".into()),
        mods: Mods { shift: true, ..Mods::default() },
    }));
    let speed0 = st.snapshot.arena.playback_speed;
    assert!(st.handle_key_event(&k("]")));
    assert!(st.snapshot.arena.playback_speed > speed0);
    let cam0 = st.snapshot.arena.camera_mode;
    assert!(st.handle_key_event(&k("c")));
    assert_ne!(st.snapshot.arena.camera_mode, cam0);
    assert!(st.handle_key_event(&k("f")));
    assert_eq!(st.follow_car, 1);
    assert!(st.handle_key_event(&KeyEvent {
        key: Key::Command('3'),
        mods: Mods { ctrl: true, ..Mods::default() },
    }));
    assert_eq!(st.active_workspace, 2);
    assert!(!st.handle_key_event(&k("z")), "unbound keys are not swallowed");
    let intents = st.drain_intents();
    assert_eq!(
        &intents[..4],
        &[UiIntent::SetSimPaused(true), UiIntent::StepSim, UiIntent::ResetKickoff, UiIntent::ResetMatch]
    );
    assert!(intents.iter().any(|i| matches!(i, UiIntent::SetPlaybackSpeed(_))));
}

#[test]
fn events_panel_filters_newest_first_and_clears() {
    let mut rt = runtime(live_state_on_ws3());
    let y19 = rect_of(&rt, "ev-19")[1];
    let y18 = rect_of(&rt, "ev-18")[1];
    assert!(y19 < y18);
    press(&mut rt, "ev-filter-route");
    assert_eq!(rt.state.event_filter & UiEventKind::Route.bit(), 0);
    for e in &rt.state.snapshot.sandbox.events {
        let shown = rt.find(&format!("ev-{}", e.seq)).is_some();
        assert_eq!(shown, e.kind != UiEventKind::Route, "filter mismatch for {:?}", e.kind);
    }
    press(&mut rt, "ev-filter-route");
    assert_eq!(rt.state.event_filter, EVENT_FILTER_ALL);
    press(&mut rt, "ev-clear");
    assert!(rt.state.drain_intents().contains(&UiIntent::ClearEvents));
}

#[test]
fn optimistic_values_survive_until_the_host_applies_the_intents() {
    let mut st = QuiddityUiState::from_snapshot(live_snapshot());
    st.set_gravity(100_000.0);
    st.set_playback_speed(2.0);
    st.intents_forwarded = 2;

    let mut stale = live_snapshot();
    stale.sandbox.intents_applied = 0;
    stale.sandbox.fuel = 1_000_000.0;
    st.apply_snapshot(stale);
    assert_eq!(st.snapshot.sandbox.fuel, 100_000.0);
    assert_eq!(st.snapshot.arena.playback_speed, 2.0);

    let mut fresh = live_snapshot();
    fresh.sandbox.intents_applied = 2;
    fresh.sandbox.fuel = 200_000.0;
    st.apply_snapshot(fresh);
    assert_eq!(st.snapshot.sandbox.fuel, 200_000.0);

    st.set_camera_mode(InspectorCameraMode::Orbit);
    st.toggle_toi_arc();
    let shown = st.snapshot.arena.show_toi_arc;
    st.apply_snapshot(live_snapshot());
    assert_eq!(st.snapshot.arena.camera_mode, InspectorCameraMode::Orbit);
    assert_eq!(st.snapshot.arena.show_toi_arc, shown);
}

#[test]
fn finalize_scene_follows_the_selected_lane() {
    let mut st = QuiddityUiState::from_snapshot(UiSnapshot::turn());
    let n = st.snapshot.arena.scene.lanes.len();
    assert!(n >= 2);
    st.set_follow_car(1);
    let lane = st.snapshot.arena.scene.lanes[1].pos;
    if st.snapshot.arena.show_fov_cone {
        let f = st.snapshot.arena.scene.fov_wedge.as_ref().expect("wedge");
        assert!((f.origin[0] - lane[0]).abs() < 1.0 && (f.origin[1] - lane[1]).abs() < 1.0);
    }
    if st.snapshot.arena.show_attention_rays {
        assert!(st.snapshot.arena.scene.attention_rays.iter().all(|r| {
            (r.origin[0] - lane[0]).abs() < 1.0 && (r.origin[1] - lane[1]).abs() < 1.0
        }));
    }
    st.set_follow_car(99);
    assert!(st.follow_car < n);
}

#[test]
fn layout_roundtrips_through_disk_and_rejects_garbage() {
    let mut st = live_state_on_ws3();
    st.panel_mut(PanelKind::Events).x = 700.0;
    st.panel_mut(PanelKind::View).w = 400.0;
    st.toggle_minimize(PanelKind::Sandbox);
    st.set_camera_fov(90.0);
    st.toggle_event_filter(UiEventKind::Verify);
    st.toggle_dark();
    st.select_job(JobKind::StageB);
    st.drain_intents();
    let layout = st.layout();

    let dir = std::env::temp_dir().join(format!("quiddity-ui-layout-{}", std::process::id()));
    let path = dir.join("ui_layout.json");
    save_layout(&path, &layout).unwrap();
    let loaded = load_layout(&path).expect("layout reads back");
    assert_eq!(loaded, layout);

    let mut fresh = QuiddityUiState::from_snapshot(live_snapshot());
    fresh.apply_layout(&loaded);
    assert_eq!(fresh.layout(), layout);

    std::fs::write(&path, b"{not json").unwrap();
    assert!(load_layout(&path).is_none());
    let mut bad: UiLayout = layout.clone();
    bad.camera_fov = f32::NAN;
    bad.orbit_dist = 1e9;
    bad.workspace_count = 999;
    bad.panels[0].x = f32::INFINITY;
    let mut st2 = QuiddityUiState::from_snapshot(live_snapshot());
    let fov_before = st2.camera_fov;
    st2.apply_layout(&bad);
    assert_eq!(st2.camera_fov, fov_before);
    assert!(st2.orbit_dist <= ORBIT_DIST_RANGE.1);
    assert!(st2.workspaces.len() <= 9);
    assert!(st2.panels.iter().all(|p| p.x.is_finite()));
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn shell_coalesces_slider_intents_counts_forwards_and_handles_capture_locally() {
    assert_eq!(
        coalesce_intents(vec![
            UiIntent::SetGravity(1000.0),
            UiIntent::SetGravity(2000.0),
            UiIntent::StepSim,
            UiIntent::SetPlaybackSpeed(1.0),
            UiIntent::SetPlaybackSpeed(2.0),
            UiIntent::SetGravity(3000.0),
        ]),
        vec![
            UiIntent::SetGravity(2000.0),
            UiIntent::StepSim,
            UiIntent::SetPlaybackSpeed(2.0),
            UiIntent::SetGravity(3000.0),
        ]
    );

    let slot = Arc::new(BoundedLatestSlot::with_initial(live_snapshot()));
    let queue = Arc::new(UiIntentQueue::new(64));
    let mut shell = DesktopShell::new(Arc::clone(&slot), Arc::clone(&queue), false);
    for g in [10_000.0, 20_000.0, 30_000.0] {
        shell.ui.set_gravity(g);
    }
    shell.ui.request_capture();
    shell.ui.step_sim();
    assert!(shell.poll_step());
    let forwarded = queue.drain();
    assert_eq!(
        forwarded,
        vec![UiIntent::SetGravity(30_000.0), UiIntent::SetSimPaused(true), UiIntent::StepSim]
    );
    assert_eq!(shell.ui.intents_forwarded, 3, "count what the host will apply");
    assert!(
        shell.ui.status_note.contains("capture unavailable"),
        "capture is shell-local and reports why it failed: {:?}",
        shell.ui.status_note
    );
    assert!(shell.ui.host_lagging());

    let mut snap = live_snapshot();
    snap.sandbox.intents_applied = 3;
    slot.publish(snap);
    shell.poll_step();
    assert!(!shell.ui.host_lagging());

    shell.ui.set_camera_fov(50.0);
    assert!(shell.poll_step());
    assert!(!shell.ui.scene_dirty);
    assert!(queue.drain().is_empty());
}

// ---------------------------------------------------------------- job coverage matrix

/// Every marrow JobKind maps to its exact CLI argv (spec §3.2). Proves the train/eval
/// panels can launch every subcommand through the job runner.
#[test]
fn coverage_matrix_every_jobkind_maps_to_exact_argv() {
    use crate::telemetry::OptKind;
    for kind in JobKind::ALL {
        let opts = kind.default_options();
        let argv = kind.argv(&opts);
        let sub = kind.subcommand();
        if !sub.is_empty() {
            assert_eq!(argv.first().map(String::as_str), Some(sub), "{kind:?} subcommand");
        }
        // Every Num option appears as --flag value; Bool defaults (false) are absent.
        for &(flag, default, ok) in kind.option_spec() {
            match ok {
                OptKind::Num => {
                    let pos = argv.iter().position(|a| a == &format!("--{flag}"))
                        .unwrap_or_else(|| panic!("{kind:?} missing --{flag}"));
                    assert_eq!(argv[pos + 1], default, "{kind:?} --{flag} default");
                }
                OptKind::Bool => {
                    if default == "false" {
                        assert!(!argv.contains(&format!("--{flag}")), "{kind:?} false bool present");
                    }
                }
                OptKind::Opt => {
                    if default.is_empty() {
                        assert!(!argv.contains(&format!("--{flag}")), "{kind:?} empty opt present");
                    }
                }
            }
        }
    }
    // Spot-check exact subcommands.
    assert_eq!(JobKind::StageA.subcommand(), "phase2-stage-a");
    assert_eq!(JobKind::StageD.subcommand(), "phase2-stage-d");
    assert_eq!(JobKind::Phase2Init.subcommand(), "phase2-init");
    assert_eq!(JobKind::EscapeTests.binary(), "cradle-test");
    assert_eq!(JobKind::Smoke.binary(), "marrow");
    // Bool override emits the flag.
    let mut o = JobKind::StageA.default_options();
    o.insert("eval-only".into(), "true".into());
    assert!(JobKind::StageA.argv(&o).contains(&"--eval-only".to_owned()));
}

/// UI-side intent → job-start planning: selecting a job and pressing start emits StartJob,
/// and the selected job's argv is buildable from the panel's options (fake-spawn planning).
#[test]
fn intent_to_job_start_plans_argv_from_panel_options() {
    let mut st = QuiddityUiState::named_scene("idle");
    st.switch_workspace(3);
    st.select_job(JobKind::StageB);
    st.set_job_option("sft-steps".into(), "42".into());
    st.drain_intents();
    st.start_job();
    let intents = st.drain_intents();
    assert!(intents.contains(&UiIntent::StartJob));
    let argv = st.selected_job.argv(&st.job_options);
    assert_eq!(argv[0], "phase2-stage-b");
    let pos = argv.iter().position(|a| a == "--sft-steps").unwrap();
    assert_eq!(argv[pos + 1], "42");
}

#[test]
fn train_eval_research_panels_share_the_same_chrome() {
    let mut st = QuiddityUiState::named_scene("idle");
    st.switch_workspace(3);
    let rt = runtime(st);
    for key in ["panel-train", "panel-eval", "drag-train", "drag-eval", "min-train", "min-eval",
                "scroll-train", "scroll-eval", "resize-train", "resize-eval",
                "btn-job-start", "btn-job-stop", "job-stage-a", "btn-run-eval", "btn-escape"] {
        assert!(rt.find(key).is_some(), "missing train/eval chrome key `{key}`");
    }
    let mut st = QuiddityUiState::named_scene("idle");
    st.switch_workspace(4);
    let rt = runtime(st);
    for key in ["panel-research", "drag-research", "min-research", "scroll-research", "resize-research"] {
        assert!(rt.find(key).is_some(), "missing research chrome key `{key}`");
    }
}

#[test]
fn adapter_folds_events_and_gates_vram() {
    let mut a = UiAdapter::new(UiSnapshot::empty());
    a.apply(AdapterEvent::Ready {
        gpu_name: "rtx 3060".into(),
        vram_used_mib: 2840.0,
        vram_total_mib: 12288.0,
        power_w: 18.0,
        temp_c: 41,
        checkpoint: "m6".into(),
        signed: true,
        moe_active: true,
        rag_docs: 1580,
        episodic_count: 14,
        haec_std_mods: 36,
    });
    assert!(a.snapshot.sandbox.live);
    assert_eq!(a.snapshot.system.vram_budget_mib, 10752);
    assert!(a.snapshot.league.experts_connected);
    assert!(vram_gate_ok(&a.snapshot, JobKind::StageA, 2048));
    a.apply(AdapterEvent::Job(crate::telemetry::JobStatus::Running {
        kind: JobKind::StageD, pid: 1, step: 1, total: 6, loss: 0.5,
    }));
    assert!(a.snapshot.training_active);
}

// ---------------------------------------------------------------- ergonomics audit

/// Everything a press can change that a person would notice (focus excluded).
fn effect_digest(st: &QuiddityUiState) -> String {
    format!(
        "{:?}|{:?}|{:?}|{}|{}|{:?}|{:?}|{}|{:?}|{:?}|{}|{:?}|{:?}",
        st.snapshot,
        st.layout(),
        st.pending_intents,
        st.status_note,
        st.follow_car,
        st.workspaces,
        st.league_tier,
        st.quit_requested,
        st.selected_job,
        st.job_options,
        st.research_selected,
        st.exec_inspect,
        st.selected_suite,
    )
}

#[derive(Default)]
struct AuditReport {
    hard: Vec<String>,
    soft: Vec<String>,
    checked: usize,
}

fn audit_workspace(make: &dyn Fn() -> QuiddityUiState, tag: &str, report: &mut AuditReport) {
    use rune::Pick;
    // Disabled chips carry a reason in parentheses and have no press handler (rune's
    // `.disabled(true)` clears focus, not `inert`); detect them by their label markers.
    fn is_disabled(label: Option<&str>) -> bool {
        label.is_some_and(|l| {
            l.contains("(no sandbox)") || l.contains("(idle)") || l.contains("(running)")
        })
    }
    let rt = runtime(make());
    let solid = MonoTheme::for_appearance(rt.state.dark).fill_solid;
    let elements = rt.elements();
    let controls: Vec<_> = elements
        .iter()
        .filter(|e| (e.role == "button" || e.role == "slider") && e.key.is_some() && !e.exiting)
        .collect();
    for e in &controls {
        let key = e.key.clone().unwrap();
        report.checked += 1;
        let [x, y, w, h] = e.rect;
        let [vx, vy, vw, vh] = e.visible;
        if vw < 1.0 || vh < 1.0 {
            report.soft.push(format!("{tag}: `{key}` hidden at rest (scroll needed)"));
            continue;
        }
        if vw < w - 0.5 || vh < h - 0.5 {
            report.soft.push(format!("{tag}: `{key}` partly clipped ({vw:.0}x{vh:.0} of {w:.0}x{h:.0})"));
        }
        if w < 20.0 || h < 20.0 {
            report.hard.push(format!("{tag}: `{key}` target too small {w:.0}x{h:.0}"));
        }
        if !(x >= -0.5 && y >= -0.5 && x + w <= VIEWPORT_W + 0.5 && y + h <= VIEWPORT_H + 0.5) {
            report.hard.push(format!("{tag}: `{key}` off-window rect={:?}", e.rect));
        }
        let named = e.label.as_deref().is_some_and(|l| !l.trim().is_empty());
        if !named {
            report.hard.push(format!("{tag}: `{key}` has no accessible label"));
        }
        let disabled = is_disabled(e.label.as_deref());
        let (cx, cy) = (vx + vw * 0.5, vy + vh * 0.5);
        if disabled {
            continue;
        }
        match rt.element_at_with(cx, cy, Pick::new().interactive(true)) {
            Some(p) if p.path().starts_with(&e.path) || p.key() == Some(key.as_str()) => {}
            other => report.hard.push(format!(
                "{tag}: `{key}` occluded at its center by {:?}",
                other.as_ref().and_then(|p| p.key().map(str::to_owned))
            )),
        }
    }
    for e in controls.iter().filter(|e| e.role == "button") {
        let key = e.key.clone().unwrap();
        let active = (e.fill.r - solid.r).abs() < 1e-3 && e.fill.a > 0.99;
        if key.starts_with("resize-")
            || key.starts_with("win-")
            || active
            || is_disabled(e.label.as_deref())
            || e.visible[2] < 1.0
            || e.visible[3] < 1.0
        {
            continue;
        }
        let mut rt2 = runtime(make());
        let before = effect_digest(&rt2.state);
        let Some((px, py)) = rt2.find(&key) else { continue };
        rt2.pointer_move(px, py);
        rt2.pointer_down(px, py);
        rt2.pointer_up(px, py);
        settle(&mut rt2);
        let changed = effect_digest(&rt2.state) != before;
        if !changed {
            report.hard.push(format!("{tag}: `{key}` press had no effect (label {:?})", e.label));
        }
    }
}

type MakeState = Box<dyn Fn() -> QuiddityUiState>;

fn audit_states() -> Vec<(String, MakeState)> {
    let mut out: Vec<(String, MakeState)> = Vec::new();
    for dark in [true, false] {
        for ws in 0..5 {
            out.push((
                format!("{}-ws{}", if dark { "dark" } else { "light" }, ws + 1),
                Box::new(move || {
                    let mut st = QuiddityUiState::from_snapshot(live_snapshot());
                    st.dark = dark;
                    st.switch_workspace(ws);
                    st
                }),
            ));
        }
    }
    out.push((
        "empty-ws3".into(),
        Box::new(|| {
            let mut st = QuiddityUiState::from_snapshot(UiSnapshot::empty());
            st.switch_workspace(2);
            st
        }),
    ));
    out.push((
        "minimized-ws1".into(),
        Box::new(|| {
            let mut st = QuiddityUiState::from_snapshot(live_snapshot());
            st.toggle_minimize(PanelKind::Arena);
            st
        }),
    ));
    out
}

#[test]
fn ergonomics_audit_every_control_is_reachable_labeled_and_effective() {
    let mut report = AuditReport::default();
    for (tag, st) in audit_states() {
        audit_workspace(&*st, &tag, &mut report);
    }
    eprintln!("audited {} controls", report.checked);
    for s in &report.soft {
        eprintln!("SOFT {s}");
    }
    for s in &report.hard {
        eprintln!("HARD {s}");
    }
    assert!(report.hard.is_empty(), "{} hard ergonomics issues", report.hard.len());
}

/// Renders the full GUI to PNGs for visual review (GPU; run on demand when the GPU is free):
/// `QUIDDITY_UI_SHOTS=/some/dir cargo test -p quiddity-ui render_gui_screens -- --ignored`.
#[test]
#[ignore = "writes review screenshots; needs a free GPU; run on demand"]
fn render_gui_screens() {
    use rune::render::{Gpu, Offscreen, Renderer, OFFSCREEN_FORMAT, write_png};
    let dir = PathBuf::from(std::env::var("QUIDDITY_UI_SHOTS").expect("set QUIDDITY_UI_SHOTS"));
    std::fs::create_dir_all(&dir).unwrap();
    let gpu = Gpu::headless();
    let mut renderer = Renderer::new(&gpu.device, OFFSCREEN_FORMAT);
    let (w, h) = (VIEWPORT_W as u32, VIEWPORT_H as u32);
    let target = Offscreen::new(&gpu.device, w, h);
    for (tag, make) in audit_states() {
        let st = make();
        let mut rt = runtime(st);
        settle(&mut rt);
        renderer.render_runtime_to_offscreen(&gpu.device, &gpu.queue, &target, &mut rt);
        let px = target.read(&gpu.device);
        write_png(&dir.join(format!("{tag}.png")), w, h, &px).unwrap();
    }
}
