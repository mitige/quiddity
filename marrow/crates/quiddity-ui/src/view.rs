#![forbid(unsafe_code)]

//! Pure monochrome lowercase `OKLab` Rune UI view (`view_for(&QuiddityUiState) -> El`).
//!
//! Zero CUDA, zero filesystem, zero network, and zero physics I/O.
//! Chrome (top bar, dock, floating panels, chip/slider/meter/stat widgets) is a verbatim
//! port of `thrive-ui` view.rs (frozen `104e92e`); panel bodies are rebound to marrow
//! (spec §4) and three new panels (`train`, `eval`, `research`) use the same widget kit.
//! The full-bleed viewport is a 2D monochrome trace canvas drawn with `rune::Shape`.
//!
//! Strictly enforces every sober law:
//! - Strict zero-chroma `OKLab` grayscale (`a = 0.0, b = 0.0`) in dark & light themes.
//! - Full lowercase everywhere (`lc`), zero middle-dot (`·`) separators.
//! - Zero hero sections, zero status footers (the top-bar `dock-bar` renders ONLY
//!   when >= 1 panel is minimized), zero double titles, zero eyebrows, zero panel meta.
//! - Panel headers contain ONLY the single lowercase title + `–` diminish button.
//! - Scrollable bodies explicitly bind `.w(panel.w - PANEL_PADDING * 2.0)`.

use crate::state::{
    CAMERA_FOV_RANGE, FloatingPanel, LeagueSort, ORBIT_DIST_RANGE, PanelKind, PopulationSort,
    QuiddityUiState,
};
use crate::telemetry::{
    ChoiceTelemetry, ControlPolicy, DriveReading, InspectorCameraMode, JobKind, MindTelemetry,
    MotorProfileMode, PlantedTrap, PopulationTelemetry, ProbePreset, SPEED_RANGE, Suite,
    SystemTelemetry, GenerationMode, UiEventKind,
};
use crate::tokens::*;
use rune::tok::motion;
use rune::{
    Align, Cursor, Drag, El, Key, KeyEvent, Phase, ScrollSpec, Shape, Tx, WheelEvent, auto_grow,
    canvas, col, el, row, text, text_input,
};

/// Projection trait so both standalone `QuiddityUiState` tests and desktop `Shell` hosts
/// share the exact same pure view tree. `center_content` lets the harness inject the chat
/// column into workspace 1's open center (thrive's stadium slot) without touching chrome.
pub trait UiHostState: 'static {
    fn ui(&self) -> &QuiddityUiState;
    fn ui_mut(&mut self) -> &mut QuiddityUiState;
    /// Optional host-provided center content (the harness chat column on workspace 1).
    fn center_content(&self) -> Option<El> {
        None
    }
}

impl UiHostState for QuiddityUiState {
    fn ui(&self) -> &QuiddityUiState {
        self
    }
    fn ui_mut(&mut self) -> &mut QuiddityUiState {
        self
    }
}

fn action<S: UiHostState>(node: El, f: impl Fn(&mut QuiddityUiState) + 'static) -> El {
    node.on_press(move |s: &mut S| f(s.ui_mut()))
}

fn hairline(t: MonoTheme) -> El {
    el().w_full().h(1.0).fill(t.border)
}

fn chip(key: &str, label: &str, active: bool, t: MonoTheme) -> El {
    let txt = lc(label);
    el().key(key.to_owned())
        .role("button")
        .label(txt.clone())
        .h(24.0)
        .px(9.0)
        .radius(7.0)
        .continuous_corners()
        .center()
        .cursor(Cursor::Pointer)
        .fill(if active { t.fill_solid } else { t.surface_alt })
        .border(1.0, if active { t.fill_solid } else { t.border })
        .hover(if active { t.fill_solid } else { t.surface_hover })
        .press(if active { t.fill_solid } else { t.surface_active })
        .motion(motion::SNAPPY)
        .child(
            text(txt)
                .font(FONT_LABEL)
                .color(if active { t.ink_inverse } else { t.ink }),
        )
}

fn kv_row(label: &str, value: &str, t: MonoTheme) -> El {
    row()
        .w_full()
        .justify_between()
        .center_y()
        .gap(8.0)
        .child(text(lc(label)).font(FONT_MICRO).color(t.ink_secondary))
        .child(text(lc(value)).font(FONT_MONO).color(t.ink))
}

fn stat_cell(key: &str, name: &str, value: &str, t: MonoTheme) -> El {
    let name_lc = lc(name);
    let val_lc = lc(value);
    col()
        .key(key.to_owned())
        .grow(1.0)
        .min_w(0.0)
        .gap(2.0)
        .label(name_lc.clone())
        .a11y_value(val_lc.clone())
        .child(text(name_lc).font(FONT_MICRO).color(t.ink_muted))
        .child(text(val_lc).font(FONT_STAT).color(t.ink).truncate())
}

fn meter_bar(width: f32, fraction: f32, threshold: Option<f32>, t: MonoTheme) -> El {
    let frac = if fraction.is_finite() {
        fraction.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let fill_w = (width * frac).max(if frac > 0.0 { 2.0 } else { 0.0 });
    let mut track = el()
        .w(width)
        .h(5.0)
        .radius(2.5)
        .fill(t.track)
        .child(el().w(fill_w).h(5.0).radius(2.5).fill(t.fill_solid));
    if let Some(thr) = threshold {
        let tx = (width * thr.clamp(0.0, 1.0)).clamp(1.0, (width - 2.0).max(1.0));
        track = track.child(
            el().size(1.5, 9.0)
                .fill(t.border_focus)
                .absolute(tx, -2.0),
        );
    }
    track
}

fn signed_meter_bar(width: f32, value: f32, t: MonoTheme) -> El {
    let v = if value.is_finite() {
        value.clamp(-1.0, 1.0)
    } else {
        0.0
    };
    let mid = width * 0.5;
    let span = (v.abs() * mid).max(if v.abs() > 0.01 { 2.0 } else { 0.0 });
    let start_x = if v >= 0.0 { mid } else { (mid - span).max(0.0) };
    el().w(width)
        .h(5.0)
        .radius(2.5)
        .fill(t.track)
        .child(
            el().size(span, 5.0)
                .radius(2.0)
                .fill(t.fill_solid)
                .absolute(start_x, 0.0),
        )
        .child(
            el().size(1.0, 9.0)
                .fill(t.border_focus)
                .absolute(mid, -2.0),
        )
}

fn format_rate(v: f64) -> String {
    if !v.is_finite() || v <= 0.0 {
        return "0".into();
    }
    if v >= 1_000_000.0 {
        format!("{:.2}m", v / 1_000_000.0)
    } else if v >= 1_000.0 {
        format!("{:.1}k", v / 1_000.0)
    } else {
        format!("{v:.0}")
    }
}

fn format_clock(sec: f32) -> String {
    let total = sec.max(0.0).round() as u32;
    format!("{}:{:02}", total / 60, total % 60)
}

/// A chip that renders muted and ignores presses (feature unavailable on this host).
fn disabled_chip(key: &str, label: &str, t: MonoTheme) -> El {
    let txt = lc(label);
    el().key(key.to_owned())
        .role("button")
        .label(txt.clone())
        .disabled(true)
        .h(24.0)
        .px(9.0)
        .radius(7.0)
        .continuous_corners()
        .center()
        .cursor(Cursor::NotAllowed)
        .fill(t.surface)
        .border(1.0, t.border)
        .child(text(txt).font(FONT_LABEL).color(t.ink_muted))
}

/// Section caption inside a panel body (micro, muted).
fn caption(label: &str, t: MonoTheme) -> El {
    text(lc(label)).font(FONT_MICRO).color(t.ink_muted)
}

/// Horizontal slider: press / drag anywhere on the track to set, wheel to nudge by `step`.
/// `get` / `set` read and write the bound value on the live state.
#[allow(clippy::too_many_arguments)]
fn slider<S: UiHostState>(
    key: &str,
    label: &str,
    shown: &str,
    range: (f32, f32),
    step: f32,
    width: f32,
    s: &QuiddityUiState,
    get: fn(&QuiddityUiState) -> f32,
    set: fn(&mut QuiddityUiState, f32),
    t: MonoTheme,
) -> El {
    let (lo, hi) = range;
    let value = get(s);
    let span = (hi - lo).max(f32::EPSILON);
    let frac = if value.is_finite() {
        ((value - lo) / span).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let knob = 12.0;
    let track_w = width.max(60.0);
    let knob_x = (track_w - knob) * frac;
    let snap = move |v: f32| ((v / step).round() * step).clamp(lo, hi);

    let track = el()
        .key(key.to_owned())
        .role("slider")
        .label(lc(label))
        .range_value(f64::from(value), f64::from(lo), f64::from(hi))
        .range_step(f64::from(step))
        .w(track_w)
        .h(24.0)
        .cursor(Cursor::Pointer)
        .child(el().absolute(0.0, 9.5).size(track_w, 5.0).radius(2.5).fill(t.track))
        .child(
            el().absolute(0.0, 9.5)
                .size((knob_x + knob * 0.5).max(2.0), 5.0)
                .radius(2.5)
                .fill(t.fill_solid),
        )
        .child(
            el().absolute(knob_x, 6.0)
                .size(knob, knob)
                .radius(knob * 0.5)
                .fill(t.ink)
                .border(1.0, t.surface),
        )
        .on_drag(move |st: &mut S, d: &mut Drag, _tx: &mut Tx| {
            if matches!(d.phase, Phase::Down | Phase::Move) && !d.cancelled() {
                let f = (d.x / d.w.max(1.0)).clamp(0.0, 1.0);
                set(st.ui_mut(), snap(lo + f * span));
            }
        })
        .on_wheel(move |st: &mut S, w: WheelEvent, _tx: &mut Tx| {
            let delta = if w.dy.abs() >= w.dx.abs() { w.dy } else { -w.dx };
            if delta == 0.0 {
                return false;
            }
            let ui = st.ui_mut();
            let cur = get(ui);
            set(ui, snap(cur + step * delta.signum()));
            true
        });

    col()
        .w(track_w)
        .gap(3.0)
        .child(
            row()
                .w_full()
                .justify_between()
                .center_y()
                .child(text(lc(label)).font(FONT_MICRO).color(t.ink_secondary))
                .child(text(lc(shown)).font(FONT_MONO).color(t.ink)),
        )
        .child(track)
}

/// Short labels for every trace lane, in scene order.
fn scene_lane_labels(s: &QuiddityUiState) -> Vec<String> {
    s.snapshot
        .arena
        .scene
        .lanes
        .iter()
        .map(|c| c.label.clone())
        .collect()
}

// ---------------------------------------------------------------- Panel 1: arena (trace)

fn panel_arena<S: UiHostState>(s: &QuiddityUiState, inner_w: f32, t: MonoTheme) -> El {
    let a = &s.snapshot.arena;

    let slot_row = row()
        .w_full()
        .justify_between()
        .center_y()
        .gap(6.0)
        .child(action::<S>(chip("arena-prev", "prev", false, t), |st| {
            st.step_arena(-1);
        }))
        .child(
            text(lc(&format!(
                "preset {:04} / {}",
                a.arena_idx,
                a.total_arenas.saturating_sub(1)
            )))
            .font(FONT_MONO)
            .color(t.ink),
        )
        .child(action::<S>(chip("arena-next", "next", false, t), |st| {
            st.step_arena(1);
        }));

    let mut fmt_row = row().w_full().gap(5.0).flex_wrap();
    for fmt in GenerationMode::ALL {
        let active = a.team_format == fmt;
        fmt_row = fmt_row.child(action::<S>(
            chip(&format!("fmt-{}", fmt.label()), fmt.label(), active, t),
            move |st| st.set_team_format(fmt),
        ));
    }

    let paused = s.snapshot.sandbox.paused;
    let transport = row()
        .w_full()
        .gap(5.0)
        .flex_wrap()
        .child(action::<S>(
            chip("btn-play", if paused { "play" } else { "pause" }, false, t),
            |st| st.toggle_sim_paused(),
        ))
        .child(action::<S>(chip("btn-step", "step", false, t), |st| st.step_sim()))
        .child(action::<S>(chip("btn-kickoff", "new turn", false, t), |st| {
            st.reset_kickoff();
        }))
        .child(action::<S>(chip("btn-reset-match", "new chat", false, t), |st| {
            st.reset_match();
        }));

    let mut speed_row = row().w_full().gap(5.0).flex_wrap();
    for (key, lbl, val) in [
        ("speed-025", "0.25x", 0.25_f32),
        ("speed-05", "0.5x", 0.5_f32),
        ("speed-10", "1x", 1.0_f32),
        ("speed-20", "2x", 2.0_f32),
        ("speed-40", "4x", 4.0_f32),
    ] {
        let active = (a.playback_speed - val).abs() < 0.01;
        speed_row = speed_row.child(action::<S>(chip(key, lbl, active, t), move |st| {
            st.set_playback_speed(val);
        }));
    }
    let speed_slider = slider::<S>(
        "slider-speed",
        "trace speed",
        &format!("{:.2}x", a.playback_speed),
        SPEED_RANGE,
        0.05,
        inner_w,
        s,
        |u| u.snapshot.arena.playback_speed,
        QuiddityUiState::set_playback_speed,
        t,
    );

    let mut follow_row = row().w_full().gap(5.0).flex_wrap();
    for (i, lbl) in scene_lane_labels(s).into_iter().enumerate() {
        follow_row = follow_row.child(action::<S>(
            chip(&format!("follow-{i}"), &lbl, s.follow_car == i, t),
            move |st| st.set_follow_car(i),
        ));
    }

    let mut cam_row = row().w_full().gap(5.0).flex_wrap();
    for cam in InspectorCameraMode::ALL {
        let active = a.camera_mode == cam;
        let k = cam.key_id();
        cam_row = cam_row.child(action::<S>(chip(k, cam.label(), active, t), move |st| {
            st.set_camera_mode(cam);
        }));
    }

    let ov_row = row()
        .w_full()
        .gap(5.0)
        .flex_wrap()
        .child(action::<S>(
            chip("ov-fov", "think", a.show_fov_cone, t),
            |st| st.toggle_fov_cone(),
        ))
        .child(action::<S>(
            chip("ov-toi", "retrieve", a.show_toi_arc, t),
            |st| st.toggle_toi_arc(),
        ))
        .child(action::<S>(
            chip("ov-attn", "attention edges", a.show_attention_rays, t),
            |st| st.toggle_attention_rays(),
        ));

    let metrics = row()
        .key("arena-metrics")
        .w_full()
        .px(10.0)
        .py(8.0)
        .gap(8.0)
        .radius(8.0)
        .fill(t.surface_alt)
        .border(1.0, t.border)
        .child(stat_cell(
            "stat-toks",
            "tok/s",
            &format!("{:.1}", a.tok_per_s),
            t,
        ))
        .child(stat_cell(
            "stat-k",
            "k",
            &format!("{:.1}", a.mean_k),
            t,
        ))
        .child(stat_cell(
            "stat-entropy",
            "h",
            &format!("{:.2}", a.entropy),
            t,
        ))
        .child(stat_cell(
            "stat-clock",
            "elapsed",
            &format_clock(a.clock_sec),
            t,
        ));

    col()
        .w(inner_w)
        .gap(8.0)
        // Most-used live controls first so they sit above the fold of the default panel.
        .child(transport)
        .child(speed_slider)
        .child(speed_row)
        .child(hairline(t))
        .child(caption("view", t))
        .child(cam_row)
        .child(caption("overlays", t))
        .child(ov_row)
        .child(caption("follow lane", t))
        .child(follow_row)
        .child(hairline(t))
        .child(caption("prompt preset", t))
        .child(slot_row)
        .child(fmt_row)
        .child(metrics)
}

// ---------------------------------------------------------------- Panel 2: choice

fn ccs_sparkline(choice: &ChoiceTelemetry, width: f32, t: MonoTheme) -> El {
    let frame = el()
        .key("ccs-sparkline")
        .w(width)
        .h(30.0)
        .radius(6.0)
        .fill(t.surface_alt)
        .border(1.0, t.border)
        .a11y_hidden();

    let samples = &choice.ccs_history;
    if samples.len() < 2 {
        return frame.child(
            el().pin(Some(6.0), None, Some(6.0), Some(14.0))
                .h(1.0)
                .fill(t.grid_mid),
        );
    }

    let span = (samples.len() - 1) as f32;
    let line: Vec<[f32; 2]> = samples
        .iter()
        .enumerate()
        .map(|(i, v)| {
            let y = 1.0 - v.clamp(0.0, 1.0) * 0.84 - 0.08;
            [i as f32, y]
        })
        .collect();
    let mut area = line.clone();
    area.push([span, 1.0]);
    area.push([0.0, 1.0]);

    let shape = Shape::new()
        .line(
            [0.0, 0.50],
            [span, 0.50],
            1.0,
            rune::LineCap::Butt,
            t.grid_mid,
        )
        .fill(area, t.grid_faint)
        .stroke(line, 1.5, t.ink)
        .view_box(span, 1.0);

    frame.child(canvas(shape).w_full().h_full())
}

fn panel_choice<S: UiHostState>(s: &QuiddityUiState, inner_w: f32, t: MonoTheme) -> El {
    let ch = &s.snapshot.choice;
    let bar_w = (inner_w - 16.0).max(120.0);

    let libet = if ch.libet_r > 0.0 {
        format!("{:.2}", ch.libet_r)
    } else {
        "—".to_owned()
    };
    let ccs_header = row()
        .w_full()
        .justify_between()
        .center_y()
        .child(text("ccs").font(FONT_MICRO).color(t.ink_secondary))
        .child(
            text(lc(&format!(
                "{:.2}  libet r {}  obs {:.2}",
                ch.ccs_current, libet, ch.obs_audit
            )))
            .font(FONT_MONO)
            .color(t.ink),
        );

    let arb_block = col()
        .w_full()
        .px(8.0)
        .py(5.0)
        .gap(4.0)
        .radius(8.0)
        .fill(t.surface_alt)
        .border(1.0, t.border)
        .child(
            row()
                .w_full()
                .justify_between()
                .child(text("habit").font(FONT_MICRO).color(t.ink_muted))
                .child(
                    text(lc(&format!("g {:.2}", ch.arbitration_g)))
                        .font(FONT_MONO)
                        .color(t.ink),
                )
                .child(text("sovereign").font(FONT_MICRO).color(t.ink_secondary)),
        )
        .child(meter_bar(bar_w, ch.arbitration_g, Some(0.5), t));

    let cusum_ratio = if ch.cusum_threshold > 1e-4 {
        (ch.cusum / (ch.cusum_threshold * 1.4)).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let thr_pos = (1.0 / 1.4_f32).clamp(0.1, 0.95);
    let craving_block = col()
        .w_full()
        .px(8.0)
        .py(5.0)
        .gap(4.0)
        .radius(8.0)
        .fill(t.surface_alt)
        .border(1.0, if ch.veto_active { t.border_focus } else { t.border })
        .child(kv_row(
            "craving delta  cusum",
            &format!("{:.2}  {:.2}/{:.2}", ch.craving_delta, ch.cusum, ch.cusum_threshold),
            t,
        ))
        .child(meter_bar(bar_w, cusum_ratio, Some(thr_pos), t))
        .child(kv_row(
            "acc conflict  vetoes",
            &format!(
                "{:.2}  {}{}",
                ch.acc_conflict,
                ch.recent_vetoes,
                if ch.veto_active { "  veto active" } else { "" }
            ),
            t,
        ));

    let mut intentions_col = col()
        .w_full()
        .px(8.0)
        .py(5.0)
        .gap(2.0)
        .radius(8.0)
        .fill(t.surface_alt)
        .border(1.0, t.border)
        .child(text("implementation intentions").font(FONT_MICRO).color(t.ink_muted));
    if ch.gollwitzer_intentions.is_empty() {
        intentions_col = intentions_col.child(
            text("no compiled intentions")
                .font(FONT_MICRO)
                .color(t.ink_muted),
        );
    } else {
        for rule in ch.gollwitzer_intentions.iter().take(2) {
            intentions_col = intentions_col.child(
                text(lc(rule))
                    .font(FONT_MICRO)
                    .color(t.ink_secondary)
                    .truncate(),
            );
        }
    }

    let mut trap_row = row().w_full().gap(4.0).flex_wrap();
    for trap in PlantedTrap::ALL {
        let active = ch.active_trap == trap;
        trap_row = trap_row.child(action::<S>(
            chip(&format!("trap-{}", trap.label()), trap.label(), active, t),
            move |st| st.select_planted_trap(trap),
        ));
    }

    col()
        .w(inner_w)
        .gap(5.0)
        .child(ccs_header)
        .child(ccs_sparkline(ch, inner_w, t))
        .child(arb_block)
        .child(craving_block)
        .child(intentions_col)
        .child(kv_row("planted proxy", ch.active_trap.summary(), t))
        .child(trap_row)
}

// ---------------------------------------------------------------- Panel 3: population

fn pareto_canvas(pop: &PopulationTelemetry, width: f32, selected_mind: usize, t: MonoTheme) -> El {
    let h = 92.0;
    let box_el = el()
        .key("pareto-canvas")
        .w(width)
        .h(h)
        .radius(8.0)
        .fill(t.surface_alt)
        .border(1.0, t.border)
        .a11y_hidden();

    let mut shape = Shape::new()
        .line([8.0, h - 10.0], [width - 8.0, h - 10.0], 1.0, rune::LineCap::Butt, t.grid_mid)
        .line([8.0, 10.0], [8.0, h - 10.0], 1.0, rune::LineCap::Butt, t.grid_mid)
        .line([8.0, h * 0.45], [width - 8.0, h * 0.45], 1.0, rune::LineCap::Butt, t.grid_faint);

    if !pop.minds.is_empty() {
        let elo_min = 1800.0_f32;
        let elo_max = 2500.0_f32;
        let map_pt = |elo: f32, turing: f32| -> [f32; 2] {
            let nx = ((elo - elo_min) / (elo_max - elo_min)).clamp(0.0, 1.0);
            let ny = ((turing - 0.50) / 0.50).clamp(0.0, 1.0);
            [14.0 + nx * (width - 28.0), (h - 14.0) - ny * (h - 28.0)]
        };

        let mut front_pts: Vec<[f32; 2]> = pop
            .minds
            .iter()
            .filter(|m| m.pareto_front)
            .map(|m| map_pt(m.elo, m.turing))
            .collect();
        front_pts.sort_by(|a, b| a[0].total_cmp(&b[0]));
        if front_pts.len() >= 2 {
            shape = shape.stroke(front_pts, 1.2, t.grid_mid);
        }

        for m in &pop.minds {
            let [px, py] = map_pt(m.elo, m.turing);
            let r = 2.0 + m.ccs.clamp(0.0, 1.0) * 3.0;
            let col = if m.id == selected_mind {
                t.fill_solid
            } else if m.pareto_front {
                t.ink
            } else {
                t.ink_muted
            };
            shape = shape.rounded_rect([px - r, py - r, r * 2.0, r * 2.0], r, col);
        }
    }

    box_el.child(canvas(shape.view_box(width, h)).w_full().h_full())
}

fn panel_population<S: UiHostState>(s: &QuiddityUiState, inner_w: f32, t: MonoTheme) -> El {
    let pop = &s.snapshot.population;
    let selected = s.snapshot.mind.selected_mind;

    let cycles_strip = row()
        .w_full()
        .px(10.0)
        .py(6.0)
        .gap(8.0)
        .radius(8.0)
        .fill(t.surface_alt)
        .border(1.0, t.border)
        .child(stat_cell("cyc-grpo", "grpo", &pop.grpo_rounds.to_string(), t))
        .child(stat_cell("cyc-dusk", "dusk", &pop.dusk_cycles.to_string(), t))
        .child(stat_cell("cyc-rsi", "rsi", &pop.rsi_generations.to_string(), t));

    let pareto_caption = row()
        .w_full()
        .justify_between()
        .child(text("pareto rust x english").font(FONT_MICRO).color(t.ink_muted))
        .child(text("size = ccs").font(FONT_MICRO).color(t.ink_muted));

    let mut table = col().w_full().gap(2.0);
    table = table.child(
        row()
            .w_full()
            .px(6.0)
            .py(3.0)
            .justify_between()
            .child(text("id  st  rust  eng   ccs  k    stage").font(FONT_MICRO).color(t.ink_muted)),
    );

    let mut sort_row = row().w_full().gap(5.0).flex_wrap().center_y().child(caption("sort", t));
    for sort in PopulationSort::ALL {
        sort_row = sort_row.child(action::<S>(
            chip(&format!("pop-sort-{}", sort.label()), sort.label(), s.population_sort == sort, t),
            move |st| st.set_population_sort(sort),
        ));
    }
    let mut minds: Vec<_> = pop.minds.iter().collect();
    match s.population_sort {
        PopulationSort::Id => minds.sort_by_key(|m| m.id),
        PopulationSort::Elo => minds.sort_by(|a, b| b.elo.total_cmp(&a.elo)),
        PopulationSort::Ccs => minds.sort_by(|a, b| b.ccs.total_cmp(&a.ccs)),
        PopulationSort::Turing => minds.sort_by(|a, b| b.turing.total_cmp(&a.turing)),
    }

    if minds.is_empty() {
        table = table.child(
            el().w_full()
                .px(8.0)
                .py(8.0)
                .radius(6.0)
                .fill(t.surface_alt)
                .border(1.0, t.border)
                .child(text("registry awaiting boot").font(FONT_MICRO).color(t.ink_muted)),
        );
    } else {
        for m in minds {
            let mid = m.id;
            let is_sel = mid == selected;
            let co = m.cohort.chars().next().unwrap_or('m');
            let line = lc(&format!(
                "{:02}  {co}   {:4.0}  {:.2}  {:.2} {:.1}  {}",
                m.id, m.elo, m.turing, m.ccs, m.k_bar, m.archetype
            ));
            let name = m.name.clone();
            table = table.child(action::<S>(
                row()
                    .key(format!("mind-row-{mid}"))
                    .role("button")
                    .label(lc(&format!("load checkpoint {name}")))
                    .w_full()
                    .h(22.0)
                    .px(6.0)
                    .radius(5.0)
                    .center_y()
                    .fill(if is_sel { t.surface_active } else { t.surface_alt })
                    .border(1.0, if is_sel { t.border_focus } else { t.border })
                    .hover(t.surface_hover)
                    .cursor(Cursor::Pointer)
                    .child(
                        text(line)
                            .font(FONT_MICRO)
                            .color(if is_sel { t.ink } else { t.ink_secondary })
                            .truncate(),
                    ),
                move |st| st.select_mind(mid),
            ));
        }
    }

    col()
        .w(inner_w)
        .gap(8.0)
        .child(cycles_strip)
        .child(pareto_caption)
        .child(pareto_canvas(pop, inner_w, selected, t))
        .child(hairline(t))
        .child(sort_row)
        .child(table)
}

// ---------------------------------------------------------------- Panel 4: mind

fn loop_histogram_canvas(hist: &[f32; 12], width: f32, t: MonoTheme) -> El {
    let h = 44.0;
    let peak = hist.iter().copied().fold(0.05_f32, f32::max);
    let mut shape = Shape::new().line(
        [0.0, h - 1.0],
        [width, h - 1.0],
        1.0,
        rune::LineCap::Butt,
        t.grid_mid,
    );
    let slot_w = width / 12.0;
    let bar_w = (slot_w - 4.0).max(3.0);
    for (i, &val) in hist.iter().enumerate() {
        let frac = (val / peak).clamp(0.0, 1.0);
        let bh = (frac * (h - 6.0)).max(if val > 0.0 { 2.0 } else { 1.0 });
        let x = i as f32 * slot_w + 2.0;
        let y = (h - 2.0 - bh).max(1.0);
        let col = if frac > 0.65 { t.fill_solid } else { t.ink_secondary };
        shape = shape.rounded_rect([x, y, bar_w, bh], 1.5, col);
    }

    el().key("loop-histogram")
        .w(width)
        .h(h)
        .radius(6.0)
        .fill(t.surface_alt)
        .border(1.0, t.border)
        .a11y_hidden()
        .child(canvas(shape.view_box(width, h)).w_full().h_full())
}

fn drive_row(d: &DriveReading, bar_w: f32, t: MonoTheme) -> El {
    row()
        .w_full()
        .justify_between()
        .center_y()
        .gap(6.0)
        .child(text(lc(&d.name)).w(62.0).font(FONT_MICRO).color(t.ink_secondary))
        .child(signed_meter_bar(bar_w, d.deviation, t))
        .child(
            text(lc(&format!("{:+.2}", d.deviation)))
                .w(36.0)
                .align(Align::End)
                .font(FONT_MICRO)
                .color(t.ink),
        )
}

fn panel_mind(m: &MindTelemetry, inner_w: f32, t: MonoTheme) -> El {
    let drive_bar_w = (inner_w - 114.0).max(80.0);
    let attn_bar_w = (inner_w - 108.0).max(80.0);

    let header_meta = row()
        .w_full()
        .px(10.0)
        .py(6.0)
        .justify_between()
        .center_y()
        .radius(8.0)
        .fill(t.surface_alt)
        .border(1.0, t.border)
        .child(
            text(lc(&format!(
                "#{:02}  {}  {}",
                m.selected_mind, m.cohort, m.archetype
            )))
            .font(FONT_MONO)
            .color(t.ink),
        )
        .child(
            text(lc(&m.dusk_phase))
                .font(FONT_MICRO)
                .color(t.ink_secondary),
        );

    let mut drives_col = col().w_full().gap(4.0);
    for d in &m.drives {
        drives_col = drives_col.child(drive_row(d, drive_bar_w, t));
    }

    let mut attn_col = col()
        .w_full()
        .gap(4.0)
        .child(text("expert / rag attention").font(FONT_MICRO).color(t.ink_muted));
    if m.attention.is_empty() {
        attn_col = attn_col.child(text("no active entities").font(FONT_MICRO).color(t.ink_muted));
    } else {
        for ea in &m.attention {
            attn_col = attn_col.child(
                row()
                    .w_full()
                    .justify_between()
                    .center_y()
                    .gap(6.0)
                    .child(text(lc(&ea.entity)).w(54.0).font(FONT_MICRO).color(t.ink_secondary))
                    .child(meter_bar(attn_bar_w, ea.weight, None, t))
                    .child(
                        text(lc(&format!("{:.0}%", ea.weight.clamp(0.0, 1.0) * 100.0)))
                            .w(32.0)
                            .align(Align::End)
                            .font(FONT_MICRO)
                            .color(t.ink),
                    ),
            );
        }
    }

    let decode_axes = [
        ("temp", m.decode.temperature),
        ("rep pen", m.decode.repetition),
        ("ngram", m.decode.ngram),
        ("top-k", m.decode.top_k_mass),
        ("entropy", m.decode.entropy),
    ];
    let mut decode_col = col()
        .w_full()
        .gap(4.0)
        .child(text("decode trace").font(FONT_MICRO).color(t.ink_muted));
    for (axis, val) in decode_axes {
        decode_col = decode_col.child(
            row()
                .w_full()
                .justify_between()
                .center_y()
                .gap(6.0)
                .child(text(axis).w(62.0).font(FONT_MICRO).color(t.ink_secondary))
                .child(signed_meter_bar(drive_bar_w, val, t))
                .child(
                    text(lc(&format!("{val:+.2}")))
                        .w(36.0)
                        .align(Align::End)
                        .font(FONT_MICRO)
                        .color(t.ink),
                ),
        );
    }

    let dusk_box = col()
        .w_full()
        .px(10.0)
        .py(7.0)
        .gap(4.0)
        .radius(8.0)
        .fill(t.surface_alt)
        .border(1.0, if m.dusk_active { t.border_focus } else { t.border })
        .child(kv_row(
            "dusk pressure",
            &format!("{:.2}", m.dusk_pressure),
            t,
        ))
        .child(meter_bar((inner_w - 20.0).max(100.0), m.dusk_pressure, Some(0.80), t));

    col()
        .w(inner_w)
        .gap(8.0)
        .child(header_meta)
        .child(drives_col)
        .child(hairline(t))
        .child(attn_col)
        .child(hairline(t))
        .child(kv_row("loop depth", "k = 1..12+", t))
        .child(loop_histogram_canvas(&m.loop_histogram, inner_w, t))
        .child(hairline(t))
        .child(decode_col)
        .child(dusk_box)
}

// ---------------------------------------------------------------- Panel 5: league

fn panel_league<S: UiHostState>(s: &QuiddityUiState, inner_w: f32, t: MonoTheme) -> El {
    let l = &s.snapshot.league;
    let clean_count = l.bots.iter().filter(|b| !b.historical).count();

    let bridge_row = row()
        .w_full()
        .px(12.0)
        .py(8.0)
        .justify_between()
        .center_y()
        .radius(8.0)
        .fill(t.surface_alt)
        .border(1.0, t.border)
        .child(
            col()
                .gap(2.0)
                .child(
                    text(lc(&format!("{clean_count} ladder entries")))
                        .font(FONT_LABEL)
                        .color(t.ink),
                )
                .child(
                    text(lc(&format!("experts  {}", l.experts_addr)))
                        .font(FONT_MICRO)
                        .color(t.ink_secondary),
                ),
        )
        .child(action::<S>(
            chip(
                "btn-experts",
                if l.experts_connected {
                    "disconnect experts"
                } else {
                    "connect experts"
                },
                l.experts_connected,
                t,
            ),
            |st| st.toggle_experts_bridge(),
        ));

    let quarantine_row = row()
        .key("quarantine-row")
        .w_full()
        .px(12.0)
        .py(8.0)
        .justify_between()
        .center_y()
        .radius(8.0)
        .fill(t.surface_alt)
        .border(1.0, t.border_focus)
        .child(
            text(lc(&format!("quarantined  {}", l.quarantined_path)))
                .font(FONT_MONO)
                .color(t.ink),
        )
        .child(
            el().px(8.0)
                .py(2.0)
                .radius(5.0)
                .fill(t.fill_solid)
                .child(
                    text(if l.quarantine_blocked { "blocked" } else { "checked" })
                        .font(FONT_MICRO)
                        .color(t.ink_inverse),
                ),
        );

    let mut ladder = col().w_full().gap(3.0);
    ladder = ladder.child(
        row()
            .w_full()
            .px(8.0)
            .py(3.0)
            .justify_between()
            .child(text("entry").w(190.0).font(FONT_MICRO).color(t.ink_muted))
            .child(text("tier").w(56.0).font(FONT_MICRO).color(t.ink_muted))
            .child(text("score").w(56.0).font(FONT_MICRO).color(t.ink_muted))
            .child(text("winrate").w(150.0).font(FONT_MICRO).color(t.ink_muted))
            .child(
                text("tasks")
                    .w(48.0)
                    .align(Align::End)
                    .font(FONT_MICRO)
                    .color(t.ink_muted),
            ),
    );

    let mut tiers: Vec<&str> = Vec::new();
    for b in &l.bots {
        if !tiers.contains(&b.tier.as_str()) {
            tiers.push(b.tier.as_str());
        }
    }
    let mut sort_row = row().w_full().gap(5.0).flex_wrap().center_y().child(caption("sort", t));
    for sort in LeagueSort::ALL {
        sort_row = sort_row.child(action::<S>(
            chip(&format!("league-sort-{}", sort.label()), sort.label(), s.league_sort == sort, t),
            move |st| st.set_league_sort(sort),
        ));
    }
    let mut tier_row = row()
        .w_full()
        .gap(5.0)
        .flex_wrap()
        .center_y()
        .child(caption("tier", t))
        .child(action::<S>(
            chip("league-tier-all", "all", s.league_tier.is_none(), t),
            |st| st.set_league_tier(None),
        ));
    for (i, tier) in tiers.iter().enumerate() {
        let owned = (*tier).to_owned();
        let active = s.league_tier.as_deref() == Some(*tier);
        tier_row = tier_row.child(action::<S>(
            chip(&format!("league-tier-{i}"), tier, active, t),
            move |st| st.set_league_tier(Some(owned.clone())),
        ));
    }

    let mut bots: Vec<(usize, &crate::telemetry::LeagueBotEntry)> = l
        .bots
        .iter()
        .enumerate()
        .filter(|(_, b)| s.league_tier.as_deref().is_none_or(|tier| b.tier == tier))
        .collect();
    match s.league_sort {
        LeagueSort::Elo => bots.sort_by(|a, b| b.1.elo.total_cmp(&a.1.elo)),
        LeagueSort::Winrate => bots.sort_by(|a, b| b.1.winrate.total_cmp(&a.1.winrate)),
        LeagueSort::Games => bots.sort_by_key(|b| std::cmp::Reverse(b.1.games)),
        LeagueSort::Name => bots.sort_by(|a, b| a.1.name.cmp(&b.1.name)),
    }

    for (idx, bot) in bots {
        ladder = ladder.child(
            row()
                .key(format!("league-bot-{idx}"))
                .w_full()
                .px(8.0)
                .py(5.0)
                .justify_between()
                .center_y()
                .radius(6.0)
                .fill(t.surface_alt)
                .border(1.0, t.border)
                .child(
                    text(lc(&bot.name))
                        .w(190.0)
                        .font(FONT_MONO)
                        .color(t.ink)
                        .truncate(),
                )
                .child(text(lc(&bot.tier)).w(56.0).font(FONT_MICRO).color(t.ink_secondary))
                .child(
                    text(lc(&format!("{:.0}", bot.elo)))
                        .w(56.0)
                        .font(FONT_MONO)
                        .color(t.ink),
                )
                .child(
                    row()
                        .w(150.0)
                        .gap(8.0)
                        .center_y()
                        .child(meter_bar(96.0, bot.winrate, Some(0.5), t))
                        .child(
                            text(lc(&format!("{:.0}%", bot.winrate.clamp(0.0, 1.0) * 100.0)))
                                .w(36.0)
                                .align(Align::End)
                                .font(FONT_MICRO)
                                .color(t.ink),
                        ),
                )
                .child(
                    text(lc(&format!("{}", bot.games)))
                        .w(48.0)
                        .align(Align::End)
                        .font(FONT_MICRO)
                        .color(t.ink_muted),
                ),
        );
    }

    col()
        .w(inner_w)
        .gap(10.0)
        .child(bridge_row)
        .child(quarantine_row)
        .child(hairline(t))
        .child(sort_row)
        .child(tier_row)
        .child(ladder)
}

// ---------------------------------------------------------------- Panel 6: system

fn panel_system<S: UiHostState>(sys: &SystemTelemetry, inner_w: f32, t: MonoTheme) -> El {
    let vram_frac = if sys.vram_budget_mib > 0 {
        (sys.vram_mib as f32 / sys.vram_budget_mib as f32).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let nvml_bar_w = (inner_w - 24.0).max(160.0);

    let nvml_card = col()
        .w_full()
        .px(12.0)
        .py(10.0)
        .gap(8.0)
        .radius(8.0)
        .fill(t.surface_alt)
        .border(1.0, t.border)
        .child(kv_row(
            &format!("{}  vram", sys.gpu_name),
            &format!("{} / {} mib", sys.vram_mib, sys.vram_budget_mib),
            t,
        ))
        .child(meter_bar(nvml_bar_w, vram_frac, Some(0.90), t))
        .child(
            row()
                .w_full()
                .gap(10.0)
                .child(stat_cell("nvml-watts", "watts", &format!("{:.1} w", sys.watts), t))
                .child(stat_cell("nvml-temp", "temp", &format!("{} c", sys.temp_c), t))
                .child(stat_cell("nvml-tflops", "tflops", &format!("{:.1}", sys.tflops), t)),
        );

    let throughput_card = row()
        .w_full()
        .px(12.0)
        .py(8.0)
        .gap(10.0)
        .radius(8.0)
        .fill(t.surface_alt)
        .border(1.0, t.border)
        .child(stat_cell("thr-evs", "ev/s", &format_rate(sys.events_per_sec), t))
        .child(stat_cell("thr-toks", "tok/s", &format_rate(sys.tokens_per_sec), t))
        .child(stat_cell("thr-ms", "ms/step", &format!("{:.2}", sys.ms_per_step), t));

    let onto_card = col()
        .w_full()
        .px(12.0)
        .py(8.0)
        .gap(6.0)
        .radius(8.0)
        .fill(t.surface_alt)
        .border(1.0, t.border)
        .child(kv_row(
            "stage",
            &format!("{}   peft {:.2}", sys.stage, sys.plasticity),
            t,
        ))
        .child(meter_bar(nvml_bar_w, sys.plasticity, None, t));

    let mut ks_col = col().w_full().gap(4.0);
    for ks in &sys.kill_switches {
        ks_col = ks_col.child(
            row()
                .key(format!("ks-row-{}", lc(&ks.code)))
                .w_full()
                .px(10.0)
                .py(5.0)
                .justify_between()
                .center_y()
                .radius(6.0)
                .fill(t.surface_alt)
                .border(1.0, if ks.tripped { t.border_focus } else { t.border })
                .child(
                    row()
                        .gap(10.0)
                        .center_y()
                        .child(text(lc(&ks.code)).w(42.0).font(FONT_MONO).color(t.ink))
                        .child(text(lc(&ks.label)).w(140.0).font(FONT_MICRO).color(t.ink_secondary)),
                )
                .child(
                    row()
                        .gap(10.0)
                        .center_y()
                        .child(text(lc(&ks.detail)).font(FONT_MICRO).color(t.ink_muted))
                        .child(
                            el().px(7.0)
                                .py(2.0)
                                .radius(5.0)
                                .fill(if ks.tripped { t.fill_solid } else { t.surface })
                                .border(1.0, if ks.tripped { t.fill_solid } else { t.border })
                                .child(
                                    text(if ks.tripped { "tripped" } else { "ok" })
                                        .font(FONT_MICRO)
                                        .color(if ks.tripped { t.ink_inverse } else { t.ink }),
                                ),
                        ),
                ),
        );
    }

    let ckpt_row = row()
        .w_full()
        .px(12.0)
        .py(8.0)
        .justify_between()
        .center_y()
        .radius(8.0)
        .fill(t.surface_alt)
        .border(1.0, t.border)
        .child(
            col()
                .gap(2.0)
                .child(
                    text(lc(&format!(
                        "sha-256 + ed25519  {}{}",
                        if sys.checkpoint_verified {
                            "verified"
                        } else {
                            "pending"
                        },
                        if sys.checkpoint_signed { "  signed" } else { "" }
                    )))
                    .font(FONT_MICRO)
                    .color(t.ink_secondary),
                )
                .child(text(lc(&sys.checkpoint_sha256)).font(FONT_MONO).color(t.ink)),
        )
        .child(action::<S>(
            chip("btn-ckpt-verify", "verify sha-256 + ed25519", sys.checkpoint_verified, t),
            |st| st.request_checkpoint_verify(),
        ));

    col()
        .w(inner_w)
        .gap(10.0)
        .child(nvml_card)
        .child(throughput_card)
        .child(onto_card)
        .child(hairline(t))
        .child(ks_col)
        .child(ckpt_row)
}

// ---------------------------------------------------------------- Panel 7: sandbox (cradle)

fn no_host_note(t: MonoTheme, msg: &str) -> El {
    el().w_full()
        .px(10.0)
        .py(8.0)
        .radius(8.0)
        .fill(t.surface_alt)
        .border(1.0, t.border_focus)
        .child(
            text(lc(msg))
                .font(FONT_MICRO)
                .color(t.ink_secondary)
                .wrap(),
        )
}

fn panel_sandbox<S: UiHostState>(s: &QuiddityUiState, inner_w: f32, t: MonoTheme) -> El {
    let sb = &s.snapshot.sandbox;
    let mut body = col().w(inner_w).gap(8.0);
    if !sb.live {
        body = body.child(no_host_note(
            t,
            "no live cradle on this host: boot the engine to drive verification",
        ));
    }

    let stats = row()
        .key("sandbox-stats")
        .w_full()
        .px(10.0)
        .py(8.0)
        .gap(8.0)
        .radius(8.0)
        .fill(t.surface_alt)
        .border(1.0, t.border)
        .child(stat_cell("sb-time", "elapsed", &format!("{:.1}s", sb.elapsed_s), t))
        .child(stat_cell("sb-rustc", "rustc calls", &format!("{}", sb.rustc_calls), t))
        .child(stat_cell("sb-fuel", "fuel", &format!("{:.0}", sb.fuel), t))
        .child(stat_cell("sb-tests", "tests passed", &sb.tests_passed.to_string(), t));

    let transport = row()
        .w_full()
        .gap(5.0)
        .flex_wrap()
        .child(action::<S>(
            chip("sb-play", if sb.paused { "play" } else { "pause" }, false, t),
            |st| st.toggle_sim_paused(),
        ))
        .child(action::<S>(chip("sb-step", "step", false, t), |st| st.step_sim()))
        .child(action::<S>(chip("sb-kickoff", "new turn", false, t), |st| {
            st.reset_kickoff();
        }))
        .child(action::<S>(chip("sb-reset-match", "new chat", false, t), |st| {
            st.reset_match();
        }));

    let mut policy_row = row().w_full().gap(5.0).flex_wrap();
    for policy in ControlPolicy::ALL {
        let key = format!("policy-{}", policy.label());
        let node = if !sb.sandbox_available {
            disabled_chip(&key, &format!("{} (no sandbox)", policy.label()), t)
        } else {
            action::<S>(chip(&key, policy.label(), sb.policy == policy, t), move |st| {
                st.set_control_policy(policy);
            })
        };
        policy_row = policy_row.child(node);
    }

    let fuel = slider::<S>(
        "slider-fuel",
        "fuel budget",
        &format!("{:.0} instr", sb.fuel),
        (3.0, 7.0),
        0.1,
        inner_w,
        s,
        QuiddityUiState::fuel_log10,
        QuiddityUiState::set_fuel_log10,
        t,
    );
    let mut grav_row = row().w_full().gap(5.0).flex_wrap();
    for (key, lbl, g) in [
        ("fuel-tight", "tight", 10_000.0_f32),
        ("fuel-default", "default", crate::telemetry::DEFAULT_FUEL),
        ("fuel-loose", "loose", 5_000_000.0),
        ("fuel-epoch", "epoch", 10_000_000.0),
    ] {
        let active = (sb.fuel - g).abs() < 0.5;
        grav_row = grav_row.child(action::<S>(chip(key, lbl, active, t), move |st| st.set_gravity(g)));
    }

    let boost_row = row().w_full().gap(5.0).flex_wrap().child(action::<S>(
        chip("sb-boost", "ignore wall cap", sb.ignore_wall_cap, t),
        |st| st.toggle_unlimited_boost(),
    ));

    let mut launch_row = row().w_full().gap(5.0).flex_wrap();
    for launch in ProbePreset::ALL {
        launch_row = launch_row.child(action::<S>(
            chip(launch.key_id(), launch.label(), false, t),
            move |st| st.launch_probe(launch),
        ));
    }

    // Fixed column grid: label | ms bar + value | fuel bar + value | state.
    const LABEL_W: f32 = 64.0;
    const MS_NUM_W: f32 = 34.0;
    const FUEL_NUM_W: f32 = 26.0;
    let bar_w = (inner_w * 0.16).clamp(30.0, 90.0);
    let ms_col = bar_w + 6.0 + MS_NUM_W;
    let fuel_col = bar_w + 4.0 + FUEL_NUM_W;
    let header = row()
        .w_full()
        .px(7.0)
        .gap(6.0)
        .child(caption("module", t).w(LABEL_W))
        .child(caption("ms", t).w(ms_col))
        .child(caption("fuel", t).w(fuel_col))
        .child(caption("state", t));
    let mut rows = col().w_full().gap(3.0);
    if sb.rows.is_empty() {
        rows = rows.child(caption("no executions", t));
    }
    for (i, c) in sb.rows.iter().enumerate() {
        let inspected = s.exec_inspect == Some(c.id);
        let state = if c.blocked {
            "blocked"
        } else if c.timed_out {
            "timeout"
        } else if c.passed {
            "pass"
        } else {
            "fail"
        };
        let id = c.id;
        rows = rows.child(action::<S>(
            row()
                .key(format!("exec-row-{i}"))
                .role("button")
                .label(lc(&format!("inspect module {}", c.label)))
                .w_full()
                .h(24.0)
                .px(6.0)
                .gap(6.0)
                .radius(5.0)
                .center_y()
                .cursor(Cursor::Pointer)
                .fill(if inspected { t.surface_active } else { t.surface_alt })
                .border(1.0, if inspected { t.border_focus } else { t.border })
                .hover(t.surface_hover)
                .child(text(lc(&c.label)).w(LABEL_W).font(FONT_MONO).color(t.ink).truncate())
                .child(
                    row()
                        .w(ms_col)
                        .gap(6.0)
                        .center_y()
                        .child(meter_bar(bar_w, c.ms / 2000.0, Some(0.9), t))
                        .child(
                            text(format!("{:.0}", c.ms))
                                .w(MS_NUM_W)
                                .font(FONT_MICRO)
                                .color(t.ink),
                        ),
                )
                .child(
                    row()
                        .w(fuel_col)
                        .gap(4.0)
                        .center_y()
                        .child(meter_bar(bar_w, c.fuel_pct / 100.0, None, t))
                        .child(
                            text(format!("{:.0}", c.fuel_pct))
                                .w(FUEL_NUM_W)
                                .font(FONT_MICRO)
                                .color(t.ink),
                        ),
                )
                .child(text(state).font(FONT_MICRO).color(t.ink_secondary).truncate()),
            move |st| st.inspect_exec(id),
        ));
    }

    body.child(stats)
        .child(transport)
        .child(hairline(t))
        .child(caption("execution mode", t))
        .child(policy_row)
        .child(fuel)
        .child(grav_row)
        .child(boost_row)
        .child(hairline(t))
        .child(caption("probe presets", t))
        .child(launch_row)
        .child(hairline(t))
        .child(header)
        .child(rows)
}

// ---------------------------------------------------------------- Panel 8: events

/// Most event lines rendered at once (the host keeps a larger ring).
const EVENT_ROWS_MAX: usize = 120;

fn panel_events<S: UiHostState>(s: &QuiddityUiState, inner_w: f32, t: MonoTheme) -> El {
    let sb = &s.snapshot.sandbox;
    let mut body = col().w(inner_w).gap(8.0);
    if !sb.live {
        body = body.child(no_host_note(
            t,
            "no live engine on this host: boot to stream events",
        ));
    }

    let mut filter_row = row().w_full().gap(5.0).flex_wrap();
    for kind in UiEventKind::ALL {
        let on = s.event_filter & kind.bit() != 0;
        filter_row = filter_row.child(action::<S>(
            chip(&format!("ev-filter-{}", kind.label()), kind.label(), on, t),
            move |st| st.toggle_event_filter(kind),
        ));
    }

    let shown: Vec<_> = sb
        .events
        .iter()
        .rev()
        .filter(|e| s.event_filter & e.kind.bit() != 0)
        .take(EVENT_ROWS_MAX)
        .collect();

    let head = row()
        .w_full()
        .justify_between()
        .center_y()
        .child(
            text(lc(&format!("{} shown  {} total", shown.len(), sb.total_events)))
                .font(FONT_MICRO)
                .color(t.ink_secondary),
        )
        .child(action::<S>(chip("ev-clear", "clear", false, t), |st| st.clear_events()));

    let mut list = col().key("event-list").w_full().gap(2.0);
    if shown.is_empty() {
        list = list.child(caption("no events", t));
    }
    for e in shown {
        list = list.child(
            row()
                .key(format!("ev-{}", e.seq))
                .w_full()
                .gap(6.0)
                .px(6.0)
                .py(2.0)
                .radius(4.0)
                .fill(if e.kind == UiEventKind::Turn { t.surface_active } else { t.surface_alt })
                .child(text(format!("{:7.2}", e.time)).w(48.0).font(FONT_MICRO).color(t.ink_muted))
                .child(text(e.kind.label()).w(48.0).font(FONT_MICRO).color(t.ink_secondary))
                .child(text(lc(&e.text)).font(FONT_MICRO).color(t.ink).truncate()),
        );
    }

    body.child(filter_row).child(head).child(hairline(t)).child(list)
}

// ---------------------------------------------------------------- Panel 9: view

const SHORTCUTS: [(&str, &str); 16] = [
    ("space", "play / pause"),
    (".", "step one tick"),
    ("r", "new turn"),
    ("shift+r", "new chat"),
    ("[  ]", "slower / faster"),
    ("c", "next view"),
    ("f", "follow next lane"),
    ("0", "reset orbit"),
    ("drag trace", "pan"),
    ("wheel trace", "zoom"),
    ("1  2  3", "think / retrieve / attention"),
    ("h", "hide panels"),
    ("t  m", "theme / trace mode"),
    ("tab", "next panel"),
    ("ctrl+1..9", "workspace"),
    ("super+alt+arrow", "carry panel"),
];

fn panel_view<S: UiHostState>(s: &QuiddityUiState, inner_w: f32, t: MonoTheme) -> El {
    let fov = slider::<S>(
        "slider-fov",
        "view fov",
        &format!("{:.0} deg", s.camera_fov),
        CAMERA_FOV_RANGE,
        1.0,
        inner_w,
        s,
        |u| u.camera_fov,
        QuiddityUiState::set_camera_fov,
        t,
    );
    let zoom = slider::<S>(
        "slider-zoom",
        "view distance",
        &format!("{:.0} uu", s.orbit_dist),
        ORBIT_DIST_RANGE,
        50.0,
        inner_w,
        s,
        |u| u.orbit_dist,
        |u, v| {
            u.orbit_dist = v;
            u.finalize_scene();
        },
        t,
    );

    let mut cam_row = row().w_full().gap(5.0).flex_wrap();
    for cam in InspectorCameraMode::ALL {
        cam_row = cam_row.child(action::<S>(
            chip(&format!("view-{}", cam.key_id()), cam.label(), s.snapshot.arena.camera_mode == cam, t),
            move |st| st.set_camera_mode(cam),
        ));
    }

    let actions = row()
        .w_full()
        .gap(5.0)
        .flex_wrap()
        .child(action::<S>(chip("view-reset-orbit", "reset camera", false, t), |st| {
            st.reset_orbit();
        }))
        .child(action::<S>(chip("view-follow-next", "follow next", false, t), |st| {
            st.follow_next_car();
        }))
        .child(action::<S>(chip("view-capture", "capture png", false, t), |st| {
            st.request_capture();
        }))
        .child(action::<S>(chip("view-hide-panels", "hide panels", false, t), |st| {
            st.toggle_hide_workspace_panels();
        }))
        .child(action::<S>(chip("view-reset-layout", "reset layout", false, t), |st| {
            st.reset_layout();
        }));

    let mut body = col()
        .w(inner_w)
        .gap(8.0)
        .child(cam_row)
        .child(fov)
        .child(zoom)
        .child(actions);
    if !s.status_note.is_empty() {
        body = body.child(
            text(lc(&s.status_note))
                .key("view-status")
                .font(FONT_MICRO)
                .color(t.ink_secondary)
                .wrap(),
        );
    }
    let mut keys = col().w_full().gap(2.0);
    for (k, what) in SHORTCUTS {
        keys = keys.child(kv_row(k, what, t));
    }
    body.child(hairline(t)).child(caption("shortcuts", t)).child(keys)
}

// ---------------------------------------------------------------- Panel 10: train

fn panel_train<S: UiHostState>(s: &QuiddityUiState, inner_w: f32, t: MonoTheme) -> El {
    let tr = &s.snapshot.train;

    let mut job_row = row().w_full().gap(5.0).flex_wrap();
    for kind in JobKind::ALL {
        let active = s.selected_job == kind;
        job_row = job_row.child(action::<S>(
            chip(kind.key_id(), kind.label(), active, t),
            move |st| st.select_job(kind),
        ));
    }

    let running = tr.job.is_running();
    let (prog_frac, prog_label) = match &tr.job {
        crate::telemetry::JobStatus::Running { step, total, loss, pid, .. } => (
            if *total > 0 { *step as f32 / *total as f32 } else { 0.0 },
            format!("pid {pid}  step {step}/{total}  loss {loss:.3}"),
        ),
        other => (0.0, other.label()),
    };
    let status_card = col()
        .key("train-status")
        .w_full()
        .px(12.0)
        .py(8.0)
        .gap(6.0)
        .radius(8.0)
        .fill(t.surface_alt)
        .border(1.0, if running { t.border_focus } else { t.border })
        .child(kv_row("job", &prog_label, t))
        .child(meter_bar((inner_w - 24.0).max(120.0), prog_frac, None, t));

    let transport = row()
        .w_full()
        .gap(5.0)
        .flex_wrap()
        .child(if running {
            disabled_chip("btn-job-start", "start job (running)", t)
        } else {
            action::<S>(chip("btn-job-start", "start job", false, t), |st| st.start_job())
        })
        .child(if running {
            action::<S>(chip("btn-job-stop", "stop job", false, t), |st| st.stop_job())
        } else {
            disabled_chip("btn-job-stop", "stop job (idle)", t)
        });

    // Editable hyperparameter rows (UI-local until StartJob).
    let mut opts_col = col().w_full().gap(4.0);
    for &(flag, _default, _kind) in s.selected_job.option_spec() {
        let key = flag.to_owned();
        let edit_key = key.clone();
        let commit_key = key.clone();
        let value = s.job_options.get(flag).cloned().unwrap_or_default();
        let edit = s.job_edits.get(flag);
        let field = match edit {
            Some(e) => text_input(e, FONT_MONO)
                .key(format!("opt-{flag}"))
                .label(lc(&format!("option {flag}")))
                .color(t.ink)
                .w_full()
                .on_edit(move |st: &mut S| {
                    st.ui_mut().job_edits.get_mut(&edit_key).expect("option edit")
                })
                .on_input_key(move |st: &mut S, ev: &KeyEvent, _tx: &mut Tx| {
                    if ev.key == Key::Enter {
                        st.ui_mut().commit_job_edit(&commit_key);
                        return true;
                    }
                    false
                }),
            None => text(value.clone()).font(FONT_MONO).color(t.ink),
        };
        opts_col = opts_col.child(
            row()
                .w_full()
                .gap(8.0)
                .center_y()
                .child(text(lc(flag)).w(150.0).font(FONT_MICRO).color(t.ink_secondary).truncate())
                .child(auto_grow(field, 1, 1).grow(1.0).min_w(0.0)),
        );
    }

    // Resume checkpoint selector.
    let mut ckpt_row = row().w_full().gap(5.0).flex_wrap();
    let current_resume = s.job_options.get("resume-ckpt").cloned().unwrap_or_default();
    let mut names: Vec<String> = tr.checkpoints.clone();
    for m in &s.snapshot.population.minds {
        if !names.contains(&m.name) {
            names.push(m.name.clone());
        }
    }
    for name in names.into_iter().take(6) {
        let active = current_resume == name;
        let owned = name.clone();
        ckpt_row = ckpt_row.child(action::<S>(
            chip(&format!("resume-{}", lc(&name)), &name, active, t),
            move |st| st.set_job_option("resume-ckpt".into(), owned.clone()),
        ));
    }

    let mut body = col()
        .w(inner_w)
        .gap(8.0)
        .child(caption("job selector", t))
        .child(job_row)
        .child(status_card)
        .child(transport)
        .child(hairline(t))
        .child(caption("hyperparameters (enter to commit)", t))
        .child(opts_col)
        .child(hairline(t))
        .child(caption("resume checkpoint", t))
        .child(ckpt_row);
    if !tr.note.is_empty() {
        body = body.child(caption(&tr.note, t));
    }
    body
}

// ---------------------------------------------------------------- Panel 11: eval

fn panel_eval<S: UiHostState>(s: &QuiddityUiState, inner_w: f32, t: MonoTheme) -> El {
    let ev = &s.snapshot.eval;

    let mut suite_row = row().w_full().gap(5.0).flex_wrap();
    for suite in Suite::ALL {
        let active = s.selected_suite == suite;
        suite_row = suite_row.child(action::<S>(
            chip(suite.key_id(), suite.label(), active, t),
            move |st| st.select_suite(suite),
        ));
    }

    let launch_row = row()
        .w_full()
        .gap(5.0)
        .flex_wrap()
        .child(action::<S>(chip("btn-run-eval", "run suite", false, t), |st| st.run_eval()))
        .child(action::<S>(chip("btn-escape", "run 24 escape tests", false, t), |st| {
            st.run_escape_tests();
        }));

    // Research rounds: each selects its job and starts it (LIVE).
    let mut round_row = row().w_full().gap(5.0).flex_wrap();
    for kind in [
        JobKind::Smoke,
        JobKind::Gradcheck,
        JobKind::Bench,
        JobKind::Sanity,
        JobKind::Ablate,
        JobKind::Gestation,
    ] {
        let active = s.selected_job == kind;
        round_row = round_row.child(action::<S>(
            chip(&format!("round-{}", kind.label()), kind.label(), active, t),
            move |st| {
                st.select_job(kind);
                st.start_job();
            },
        ));
    }

    // Eval checkpoint selector (sets the resume option of the suite's target job).
    let mut ckpt_row = row().w_full().gap(5.0).flex_wrap();
    let current_resume = s.job_options.get("resume-ckpt").cloned().unwrap_or_default();
    for m in s.snapshot.population.minds.iter().take(6) {
        let name = m.name.clone();
        let active = current_resume == name && s.selected_job == s.selected_suite.job();
        let owned = name.clone();
        ckpt_row = ckpt_row.child(action::<S>(
            chip(&format!("eval-ckpt-{}", lc(&name)), &m.archetype, active, t),
            move |st| st.set_eval_checkpoint(owned.clone()),
        ));
    }

    // eval-max-tasks edit.
    let tasks_field = text_input(&s.eval_tasks_edit, FONT_MONO)
        .key("opt-eval-max-tasks")
        .label("option eval-max-tasks")
        .color(t.ink)
        .w_full()
        .on_edit(|st: &mut S| &mut st.ui_mut().eval_tasks_edit)
        .on_input_key(|st: &mut S, ev: &KeyEvent, _tx: &mut Tx| {
            if ev.key == Key::Enter {
                st.ui_mut().commit_eval_tasks();
                return true;
            }
            false
        });
    let tasks_row = row()
        .w_full()
        .gap(8.0)
        .center_y()
        .child(text("eval-max-tasks").w(150.0).font(FONT_MICRO).color(t.ink_secondary))
        .child(auto_grow(tasks_field, 1, 1).grow(1.0).min_w(0.0));

    // Gate badges.
    let mut gate_row = row().w_full().gap(5.0).flex_wrap();
    for g in &ev.gates {
        gate_row = gate_row.child(
            el().key(format!("gate-{}", lc(&g.gate)))
                .px(8.0)
                .py(2.0)
                .radius(5.0)
                .fill(if g.passed { t.fill_solid } else { t.surface })
                .border(1.0, if g.passed { t.fill_solid } else { t.border })
                .child(
                    text(lc(&format!("{} {}", g.gate, if g.passed { "pass" } else { "fail" })))
                        .font(FONT_MICRO)
                        .color(if g.passed { t.ink_inverse } else { t.ink }),
                ),
        );
    }

    // Results table.
    let mut table = col().w_full().gap(3.0);
    table = table.child(
        row()
            .w_full()
            .px(8.0)
            .py(3.0)
            .justify_between()
            .child(text("suite").w(150.0).font(FONT_MICRO).color(t.ink_muted))
            .child(text("ckpt").w(120.0).font(FONT_MICRO).color(t.ink_muted))
            .child(text("score").w(70.0).font(FONT_MICRO).color(t.ink_muted))
            .child(
                text("tasks")
                    .w(48.0)
                    .align(Align::End)
                    .font(FONT_MICRO)
                    .color(t.ink_muted),
            ),
    );
    if ev.rows.is_empty() {
        table = table.child(caption("no eval results yet", t));
    }
    for (i, r) in ev.rows.iter().enumerate() {
        table = table.child(
            row()
                .key(format!("eval-row-{i}"))
                .w_full()
                .px(8.0)
                .py(5.0)
                .justify_between()
                .center_y()
                .radius(6.0)
                .fill(t.surface_alt)
                .border(1.0, t.border)
                .child(text(lc(&r.suite)).w(150.0).font(FONT_MONO).color(t.ink).truncate())
                .child(text(lc(&r.checkpoint)).w(120.0).font(FONT_MICRO).color(t.ink_secondary).truncate())
                .child(
                    row()
                        .w(70.0)
                        .gap(6.0)
                        .center_y()
                        .child(meter_bar(34.0, r.score, Some(0.5), t))
                        .child(text(lc(&format!("{:.2}", r.score))).font(FONT_MICRO).color(t.ink)),
                )
                .child(
                    text(lc(&format!("{}", r.tasks)))
                        .w(48.0)
                        .align(Align::End)
                        .font(FONT_MICRO)
                        .color(t.ink_muted),
                ),
        );
    }

    col()
        .w(inner_w)
        .gap(8.0)
        .child(caption("suite", t))
        .child(suite_row)
        .child(launch_row)
        .child(hairline(t))
        .child(caption("research rounds", t))
        .child(round_row)
        .child(hairline(t))
        .child(caption("checkpoint", t))
        .child(ckpt_row)
        .child(tasks_row)
        .child(hairline(t))
        .child(caption("gates", t))
        .child(gate_row)
        .child(table)
}

// ---------------------------------------------------------------- Panel 12: research

fn panel_research<S: UiHostState>(s: &QuiddityUiState, inner_w: f32, t: MonoTheme) -> El {
    let rs = &s.snapshot.research;

    let mut tree = col().w(260.0).gap(2.0);
    if rs.entries.is_empty() {
        tree = tree.child(caption("no research files", t));
    }
    for (i, e) in rs.entries.iter().enumerate() {
        if e.dir {
            tree = tree.child(
                row()
                    .w_full()
                    .px(6.0)
                    .py(3.0)
                    .child(text(lc(&e.path)).font(FONT_MICRO).color(t.ink_muted).truncate()),
            );
        } else {
            let path = e.path.clone();
            let selected = s.research_selected == e.path;
            tree = tree.child(action::<S>(
                row()
                    .key(format!("research-file-{i}"))
                    .role("button")
                    .label(lc(&format!("open {}", e.path)))
                    .w_full()
                    .h(22.0)
                    .px(6.0)
                    .radius(5.0)
                    .center_y()
                    .cursor(Cursor::Pointer)
                    .fill(if selected { t.surface_active } else { t.surface_alt })
                    .border(1.0, if selected { t.border_focus } else { t.border })
                    .hover(t.surface_hover)
                    .child(
                        text(lc(&e.path))
                            .font(FONT_MICRO)
                            .color(if selected { t.ink } else { t.ink_secondary })
                            .truncate(),
                    ),
                move |st| st.open_research_file(path.clone()),
            ));
        }
    }

    let content = rs
        .files
        .get(&s.research_selected)
        .cloned()
        .unwrap_or_else(|| "select a file to view its sanitized content".into());
    let viewer = col()
        .grow(1.0)
        .min_w(0.0)
        .px(12.0)
        .py(8.0)
        .radius(8.0)
        .fill(t.surface_alt)
        .border(1.0, t.border)
        .child(
            text(lc(&content))
                .font(FONT_MONO)
                .color(t.ink)
                .w_full()
                .wrap()
                .selectable(true),
        );

    let mut body = col()
        .w(inner_w)
        .gap(8.0)
        .child(
            row()
                .w_full()
                .gap(10.0)
                .child(tree)
                .child(viewer),
        );
    if !rs.note.is_empty() {
        body = body.child(caption(&rs.note, t));
    }
    body
}

// ---------------------------------------------------------------- Floating Panel Chrome

fn build_floating_panel<S: UiHostState>(
    s: &QuiddityUiState,
    panel: &FloatingPanel,
    t: MonoTheme,
) -> El {
    let kind = panel.kind;
    let is_focused = s.focused_panel == kind;

    // Header strictly contains ONLY two direct children:
    // 1. single lowercase panel title on the left
    // 2. `–` diminish button on the right
    // Zero counters, timestamps, icons, pills, eyebrow labels, or double titles!
    let title_el = text(kind.title())
        .font(FONT_PANEL)
        .color(if is_focused { t.ink } else { t.ink_secondary });

    let diminish_btn = action::<S>(
        el().key(format!("min-{}", kind.title()))
            .role("button")
            .label(format!("diminish {}", kind.title()))
            .size(22.0, 22.0)
            .radius(6.0)
            .center()
            .cursor(Cursor::Pointer)
            .hover(t.surface_hover)
            .press(t.surface_active)
            .child(text("–").font(FONT_LABEL).color(t.ink_secondary)),
        move |st| st.toggle_minimize(kind),
    );

    let header = row()
        .key(format!("drag-{}", kind.title()))
        .w_full()
        .h(PANEL_HEADER_H)
        .px(PANEL_PADDING)
        .justify_between()
        .center_y()
        .border_sides([0.0, 0.0, 1.0, 0.0], t.border)
        .cursor(if panel.drag_origin.is_some() {
            Cursor::Grabbing
        } else {
            Cursor::Grab
        })
        .on_drag(move |state: &mut S, drag: &mut Drag, _tx: &mut Tx| {
            let ui = state.ui_mut();
            match drag.phase {
                Phase::Down => {
                    if drag.clicks >= 2 {
                        // Double-click on the header: maximize / restore.
                        ui.toggle_maximize(kind);
                        return;
                    }
                    ui.focus_panel(kind);
                    let p = ui.panel_mut(kind);
                    p.restore_rect = None;
                    p.drag_origin = Some((p.x, p.y));
                }
                Phase::Move => {
                    let Some((ox, oy)) = ui.panel(kind).drag_origin else {
                        return;
                    };
                    if drag.cancelled() {
                        let p = ui.panel_mut(kind);
                        p.x = ox;
                        p.y = oy;
                    } else {
                        let (cx, cy) = ui.clamp_panel_position(ox + drag.dx, oy + drag.dy);
                        let p = ui.panel_mut(kind);
                        p.x = cx;
                        p.y = cy;
                    }
                }
                Phase::Up => {
                    let p = ui.panel_mut(kind);
                    if drag.cancelled()
                        && let Some((ox, oy)) = p.drag_origin
                    {
                        p.x = ox;
                        p.y = oy;
                    }
                    p.drag_origin = None;
                }
            }
        })
        .child(title_el)
        .child(diminish_btn);

    // Explicitly bind scrollable cross-axis width to `panel.w - PANEL_PADDING * 2.0`
    // so wrapped chip rows never clip inside Rune's unbounded scroll cross-axis.
    let inner_w = (panel.w - PANEL_PADDING * 2.0).max(120.0);
    let inner = match kind {
        PanelKind::Arena => panel_arena::<S>(s, inner_w, t),
        PanelKind::Choice => panel_choice::<S>(s, inner_w, t),
        PanelKind::Population => panel_population::<S>(s, inner_w, t),
        PanelKind::Mind => panel_mind(&s.snapshot.mind, inner_w, t),
        PanelKind::League => panel_league::<S>(s, inner_w, t),
        PanelKind::System => panel_system::<S>(&s.snapshot.system, inner_w, t),
        PanelKind::Sandbox => panel_sandbox::<S>(s, inner_w, t),
        PanelKind::Events => panel_events::<S>(s, inner_w, t),
        PanelKind::View => panel_view::<S>(s, inner_w, t),
        PanelKind::Train => panel_train::<S>(s, inner_w, t),
        PanelKind::Eval => panel_eval::<S>(s, inner_w, t),
        PanelKind::Research => panel_research::<S>(s, inner_w, t),
    };

    let scrollable_body = col()
        .key(format!("scroll-{}", kind.title()))
        .w_full()
        .grow(1.0)
        .px(PANEL_PADDING)
        .py(12.0)
        .scroll(ScrollSpec::default())
        .child(inner.w(inner_w));

    // Bottom-right resize grip (inside the body area, never in the header).
    let grip = el()
        .key(format!("resize-{}", kind.title()))
        .role("button")
        .label(format!("resize {}", kind.title()))
        .absolute(panel.w - 24.0, panel.h - 24.0)
        .size(22.0, 22.0)
        .cursor(Cursor::ResizeNwse)
        .child(
            canvas(
                Shape::new()
                    .line([20.0, 11.0], [11.0, 20.0], 1.0, rune::LineCap::Round, t.ink_muted)
                    .line([20.0, 16.0], [16.0, 20.0], 1.0, rune::LineCap::Round, t.ink_muted)
                    .view_box(22.0, 22.0),
            )
            .w_full()
            .h_full(),
        )
        .on_drag(move |state: &mut S, drag: &mut Drag, _tx: &mut Tx| {
            let ui = state.ui_mut();
            match drag.phase {
                Phase::Down => {
                    ui.focus_panel(kind);
                    let p = ui.panel_mut(kind);
                    p.restore_rect = None;
                    p.resize_origin = Some((p.w, p.h));
                }
                Phase::Move => {
                    let Some((ow, oh)) = ui.panel(kind).resize_origin else {
                        return;
                    };
                    let (w, h) = ui.clamp_panel_size(kind, ow + drag.dx, oh + drag.dy);
                    let p = ui.panel_mut(kind);
                    p.w = w;
                    p.h = h;
                }
                Phase::Up => {
                    let p = ui.panel_mut(kind);
                    if drag.cancelled()
                        && let Some((ow, oh)) = p.resize_origin
                    {
                        p.w = ow;
                        p.h = oh;
                    }
                    p.resize_origin = None;
                }
            }
        });

    col()
        .key(kind.key_id())
        .absolute(panel.x, panel.y)
        .size(panel.w, panel.h)
        .radius(PANEL_RADIUS)
        .continuous_corners()
        .backdrop_blur(20.0)
        .fill(t.surface)
        .border(1.0, if is_focused { t.border_focus } else { t.border })
        .shadow(10.0, 28.0, t.shadow)
        .on_background_press(move |state: &mut S| state.ui_mut().focus_panel(kind))
        .child(header)
        .child(scrollable_body)
        .child(grip)
}

// ---------------------------------------------------------------- Trace canvas viewport

/// Draws the 2D monochrome generation trace (tok/s, k, entropy) with `rune::Shape`.
/// Zero-chroma in both themes; `monochrome_3d = false` swaps to a high-contrast gray ramp.
fn trace_canvas(s: &QuiddityUiState, t: MonoTheme) -> El {
    let scene = &s.snapshot.arena.scene;
    let v = scene.view;
    let invert = !s.monochrome_3d;
    let line_main = if invert { t.grid_mid } else { t.ink };
    let line_k = if invert { t.ink_secondary } else { t.ink_secondary };
    let line_h = if invert { t.ink_muted } else { t.ink_muted };
    let grid = if invert { t.grid_mid } else { t.grid_faint };

    let wy = |y: f32| v.h - (y - v.y0);
    let wx = |x: f32| x - v.x0;

    let mut shape = Shape::new();
    for gy in [0.25_f32, 0.5, 0.75] {
        shape = shape.line([0.0, wy(gy)], [v.w, wy(gy)], 1.0, rune::LineCap::Butt, grid);
    }
    let step = 10.0_f32;
    let mut gx = (v.x0 / step).floor() * step;
    while gx < v.x0 + v.w {
        shape = shape.line([wx(gx), 0.0], [wx(gx), v.h], 1.0, rune::LineCap::Butt, grid);
        gx += step;
    }

    if scene.samples.len() >= 2 {
        let tok_pts: Vec<[f32; 2]> = scene
            .samples
            .iter()
            .map(|smp| [wx(smp.t), wy((smp.tok_s / 60.0).clamp(0.0, 1.0))])
            .collect();
        let mut area = tok_pts.clone();
        area.push([wx(scene.samples.last().unwrap().t), v.h]);
        area.push([wx(scene.samples[0].t), v.h]);
        shape = shape.fill(area, grid).stroke(tok_pts, 1.5, line_main);
        let k_pts: Vec<[f32; 2]> = scene
            .samples
            .iter()
            .map(|smp| [wx(smp.t), wy((smp.k / 12.0).clamp(0.0, 1.0))])
            .collect();
        shape = shape.stroke(k_pts, 1.2, line_k);
        let h_pts: Vec<[f32; 2]> = scene
            .samples
            .iter()
            .map(|smp| [wx(smp.t), wy(smp.entropy.clamp(0.0, 1.0))])
            .collect();
        shape = shape.stroke(h_pts, 1.0, line_h);
    }

    for (i, lane) in scene.lanes.iter().enumerate() {
        let col = if i == s.follow_car { t.fill_solid } else { t.ink_muted };
        let x = wx(lane.pos[0]);
        let y = wy(lane.pos[1]);
        shape = shape.rounded_rect([x - 3.0, y - 3.0, 6.0, 6.0], 3.0, col);
    }

    if scene.show_toi_arc && scene.toi_arc_points.len() >= 2 {
        let pts: Vec<[f32; 2]> = scene
            .toi_arc_points
            .iter()
            .map(|p| [wx(p[0]), wy(p[1])])
            .collect();
        shape = shape.stroke(pts, 1.2, t.grid_mid);
    }
    if scene.show_attention_rays {
        for ray in &scene.attention_rays {
            let col = if ray.weight > 0.5 { t.ink_secondary } else { t.ink_muted };
            shape = shape.line(
                [wx(ray.origin[0]), wy(ray.origin[1])],
                [wx(ray.target[0]), wy(ray.target[1])],
                1.0,
                rune::LineCap::Butt,
                col,
            );
        }
    }
    if scene.show_fov_cone
        && let Some(w) = &scene.fov_wedge
    {
        let a = w.half_angle_deg.to_radians();
        for sign in [-1.0_f32, 1.0] {
            let dir = [
                w.dir[0] * a.cos() - sign * w.dir[1] * a.sin(),
                sign * w.dir[0] * a.sin() + w.dir[1] * a.cos(),
            ];
            shape = shape.line(
                [wx(w.origin[0]), wy(w.origin[1])],
                [wx(w.origin[0] + dir[0] * w.range), wy(w.origin[1] + dir[1] * w.range)],
                1.0,
                rune::LineCap::Butt,
                t.grid_mid,
            );
        }
    }

    canvas(shape.view_box(v.w.max(1.0), v.h.max(0.01)))
        .w_full()
        .h_full()
        .a11y_hidden()
}

// ---------------------------------------------------------------- Top-Level Pure View

/// Generic top-level pure monochrome view for both desktop hosts and headless tests.
pub fn view_for_state<S: UiHostState>(host: &S) -> El {
    let center = host.center_content();
    let s = host.ui();
    let t = MonoTheme::for_appearance(s.dark);

    // Workspace index chips (`1`, `2`, ...)
    let mut ws_strip = row().gap(4.0).center_y();
    for (idx, num) in s.workspaces.iter().enumerate() {
        let active = idx == s.active_workspace;
        ws_strip = ws_strip.child(action::<S>(
            el().key(format!("ws-{idx}"))
                .role("button")
                .label(format!("workspace {num}"))
                .size(24.0, 24.0)
                .radius(6.0)
                .continuous_corners()
                .center()
                .cursor(Cursor::Pointer)
                .fill(if active { t.fill_solid } else { t.surface_alt })
                .border(1.0, if active { t.fill_solid } else { t.border })
                .child(
                    text(format!("{num}"))
                        .font(FONT_MICRO)
                        .color(if active { t.ink_inverse } else { t.ink_secondary }),
                ),
            move |st| st.switch_workspace(idx),
        ));
    }

    // Right compact lowercase toggle chips + window minimize / close controls
    let mut controls = row().gap(6.0).center_y();
    controls = controls.child(action::<S>(
        chip(
            "btn-train",
            if s.training_active { "training on" } else { "training off" },
            s.training_active,
            t,
        ),
        |st| st.toggle_training(),
    ));
    if s.snapshot.sandbox.live {
        let paused = s.snapshot.sandbox.paused;
        controls = controls.child(action::<S>(
            chip("btn-sim", if paused { "sim paused" } else { "sim live" }, !paused, t),
            |st| st.toggle_sim_paused(),
        ));
    }
    controls = controls.child(action::<S>(
        chip("btn-dusk", "dusk", s.dusk_active, t),
        |st| st.trigger_dusk(),
    ));
    controls = controls.child(action::<S>(
        chip(
            "btn-motor",
            s.motor_profile.label(),
            s.motor_profile == MotorProfileMode::Elite,
            t,
        ),
        |st| st.toggle_motor_profile(),
    ));
    controls = controls.child(action::<S>(
        chip(
            "btn-3d-mode",
            if s.monochrome_3d {
                "trace mono"
            } else {
                "trace invert"
            },
            s.monochrome_3d,
            t,
        ),
        |st| st.toggle_monochrome_3d(),
    ));
    controls = controls.child(action::<S>(
        chip("btn-theme", if s.dark { "dark" } else { "light" }, false, t),
        |st| st.toggle_dark(),
    ));

    let win_min_btn = el()
        .key("win-minimize")
        .role("button")
        .label("minimize window")
        .size(24.0, 24.0)
        .radius(6.0)
        .continuous_corners()
        .center()
        .fill(t.surface_alt)
        .border(1.0, t.border)
        .hover(t.surface_hover)
        .press(t.surface_active)
        .cursor(Cursor::Pointer)
        .on_press_tx(|_s: &mut S, tx: &mut Tx| tx.minimize())
        .child(text("–").font(FONT_LABEL).color(t.ink));

    let win_close_btn = el()
        .key("win-close")
        .role("button")
        .label("close window")
        .size(24.0, 24.0)
        .radius(6.0)
        .continuous_corners()
        .center()
        .fill(t.surface_alt)
        .border(1.0, t.border)
        .hover(t.surface_hover)
        .press(t.surface_active)
        .cursor(Cursor::Pointer)
        .on_press_tx(|_s: &mut S, tx: &mut Tx| tx.close_window())
        .child(text("×").font(FONT_LABEL).color(t.ink));

    controls = controls.child(win_min_btn).child(win_close_btn);

    // `dock-bar` of minimized panels lives in the top bar (next to the workspace strip) so it
    // never covers the bottom of a floating panel; it renders ONLY when >= 1 panel on the
    // active workspace is minimized.
    let minimized_here: Vec<PanelKind> = s
        .panels
        .iter()
        .filter(|p| p.workspace == s.active_workspace && p.minimized)
        .map(|p| p.kind)
        .collect();
    let mut left = row()
        .gap(12.0)
        .center_y()
        .child(text("quiddity").font(FONT_PANEL).color(t.ink))
        .child(ws_strip);
    if !minimized_here.is_empty() {
        let mut dock = row().key("dock-bar").gap(6.0).center_y();
        for kind in minimized_here {
            dock = dock.child(action::<S>(
                el().key(format!("dock-{}", kind.title()))
                    .role("button")
                    .label(format!("restore {}", kind.title()))
                    .h(24.0)
                    .px(10.0)
                    .gap(5.0)
                    .radius(6.0)
                    .continuous_corners()
                    .center()
                    .fill(t.surface_alt)
                    .border(1.0, t.border_focus)
                    .hover(t.surface_hover)
                    .press(t.surface_active)
                    .cursor(Cursor::Pointer)
                    .child(text("+").font(FONT_MICRO).color(t.ink_secondary))
                    .child(text(kind.title()).font(FONT_LABEL).color(t.ink)),
                move |st| st.toggle_minimize(kind),
            ));
        }
        left = left.child(el().size(1.0, 18.0).fill(t.border)).child(dock);
    }

    let top_bar = row()
        .key("top-bar")
        .w_full()
        .h(TOP_BAR_H)
        .px(16.0)
        .justify_between()
        .center_y()
        .backdrop_blur(20.0)
        .fill(t.surface)
        .border_sides([0.0, 0.0, 1.0, 0.0], t.border)
        .window_drag()
        .child(left)
        .child(controls);

    // Full-bleed live 2D trace viewport rendered behind floating frosted panels.
    // Drag = pan (orbit rig), wheel = zoom (every view preset). Gestures are thrive's.
    let viewport = el()
        .key("viewport-3d")
        .pin(Some(0.0), Some(0.0), Some(0.0), Some(0.0))
        .cursor(if s.orbit_drag_origin.is_some() {
            Cursor::Grabbing
        } else {
            Cursor::Default
        })
        .on_drag(|state: &mut S, drag: &mut Drag, _tx: &mut Tx| {
            let ui = state.ui_mut();
            match drag.phase {
                Phase::Down => ui.begin_orbit_drag(),
                Phase::Move => {
                    if !drag.cancelled() {
                        ui.update_orbit_drag(drag.dx, drag.dy);
                    }
                }
                Phase::Up => {
                    if drag.cancelled() {
                        ui.cancel_active_drag();
                    }
                    ui.end_orbit_drag();
                }
            }
        })
        .on_wheel(|state: &mut S, w: WheelEvent, _tx: &mut Tx| {
            if w.dy == 0.0 {
                return false;
            }
            state.ui_mut().zoom_camera(-w.dy);
            true
        })
        .child(trace_canvas(s, t));

    let mut stage = el()
        .key("workspace-stage")
        .w_full()
        .h_full()
        .fill(t.bg)
        .on_layout(|state: &mut S, [_, _, w, h]| {
            state.ui_mut().handle_viewport_resize(w, h);
        })
        .child(viewport);

    // Host-provided center content (the harness chat column on workspace 1).
    if let Some(center) = center {
        stage = stage.child(center);
    }

    stage = stage.child(top_bar);

    // Visible floating panels on the active workspace ordered by ascending z_order.
    let mut visible_indices: Vec<usize> = s
        .panels
        .iter()
        .enumerate()
        .filter(|(_, p)| p.workspace == s.active_workspace && !p.minimized)
        .map(|(i, _)| i)
        .collect();
    visible_indices.sort_by_key(|&i| s.panels[i].z_order);

    for idx in visible_indices {
        stage = stage.child(build_floating_panel::<S>(s, &s.panels[idx], t));
    }

    col().w_full().h_full().fill(t.bg).child(stage)
}

/// Pure top-level view function (`view_for(&QuiddityUiState) -> El`).
pub fn view_for(state: &QuiddityUiState) -> El {
    view_for_state::<QuiddityUiState>(state)
}
