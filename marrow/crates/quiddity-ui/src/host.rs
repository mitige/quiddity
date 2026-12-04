#![forbid(unsafe_code)]

//! Live desktop host runner (`run_desktop_ui`) wiring `BoundedLatestSlot<UiSnapshot>` and
//! `UiIntentQueue` into `rune::App`, plus PNG snapshot export utilities.
//!
//! Poll/coalesce/debounce/capture plumbing is a verbatim port of `thrive-ui` host.rs
//! (frozen `104e92e`). The decoupled `HeadlessRenderer` (thrive-render 3D) is dropped:
//! the viewport is a live 2D `rune::Shape` trace canvas, and PNG capture uses a small
//! GPU-free software rasterizer of the same trace scene.

use crate::state::{QuiddityUiState, UiLayout};
use crate::telemetry::{BoundedLatestSlot, TraceScene, UiIntent, UiIntentQueue, UiSnapshot};
use crate::tokens::{MIN_H, MIN_W, MonoTheme, TOP_BAR_H, VIEWPORT_H, VIEWPORT_W};
use crate::view::{UiHostState, view_for_state};
use anyhow::{Context, Result};
use parking_lot::Mutex;
use rune::{App, AppSpec, Cx, El, KeyEvent, Titlebar, Tx};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

struct PendingLaunch {
    telemetry: Arc<BoundedLatestSlot<UiSnapshot>>,
    intents: Arc<UiIntentQueue>,
    enable_renderer: bool,
    layout_path: Option<PathBuf>,
}

/// Debounce between the last layout change and the write to disk.
const LAYOUT_SAVE_DEBOUNCE: Duration = Duration::from_millis(800);

/// `$QUIDDITY_UI_LAYOUT`, else `$XDG_CONFIG_HOME/quiddity/ui_layout.json`,
/// else `~/.config/quiddity/ui_layout.json`.
pub fn default_layout_path() -> Option<PathBuf> {
    if let Some(p) = std::env::var_os("QUIDDITY_UI_LAYOUT").filter(|v| !v.is_empty()) {
        return Some(PathBuf::from(p));
    }
    let base = std::env::var_os("XDG_CONFIG_HOME")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".config")))?;
    Some(base.join("quiddity").join("ui_layout.json"))
}

/// Reads a persisted layout; `None` when absent or unreadable (never fatal).
pub fn load_layout(path: &Path) -> Option<UiLayout> {
    let raw = std::fs::read(path).ok()?;
    match serde_json::from_slice::<UiLayout>(&raw) {
        Ok(layout) => Some(layout),
        Err(err) => {
            eprintln!("quiddity-ui: ignoring unreadable layout {} ({err})", path.display());
            None
        }
    }
}

/// Atomic write (temp file + rename) so a crash never leaves a torn layout.
pub fn save_layout(path: &Path, layout: &UiLayout) -> Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("failed to create directory {}", parent.display()))?;
    }
    let tmp = path.with_extension("json.tmp");
    let json = serde_json::to_vec_pretty(layout).context("failed to encode layout")?;
    std::fs::write(&tmp, json).with_context(|| format!("failed to write {}", tmp.display()))?;
    std::fs::rename(&tmp, path)
        .with_context(|| format!("failed to move layout into {}", path.display()))?;
    Ok(())
}

/// Keeps only the last of each run of consecutive slider intents of the same kind
/// (a drag emits one per frame; the host only needs the final value).
pub fn coalesce_intents(intents: Vec<UiIntent>) -> Vec<UiIntent> {
    let mut out: Vec<UiIntent> = Vec::with_capacity(intents.len());
    for intent in intents {
        let same_run = matches!(
            (out.last(), &intent),
            (Some(UiIntent::SetPlaybackSpeed(_)), UiIntent::SetPlaybackSpeed(_))
                | (Some(UiIntent::SetGravity(_)), UiIntent::SetGravity(_))
        );
        if same_run {
            out.pop();
        }
        out.push(intent);
    }
    out
}

static PENDING_LAUNCH: Mutex<Option<PendingLaunch>> = Mutex::new(None);

fn init_desktop_shell() -> DesktopShell {
    if let Some(cfg) = PENDING_LAUNCH.lock().take() {
        let mut shell = DesktopShell::new(cfg.telemetry, cfg.intents, cfg.enable_renderer);
        if let Some(path) = cfg.layout_path {
            shell.enable_layout_persistence(path);
        }
        shell
    } else {
        DesktopShell::new(
            Arc::new(BoundedLatestSlot::with_initial(UiSnapshot::idle())),
            Arc::new(UiIntentQueue::default()),
            false,
        )
    }
}

/// Live desktop shell owning presentation state, telemetry slot, and intent queue.
pub struct DesktopShell {
    pub ui: QuiddityUiState,
    telemetry: Arc<BoundedLatestSlot<UiSnapshot>>,
    intents: Arc<UiIntentQueue>,
    last_telemetry_seq: u64,
    capture_enabled: bool,
    render_dirty: bool,
    layout_path: Option<PathBuf>,
    saved_layout: Option<UiLayout>,
    layout_changed_at: Option<Instant>,
    capture_dir: PathBuf,
}

impl UiHostState for DesktopShell {
    fn ui(&self) -> &QuiddityUiState {
        &self.ui
    }
    fn ui_mut(&mut self) -> &mut QuiddityUiState {
        &mut self.ui
    }
}

impl DesktopShell {
    pub fn new(
        telemetry: Arc<BoundedLatestSlot<UiSnapshot>>,
        intents: Arc<UiIntentQueue>,
        enable_renderer: bool,
    ) -> Self {
        let (last_telemetry_seq, initial_snap) = telemetry
            .latest()
            .map(|(seq, arc)| (seq, (*arc).clone()))
            .unwrap_or_else(|| (0, UiSnapshot::idle()));
        let ui = QuiddityUiState::from_snapshot(initial_snap);
        Self {
            ui,
            telemetry,
            intents,
            last_telemetry_seq,
            capture_enabled: enable_renderer,
            render_dirty: false,
            layout_path: None,
            saved_layout: None,
            layout_changed_at: None,
            capture_dir: PathBuf::from("results/ui_snapshots"),
        }
    }

    /// Loads the persisted layout from `path` (if any) and saves later changes there.
    pub fn enable_layout_persistence(&mut self, path: PathBuf) {
        if let Some(layout) = load_layout(&path) {
            self.ui.apply_layout(&layout);
            self.render_dirty = true;
        }
        self.saved_layout = Some(self.ui.layout());
        self.layout_path = Some(path);
    }

    /// Directory receiving `capture-*.png` files.
    pub fn set_capture_dir(&mut self, dir: PathBuf) {
        self.capture_dir = dir;
    }

    fn gesture_active(&self) -> bool {
        self.ui.orbit_drag_origin.is_some()
            || self
                .ui
                .panels
                .iter()
                .any(|p| p.drag_origin.is_some() || p.resize_origin.is_some())
    }

    /// Writes the layout now if it differs from the last saved one.
    pub fn flush_layout(&mut self) {
        let Some(path) = self.layout_path.clone() else {
            return;
        };
        let layout = self.ui.layout();
        if self.saved_layout.as_ref() == Some(&layout) {
            return;
        }
        match save_layout(&path, &layout) {
            Ok(()) => self.saved_layout = Some(layout),
            Err(err) => eprintln!("quiddity-ui: layout not saved ({err:#})"),
        }
        self.layout_changed_at = None;
    }

    fn tick_layout_persistence(&mut self) {
        if self.layout_path.is_none() {
            return;
        }
        if std::mem::take(&mut self.ui.layout_reset_requested) {
            self.flush_layout();
            return;
        }
        if self.gesture_active() {
            return;
        }
        let differs = self.saved_layout.as_ref() != Some(&self.ui.layout());
        if !differs {
            self.layout_changed_at = None;
            return;
        }
        let since = *self.layout_changed_at.get_or_insert_with(Instant::now);
        if since.elapsed() >= LAYOUT_SAVE_DEBOUNCE {
            self.flush_layout();
        }
    }

    /// Saves the current trace scene as `capture-<unix ms>.png`; reports in `status_note`.
    fn capture_viewport(&mut self) {
        if !self.capture_enabled {
            self.ui.status_note = "capture unavailable: no trace renderer on this host".into();
            return;
        }
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_millis())
            .unwrap_or(0);
        let path = self.capture_dir.join(format!("capture-{stamp}.png"));
        let (w, h) = (
            (self.ui.viewport_w.round() as u32).clamp(320, 1280),
            (self.ui.viewport_h.round() as u32).clamp(200, 760),
        );
        let rgba = render_trace_rgba(&self.ui.snapshot.arena.scene, w, h, self.ui.dark, self.ui.monochrome_3d);
        let result = write_png(&path, w, h, &rgba);
        self.ui.status_note = match result {
            Ok(()) => format!("saved {}", path.display()),
            Err(err) => format!("capture failed: {err:#}"),
        };
        self.render_dirty = true;
    }

    /// Synchronizes the latest snapshot and flushes intents (thrive's verbatim poll heart).
    pub fn poll_step(&mut self) -> bool {
        let mut changed = false;

        if let Some(newer) = self.telemetry.take_if_newer(&mut self.last_telemetry_seq) {
            self.ui.apply_snapshot((*newer).clone());
            self.render_dirty = true;
            changed = true;
        }

        let drained = self.ui.drain_intents();
        if !drained.is_empty() {
            let (local, forward): (Vec<_>, Vec<_>) =
                drained.into_iter().partition(UiIntent::is_shell_local);
            for intent in local {
                if intent == UiIntent::CaptureViewport {
                    self.capture_viewport();
                }
                // SetJobOption / OpenResearchFile are already applied by the state mutators.
            }
            let forward = coalesce_intents(forward);
            if !forward.is_empty() {
                let n = forward.len() as u64;
                let dropped = self.intents.push_batch(forward) as u64;
                // Dropped intents will never be applied: keep the counters comparable.
                self.ui.intents_forwarded = (self.ui.intents_forwarded + n).saturating_sub(dropped);
            }
            self.render_dirty = true;
            changed = true;
        }

        if std::mem::take(&mut self.ui.scene_dirty) {
            self.render_dirty = true;
            changed = true;
        }

        self.tick_layout_persistence();

        changed
    }
}

fn render_shell(shell: &DesktopShell, _cx: &mut Cx<DesktopShell>) -> El {
    view_for_state::<DesktopShell>(shell)
}

fn poll_shell(shell: &mut DesktopShell, _now: f64, tx: &mut Tx) -> bool {
    if shell.ui.quit_requested {
        shell.flush_layout();
        tx.close_window();
        return false;
    }
    let changed = shell.poll_step();
    tx.wake_after(Duration::from_millis(33));
    changed
}

fn on_key_shell(shell: &mut DesktopShell, ev: &KeyEvent, _tx: &mut Tx) -> bool {
    let handled = shell.ui.handle_key_event(ev);
    if handled {
        shell.render_dirty = true;
    }
    handled
}

/// Constructs the configured Rune `App<DesktopShell>` with the named scenes registered.
/// Layout persistence stays off here (tests); `run_desktop_ui` turns it on.
pub fn build_desktop_app(
    telemetry: Arc<BoundedLatestSlot<UiSnapshot>>,
    intents: Arc<UiIntentQueue>,
    enable_renderer: bool,
) -> App<DesktopShell> {
    *PENDING_LAUNCH.lock() = Some(PendingLaunch {
        telemetry,
        intents,
        enable_renderer,
        layout_path: None,
    });
    let spec = AppSpec {
        min_size: Some((MIN_W, MIN_H)),
        poll: Some(poll_shell),
        on_key: Some(on_key_shell),
        scenes: &[
            ("dark", |s: &mut DesktopShell| s.ui = QuiddityUiState::named_scene("dark")),
            ("light", |s: &mut DesktopShell| s.ui = QuiddityUiState::named_scene("light")),
            ("empty", |s: &mut DesktopShell| s.ui = QuiddityUiState::named_scene("empty")),
            ("idle", |s: &mut DesktopShell| s.ui = QuiddityUiState::named_scene("idle")),
            ("turn", |s: &mut DesktopShell| s.ui = QuiddityUiState::named_scene("turn")),
            ("training", |s: &mut DesktopShell| s.ui = QuiddityUiState::named_scene("training")),
            ("verify", |s: &mut DesktopShell| s.ui = QuiddityUiState::named_scene("verify")),
            ("veto", |s: &mut DesktopShell| s.ui = QuiddityUiState::named_scene("veto")),
            ("rsi", |s: &mut DesktopShell| s.ui = QuiddityUiState::named_scene("rsi")),
            ("dusk", |s: &mut DesktopShell| s.ui = QuiddityUiState::named_scene("dusk")),
            ("workspace", |s: &mut DesktopShell| s.ui = QuiddityUiState::named_scene("workspace")),
            ("minimized", |s: &mut DesktopShell| s.ui = QuiddityUiState::named_scene("minimized")),
        ],
        ..AppSpec::new(
            "quiddity",
            (VIEWPORT_W, VIEWPORT_H),
            init_desktop_shell,
            render_shell,
        )
    };
    App::new(spec).titlebar(Titlebar::new(TOP_BAR_H).controls(false))
}

/// Launches the live monochrome desktop window wired to `telemetry` and `intents`.
pub fn run_desktop_ui(
    telemetry: Arc<BoundedLatestSlot<UiSnapshot>>,
    intents: Arc<UiIntentQueue>,
) -> Result<()> {
    let app = build_desktop_app(telemetry, intents, true);
    if let Some(cfg) = PENDING_LAUNCH.lock().as_mut() {
        cfg.layout_path = default_layout_path();
    }
    app.run();
    Ok(())
}

/// Encodes an RGBA8 image buffer to a lossless PNG file on disk.
pub fn write_png(path: &Path, width: u32, height: u32, rgba: &[u8]) -> Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("failed to create directory {}", parent.display()))?;
    }
    let file = std::fs::File::create(path)
        .with_context(|| format!("failed to create png {}", path.display()))?;
    let mut encoder = png::Encoder::new(std::io::BufWriter::new(file), width, height);
    encoder.set_color(png::ColorType::Rgba);
    encoder.set_depth(png::BitDepth::Eight);
    let mut writer = encoder
        .write_header()
        .context("failed to write png header")?;
    writer
        .write_image_data(rgba)
        .context("failed to write png pixel data")?;
    Ok(())
}

// ---------------------------------------------------------------- Software trace rasterizer

fn to_rgba(c: rune::Color) -> [u8; 4] {
    [
        (c.r.clamp(0.0, 1.0) * 255.0).round() as u8,
        (c.g.clamp(0.0, 1.0) * 255.0).round() as u8,
        (c.b.clamp(0.0, 1.0) * 255.0).round() as u8,
        (c.a.clamp(0.0, 1.0) * 255.0).round() as u8,
    ]
}

/// GPU-free software rasterization of the 2D trace scene (PNG capture + pixel tests).
/// Mirrors `view::trace_canvas` geometry; strictly zero-chroma output.
pub fn render_trace_rgba(scene: &TraceScene, w: u32, h: u32, dark: bool, mono: bool) -> Vec<u8> {
    let t = MonoTheme::for_appearance(dark);
    let bg = to_rgba(t.bg);
    let mut buf = vec![0u8; (w as usize) * (h as usize) * 4];
    for px in buf.chunks_exact_mut(4) {
        px.copy_from_slice(&bg);
    }
    let v = scene.view;
    let (vw, vh) = (v.w.max(1e-3), v.h.max(1e-3));
    let sx = |x: f32| ((x - v.x0) / vw * w as f32).round() as i64;
    let sy = |y: f32| ((1.0 - (y - v.y0) / vh) * h as f32).round() as i64;

    let put = |buf: &mut Vec<u8>, x: i64, y: i64, c: [u8; 4]| {
        if x < 0 || y < 0 || x >= w as i64 || y >= h as i64 {
            return;
        }
        let i = (y as usize * w as usize + x as usize) * 4;
        let a = c[3] as f32 / 255.0;
        for k in 0..3 {
            buf[i + k] = (c[k] as f32 * a + buf[i + k] as f32 * (1.0 - a)).round() as u8;
        }
        buf[i + 3] = 255;
    };
    let line = |buf: &mut Vec<u8>, x0: i64, y0: i64, x1: i64, y1: i64, c: [u8; 4]| {
        let (dx, dy) = ((x1 - x0).abs(), -(y1 - y0).abs());
        let (sx_step, sy_step) = (if x0 < x1 { 1 } else { -1 }, if y0 < y1 { 1 } else { -1 });
        let (mut x, mut y, mut err) = (x0, y0, dx + dy);
        loop {
            put(buf, x, y, c);
            if x == x1 && y == y1 {
                break;
            }
            let e2 = 2 * err;
            if e2 >= dy {
                err += dy;
                x += sx_step;
            }
            if e2 <= dx {
                err += dx;
                y += sy_step;
            }
        }
    };

    let grid = to_rgba(if mono { t.grid_faint } else { t.grid_mid });
    for gy in [0.25_f32, 0.5, 0.75] {
        line(&mut buf, 0, sy(gy), w as i64 - 1, sy(gy), grid);
    }
    let step = 10.0_f32;
    let mut gx = (v.x0 / step).floor() * step;
    while gx < v.x0 + v.w {
        line(&mut buf, sx(gx), 0, sx(gx), h as i64 - 1, grid);
        gx += step;
    }

    let ink = to_rgba(if mono { t.ink } else { t.grid_mid });
    let ink2 = to_rgba(t.ink_secondary);
    let ink3 = to_rgba(t.ink_muted);
    if scene.samples.len() >= 2 {
        let pts: Vec<(i64, i64)> = scene
            .samples
            .iter()
            .map(|s| (sx(s.t), sy((s.tok_s / 60.0).clamp(0.0, 1.0))))
            .collect();
        // Area fill under the tok/s curve.
        let faint = to_rgba(t.grid_faint);
        for (x, y) in &pts {
            for yy in *y..h as i64 {
                put(&mut buf, *x, yy, faint);
            }
        }
        for w2 in pts.windows(2) {
            line(&mut buf, w2[0].0, w2[0].1, w2[1].0, w2[1].1, ink);
        }
        let kpts: Vec<(i64, i64)> = scene
            .samples
            .iter()
            .map(|s| (sx(s.t), sy((s.k / 12.0).clamp(0.0, 1.0))))
            .collect();
        for w2 in kpts.windows(2) {
            line(&mut buf, w2[0].0, w2[0].1, w2[1].0, w2[1].1, ink2);
        }
        let hpts: Vec<(i64, i64)> = scene
            .samples
            .iter()
            .map(|s| (sx(s.t), sy(s.entropy.clamp(0.0, 1.0))))
            .collect();
        for w2 in hpts.windows(2) {
            line(&mut buf, w2[0].0, w2[0].1, w2[1].0, w2[1].1, ink3);
        }
    }

    let solid = to_rgba(t.fill_solid);
    for lane in &scene.lanes {
        let (x, y) = (sx(lane.pos[0]), sy(lane.pos[1]));
        for dy in -3..=3 {
            for dx in -3..=3 {
                put(&mut buf, x + dx, y + dy, if mono { solid } else { ink3 });
            }
        }
    }
    if scene.show_toi_arc {
        let pts: Vec<(i64, i64)> = scene.toi_arc_points.iter().map(|p| (sx(p[0]), sy(p[1]))).collect();
        let mid = to_rgba(t.grid_mid);
        for w2 in pts.windows(2) {
            line(&mut buf, w2[0].0, w2[0].1, w2[1].0, w2[1].1, mid);
        }
    }
    if scene.show_attention_rays {
        for ray in &scene.attention_rays {
            let c = if ray.weight > 0.5 { ink2 } else { ink3 };
            line(&mut buf, sx(ray.origin[0]), sy(ray.origin[1]), sx(ray.target[0]), sy(ray.target[1]), c);
        }
    }
    buf
}
