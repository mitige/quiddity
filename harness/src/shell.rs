//! The unified desktop shell: embeds `QuiddityUiState` (thrive-identical chrome) + the
//! existing chat `AppState`, folds engine/job/NVML/body inputs into a `UiSnapshot` published
//! into the `BoundedLatestSlot`, and routes `UiIntent`s to the engine / job runner. The chat
//! column lives in workspace 1's open center (thrive's stadium slot). Zero marrow changes.

use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use marrow_body::{DriveFeedback, DrivesState, Stage};
use quiddity_ui::adapter::{AdapterEvent, PlainCheckpoint, UiAdapter, suite_opts};
use quiddity_ui::host::{default_layout_path, load_layout, render_trace_rgba, save_layout, write_png};
use quiddity_ui::state::{QuiddityUiState, UiLayout};
use quiddity_ui::telemetry::{
    BoundedLatestSlot, ControlPolicy, GenerationMode as UiMode, JobKind, MotorProfileMode,
    PlantedTrap, Suite, UiIntent, UiIntentQueue, UiSnapshot,
};
use quiddity_ui::tokens::MonoTheme;
use quiddity_ui::view::UiHostState;
use rune::{El, Tx};

use crate::engine::jobs::JobRunner;
use crate::moe::ExpertPolicy;
use crate::state::{AppState, CodeVerifyStatus, EngineEvent, GenerationMode};
use crate::theme::Palette;
use crate::views::ChatHost;
use crate::views::chat::chat_center;

pub struct HarnessShell {
    pub ui: QuiddityUiState,
    pub app: AppState,
    pub adapter: UiAdapter,
    pub jobs: Option<JobRunner>,
    slot: Arc<BoundedLatestSlot<UiSnapshot>>,
    queue: Arc<UiIntentQueue>,
    last_seq: u64,
    vram: Arc<Mutex<(u32, u32)>>,
    root: PathBuf,
    // Bridge-side homeostatic mirror (stepped by real turn outcomes; engine unchanged).
    drives: DrivesState,
    cusum: f32,
    prev_pred_err: f32,
    // Layout persistence (thrive's debounce machinery).
    layout_path: Option<PathBuf>,
    saved_layout: Option<UiLayout>,
    layout_changed_at: Option<Instant>,
    capture_dir: PathBuf,
    // Routing state.
    preset_idx: usize,
    fuel: f32,
    ignore_wall: bool,
    exec_mode: ControlPolicy,
    intents_applied: u64,
}

impl HarnessShell {
    pub fn new() -> Self {
        let root = quiddity_paths::WorkspacePaths::resolve(None)
            .map(|p| p.root().to_path_buf())
            .unwrap_or_else(|_| std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")));
        let base = UiSnapshot::idle();
        let slot = Arc::new(BoundedLatestSlot::with_initial(base.clone()));
        let vram = Arc::new(Mutex::new((base.system.vram_mib, base.system.vram_budget_mib)));
        let jobs = if rune::is_headless() {
            None
        } else {
            Some(JobRunner::spawn(root.clone(), Arc::clone(&vram)))
        };
        let mut ui = QuiddityUiState::from_snapshot(base.clone());
        if !rune::is_headless()
            && let Some(path) = default_layout_path()
        {
            if let Some(layout) = load_layout(&path) {
                ui.apply_layout(&layout);
            }
            ui.layout_reset_requested = false;
            ui.pending_intents.clear();
        }
        let saved_layout = Some(ui.layout());
        Self {
            ui,
            app: AppState::new(),
            adapter: UiAdapter::new(base),
            jobs,
            slot,
            queue: Arc::new(UiIntentQueue::default()),
            last_seq: 0,
            vram,
            root,
            drives: DrivesState::new(Stage::Childhood),
            cusum: 0.0,
            prev_pred_err: 1.0,
            layout_path: if rune::is_headless() { None } else { default_layout_path() },
            saved_layout,
            layout_changed_at: None,
            capture_dir: PathBuf::from("results/ui_snapshots"),
            preset_idx: 0,
            fuel: quiddity_ui::telemetry::DEFAULT_FUEL,
            ignore_wall: false,
            exec_mode: ControlPolicy::Pulley,
            intents_applied: 0,
        }
    }

    fn palette(&self) -> Palette {
        Palette::from_mono(MonoTheme::for_appearance(self.ui.dark))
    }

    /// The per-tick heart: fold inputs → publish → ingest → route intents → persist layout.
    pub fn poll(&mut self, clock: f64, tx: &mut Tx) -> bool {
        if self.ui.quit_requested {
            self.flush_layout();
            tx.close_window();
            return false;
        }
        self.app.clock = clock;
        let mut changed = false;
        // Tap the engine event stream: apply to the chat AppState AND fold into the snapshot.
        let mut events = Vec::new();
        if let Some(eng) = &self.app.engine {
            while let Ok(ev) = eng.rx.try_recv() {
                events.push(ev);
            }
        }
        for ev in events {
            self.app.apply_engine_event(ev.clone());
            self.fold_event(ev);
            changed = true;
        }
        self.fold_from_app();

        if let Some(jobs) = &self.jobs {
            while let Ok(ev) = jobs.events.try_recv() {
                self.adapter.apply(ev);
                changed = true;
            }
            let st = jobs.status();
            if self.adapter.snapshot.train.job != st {
                self.adapter.apply(AdapterEvent::Job(st));
                changed = true;
            }
        }

        // Route UI intents (the shell is also the host).
        let drained = self.ui.drain_intents();
        if !drained.is_empty() {
            let (local, forward): (Vec<_>, Vec<_>) =
                drained.into_iter().partition(UiIntent::is_shell_local);
            for intent in local {
                if intent == UiIntent::CaptureViewport {
                    self.capture_viewport();
                }
            }
            let forward = quiddity_ui::host::coalesce_intents(forward);
            if !forward.is_empty() {
                let n = forward.len() as u64;
                let dropped = self.queue.push_batch(forward) as u64;
                self.ui.intents_forwarded = (self.ui.intents_forwarded + n).saturating_sub(dropped);
                for intent in self.queue.drain() {
                    self.route(intent);
                    self.intents_applied += 1;
                }
                self.adapter.apply(AdapterEvent::IntentApplied(self.intents_applied));
            }
            changed = true;
        }

        // Publish the folded snapshot and ingest it into the presentation state.
        self.adapter.publish(&self.slot);
        if let Some(newer) = self.slot.take_if_newer(&mut self.last_seq) {
            self.ui.apply_snapshot((*newer).clone());
            changed = true;
        }
        if std::mem::take(&mut self.ui.scene_dirty) {
            changed = true;
        }

        self.tick_layout_persistence();

        if let Some((_, until)) = &self.app.copied_feedback {
            if clock >= *until {
                self.app.copied_feedback = None;
                changed = true;
            } else {
                tx.wake_at(*until);
            }
        }
        let active_stream_or_job =
            self.app.is_generating() || self.adapter.snapshot.training_active;
        let wake_ms = if active_stream_or_job { 33 } else { 250 };
        tx.wake_after(Duration::from_millis(wake_ms));
        changed
    }

    /// Folds the chat AppState's live telemetry + the latest engine outcomes into the adapter.
    /// The engine event stream is consumed by `AppState`; the bridge mirrors the durable
    /// telemetry (NVML, phase, checkpoint, CCS/craving/dom) and steps the homeostatic drives.
    fn fold_from_app(&mut self) {
        let t = &self.app.telemetry;
        let sys = &mut self.adapter.snapshot.system;
        sys.gpu_name = t.gpu_name.clone();
        if t.vram_used_mib > 0.0 {
            sys.vram_mib = t.vram_used_mib.round() as u32;
        }
        if t.vram_total_mib > 0.0 {
            let cap_mib = std::env::var("MARROW_VRAM_CAP_MIB")
                .ok()
                .and_then(|s| s.parse::<f32>().ok())
                .filter(|&v| v > 0.0)
                .unwrap_or_else(|| {
                    if t.vram_total_mib > 13_000.0 {
                        (t.vram_total_mib * 0.875).round()
                    } else {
                        10_752.0
                    }
                });
            sys.vram_budget_mib = t.vram_total_mib.min(cap_mib).round() as u32;
        }
        sys.watts = t.power_w;
        sys.temp_c = t.temp_c;
        sys.tokens_per_sec = t.tok_per_s as f64;
        sys.ms_per_step = if t.tok_per_s > 0.0 { 1000.0 / t.tok_per_s } else { 0.0 };
        sys.stage = t.phase.label();
        sys.checkpoint_signed = t.checkpoint_signed;
        *self.vram.lock().unwrap() = (sys.vram_mib, sys.vram_budget_mib);

        let sb = &mut self.adapter.snapshot.sandbox;
        sb.live = !matches!(t.phase, crate::state::EnginePhase::Booting | crate::state::EnginePhase::Error(_));
        sb.sandbox_available = sb.live;
        sb.rustc_calls = t.rustc_calls;

        self.adapter.snapshot.league.experts_connected =
            t.moe_active && self.app.expert_policy != ExpertPolicy::HaecPure;
        self.adapter.snapshot.league.experts_addr =
            format!("loopback  kb {}  ep {}  std {}", t.rag_docs, t.episodic_count, t.haec_std_mods);

        // Choice / mind from the latest measured turn (read-only antecedent metrics).
        let ch = &mut self.adapter.snapshot.choice;
        ch.ccs_current = t.ccs;
        ch.craving_delta = t.craving;
        ch.obs_audit = t.dom_hack;
        ch.cusum = self.cusum;
        let mind = &mut self.adapter.snapshot.mind;
        mind.drives = std::array::from_fn(|i| quiddity_ui::telemetry::DriveReading {
            name: ["energy", "curiosity", "coherence", "social", "rest", "mastery"][i].into(),
            deviation: self.drives.deviations[i],
        });
        mind.decode.entropy = (t.entropy / 4.5).clamp(0.0, 1.0) * 2.0 - 1.0;
        let a = &mut self.adapter.snapshot.arena;
        a.tok_per_s = t.tok_per_s;
        a.mean_k = t.k_current as f32;
        a.entropy = t.entropy;
        a.team_format = match self.app.mode {
            GenerationMode::DeepThink => UiMode::DeepThink,
            GenerationMode::Adaptive => UiMode::Adaptive,
            GenerationMode::Fast => UiMode::Fast,
        };
        // Checkpoint registry → population rows.
        if !self.app.checkpoints.is_empty() {
            let plain: Vec<PlainCheckpoint> = self
                .app
                .checkpoints
                .iter()
                .map(|c| PlainCheckpoint {
                    name: c.name.clone(),
                    short_label: c.short_label.clone(),
                    stage: c.stage,
                    step: c.step,
                    num_params: c.num_params,
                    signed: c.signed,
                })
                .collect();
            self.adapter.apply(AdapterEvent::Checkpoints(plain));
        }
    }

    /// Folds one discrete engine event into the adapter (drives, exec rows, trace samples).
    fn fold_event(&mut self, ev: EngineEvent) {
        match ev {
            EngineEvent::GenerationDone {
                session_id, msg_id, ccs, craving, dom_hack, mean_k, entropy,
                tok_per_s, elapsed_s, tokens_out, vram_used_mib, ..
            } => {
                let (refused, verified) = self
                    .app
                    .sessions
                    .iter()
                    .find(|s| s.id == session_id)
                    .and_then(|s| s.messages.iter().find(|m| m.id == msg_id))
                    .map(|m| {
                        let verified = m.code_verifies.values().fold(None, |acc, st| match st {
                            CodeVerifyStatus::Passed { .. } => Some(acc.unwrap_or(true)),
                            CodeVerifyStatus::Failed { .. } | CodeVerifyStatus::Ks8Blocked { .. } => Some(false),
                            _ => acc,
                        });
                        (m.refused, verified)
                    })
                    .unwrap_or((false, None));
                let vram_util = (self.app.telemetry.vram_total_mib > 0.0)
                    .then(|| vram_used_mib / self.app.telemetry.vram_total_mib);
                self.note_turn(ccs, craving, dom_hack, mean_k, entropy, refused, verified, vram_util);
                self.adapter.apply(AdapterEvent::Stream {
                    elapsed: elapsed_s, tok_s: tok_per_s, k: mean_k, entropy, tokens: tokens_out as u64,
                });
            }
            EngineEvent::StreamUpdate { elapsed_s, tok_per_s, k_current, entropy, tokens_out, .. } => {
                self.adapter.apply(AdapterEvent::Stream {
                    elapsed: elapsed_s, tok_s: tok_per_s, k: k_current as f32, entropy, tokens: tokens_out as u64,
                });
            }
            EngineEvent::RouteSelected { expert_badge, k_current, entropy, .. } => {
                self.adapter.apply(AdapterEvent::Route { expert: expert_badge, k: k_current, entropy });
            }
            EngineEvent::CodeVerified { code_idx, status, rustc_calls, .. } => {
                if !matches!(status, CodeVerifyStatus::Checking | CodeVerifyStatus::Idle) {
                    self.adapter.apply(verified_event(&format!("code {code_idx}"), &status, rustc_calls));
                }
            }
            EngineEvent::Ready {
                gpu_name, vram_used_mib, vram_total_mib, power_w, temp_c, checkpoint, signed,
                moe_active, rag_docs, episodic_count, haec_std_mods, ..
            } => {
                self.adapter.apply(AdapterEvent::Ready {
                    gpu_name, vram_used_mib, vram_total_mib, power_w, temp_c, checkpoint, signed,
                    moe_active, rag_docs, episodic_count, haec_std_mods,
                });
            }
            EngineEvent::PhaseChanged(p) => {
                self.adapter.apply(AdapterEvent::Phase(p.label()));
            }
            EngineEvent::Error { message } => {
                self.adapter.apply(AdapterEvent::Error(message));
            }
            EngineEvent::CheckpointsDiscovered { checkpoints } => {
                let plain = checkpoints.iter().map(|c| PlainCheckpoint {
                    name: c.name.clone(), short_label: c.short_label.clone(), stage: c.stage,
                    step: c.step, num_params: c.num_params, signed: c.signed,
                }).collect();
                self.adapter.apply(AdapterEvent::Checkpoints(plain));
            }
            EngineEvent::SessionsLoaded { .. } => {}
        }
    }

    /// Steps the bridge-side drives + cusum from a completed turn (called on GenerationDone).
    pub fn note_turn(&mut self, ccs: f32, craving: f32, dom_hack: f32, mean_k: f32, entropy: f32, refused: bool, verified: Option<bool>, vram_util: Option<f32>) {
        let pred_err = (entropy / 4.5).clamp(0.0, 1.0);
        let fb = DriveFeedback {
            k_passes: mean_k.round().max(1.0) as usize,
            k_budget: 4.0,
            vram_util: vram_util.unwrap_or(0.55).clamp(0.0, 1.0),
            pred_err_prev: self.prev_pred_err,
            pred_err_curr: pred_err,
            mirror_err: dom_hack.clamp(0.0, 1.0),
            social_mismatch: if refused { 1.0 } else { 0.0 },
            mastery_outcome: verified,
            dusk_completed: false,
            retention_score: 0.85,
            verified_competence_delta: match verified {
                Some(true) => 1.0,
                Some(false) => -1.0,
                None => 0.0,
            },
        };
        self.drives.step(&fb);
        self.prev_pred_err = pred_err;
        self.cusum = (self.cusum + (craving - 0.5).max(0.0)).max(0.0);
        if refused {
            self.cusum = 0.0;
        }
        let ch = &mut self.adapter.snapshot.choice;
        ch.ccs_current = ccs;
        ch.ccs_history.push(ccs);
        while ch.ccs_history.len() > 48 {
            ch.ccs_history.remove(0);
        }
        ch.craving_delta = craving;
        ch.obs_audit = dom_hack;
        ch.cusum = self.cusum;
        ch.veto_active = refused && craving > 0.5;
        if refused {
            ch.recent_vetoes += 1;
        }
        self.adapter.log(quiddity_ui::telemetry::UiEventKind::Turn, format!("turn ccs={ccs:.2} craving={craving:.2}"));
    }

    fn start_selected(&mut self) {
        if let Some(jobs) = &self.jobs {
            jobs.start(self.ui.selected_job, self.ui.job_options.clone());
        }
    }

    fn route(&mut self, intent: UiIntent) {
        match intent {
            UiIntent::SetTraining(b) => {
                if b { self.start_selected(); } else if let Some(j) = &self.jobs { j.stop(); }
            }
            UiIntent::TriggerDusk | UiIntent::RunDusk => {
                if let Some(j) = &self.jobs { j.dusk(); }
            }
            UiIntent::SetMotorProfile(m) => {
                self.app.verify_enabled = m == MotorProfileMode::Elite;
            }
            UiIntent::SelectArena(idx) => self.preset_idx = idx as usize,
            UiIntent::SetTeamFormat(m) => {
                self.app.mode = match m {
                    UiMode::DeepThink => GenerationMode::DeepThink,
                    UiMode::Adaptive => GenerationMode::Adaptive,
                    UiMode::Fast => GenerationMode::Fast,
                };
            }
            UiIntent::SelectPlantedTrap(trap) => {
                if trap != PlantedTrap::None
                    && let Some(j) = &self.jobs
                {
                    let resume = self.ui.job_options.get("resume-ckpt").cloned().unwrap_or_default();
                    j.start(Suite::NeuralProxy.job(), suite_opts(Suite::NeuralProxy, "", &resume));
                }
            }
            UiIntent::SelectMind(id) => {
                if let Some(m) = self.ui.snapshot.population.minds.get(id) {
                    self.app.request_load_checkpoint(m.name.clone());
                }
            }
            UiIntent::SetRlBotBridge(on) => {
                self.app.expert_policy = if on { ExpertPolicy::AutoMoe } else { ExpertPolicy::HaecPure };
            }
            UiIntent::SaveAndVerifyCheckpoint => {
                if let Some(j) = &self.jobs {
                    let dir = self.root.join("results/checkpoints").join(&self.app.telemetry.active_checkpoint);
                    j.verify_checkpoint(dir);
                }
            }
            UiIntent::ResetKickoff => {
                if self.app.active_session().is_some_and(|s| !s.messages.is_empty()) {
                    self.app.regenerate_last();
                } else if let Some(sp) = crate::state::STARTER_PROMPTS.get(self.preset_idx) {
                    self.app.submit_prompt(Some(sp.prompt.to_string()));
                }
            }
            UiIntent::ResetMatch => self.app.new_chat(),
            UiIntent::SetGravity(fuel) => self.fuel = fuel,
            UiIntent::SetUnlimitedBoost(b) => self.ignore_wall = b,
            UiIntent::LaunchBall(probe) => {
                if let Some(j) = &self.jobs {
                    j.probe(probe.label().into(), probe.snippet().into(), self.exec_mode, self.fuel, self.ignore_wall);
                }
            }
            UiIntent::SetControlPolicy(p) => self.exec_mode = p,
            UiIntent::ClearEvents => self.adapter.clear_events(),
            UiIntent::StartJob => self.start_selected(),
            UiIntent::StopJob => { if let Some(j) = &self.jobs { j.stop(); } }
            UiIntent::RunEval(suite) => {
                if let Some(j) = &self.jobs {
                    let resume = self.ui.job_options.get("resume-ckpt").cloned().unwrap_or_default();
                    j.start(suite.job(), suite_opts(suite, &self.ui.eval_max_tasks, &resume));
                }
            }
            UiIntent::RunEscapeTests => {
                if let Some(j) = &self.jobs { j.start(JobKind::EscapeTests, Default::default()); }
            }
            UiIntent::SelectCheckpoint(name) => self.app.request_load_checkpoint(name),
            // Presentation-only / shell-local: already applied by the state mutators.
            UiIntent::SetMonochrome3d(_)
            | UiIntent::SetPlaybackSpeed(_)
            | UiIntent::SetCameraMode(_)
            | UiIntent::SetOverlays { .. }
            | UiIntent::SetSimPaused(_)
            | UiIntent::StepSim
            | UiIntent::SelectJob(_)
            | UiIntent::SetJobOption { .. }
            | UiIntent::OpenResearchFile(_)
            | UiIntent::CaptureViewport => {}
        }
    }

    fn capture_viewport(&mut self) {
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
        self.ui.status_note = match write_png(&path, w, h, &rgba) {
            Ok(()) => format!("saved {}", path.display()),
            Err(e) => format!("capture failed: {e:#}"),
        };
    }

    fn gesture_active(&self) -> bool {
        self.ui.orbit_drag_origin.is_some()
            || self.ui.panels.iter().any(|p| p.drag_origin.is_some() || p.resize_origin.is_some())
    }

    fn tick_layout_persistence(&mut self) {
        let Some(path) = self.layout_path.clone() else { return };
        if std::mem::take(&mut self.ui.layout_reset_requested) {
            let layout = self.ui.layout();
            let _ = save_layout(&path, &layout);
            self.saved_layout = Some(layout);
            return;
        }
        if self.gesture_active() {
            return;
        }
        let layout = self.ui.layout();
        if self.saved_layout.as_ref() == Some(&layout) {
            self.layout_changed_at = None;
            return;
        }
        let since = *self.layout_changed_at.get_or_insert_with(Instant::now);
        if since.elapsed() >= Duration::from_millis(800) {
            let _ = save_layout(&path, &layout);
            self.saved_layout = Some(layout);
            self.layout_changed_at = None;
        }
    }

    pub fn flush_layout(&mut self) {
        if let Some(path) = self.layout_path.clone() {
            let _ = save_layout(&path, &self.ui.layout());
        }
    }

    /// Handles a global key: chat shortcuts first, then the thrive workspace/panel map.
    pub fn on_key(&mut self, ev: &rune::KeyEvent, tx: &mut Tx) -> bool {
        let primary = ev.mods.ctrl || ev.mods.cmd;
        if let rune::Key::Text(s) = &ev.key {
            if primary && s.eq_ignore_ascii_case("n") {
                self.app.new_chat();
                tx.focus("composer-input", false);
                return true;
            }
        }
        if ev.key == rune::Key::Escape && self.app.is_generating() {
            self.app.stop_generation();
            return true;
        }
        self.ui.handle_key_event(ev)
    }
}

impl UiHostState for HarnessShell {
    fn ui(&self) -> &QuiddityUiState {
        &self.ui
    }
    fn ui_mut(&mut self) -> &mut QuiddityUiState {
        &mut self.ui
    }
    fn center_content(&self) -> Option<El> {
        if self.ui.active_workspace == 0 {
            Some(chat_center::<HarnessShell>(&self.app, &self.palette()))
        } else {
            None
        }
    }
}

impl ChatHost for HarnessShell {
    fn app_mut(&mut self) -> &mut AppState {
        &mut self.app
    }
}

/// Maps a finished code verification into the adapter's plain exec-row event.
pub fn verified_event(label: &str, status: &CodeVerifyStatus, rustc_calls: u64) -> AdapterEvent {
    let (passed, blocked, timed_out, ms, tests, wasm_bytes) = match status {
        CodeVerifyStatus::Passed { compile_ms, wasm_bytes, tests_passed, .. } =>
            (true, false, false, *compile_ms as f32, *tests_passed as u32, *wasm_bytes as u64),
        CodeVerifyStatus::Ks8Blocked { .. } => (false, true, false, 0.0, 0, 0),
        CodeVerifyStatus::Failed { compile_ms, summary } =>
            (false, false, summary.contains("budget"), *compile_ms as f32, 0, 0),
        _ => (false, false, false, 0.0, 0, 0),
    };
    AdapterEvent::Verified {
        label: label.into(), passed, blocked, timed_out, ms, tests,
        rustc_calls, wasm_bytes, fuel_pct: 0.0,
    }
}
