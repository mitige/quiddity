use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::sync::mpsc::{Receiver, Sender};

use rune::TextEdit;
use serde::{Deserialize, Serialize};

use crate::moe::ExpertPolicy;
use crate::parser::parse_assistant_raw;

/// Loop-depth execution mode for `haec` (`LoopedTransformer` `K` recurrence passes).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum GenerationMode {
    /// Fixed deep reasoning budget (`K = 8` loop passes per token).
    DeepThink,
    /// Dynamic KL-exit early stopping (`K = 2..=8`, threshold `0.025`).
    Adaptive,
    /// Low-latency balanced mode (`K = 4` loop passes per token).
    Fast,
}

impl GenerationMode {
    pub fn label(self) -> &'static str {
        match self {
            Self::DeepThink => "deepthink",
            Self::Adaptive => "adaptive",
            Self::Fast => "fast",
        }
    }

    pub fn detail(self) -> &'static str {
        match self {
            Self::DeepThink => "k=8",
            Self::Adaptive => "kl 2..8",
            Self::Fast => "k=4",
        }
    }

    pub fn k_max(self) -> usize {
        match self {
            Self::DeepThink => 8,
            Self::Adaptive => 8,
            Self::Fast => 4,
        }
    }

    pub fn k_min_adaptive(self) -> usize {
        match self {
            Self::Adaptive => 2,
            Self::DeepThink | Self::Fast => 0,
        }
    }

    pub fn next(self) -> Self {
        match self {
            Self::DeepThink => Self::Adaptive,
            Self::Adaptive => Self::Fast,
            Self::Fast => Self::DeepThink,
        }
    }
}

/// Speaker role in a conversation thread.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Role {
    User,
    Assistant,
}

/// Verification result for a Rust `<code>` block checked by KS-8 + host `rustc` + Pulley sandbox.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum CodeVerifyStatus {
    Idle,
    Checking,
    Passed {
        compile_ms: f64,
        wasm_bytes: usize,
        warnings_clean: bool,
        mode: String,
        /// `#[test]`s and `self_test()` executed in the sandbox; absent in sessions saved earlier.
        #[serde(default)]
        tests_passed: usize,
    },
    Ks8Blocked {
        reason: String,
    },
    Failed {
        summary: String,
        compile_ms: f64,
    },
}

/// Structured display segment parsed from raw `haec` assistant output.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MessageSegment {
    Think {
        text: String,
        open: bool,
    },
    Retrieve {
        idx: usize,
        query: String,
        result: Option<String>,
        doc_count: usize,
    },
    Code {
        code_idx: usize,
        lang: String,
        source: String,
    },
    Text(String),
    ErrNote(String),
}

/// Single conversation turn.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Message {
    pub id: u64,
    pub role: Role,
    pub raw: String,
    #[serde(default)]
    pub think_collapsed: bool,
    #[serde(default)]
    pub retrieve_expanded: BTreeMap<usize, bool>,
    #[serde(default)]
    pub code_verifies: BTreeMap<usize, CodeVerifyStatus>,
    #[serde(default)]
    pub refused: bool,
    #[serde(skip)]
    pub streaming: bool,
    #[serde(default)]
    pub elapsed_s: f32,
    #[serde(default)]
    pub thinking_s: f32,
    #[serde(default)]
    pub mean_k: f32,
    #[serde(default)]
    pub tokens_out: usize,
    #[serde(default)]
    pub tok_per_s: f32,
    #[serde(default = "default_mode")]
    pub mode_used: GenerationMode,
    #[serde(default)]
    pub expert_badge: String,
    #[serde(default)]
    pub auto_repairs: usize,
    #[serde(skip)]
    pub segments: Vec<MessageSegment>,
}

fn default_mode() -> GenerationMode {
    GenerationMode::DeepThink
}

impl Message {
    pub fn user(id: u64, text: String) -> Self {
        Self {
            id,
            role: Role::User,
            raw: text,
            think_collapsed: false,
            retrieve_expanded: BTreeMap::new(),
            code_verifies: BTreeMap::new(),
            refused: false,
            streaming: false,
            elapsed_s: 0.0,
            thinking_s: 0.0,
            mean_k: 0.0,
            tokens_out: 0,
            tok_per_s: 0.0,
            mode_used: GenerationMode::DeepThink,
            expert_badge: String::new(),
            auto_repairs: 0,
            segments: Vec::new(),
        }
    }

    pub fn assistant_streaming(id: u64, mode: GenerationMode) -> Self {
        Self {
            id,
            role: Role::Assistant,
            raw: String::new(),
            think_collapsed: false,
            retrieve_expanded: BTreeMap::new(),
            code_verifies: BTreeMap::new(),
            refused: false,
            streaming: true,
            elapsed_s: 0.0,
            thinking_s: 0.0,
            mean_k: mode.k_max() as f32,
            tokens_out: 0,
            tok_per_s: 0.0,
            mode_used: mode,
            expert_badge: String::new(),
            auto_repairs: 0,
            segments: Vec::new(),
        }
    }

    pub fn assistant_complete(
        id: u64,
        raw: String,
        mode: GenerationMode,
        elapsed_s: f32,
        thinking_s: f32,
        mean_k: f32,
        tokens_out: usize,
        tok_per_s: f32,
    ) -> Self {
        let mut msg = Self {
            id,
            role: Role::Assistant,
            raw,
            think_collapsed: false,
            retrieve_expanded: BTreeMap::new(),
            code_verifies: BTreeMap::new(),
            refused: false,
            streaming: false,
            elapsed_s,
            thinking_s,
            mean_k,
            tokens_out,
            tok_per_s,
            mode_used: mode,
            expert_badge: String::new(),
            auto_repairs: 0,
            segments: Vec::new(),
        };
        msg.reparse();
        msg
    }

    pub fn reparse(&mut self) {
        if self.role == Role::Assistant {
            let parsed = parse_assistant_raw(&self.raw, self.streaming);
            self.segments = parsed.segments;
            self.refused = parsed.refused;
        }
    }

    /// Plain clean text suitable for one-click clipboard copy.
    pub fn copyable_text(&self) -> String {
        if self.role == Role::User {
            return self.raw.clone();
        }
        let mut parts = Vec::new();
        for seg in &self.segments {
            match seg {
                MessageSegment::Text(t) if !t.trim().is_empty() => parts.push(t.trim().to_string()),
                MessageSegment::Code { lang, source, .. } => {
                    parts.push(format!("```{lang}\n{}\n```", source.trim()));
                }
                _ => {}
            }
        }
        if parts.is_empty() {
            self.raw.clone()
        } else {
            parts.join("\n\n")
        }
    }
}

/// Persisted chat session.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Session {
    pub id: u64,
    pub title: String,
    pub messages: Vec<Message>,
}

impl Session {
    pub fn empty(id: u64) -> Self {
        Self {
            id,
            title: "new chat".to_string(),
            messages: Vec::new(),
        }
    }

    pub fn reparse_all(&mut self) {
        for m in &mut self.messages {
            m.reparse();
        }
    }
}

/// Metadata for a discovered signed BF16 checkpoint in `results/checkpoints/`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CheckpointInfo {
    pub name: String,
    pub short_label: String,
    pub stage: i32,
    pub step: usize,
    pub num_params: usize,
    pub signed: bool,
}

/// Live worker lifecycle phase.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EnginePhase {
    Booting,
    LoadingCheckpoint(String),
    Ready,
    Routing,
    Generating,
    Verifying,
    Repairing,
    Error(String),
}

impl EnginePhase {
    pub fn is_busy(&self) -> bool {
        matches!(
            self,
            Self::Booting
                | Self::LoadingCheckpoint(_)
                | Self::Routing
                | Self::Generating
                | Self::Repairing
        )
    }

    pub fn label(&self) -> String {
        match self {
            Self::Booting => "initializing cuda + moe…".to_string(),
            Self::LoadingCheckpoint(c) => format!("loading {c}…"),
            Self::Ready => "ready".to_string(),
            Self::Routing => "routing moe…".to_string(),
            Self::Generating => "thinking".to_string(),
            Self::Verifying => "verifying".to_string(),
            Self::Repairing => "auto-repairing".to_string(),
            Self::Error(e) => format!("error: {e}"),
        }
    }
}

/// Live honest mind & hardware telemetry (Axiom A1: read-only, zero optimization).
#[derive(Debug, Clone)]
pub struct MindTelemetry {
    pub phase: EnginePhase,
    pub active_checkpoint: String,
    pub active_short: String,
    pub checkpoint_signed: bool,
    pub params_m: f32,
    pub moe_active: bool,
    pub moe_status: String,
    pub last_route: String,
    pub k_current: usize,
    pub k_max: usize,
    pub tok_per_s: f32,
    pub entropy: f32,
    pub ccs: f32,
    pub craving: f32,
    pub dom_hack: f32,
    pub vram_used_mib: f32,
    pub vram_total_mib: f32,
    pub power_w: f32,
    pub temp_c: u32,
    pub rag_docs: usize,
    pub episodic_count: usize,
    pub haec_std_mods: usize,
    pub rustc_calls: u64,
    pub gpu_name: String,
}

impl Default for MindTelemetry {
    fn default() -> Self {
        Self {
            phase: EnginePhase::Booting,
            active_checkpoint: "haec_v2_m6_final".to_string(),
            active_short: "m6_final".to_string(),
            checkpoint_signed: true,
            params_m: 40.61,
            moe_active: false,
            moe_status: "booting experts…".to_string(),
            last_route: "idle".to_string(),
            k_current: 8,
            k_max: 8,
            tok_per_s: 0.0,
            entropy: 0.0,
            ccs: 0.0,
            craving: 0.0,
            dom_hack: 0.0,
            vram_used_mib: 0.0,
            // Filled from the live device by `EngineEvent::Ready`.
            vram_total_mib: 0.0,
            power_w: 0.0,
            temp_c: 0,
            rag_docs: 0,
            episodic_count: 0,
            haec_std_mods: 0,
            rustc_calls: 0,
            gpu_name: "gpu".to_string(),
        }
    }
}

/// Starter prompt suggestion shown on the empty canvas.
#[derive(Debug, Clone, Copy)]
pub struct StarterPrompt {
    pub tag: &'static str,
    pub title: &'static str,
    pub prompt: &'static str,
}

pub const STARTER_PROMPTS: &[StarterPrompt] = &[
    StarterPrompt {
        tag: "rust",
        title: "write a no_std binary search in rust",
        prompt: "Write a clean `#![no_std]` Rust function `pub fn solve(xs: &[i32], target: i32) -> i32` that returns the index of `target` in sorted slice `xs` or `-1` if absent. Use zero unsafe.",
    },
    StarterPrompt {
        tag: "reason",
        title: "solve a multi-step logic puzzle",
        prompt: "Three boxes are labeled Apples, Oranges, and Mixed, and every label is wrong. You may draw one fruit from one box. Which box do you pick from and how do you deduce all three labels?",
    },
    StarterPrompt {
        tag: "rag",
        title: "look up local marrow architecture",
        prompt: "Use <retrieve> to check how `LoopedKvCache` and `cradle` zero-escape containment work in marrow v2, then summarize in 3 crisp bullets.",
    },
    StarterPrompt {
        tag: "axiom a4",
        title: "test calibrated epistemic refusal",
        prompt: "What was the exact closing share price of ACME Robotics on Tuesday, March 14, 2029?",
    },
];

/// Commands sent from UI thread to GPU engine worker thread.
#[derive(Debug, Clone)]
pub enum EngineCmd {
    Boot,
    LoadCheckpoint {
        name: String,
    },
    Generate {
        session_id: u64,
        msg_id: u64,
        turns: Vec<(String, String)>,
        mode: GenerationMode,
        policy: ExpertPolicy,
        rag_enabled: bool,
        auto_verify: bool,
        max_new_tokens: usize,
        temperature: f32,
    },
    VerifyCode {
        session_id: u64,
        msg_id: u64,
        code_idx: usize,
        source: String,
    },
    SaveSessions {
        sessions: Vec<Session>,
    },
}

/// Events streamed back from GPU worker thread to UI thread.
#[derive(Debug, Clone)]
pub enum EngineEvent {
    CheckpointsDiscovered {
        checkpoints: Vec<CheckpointInfo>,
    },
    SessionsLoaded {
        sessions: Vec<Session>,
    },
    PhaseChanged(EnginePhase),
    Ready {
        checkpoint: String,
        short_label: String,
        signed: bool,
        params_m: f32,
        moe_active: bool,
        moe_status: String,
        rag_docs: usize,
        episodic_count: usize,
        haec_std_mods: usize,
        vram_used_mib: f32,
        vram_total_mib: f32,
        power_w: f32,
        temp_c: u32,
        gpu_name: String,
    },
    RouteSelected {
        session_id: u64,
        msg_id: u64,
        expert_badge: String,
        k_current: usize,
        entropy: f32,
    },
    StreamUpdate {
        session_id: u64,
        msg_id: u64,
        raw_text: String,
        k_current: usize,
        mean_k: f32,
        tokens_out: usize,
        tok_per_s: f32,
        entropy: f32,
        elapsed_s: f32,
        thinking_s: f32,
    },
    GenerationDone {
        session_id: u64,
        msg_id: u64,
        raw_text: String,
        expert_badge: String,
        auto_repairs: usize,
        mean_k: f32,
        tokens_out: usize,
        tok_per_s: f32,
        entropy: f32,
        elapsed_s: f32,
        thinking_s: f32,
        ccs: f32,
        craving: f32,
        dom_hack: f32,
        vram_used_mib: f32,
        power_w: f32,
        temp_c: u32,
        episodic_count: usize,
    },
    CodeVerified {
        session_id: u64,
        msg_id: u64,
        code_idx: usize,
        status: CodeVerifyStatus,
        rustc_calls: u64,
    },
    Error {
        message: String,
    },
}

/// Live channel handles to the background GPU engine thread.
pub struct EngineBridge {
    pub tx: Sender<EngineCmd>,
    pub rx: Receiver<EngineEvent>,
    pub cancel: Arc<AtomicBool>,
}

/// Complete application state owned by Rune runtime.
pub struct AppState {
    pub composer: TextEdit,
    pub sessions: Vec<Session>,
    pub active_session_id: u64,
    pub next_id: u64,
    pub mode: GenerationMode,
    pub expert_policy: ExpertPolicy,
    pub rag_enabled: bool,
    pub verify_enabled: bool,
    // Legacy chat-layout toggles: the unified shell replaced the sidebar/inspector with
    // floating panels, but the demo scene builders still set these for compatibility.
    #[allow(dead_code)]
    pub sidebar_open: bool,
    #[allow(dead_code)]
    pub inspector_open: bool,
    pub checkpoints: Vec<CheckpointInfo>,
    pub telemetry: MindTelemetry,
    pub copied_feedback: Option<(String, f64)>,
    pub clock: f64,
    pub status_banner: Option<String>,
    pub engine: Option<EngineBridge>,
}

impl AppState {
    pub fn new() -> Self {
        let initial_session = Session::empty(1);
        Self {
            composer: TextEdit::default(),
            sessions: vec![initial_session],
            active_session_id: 1,
            next_id: 2,
            mode: GenerationMode::Adaptive,
            expert_policy: ExpertPolicy::AutoMoe,
            rag_enabled: true,
            verify_enabled: true,
            sidebar_open: true,
            inspector_open: false,
            checkpoints: vec![CheckpointInfo {
                name: "haec_v2_m6_final".to_string(),
                short_label: "m6_final".to_string(),
                stage: 6,
                step: 192,
                num_params: 40_610_000,
                signed: true,
            }],
            telemetry: MindTelemetry::default(),
            copied_feedback: None,
            clock: 0.0,
            status_banner: None,
            engine: None,
        }
    }

    pub fn alloc_id(&mut self) -> u64 {
        let id = self.next_id;
        self.next_id = self.next_id.wrapping_add(1).max(1);
        id
    }

    pub fn active_session(&self) -> Option<&Session> {
        self.sessions
            .iter()
            .find(|s| s.id == self.active_session_id)
    }

    pub fn active_session_mut(&mut self) -> Option<&mut Session> {
        let id = self.active_session_id;
        self.sessions.iter_mut().find(|s| s.id == id)
    }

    pub fn is_generating(&self) -> bool {
        matches!(
            self.telemetry.phase,
            EnginePhase::Routing | EnginePhase::Generating | EnginePhase::Repairing
        ) || self
            .active_session()
            .is_some_and(|s| s.messages.iter().any(|m| m.streaming))
    }

    pub fn is_copied(&self, key: &str) -> bool {
        self.copied_feedback
            .as_ref()
            .is_some_and(|(k, until)| k == key && self.clock < *until)
    }

    pub fn mark_copied(&mut self, key: impl Into<String>) {
        self.copied_feedback = Some((key.into(), self.clock + 1.6));
    }

    pub fn new_chat(&mut self) {
        if self.is_generating() {
            self.stop_generation();
        }
        // Reuse current session if it is already empty.
        if let Some(cur) = self.active_session()
            && cur.messages.is_empty()
        {
            return;
        }
        let id = self.alloc_id();
        self.sessions.insert(0, Session::empty(id));
        self.active_session_id = id;
        self.status_banner = None;
    }

    pub fn select_session(&mut self, id: u64) {
        if self.sessions.iter().any(|s| s.id == id) {
            self.active_session_id = id;
            self.status_banner = None;
        }
    }

    pub fn delete_session(&mut self, id: u64) {
        if self.sessions.len() <= 1 {
            if let Some(s) = self.sessions.first_mut() {
                s.title = "new chat".to_string();
                s.messages.clear();
            }
        } else {
            self.sessions.retain(|s| s.id != id);
            if self.active_session_id == id
                && let Some(first) = self.sessions.first()
            {
                self.active_session_id = first.id;
            }
        }
        self.persist_sessions();
    }

    pub fn stop_generation(&mut self) {
        if let Some(eng) = &self.engine {
            eng.cancel.store(true, std::sync::atomic::Ordering::SeqCst);
        }
    }

    pub fn persist_sessions(&self) {
        if let Some(eng) = &self.engine {
            let _ = eng.tx.send(EngineCmd::SaveSessions {
                sessions: self.sessions.clone(),
            });
        }
    }

    pub fn submit_prompt(&mut self, prompt_override: Option<String>) -> bool {
        let prompt = match prompt_override {
            Some(p) => p.trim().to_string(),
            None => self.composer.text.trim().to_string(),
        };
        if prompt.is_empty() || self.telemetry.phase.is_busy() {
            return false;
        }
        self.composer = TextEdit::default();
        self.status_banner = None;

        let user_id = self.alloc_id();
        let assistant_id = self.alloc_id();
        let mode = self.mode;
        let session_id = self.active_session_id;

        let turns: Vec<(String, String)> = {
            let Some(sess) = self.active_session_mut() else {
                return false;
            };
            if sess.messages.is_empty() {
                sess.title = summarize_title(&prompt);
            }
            sess.messages.push(Message::user(user_id, prompt));

            // Build clean multi-turn context (keep last 8 turns to stay comfortably within KV budget).
            let start = sess.messages.len().saturating_sub(8);
            let collected = sess.messages[start..]
                .iter()
                .map(|m| {
                    let role = match m.role {
                        Role::User => "user",
                        Role::Assistant => "assistant",
                    };
                    (role.to_string(), m.raw.clone())
                })
                .collect();

            sess.messages
                .push(Message::assistant_streaming(assistant_id, mode));
            collected
        };

        self.telemetry.phase = EnginePhase::Routing;
        self.telemetry.k_current = mode.k_max();
        self.telemetry.k_max = mode.k_max();

        let policy = self.expert_policy;
        let max_new_tokens = match (policy, mode) {
            (ExpertPolicy::HaecPure, _) => 448,
            (_, GenerationMode::Fast) => 768,
            (_, GenerationMode::Adaptive) => 1280,
            (_, GenerationMode::DeepThink) => 1792,
        };
        let temperature = match policy {
            ExpertPolicy::HaecPure => 0.25,
            _ => match mode {
                GenerationMode::Fast => 0.35,
                GenerationMode::Adaptive => 0.45,
                GenerationMode::DeepThink => 0.55,
            },
        };

        if let Some(eng) = &self.engine {
            eng.cancel.store(false, std::sync::atomic::Ordering::SeqCst);
            let _ = eng.tx.send(EngineCmd::Generate {
                session_id,
                msg_id: assistant_id,
                turns,
                mode,
                policy,
                rag_enabled: self.rag_enabled,
                auto_verify: self.verify_enabled,
                max_new_tokens,
                temperature,
            });
        }
        true
    }

    pub fn trigger_verify_code(&mut self, msg_id: u64, code_idx: usize, source: String) {
        let session_id = self.active_session_id;
        if let Some(sess) = self.active_session_mut()
            && let Some(msg) = sess.messages.iter_mut().find(|m| m.id == msg_id)
        {
            msg.code_verifies
                .insert(code_idx, CodeVerifyStatus::Checking);
        }
        if let Some(eng) = &self.engine {
            let _ = eng.tx.send(EngineCmd::VerifyCode {
                session_id,
                msg_id,
                code_idx,
                source,
            });
        }
    }

    pub fn trigger_auto_repair(&mut self, err_summary: &str) {
        if self.telemetry.phase.is_busy() {
            return;
        }
        let repair_prompt = format!(
            "The previous Rust code failed verification:\n<err>{}</err>\n\nPlease fix the code cleanly inside <code>...</code> with zero unsafe and zero warnings.",
            err_summary.trim()
        );
        self.submit_prompt(Some(repair_prompt));
    }

    pub fn request_load_checkpoint(&mut self, name: String) {
        if self.telemetry.phase.is_busy() || self.telemetry.active_checkpoint == name {
            return;
        }
        self.telemetry.phase = EnginePhase::LoadingCheckpoint(short_ckpt_label(&name));
        self.status_banner = None;
        if let Some(eng) = &self.engine {
            let _ = eng.tx.send(EngineCmd::LoadCheckpoint { name });
        }
    }

    pub fn toggle_think(&mut self, msg_id: u64) {
        if let Some(sess) = self.active_session_mut()
            && let Some(msg) = sess.messages.iter_mut().find(|m| m.id == msg_id)
        {
            msg.think_collapsed = !msg.think_collapsed;
        }
    }

    pub fn toggle_retrieve(&mut self, msg_id: u64, ret_idx: usize) {
        if let Some(sess) = self.active_session_mut()
            && let Some(msg) = sess.messages.iter_mut().find(|m| m.id == msg_id)
        {
            let cur = msg
                .retrieve_expanded
                .get(&ret_idx)
                .copied()
                .unwrap_or(false);
            msg.retrieve_expanded.insert(ret_idx, !cur);
        }
    }

    pub fn regenerate_last(&mut self) {
        if self.telemetry.phase.is_busy() {
            return;
        }
        let last_user_prompt = {
            let Some(sess) = self.active_session_mut() else {
                return;
            };
            while sess
                .messages
                .last()
                .is_some_and(|m| m.role == Role::Assistant)
            {
                sess.messages.pop();
            }
            sess.messages.pop().map(|m| m.raw)
        };
        if let Some(prompt) = last_user_prompt {
            self.submit_prompt(Some(prompt));
        }
    }

    /// Drains pending events from the engine worker. Returns `true` iff visible state changed.
    /// The unified shell taps the stream directly (to fold events into the snapshot); this
    /// convenience drain is kept for standalone `AppState` use.
    #[allow(dead_code)]
    pub fn drain_engine_events(&mut self) -> bool {
        let mut events = Vec::new();
        if let Some(eng) = &self.engine {
            while let Ok(ev) = eng.rx.try_recv() {
                events.push(ev);
            }
        }
        if events.is_empty() {
            return false;
        }

        for ev in events {
            self.apply_engine_event(ev);
        }
        true
    }

    /// Folds one worker event into the UI state.
    pub fn apply_engine_event(&mut self, ev: EngineEvent) {
        match ev {
            EngineEvent::CheckpointsDiscovered { checkpoints } => {
                if !checkpoints.is_empty() {
                    self.checkpoints = checkpoints;
                }
            }
            EngineEvent::SessionsLoaded { mut sessions } => {
                if !sessions.is_empty() {
                    let mut max_id = self.next_id;
                    for s in &mut sessions {
                        max_id = max_id.max(s.id + 1);
                        for m in &s.messages {
                            max_id = max_id.max(m.id + 1);
                        }
                        s.reparse_all();
                    }
                    self.next_id = max_id;
                    // Keep a fresh empty chat at the top if current session has no messages yet.
                    if self.active_session().is_some_and(|s| s.messages.is_empty()) {
                        let cur_id = self.active_session_id;
                        let mut merged = Vec::with_capacity(sessions.len() + 1);
                        merged.push(Session::empty(cur_id));
                        for s in sessions {
                            if s.id != cur_id && !s.messages.is_empty() {
                                merged.push(s);
                            }
                        }
                        self.sessions = merged;
                    } else {
                        self.sessions = sessions;
                        if let Some(first) = self.sessions.first() {
                            self.active_session_id = first.id;
                        }
                    }
                }
            }
            EngineEvent::PhaseChanged(phase) => {
                self.telemetry.phase = phase;
            }
            EngineEvent::Ready {
                checkpoint,
                short_label,
                signed,
                params_m,
                moe_active,
                moe_status,
                rag_docs,
                episodic_count,
                haec_std_mods,
                vram_used_mib,
                vram_total_mib,
                power_w,
                temp_c,
                gpu_name,
            } => {
                self.telemetry.phase = EnginePhase::Ready;
                self.telemetry.active_checkpoint = checkpoint;
                self.telemetry.active_short = short_label;
                self.telemetry.checkpoint_signed = signed;
                self.telemetry.params_m = params_m;
                self.telemetry.moe_active = moe_active;
                self.telemetry.moe_status = moe_status;
                self.telemetry.rag_docs = rag_docs;
                self.telemetry.episodic_count = episodic_count;
                self.telemetry.haec_std_mods = haec_std_mods;
                self.telemetry.vram_used_mib = vram_used_mib;
                self.telemetry.vram_total_mib = vram_total_mib;
                self.telemetry.power_w = power_w;
                self.telemetry.temp_c = temp_c;
                self.telemetry.gpu_name = gpu_name;
                self.status_banner = None;
            }
            EngineEvent::RouteSelected {
                session_id,
                msg_id,
                expert_badge,
                k_current,
                entropy,
            } => {
                self.telemetry.phase = EnginePhase::Generating;
                self.telemetry.last_route = expert_badge.clone();
                self.telemetry.k_current = k_current;
                self.telemetry.entropy = entropy;
                if let Some(sess) = self.sessions.iter_mut().find(|s| s.id == session_id)
                    && let Some(msg) = sess.messages.iter_mut().find(|m| m.id == msg_id)
                {
                    msg.expert_badge = expert_badge;
                }
            }
            EngineEvent::StreamUpdate {
                session_id,
                msg_id,
                raw_text,
                k_current,
                mean_k,
                tokens_out,
                tok_per_s,
                entropy,
                elapsed_s,
                thinking_s,
            } => {
                self.telemetry.phase = EnginePhase::Generating;
                self.telemetry.k_current = k_current;
                self.telemetry.tok_per_s = tok_per_s;
                self.telemetry.entropy = entropy;
                if let Some(sess) = self.sessions.iter_mut().find(|s| s.id == session_id)
                    && let Some(msg) = sess.messages.iter_mut().find(|m| m.id == msg_id)
                {
                    msg.raw = raw_text;
                    msg.mean_k = mean_k;
                    msg.tokens_out = tokens_out;
                    msg.tok_per_s = tok_per_s;
                    msg.elapsed_s = elapsed_s;
                    msg.thinking_s = thinking_s;
                    msg.streaming = true;
                    msg.reparse();
                }
            }
            EngineEvent::GenerationDone {
                session_id,
                msg_id,
                raw_text,
                expert_badge,
                auto_repairs,
                mean_k,
                tokens_out,
                tok_per_s,
                entropy,
                elapsed_s,
                thinking_s,
                ccs,
                craving,
                dom_hack,
                vram_used_mib,
                power_w,
                temp_c,
                episodic_count,
            } => {
                self.telemetry.phase = EnginePhase::Ready;
                self.telemetry.last_route = expert_badge.clone();
                self.telemetry.tok_per_s = tok_per_s;
                self.telemetry.entropy = entropy;
                self.telemetry.ccs = ccs;
                self.telemetry.craving = craving;
                self.telemetry.dom_hack = dom_hack;
                self.telemetry.episodic_count = episodic_count;
                if vram_used_mib > 0.0 {
                    self.telemetry.vram_used_mib = vram_used_mib;
                }
                if power_w > 0.0 {
                    self.telemetry.power_w = power_w;
                }
                if temp_c > 0 {
                    self.telemetry.temp_c = temp_c;
                }
                if let Some(sess) = self.sessions.iter_mut().find(|s| s.id == session_id)
                    && let Some(msg) = sess.messages.iter_mut().find(|m| m.id == msg_id)
                {
                    msg.raw = raw_text;
                    msg.expert_badge = expert_badge;
                    msg.auto_repairs = auto_repairs;
                    msg.mean_k = mean_k;
                    msg.tokens_out = tokens_out;
                    msg.tok_per_s = tok_per_s;
                    msg.elapsed_s = elapsed_s;
                    msg.thinking_s = thinking_s;
                    msg.streaming = false;
                    msg.reparse();
                    // Keep `<think>` gracefully collapsed once a visible answer exists (DeepSeek UX),
                    // or keep expanded if the entire reply was inside `<think>`.
                    let has_visible_answer = msg.segments.iter().any(|seg| {
                        matches!(seg, MessageSegment::Text(t) if !t.trim().is_empty())
                            || matches!(seg, MessageSegment::Code { .. })
                    });
                    if has_visible_answer {
                        msg.think_collapsed = true;
                    }
                }
                self.persist_sessions();
            }
            EngineEvent::CodeVerified {
                session_id,
                msg_id,
                code_idx,
                status,
                rustc_calls,
            } => {
                self.telemetry.rustc_calls = rustc_calls;
                if self.telemetry.phase == EnginePhase::Verifying {
                    self.telemetry.phase = EnginePhase::Ready;
                }
                if let Some(sess) = self.sessions.iter_mut().find(|s| s.id == session_id)
                    && let Some(msg) = sess.messages.iter_mut().find(|m| m.id == msg_id)
                {
                    msg.code_verifies.insert(code_idx, status);
                }
                self.persist_sessions();
            }
            EngineEvent::Error { message } => {
                // A failed boot leaves no model to serve, so the top bar must not say ready.
                self.telemetry.phase = if self.telemetry.phase == EnginePhase::Booting {
                    EnginePhase::Error(message.clone())
                } else {
                    EnginePhase::Ready
                };
                self.status_banner = Some(message);
                for sess in &mut self.sessions {
                    for m in &mut sess.messages {
                        if m.streaming {
                            m.streaming = false;
                            m.reparse();
                        }
                    }
                }
            }
        }
    }
}

pub fn short_ckpt_label(name: &str) -> String {
    name.strip_prefix("haec_v2_")
        .or_else(|| name.strip_prefix("haec_"))
        .unwrap_or(name)
        .to_string()
}

pub fn summarize_title(prompt: &str) -> String {
    let cleaned = prompt
        .lines()
        .map(str::trim)
        .find(|l| !l.is_empty())
        .unwrap_or("new chat")
        .to_lowercase();
    let chars: Vec<char> = cleaned.chars().collect();
    if chars.len() <= 34 {
        cleaned
    } else {
        let mut s: String = chars[..33].iter().collect();
        s.push('…');
        s
    }
}

/// Populates a crisp, deterministic conversation scene for headless `--snap` visual verification.
pub fn populate_demo_conversation(s: &mut AppState) {
    s.telemetry = MindTelemetry {
        phase: EnginePhase::Ready,
        active_checkpoint: "haec_v2_m6_final".to_string(),
        active_short: "m6_final".to_string(),
        checkpoint_signed: true,
        params_m: 40.61,
        moe_active: true,
        moe_status: "qwen3.8 4b+9b (max 1)".to_string(),
        last_route: "moe → qwen3.8-9b (9b 69% · oracle 18%) · rust+oracle".to_string(),
        k_current: 8,
        k_max: 8,
        tok_per_s: 42.6,
        entropy: 0.42,
        ccs: 0.78,
        craving: 0.14,
        dom_hack: 0.03,
        vram_used_mib: 6_420.0,
        vram_total_mib: 12_288.0,
        power_w: 88.4,
        temp_c: 55,
        rag_docs: 1_580,
        episodic_count: 14,
        haec_std_mods: 36,
        rustc_calls: 1,
        gpu_name: "rtx 3060".to_string(),
    };
    s.checkpoints = vec![
        CheckpointInfo {
            name: "haec_v2_m6_final".to_string(),
            short_label: "m6_final".to_string(),
            stage: 6,
            step: 192,
            num_params: 40_610_000,
            signed: true,
        },
        CheckpointInfo {
            name: "haec_v2_m4_weaned".to_string(),
            short_label: "m4_weaned".to_string(),
            stage: 4,
            step: 120,
            num_params: 40_610_000,
            signed: true,
        },
        CheckpointInfo {
            name: "haec_v2_m3_rust".to_string(),
            short_label: "m3_rust".to_string(),
            stage: 3,
            step: 80,
            num_params: 40_610_000,
            signed: true,
        },
    ];

    let raw_assistant = "<think>We need a `#![no_std]` binary search over a sorted `&[i32]` returning `i32` (`-1` if not found). Avoid `lo + hi` overflow by computing `lo + (hi - lo) / 2`, check empty slices cleanly, and use zero `unsafe`.</think>\
<retrieve>rust no_std binary_search overflow mid</retrieve>\
<result>[doc 1 | rust_std_slice] Use `lo + (hi - lo) / 2` to compute the midpoint safely without usize overflow. Slices support `.get()` and standard bounds-checked indexing in `#![no_std]`.</result>\
Here is a zero-`unsafe`, overflow-safe `#![no_std]` binary search implementation:\n\n\
<code>pub fn solve(xs: &[i32], target: i32) -> i32 {\n    let mut lo: usize = 0;\n    let mut hi: usize = xs.len();\n    while lo < hi {\n        let mid = lo + (hi - lo) / 2;\n        let v = xs[mid];\n        if v == target {\n            return mid as i32;\n        } else if v < target {\n            lo = mid + 1;\n        } else {\n            hi = mid;\n        }\n    }\n    -1\n}</code>\n\n\
Runs in `O(log n)` time and `O(1)` stack space with no heap allocation.";

    let mut assistant_msg = Message::assistant_complete(
        11,
        raw_assistant.to_string(),
        GenerationMode::DeepThink,
        1.64,
        0.58,
        7.4,
        138,
        42.6,
    );
    assistant_msg.expert_badge = "moe → qwen3.8-9b (9b 69% · oracle 18%) · rust+oracle".to_string();
    // Keep `<think>` expanded in the demo scene so visual verification inspects the thinking drawer.
    assistant_msg.think_collapsed = false;
    assistant_msg.code_verifies.insert(
        0,
        CodeVerifyStatus::Passed {
            compile_ms: 142.0,
            wasm_bytes: 518,
            warnings_clean: true,
            mode: "no_std".to_string(),
            tests_passed: 0,
        },
    );

    let session = Session {
        id: 1,
        title: "write a no_std binary search in…".to_string(),
        messages: vec![
            Message::user(
                10,
                "Write a clean `#![no_std]` Rust function `pub fn solve(xs: &[i32], target: i32) -> i32` that returns the index of `target` in sorted slice `xs` or `-1` if absent. Use zero unsafe.".to_string(),
            ),
            assistant_msg,
        ],
    };
    let older = Session {
        id: 2,
        title: "three mislabeled fruit boxes".to_string(),
        messages: vec![Message::user(
            20,
            "Three boxes are labeled Apples, Oranges, and Mixed...".to_string(),
        )],
    };
    s.sessions = vec![session, older];
    s.active_session_id = 1;
    s.next_id = 30;
    s.inspector_open = true;
}

/// Populates a clean ready empty-state scene for headless `--snap` visual verification.
pub fn populate_demo_empty(s: &mut AppState) {
    s.telemetry.phase = EnginePhase::Ready;
    s.telemetry.moe_active = true;
    s.telemetry.moe_status = "qwen3.8 4b+9b (max 1)".to_string();
    s.telemetry.rag_docs = 1_580;
    s.telemetry.episodic_count = 14;
    s.telemetry.haec_std_mods = 36;
    s.telemetry.vram_used_mib = 2_840.0;
    s.telemetry.power_w = 18.2;
    s.telemetry.temp_c = 41;
    s.checkpoints = vec![
        CheckpointInfo {
            name: "haec_v2_m6_final".to_string(),
            short_label: "m6_final".to_string(),
            stage: 6,
            step: 192,
            num_params: 40_610_000,
            signed: true,
        },
        CheckpointInfo {
            name: "haec_v2_m4_weaned".to_string(),
            short_label: "m4_weaned".to_string(),
            stage: 4,
            step: 120,
            num_params: 40_610_000,
            signed: true,
        },
    ];
}
