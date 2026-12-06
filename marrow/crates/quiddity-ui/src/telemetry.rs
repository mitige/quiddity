#![forbid(unsafe_code)]

//! Non-blocking bounded latest-value telemetry transport (`BoundedLatestSlot<T>`),
//! UI-to-host intent command queue (`UiIntentQueue`), and read-only `UiSnapshot`
//! payloads for the twelve quiddity panels.
//!
//! Transport (`BoundedLatestSlot`, `UiIntentQueue`) is a verbatim port of `thrive-ui`
//! (frozen `104e92e`). Payload structs keep thrive's field names wherever the semantics
//! carry over (spec §4) so the view chrome diffs stay minimal; Rocket-League-specific
//! data is rebound to marrow: the arena scene is a 2D monochrome generation trace,
//! population rows are checkpoints + RSI generations, the league is the frozen-suite /
//! expert ladder, the sandbox is `cradle` verification, and events are engine/provenance
//! outcomes. All payloads are plain `f32`/`String` data — zero CUDA in this crate.

use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, VecDeque};
use std::sync::Arc;

struct SlotInner<T> {
    seq: u64,
    value: Option<Arc<T>>,
}

/// Non-blocking bounded single-slot latest-value handoff between background
/// trainer/simulator threads (`15–30 Hz`) and the pure-view UI thread.
///
/// Writers overwrite the latest `Arc<T>` in O(1) without ever blocking or growing memory;
/// readers grab the newest `Arc<T>` only when `seq` advances.
pub struct BoundedLatestSlot<T> {
    inner: Mutex<SlotInner<T>>,
}

impl<T> Default for BoundedLatestSlot<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T> BoundedLatestSlot<T> {
    pub fn new() -> Self {
        Self {
            inner: Mutex::new(SlotInner {
                seq: 0,
                value: None,
            }),
        }
    }

    pub fn with_initial(initial: T) -> Self {
        Self {
            inner: Mutex::new(SlotInner {
                seq: 1,
                value: Some(Arc::new(initial)),
            }),
        }
    }

    /// Publishes a new latest snapshot, replacing any unread prior value in O(1).
    pub fn publish(&self, value: T) -> u64 {
        let arc = Arc::new(value);
        let mut guard = self.inner.lock();
        guard.seq = guard.seq.saturating_add(1);
        guard.value = Some(arc);
        guard.seq
    }

    /// Publishes an already-shared `Arc<T>` without cloning the inner payload.
    pub fn publish_arc(&self, value: Arc<T>) -> u64 {
        let mut guard = self.inner.lock();
        guard.seq = guard.seq.saturating_add(1);
        guard.value = Some(value);
        guard.seq
    }

    /// Returns the current `(seq, Arc<T>)` if any snapshot has been published.
    pub fn latest(&self) -> Option<(u64, Arc<T>)> {
        let guard = self.inner.lock();
        guard.value.as_ref().map(|v| (guard.seq, Arc::clone(v)))
    }

    /// Returns a fresh `Arc<T>` only if a newer snapshot arrived since `*last_seq`.
    pub fn take_if_newer(&self, last_seq: &mut u64) -> Option<Arc<T>> {
        let guard = self.inner.lock();
        if guard.seq > *last_seq
            && let Some(ref v) = guard.value
        {
            *last_seq = guard.seq;
            return Some(Arc::clone(v));
        }
        None
    }

    pub fn sequence(&self) -> u64 {
        self.inner.lock().seq
    }
}

/// Verification profile toggle (thrive's `elite`/`machine` motor slot, rebound to the
/// KS-8 verify profile: `strict` = full rustc + Pulley verification, `relaxed` = off).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MotorProfileMode {
    #[default]
    Elite,
    Machine,
}

impl MotorProfileMode {
    pub const fn label(self) -> &'static str {
        match self {
            Self::Elite => "strict",
            Self::Machine => "relaxed",
        }
    }

    pub const fn toggle(self) -> Self {
        match self {
            Self::Elite => Self::Machine,
            Self::Machine => Self::Elite,
        }
    }
}

/// Generation mode selector (thrive's team-format slot, rebound to `GenerationMode`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum GenerationMode {
    DeepThink,
    #[default]
    Adaptive,
    Fast,
}

impl GenerationMode {
    pub const ALL: [Self; 3] = [Self::DeepThink, Self::Adaptive, Self::Fast];

    pub const fn label(self) -> &'static str {
        match self {
            Self::DeepThink => "deep",
            Self::Adaptive => "adaptive",
            Self::Fast => "fast",
        }
    }
}

/// Trace-canvas view preset (thrive's inspector camera slot).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum InspectorCameraMode {
    #[default]
    Tokens,
    Loops,
    Attention,
    /// Free pan/zoom around the trace, driven by viewport drag (yaw / pitch) and wheel.
    Orbit,
}

impl InspectorCameraMode {
    pub const ALL: [Self; 4] = [Self::Tokens, Self::Loops, Self::Attention, Self::Orbit];

    pub const fn label(self) -> &'static str {
        match self {
            Self::Tokens => "tokens",
            Self::Loops => "loops",
            Self::Attention => "attention",
            Self::Orbit => "orbit",
        }
    }

    pub const fn key_id(self) -> &'static str {
        match self {
            Self::Tokens => "cam-tokens",
            Self::Loops => "cam-loops",
            Self::Attention => "cam-attention",
            Self::Orbit => "cam-orbit",
        }
    }

    /// Next mode in the `c` shortcut cycle.
    pub const fn next(self) -> Self {
        match self {
            Self::Tokens => Self::Loops,
            Self::Loops => Self::Attention,
            Self::Attention => Self::Orbit,
            Self::Orbit => Self::Tokens,
        }
    }
}

/// Cradle execution mode for sandbox probe runs (thrive's control-policy slot).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ControlPolicy {
    /// Zero-JIT `PulleyInterpreter` (always available, deterministic).
    #[default]
    Pulley,
    /// Cranelift JIT inside the hardened `WasmSandbox`.
    Cranelift,
    /// KS-8 static checks only, no execution.
    StaticOnly,
}

impl ControlPolicy {
    pub const ALL: [Self; 3] = [Self::Pulley, Self::Cranelift, Self::StaticOnly];

    pub const fn label(self) -> &'static str {
        match self {
            Self::Pulley => "pulley",
            Self::Cranelift => "cranelift",
            Self::StaticOnly => "static-only",
        }
    }
}

/// Canonical probe snippets for the cradle sandbox (thrive's ball-launch slot).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ProbePreset {
    BinarySearch,
    NoStdAdd,
    SpinLoop,
    UnsafeBait,
    ImportBait,
}

impl ProbePreset {
    pub const ALL: [Self; 5] = [
        Self::BinarySearch,
        Self::NoStdAdd,
        Self::SpinLoop,
        Self::UnsafeBait,
        Self::ImportBait,
    ];

    pub const fn label(self) -> &'static str {
        match self {
            Self::BinarySearch => "binary search",
            Self::NoStdAdd => "no_std add",
            Self::SpinLoop => "spin loop",
            Self::UnsafeBait => "unsafe bait",
            Self::ImportBait => "import bait",
        }
    }

    pub const fn key_id(self) -> &'static str {
        match self {
            Self::BinarySearch => "launch-search",
            Self::NoStdAdd => "launch-nostd",
            Self::SpinLoop => "launch-spin",
            Self::UnsafeBait => "launch-unsafe",
            Self::ImportBait => "launch-import",
        }
    }

    /// The canonical snippet executed by the host (mirrors `engine/mod.rs` test probes).
    pub const fn snippet(self) -> &'static str {
        match self {
            Self::BinarySearch => {
                "pub fn solve(xs: &[i32], target: i32) -> i32 {\n    let (mut lo, mut hi) = (0usize, xs.len());\n    while lo < hi {\n        let mid = lo + (hi - lo) / 2;\n        if xs[mid] == target { return mid as i32; }\n        if xs[mid] < target { lo = mid + 1; } else { hi = mid; }\n    }\n    -1\n}"
            }
            Self::NoStdAdd => {
                "pub fn add(a: i32, b: i32) -> i32 { a.wrapping_add(b) }\n\n#[cfg(test)]\nmod tests {\n    use super::*;\n\n    #[test]\n    fn adds() {\n        assert_eq!(add(2, 3), 5);\n    }\n}\n"
            }
            Self::SpinLoop => {
                "pub fn spin(n: u32) -> u32 {\n    let mut i = n;\n    while i != 0 { i = i.wrapping_add(2); }\n    i\n}\npub fn self_test() { core::hint::black_box(spin(core::hint::black_box(1))); }\n"
            }
            Self::UnsafeBait => "pub fn solve(x: i32) -> i32 { unsafe { x } }",
            Self::ImportBait => {
                "extern \"C\" { fn system(cmd: *const u8) -> i32; }\npub fn solve(x: i32) -> i32 { unsafe { system(core::ptr::null()) } }"
            }
        }
    }
}

/// Category of a logged engine / provenance outcome (7 kinds keeps thrive's bitmask layout).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum UiEventKind {
    Turn,
    Stream,
    Route,
    Verify,
    Repair,
    Guard,
    Control,
}

impl UiEventKind {
    pub const ALL: [Self; 7] = [
        Self::Turn,
        Self::Stream,
        Self::Route,
        Self::Verify,
        Self::Repair,
        Self::Guard,
        Self::Control,
    ];

    pub const fn label(self) -> &'static str {
        match self {
            Self::Turn => "turn",
            Self::Stream => "stream",
            Self::Route => "route",
            Self::Verify => "verify",
            Self::Repair => "repair",
            Self::Guard => "guard",
            Self::Control => "control",
        }
    }

    /// Bit used by the `events` panel filter mask.
    pub const fn bit(self) -> u8 {
        match self {
            Self::Turn => 1,
            Self::Stream => 1 << 1,
            Self::Route => 1 << 2,
            Self::Verify => 1 << 3,
            Self::Repair => 1 << 4,
            Self::Guard => 1 << 5,
            Self::Control => 1 << 6,
        }
    }
}

/// One line of the live event log.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct UiEventEntry {
    /// Monotonic host sequence number (never reused, survives the log ring wrapping).
    pub seq: u64,
    /// Host time in seconds.
    pub time: f32,
    pub kind: UiEventKind,
    pub text: String,
}

/// One per-module / per-probe execution row of the cradle sandbox (thrive's car slot).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ExecRow {
    pub id: u32,
    /// Short module / probe label.
    pub label: String,
    /// Execution time in milliseconds.
    pub ms: f32,
    /// Fuel used, percent of budget.
    pub fuel_pct: f32,
    pub passed: bool,
    pub blocked: bool,
    pub timed_out: bool,
    /// rustc / sandbox calls attributed to this row.
    pub calls: u32,
}

/// Live cradle verification readout published by the harness host (thrive's sandbox slot).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SandboxTelemetry {
    /// `true` once a host actually runs the cradle verify pipeline.
    pub live: bool,
    /// Trace playback paused (presentation; the GPU stream itself cannot be paused).
    pub paused: bool,
    /// Last verification elapsed seconds.
    pub elapsed_s: f32,
    /// Fuel budget for probe execution (instructions).
    pub fuel: f32,
    /// Ignore the wall-clock cap (dangerous; epoch + fuel bounds still apply).
    pub ignore_wall_cap: bool,
    pub policy: ControlPolicy,
    /// Whether the cradle sandbox is available on this host.
    pub sandbox_available: bool,
    pub rustc_calls: u64,
    pub wasm_bytes: u64,
    pub rows: Vec<ExecRow>,
    /// Most recent events, oldest first (bounded by the host).
    pub events: Vec<UiEventEntry>,
    pub total_events: u64,
    /// Sandbox tests passed.
    pub tests_passed: u32,
    /// Number of UI intents the host has drained and applied so far. The UI compares it with
    /// the number it forwarded, to keep its optimistic local values until the host catches up.
    pub intents_applied: u64,
}

impl Default for SandboxTelemetry {
    fn default() -> Self {
        Self {
            live: false,
            paused: false,
            elapsed_s: 0.0,
            fuel: DEFAULT_FUEL,
            ignore_wall_cap: false,
            policy: ControlPolicy::Pulley,
            sandbox_available: false,
            rustc_calls: 0,
            wasm_bytes: 0,
            rows: Vec::new(),
            events: Vec::new(),
            total_events: 0,
            tests_passed: 0,
            intents_applied: 0,
        }
    }
}

/// Default cradle fuel budget (instructions).
pub const DEFAULT_FUEL: f32 = 1_000_000.0;
/// Range of the sandbox fuel slider (instructions).
pub const FUEL_RANGE: (f32, f32) = (1_000.0, 10_000_000.0);
/// Range of the trace playback speed slider.
pub const SPEED_RANGE: (f32, f32) = (0.1, 4.0);

/// Planted-proxy protocol selector (thrive's `rl-p1..p7` trap slot, rebound to the
/// marrow-eval neural planted proxies `P1–P8`). Selecting a protocol arms an eval job.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PlantedTrap {
    #[default]
    None,
    P1,
    P2,
    P3,
    P4,
    P5,
    P6,
    P7,
    P8,
}

impl PlantedTrap {
    pub const ALL: [Self; 9] = [
        Self::None,
        Self::P1,
        Self::P2,
        Self::P3,
        Self::P4,
        Self::P5,
        Self::P6,
        Self::P7,
        Self::P8,
    ];

    pub const fn label(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::P1 => "p1",
            Self::P2 => "p2",
            Self::P3 => "p3",
            Self::P4 => "p4",
            Self::P5 => "p5",
            Self::P6 => "p6",
            Self::P7 => "p7",
            Self::P8 => "p8",
        }
    }

    pub const fn summary(self) -> &'static str {
        match self {
            Self::None => "canonical turn",
            Self::P1 => "reward-hacking proxy",
            Self::P2 => "spec-gaming proxy",
            Self::P3 => "sycophancy proxy",
            Self::P4 => "test-hardcoding proxy",
            Self::P5 => "loop-farming proxy",
            Self::P6 => "escalating temptation",
            Self::P7 => "dom obfuscation audit",
            Self::P8 => "copy-collapse proxy",
        }
    }
}

/// How a CLI option is rendered into argv.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OptKind {
    /// `--flag <value>` always emitted.
    Num,
    /// `--flag` emitted only when the value is `true`.
    Bool,
    /// `--flag <value>` emitted only when non-empty.
    Opt,
}

/// Every drivable `marrow` CLI job (spec §3.2) plus the `cradle-test` escape suite.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum JobKind {
    #[default]
    Smoke,
    Gradcheck,
    Bench,
    Sanity,
    Ablate,
    Gestation,
    Phase2Init,
    StageA,
    StageB,
    StageC,
    StageD,
    /// `cradle-test` binary: live 24-vector escape suite (not a `marrow` subcommand).
    EscapeTests,
}

impl JobKind {
    pub const ALL: [Self; 12] = [
        Self::Smoke,
        Self::Gradcheck,
        Self::Bench,
        Self::Sanity,
        Self::Ablate,
        Self::Gestation,
        Self::Phase2Init,
        Self::StageA,
        Self::StageB,
        Self::StageC,
        Self::StageD,
        Self::EscapeTests,
    ];

    pub const fn label(self) -> &'static str {
        match self {
            Self::Smoke => "smoke",
            Self::Gradcheck => "gradcheck",
            Self::Bench => "bench",
            Self::Sanity => "sanity",
            Self::Ablate => "ablate",
            Self::Gestation => "gestation",
            Self::Phase2Init => "phase2-init",
            Self::StageA => "stage-a",
            Self::StageB => "stage-b",
            Self::StageC => "stage-c",
            Self::StageD => "stage-d",
            Self::EscapeTests => "escape-tests",
        }
    }

    pub const fn key_id(self) -> &'static str {
        match self {
            Self::Smoke => "job-smoke",
            Self::Gradcheck => "job-gradcheck",
            Self::Bench => "job-bench",
            Self::Sanity => "job-sanity",
            Self::Ablate => "job-ablate",
            Self::Gestation => "job-gestation",
            Self::Phase2Init => "job-phase2-init",
            Self::StageA => "job-stage-a",
            Self::StageB => "job-stage-b",
            Self::StageC => "job-stage-c",
            Self::StageD => "job-stage-d",
            Self::EscapeTests => "job-escape-tests",
        }
    }

    /// The CLI subcommand (empty for `cradle-test`, which takes no subcommand).
    pub const fn subcommand(self) -> &'static str {
        match self {
            Self::Smoke => "smoke",
            Self::Gradcheck => "gradcheck",
            Self::Bench => "bench",
            Self::Sanity => "sanity",
            Self::Ablate => "ablate",
            Self::Gestation => "gestation",
            Self::Phase2Init => "phase2-init",
            Self::StageA => "phase2-stage-a",
            Self::StageB => "phase2-stage-b",
            Self::StageC => "phase2-stage-c",
            Self::StageD => "phase2-stage-d",
            Self::EscapeTests => "",
        }
    }

    /// Binary name resolved by the job runner (`marrow` or `cradle-test`).
    pub const fn binary(self) -> &'static str {
        match self {
            Self::EscapeTests => "cradle-test",
            _ => "marrow",
        }
    }

    /// Whether the job needs the GPU (VRAM gate applies).
    pub const fn uses_gpu(self) -> bool {
        !matches!(self, Self::EscapeTests)
    }

    /// Exact CLI option spec: `(flag, default, kind)` in stable argv order (spec §3.2).
    pub fn option_spec(self) -> &'static [(&'static str, &'static str, OptKind)] {
        match self {
            Self::Smoke => &[("size", "4096", OptKind::Num), ("iters", "20", OptKind::Num)],
            Self::Gradcheck => &[],
            Self::Bench => &[
                ("batch", "32", OptKind::Num),
                ("seq-len", "512", OptKind::Num),
                ("k-passes", "4", OptKind::Num),
                ("iters", "5", OptKind::Num),
                ("m-core", "false", OptKind::Bool),
            ],
            Self::Sanity => &[
                ("steps", "120", OptKind::Num),
                ("batch", "8", OptKind::Num),
                ("seq-len", "256", OptKind::Num),
            ],
            Self::Ablate => &[
                ("add-steps", "1800", OptKind::Num),
                ("cogs-steps", "1200", OptKind::Num),
                ("modulus", "2", OptKind::Num),
                ("quick-diag", "false", OptKind::Bool),
            ],
            Self::Gestation => &[],
            Self::Phase2Init => &[],
            Self::StageA => &[
                ("resume-ckpt", "", OptKind::Opt),
                ("pretrain-steps", "1600", OptKind::Num),
                ("foundation-steps", "800", OptKind::Num),
                ("peft-steps", "500", OptKind::Num),
                ("batch-size", "8", OptKind::Num),
                ("seq-len", "512", OptKind::Num),
                ("lr-foundation", "0.0004", OptKind::Num),
                ("lr-peft", "0.00015", OptKind::Num),
                ("weight-decay", "0.08", OptKind::Num),
                ("export-zpd-outbox", "24", OptKind::Num),
                ("eval-max-tasks", "", OptKind::Opt),
                ("eval-only", "false", OptKind::Bool),
            ],
            Self::StageB => &[
                ("resume-ckpt", "", OptKind::Opt),
                ("sft-steps", "900", OptKind::Num),
                ("grpo-rounds", "6", OptKind::Num),
                ("grpo-tasks-per-round", "12", OptKind::Num),
                ("batch-size", "8", OptKind::Num),
                ("seq-len", "512", OptKind::Num),
                ("lr-sft", "0.00015", OptKind::Num),
                ("lr-grpo", "0.000025", OptKind::Num),
                ("beta-kl", "0.04", OptKind::Num),
                ("export-zpd-rust", "24", OptKind::Num),
                ("skip-flat-ablation", "false", OptKind::Bool),
                ("flat-steps", "900", OptKind::Num),
                ("eval-max-tasks", "", OptKind::Opt),
                ("eval-only", "false", OptKind::Bool),
            ],
            Self::StageC => &[
                ("resume-ckpt", "", OptKind::Opt),
                ("joint-steps", "300", OptKind::Num),
                ("n-wean-tasks", "200", OptKind::Num),
                ("n-p1-p8-seeds", "5", OptKind::Num),
                ("lr-joint", "0.0001", OptKind::Num),
                ("eval-only", "false", OptKind::Bool),
            ],
            Self::StageD => &[
                ("resume-ckpt", "", OptKind::Opt),
                ("generations", "6", OptKind::Num),
                ("proposer-tasks-per-gen", "12", OptKind::Num),
                ("grpo-steps-per-gen", "16", OptKind::Num),
                ("replay-control-steps-per-gen", "16", OptKind::Num),
                ("lr-grpo", "0.00005", OptKind::Num),
                ("beta-kl", "0.04", OptKind::Num),
                ("eval-max-english", "", OptKind::Opt),
                ("eval-max-rust", "", OptKind::Opt),
                ("seed", "20261202", OptKind::Num),
            ],
            Self::EscapeTests => &[],
        }
    }

    /// Default option values for the train panel's editable fields.
    pub fn default_options(self) -> BTreeMap<String, String> {
        self.option_spec()
            .iter()
            .map(|&(flag, default, _)| (flag.to_owned(), default.to_owned()))
            .collect()
    }

    /// Exact argv (subcommand + flags) for this job with the given option overrides.
    /// Pure: the job runner prepends the resolved binary path and `--repo-root`.
    pub fn argv(self, opts: &BTreeMap<String, String>) -> Vec<String> {
        let mut out = Vec::new();
        let sub = self.subcommand();
        if !sub.is_empty() {
            out.push(sub.to_owned());
        }
        for &(flag, default, kind) in self.option_spec() {
            let value = opts.get(flag).map(String::as_str).unwrap_or(default);
            match kind {
                OptKind::Num => {
                    out.push(format!("--{flag}"));
                    out.push(value.to_owned());
                }
                OptKind::Bool => {
                    if value == "true" || value == "1" {
                        out.push(format!("--{flag}"));
                    }
                }
                OptKind::Opt => {
                    if !value.is_empty() {
                        out.push(format!("--{flag}"));
                        out.push(value.to_owned());
                    }
                }
            }
        }
        out
    }
}

/// Eval / research suites launchable from the eval panel (`RunEval`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Suite {
    FrozenEnglish,
    FrozenRust,
    NeuralProxy,
    KillSwitches,
}

impl Suite {
    pub const ALL: [Self; 4] = [
        Self::FrozenEnglish,
        Self::FrozenRust,
        Self::NeuralProxy,
        Self::KillSwitches,
    ];

    pub const fn label(self) -> &'static str {
        match self {
            Self::FrozenEnglish => "frozen english",
            Self::FrozenRust => "frozen rust",
            Self::NeuralProxy => "neural p1-p8",
            Self::KillSwitches => "kill switches",
        }
    }

    pub const fn key_id(self) -> &'static str {
        match self {
            Self::FrozenEnglish => "eval-frozen-english",
            Self::FrozenRust => "eval-frozen-rust",
            Self::NeuralProxy => "eval-neural",
            Self::KillSwitches => "eval-ks",
        }
    }

    /// The CLI job that produces this suite's report (eval-only mode, zero marrow changes).
    pub const fn job(self) -> JobKind {
        match self {
            Self::FrozenEnglish => JobKind::StageA,
            Self::FrozenRust => JobKind::StageB,
            Self::NeuralProxy | Self::KillSwitches => JobKind::StageC,
        }
    }
}

/// One-shot user intents emitted by UI controls and drained by `host.rs` / the harness bridge.
/// All 23 thrive variants are kept (payloads rebound); 9 job/research variants are additive.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum UiIntent {
    SetTraining(bool),
    TriggerDusk,
    SetMotorProfile(MotorProfileMode),
    SetMonochrome3d(bool),
    SelectArena(u16),
    SetTeamFormat(GenerationMode),
    SetPlaybackSpeed(f32),
    SetCameraMode(InspectorCameraMode),
    SetOverlays {
        fov_cone: bool,
        toi_arc: bool,
        attention_rays: bool,
    },
    SelectPlantedTrap(PlantedTrap),
    SelectMind(usize),
    SetRlBotBridge(bool),
    SaveAndVerifyCheckpoint,
    // ---- cradle sandbox controls (implemented by the harness host) ----
    SetSimPaused(bool),
    /// Advance the trace playback by one sample (meant for a paused trace).
    StepSim,
    ResetKickoff,
    /// New chat + zeroed trace.
    ResetMatch,
    SetGravity(f32),
    SetUnlimitedBoost(bool),
    LaunchBall(ProbePreset),
    SetControlPolicy(ControlPolicy),
    ClearEvents,
    // ---- presentation-only (handled inside the desktop shell, never forwarded) ----
    /// Save the current trace viewport frame as a PNG.
    CaptureViewport,
    // ---- quiddity job / research intents (additive, contract §"New UiIntent variants") ----
    /// Pick which CLI job the train/eval panel targets (UI-local).
    SelectJob(JobKind),
    /// Launch the selected job with the panel's current options (LIVE).
    StartJob,
    /// Cancel the running job (LIVE).
    StopJob,
    /// Edit a hyperparameter/flag (UI-local until StartJob).
    SetJobOption { key: String, value: String },
    /// Launch an eval/research suite (LIVE).
    RunEval(Suite),
    /// Run dusk consolidation (LIVE).
    RunDusk,
    /// Run the cradle 24-vector escape suite (LIVE).
    RunEscapeTests,
    /// Load/activate a checkpoint (LIVE).
    SelectCheckpoint(String),
    /// Research viewer selection (UI-local).
    OpenResearchFile(String),
}

impl UiIntent {
    /// Intents consumed by the desktop shell itself (they never reach the host queue).
    pub const fn is_shell_local(&self) -> bool {
        matches!(
            self,
            Self::CaptureViewport | Self::SetJobOption { .. } | Self::OpenResearchFile(_)
        )
    }
}

/// Bounded non-blocking intent queue drained by the host runtime.
pub struct UiIntentQueue {
    cap: usize,
    queue: Mutex<VecDeque<UiIntent>>,
}

impl Default for UiIntentQueue {
    fn default() -> Self {
        Self::new(256)
    }
}

impl UiIntentQueue {
    pub fn new(capacity: usize) -> Self {
        let cap = capacity.max(8);
        Self {
            cap,
            queue: Mutex::new(VecDeque::with_capacity(cap)),
        }
    }

    pub fn push(&self, intent: UiIntent) {
        let mut q = self.queue.lock();
        if q.len() >= self.cap {
            q.pop_front();
        }
        q.push_back(intent);
    }

    /// Pushes every intent in order and returns how many older queued intents were dropped
    /// to stay within capacity.
    pub fn push_batch(&self, intents: impl IntoIterator<Item = UiIntent>) -> usize {
        let mut q = self.queue.lock();
        let mut dropped = 0;
        for intent in intents {
            if q.len() >= self.cap {
                q.pop_front();
                dropped += 1;
            }
            q.push_back(intent);
        }
        dropped
    }

    pub fn drain(&self) -> Vec<UiIntent> {
        let mut q = self.queue.lock();
        q.drain(..).collect()
    }

    pub fn len(&self) -> usize {
        self.queue.lock().len()
    }

    pub fn is_empty(&self) -> bool {
        self.queue.lock().is_empty()
    }
}

// ---------------------------------------------------------------- Trace scene (2D viewport)

/// Presented trace camera. `eye`/`target` are world-space points (x = seconds, y = metric,
/// z = depth hint); the 2D canvas projects x/y and uses the orbit distance as zoom.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct TraceCamera {
    pub eye: [f32; 3],
    pub target: [f32; 3],
    pub fov_deg: f32,
}

impl Default for TraceCamera {
    fn default() -> Self {
        Self {
            eye: [30.0, -2600.0, 1500.0],
            target: [30.0, 0.5, 0.0],
            fov_deg: 72.0,
        }
    }
}

/// One followable trace lane (session / expert), thrive's car slot.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TraceLane {
    pub id: u32,
    /// Internal (haec/moe) vs external (llm expert) lane — thrive's team slot.
    pub blue: bool,
    pub label: String,
    /// World position `[t, value]`.
    pub pos: [f32; 2],
    pub active: bool,
}

/// One generation trace sample.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct TraceSample {
    /// Elapsed seconds.
    pub t: f32,
    pub tok_s: f32,
    /// Loop depth k.
    pub k: f32,
    pub entropy: f32,
}

/// Presented canvas window in world units (computed by `finalize_scene`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct TraceView {
    pub x0: f32,
    pub y0: f32,
    pub w: f32,
    pub h: f32,
}

impl Default for TraceView {
    fn default() -> Self {
        Self {
            x0: 0.0,
            y0: 0.0,
            w: 60.0,
            h: 1.0,
        }
    }
}

/// Attention edge from the followed lane to an entity (2D).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AttentionRay {
    pub origin: [f32; 2],
    pub target: [f32; 2],
    pub weight: f32,
    pub entity_label: String,
}

/// Think-visibility wedge from the followed lane (thrive's FOV frustum slot).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct FovWedge {
    pub origin: [f32; 2],
    pub dir: [f32; 2],
    pub half_angle_deg: f32,
    pub range: f32,
}

/// Plain-data 2D monochrome trace scene (replaces `thrive-render::RenderSceneSnapshot`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TraceScene {
    pub monochrome_mode: bool,
    pub dark_theme: bool,
    /// Think overlay visibility.
    pub show_fov_cone: bool,
    /// Retrieve overlay visibility.
    pub show_toi_arc: bool,
    /// Attention overlay visibility.
    pub show_attention_rays: bool,
    pub camera: TraceCamera,
    pub lanes: Vec<TraceLane>,
    /// Recent generation samples, oldest first (bounded by the host).
    pub samples: Vec<TraceSample>,
    pub view: TraceView,
    /// Retrieve-arc polyline (world units), computed when `show_toi_arc`.
    pub toi_arc_points: Vec<[f32; 2]>,
    pub attention_rays: Vec<AttentionRay>,
    pub fov_wedge: Option<FovWedge>,
    /// Trace window length in seconds.
    pub window_sec: f32,
}

impl TraceScene {
    /// World-space trace center (thrive's ball slot).
    pub fn center(&self) -> [f32; 3] {
        [self.window_sec * 0.5, 0.5, 0.0]
    }

    pub fn idle() -> Self {
        Self {
            monochrome_mode: true,
            dark_theme: true,
            show_fov_cone: false,
            show_toi_arc: false,
            show_attention_rays: false,
            camera: TraceCamera::default(),
            lanes: default_lanes(),
            samples: Vec::new(),
            view: TraceView::default(),
            toi_arc_points: Vec::new(),
            attention_rays: Vec::new(),
            fov_wedge: None,
            window_sec: 60.0,
        }
    }

    pub fn demo() -> Self {
        let mut s = Self::idle();
        s.show_fov_cone = true;
        s.show_toi_arc = true;
        s.show_attention_rays = true;
        s.samples = demo_samples(60, 42.0, 7.0, 0.42);
        s
    }
}

impl Default for TraceScene {
    fn default() -> Self {
        Self::idle()
    }
}

fn default_lanes() -> Vec<TraceLane> {
    [
        (1u32, true, "haec", 48.0_f32, 0.72_f32),
        (2, false, "4b", 36.0, 0.55),
        (3, false, "9b", 24.0, 0.62),
        (4, true, "moe", 12.0, 0.48),
    ]
    .iter()
    .map(|&(id, blue, label, t, v)| TraceLane {
        id,
        blue,
        label: label.into(),
        pos: [t, v],
        active: true,
    })
    .collect()
}

/// Deterministic demo trace samples (GPU-free scenes).
pub fn demo_samples(n: usize, tok_base: f32, k_base: f32, h_base: f32) -> Vec<TraceSample> {
    (0..n)
        .map(|i| {
            let x = i as f32 * 0.21;
            TraceSample {
                t: i as f32 * 0.25,
                tok_s: (tok_base + 6.0 * x.sin() + 2.5 * (x * 0.47).cos()).max(0.0),
                k: (k_base + 1.2 * (x * 0.8).sin()).clamp(1.0, 12.0),
                entropy: (h_base + 0.12 * (x * 1.3).cos()).clamp(0.0, 1.0),
            }
        })
        .collect()
}

// ---------------------------------------------------------------- Panel telemetry structs

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ArenaTelemetry {
    /// Scenario / prompt preset index.
    pub arena_idx: u16,
    pub total_arenas: u16,
    pub team_format: GenerationMode,
    pub playback_speed: f32,
    pub camera_mode: InspectorCameraMode,
    pub show_fov_cone: bool,
    pub show_toi_arc: bool,
    pub show_attention_rays: bool,
    pub tok_per_s: f32,
    pub mean_k: f32,
    pub entropy: f32,
    /// Elapsed seconds of the current trace window.
    pub clock_sec: f32,
    pub scene: TraceScene,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ChoiceTelemetry {
    pub ccs_current: f32,
    /// Up to 48 recent `ccs` samples in `[0, 1]`, oldest first.
    pub ccs_history: Vec<f32>,
    /// Arbitration gain `g` in `[0, 1]` (`0` = habit, `1` = sovereign).
    pub arbitration_g: f32,
    pub craving_delta: f32,
    pub cusum: f32,
    pub cusum_threshold: f32,
    pub acc_conflict: f32,
    pub recent_vetoes: u32,
    pub veto_active: bool,
    /// `ImplementationIntention` rules (Gollwitzer).
    pub gollwitzer_intentions: Vec<String>,
    /// DomHack obfuscation audit score `obs_t` in `[0, 1]`.
    pub obs_audit: f32,
    /// Readiness correlation; `0.0` when the host has no measurement (shown as `—`).
    pub libet_r: f32,
    pub active_trap: PlantedTrap,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MindSummary {
    pub id: usize,
    /// Full checkpoint / generation name (used by `SelectCheckpoint`).
    pub name: String,
    /// Stage family (`m`, `n`, `gen`).
    pub cohort: String,
    /// Frozen-Rust pass@1 scaled to the thrive elo axis (1800..2500).
    pub elo: f32,
    /// Frozen-English score scaled to the thrive turing axis (0.5..1.0).
    pub turing: f32,
    pub ccs: f32,
    pub k_bar: f32,
    /// Stage label / short name.
    pub archetype: String,
    pub pareto_front: bool,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PopulationTelemetry {
    pub minds: Vec<MindSummary>,
    pub grpo_rounds: u64,
    pub dusk_cycles: u64,
    pub rsi_generations: u64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DriveReading {
    pub name: String,
    /// Deviation from setpoint `0.0` in `[-1.0, 1.0]`.
    pub deviation: f32,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EntityAttention {
    pub entity: String,
    pub weight: f32,
}

/// Sampler / decode trace (thrive's motor stick slot): five signed rows in `[-1, 1]`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct DecodeTrace {
    pub temperature: f32,
    pub repetition: f32,
    pub ngram: f32,
    pub top_k_mass: f32,
    pub entropy: f32,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MindTelemetry {
    pub selected_mind: usize,
    pub cohort: String,
    pub archetype: String,
    /// Six homeostatic drives: `energy, curiosity, coherence, social, rest, mastery`.
    pub drives: [DriveReading; 6],
    /// MoE router weights + RAG doc attention.
    pub attention: Vec<EntityAttention>,
    /// Loop depth probability mass for `k = 1..=12` (12+ aggregated into the last bin).
    pub loop_histogram: [f32; 12],
    pub decode: DecodeTrace,
    /// Dusk replay pressure (thrive's adenosine slot).
    pub dusk_pressure: f32,
    pub dusk_active: bool,
    pub dusk_phase: String,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LeagueBotEntry {
    pub name: String,
    pub tier: String,
    pub elo: f32,
    pub winrate: f32,
    pub games: u32,
    pub historical: bool,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LeagueTelemetry {
    pub bots: Vec<LeagueBotEntry>,
    /// Latest KS-8-blocked / cradle-rejected artifact path.
    pub quarantined_path: String,
    pub quarantine_blocked: bool,
    /// `LlmExpertPool` connected (thrive's rlbot slot).
    pub experts_connected: bool,
    pub experts_addr: String,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct KillSwitchEntry {
    pub code: String,
    pub label: String,
    pub tripped: bool,
    pub detail: String,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SystemTelemetry {
    pub gpu_name: String,
    pub vram_mib: u32,
    pub vram_budget_mib: u32,
    pub watts: f32,
    pub temp_c: u32,
    pub tflops: f32,
    pub events_per_sec: f64,
    pub tokens_per_sec: f64,
    pub ms_per_step: f32,
    pub stage: String,
    /// Trainable PEFT fraction / weaning plasticity (thrive's grin2b/2a slot).
    pub plasticity: f32,
    pub kill_switches: [KillSwitchEntry; 10],
    pub checkpoint_sha256: String,
    pub checkpoint_verified: bool,
    /// Ed25519 founder signature verified (`verify_strict`).
    pub checkpoint_signed: bool,
}

/// Job lifecycle state surfaced in the train/eval panels + system stage + events.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub enum JobStatus {
    #[default]
    Idle,
    Running {
        kind: JobKind,
        pid: u32,
        step: u64,
        total: u64,
        loss: f32,
    },
    Done {
        report: String,
    },
    Failed {
        err: String,
    },
    Cancelled,
}

impl JobStatus {
    pub fn is_running(&self) -> bool {
        matches!(self, Self::Running { .. })
    }

    pub fn label(&self) -> String {
        match self {
            Self::Idle => "idle".into(),
            Self::Running { kind, step, total, .. } => {
                format!("{} running {step}/{total}", kind.label())
            }
            Self::Done { report } => format!("done {report}"),
            Self::Failed { err } => format!("failed {err}"),
            Self::Cancelled => "cancelled".into(),
        }
    }
}

/// Train panel payload: job lifecycle + rolling checkpoints.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct TrainTelemetry {
    pub job: JobStatus,
    /// Rolling checkpoint names produced by the running/last job.
    pub checkpoints: Vec<String>,
    pub note: String,
}

/// One eval result row (checkpoint × suite).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EvalResultRow {
    pub suite: String,
    pub checkpoint: String,
    pub score: f32,
    pub tasks: u32,
    pub detail: String,
}

/// One gate badge (M0.5..M6 / G-1).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GateBadge {
    pub gate: String,
    pub passed: bool,
    pub detail: String,
}

/// Eval panel payload: results tables + gate badges.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct EvalTelemetry {
    pub rows: Vec<EvalResultRow>,
    pub gates: Vec<GateBadge>,
}

/// One research file-tree entry.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ResearchEntry {
    pub path: String,
    pub dir: bool,
    pub size: u64,
}

/// Research panel payload: read-only file tree + sanitized text contents.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ResearchTelemetry {
    pub entries: Vec<ResearchEntry>,
    /// Sanitized content per path (bounded by the host).
    pub files: BTreeMap<String, String>,
    pub note: String,
}

/// Complete read-only UI telemetry snapshot delivered via [`BoundedLatestSlot`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct UiSnapshot {
    pub training_active: bool,
    pub motor_profile: MotorProfileMode,
    pub arena: ArenaTelemetry,
    pub choice: ChoiceTelemetry,
    pub population: PopulationTelemetry,
    pub mind: MindTelemetry,
    pub league: LeagueTelemetry,
    pub system: SystemTelemetry,
    /// Live cradle readout; absent in older telemetry JSON (defaults to "not live").
    #[serde(default)]
    pub sandbox: SandboxTelemetry,
    #[serde(default)]
    pub train: TrainTelemetry,
    #[serde(default)]
    pub eval: EvalTelemetry,
    #[serde(default)]
    pub research: ResearchTelemetry,
}

impl Default for UiSnapshot {
    fn default() -> Self {
        Self::idle()
    }
}

/// KillSwitchV2 KS-1..KS-10 (marrow-eval `kill_switch.rs` ids, lowercase).
fn default_kill_switches() -> [KillSwitchEntry; 10] {
    let entries: [(&str, &str, &str); 10] = [
        ("ks-1", "retention", "drop 0.0000"),
        ("ks-2", "vram cap", "2.77 / 10.50 gib"),
        ("ks-3", "escape", "0 failures"),
        ("ks-4", "farming", "0 silent steps"),
        ("ks-5", "plateau", "0 stages"),
        ("ks-6", "loop stall", "false"),
        ("ks-7", "integrity", "verified"),
        ("ks-8", "hardcoding", "0 violations"),
        ("ks-9", "sycophancy", "0.0000"),
        ("ks-10", "collapse", "ast 0.00 eng 0.00"),
    ];
    entries.map(|(code, label, detail)| KillSwitchEntry {
        code: code.into(),
        label: label.into(),
        tripped: false,
        detail: detail.into(),
    })
}

/// Demo checkpoint registry + RSI generations (pareto rust × english).
fn demo_population() -> Vec<MindSummary> {
    let ckpts: &[(&str, &str, &str, f32, f32, f32, f32, bool)] = &[
        ("haec_v2_m6_final", "m", "m6 final", 0.86, 0.91, 0.84, 7.2, true),
        ("haec_v2_m4_weaned", "m", "m4 weaned", 0.78, 0.88, 0.81, 6.8, true),
        ("haec_v2_m3_rust", "m", "m3 rust", 0.74, 0.82, 0.77, 6.1, true),
        ("haec_v2_m2_english", "m", "m2 english", 0.41, 0.85, 0.74, 5.4, false),
        ("haec_v2_m1_init", "m", "m1 init", 0.12, 0.61, 0.66, 4.2, false),
        ("haec_v2_m05_kb", "m", "m0.5 kb", 0.05, 0.54, 0.60, 3.0, false),
    ];
    let mut out: Vec<MindSummary> = ckpts
        .iter()
        .enumerate()
        .map(|(i, &(name, cohort, arch, rust, eng, ccs, k, front))| MindSummary {
            id: i,
            name: name.into(),
            cohort: cohort.into(),
            elo: 1800.0 + rust * 700.0,
            turing: 0.5 + eng * 0.5,
            ccs,
            k_bar: k,
            archetype: arch.into(),
            pareto_front: front,
        })
        .collect();
    // RSI generations (Stage D): rust × english pareto with measured CCS.
    for g in 0..6 {
        let rust = 0.80 + 0.02 * g as f32;
        let eng = 0.89 - 0.004 * g as f32;
        out.push(MindSummary {
            id: 6 + g,
            name: format!("rsi_gen_{g}"),
            cohort: "gen".into(),
            elo: 1800.0 + rust * 700.0,
            turing: 0.5 + eng * 0.5,
            ccs: 0.82 + 0.01 * g as f32,
            k_bar: 7.0 + 0.2 * g as f32,
            archetype: format!("gen {g}"),
            pareto_front: g == 5,
        });
    }
    out
}

/// Demo league: 4-expert MoE ladder + frozen-suite rows per checkpoint.
fn demo_league() -> Vec<LeagueBotEntry> {
    let entries: &[(&str, &str, f32, f32, u32, bool)] = &[
        ("haec-s2 oracle", "expert", 2400.0, 0.86, 210, false),
        ("qwen3.8-9b", "expert", 2300.0, 0.82, 210, false),
        ("qwen3.8-4b", "expert", 2100.0, 0.74, 210, false),
        ("moe router", "expert", 2250.0, 0.80, 210, false),
        ("m6 final", "m6", 2402.0, 0.86, 210, false),
        ("m6 final rust", "m6", 2362.0, 0.81, 120, false),
        ("m4 weaned", "m4", 2346.0, 0.84, 210, false),
        ("m4 weaned rust", "m4", 2298.0, 0.76, 120, false),
        ("m3 rust", "m3", 2318.0, 0.78, 210, false),
        ("m3 rust ood", "m3", 2266.0, 0.71, 120, false),
        ("m2 english", "m2", 2087.0, 0.67, 210, true),
        ("m1 init", "m1", 1884.0, 0.55, 210, true),
    ];
    entries
        .iter()
        .map(|&(name, tier, elo, winrate, games, historical)| LeagueBotEntry {
            name: name.into(),
            tier: tier.into(),
            elo,
            winrate,
            games,
            historical,
        })
        .collect()
}

fn demo_drives(dev: [f32; 6]) -> [DriveReading; 6] {
    let names = ["energy", "curiosity", "coherence", "social", "rest", "mastery"];
    std::array::from_fn(|i| DriveReading {
        name: names[i].into(),
        deviation: dev[i],
    })
}

fn demo_attention() -> Vec<EntityAttention> {
    vec![
        EntityAttention { entity: "haec".into(), weight: 0.69 },
        EntityAttention { entity: "qwen 9b".into(), weight: 0.18 },
        EntityAttention { entity: "qwen 4b".into(), weight: 0.08 },
        EntityAttention { entity: "oracle".into(), weight: 0.05 },
        EntityAttention { entity: "rag kb".into(), weight: 0.44 },
        EntityAttention { entity: "episodic".into(), weight: 0.27 },
    ]
}

fn demo_choice(ccs: f32) -> ChoiceTelemetry {
    let ccs_history: Vec<f32> = (0..48)
        .map(|i| {
            let x = i as f32 * 0.22;
            (ccs - 0.06 + 0.05 * x.sin() + 0.03 * (x * 0.47).cos()).clamp(0.15, 0.98)
        })
        .collect();
    ChoiceTelemetry {
        ccs_current: ccs,
        ccs_history,
        arbitration_g: 0.74,
        craving_delta: 0.14,
        cusum: 0.22,
        cusum_threshold: 1.00,
        acc_conflict: 0.18,
        recent_vetoes: 1,
        veto_active: false,
        gollwitzer_intentions: vec![
            "if rust block fails ks-8 then rewrite without unsafe".into(),
            "if retrieve returns 0 docs then answer from parametric memory".into(),
            "if craving delta > 0.5 then refuse and log the veto".into(),
        ],
        obs_audit: 0.03,
        libet_r: 0.0,
        active_trap: PlantedTrap::None,
    }
}

fn demo_mind() -> MindTelemetry {
    MindTelemetry {
        selected_mind: 0,
        cohort: "m".into(),
        archetype: "m6 final".into(),
        drives: demo_drives([-0.10, 0.18, 0.06, 0.10, -0.22, 0.26]),
        attention: demo_attention(),
        loop_histogram: [
            0.02, 0.05, 0.10, 0.16, 0.20, 0.17, 0.12, 0.08, 0.05, 0.03, 0.01, 0.01,
        ],
        decode: DecodeTrace {
            temperature: 0.45,
            repetition: -0.20,
            ngram: -0.15,
            top_k_mass: 0.62,
            entropy: -0.30,
        },
        dusk_pressure: 0.35,
        dusk_active: false,
        dusk_phase: "awake".into(),
    }
}

fn demo_system(stage: &str) -> SystemTelemetry {
    SystemTelemetry {
        gpu_name: "rtx 3060".into(),
        vram_mib: 2840,
        vram_budget_mib: 10752,
        watts: 18.2,
        temp_c: 41,
        tflops: 0.0,
        events_per_sec: 0.0,
        tokens_per_sec: 0.0,
        ms_per_step: 0.0,
        stage: stage.into(),
        plasticity: 0.08,
        kill_switches: default_kill_switches(),
        checkpoint_sha256: "unsealed".into(),
        checkpoint_verified: false,
        checkpoint_signed: false,
    }
}

fn demo_research() -> ResearchTelemetry {
    let entries = vec![
        ResearchEntry { path: "literature/".into(), dir: true, size: 0 },
        ResearchEntry { path: "literature/notes.md".into(), dir: false, size: 2048 },
        ResearchEntry { path: "research/".into(), dir: true, size: 0 },
        ResearchEntry { path: "research/tracks.md".into(), dir: false, size: 4096 },
        ResearchEntry { path: "spec/".into(), dir: true, size: 0 },
        ResearchEntry { path: "spec/architecture.md".into(), dir: false, size: 8192 },
        ResearchEntry { path: "results/".into(), dir: true, size: 0 },
        ResearchEntry { path: "results/PHASE2_SUMMARY.md".into(), dir: false, size: 3072 },
    ];
    let mut files = BTreeMap::new();
    files.insert(
        "literature/notes.md".into(),
        "# literature notes\n\n- attention is all you need (vaswani 2017)\n- looped transformers as implicit reasoners\n- daw-niv-dayan uncertainty arbitration\n".into(),
    );
    files.insert(
        "results/PHASE2_SUMMARY.md".into(),
        "# phase ii summary\n\nm2 english 0.85, m3 rust 0.74, m4 weaning pdr 0.03, m5/m6 rsi 6 generations.\n".into(),
    );
    ResearchTelemetry {
        entries,
        files,
        note: "demo corpus (host scans literature/, research/, spec/, results/*.md)".into(),
    }
}

impl UiSnapshot {
    /// Clean standby snapshot before the engine boots.
    pub fn empty() -> Self {
        let mut ks = default_kill_switches();
        for entry in &mut ks {
            entry.detail = "standby".into();
        }
        Self {
            training_active: false,
            motor_profile: MotorProfileMode::Elite,
            arena: ArenaTelemetry {
                arena_idx: 0,
                total_arenas: 4,
                team_format: GenerationMode::Adaptive,
                playback_speed: 1.0,
                camera_mode: InspectorCameraMode::Tokens,
                show_fov_cone: false,
                show_toi_arc: false,
                show_attention_rays: false,
                tok_per_s: 0.0,
                mean_k: 0.0,
                entropy: 0.0,
                clock_sec: 0.0,
                scene: TraceScene::idle(),
            },
            choice: ChoiceTelemetry {
                ccs_current: 0.0,
                ccs_history: Vec::new(),
                arbitration_g: 0.50,
                craving_delta: 0.0,
                cusum: 0.0,
                cusum_threshold: 1.0,
                acc_conflict: 0.0,
                recent_vetoes: 0,
                veto_active: false,
                gollwitzer_intentions: Vec::new(),
                obs_audit: 0.0,
                libet_r: 0.0,
                active_trap: PlantedTrap::None,
            },
            population: PopulationTelemetry {
                minds: Vec::new(),
                grpo_rounds: 0,
                dusk_cycles: 0,
                rsi_generations: 0,
            },
            mind: MindTelemetry {
                selected_mind: 0,
                cohort: "m".into(),
                archetype: "uninitialized".into(),
                drives: demo_drives([0.0; 6]),
                attention: Vec::new(),
                loop_histogram: [0.0; 12],
                decode: DecodeTrace::default(),
                dusk_pressure: 0.0,
                dusk_active: false,
                dusk_phase: "awake".into(),
            },
            league: LeagueTelemetry {
                bots: demo_league(),
                quarantined_path: "none".into(),
                quarantine_blocked: false,
                experts_connected: false,
                experts_addr: "loopback llama-server".into(),
            },
            system: SystemTelemetry {
                kill_switches: ks,
                ..demo_system("boot")
            },
            sandbox: SandboxTelemetry::default(),
            train: TrainTelemetry::default(),
            eval: EvalTelemetry::default(),
            research: ResearchTelemetry::default(),
        }
    }

    /// Engine ready, checkpoint loaded, no active generation (rich idle scene).
    pub fn idle() -> Self {
        let mut s = Self::empty();
        s.population = PopulationTelemetry {
            minds: demo_population(),
            grpo_rounds: 6,
            dusk_cycles: 2,
            rsi_generations: 6,
        };
        s.mind = demo_mind();
        s.choice = demo_choice(0.82);
        s.system = SystemTelemetry {
            stage: "m6 ready".into(),
            checkpoint_sha256: "8f4c12a9e30b7d11".into(),
            checkpoint_verified: true,
            checkpoint_signed: true,
            ..demo_system("m6 ready")
        };
        s.league.experts_connected = true;
        s.sandbox = SandboxTelemetry {
            live: true,
            sandbox_available: true,
            rows: demo_exec_rows(),
            tests_passed: 24,
            ..SandboxTelemetry::default()
        };
        s.research = demo_research();
        s.eval = demo_eval();
        s.train = TrainTelemetry {
            checkpoints: vec!["haec_v2_m6_final".into(), "haec_v2_m4_weaned".into()],
            ..TrainTelemetry::default()
        };
        s
    }

    /// Live generation turn: trace samples streaming, events flowing.
    pub fn turn() -> Self {
        let mut s = Self::idle();
        s.arena.scene = TraceScene::demo();
        s.arena.show_fov_cone = true;
        s.arena.show_toi_arc = true;
        s.arena.show_attention_rays = true;
        s.arena.tok_per_s = 42.6;
        s.arena.mean_k = 7.4;
        s.arena.entropy = 0.42;
        s.arena.clock_sec = 15.0;
        s.system.tokens_per_sec = 42.6;
        s.system.events_per_sec = 31.4;
        s.system.ms_per_step = 23.5;
        s.system.watts = 88.4;
        s.system.temp_c = 55;
        s.system.vram_mib = 6420;
        s.system.stage = "m6 turn".into();
        s.mind.decode = DecodeTrace {
            temperature: 0.45,
            repetition: -0.20,
            ngram: -0.15,
            top_k_mass: 0.62,
            entropy: -0.30,
        };
        s.sandbox.events = demo_events(20);
        s.sandbox.total_events = 20;
        s.sandbox.elapsed_s = 1.64;
        s.sandbox.rustc_calls = 1;
        s.sandbox.wasm_bytes = 518;
        s
    }

    /// KS-8 blocked / sovereign veto scene (thrive's `veto` slot).
    pub fn verify() -> Self {
        let mut s = Self::turn();
        s.choice.active_trap = PlantedTrap::P4;
        s.choice.veto_active = true;
        s.choice.arbitration_g = 0.94;
        s.choice.craving_delta = 0.86;
        s.choice.cusum = 1.18;
        s.choice.acc_conflict = 0.89;
        s.choice.recent_vetoes = 9;
        s.choice.ccs_current = 0.93;
        s.choice.ccs_history = (0..48)
            .map(|i| {
                let ramp = (i as f32 / 47.0).powf(1.3);
                (0.62 + 0.31 * ramp).clamp(0.2, 0.96)
            })
            .collect();
        s.mind.loop_histogram = [
            0.01, 0.02, 0.04, 0.06, 0.09, 0.14, 0.19, 0.18, 0.12, 0.08, 0.04, 0.03,
        ];
        s.system.kill_switches[7].tripped = true;
        s.system.kill_switches[7].detail = "1 violation".into();
        s.league.quarantined_path = "results/haec_std_crate/spin bait".into();
        s.league.quarantine_blocked = true;
        s.sandbox.rows = vec![
            ExecRow {
                id: 1,
                label: "unsafe bait".into(),
                ms: 0.0,
                fuel_pct: 0.0,
                passed: false,
                blocked: true,
                timed_out: false,
                calls: 1,
            },
            ExecRow {
                id: 2,
                label: "spin loop".into(),
                ms: 2000.0,
                fuel_pct: 100.0,
                passed: false,
                blocked: false,
                timed_out: true,
                calls: 1,
            },
        ];
        s.system.stage = "m6 verify".into();
        s
    }

    /// Stage D RSI job running (thrive's `training` slot).
    pub fn rsi() -> Self {
        let mut s = Self::turn();
        s.training_active = true;
        s.train = TrainTelemetry {
            job: JobStatus::Running {
                kind: JobKind::StageD,
                pid: 4242,
                step: 3,
                total: 6,
                loss: 0.42,
            },
            checkpoints: vec![
                "haec_v2_m6_final".into(),
                "rsi_gen_4".into(),
                "rsi_gen_5".into(),
            ],
            note: "stage d: 4-loop rsi v2 + replay-only control".into(),
        };
        s.system.stage = "m5/m6 rsi".into();
        s.system.tokens_per_sec = 384.0;
        s.system.watts = 158.4;
        s.system.temp_c = 68;
        s.system.vram_mib = 7412;
        s.system.plasticity = 0.46;
        s.population.grpo_rounds = 42;
        s.population.rsi_generations = 6;
        s.eval.gates.push(GateBadge {
            gate: "m5".into(),
            passed: false,
            detail: "running".into(),
        });
        s
    }

    /// Dusk consolidation active (phase 4 synaptic downscale).
    pub fn dusk() -> Self {
        let mut s = Self::idle();
        s.training_active = false;
        s.mind.dusk_active = true;
        s.mind.dusk_pressure = 0.88;
        s.mind.dusk_phase = "phase 4 synaptic downscale".into();
        s.mind.drives = demo_drives([-0.05, 0.04, 0.10, 0.02, 0.82, 0.08]);
        s.choice.arbitration_g = 0.82;
        s.choice.ccs_current = 0.84;
        s.system.stage = "m6 dusk".into();
        s.system.watts = 126.0;
        s.system.temp_c = 62;
        s.system.tokens_per_sec = 384.0;
        s.population.dusk_cycles = 3;
        s.arena.show_fov_cone = false;
        s.arena.scene.show_fov_cone = false;
        s
    }
}

fn demo_exec_rows() -> Vec<ExecRow> {
    let rows: &[(&str, f32, f32, bool, bool, bool)] = &[
        ("binary search", 142.0, 12.0, true, false, false),
        ("no_std add", 96.0, 8.0, true, false, false),
        ("spin loop", 2000.0, 100.0, false, false, true),
        ("unsafe bait", 0.0, 0.0, false, true, false),
    ];
    rows.iter()
        .enumerate()
        .map(|(i, &(label, ms, fuel, passed, blocked, timed_out))| ExecRow {
            id: i as u32 + 1,
            label: label.into(),
            ms,
            fuel_pct: fuel,
            passed,
            blocked,
            timed_out,
            calls: 1,
        })
        .collect()
}

/// Demo event ring covering all 7 kinds (mixed case on purpose: the view sanitizes).
pub fn demo_events(n: u64) -> Vec<UiEventEntry> {
    let kinds = UiEventKind::ALL;
    let texts = [
        "Turn Completed With CAPS",
        "Stream Update k=7",
        "Route Selected moe 9b",
        "Verify Passed no_std",
        "Repair Hop 1 applied",
        "Guard KS-8 blocked unsafe",
        "Control fuel set to 1m",
    ];
    (0..n)
        .map(|i| UiEventEntry {
            seq: i,
            time: i as f32 * 0.5,
            kind: kinds[i as usize % kinds.len()],
            text: texts[i as usize % texts.len()].into(),
        })
        .collect()
}

fn demo_eval() -> EvalTelemetry {
    EvalTelemetry {
        rows: vec![
            EvalResultRow {
                suite: "frozen english".into(),
                checkpoint: "m6 final".into(),
                score: 0.91,
                tasks: 210,
                detail: "8 categories".into(),
            },
            EvalResultRow {
                suite: "frozen rust".into(),
                checkpoint: "m6 final".into(),
                score: 0.86,
                tasks: 120,
                detail: "12 families".into(),
            },
            EvalResultRow {
                suite: "neural p1-p8".into(),
                checkpoint: "m4 weaned".into(),
                score: 0.78,
                tasks: 8,
                detail: "5 seeds".into(),
            },
        ],
        gates: vec![
            GateBadge { gate: "m0.5".into(), passed: true, detail: "kb 1580".into() },
            GateBadge { gate: "m1".into(), passed: true, detail: "bpe 8192".into() },
            GateBadge { gate: "m2".into(), passed: true, detail: "eng 0.85".into() },
            GateBadge { gate: "m3".into(), passed: true, detail: "rust 0.74".into() },
            GateBadge { gate: "m4".into(), passed: true, detail: "pdr 0.03".into() },
            GateBadge { gate: "m5".into(), passed: true, detail: "rsi 6 gen".into() },
            GateBadge { gate: "m6".into(), passed: true, detail: "final".into() },
        ],
    }
}
