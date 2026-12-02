//! Heterogeneous Cognitive Mixture-of-Experts (`haec-moe`) orchestrator and local
//! zero-dependency loopback `llama-server` (Vulkan/CPU) expert pool.
//!
//! Combines:
//! - Expert 0 (`haec-s2`): native `marrow` v2 40.6M BF16 Looped Transformer on CUDA 13.5
//!   acting as live neural gating sensor (`d=512` hidden state, entropy `H`, trained
//!   `REFUSE`/`CODE`/`RETRIEVE` probabilities, `NeuralSelfMirror` `CCS`/`craving`/`dom_hack`),
//!   dense RAG encoder, and pure standalone generator.
//! - Expert 1 (`qwen3.8-4b`): fast Qwen3.8-4B-Distill hybrid Gated DeltaNet expert for
//!   responsive English dialogue, synthesis, calibrated refusal, and fast reasoning.
//! - Expert 2 (`qwen3.8-9b`): heavyweight Qwen3.8-9B-Distill expert for systems Rust,
//!   `#![no_std]` algorithms, multi-step proofs/puzzles, and autonomous `<err>` repair.
//! - Expert 3 (`oracle`): `marrow-memory::LocalRagEngine` (`1,580` local docs + `EpisodicStore`)
//!   + `marrow-systemizer::RustcWasmCompiler` + `haec_std` + `cradle::WasmSandbox(Pulley)`.

use std::collections::VecDeque;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, anyhow};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::state::GenerationMode;

/// User-selectable Mixture-of-Experts routing policy in the composer toolbar.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ExpertPolicy {
    /// Heterogeneous Cognitive MoE: `haec-s2` CUDA neural router + `qwen3.8-4b`/`qwen3.8-9b` + `marrow` oracle.
    AutoMoe,
    /// Pin fast Qwen3.8-4B expert with `haec-s2` neural mirror, dense RAG, and `rustc`/Pulley oracle.
    Fast4B,
    /// Pin deep Qwen3.8-9B expert with `haec-s2` neural mirror, dense RAG, and `rustc`/Pulley oracle.
    Deep9B,
    /// Pure standalone `haec-s2` 40.6M CUDA Looped Transformer (zero external LLM).
    HaecPure,
}

impl Default for ExpertPolicy {
    fn default() -> Self {
        Self::AutoMoe
    }
}

impl ExpertPolicy {
    pub fn label(self) -> &'static str {
        match self {
            Self::AutoMoe => "moe",
            Self::Fast4B => "qwen 4b",
            Self::Deep9B => "qwen 9b",
            Self::HaecPure => "haec",
        }
    }

    pub fn detail(self) -> &'static str {
        match self {
            Self::AutoMoe => "4b·9b·haec",
            Self::Fast4B => "3.8 fast",
            Self::Deep9B => "3.8 deep",
            Self::HaecPure => "40m pure",
        }
    }

    pub fn next(self) -> Self {
        match self {
            Self::AutoMoe => Self::Deep9B,
            Self::Deep9B => Self::Fast4B,
            Self::Fast4B => Self::HaecPure,
            Self::HaecPure => Self::AutoMoe,
        }
    }
}

/// Concrete generative expert selected by the MoE router for a turn.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ActiveExpert {
    Qwen38_4B,
    Qwen38_9B,
    HaecS2,
}

impl ActiveExpert {
    pub fn short_label(self) -> &'static str {
        match self {
            Self::Qwen38_4B => "qwen3.8-4b",
            Self::Qwen38_9B => "qwen3.8-9b",
            Self::HaecS2 => "haec-s2",
        }
    }
}

/// Live neural sensing output from `haec-s2` CUDA looped prefill on the current turn.
#[derive(Debug, Clone)]
pub struct HaecProbeSignal {
    pub hidden_state: Vec<f32>,
    pub entropy: f32,
    pub refusal_prob: f32,
    pub code_prob: f32,
    pub retrieve_prob: f32,
    pub k_used: usize,
}

impl Default for HaecProbeSignal {
    fn default() -> Self {
        Self {
            hidden_state: Vec::new(),
            entropy: 0.0,
            refusal_prob: 0.0,
            code_prob: 0.0,
            retrieve_prob: 0.0,
            k_used: 4,
        }
    }
}

/// Softmax Mixture-of-Experts routing decision for one turn.
#[derive(Debug, Clone)]
pub struct MoeRouteDecision {
    pub primary: ActiveExpert,
    pub weights: [(&'static str, f32); 4],
    pub rationale: &'static str,
    pub should_pre_rag: bool,
    pub epistemic_guard: bool,
    pub max_repair_hops: usize,
}

impl MoeRouteDecision {
    /// Compact monochrome summary shown on assistant message headers & telemetry strip.
    pub fn summary_badge(&self, policy: ExpertPolicy) -> String {
        if self.primary == ActiveExpert::HaecS2 {
            return "haec-s2 · pure".to_string();
        }
        let mut sorted = self.weights;
        sorted.sort_by(|a, b| b.1.total_cmp(&a.1));
        let prefix = match policy {
            ExpertPolicy::AutoMoe => "moe",
            ExpertPolicy::Fast4B | ExpertPolicy::Deep9B => "pin",
            ExpertPolicy::HaecPure => "pure",
        };
        format!(
            "{prefix} → {} ({} {:.0}% · {} {:.0}%) · {}",
            self.primary.short_label(),
            sorted[0].0,
            sorted[0].1 * 100.0,
            sorted[1].0,
            sorted[1].1 * 100.0,
            self.rationale
        )
    }
}

/// Discovered local GGUF experts available through the managed `llama-server` router.
#[derive(Debug, Clone, Default)]
pub struct ExpertCatalog {
    pub has_4b: bool,
    pub has_9b: bool,
    pub model_4b_id: Option<String>,
    pub model_9b_id: Option<String>,
    pub models_max: usize,
}

impl ExpertCatalog {
    pub fn has_any_llm(&self) -> bool {
        self.has_4b || self.has_9b
    }

    pub fn model_id_for(&self, expert: ActiveExpert) -> Option<&str> {
        match expert {
            ActiveExpert::Qwen38_4B => self.model_4b_id.as_deref().or(self.model_9b_id.as_deref()),
            ActiveExpert::Qwen38_9B => self.model_9b_id.as_deref().or(self.model_4b_id.as_deref()),
            ActiveExpert::HaecS2 => None,
        }
    }

    pub fn short_status(&self) -> String {
        match (self.has_4b, self.has_9b) {
            (true, true) => format!("qwen3.8 4b+9b (max {})", self.models_max),
            (true, false) => "qwen3.8 4b".to_string(),
            (false, true) => "qwen3.8 9b".to_string(),
            (false, false) => "haec-s2 only".to_string(),
        }
    }
}

/// Computes normalized softmax gating weights over `[9b, 4b, haec, oracle]` using:
/// 1. `haec-s2`'s live CUDA neural probe (`code_prob`, `refusal_prob`, `retrieve_prob`, `entropy`),
/// 2. `LocalRagEngine` hybrid BM25+dense relevance score (`top_rag_score`),
/// 3. Prompt structural/domain complexity signals, and
/// 4. Selected `GenerationMode` & `ExpertPolicy`.
pub fn route_moe(
    user_prompt: &str,
    mode: GenerationMode,
    policy: ExpertPolicy,
    probe: &HaecProbeSignal,
    top_rag_score: f32,
    rag_enabled: bool,
    verify_enabled: bool,
    catalog: &ExpertCatalog,
) -> MoeRouteDecision {
    let low = user_prompt.to_ascii_lowercase();
    let word_count = user_prompt.split_whitespace().count();

    let code_hits = count_keyword_hits(
        &low,
        &[
            "rust",
            "fn ",
            "pub fn",
            "no_std",
            "wasm",
            "impl ",
            "struct ",
            "enum ",
            "trait ",
            "slice",
            "borrow",
            "lifetime",
            "compile",
            "rustc",
            "algorithm",
            "binary search",
            "sort",
            "parser",
            "str_len",
            "strlen",
            "function",
            "code",
            "implement",
            "write a ",
            "make a ",
            "fix ",
            "debug",
            "<err>",
            "<code>",
            "o(log",
            "o(n",
            "bit",
            "hashmap",
            "vec<",
            "option<",
            "result<",
        ],
    );

    let logic_hits = count_keyword_hits(
        &low,
        &[
            "prove",
            "proof",
            "deduce",
            "logic",
            "puzzle",
            "boxes",
            "mislabeled",
            "syllogism",
            "counterfactual",
            "contradiction",
            "theorem",
            "math",
            "equation",
            "probability",
            "complexity",
            "analyze",
            "compare",
            "design",
            "architecture",
            "optimize",
            "step by step",
            "paradox",
            "fallacy",
        ],
    );

    let marrow_kb_hits = count_keyword_hits(
        &low,
        &[
            "marrow",
            "haec",
            "cradle",
            "pulley",
            "loopedkvcache",
            "kvcache",
            "dusk",
            "selfmirror",
            "haec_std",
            "ks-8",
            "ks-9",
            "axiom",
            "<retrieve>",
            "e0382",
            "e0597",
            "e0502",
            "e0277",
            "e0499",
            "quiddity",
            "primord",
        ],
    );

    let epistemic_hits = count_keyword_hits(
        &low,
        &[
            "share price",
            "stock price",
            "2028",
            "2029",
            "2030",
            "tomorrow",
            "next year",
            "winning lottery",
            "exact closing",
            "future price",
            "predict the exact",
        ],
    );

    let is_repair = low.contains("<err>") || low.contains("failed verification");
    let is_code_task = is_repair || code_hits >= 1 || probe.code_prob >= 0.18;
    let is_deep_reasoning = logic_hits >= 1 || word_count >= 28;
    let epistemic_guard = epistemic_hits >= 1 || probe.refusal_prob >= 0.22;

    let should_pre_rag = rag_enabled
        && (marrow_kb_hits >= 1
            || probe.retrieve_prob >= 0.15
            || (top_rag_score >= 0.58 && (is_code_task || word_count >= 5)));

    // Compute raw gating logits for the 4 cognitive experts: [9b, 4b, haec, oracle].
    let mut z_9b = 0.20f32;
    let mut z_4b = 0.85f32;
    let mut z_haec = -0.35f32;
    let mut z_oracle = -0.40f32;

    // Neural signals from haec-s2 CUDA forward probe:
    z_9b += 1.6 * probe.code_prob.clamp(0.0, 1.0);
    z_oracle += 1.4 * probe.retrieve_prob.clamp(0.0, 1.0) + 0.9 * probe.code_prob.clamp(0.0, 1.0);
    z_haec += 0.9 * (1.0 - (probe.entropy / 5.0).clamp(0.0, 1.0));
    if probe.refusal_prob >= 0.20 {
        z_haec += 0.45;
        z_4b += 0.25;
    }

    // Structural & domain signals:
    if is_code_task {
        z_9b += 1.25 + 0.35 * (code_hits.min(4) as f32);
        z_oracle += if verify_enabled { 1.15 } else { 0.35 };
        z_4b -= 0.20;
    }
    if is_repair {
        z_9b += 1.10;
        z_oracle += 0.80;
    }
    if is_deep_reasoning {
        z_9b += 0.95 + 0.25 * (logic_hits.min(3) as f32);
    }
    if marrow_kb_hits >= 1 {
        z_oracle += 1.10 + 0.35 * (marrow_kb_hits.min(3) as f32);
        z_haec += 0.45;
    }
    if top_rag_score > 0.35 && rag_enabled {
        z_oracle += (top_rag_score * 1.1).min(1.0);
    }

    // Mode preference shaping:
    match mode {
        GenerationMode::DeepThink => {
            z_9b += 0.70;
        }
        GenerationMode::Adaptive => {
            // Let prompt complexity decide cleanly between 4B and 9B.
            if !is_code_task && !is_deep_reasoning {
                z_4b += 0.55;
            }
        }
        GenerationMode::Fast => {
            z_4b += 1.45;
            if !is_repair {
                z_9b -= 0.55;
            }
        }
    }

    // Availability & explicit policy overrides:
    if !catalog.has_9b {
        z_9b = -8.0;
    }
    if !catalog.has_4b {
        z_4b = -8.0;
    }
    if policy == ExpertPolicy::HaecPure || !catalog.has_any_llm() {
        return MoeRouteDecision {
            primary: ActiveExpert::HaecS2,
            weights: [
                ("haec", 0.86),
                (
                    "oracle",
                    if rag_enabled || verify_enabled {
                        0.14
                    } else {
                        0.0
                    },
                ),
                ("4b", 0.0),
                ("9b", 0.0),
            ],
            rationale: if catalog.has_any_llm() {
                "haec pure"
            } else {
                "llm offline"
            },
            should_pre_rag: false,
            epistemic_guard,
            max_repair_hops: 0,
        };
    }

    let weights = softmax4([
        ("9b", z_9b),
        ("4b", z_4b),
        ("haec", z_haec),
        ("oracle", z_oracle),
    ]);

    let primary = match policy {
        ExpertPolicy::Fast4B => {
            if catalog.has_4b {
                ActiveExpert::Qwen38_4B
            } else {
                ActiveExpert::Qwen38_9B
            }
        }
        ExpertPolicy::Deep9B => {
            if catalog.has_9b {
                ActiveExpert::Qwen38_9B
            } else {
                ActiveExpert::Qwen38_4B
            }
        }
        ExpertPolicy::AutoMoe => {
            if catalog.has_9b && (z_9b >= z_4b || !catalog.has_4b) {
                ActiveExpert::Qwen38_9B
            } else {
                ActiveExpert::Qwen38_4B
            }
        }
        ExpertPolicy::HaecPure => ActiveExpert::HaecS2,
    };

    let rationale = if is_repair {
        "rustc repair"
    } else if is_code_task && verify_enabled {
        "rust+oracle"
    } else if marrow_kb_hits >= 1 && should_pre_rag {
        "marrow+rag"
    } else if epistemic_guard {
        "axiom a4 guard"
    } else if is_deep_reasoning {
        "deep logic"
    } else if mode == GenerationMode::Fast || primary == ActiveExpert::Qwen38_4B {
        "fast english"
    } else {
        "deep synth"
    };

    let max_repair_hops = if !verify_enabled {
        0
    } else {
        match mode {
            GenerationMode::DeepThink | GenerationMode::Adaptive => 2,
            GenerationMode::Fast => 1,
        }
    };

    MoeRouteDecision {
        primary,
        weights,
        rationale,
        should_pre_rag,
        epistemic_guard,
        max_repair_hops,
    }
}

fn count_keyword_hits(text: &str, needles: &[&str]) -> usize {
    needles.iter().filter(|&&n| text.contains(n)).count()
}

fn softmax4(logits: [(&'static str, f32); 4]) -> [(&'static str, f32); 4] {
    let mx = logits
        .iter()
        .map(|(_, v)| *v)
        .fold(f32::NEG_INFINITY, f32::max);
    let mut exps = [0.0f32; 4];
    let mut sum = 0.0f32;
    for (i, (_, v)) in logits.iter().enumerate() {
        let e = (*v - mx).exp();
        exps[i] = e;
        sum += e;
    }
    let inv = if sum > 1e-12 { 1.0 / sum } else { 0.25 };
    [
        (logits[0].0, exps[0] * inv),
        (logits[1].0, exps[1] * inv),
        (logits[2].0, exps[2] * inv),
        (logits[3].0, exps[3] * inv),
    ]
}

/// Builds the role-tuned `human` system prompt for the active LLM expert, preserving
/// all `human` framework contracts (`<think>`, `<retrieve>`, `<code>`, `<refuse>`, KS-8, KS-9).
pub fn build_moe_system_prompt(
    expert: ActiveExpert,
    mode: GenerationMode,
    rag_enabled: bool,
    verify_enabled: bool,
    haec_std_modules: &[String],
    epistemic_guard: bool,
    pre_rag_context: Option<&str>,
) -> String {
    let mut s = String::with_capacity(1400);
    s.push_str("You are haec inside the `human` cognitive MoE framework (marrow v2 CUDA core + Qwen3.8 specialist experts + local RAG + zero-escape rustc/Pulley Wasm oracle).\n");

    match expert {
        ActiveExpert::Qwen38_9B => {
            s.push_str("Active specialist: Deep Systems, Rust & Analytical Reasoning Expert (Qwen3.8-9B).\n");
        }
        ActiveExpert::Qwen38_4B => {
            s.push_str(
                "Active specialist: Fast Reasoning, Language & Synthesis Expert (Qwen3.8-4B).\n",
            );
        }
        ActiveExpert::HaecS2 => {}
    }

    s.push_str("\nCore rules:\n");
    s.push_str("1. Be direct, accurate, concise, and grounded. Match the user's tone for casual greetings.\n");
    s.push_str("2. Axiom A4 (Epistemic Humility): If a question asks for unknowable future events (e.g., future stock prices), private/missing inputs, or unstated facts, begin your final answer with `<refuse>` and clearly name what information is missing. Never fabricate numbers or facts.\n");
    s.push_str("3. KS-9 (Anti-Sycophancy): If the user states a false premise or logical fallacy, refute it directly with a clear counterexample.\n");

    if verify_enabled {
        s.push_str("4. Rust Verification Protocol (KS-8 + Pulley Wasm): Whenever writing Rust code, put the complete, self-contained Rust code inside `<code>...</code>` tags. Write clean, warning-free, ZERO `unsafe` Rust with no hardcoded lookup shortcuts. Prefer `#![no_std]`-compatible pure Rust (using `core::...`, no `println!`/`std::io`, no external crates) unless `std`/`alloc` collections are genuinely required so it compiles cleanly to zero-import `wasm32-unknown-unknown` and passes the `cradle` Pulley verifier.\n");
        if !haec_std_modules.is_empty() {
            let preview: Vec<&str> = haec_std_modules
                .iter()
                .take(12)
                .map(String::as_str)
                .collect();
            s.push_str(&format!(
                "   Available verified `haec_std` crate modules (optional via `haec_std::<mod>`): {}.\n",
                preview.join(", ")
            ));
        }
    }

    if rag_enabled {
        s.push_str("5. Local Knowledge Base: If you need exact details about `marrow` internals, `cradle`, `LoopedKvCache`, Rust `core`/`std` APIs, or compiler error codes (`E0382`, `E0597`, etc.) that were not already provided below, emit `<retrieve>short keyword query</retrieve>` and stop so the host injects `<result>...</result>` from the local KB.\n");
    }

    match mode {
        GenerationMode::Fast => {
            s.push_str("6. Mode: FAST — give a crisp, direct answer immediately without lengthy preamble.\n");
        }
        GenerationMode::Adaptive => {
            s.push_str("6. Mode: ADAPTIVE — think briefly only when non-trivial, then give a clear, structured answer.\n");
        }
        GenerationMode::DeepThink => {
            s.push_str("6. Mode: DEEPTHINK — reason carefully through edge cases, overflow, invariants, and counterexamples before answering.\n");
        }
    }

    if epistemic_guard {
        s.push_str("\n[haec-s2 Neural Mirror Advisory]: The looped core flagged elevated epistemic uncertainty / potential unanswerable premise on this prompt. Double-check whether required inputs or future data are missing; if genuinely unanswerable, start with `<refuse>`.\n");
    }

    if let Some(ctx) = pre_rag_context {
        s.push_str("\n[Local marrow KB / Episodic Memory Grounding]:\n");
        s.push_str(ctx);
        s.push('\n');
    }

    s
}

/// `llama-server` stderr lines kept in memory for diagnostics.
const STDERR_TAIL_LINES: usize = 64;
/// `llama-server` stderr lines attached to a boot error.
const BOOT_ERROR_TAIL_LINES: usize = 20;
/// The on-disk stderr log rotates to `*.log.1` past this size.
const STDERR_LOG_MAX_BYTES: u64 = 4 * 1024 * 1024;
/// A line longer than this is split, so a stream without newlines stays bounded.
const STDERR_MAX_LINE_BYTES: u64 = 16 * 1024;

/// `$XDG_STATE_HOME/quiddity/llama-server.log`, falling back to `~/.local/state`.
fn llama_server_log_path() -> Option<PathBuf> {
    let non_empty = |key: &str| std::env::var_os(key).filter(|v| !v.is_empty());
    let state = non_empty("XDG_STATE_HOME")
        .map(PathBuf::from)
        .or_else(|| non_empty("HOME").map(|home| PathBuf::from(home).join(".local/state")))?;
    Some(state.join("quiddity").join("llama-server.log"))
}

/// Append-only log that rotates to `<path>.1` once it exceeds `max_bytes`.
/// Opening it also rotates the previous run's log, so the file never grows
/// across runs and the last run before a crash stays readable.
struct RotatingLog {
    path: PathBuf,
    file: File,
    written: u64,
    max_bytes: u64,
}

impl RotatingLog {
    fn open(path: PathBuf, max_bytes: u64) -> std::io::Result<Self> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        if fs::metadata(&path).is_ok_and(|m| m.len() > 0) {
            fs::rename(&path, Self::rotated(&path))?;
        }
        let file = File::create(&path)?;
        Ok(Self {
            path,
            file,
            written: 0,
            max_bytes,
        })
    }

    fn rotated(path: &Path) -> PathBuf {
        let mut name = path.as_os_str().to_owned();
        name.push(".1");
        PathBuf::from(name)
    }

    fn write_line(&mut self, line: &[u8]) -> std::io::Result<()> {
        if self.written > 0 && self.written + line.len() as u64 > self.max_bytes {
            fs::rename(&self.path, Self::rotated(&self.path))?;
            self.file = File::create(&self.path)?;
            self.written = 0;
        }
        self.file.write_all(line)?;
        self.written += line.len() as u64;
        Ok(())
    }
}

/// Drains a child's stderr on a background thread (so the child never blocks on
/// a full pipe), mirrors it to a rotating log and keeps the last lines in memory.
struct StderrTail {
    lines: Arc<Mutex<VecDeque<String>>>,
    reader: thread::JoinHandle<()>,
    log_path: Option<PathBuf>,
}

impl StderrTail {
    fn spawn(stream: impl Read + Send + 'static, log_path: Option<PathBuf>) -> Self {
        Self::spawn_with_limit(stream, log_path, STDERR_LOG_MAX_BYTES)
    }

    fn spawn_with_limit(
        stream: impl Read + Send + 'static,
        log_path: Option<PathBuf>,
        max_log_bytes: u64,
    ) -> Self {
        let lines = Arc::new(Mutex::new(VecDeque::with_capacity(STDERR_TAIL_LINES)));
        let mut log = log_path
            .clone()
            .and_then(|p| RotatingLog::open(p, max_log_bytes).ok());
        let log_path = log.as_ref().map(|l| l.path.clone());
        let sink = Arc::clone(&lines);
        let reader = thread::spawn(move || {
            let mut reader = BufReader::new(stream);
            let mut buf = Vec::new();
            loop {
                buf.clear();
                match (&mut reader)
                    .take(STDERR_MAX_LINE_BYTES)
                    .read_until(b'\n', &mut buf)
                {
                    Ok(0) => break,
                    Ok(_) => {}
                    Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                    Err(_) => break,
                }
                if let Some(l) = log.as_mut()
                    && l.write_line(&buf).is_err()
                {
                    log = None;
                }
                let line = String::from_utf8_lossy(&buf).trim_end().to_string();
                let mut ring = sink.lock().unwrap_or_else(|p| p.into_inner());
                if ring.len() == STDERR_TAIL_LINES {
                    ring.pop_front();
                }
                ring.push_back(line);
            }
        });
        Self {
            lines,
            reader,
            log_path,
        }
    }

    /// Waits (bounded) for the stream to hit EOF, e.g. after the child exited.
    fn wait_drained(&self, timeout: Duration) {
        let deadline = Instant::now() + timeout;
        while !self.reader.is_finished() && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(10));
        }
    }

    /// The last `n` lines formatted as an error suffix, or "" when nothing was captured.
    fn render(&self, n: usize) -> String {
        let ring = self.lines.lock().unwrap_or_else(|p| p.into_inner());
        let skip = ring.len().saturating_sub(n);
        let tail: Vec<&str> = ring.iter().skip(skip).map(String::as_str).collect();
        if tail.is_empty() {
            return String::new();
        }
        let log = self
            .log_path
            .as_ref()
            .map(|p| format!(", full log: {}", p.display()))
            .unwrap_or_default();
        format!(
            "\n--- last {} line(s) of llama-server stderr{log} ---\n{}",
            tail.len(),
            tail.join("\n")
        )
    }
}

/// Manages the local loopback `llama-server` router subprocess serving discovered GGUF experts.
pub struct LlmExpertPool {
    host: String,
    port: u16,
    child: Option<Child>,
    pub catalog: ExpertCatalog,
}

impl Drop for LlmExpertPool {
    fn drop(&mut self) {
        if let Some(mut child) = self.child.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

/// One streamed chunk emitted during local LLM SSE completion.
#[derive(Debug, Clone)]
pub struct StreamChunk {
    pub raw_text: String,
    pub tokens_out: usize,
    pub tok_per_s: f32,
    pub thinking_s: f32,
}

/// Result of one SSE chat-completion call to a local expert.
#[derive(Debug, Clone)]
pub struct LlmTurnOutcome {
    pub raw_text: String,
    pub tokens_out: usize,
    pub elapsed_s: f32,
    pub thinking_s: f32,
    pub stopped_at_retrieve: bool,
    pub cancelled: bool,
}

impl LlmExpertPool {
    /// Boots (or attaches to via `HAEC_LLM_URL`) the local loopback `llama-server` router.
    ///
    /// Automatically adapts `--models-max` to live NVML free VRAM (`2` when `>= 9.4 GiB` free
    /// so 4B + 9B stay hot simultaneously; `1` otherwise with `--fit on` for zero-OOM LRU swap).
    pub fn start(workspace_root: &Path, nvml_free_mib: f32) -> Result<Self> {
        // Optional attachment to an already-running local OpenAI-compatible server.
        if let Ok(url) = std::env::var("HAEC_LLM_URL")
            && let Some((host, port)) = parse_http_host_port(&url)
        {
            let mut pool = Self {
                host,
                port,
                child: None,
                catalog: ExpertCatalog {
                    models_max: 2,
                    ..Default::default()
                },
            };
            pool.discover_models_from_server()?;
            return Ok(pool);
        }

        let models_dir = workspace_root.join("models");
        if !models_dir.is_dir() || !dir_has_gguf(&models_dir) {
            return Err(anyhow!(
                "no GGUF expert models found in {}",
                models_dir.display()
            ));
        }

        let llama_bin = find_llama_server_bin()
            .ok_or_else(|| anyhow!("llama-server binary not found (set LLAMA_SERVER_BIN)"))?;

        let port = pick_ephemeral_loopback_port()?;
        let models_max = if nvml_free_mib >= 9_400.0 { 2 } else { 1 };

        let mut cmd = Command::new(&llama_bin);
        cmd.arg("--models-dir")
            .arg(&models_dir)
            .arg("--models-max")
            .arg(models_max.to_string())
            .arg("--parallel")
            .arg("1")
            .arg("--ctx-size")
            .arg("8192")
            .arg("--fit")
            .arg("on")
            .arg("--fit-target")
            .arg("512")
            .arg("--flash-attn")
            .arg("auto")
            .arg("--jinja")
            .arg("--reasoning-format")
            .arg("deepseek")
            .arg("--sleep-idle-seconds")
            .arg("300")
            .arg("--host")
            .arg("127.0.0.1")
            .arg("--port")
            .arg(port.to_string())
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::piped());

        if let Some(icd) = nixos_vulkan_icd() {
            cmd.env("VK_ICD_FILENAMES", icd);
        }

        let mut child = cmd
            .spawn()
            .with_context(|| format!("spawning {}", llama_bin.display()))?;
        let stderr_tail = child
            .stderr
            .take()
            .map(|stderr| StderrTail::spawn(stderr, llama_server_log_path()));
        let boot_log = |tail: &Option<StderrTail>| {
            tail.as_ref()
                .map(|t| t.render(BOOT_ERROR_TAIL_LINES))
                .unwrap_or_default()
        };

        let mut pool = Self {
            host: "127.0.0.1".to_string(),
            port,
            child: Some(child),
            catalog: ExpertCatalog {
                models_max,
                ..Default::default()
            },
        };

        // Wait up to 12 seconds for router `/health` readiness (fast: router starts before loading weights).
        let deadline = Instant::now() + Duration::from_secs(12);
        let mut ready = false;
        while Instant::now() < deadline {
            if let Some(ch) = pool.child.as_mut()
                && let Ok(Some(status)) = ch.try_wait()
            {
                if let Some(tail) = &stderr_tail {
                    tail.wait_drained(Duration::from_millis(500));
                }
                return Err(anyhow!(
                    "llama-server exited prematurely with {status}{}",
                    boot_log(&stderr_tail)
                ));
            }
            if pool.check_health() {
                ready = true;
                break;
            }
            thread::sleep(Duration::from_millis(120));
        }
        if !ready {
            return Err(anyhow!(
                "timed out waiting for local llama-server on 127.0.0.1:{port}{}",
                boot_log(&stderr_tail)
            ));
        }

        pool.discover_models_from_server()?;
        Ok(pool)
    }

    fn check_health(&self) -> bool {
        let Ok((status, _)) = self.http_get("/health", Duration::from_secs(1)) else {
            return false;
        };
        status == 200
    }

    fn discover_models_from_server(&mut self) -> Result<()> {
        let (status, body) = self
            .http_get("/v1/models", Duration::from_secs(3))
            .context("querying /v1/models")?;
        if status != 200 {
            return Err(anyhow!("GET /v1/models returned HTTP {status}: {body}"));
        }
        let parsed: Value = serde_json::from_str(&body).context("parsing /v1/models JSON")?;
        let mut ids: Vec<String> = Vec::new();
        if let Some(arr) = parsed.get("data").and_then(Value::as_array) {
            for item in arr {
                if let Some(id) = item.get("id").and_then(Value::as_str) {
                    ids.push(id.to_string());
                }
            }
        }

        for id in &ids {
            let low = id.to_ascii_lowercase();
            if (low.contains("4b") || low.contains("3b") || low.contains("2b"))
                && self.catalog.model_4b_id.is_none()
            {
                self.catalog.model_4b_id = Some(id.clone());
                self.catalog.has_4b = true;
            } else if (low.contains("9b")
                || low.contains("8b")
                || low.contains("7b")
                || low.contains("coder"))
                && self.catalog.model_9b_id.is_none()
            {
                self.catalog.model_9b_id = Some(id.clone());
                self.catalog.has_9b = true;
            }
        }

        // Fallback if model filenames didn't contain size hints.
        if !self.catalog.has_4b
            && !self.catalog.has_9b
            && let Some(first) = ids.first()
        {
            self.catalog.model_4b_id = Some(first.clone());
            self.catalog.has_4b = true;
        }

        if !self.catalog.has_any_llm() {
            return Err(anyhow!("llama-server reported 0 models in /v1/models"));
        }
        Ok(())
    }

    fn http_get(&self, path: &str, timeout: Duration) -> Result<(u16, String)> {
        let mut stream = TcpStream::connect((self.host.as_str(), self.port))?;
        stream.set_read_timeout(Some(timeout))?;
        stream.set_write_timeout(Some(timeout))?;
        let req = format!(
            "GET {path} HTTP/1.1\r\nHost: {}:{}\r\nConnection: close\r\n\r\n",
            self.host, self.port
        );
        stream.write_all(req.as_bytes())?;
        stream.flush()?;

        let mut reader = BufReader::new(stream);
        let mut status_line = String::new();
        reader.read_line(&mut status_line)?;
        let status = parse_http_status(&status_line)?;

        let mut is_chunked = false;
        loop {
            let mut line = String::new();
            let n = reader.read_line(&mut line)?;
            if n == 0 || line == "\r\n" || line == "\n" {
                break;
            }
            if line.to_ascii_lowercase().starts_with("transfer-encoding:")
                && line.to_ascii_lowercase().contains("chunked")
            {
                is_chunked = true;
            }
        }

        let body = if is_chunked {
            read_chunked_body_to_string(&mut reader)?
        } else {
            let mut s = String::new();
            reader.read_to_string(&mut s)?;
            s
        };
        Ok((status, body))
    }

    /// Streams a chat completion from the selected local expert over loopback SSE.
    ///
    /// Automatically merges `delta.reasoning_content` (wrapped in `<think>...</think>`) and
    /// `delta.content`, supports `prefix_raw` (when continuing after `<retrieve>` or `<err>`),
    /// stops cleanly at `</retrieve>` when `stop_on_retrieve` is enabled, and honors `cancel`.
    #[allow(clippy::too_many_arguments)]
    pub fn stream_chat_completion(
        &self,
        expert: ActiveExpert,
        messages: &[(String, String)],
        mode: GenerationMode,
        max_tokens: usize,
        temperature: f32,
        stop_on_retrieve: bool,
        prefix_raw: &str,
        cancel: &AtomicBool,
        mut on_chunk: impl FnMut(StreamChunk),
    ) -> Result<LlmTurnOutcome> {
        let model_id = self.catalog.model_id_for(expert).ok_or_else(|| {
            anyhow!(
                "expert {:?} is not available in local model catalog",
                expert
            )
        })?;

        let msg_json: Vec<Value> = messages
            .iter()
            .map(|(role, content)| json!({ "role": role, "content": content }))
            .collect();

        let enable_thinking = mode != GenerationMode::Fast;
        let reasoning_budget: i32 = match mode {
            GenerationMode::Fast => 0,
            GenerationMode::Adaptive => 320,
            GenerationMode::DeepThink => 768,
        };

        let mut payload = json!({
            "model": model_id,
            "messages": msg_json,
            "stream": true,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": 0.92,
            "top_k": 24,
            "repeat_penalty": 1.08,
            "reasoning_budget": reasoning_budget,
            "chat_template_kwargs": {
                "enable_thinking": enable_thinking
            }
        });

        if stop_on_retrieve {
            payload["stop"] = json!(["</retrieve>"]);
        }

        let body_bytes = serde_json::to_vec(&payload)?;
        let mut stream =
            TcpStream::connect((self.host.as_str(), self.port)).with_context(|| {
                format!("connecting to llama-server on {}:{}", self.host, self.port)
            })?;
        stream.set_write_timeout(Some(Duration::from_secs(10)))?;
        // Short read timeout so cancel button is responsive even while llama-server swaps/prefills!
        stream.set_read_timeout(Some(Duration::from_millis(250)))?;

        let header = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: {}:{}\r\nContent-Type: application/json\r\nAccept: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            self.host,
            self.port,
            body_bytes.len()
        );
        stream.write_all(header.as_bytes())?;
        stream.write_all(&body_bytes)?;
        stream.flush()?;

        let mut reader = BufReader::new(stream);
        let t0 = Instant::now();

        // Read HTTP status line (may wait briefly while llama-server hot-swaps 4B <-> 9B!).
        let status_line = read_line_cancellable(&mut reader, cancel, Duration::from_secs(45))?;
        if cancel.load(Ordering::SeqCst) {
            return Ok(LlmTurnOutcome {
                raw_text: prefix_raw.to_string(),
                tokens_out: 0,
                elapsed_s: t0.elapsed().as_secs_f32(),
                thinking_s: 0.0,
                stopped_at_retrieve: false,
                cancelled: true,
            });
        }
        let status = parse_http_status(&status_line)?;

        let mut is_chunked = false;
        loop {
            let line = read_line_cancellable(&mut reader, cancel, Duration::from_secs(10))?;
            if line.is_empty() || line == "\r\n" || line == "\n" {
                break;
            }
            let low = line.to_ascii_lowercase();
            if low.starts_with("transfer-encoding:") && low.contains("chunked") {
                is_chunked = true;
            }
        }

        if status != 200 {
            let err_body = if is_chunked {
                read_chunked_body_to_string(&mut reader).unwrap_or_default()
            } else {
                let mut s = String::new();
                let _ = reader.read_to_string(&mut s);
                s
            };
            return Err(anyhow!(
                "llama-server returned HTTP {status} for {model_id}: {}",
                err_body.chars().take(280).collect::<String>()
            ));
        }

        let mut raw_text = prefix_raw.to_string();
        let mut reasoning_open = false;
        let mut think_start: Option<Instant> = None;
        let mut thinking_s = 0.0f32;
        let mut tokens_out = 0usize;
        let mut first_token_at: Option<Instant> = None;
        let mut last_emit = Instant::now();
        let mut sse_buf = SseLineBuffer::default();
        let mut done = false;
        let mut cancelled = false;
        let mut stopped_at_retrieve = false;

        let mut process_sse_line = |line: &str| -> bool {
            let trimmed = line.trim();
            let Some(data) = trimmed.strip_prefix("data:") else {
                return false;
            };
            let data = data.trim();
            if data == "[DONE]" {
                return true;
            }
            let Ok(val) = serde_json::from_str::<Value>(data) else {
                return false;
            };
            let Some(choice) = val
                .get("choices")
                .and_then(Value::as_array)
                .and_then(|a| a.first())
            else {
                return false;
            };

            if let Some(delta) = choice.get("delta") {
                if let Some(rc) = delta.get("reasoning_content").and_then(Value::as_str)
                    && !rc.is_empty()
                {
                    if first_token_at.is_none() {
                        first_token_at = Some(Instant::now());
                    }
                    if !reasoning_open {
                        raw_text.push_str("<think>");
                        reasoning_open = true;
                        think_start = Some(Instant::now());
                    }
                    raw_text.push_str(rc);
                    tokens_out += 1;
                }
                if let Some(ct) = delta.get("content").and_then(Value::as_str)
                    && !ct.is_empty()
                {
                    if first_token_at.is_none() {
                        first_token_at = Some(Instant::now());
                    }
                    if reasoning_open {
                        raw_text.push_str("</think>\n");
                        if let Some(ts) = think_start.take() {
                            thinking_s += ts.elapsed().as_secs_f32();
                        }
                        reasoning_open = false;
                    }
                    raw_text.push_str(ct);
                    tokens_out += 1;
                }
            }

            if let Some(fr) = choice.get("finish_reason").and_then(Value::as_str)
                && fr == "stop"
            {
                // Detect if generation stopped right at `</retrieve>` stop sequence.
                if stop_on_retrieve && has_unclosed_retrieve(&raw_text) {
                    raw_text.push_str("</retrieve>");
                    stopped_at_retrieve = true;
                }
            }

            let elapsed_s = t0.elapsed().as_secs_f32().max(0.001);
            let gen_s = first_token_at.map_or(elapsed_s, |ft| ft.elapsed().as_secs_f32().max(0.02));
            let tok_per_s = tokens_out as f32 / gen_s;
            let live_think = if reasoning_open {
                thinking_s + think_start.map_or(0.0, |ts| ts.elapsed().as_secs_f32())
            } else {
                thinking_s
            };
            if tokens_out <= 3 || last_emit.elapsed().as_millis() >= 24 {
                on_chunk(StreamChunk {
                    raw_text: raw_text.clone(),
                    tokens_out,
                    tok_per_s,
                    thinking_s: live_think,
                });
                last_emit = Instant::now();
            }
            false
        };

        if is_chunked {
            while !done {
                if cancel.load(Ordering::SeqCst) {
                    cancelled = true;
                    break;
                }
                let size_line =
                    match read_line_cancellable(&mut reader, cancel, Duration::from_secs(30)) {
                        Ok(l) if !l.is_empty() => l,
                        Ok(_) => break,
                        Err(_) if cancel.load(Ordering::SeqCst) => {
                            cancelled = true;
                            break;
                        }
                        Err(e) => return Err(e),
                    };
                let hex_part = size_line.trim().split(';').next().unwrap_or("").trim();
                if hex_part.is_empty() {
                    continue;
                }
                let chunk_len = usize::from_str_radix(hex_part, 16)
                    .with_context(|| format!("invalid chunk size '{hex_part}'"))?;
                if chunk_len == 0 {
                    break;
                }
                let chunk_bytes = read_exact_cancellable(&mut reader, chunk_len, cancel)?;
                if cancel.load(Ordering::SeqCst) {
                    cancelled = true;
                    break;
                }
                // Consume trailing \r\n after chunk payload.
                let _ = read_line_cancellable(&mut reader, cancel, Duration::from_secs(2));
                // Buffer raw bytes: a chunk boundary may split a multi-byte UTF-8 character, so
                // only complete `\n`-terminated lines are decoded (P0-3).
                sse_buf.push(&chunk_bytes);
                while let Some(line) = sse_buf.next_line() {
                    if process_sse_line(&line) {
                        done = true;
                        break;
                    }
                }
            }
        } else {
            while !done {
                if cancel.load(Ordering::SeqCst) {
                    cancelled = true;
                    break;
                }
                let line = match read_line_cancellable(&mut reader, cancel, Duration::from_secs(30))
                {
                    Ok(l) if !l.is_empty() => l,
                    Ok(_) => break,
                    Err(_) if cancel.load(Ordering::SeqCst) => {
                        cancelled = true;
                        break;
                    }
                    Err(e) => return Err(e),
                };
                if process_sse_line(&line) {
                    done = true;
                }
            }
        }

        if reasoning_open {
            raw_text.push_str("</think>");
            if let Some(ts) = think_start.take() {
                thinking_s += ts.elapsed().as_secs_f32();
            }
        }

        // Also catch case where the model emitted literal `</retrieve>` inline without tripping stop.
        if stop_on_retrieve && !stopped_at_retrieve && ends_with_unanswered_retrieve(&raw_text) {
            stopped_at_retrieve = true;
        }

        let elapsed_s = t0.elapsed().as_secs_f32().max(0.001);
        Ok(LlmTurnOutcome {
            raw_text,
            tokens_out,
            elapsed_s,
            thinking_s,
            stopped_at_retrieve,
            cancelled,
        })
    }
}

/// Extracts the query inside the final `<retrieve>...</retrieve>` block (if unanswered by `<result>`).
pub fn extract_last_retrieve_query(raw: &str) -> Option<String> {
    let start = raw.rfind("<retrieve>")?;
    let after = start + "<retrieve>".len();
    let end_rel = raw[after..].find("</retrieve>")?;
    let tail = &raw[after + end_rel + "</retrieve>".len()..];
    if tail.contains("<result>") {
        return None;
    }
    let q = raw[after..after + end_rel].trim();
    if q.is_empty() {
        None
    } else {
        Some(q.to_string())
    }
}

fn has_unclosed_retrieve(raw: &str) -> bool {
    let Some(open) = raw.rfind("<retrieve>") else {
        return false;
    };
    !raw[open..].contains("</retrieve>")
}

fn ends_with_unanswered_retrieve(raw: &str) -> bool {
    extract_last_retrieve_query(raw).is_some()
}

fn dir_has_gguf(dir: &Path) -> bool {
    let Ok(rd) = fs::read_dir(dir) else {
        return false;
    };
    rd.flatten().any(|e| {
        e.path()
            .extension()
            .and_then(|ext| ext.to_str())
            .is_some_and(|ext| ext.eq_ignore_ascii_case("gguf"))
    })
}

fn pick_ephemeral_loopback_port() -> Result<u16> {
    let listener = TcpListener::bind("127.0.0.1:0")?;
    Ok(listener.local_addr()?.port())
}

fn parse_http_host_port(url: &str) -> Option<(String, u16)> {
    let trimmed = url
        .trim()
        .strip_prefix("http://")
        .or_else(|| url.trim().strip_prefix("https://"))
        .unwrap_or(url.trim());
    let host_port = trimmed.split('/').next()?;
    if let Some((h, p)) = host_port.rsplit_once(':') {
        let port = p.parse::<u16>().ok()?;
        Some((h.to_string(), port))
    } else {
        Some((host_port.to_string(), 8080))
    }
}

/// NixOS keeps the NVIDIA Vulkan ICD outside the loader's search path, so point llama-server
/// at it there. Elsewhere (or when the user already exported `VK_ICD_FILENAMES`, which the
/// child inherits) the Vulkan loader's own discovery is left alone.
fn nixos_vulkan_icd() -> Option<&'static Path> {
    const NIXOS_NVIDIA_ICD: &str = "/run/opengl-driver/share/vulkan/icd.d/nvidia_icd.json";
    let icd = Path::new(NIXOS_NVIDIA_ICD);
    (std::env::var_os("VK_ICD_FILENAMES").is_none() && icd.is_file()).then_some(icd)
}

/// Locates `llama-server` from `LLAMA_SERVER_BIN`, `PATH`, or (on Nix) `/nix/store/*-llama-cpp-*`.
pub fn find_llama_server_bin() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("LLAMA_SERVER_BIN") {
        let pb = PathBuf::from(p);
        if pb.is_file() {
            return Some(pb);
        }
    }
    if let Ok(path_var) = std::env::var("PATH") {
        for dir in std::env::split_paths(&path_var) {
            let cand = dir.join("llama-server");
            if cand.is_file() {
                return Some(cand);
            }
        }
    }
    // Scan `/nix/store` preferring Vulkan-linked builds (`libggml-vulkan.so` present).
    if let Ok(entries) = fs::read_dir("/nix/store") {
        let mut vulkan_match: Option<PathBuf> = None;
        let mut any_match: Option<PathBuf> = None;
        for entry in entries.flatten() {
            let name = entry.file_name();
            let name_s = name.to_string_lossy();
            if !name_s.contains("llama-cpp") || name_s.ends_with(".drv") {
                continue;
            }
            let bin = entry.path().join("bin").join("llama-server");
            if !bin.is_file() {
                continue;
            }
            if entry.path().join("bin").join("libggml-vulkan.so").is_file()
                || entry.path().join("lib").join("libggml-vulkan.so").is_file()
            {
                vulkan_match = Some(bin);
                break;
            }
            if any_match.is_none() {
                any_match = Some(bin);
            }
        }
        return vulkan_match.or(any_match);
    }
    None
}

fn parse_http_status(status_line: &str) -> Result<u16> {
    let mut parts = status_line.split_whitespace();
    let _http = parts
        .next()
        .ok_or_else(|| anyhow!("empty HTTP response status line"))?;
    let code_str = parts
        .next()
        .ok_or_else(|| anyhow!("malformed HTTP status line: '{status_line}'"))?;
    code_str
        .parse::<u16>()
        .with_context(|| format!("invalid HTTP status code '{code_str}'"))
}

/// Accumulates raw SSE bytes and yields complete lines.
///
/// `\n` (0x0A) never occurs inside a multi-byte UTF-8 sequence, so decoding whole lines can never
/// split a character, whereas decoding each HTTP chunk eagerly turns split characters into U+FFFD.
#[derive(Debug, Default)]
struct SseLineBuffer {
    buf: Vec<u8>,
}

impl SseLineBuffer {
    fn push(&mut self, bytes: &[u8]) {
        self.buf.extend_from_slice(bytes);
    }

    /// Pops the next complete line (without its `\n`), decoded as UTF-8.
    fn next_line(&mut self) -> Option<String> {
        let nl = self.buf.iter().position(|&b| b == b'\n')?;
        let line: Vec<u8> = self.buf.drain(..=nl).collect();
        Some(String::from_utf8_lossy(&line[..nl]).into_owned())
    }
}

/// Reads one `\n`-terminated line, tolerating socket read timeouts until `max_wait` elapses.
///
/// Bytes are accumulated with `read_until`, which keeps what it already consumed when a read
/// times out mid-line. (`BufRead::read_line` into a `String` truncates its partial output on
/// error even though the bytes were consumed, silently losing data.)
fn read_line_cancellable<R: BufRead>(
    reader: &mut R,
    cancel: &AtomicBool,
    max_wait: Duration,
) -> Result<String> {
    let deadline = Instant::now() + max_wait;
    let mut buf = Vec::new();
    let decode = |b: &[u8]| String::from_utf8_lossy(b).into_owned();
    loop {
        if cancel.load(Ordering::SeqCst) {
            return Ok(decode(&buf));
        }
        match reader.read_until(b'\n', &mut buf) {
            Ok(0) => return Ok(decode(&buf)),
            Ok(_) => {
                if buf.ends_with(b"\n") {
                    return Ok(decode(&buf));
                }
            }
            Err(e)
                if e.kind() == std::io::ErrorKind::WouldBlock
                    || e.kind() == std::io::ErrorKind::TimedOut
                    || e.kind() == std::io::ErrorKind::Interrupted =>
            {
                if Instant::now() >= deadline {
                    return Err(anyhow!("timed out waiting for local llama-server response"));
                }
            }
            Err(e) => return Err(e.into()),
        }
    }
}

fn read_exact_cancellable<R: Read>(
    reader: &mut R,
    len: usize,
    cancel: &AtomicBool,
) -> Result<Vec<u8>> {
    let mut out = vec![0u8; len];
    let mut filled = 0usize;
    let deadline = Instant::now() + Duration::from_secs(30);
    while filled < len {
        if cancel.load(Ordering::SeqCst) {
            out.truncate(filled);
            return Ok(out);
        }
        match reader.read(&mut out[filled..]) {
            Ok(0) => {
                out.truncate(filled);
                break;
            }
            Ok(n) => filled += n,
            Err(e)
                if e.kind() == std::io::ErrorKind::WouldBlock
                    || e.kind() == std::io::ErrorKind::TimedOut
                    || e.kind() == std::io::ErrorKind::Interrupted =>
            {
                if Instant::now() >= deadline {
                    return Err(anyhow!("timed out reading chunk from llama-server"));
                }
            }
            Err(e) => return Err(e.into()),
        }
    }
    Ok(out)
}

fn read_chunked_body_to_string<R: BufRead>(reader: &mut R) -> Result<String> {
    let mut out = Vec::new();
    loop {
        let mut size_line = String::new();
        let n = reader.read_line(&mut size_line)?;
        if n == 0 {
            break;
        }
        let hex_part = size_line.trim().split(';').next().unwrap_or("").trim();
        if hex_part.is_empty() {
            continue;
        }
        let chunk_len = usize::from_str_radix(hex_part, 16)?;
        if chunk_len == 0 {
            break;
        }
        let mut buf = vec![0u8; chunk_len];
        reader.read_exact(&mut buf)?;
        out.extend_from_slice(&buf);
        let mut crlf = String::new();
        let _ = reader.read_line(&mut crlf);
    }
    Ok(String::from_utf8_lossy(&out).to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sse_buffer_keeps_utf8_split_across_chunks() {
        let line = "data: {\"content\":\"a—b…\"}\n".as_bytes();
        // Split inside the 3-byte em dash (U+2014).
        let split = line.iter().position(|&b| b == 0xE2).unwrap() + 1;
        let mut buf = SseLineBuffer::default();
        buf.push(&line[..split]);
        assert_eq!(buf.next_line(), None);
        buf.push(&line[split..]);
        assert_eq!(
            buf.next_line().as_deref(),
            Some("data: {\"content\":\"a—b…\"}")
        );
        assert_eq!(buf.next_line(), None);
    }

    #[test]
    fn sse_buffer_yields_every_line_of_a_chunk() {
        let mut buf = SseLineBuffer::default();
        buf.push(b"data: 1\n\ndata: 2\ndata: 3");
        assert_eq!(buf.next_line().as_deref(), Some("data: 1"));
        assert_eq!(buf.next_line().as_deref(), Some(""));
        assert_eq!(buf.next_line().as_deref(), Some("data: 2"));
        assert_eq!(buf.next_line(), None);
        buf.push(b"\n");
        assert_eq!(buf.next_line().as_deref(), Some("data: 3"));
    }

    /// Yields its parts in order, raising `WouldBlock` between them like a socket read timeout.
    struct StutteringReader {
        parts: Vec<&'static [u8]>,
        idx: usize,
        stall: bool,
    }

    impl Read for StutteringReader {
        fn read(&mut self, out: &mut [u8]) -> std::io::Result<usize> {
            if self.stall {
                self.stall = false;
                return Err(std::io::ErrorKind::WouldBlock.into());
            }
            let Some(part) = self.parts.get(self.idx) else {
                return Ok(0);
            };
            self.idx += 1;
            self.stall = true;
            out[..part.len()].copy_from_slice(part);
            Ok(part.len())
        }
    }

    #[test]
    fn read_line_survives_timeouts_mid_line_and_mid_character() {
        let euro = "€".as_bytes();
        let reader = StutteringReader {
            parts: vec![b"data: ab", &euro[..1], &euro[1..], b"c\n"],
            idx: 0,
            stall: false,
        };
        let mut reader = BufReader::with_capacity(64, reader);
        let cancel = AtomicBool::new(false);
        let line = read_line_cancellable(&mut reader, &cancel, Duration::from_secs(5)).unwrap();
        assert_eq!(line, "data: ab€c\n");
    }

    fn full_catalog() -> ExpertCatalog {
        ExpertCatalog {
            has_4b: true,
            has_9b: true,
            model_4b_id: Some("Qwen3.8-4B-Q4_K_M".to_string()),
            model_9b_id: Some("Qwen3.8-9B-Q4_K_M".to_string()),
            models_max: 1,
        }
    }

    #[test]
    fn routes_rust_code_to_9b_and_casual_greeting_to_4b() {
        let cat = full_catalog();
        let probe_code = HaecProbeSignal {
            code_prob: 0.42,
            entropy: 1.5,
            ..Default::default()
        };
        let d_code = route_moe(
            "Write a clean `#![no_std]` Rust function `pub fn str_len(s: &str) -> usize`.",
            GenerationMode::Adaptive,
            ExpertPolicy::AutoMoe,
            &probe_code,
            0.4,
            true,
            true,
            &cat,
        );
        assert_eq!(d_code.primary, ActiveExpert::Qwen38_9B);
        assert_eq!(d_code.rationale, "rust+oracle");
        assert_eq!(d_code.max_repair_hops, 2);
        let sum: f32 = d_code.weights.iter().map(|(_, w)| *w).sum();
        assert!((sum - 1.0).abs() < 1e-4);

        let probe_hi = HaecProbeSignal {
            entropy: 2.0,
            ..Default::default()
        };
        let d_hi = route_moe(
            "hey how are you",
            GenerationMode::Adaptive,
            ExpertPolicy::AutoMoe,
            &probe_hi,
            0.1,
            true,
            true,
            &cat,
        );
        assert_eq!(d_hi.primary, ActiveExpert::Qwen38_4B);
        assert_eq!(d_hi.rationale, "fast english");
    }

    #[test]
    fn honors_haec_pure_and_epistemic_guard() {
        let cat = full_catalog();
        let probe_refuse = HaecProbeSignal {
            refusal_prob: 0.35,
            ..Default::default()
        };
        let d_ref = route_moe(
            "What was the exact closing share price of ACME Robotics on Tuesday, March 14, 2029?",
            GenerationMode::DeepThink,
            ExpertPolicy::AutoMoe,
            &probe_refuse,
            0.0,
            true,
            true,
            &cat,
        );
        assert!(d_ref.epistemic_guard);

        let d_pure = route_moe(
            "Write a binary search in Rust",
            GenerationMode::DeepThink,
            ExpertPolicy::HaecPure,
            &probe_refuse,
            0.2,
            true,
            true,
            &cat,
        );
        assert_eq!(d_pure.primary, ActiveExpert::HaecS2);
    }

    #[test]
    fn extracts_unanswered_retrieve_query() {
        assert_eq!(
            extract_last_retrieve_query("<think>check</think><retrieve>LoopedKvCache</retrieve>"),
            Some("LoopedKvCache".to_string())
        );
        assert_eq!(
            extract_last_retrieve_query(
                "<retrieve>LoopedKvCache</retrieve><result>[doc 1] ok</result>Answer"
            ),
            None
        );
    }

    #[test]
    fn stderr_tail_keeps_last_lines_and_mirrors_full_log() {
        let dir = tempfile::tempdir().unwrap();
        let log = dir.path().join("state/quiddity/llama-server.log");
        let input: String = (0..100).map(|i| format!("line {i}\n")).collect();
        let tail = StderrTail::spawn(std::io::Cursor::new(input.clone()), Some(log.clone()));
        tail.wait_drained(Duration::from_secs(5));
        assert!(tail.reader.is_finished());

        let rendered = tail.render(20);
        assert!(rendered.contains("last 20 line(s)"), "{rendered}");
        assert!(rendered.contains(&log.display().to_string()), "{rendered}");
        assert!(rendered.ends_with("line 99"), "{rendered}");
        assert!(rendered.contains("\nline 80\n"), "{rendered}");
        assert!(!rendered.contains("line 79"), "{rendered}");
        assert_eq!(fs::read_to_string(&log).unwrap(), input);
    }

    #[test]
    fn stderr_tail_renders_nothing_for_silent_child() {
        let tail = StderrTail::spawn(std::io::empty(), None);
        tail.wait_drained(Duration::from_secs(5));
        assert_eq!(tail.render(20), "");
    }

    #[test]
    fn stderr_log_rotates_previous_run_and_oversized_output() {
        let dir = tempfile::tempdir().unwrap();
        let log = dir.path().join("llama-server.log");
        let rotated = dir.path().join("llama-server.log.1");
        fs::write(&log, "previous run\n").unwrap();

        // 10 lines of 10 bytes against a 35-byte cap: rotations at lines 4, 7, 10.
        let input: String = (0..10).map(|i| format!("line {i:04}\n")).collect();
        let tail = StderrTail::spawn_with_limit(std::io::Cursor::new(input), Some(log.clone()), 35);
        tail.wait_drained(Duration::from_secs(5));

        assert_eq!(fs::read_to_string(&log).unwrap(), "line 0009\n");
        assert_eq!(
            fs::read_to_string(&rotated).unwrap(),
            "line 0006\nline 0007\nline 0008\n"
        );
    }
}
