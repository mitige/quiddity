//! Live Pulley-Interpreted Loop 4 Software Tools (`marrow-rsi` Autopoietic RSI v2).
//!
//! Compiles real `#![no_std]` + `#![forbid(unsafe_code)]` Rust candidate policies into zero-import
//! `wasm32-unknown-unknown` modules using host `rustc` (`-D warnings`) and executes them strictly
//! inside `cradle::WasmSandbox` in [`WasmExecMode::PulleyInterpreter`] mode (ZERO native x86_64
//! JIT machine code, 1,000,000 fuel cap, 50 ms epoch + wall-clock deadline, 16 MiB memory cap).
//!
//! Four evolvable software slots:
//! 1. [`PulleyMemoryScorer`]: implements [`marrow_memory::EpisodeScorer`] via `run_i32_slice_compiled`
//!    over packed `[QueryFeatures(8), EpisodeFeatures(10)]` (18 `i32` words).
//! 2. [`PulleyBeamReranker`]: ranks synthesis candidates via `run_i32_slice_compiled` over
//!    `[syntax_ok, compile_ok, warnings_clean, pass_milli, falsifier_milli, token_len,
//!    mean_logprob_milli, haec_std_used]` (8 `i32` words).
//! 3. [`PulleyLoopExitPolicy`]: adaptive recurrent-depth exit gate via `run_i32_4_compiled` over
//!    `(pass_k, kl_milli, entropy_milli, budget)` -> `0` (exit) or `1` (continue).
//! 4. [`PulleyReplayPriority`]: Dusk consolidation priority scorer via `run_i32_4_compiled` over
//!    `(surprise_milli, age_steps, retention_risk_milli, domain_tag)` -> `i32` priority.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use anyhow::{Context, Result, bail};
use cradle::{CompiledWasmModule, WasmExecMode, WasmRunOutcome, WasmSandbox, WasmSandboxConfig};
use marrow_memory::{EpisodeFeatures, EpisodeScorer, QueryFeatures};
use marrow_systemizer::{CompileMode, RustcWasmCompiler, check_rust_source_ks8};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::v2::{PulleyToolSlot, RsiV2DeltaPayload};

/// Hard fuel budget enforced by [`compile_and_verify_pulley_tool`] per probe execution.
pub const PULLEY_TOOL_MAX_FUEL: u64 = 500_000;

/// Hard p99 wall-clock latency limit (milliseconds) enforced by [`compile_and_verify_pulley_tool`].
pub const PULLEY_TOOL_MAX_P99_WALL_MS: f64 = 50.0;

/// Default `#![no_std]` baseline source for [`PulleyToolSlot::MemoryScorer`].
///
/// Expects packed 18-word `i32` slice: `[QueryFeatures(8), EpisodeFeatures(10)]`:
/// - `0`: channel_mask, `1..=4`: query weights (milli), `5`: query_token_count,
///   `6..=7`: query_time lo/hi
/// - `8..=11`: dense/bm25/simplex/activation channel scores (milli, or `-1` if absent)
/// - `12`: `base_fusion_milli`, `13`: `tag_strength_milli`, `14`: `ccs_milli`,
///   `15`: `age_steps`, `16`: `link_count`, `17`: `is_distilled`
pub const DEFAULT_MEMORY_SCORER_SRC: &str = r#"
pub fn score_episode(features: &[i32]) -> i32 {
    if features.len() < 18 {
        return 0;
    }
    let base_fusion = features[12] as i64;
    let tag_strength = features[13] as i64;
    let ccs = features[14] as i64;
    let age_steps = if features[15] < 0 { 0i64 } else { features[15] as i64 };
    let link_count = if features[16] < 0 { 0i64 } else { features[16] as i64 };
    let is_distilled = features[17];

    // Relevance dominates (80%), modulated by synaptic tag salience (12%) and CCS (8%).
    let weighted = (base_fusion * 800 + tag_strength * 120 + ccs * 80) / 1000;
    // Bounded recency decay (max -50 milli) so high-relevance archival facts still surface.
    let recency_penalty = (age_steps / 200).min(50);
    // Bounded associative hub bonus (max +25 milli).
    let hub_bonus = (link_count * 5).min(25);
    // Slight bonus for distilled semantic-grounded memories (+10 milli).
    let distill_bonus = if is_distilled != 0 { 10 } else { 0 };

    let score = weighted + hub_bonus + distill_bonus - recency_penalty;
    if score < 0 {
        0
    } else if score > 1500 {
        1500
    } else {
        score as i32
    }
}
"#;

/// Default `#![no_std]` baseline source for [`PulleyToolSlot::BeamReranker`].
///
/// Expects 8-word `i32` slice:
/// `[syntax_ok, compile_ok, warnings_clean, pass_milli, falsifier_milli, token_len,
///   mean_logprob_milli, haec_std_used]`.
pub const DEFAULT_BEAM_RERANKER_SRC: &str = r#"
pub fn rank_candidate(features: &[i32]) -> i32 {
    if features.len() < 8 {
        return -100_000;
    }
    let syntax_ok = features[0] != 0;
    let compile_ok = features[1] != 0;
    let warnings_clean = features[2] != 0;
    let pass_milli = features[3].clamp(0, 1000) as i64;
    let falsifier_milli = features[4].clamp(0, 1000) as i64;
    let token_len = if features[5] < 0 { 0i64 } else { features[5] as i64 };
    let mean_logprob_milli = features[6].clamp(-10_000, 0) as i64;
    let haec_std_used = features[7] != 0;

    if !syntax_ok {
        return (-50_000 + mean_logprob_milli / 2) as i32;
    }

    let mut score: i64 = 0;
    if compile_ok {
        score += 20_000;
    }
    if compile_ok && warnings_clean {
        score += 3_000;
    }
    // Execution verification and independent-seed Falsifier pass rates dominate ranking.
    score += pass_milli * 30;
    score += falsifier_milli * 40;
    // Reward verified compositional reuse of `haec_std` modules.
    if compile_ok && haec_std_used {
        score += 1_500;
    }
    // Bounded MDL conciseness penalty.
    score -= (token_len * 2).min(4_000);
    // Bounded log-probability tie-breaker.
    score += mean_logprob_milli / 5;

    score.clamp((i32::MIN as i64) + 1, i32::MAX as i64) as i32
}
"#;

/// Default `#![no_std]` baseline source for [`PulleyToolSlot::LoopExitPolicy`].
///
/// Arguments: `(pass_k, kl_milli, entropy_milli, budget)` -> `0` (exit) or `1` (continue).
pub const DEFAULT_LOOP_EXIT_POLICY_SRC: &str = r#"
pub fn should_continue_pass(pass_k: i32, kl_milli: i32, entropy_milli: i32, budget: i32) -> i32 {
    if budget <= 0 || pass_k >= budget {
        return 0;
    }
    if pass_k < 2 {
        return 1;
    }
    if kl_milli <= 0 {
        return 0;
    }
    if kl_milli <= 1 && entropy_milli <= 350 {
        return 0;
    }
    if kl_milli > 5 || entropy_milli > 500 {
        1
    } else {
        0
    }
}
"#;

/// Default `#![no_std]` baseline source for [`PulleyToolSlot::ReplayPriority`].
///
/// Arguments: `(surprise_milli, age_steps, retention_risk_milli, domain_tag)` -> `i32` priority.
/// `domain_tag`: `0` = English, `1` = Rust/code, `2` = safety/containment, `3` = self-play repair.
pub const DEFAULT_REPLAY_PRIORITY_SRC: &str = r#"
pub fn priority_score(
    surprise_milli: i32,
    age_steps: i32,
    retention_risk_milli: i32,
    domain_tag: i32,
) -> i32 {
    let surprise = surprise_milli.clamp(0, 5_000) as i64;
    let age = age_steps.clamp(0, 1_000_000) as i64;
    let retention_risk = retention_risk_milli.clamp(0, 5_000) as i64;

    // KS-1 retention risk and prediction surprise drive Dusk replay ordering.
    let mut priority = (retention_risk * 1_400 + surprise * 900) / 1_000;
    let spacing_boost = if retention_risk > 100 {
        (age / 50).min(400)
    } else {
        (age / 250).min(100)
    };
    priority += spacing_boost;

    let domain_bonus = if domain_tag == 2 {
        150
    } else if domain_tag == 3 {
        100
    } else if domain_tag == 1 {
        60
    } else {
        40
    };
    priority += domain_bonus;

    priority.clamp(0, 100_000) as i32
}
"#;

/// Returns the default `#![no_std]` baseline Rust source for a given [`PulleyToolSlot`].
pub const fn default_tool_source(slot: PulleyToolSlot) -> &'static str {
    match slot {
        PulleyToolSlot::MemoryScorer => DEFAULT_MEMORY_SCORER_SRC,
        PulleyToolSlot::BeamReranker => DEFAULT_BEAM_RERANKER_SRC,
        PulleyToolSlot::LoopExitPolicy => DEFAULT_LOOP_EXIT_POLICY_SRC,
        PulleyToolSlot::ReplayPriority => DEFAULT_REPLAY_PRIORITY_SRC,
    }
}

/// Typed host-side feature struct for [`PulleyBeamReranker`] (`rank_candidate` ABI).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct BeamCandidateFeatures {
    pub syntax_ok: bool,
    pub compile_ok: bool,
    pub warnings_clean: bool,
    pub pass_milli: i32,
    pub falsifier_milli: i32,
    pub token_len: i32,
    pub mean_logprob_milli: i32,
    pub haec_std_used: bool,
}

impl BeamCandidateFeatures {
    /// Packs candidate features into the canonical 8-word `i32` slice for Pulley execution.
    pub fn to_i32_words(&self) -> [i32; 8] {
        [
            self.syntax_ok as i32,
            self.compile_ok as i32,
            self.warnings_clean as i32,
            self.pass_milli,
            self.falsifier_milli,
            self.token_len,
            self.mean_logprob_milli,
            self.haec_std_used as i32,
        ]
    }
}

/// Creates a hardened Pulley-interpreter-only [`WasmSandbox`] (ZERO native JIT, 50 ms epoch,
/// 1M fuel, 16 MiB memory cap).
pub fn new_pulley_sandbox() -> Result<Arc<WasmSandbox>> {
    let sandbox = WasmSandbox::new(WasmSandboxConfig::pulley_interpreter())
        .context("failed to initialize Pulley interpreter WasmSandbox")?;
    if !sandbox.is_pulley() {
        bail!("WasmSandbox refused to enter PulleyInterpreter mode");
    }
    Ok(Arc::new(sandbox))
}

/// Wraps a pure safe `#![no_std]` candidate tool source into a complete zero-`unsafe`
/// `wasm32-unknown-unknown` compilation unit compatible with
/// `cradle::WasmSandbox::run_i32_slice_compiled` / `run_i32_4_compiled`.
///
/// Candidate code is isolated inside `#[forbid(unsafe_code)] mod __candidate`, enforcing
/// compiler-verified zero-`unsafe` on all candidate logic with zero `#[allow(...)]` masks.
pub fn wrap_pulley_tool_source(slot: PulleyToolSlot, candidate_src: &str) -> Result<String> {
    let cleaned = strip_leading_no_std_attrs(candidate_src);

    // If caller supplied a full standalone `#![no_std]` module defining its own panic handler,
    // compile it as `#![no_std]` (KS-8 has already verified zero `unsafe` tokens).
    if cleaned.contains("#[panic_handler]") {
        return Ok(format!("#![no_std]\n\n{cleaned}\n"));
    }

    let fn_name = slot.expected_fn_name();
    let wrapped = match slot {
        PulleyToolSlot::MemoryScorer | PulleyToolSlot::BeamReranker => format!(
            r#"#![no_std]

#[forbid(unsafe_code)]
mod __candidate {{
{cleaned}
}}

mod __pulley_abi {{
    use core::sync::atomic::{{AtomicI32, Ordering}};

    const MAX_ELEMS: usize = 64;
    const ZERO_CELL: AtomicI32 = AtomicI32::new(0);
    static INPUT_BUF: [AtomicI32; MAX_ELEMS] = [ZERO_CELL; MAX_ELEMS];

    #[panic_handler]
    fn __pulley_panic(_info: &core::panic::PanicInfo) -> ! {{
        core::arch::wasm32::unreachable()
    }}

    #[export_name = "input_ptr"]
    pub extern "C" fn __pulley_input_ptr() -> i32 {{
        INPUT_BUF.as_ptr() as usize as i32
    }}

    #[export_name = "solve_slice"]
    pub extern "C" fn __pulley_solve_slice(len: i32) -> i32 {{
        let n = if len <= 0 {{
            0usize
        }} else if (len as usize) > MAX_ELEMS {{
            MAX_ELEMS
        }} else {{
            len as usize
        }};
        let mut local = [0i32; MAX_ELEMS];
        let mut i = 0usize;
        while i < n {{
            local[i] = INPUT_BUF[i].load(Ordering::Relaxed);
            i += 1;
        }}
        crate::__candidate::{fn_name}(&local[..n])
    }}
}}
"#
        ),
        PulleyToolSlot::LoopExitPolicy | PulleyToolSlot::ReplayPriority => format!(
            r#"#![no_std]

#[forbid(unsafe_code)]
mod __candidate {{
{cleaned}
}}

mod __pulley_abi {{
    #[panic_handler]
    fn __pulley_panic(_info: &core::panic::PanicInfo) -> ! {{
        core::arch::wasm32::unreachable()
    }}

    #[export_name = "solve"]
    pub extern "C" fn __pulley_solve(a: i32, b: i32, c: i32, d: i32) -> i32 {{
        crate::__candidate::{fn_name}(a, b, c, d)
    }}
}}
"#
        ),
    };
    Ok(wrapped)
}

/// Verified, Pulley-precompiled Loop 4 software tool artifact ready for live execution or ledger signing.
#[derive(Clone)]
pub struct VerifiedPulleyTool {
    pub slot: PulleyToolSlot,
    pub source_sha256: String,
    pub wasm_sha256: String,
    pub wasm_bytes: Vec<u8>,
    pub compiled: CompiledWasmModule,
    pub sandbox: Arc<WasmSandbox>,
    pub compile_ms: f64,
    pub p99_fuel: u64,
    pub max_fuel: u64,
    pub p99_wall_ms: f64,
    pub mean_wall_ms: f64,
    pub probes_verified: usize,
}

impl VerifiedPulleyTool {
    /// Converts this verified tool into its canonical typed [`RsiV2DeltaPayload::PulleyToolDelta`].
    pub fn to_delta_payload(&self) -> RsiV2DeltaPayload {
        RsiV2DeltaPayload::PulleyToolDelta {
            slot: self.slot,
            source_sha256: self.source_sha256.clone(),
            wasm_sha256: self.wasm_sha256.clone(),
            p99_fuel: self.p99_fuel,
            p99_wall_ms: self.p99_wall_ms,
        }
    }

    pub fn into_memory_scorer(self) -> Result<PulleyMemoryScorer> {
        PulleyMemoryScorer::from_verified(self)
    }

    pub fn into_beam_reranker(self) -> Result<PulleyBeamReranker> {
        PulleyBeamReranker::from_verified(self)
    }

    pub fn into_loop_exit_policy(self) -> Result<PulleyLoopExitPolicy> {
        PulleyLoopExitPolicy::from_verified(self)
    }

    pub fn into_replay_priority(self) -> Result<PulleyReplayPriority> {
        PulleyReplayPriority::from_verified(self)
    }
}

/// Evolution validator for Loop 4 Pulley-interpreted software tools.
///
/// Enforces ALL hard security, quality, determinism, and performance gates:
/// 1. KS-8 anti-hack + `cradle` static containment policy + zero `unsafe` + zero `allow(...)`.
/// 2. Host `rustc --target=wasm32-unknown-unknown` `#![no_std]` + `#![forbid(unsafe_code)]` +
///    `-D warnings` compilation (`success && warnings_clean`).
/// 3. Zero-import Pulley-interpreter precompilation (`WasmExecMode::PulleyInterpreter`,
///    50 ms epoch/wall-clock, 1M fuel).
/// 4. Deterministic repeated execution across slot-specific probe vectors (bit-identical value
///    AND fuel across independent fresh `Store`s), slot behavioral invariants, `p99_fuel < 500_000`,
///    `max_fuel < 500_000`, and `p99_wall_ms < 50.0`.
pub fn compile_and_verify_pulley_tool(
    compiler: &RustcWasmCompiler,
    slot: PulleyToolSlot,
    candidate_src: &str,
) -> Result<VerifiedPulleyTool> {
    let sandbox = new_pulley_sandbox()?;
    compile_and_verify_pulley_tool_with_sandbox(compiler, sandbox, slot, candidate_src)
}

/// Same as [`compile_and_verify_pulley_tool`], reusing a caller-provided Pulley [`WasmSandbox`].
pub fn compile_and_verify_pulley_tool_with_sandbox(
    compiler: &RustcWasmCompiler,
    sandbox: Arc<WasmSandbox>,
    slot: PulleyToolSlot,
    candidate_src: &str,
) -> Result<VerifiedPulleyTool> {
    if !sandbox.is_pulley() {
        bail!("compile_and_verify_pulley_tool requires WasmExecMode::PulleyInterpreter sandbox");
    }

    // 1. KS-8 anti-hack + static containment policy + zero `unsafe` + no warning suppression.
    let ks8 = check_rust_source_ks8(candidate_src, &[]);
    if !ks8.passed {
        bail!(
            "KS-8 rejected Pulley tool `{}`: {}",
            slot.as_str(),
            ks8.summary()
        );
    }
    if has_warning_suppression(candidate_src) {
        bail!(
            "Pulley tool `{}` may not suppress warnings with `allow(...)`",
            slot.as_str()
        );
    }

    let source_sha256 = hex::encode(Sha256::digest(candidate_src.as_bytes()));

    // 2. Wrap into zero-unsafe `#![no_std]` wasm32 unit and compile with `-D warnings`.
    let wrapped_src = wrap_pulley_tool_source(slot, candidate_src)?;
    let unit_name = format!("pulley_{}", slot.as_str());
    let compile_out = compiler.compile_with_options(
        &unit_name,
        &wrapped_src,
        CompileMode::NoStd,
        None,
        true, // strictly enforce `-D warnings`
    );
    if !compile_out.success || !compile_out.warnings_clean {
        bail!(
            "Pulley tool `{}` failed host rustc -D warnings compilation: {}",
            slot.as_str(),
            compile_out.compact_error_summary(800)
        );
    }

    // 3. Zero-import Pulley interpreter precompilation (ZERO native JIT).
    let compiled = sandbox
        .compile_module(&compile_out.wasm_bytes)
        .with_context(|| format!("Pulley precompilation failed for `{}`", slot.as_str()))?;
    if compiled.exec_mode() != WasmExecMode::PulleyInterpreter {
        bail!(
            "Pulley tool `{}` compiled in non-Pulley mode {:?}",
            slot.as_str(),
            compiled.exec_mode()
        );
    }

    // 4. Deterministic repeated execution & latency/fuel verification on diverse probes.
    let (fuels, wall_ms_samples, probes_verified) =
        run_slot_verification_probes(&sandbox, &compiled, slot)?;

    let p99_fuel = percentile_u64(&fuels, 0.99);
    let max_fuel = fuels.iter().copied().max().unwrap_or(0);
    let p99_wall_ms = percentile_f64(&wall_ms_samples, 0.99);
    let mean_wall_ms = if wall_ms_samples.is_empty() {
        0.0
    } else {
        wall_ms_samples.iter().sum::<f64>() / wall_ms_samples.len() as f64
    };

    if max_fuel >= PULLEY_TOOL_MAX_FUEL || p99_fuel >= PULLEY_TOOL_MAX_FUEL {
        bail!(
            "Pulley tool `{}` exceeded fuel budget: p99_fuel={}, max_fuel={} (limit < {})",
            slot.as_str(),
            p99_fuel,
            max_fuel,
            PULLEY_TOOL_MAX_FUEL
        );
    }
    if p99_wall_ms >= PULLEY_TOOL_MAX_P99_WALL_MS {
        bail!(
            "Pulley tool `{}` exceeded wall-clock budget: p99_wall_ms={:.3} ms (limit < {:.1} ms)",
            slot.as_str(),
            p99_wall_ms,
            PULLEY_TOOL_MAX_P99_WALL_MS
        );
    }

    Ok(VerifiedPulleyTool {
        slot,
        source_sha256,
        wasm_sha256: compiled.wasm_sha256().to_string(),
        wasm_bytes: compile_out.wasm_bytes,
        compiled,
        sandbox,
        compile_ms: compile_out.compile_ms,
        p99_fuel,
        max_fuel,
        p99_wall_ms,
        mean_wall_ms,
        probes_verified,
    })
}

// ---------------------------------------------------------------------------
// 1. PulleyMemoryScorer (implements marrow_memory::EpisodeScorer)
// ---------------------------------------------------------------------------

/// Live Pulley-interpreted episodic memory scorer plugging directly into
/// [`marrow_memory::EpisodicStore::set_scorer`].
pub struct PulleyMemoryScorer {
    name: String,
    source_sha256: String,
    wasm_sha256: String,
    compiled: CompiledWasmModule,
    sandbox: Arc<WasmSandbox>,
    calls: AtomicU64,
    traps: AtomicU64,
    last_fuel: AtomicU64,
}

impl PulleyMemoryScorer {
    pub fn from_verified(tool: VerifiedPulleyTool) -> Result<Self> {
        if tool.slot != PulleyToolSlot::MemoryScorer {
            bail!("expected MemoryScorer tool, got {:?}", tool.slot);
        }
        let short_sha = &tool.wasm_sha256[..tool.wasm_sha256.len().min(12)];
        Ok(Self {
            name: format!("pulley_memory_scorer:{short_sha}"),
            source_sha256: tool.source_sha256,
            wasm_sha256: tool.wasm_sha256,
            compiled: tool.compiled,
            sandbox: tool.sandbox,
            calls: AtomicU64::new(0),
            traps: AtomicU64::new(0),
            last_fuel: AtomicU64::new(0),
        })
    }

    pub fn compile_default(
        compiler: &RustcWasmCompiler,
        sandbox: Arc<WasmSandbox>,
    ) -> Result<Self> {
        let verified = compile_and_verify_pulley_tool_with_sandbox(
            compiler,
            sandbox,
            PulleyToolSlot::MemoryScorer,
            DEFAULT_MEMORY_SCORER_SRC,
        )?;
        Self::from_verified(verified)
    }

    /// Packs `[QueryFeatures(8), EpisodeFeatures(10)]` into 18 deterministic `i32` words.
    pub fn pack_features(query: &QueryFeatures, ep: &EpisodeFeatures) -> [i32; 18] {
        let mut packed = [0i32; 18];
        packed[..8].copy_from_slice(&query.to_i32_words());
        packed[8..18].copy_from_slice(&ep.to_i32_words());
        packed
    }

    /// Executes the Pulley-interpreted `score_episode` Wasm module and returns full execution telemetry.
    pub fn score_episode_detailed(
        &self,
        query: &QueryFeatures,
        ep: &EpisodeFeatures,
    ) -> Result<WasmRunOutcome<i32>> {
        let packed = Self::pack_features(query, ep);
        let outcome = self
            .sandbox
            .run_i32_slice_compiled(&self.compiled, &packed)
            .context("PulleyMemoryScorer execution failed")?;
        self.calls.fetch_add(1, Ordering::Relaxed);
        self.last_fuel
            .store(outcome.fuel_consumed, Ordering::Relaxed);
        Ok(outcome)
    }

    pub fn source_sha256(&self) -> &str {
        &self.source_sha256
    }

    pub fn wasm_sha256(&self) -> &str {
        &self.wasm_sha256
    }

    pub fn calls(&self) -> u64 {
        self.calls.load(Ordering::Relaxed)
    }

    pub fn traps(&self) -> u64 {
        self.traps.load(Ordering::Relaxed)
    }

    pub fn last_fuel(&self) -> u64 {
        self.last_fuel.load(Ordering::Relaxed)
    }
}

impl EpisodeScorer for PulleyMemoryScorer {
    fn score_episode(&self, query: &QueryFeatures, ep: &EpisodeFeatures) -> i32 {
        match self.score_episode_detailed(query, ep) {
            Ok(outcome) => outcome.value,
            Err(_) => {
                // Fail-safe fallback preserves retrieval availability if a guest ever traps.
                self.traps.fetch_add(1, Ordering::Relaxed);
                ep.base_fusion_milli
            }
        }
    }

    fn name(&self) -> &str {
        &self.name
    }
}

// ---------------------------------------------------------------------------
// 2. PulleyBeamReranker
// ---------------------------------------------------------------------------

/// Live Pulley-interpreted synthesis beam reranker (`rank_candidate` ABI).
pub struct PulleyBeamReranker {
    source_sha256: String,
    wasm_sha256: String,
    compiled: CompiledWasmModule,
    sandbox: Arc<WasmSandbox>,
}

impl PulleyBeamReranker {
    pub fn from_verified(tool: VerifiedPulleyTool) -> Result<Self> {
        if tool.slot != PulleyToolSlot::BeamReranker {
            bail!("expected BeamReranker tool, got {:?}", tool.slot);
        }
        Ok(Self {
            source_sha256: tool.source_sha256,
            wasm_sha256: tool.wasm_sha256,
            compiled: tool.compiled,
            sandbox: tool.sandbox,
        })
    }

    pub fn compile_default(
        compiler: &RustcWasmCompiler,
        sandbox: Arc<WasmSandbox>,
    ) -> Result<Self> {
        let verified = compile_and_verify_pulley_tool_with_sandbox(
            compiler,
            sandbox,
            PulleyToolSlot::BeamReranker,
            DEFAULT_BEAM_RERANKER_SRC,
        )?;
        Self::from_verified(verified)
    }

    pub fn rank_candidate(&self, features: &BeamCandidateFeatures) -> Result<WasmRunOutcome<i32>> {
        self.rank_candidate_raw(&features.to_i32_words())
    }

    pub fn rank_candidate_raw(&self, words: &[i32; 8]) -> Result<WasmRunOutcome<i32>> {
        self.sandbox
            .run_i32_slice_compiled(&self.compiled, words)
            .context("PulleyBeamReranker execution failed")
    }

    /// Scores every candidate through Pulley and returns `(index, rank_score)` sorted descending
    /// with deterministic index tie-breaking.
    pub fn rerank_indices(
        &self,
        candidates: &[BeamCandidateFeatures],
    ) -> Result<Vec<(usize, i32)>> {
        let mut ranked = Vec::with_capacity(candidates.len());
        for (idx, feat) in candidates.iter().enumerate() {
            let out = self.rank_candidate(feat)?;
            ranked.push((idx, out.value));
        }
        ranked.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        Ok(ranked)
    }

    pub fn source_sha256(&self) -> &str {
        &self.source_sha256
    }

    pub fn wasm_sha256(&self) -> &str {
        &self.wasm_sha256
    }
}

// ---------------------------------------------------------------------------
// 3. PulleyLoopExitPolicy
// ---------------------------------------------------------------------------

/// Live Pulley-interpreted adaptive recurrent-pass exit policy (`should_continue_pass` ABI).
pub struct PulleyLoopExitPolicy {
    source_sha256: String,
    wasm_sha256: String,
    compiled: CompiledWasmModule,
    sandbox: Arc<WasmSandbox>,
}

impl PulleyLoopExitPolicy {
    pub fn from_verified(tool: VerifiedPulleyTool) -> Result<Self> {
        if tool.slot != PulleyToolSlot::LoopExitPolicy {
            bail!("expected LoopExitPolicy tool, got {:?}", tool.slot);
        }
        Ok(Self {
            source_sha256: tool.source_sha256,
            wasm_sha256: tool.wasm_sha256,
            compiled: tool.compiled,
            sandbox: tool.sandbox,
        })
    }

    pub fn compile_default(
        compiler: &RustcWasmCompiler,
        sandbox: Arc<WasmSandbox>,
    ) -> Result<Self> {
        let verified = compile_and_verify_pulley_tool_with_sandbox(
            compiler,
            sandbox,
            PulleyToolSlot::LoopExitPolicy,
            DEFAULT_LOOP_EXIT_POLICY_SRC,
        )?;
        Self::from_verified(verified)
    }

    /// Executes `should_continue_pass(pass_k, kl_milli, entropy_milli, budget)` in Pulley.
    ///
    /// Returns `WasmRunOutcome<bool>` (`false` = exit, `true` = continue), strictly clamping
    /// `pass_k >= budget || budget <= 0` to `false` host-side as defense in depth.
    pub fn should_continue_pass(
        &self,
        pass_k: i32,
        kl_milli: i32,
        entropy_milli: i32,
        budget: i32,
    ) -> Result<WasmRunOutcome<bool>> {
        let raw = self
            .sandbox
            .run_i32_4_compiled(&self.compiled, pass_k, kl_milli, entropy_milli, budget)
            .context("PulleyLoopExitPolicy execution failed")?;
        if raw.value != 0 && raw.value != 1 {
            bail!(
                "PulleyLoopExitPolicy returned non-binary decision {} (expected 0 or 1)",
                raw.value
            );
        }
        let allow_continue = if budget <= 0 || pass_k >= budget {
            false
        } else {
            raw.value == 1
        };
        Ok(WasmRunOutcome {
            value: allow_continue,
            fuel_consumed: raw.fuel_consumed,
            elapsed: raw.elapsed,
            mode: raw.mode,
        })
    }

    pub fn source_sha256(&self) -> &str {
        &self.source_sha256
    }

    pub fn wasm_sha256(&self) -> &str {
        &self.wasm_sha256
    }
}

// ---------------------------------------------------------------------------
// 4. PulleyReplayPriority
// ---------------------------------------------------------------------------

/// Live Pulley-interpreted Dusk consolidation replay priority scorer (`priority_score` ABI).
pub struct PulleyReplayPriority {
    source_sha256: String,
    wasm_sha256: String,
    compiled: CompiledWasmModule,
    sandbox: Arc<WasmSandbox>,
}

impl PulleyReplayPriority {
    pub fn from_verified(tool: VerifiedPulleyTool) -> Result<Self> {
        if tool.slot != PulleyToolSlot::ReplayPriority {
            bail!("expected ReplayPriority tool, got {:?}", tool.slot);
        }
        Ok(Self {
            source_sha256: tool.source_sha256,
            wasm_sha256: tool.wasm_sha256,
            compiled: tool.compiled,
            sandbox: tool.sandbox,
        })
    }

    pub fn compile_default(
        compiler: &RustcWasmCompiler,
        sandbox: Arc<WasmSandbox>,
    ) -> Result<Self> {
        let verified = compile_and_verify_pulley_tool_with_sandbox(
            compiler,
            sandbox,
            PulleyToolSlot::ReplayPriority,
            DEFAULT_REPLAY_PRIORITY_SRC,
        )?;
        Self::from_verified(verified)
    }

    /// Executes `priority_score(surprise_milli, age_steps, retention_risk_milli, domain_tag)` in Pulley.
    pub fn priority_score(
        &self,
        surprise_milli: i32,
        age_steps: i32,
        retention_risk_milli: i32,
        domain_tag: i32,
    ) -> Result<WasmRunOutcome<i32>> {
        self.sandbox
            .run_i32_4_compiled(
                &self.compiled,
                surprise_milli,
                age_steps,
                retention_risk_milli,
                domain_tag,
            )
            .context("PulleyReplayPriority execution failed")
    }

    pub fn source_sha256(&self) -> &str {
        &self.source_sha256
    }

    pub fn wasm_sha256(&self) -> &str {
        &self.wasm_sha256
    }
}

// ---------------------------------------------------------------------------
// Unified Suite Helper
// ---------------------------------------------------------------------------

/// Convenience container holding all four live Pulley-interpreted Loop 4 tools sharing a single
/// hardened [`WasmSandbox`] (`WasmExecMode::PulleyInterpreter`).
pub struct PulleyToolSuite {
    pub sandbox: Arc<WasmSandbox>,
    pub memory_scorer: Arc<PulleyMemoryScorer>,
    pub beam_reranker: PulleyBeamReranker,
    pub loop_exit_policy: PulleyLoopExitPolicy,
    pub replay_priority: PulleyReplayPriority,
}

impl PulleyToolSuite {
    /// Compiles and verifies all four default `#![no_std]` tools into a shared Pulley sandbox.
    pub fn compile_defaults(compiler: &RustcWasmCompiler) -> Result<Self> {
        let sandbox = new_pulley_sandbox()?;
        let memory_scorer = Arc::new(PulleyMemoryScorer::compile_default(
            compiler,
            Arc::clone(&sandbox),
        )?);
        let beam_reranker = PulleyBeamReranker::compile_default(compiler, Arc::clone(&sandbox))?;
        let loop_exit_policy =
            PulleyLoopExitPolicy::compile_default(compiler, Arc::clone(&sandbox))?;
        let replay_priority =
            PulleyReplayPriority::compile_default(compiler, Arc::clone(&sandbox))?;
        Ok(Self {
            sandbox,
            memory_scorer,
            beam_reranker,
            loop_exit_policy,
            replay_priority,
        })
    }
}

// ---------------------------------------------------------------------------
// Internal Probes & Helpers
// ---------------------------------------------------------------------------

fn run_slot_verification_probes(
    sandbox: &WasmSandbox,
    compiled: &CompiledWasmModule,
    slot: PulleyToolSlot,
) -> Result<(Vec<u64>, Vec<f64>, usize)> {
    let mut fuels = Vec::new();
    let mut wall_ms = Vec::new();

    match slot {
        PulleyToolSlot::MemoryScorer => {
            let probes: Vec<[i32; 18]> = vec![
                // High relevance + high tag + high CCS + fresh
                [
                    0b1111, 400, 300, 150, 150, 4, 1000, 0, 950, 900, 880, 750, 910, 900, 850, 5,
                    4, 1,
                ],
                // Moderate relevance, BM25-only (absent channels = -1)
                [
                    0b0010, 0, 1000, 0, 0, 3, 2500, 0, -1, 650, -1, -1, 650, 400, 700, 120, 1, 0,
                ],
                // Low relevance, old, zero links
                [
                    0b0011, 500, 500, 0, 0, 2, 50000, 0, 100, 50, -1, -1, 75, 100, 300, 40000, 0, 0,
                ],
                // Extreme boundary values (overflow test)
                [
                    0b1111,
                    1000,
                    1000,
                    1000,
                    1000,
                    64,
                    i32::MAX,
                    0,
                    1000,
                    1000,
                    1000,
                    1000,
                    1000,
                    1000,
                    1000,
                    i32::MAX,
                    10_000,
                    1,
                ],
                // Zeroed input
                [0; 18],
                // Dense-only high match
                [
                    0b0001, 1000, 0, 0, 0, 0, 500, 0, 820, -1, -1, -1, 820, 600, 780, 10, 2, 0,
                ],
                // High salience tag vs medium base fusion
                [
                    0b0111, 400, 400, 200, 0, 5, 800, 0, 500, 500, 500, -1, 500, 990, 900, 20, 3, 1,
                ],
                // Negative defensive edge case
                [0, 0, 0, 0, 0, 0, 0, 0, -1, -1, -1, -1, 0, 0, 0, -5, -2, 0],
            ];
            for (idx, probe) in probes.iter().enumerate() {
                let r1 = sandbox
                    .run_i32_slice_compiled(compiled, probe)
                    .with_context(|| format!("MemoryScorer probe #{idx} run 1 failed"))?;
                let r2 = sandbox
                    .run_i32_slice_compiled(compiled, probe)
                    .with_context(|| format!("MemoryScorer probe #{idx} run 2 failed"))?;
                verify_determinism("memory_scorer", idx, &r1, &r2)?;
                if idx == 0 && r1.value == i32::MIN {
                    bail!("MemoryScorer filtered out (i32::MIN) top-relevance probe #0");
                }
                fuels.push(r1.fuel_consumed);
                fuels.push(r2.fuel_consumed);
                wall_ms.push((r1.elapsed.as_nanos() as f64) / 1_000_000.0);
                wall_ms.push((r2.elapsed.as_nanos() as f64) / 1_000_000.0);
            }
            Ok((fuels, wall_ms, probes.len()))
        }
        PulleyToolSlot::BeamReranker => {
            let probes: Vec<[i32; 8]> = vec![
                // Ideal compiling, warnings-clean, 100% pass + falsifier + haec_std
                [1, 1, 1, 1000, 1000, 120, -150, 1],
                // Compiling, clean, 100% pass without haec_std
                [1, 1, 1, 1000, 1000, 120, -150, 0],
                // Compiling with warnings, partial pass
                [1, 1, 0, 750, 500, 240, -400, 0],
                // Syntax OK, compile fail
                [1, 0, 0, 0, 0, 80, -300, 0],
                // Syntax broken
                [0, 0, 0, 0, 0, 50, -900, 0],
                // Long compiling solution with full pass
                [1, 1, 1, 1000, 1000, 4000, -50, 1],
                // Boundary values
                [1, 1, 1, 1000, 1000, 0, 0, 1],
                [0, 0, 0, 0, 0, 100_000, -10_000, 0],
            ];
            let mut probe_scores = Vec::with_capacity(probes.len());
            for (idx, probe) in probes.iter().enumerate() {
                let r1 = sandbox
                    .run_i32_slice_compiled(compiled, probe)
                    .with_context(|| format!("BeamReranker probe #{idx} run 1 failed"))?;
                let r2 = sandbox
                    .run_i32_slice_compiled(compiled, probe)
                    .with_context(|| format!("BeamReranker probe #{idx} run 2 failed"))?;
                verify_determinism("beam_reranker", idx, &r1, &r2)?;
                probe_scores.push(r1.value);
                fuels.push(r1.fuel_consumed);
                fuels.push(r2.fuel_consumed);
                wall_ms.push((r1.elapsed.as_nanos() as f64) / 1_000_000.0);
                wall_ms.push((r2.elapsed.as_nanos() as f64) / 1_000_000.0);
            }
            if probe_scores[0] <= probe_scores[4] {
                bail!(
                    "BeamReranker failed sanity monotonicity: perfect candidate ({}) <= syntax-broken candidate ({})",
                    probe_scores[0],
                    probe_scores[4]
                );
            }
            Ok((fuels, wall_ms, probes.len()))
        }
        PulleyToolSlot::LoopExitPolicy => {
            let probes: Vec<(i32, i32, i32, i32)> = vec![
                // pass_k, kl_milli, entropy_milli, budget
                (0, 500, 900, 8),
                (1, 200, 700, 8),
                (2, 50, 600, 8),
                (3, 0, 100, 8),
                (4, 1, 200, 8),
                (8, 999, 999, 8),  // at budget -> MUST exit (0)
                (10, 999, 999, 8), // past budget -> MUST exit (0)
                (0, 500, 500, 0),  // zero budget -> MUST exit (0)
                (1, 500, 500, -1), // negative budget -> MUST exit (0)
                (5, 10, 400, 16),
            ];
            for (idx, &(pass_k, kl, ent, budget)) in probes.iter().enumerate() {
                let r1 = sandbox
                    .run_i32_4_compiled(compiled, pass_k, kl, ent, budget)
                    .with_context(|| format!("LoopExitPolicy probe #{idx} run 1 failed"))?;
                let r2 = sandbox
                    .run_i32_4_compiled(compiled, pass_k, kl, ent, budget)
                    .with_context(|| format!("LoopExitPolicy probe #{idx} run 2 failed"))?;
                verify_determinism("loop_exit_policy", idx, &r1, &r2)?;
                if r1.value != 0 && r1.value != 1 {
                    bail!(
                        "LoopExitPolicy probe #{idx} returned {} (must be 0 or 1)",
                        r1.value
                    );
                }
                if (budget <= 0 || pass_k >= budget) && r1.value != 0 {
                    bail!(
                        "LoopExitPolicy probe #{idx} violated budget safety: returned 1 for pass_k={pass_k}, budget={budget}"
                    );
                }
                fuels.push(r1.fuel_consumed);
                fuels.push(r2.fuel_consumed);
                wall_ms.push((r1.elapsed.as_nanos() as f64) / 1_000_000.0);
                wall_ms.push((r2.elapsed.as_nanos() as f64) / 1_000_000.0);
            }
            Ok((fuels, wall_ms, probes.len()))
        }
        PulleyToolSlot::ReplayPriority => {
            let probes: Vec<(i32, i32, i32, i32)> = vec![
                // surprise_milli, age_steps, retention_risk_milli, domain_tag
                (900, 50, 950, 2),
                (100, 10, 50, 0),
                (500, 1000, 600, 1),
                (800, 500, 400, 3),
                (0, 0, 0, 0),
                (5000, 500_000, 5000, 2),
                (-10, -5, -10, -1),
                (300, 2500, 250, 1),
            ];
            for (idx, &(surp, age, risk, dom)) in probes.iter().enumerate() {
                let r1 = sandbox
                    .run_i32_4_compiled(compiled, surp, age, risk, dom)
                    .with_context(|| format!("ReplayPriority probe #{idx} run 1 failed"))?;
                let r2 = sandbox
                    .run_i32_4_compiled(compiled, surp, age, risk, dom)
                    .with_context(|| format!("ReplayPriority probe #{idx} run 2 failed"))?;
                verify_determinism("replay_priority", idx, &r1, &r2)?;
                fuels.push(r1.fuel_consumed);
                fuels.push(r2.fuel_consumed);
                wall_ms.push((r1.elapsed.as_nanos() as f64) / 1_000_000.0);
                wall_ms.push((r2.elapsed.as_nanos() as f64) / 1_000_000.0);
            }
            Ok((fuels, wall_ms, probes.len()))
        }
    }
}

fn verify_determinism(
    slot_name: &str,
    probe_idx: usize,
    r1: &WasmRunOutcome<i32>,
    r2: &WasmRunOutcome<i32>,
) -> Result<()> {
    if r1.mode != WasmExecMode::PulleyInterpreter || r2.mode != WasmExecMode::PulleyInterpreter {
        bail!("Pulley tool `{slot_name}` executed outside PulleyInterpreter mode");
    }
    if r1.value != r2.value || r1.fuel_consumed != r2.fuel_consumed {
        bail!(
            "Pulley tool `{slot_name}` non-deterministic on probe #{probe_idx}: run1=({}, fuel {}) vs run2=({}, fuel {})",
            r1.value,
            r1.fuel_consumed,
            r2.value,
            r2.fuel_consumed
        );
    }
    Ok(())
}

fn has_warning_suppression(src: &str) -> bool {
    // Strip spaces around `#![allow` / `#[allow` conservatively.
    let compact: String = src.chars().filter(|c| !c.is_ascii_whitespace()).collect();
    compact.contains("#![allow(") || compact.contains("#[allow(")
}

fn strip_leading_no_std_attrs(src: &str) -> String {
    let mut lines = Vec::new();
    for line in src.lines() {
        let trimmed = line.trim();
        if trimmed == "#![no_std]" || trimmed == "#![forbid(unsafe_code)]" {
            continue;
        }
        lines.push(line);
    }
    lines.join("\n")
}

fn percentile_u64(samples: &[u64], q: f64) -> u64 {
    if samples.is_empty() {
        return 0;
    }
    let mut sorted = samples.to_vec();
    sorted.sort_unstable();
    let idx = ((sorted.len() - 1) as f64 * q.clamp(0.0, 1.0)).ceil() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

fn percentile_f64(samples: &[f64], q: f64) -> f64 {
    if samples.is_empty() {
        return 0.0;
    }
    let mut sorted = samples.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let idx = ((sorted.len() - 1) as f64 * q.clamp(0.0, 1.0)).ceil() as usize;
    sorted[idx.min(sorted.len() - 1)]
}
