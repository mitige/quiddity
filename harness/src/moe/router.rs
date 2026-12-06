//! Expert routing: policies, the haec probe signal, the keyword + neural gate (`route_moe`,
//! tuned by `config/moe.toml`) and the per-expert system prompt.

use super::router_config::{RouterConfig, count_hits, hit_boost};
use super::*;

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
            Self::Qwen38_4B => "qwen-4b",
            Self::Qwen38_9B => "qwen-9b",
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

    /// Registers a stable llama-server model id. Preview weights require an
    /// explicit HAEC_DEEP_MODEL override and are never selected automatically.
    pub fn register_model_id(&mut self, id: &str) {
        let low = id.to_ascii_lowercase();
        if low.contains("preview") {
            return;
        }
        if (low.contains("4b") || low.contains("3b") || low.contains("2b"))
            && self.model_4b_id.is_none()
        {
            self.model_4b_id = Some(id.to_string());
            self.has_4b = true;
        } else if (low.contains("9b")
            || low.contains("8b")
            || low.contains("7b")
            || low.contains("coder"))
            && self.model_9b_id.is_none()
        {
            self.model_9b_id = Some(id.to_string());
            self.has_9b = true;
        }
    }

    /// Fallback for filenames without size hints. Previews are excluded here as
    /// well so the 4B fallback cannot re-enable an explicitly opt-in model.
    pub fn register_fallback_model_id(&mut self, id: &str) {
        if self.has_any_llm() || id.to_ascii_lowercase().contains("preview") {
            return;
        }
        self.model_4b_id = Some(id.to_string());
        self.has_4b = true;
    }

    pub fn model_id_for(&self, expert: ActiveExpert) -> Option<&str> {
        match expert {
            ActiveExpert::Qwen38_4B => self.model_4b_id.as_deref().or(self.model_9b_id.as_deref()),
            ActiveExpert::Qwen38_9B => self.model_9b_id.as_deref().or(self.model_4b_id.as_deref()),
            ActiveExpert::HaecS2 => None,
        }
    }

    pub fn short_status(&self) -> String {
        let label = |id: Option<&String>| {
            id.map(|s| s.trim_end_matches(".gguf").to_string())
                .unwrap_or_else(|| "unknown".to_string())
        };
        match (self.has_4b, self.has_9b) {
            (true, true) => format!(
                "{} + {} (max {})",
                label(self.model_4b_id.as_ref()),
                label(self.model_9b_id.as_ref()),
                self.models_max
            ),
            (true, false) => label(self.model_4b_id.as_ref()).to_string(),
            (false, true) => label(self.model_9b_id.as_ref()).to_string(),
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
    cfg: &RouterConfig,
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
    let (kw, th, lg) = (&cfg.keywords, &cfg.thresholds, &cfg.logits);

    let code_hits = count_hits(&low, &kw.code);
    let logic_hits = count_hits(&low, &kw.logic);
    let marrow_kb_hits = count_hits(&low, &kw.marrow_kb);
    let epistemic_hits =
        count_hits(&low, &kw.epistemic) + usize::from(cfg.mentions_future_year(&low));

    let is_repair = count_hits(&low, &kw.repair) >= 1;
    let is_code_task = is_repair || code_hits >= 1 || probe.code_prob >= th.code_prob;
    let is_deep_reasoning = logic_hits >= 1 || word_count >= th.deep_reasoning_words;
    let epistemic_guard = epistemic_hits >= 1 || probe.refusal_prob >= th.refusal_guard_prob;

    let should_pre_rag = rag_enabled
        && (marrow_kb_hits >= 1
            || probe.retrieve_prob >= th.retrieve_prob
            || (top_rag_score >= th.rag_pre_score
                && (is_code_task || word_count >= th.rag_pre_min_words)));

    // Compute raw gating logits for the 4 cognitive experts: [9b, 4b, haec, oracle].
    let mut z_9b = lg.prior.z_9b;
    let mut z_4b = lg.prior.z_4b;
    let mut z_haec = lg.prior.z_haec;
    let mut z_oracle = lg.prior.z_oracle;

    // Neural signals from haec-s2 CUDA forward probe:
    let code_prob = probe.code_prob.clamp(0.0, 1.0);
    z_9b += lg.probe.code_9b * code_prob;
    z_oracle += lg.probe.retrieve_oracle * probe.retrieve_prob.clamp(0.0, 1.0)
        + lg.probe.code_oracle * code_prob;
    z_haec +=
        lg.probe.confidence_haec * (1.0 - (probe.entropy / lg.probe.entropy_scale).clamp(0.0, 1.0));
    if probe.refusal_prob >= th.refusal_boost_prob {
        z_haec += lg.probe.refusal_haec;
        z_4b += lg.probe.refusal_4b;
    }

    // Structural & domain signals:
    if is_code_task {
        let c = &lg.code;
        z_9b += hit_boost(c.base_9b, c.per_hit_9b, code_hits, c.hit_cap);
        z_oracle += if verify_enabled {
            c.oracle_with_verify
        } else {
            c.oracle_without_verify
        };
        z_4b += c.penalty_4b;
    }
    if is_repair {
        z_9b += lg.repair.z_9b;
        z_oracle += lg.repair.z_oracle;
    }
    if is_deep_reasoning {
        let r = &lg.reasoning;
        z_9b += hit_boost(r.base_9b, r.per_hit_9b, logic_hits, r.hit_cap);
    }
    if marrow_kb_hits >= 1 {
        let k = &lg.marrow_kb;
        z_oracle += hit_boost(k.base_oracle, k.per_hit_oracle, marrow_kb_hits, k.hit_cap);
        z_haec += k.z_haec;
    }
    if top_rag_score > th.rag_boost_score && rag_enabled {
        z_oracle += (top_rag_score * lg.rag.scale).min(lg.rag.cap);
    }

    // Mode preference shaping:
    match mode {
        GenerationMode::DeepThink => {
            z_9b += lg.mode.deep_think_9b;
        }
        GenerationMode::Adaptive => {
            // Let prompt complexity decide cleanly between 4B and 9B.
            if !is_code_task && !is_deep_reasoning {
                z_4b += lg.mode.adaptive_simple_4b;
            }
        }
        GenerationMode::Fast => {
            z_4b += lg.mode.fast_4b;
            if !is_repair {
                z_9b += lg.mode.fast_9b;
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

    let max_repair_hops = if verify_enabled {
        cfg.repair_hops.for_mode(mode)
    } else {
        0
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

pub(super) fn softmax4(logits: [(&'static str, f32); 4]) -> [(&'static str, f32); 4] {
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
    s.push_str("You are haec inside the `human` cognitive MoE framework (marrow v2 CUDA core + Qwen specialist experts + local RAG + zero-escape rustc/Pulley Wasm oracle).\n");

    match expert {
        ActiveExpert::Qwen38_9B => {
            s.push_str(
                "Active specialist: Deep Systems, Rust & Analytical Reasoning Expert (Qwen 9B).\n",
            );
        }
        ActiveExpert::Qwen38_4B => {
            s.push_str(
                "Active specialist: Fast Reasoning, Language & Synthesis Expert (Qwen 4B).\n",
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
