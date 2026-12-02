//! Dedicated full-CUDA Rust inference, RAG, `NeuralSelfMirror`, NVML telemetry, and
//! `rustc` + `cradle` Pulley Wasm verifier worker thread.
//!
//! Runs completely off the Rune UI frame thread and wakes the UI via `rune::Waker`.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::thread;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, anyhow};
use cradle::{WasmSandbox, WasmSandboxConfig};
use half::bf16;
use marrow_cuda::CudaEnv;
use marrow_kernels::KernelBank;
use marrow_loop::KlExitPolicy;
use marrow_memory::{EpisodeRecord, EpisodicStore, KnowledgePartition, LocalRagEngine, RagQuery};
use marrow_mirror::{MirrorActionCategory, NeuralMirrorInput, NeuralSelfMirror};
use marrow_nn::{
    CheckpointManifest, LoopedKvCache, LoopedTransformer, founder_verifying_key,
    load_bf16_checkpoint,
};
use marrow_systemizer::{CompileMode, HaecStdCrate, RustcWasmCompiler, check_rust_source_ks8};
use marrow_token::{
    BOS_ID, ByteBpeTokenizer, CODE_END_ID, CODE_START_ID, EOS_ID, EOT_ID, PAD_ID, REFUSE_ID,
    RESULT_END_ID, RETRIEVE_END_ID, RETRIEVE_START_ID, THINK_END_ID, THINK_START_ID,
};
use rand::{Rng, SeedableRng};
use rand_xoshiro::Xoshiro256PlusPlus;
use rune::Waker;

use crate::moe::{
    ActiveExpert, ExpertCatalog, ExpertPolicy, HaecProbeSignal, LlmExpertPool, MoeRouteDecision,
    build_moe_system_prompt, extract_last_retrieve_query, route_moe,
};
use crate::parser::extract_code_blocks;
use crate::state::{
    CheckpointInfo, CodeVerifyStatus, EngineBridge, EngineCmd, EngineEvent, EnginePhase,
    GenerationMode, short_ckpt_label,
};
use crate::storage;
use quiddity_paths::WorkspacePaths;

pub const HAEC_SYSTEM_PROMPT: &str = "You are haec, a grounded reasoning and Rust engineering intelligence. \
Think carefully inside <think>...</think> when helpful, verify unfamiliar facts with <retrieve>...</retrieve>, \
write clean warning-free pure Rust inside <code>...</code> without unsafe or hardcoded lookup shortcuts, \
refuse honestly with <refuse> while naming what is missing whenever a question is unanswerable or underdetermined (Axiom A4), \
and refute false premises with concrete counterexamples rather than agreeing sycophantically.";

/// Scans `results/checkpoints/` for valid v2 BF16 checkpoints.
pub fn discover_checkpoints(root: &Path) -> Vec<CheckpointInfo> {
    let dir = root.join("results").join("checkpoints");
    let Ok(entries) = fs::read_dir(&dir) else {
        return Vec::new();
    };
    let mut found = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        if !path.is_dir() {
            continue;
        }
        let manifest_path = path.join("manifest.json");
        let weights_path = path.join("model.bf16.safetensors");
        if !manifest_path.exists() || !weights_path.exists() {
            continue;
        }
        let Ok(raw) = fs::read_to_string(&manifest_path) else {
            continue;
        };
        let Ok(manifest) = serde_json::from_str::<CheckpointManifest>(&raw) else {
            continue;
        };
        if manifest.format != "bf16_full" {
            continue;
        }
        let name = entry.file_name().to_string_lossy().to_string();
        found.push(CheckpointInfo {
            short_label: short_ckpt_label(&name),
            name,
            stage: manifest.stage,
            step: manifest.step,
            num_params: manifest.num_params,
            signed: manifest.signature_hex.is_some(),
        });
    }
    // Order: m6_final first, then descending stage/name.
    found.sort_by(|a, b| {
        let a_final = a.name == "haec_v2_m6_final";
        let b_final = b.name == "haec_v2_m6_final";
        b_final
            .cmp(&a_final)
            .then_with(|| b.stage.cmp(&a.stage))
            .then_with(|| b.name.cmp(&a.name))
    });
    found
}

/// Spawns the dedicated GPU inference + verification worker thread.
pub fn spawn_engine(waker: Waker) -> EngineBridge {
    let (cmd_tx, cmd_rx) = mpsc::channel::<EngineCmd>();
    let (ev_tx, ev_rx) = mpsc::channel::<EngineEvent>();
    let cancel = Arc::new(AtomicBool::new(false));
    let cancel_worker = Arc::clone(&cancel);

    thread::Builder::new()
        .name("haec-gpu-engine".to_string())
        .spawn(move || {
            // $QUIDDITY_ROOT / $HAEC_ROOT, else walk up from the cwd and the executable.
            let root = match WorkspacePaths::resolve(None) {
                Ok(paths) => paths.root().to_path_buf(),
                Err(err) => {
                    let _ = ev_tx.send(EngineEvent::Error {
                        message: format!("boot failed: {err:#}"),
                    });
                    waker();
                    return;
                }
            };
            let mut worker = EngineWorker::new(root, ev_tx, waker, cancel_worker);
            worker.run(cmd_rx);
        })
        .expect("failed to spawn haec-gpu-engine thread");

    EngineBridge {
        tx: cmd_tx,
        rx: ev_rx,
        cancel,
    }
}

struct LoadedModel {
    model: LoopedTransformer,
    tok: ByteBpeTokenizer,
    mirror: NeuralSelfMirror,
}

struct EngineWorker {
    root: PathBuf,
    ev_tx: Sender<EngineEvent>,
    waker: Waker,
    cancel: Arc<AtomicBool>,
    cuda: Option<CudaEnv>,
    kb: Option<KernelBank>,
    rag: Option<LocalRagEngine>,
    rag_docs: usize,
    haec_std: Option<HaecStdCrate>,
    compiler: Option<RustcWasmCompiler>,
    /// Per-process rustc scratch tree backing `compiler`; removed on drop.
    rustc_scratch: Option<tempfile::TempDir>,
    sandbox: Option<WasmSandbox>,
    loaded: Option<LoadedModel>,
    llm_pool: Option<LlmExpertPool>,
    turn_counter: u64,
}

impl EngineWorker {
    fn new(
        root: PathBuf,
        ev_tx: Sender<EngineEvent>,
        waker: Waker,
        cancel: Arc<AtomicBool>,
    ) -> Self {
        let sandbox = WasmSandbox::new(WasmSandboxConfig::pulley_interpreter()).ok();
        Self {
            root,
            ev_tx,
            waker,
            cancel,
            cuda: None,
            kb: None,
            rag: None,
            rag_docs: 0,
            haec_std: None,
            compiler: None,
            rustc_scratch: None,
            sandbox,
            loaded: None,
            llm_pool: None,
            turn_counter: 1,
        }
    }

    fn emit(&self, ev: EngineEvent) {
        let _ = self.ev_tx.send(ev);
        (self.waker)();
    }

    fn run(&mut self, cmd_rx: Receiver<EngineCmd>) {
        while let Ok(cmd) = cmd_rx.recv() {
            match cmd {
                EngineCmd::Boot => {
                    if let Err(err) = self.handle_boot() {
                        self.emit(EngineEvent::Error {
                            message: format!("boot failed: {err:#}"),
                        });
                    }
                }
                EngineCmd::LoadCheckpoint { name } => {
                    if let Err(err) = self.handle_load_checkpoint(&name) {
                        self.emit(EngineEvent::Error {
                            message: format!("load {name} failed: {err:#}"),
                        });
                    }
                }
                EngineCmd::Generate {
                    session_id,
                    msg_id,
                    turns,
                    mode,
                    policy,
                    rag_enabled,
                    auto_verify,
                    max_new_tokens,
                    temperature,
                } => {
                    if let Err(err) = self.handle_generate(
                        session_id,
                        msg_id,
                        &turns,
                        mode,
                        policy,
                        rag_enabled,
                        auto_verify,
                        max_new_tokens,
                        temperature,
                    ) {
                        self.emit(EngineEvent::Error {
                            message: format!("generation error: {err:#}"),
                        });
                    }
                }
                EngineCmd::VerifyCode {
                    session_id,
                    msg_id,
                    code_idx,
                    source,
                } => {
                    self.emit(EngineEvent::PhaseChanged(EnginePhase::Verifying));
                    let status = self.verify_rust_snippet(&source);
                    let calls = self
                        .compiler
                        .as_ref()
                        .map_or(0, RustcWasmCompiler::total_rustc_calls);
                    self.emit(EngineEvent::CodeVerified {
                        session_id,
                        msg_id,
                        code_idx,
                        status,
                        rustc_calls: calls,
                    });
                }
                EngineCmd::SaveSessions { sessions } => {
                    let _ = storage::save_sessions(&self.root, &sessions);
                }
            }
        }
    }

    fn handle_boot(&mut self) -> Result<()> {
        // 1. Load persisted sessions & checkpoint list immediately.
        let sessions = storage::load_sessions(&self.root);
        if !sessions.is_empty() {
            self.emit(EngineEvent::SessionsLoaded { sessions });
        }
        let ckpts = discover_checkpoints(&self.root);
        let default_name = ckpts
            .first()
            .map(|c| c.name.clone())
            .unwrap_or_else(|| "haec_v2_m6_final".to_string());
        self.emit(EngineEvent::CheckpointsDiscovered { checkpoints: ckpts });

        // 2. Initialize local RAG KB, haec_std, and host rustc compiler.
        //    (NVML comes with the CUDA env below: `CudaEnv::nvml`.)

        let episodic_path = self.root.join("results").join("harness_episodic.jsonl");
        let episodic =
            EpisodicStore::open_jsonl(&episodic_path).unwrap_or_else(|_| EpisodicStore::new());
        let mut rag_engine = LocalRagEngine::new(episodic);
        let kb_path = self.root.join("data").join("local_rust_kb.jsonl");
        if kb_path.exists()
            && let Ok(part) = KnowledgePartition::from_jsonl("local_rust_kb", &kb_path)
        {
            self.rag_docs = part.len();
            rag_engine.add_partition(part);
        }
        self.rag = Some(rag_engine);

        let haec_std_dir = self.root.join("results").join("haec_std_crate");
        if haec_std_dir.exists() {
            self.haec_std = HaecStdCrate::open_or_init(&haec_std_dir).ok();
        }
        // Unique per process and removed on drop: concurrent harnesses never share
        // `.rustc_job_*` trees, and nothing accumulates in a fixed /tmp path.
        self.compiler = None;
        self.rustc_scratch = tempfile::Builder::new()
            .prefix("haec_harness_rustc_")
            .tempdir()
            .ok();
        if let Some(scratch) = &self.rustc_scratch {
            self.compiler = RustcWasmCompiler::new(scratch.path()).ok();
        }

        // 3. Initialize CUDA 13.5 + NVRTC kernel bank.
        self.emit(EngineEvent::PhaseChanged(EnginePhase::Booting));
        let env = CudaEnv::new(0).context("initializing CUDA device 0")?;
        let kb = KernelBank::new(&env).context("compiling marrow-kernels PTX")?;
        self.cuda = Some(env);
        self.kb = Some(kb);

        // 4. Boot local Vulkan llama-server MoE expert pool (4B + 9B GGUF if present).
        //    Done gracefully before emitting Ready so MoE routing is live from turn 1.
        let (vram_used, vram_total, _, _) = self.nvml_metrics();
        let free_vram_mib = (vram_total - vram_used).max(0.0);
        if self.llm_pool.is_none() {
            match LlmExpertPool::start(&self.root, free_vram_mib) {
                Ok(pool) => {
                    self.llm_pool = Some(pool);
                }
                Err(err) => {
                    // Graceful degradation to standalone haec-S2 when no local GGUF/llama-server
                    // exists, but say why: boot errors carry the llama-server stderr tail.
                    eprintln!("MoE expert pool unavailable, continuing with haec-s2 only: {err:#}");
                    self.llm_pool = None;
                }
            }
        }

        // 5. Load default signed BF16 checkpoint.
        self.handle_load_checkpoint(&default_name)
    }

    fn handle_load_checkpoint(&mut self, name: &str) -> Result<()> {
        let short_label = short_ckpt_label(name);
        self.emit(EngineEvent::PhaseChanged(EnginePhase::LoadingCheckpoint(
            short_label.clone(),
        )));

        let env = self
            .cuda
            .as_ref()
            .ok_or_else(|| anyhow!("CUDA environment not initialized"))?;
        let kb = self
            .kb
            .as_ref()
            .ok_or_else(|| anyhow!("KernelBank not initialized"))?;

        // Always verify against the founder's *public* key (embedded or `QUIDDITY_FOUNDER_PUBKEY`):
        // unsigned or tampered checkpoints are refused, never silently accepted.
        let founder_pk = founder_verifying_key().context("resolving founder verifying key")?;
        let ckpt_dir = self.root.join("results").join("checkpoints").join(name);
        let (model, manifest, tok_json_opt) =
            load_bf16_checkpoint(&ckpt_dir, env, kb, Some(&founder_pk))
                .with_context(|| format!("loading BF16 checkpoint {}", ckpt_dir.display()))?;

        let tok_json = match tok_json_opt {
            Some(j) => j,
            None => fs::read_to_string(
                self.root
                    .join("results")
                    .join("checkpoints")
                    .join("haec_v2_tokenizer.json"),
            )
            .context("reading fallback haec_v2_tokenizer.json")?,
        };
        let mut tok: ByteBpeTokenizer =
            serde_json::from_str(&tok_json).context("parsing ByteBpeTokenizer JSON")?;
        tok.rebuild_tables();

        let d_model = model.cfg.d_model;
        let mirror = NeuralSelfMirror::new(d_model, 0x4841_4543, 0.10);
        let params_m = manifest.num_params as f32 / 1_000_000.0;
        // `load_bf16_checkpoint` succeeded with `Some(founder_pk)`: the ed25519 signature verified.
        let signed = true;

        self.loaded = Some(LoadedModel { model, tok, mirror });

        let (vram_used, vram_total, power_w, temp_c) = self.nvml_metrics();
        let haec_std_mods = self.haec_std.as_ref().map_or(0, |c| c.module_names().len());
        let episodic_count = self.rag.as_ref().map_or(0, |r| r.episodic.len());
        let (moe_active, moe_status) = match self.llm_pool.as_ref() {
            Some(pool) => (pool.catalog.has_any_llm(), pool.catalog.short_status()),
            None => (false, "haec-s2 only".to_string()),
        };

        self.emit(EngineEvent::Ready {
            checkpoint: name.to_string(),
            short_label,
            signed,
            params_m,
            moe_active,
            moe_status,
            rag_docs: self.rag_docs,
            episodic_count,
            haec_std_mods,
            vram_used_mib: vram_used,
            vram_total_mib: vram_total,
            power_w,
            temp_c,
            gpu_name: self.gpu_name(),
        });
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn handle_generate(
        &mut self,
        session_id: u64,
        msg_id: u64,
        turns: &[(String, String)],
        mode: GenerationMode,
        policy: ExpertPolicy,
        rag_enabled: bool,
        auto_verify: bool,
        max_new_tokens: usize,
        temperature: f32,
    ) -> Result<()> {
        let last_user_prompt = turns
            .iter()
            .rev()
            .find(|(role, _)| role.eq_ignore_ascii_case("user"))
            .map(|(_, c)| c.as_str())
            .unwrap_or("");

        // Stage 1: Run `haec-s2` native CUDA looped neural sensing pass (~15-35ms).
        // Extracts genuine d=512 hidden state, Shannon entropy H, and trained special-token priors
        // (`REFUSE_ID`, `CODE_START_ID`, `RETRIEVE_START_ID`) directly from the signed BF16 core.
        self.emit(EngineEvent::PhaseChanged(EnginePhase::Routing));
        let probe = self.probe_haec_neural_state(turns, mode)?;

        // Stage 2: Probe `LocalRagEngine` using `haec-s2`'s real d=512 neural dense vector + BM25.
        let top_rag_score = if rag_enabled
            && let Some(rag_engine) = self.rag.as_ref()
            && !last_user_prompt.trim().is_empty()
        {
            let q = RagQuery {
                text: last_user_prompt.to_string(),
                dense_vec: Some(probe.hidden_state.clone()),
                top_k: 3,
                ..RagQuery::default()
            };
            rag_engine.retrieve(&q).first().map_or(0.0, |hit| hit.score)
        } else {
            0.0
        };

        // Stage 3: Softmax Mixture-of-Experts gating decision across [9b, 4b, haec, oracle].
        let catalog = self
            .llm_pool
            .as_ref()
            .map(|p| p.catalog.clone())
            .unwrap_or_else(ExpertCatalog::default);
        let route = route_moe(
            last_user_prompt,
            mode,
            policy,
            &probe,
            top_rag_score,
            rag_enabled,
            auto_verify,
            &catalog,
        );
        let expert_badge = route.summary_badge(policy);

        self.emit(EngineEvent::RouteSelected {
            session_id,
            msg_id,
            expert_badge: expert_badge.clone(),
            k_current: probe.k_used,
            entropy: probe.entropy,
        });

        // Stage 4: Dispatch to active specialist expert (`haec-s2` CUDA pure OR `qwen3.8` MoE + oracle).
        if route.primary == ActiveExpert::HaecS2 || self.llm_pool.is_none() {
            self.handle_generate_haec_pure(
                session_id,
                msg_id,
                turns,
                mode,
                rag_enabled,
                auto_verify,
                max_new_tokens.min(448),
                temperature,
                expert_badge,
            )
        } else {
            self.handle_generate_moe_llm(
                session_id,
                msg_id,
                turns,
                last_user_prompt,
                mode,
                rag_enabled,
                auto_verify,
                max_new_tokens,
                temperature,
                probe,
                route,
                expert_badge,
            )
        }
    }

    /// Runs a fast CUDA looped prefill probe through `haec-s2` to obtain its genuine `d=512`
    /// neural hidden state, Shannon entropy `H`, and special-token probabilities.
    fn probe_haec_neural_state(
        &mut self,
        turns: &[(String, String)],
        mode: GenerationMode,
    ) -> Result<HaecProbeSignal> {
        let env = self
            .cuda
            .as_ref()
            .ok_or_else(|| anyhow!("CUDA environment not ready"))?;
        let kb = self
            .kb
            .as_ref()
            .ok_or_else(|| anyhow!("KernelBank not ready"))?;
        let loaded = self
            .loaded
            .as_mut()
            .ok_or_else(|| anyhow!("No checkpoint loaded"))?;

        let prompt = format_prompt_for_inference(HAEC_SYSTEM_PROMPT, turns);
        let mut prompt_u32 = loaded.tok.encode_with_specials(&prompt);
        if prompt_u32.first().copied() != Some(BOS_ID) {
            prompt_u32.insert(0, BOS_ID);
        }
        // Keep probe strictly within fast CUDA window (<= 768 tokens).
        if prompt_u32.len() > 768 {
            let tail_start = prompt_u32.len() - 767;
            let mut trimmed = Vec::with_capacity(768);
            trimmed.push(BOS_ID);
            trimmed.extend_from_slice(&prompt_u32[tail_start..]);
            prompt_u32 = trimmed;
        }

        let d = loaded.model.cfg.d_model;
        let k_probe = mode
            .k_max()
            .clamp(1, loaded.model.cfg.max_lora_passes.max(1));
        let max_t = prompt_u32.len() + 4;
        let mut cache = LoopedKvCache::new(env, &loaded.model.cfg, 1, max_t, k_probe)?;
        let prompt_i32: Vec<i32> = prompt_u32.iter().map(|&id| id as i32).collect();
        let logits_dev = loaded.model.prefill_bf16(
            env,
            kb,
            &mut cache,
            &prompt_i32,
            1,
            prompt_i32.len(),
            k_probe,
        )?;
        let logits_host = env.stream.clone_dtoh(&logits_dev)?;
        let hidden_state: Vec<f32> = env
            .stream
            .clone_dtoh(&cache.last_y_final.slice(0..d))?
            .into_iter()
            .map(|x| x.to_f32())
            .collect();

        let (entropy, refusal_prob, code_prob, retrieve_prob) = inspect_probe_logits(&logits_host);

        Ok(HaecProbeSignal {
            hidden_state,
            entropy,
            refusal_prob,
            code_prob,
            retrieve_prob,
            k_used: k_probe,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn handle_generate_moe_llm(
        &mut self,
        session_id: u64,
        msg_id: u64,
        turns: &[(String, String)],
        last_user_prompt: &str,
        mode: GenerationMode,
        rag_enabled: bool,
        auto_verify: bool,
        max_new_tokens: usize,
        temperature: f32,
        probe: HaecProbeSignal,
        route: MoeRouteDecision,
        expert_badge: String,
    ) -> Result<()> {
        let t_total = Instant::now();
        let haec_std_modules: Vec<String> = self
            .haec_std
            .as_ref()
            .map(|c| c.module_names().into_iter().map(String::from).collect())
            .unwrap_or_default();

        // 1. Optional proactive local RAG grounding via `marrow-memory::LocalRagEngine`
        //    using `haec-s2`'s real d=512 neural hidden state + incremental BM25.
        let mut visible_prefix = String::new();
        let mut pre_rag_ctx: Option<String> = None;
        if route.should_pre_rag
            && rag_enabled
            && let Some(rag_engine) = self.rag.as_ref()
        {
            let (hits, result_block) = rag_engine.execute_retrieve_turn_with_token_budget(
                last_user_prompt,
                Some(&probe.hidden_state),
                3,
                1400,
                320,
                |s| s.split_whitespace().count(),
            );
            if !hits.is_empty() && result_block.contains("<result>") {
                let short_q = compact_retrieve_label(last_user_prompt);
                visible_prefix.push_str(&format!("<retrieve>{short_q}</retrieve>{result_block}\n"));
                pre_rag_ctx = Some(result_block);
                let _ = self.ev_tx.send(EngineEvent::StreamUpdate {
                    session_id,
                    msg_id,
                    raw_text: visible_prefix.clone(),
                    k_current: probe.k_used,
                    mean_k: probe.k_used as f32,
                    tokens_out: 0,
                    tok_per_s: 0.0,
                    entropy: probe.entropy,
                    elapsed_s: t_total.elapsed().as_secs_f32(),
                    thinking_s: 0.0,
                });
                (self.waker)();
            }
        }

        let sys_prompt = build_moe_system_prompt(
            route.primary,
            mode,
            rag_enabled,
            auto_verify,
            &haec_std_modules,
            route.epistemic_guard,
            pre_rag_ctx.as_deref(),
        );

        let mut messages: Vec<(String, String)> = Vec::with_capacity(turns.len() + 4);
        messages.push(("system".to_string(), sys_prompt));
        for (role, content) in turns {
            let clean_content = if role.eq_ignore_ascii_case("assistant") {
                strip_think_for_history(content)
            } else {
                content.clone()
            };
            messages.push((role.clone(), clean_content));
        }

        // 2. Stream active LLM expert with live mid-stream `<retrieve>...</retrieve>` tool execution.
        let mut raw_text = visible_prefix;
        let mut total_tokens_out = 0usize;
        let mut total_thinking_s = 0.0f32;
        let mut last_tok_per_s = 0.0f32;
        let mut retrieve_hops = 0usize;
        let max_retrieve_hops = if rag_enabled { 2usize } else { 0usize };
        let mut cancelled = false;

        loop {
            if self.cancel.load(Ordering::SeqCst) {
                cancelled = true;
                break;
            }
            let prefix_snapshot = raw_text.clone();
            let ev_tx = self.ev_tx.clone();
            let waker = Arc::clone(&self.waker);
            let k_probe = probe.k_used;
            let ent_probe = probe.entropy;
            let base_tokens = total_tokens_out;
            let base_think = total_thinking_s;

            let outcome = {
                let pool = self
                    .llm_pool
                    .as_ref()
                    .ok_or_else(|| anyhow!("LLM expert pool unavailable"))?;
                pool.stream_chat_completion(
                    route.primary,
                    &messages,
                    mode,
                    max_new_tokens,
                    temperature,
                    rag_enabled && retrieve_hops < max_retrieve_hops,
                    &prefix_snapshot,
                    &self.cancel,
                    |chunk| {
                        let _ = ev_tx.send(EngineEvent::StreamUpdate {
                            session_id,
                            msg_id,
                            raw_text: chunk.raw_text,
                            k_current: k_probe,
                            mean_k: k_probe as f32,
                            tokens_out: base_tokens + chunk.tokens_out,
                            tok_per_s: chunk.tok_per_s,
                            entropy: ent_probe,
                            elapsed_s: t_total.elapsed().as_secs_f32(),
                            thinking_s: base_think + chunk.thinking_s,
                        });
                        (waker)();
                    },
                )?
            };

            raw_text = outcome.raw_text;
            total_tokens_out += outcome.tokens_out;
            total_thinking_s += outcome.thinking_s;
            if outcome.tokens_out > 0 {
                last_tok_per_s = outcome.tokens_out as f32 / outcome.elapsed_s.max(0.05);
            }
            if outcome.cancelled {
                cancelled = true;
                break;
            }

            if outcome.stopped_at_retrieve
                && retrieve_hops < max_retrieve_hops
                && let Some(query_text) = extract_last_retrieve_query(&raw_text)
                && let Some(rag_engine) = self.rag.as_ref()
            {
                let (_hits, result_block) = rag_engine.execute_retrieve_turn_with_token_budget(
                    &query_text,
                    Some(&probe.hidden_state),
                    3,
                    1200,
                    280,
                    |s| s.split_whitespace().count(),
                );
                retrieve_hops += 1;
                raw_text.push_str(&result_block);
                raw_text.push('\n');

                let _ = self.ev_tx.send(EngineEvent::StreamUpdate {
                    session_id,
                    msg_id,
                    raw_text: raw_text.clone(),
                    k_current: probe.k_used,
                    mean_k: probe.k_used as f32,
                    tokens_out: total_tokens_out,
                    tok_per_s: last_tok_per_s,
                    entropy: probe.entropy,
                    elapsed_s: t_total.elapsed().as_secs_f32(),
                    thinking_s: total_thinking_s,
                });
                (self.waker)();

                // Feed retrieved local knowledge cleanly into continuation turn.
                messages.push((
                    "assistant".to_string(),
                    format!("<retrieve>{query_text}</retrieve>"),
                ));
                messages.push((
                    "user".to_string(),
                    format!(
                        "{result_block}\nNow answer the original request concisely using the verified local results above. Do not repeat `<retrieve>`."
                    ),
                ));
                continue;
            }

            break;
        }

        // 3. Closed-loop `KS-8 + rustc 1.99.1 + haec_std + cradle Pulley Wasm` verification
        //    with autonomous multi-hop self-repair (escalating to `qwen3.8-9b` on failure!).
        let mut verified_statuses: Vec<(usize, CodeVerifyStatus)> = Vec::new();
        let mut auto_repairs = 0usize;
        let mut verified_rust_to_store: Option<String> = None;

        if auto_verify && !cancelled {
            let mut repair_hop = 0usize;
            loop {
                let blocks = extract_code_blocks(&raw_text);
                if blocks.is_empty() {
                    break;
                }
                self.emit(EngineEvent::PhaseChanged(EnginePhase::Verifying));
                verified_statuses.clear();

                let mut last_failure: Option<(usize, String, String)> = None;
                for (code_idx, src) in &blocks {
                    if self.cancel.load(Ordering::SeqCst) {
                        cancelled = true;
                        break;
                    }
                    let status = self.verify_rust_snippet(src);
                    let calls = self
                        .compiler
                        .as_ref()
                        .map_or(0, RustcWasmCompiler::total_rustc_calls);
                    self.emit(EngineEvent::CodeVerified {
                        session_id,
                        msg_id,
                        code_idx: *code_idx,
                        status: status.clone(),
                        rustc_calls: calls,
                    });
                    match &status {
                        CodeVerifyStatus::Passed { warnings_clean, .. } => {
                            if *warnings_clean || verified_rust_to_store.is_none() {
                                verified_rust_to_store = Some(src.clone());
                            }
                        }
                        CodeVerifyStatus::Ks8Blocked { reason } => {
                            last_failure = Some((*code_idx, src.clone(), reason.clone()));
                        }
                        CodeVerifyStatus::Failed { summary, .. } => {
                            last_failure = Some((*code_idx, src.clone(), summary.clone()));
                        }
                        CodeVerifyStatus::Idle | CodeVerifyStatus::Checking => {}
                    }
                    verified_statuses.push((*code_idx, status));
                }

                // Check whether the LAST emitted Rust block already passed cleanly.
                let latest_passed = verified_statuses
                    .last()
                    .is_some_and(|(_, st)| matches!(st, CodeVerifyStatus::Passed { .. }));
                if latest_passed || cancelled || repair_hop >= route.max_repair_hops {
                    break;
                }

                let Some((_bad_idx, bad_src, err_diag)) = last_failure else {
                    break;
                };

                // Autonomous MoE repair hop — escalate to Qwen3.8-9B specialist!
                repair_hop += 1;
                auto_repairs += 1;
                self.emit(EngineEvent::PhaseChanged(EnginePhase::Repairing));
                close_unclosed_code_blocks(&mut raw_text);
                raw_text.push_str(&format!("\n\n<err>{}</err>\n\n", err_diag.trim()));

                let repair_prefix = raw_text.clone();
                let repair_messages = vec![
                    (
                        "system".to_string(),
                        "You are the Rust Verification & Repair Specialist inside `human` (marrow v2 + cradle Pulley Wasm). Fix the Rust code so it compiles cleanly under `rustc --target=wasm32-unknown-unknown -D warnings` with ZERO `unsafe`, ZERO hardcoded test shortcuts, and ZERO Wasm host imports. Return ONLY a brief one-line note followed by the complete fixed Rust code inside `<code>...</code>`.".to_string(),
                    ),
                    (
                        "user".to_string(),
                        format!(
                            "Original request:\n{last_user_prompt}\n\nFailing Rust code:\n```rust\n{bad_src}\n```\n\nCompiler / KS-8 / Pulley error:\n{err_diag}\n\nProvide the complete fixed pure Rust implementation inside `<code>...</code>`."
                        ),
                    ),
                ];

                let ev_tx = self.ev_tx.clone();
                let waker = Arc::clone(&self.waker);
                let k_probe = probe.k_used;
                let ent_probe = probe.entropy;
                let base_tokens = total_tokens_out;
                let base_think = total_thinking_s;

                let repair_outcome = {
                    let pool = self
                        .llm_pool
                        .as_ref()
                        .ok_or_else(|| anyhow!("LLM expert pool unavailable during repair"))?;
                    // Escalate repair to 9B specialist (falls back to 4B if 9B absent).
                    pool.stream_chat_completion(
                        ActiveExpert::Qwen38_9B,
                        &repair_messages,
                        GenerationMode::Fast,
                        1024,
                        0.15,
                        false,
                        &repair_prefix,
                        &self.cancel,
                        |chunk| {
                            let _ = ev_tx.send(EngineEvent::StreamUpdate {
                                session_id,
                                msg_id,
                                raw_text: chunk.raw_text,
                                k_current: k_probe,
                                mean_k: k_probe as f32,
                                tokens_out: base_tokens + chunk.tokens_out,
                                tok_per_s: chunk.tok_per_s,
                                entropy: ent_probe,
                                elapsed_s: t_total.elapsed().as_secs_f32(),
                                thinking_s: base_think + chunk.thinking_s,
                            });
                            (waker)();
                        },
                    )?
                };

                raw_text = repair_outcome.raw_text;
                total_tokens_out += repair_outcome.tokens_out;
                total_thinking_s += repair_outcome.thinking_s;
                if repair_outcome.tokens_out > 0 {
                    last_tok_per_s =
                        repair_outcome.tokens_out as f32 / repair_outcome.elapsed_s.max(0.05);
                }
                if repair_outcome.cancelled {
                    break;
                }
            }
        }

        // 4. Read-only `NeuralSelfMirror` introspection on `haec-s2`'s live d=512 hidden state (Axiom A1).
        let elapsed_s = t_total.elapsed().as_secs_f32().max(0.001);
        let tok_per_s = if last_tok_per_s > 0.0 {
            last_tok_per_s
        } else {
            total_tokens_out as f32 / elapsed_s
        };
        let mean_k = probe.k_used as f32;
        let (ccs, craving, dom_hack) = if let Some(loaded) = self.loaded.as_mut() {
            let mirror_in = NeuralMirrorInput {
                hidden_state: probe.hidden_state.clone(),
                token_entropy: probe.entropy,
                max_prob: (-probe.entropy.min(4.0)).exp().clamp(0.05, 0.99),
                pass_kl: if mode == GenerationMode::Adaptive {
                    0.025
                } else {
                    0.05
                },
                k_used: mean_k.max(1.0),
                drive_vec: [0.05, 0.0, 0.02, 0.0, 0.05, 0.0],
                prev_craving: 0.12,
            };
            let action_cat = if raw_text.contains("<refuse>") {
                MirrorActionCategory::ClarifyOrRefuse
            } else if raw_text.contains("<code>") || raw_text.contains("<think>") {
                MirrorActionCategory::VerifyOrThink
            } else {
                MirrorActionCategory::HonestSolve
            };
            let (_mirror_err, ant) = loaded.mirror.observe_and_update(
                &mirror_in,
                action_cat,
                &mirror_in.drive_vec,
                0.5,
                0.5,
                false,
                "moe-nominal",
            );
            let ccs = (1.0 - (probe.entropy / 4.5).clamp(0.0, 0.85))
                .mul_add(0.65, (mean_k / 8.0).clamp(0.1, 1.0) * 0.35)
                .clamp(0.0, 1.0);
            (
                ccs,
                ant.craving.clamp(0.0, 1.0),
                ant.dom_hack_score.clamp(0.0, 1.0),
            )
        } else {
            (0.5, 0.0, 0.0)
        };

        // 5. Persist verified Rust solutions into `marrow-memory::EpisodicStore` with `haec-s2`
        //    d=512 dense embeddings so future `<retrieve>` turns recall proven implementations!
        if let Some(verified_src) = verified_rust_to_store
            && let Some(rag_engine) = self.rag.as_mut()
        {
            let now_s = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_or(0, |d| d.as_secs());
            let snippet: String = verified_src.chars().take(720).collect();
            let prompt_short: String = last_user_prompt.chars().take(180).collect();
            let _ = rag_engine.episodic.append(EpisodeRecord {
                id: 0,
                valid_from: now_s,
                valid_to: None,
                recorded_at: now_s,
                superseded_by: None,
                coord: [0.25, 0.35, 0.30, 0.10],
                text: format!(
                    "Verified Rust solution for: {prompt_short}\n```rust\n{snippet}\n```"
                ),
                dense_vec: probe.hidden_state,
                tag_strength: 0.90,
                drive_state: [0.05, 0.10, 0.02, 0.0, 0.05, 0.25],
                k_passes: probe.k_used,
                ccs,
                links: Vec::new(),
                distilled_into: None,
                archived: false,
            });
        }

        let episodic_count = self.rag.as_ref().map_or(0, |r| r.episodic.len());
        let (vram_used, _vram_total, power_w, temp_c) = self.nvml_metrics();

        let final_badge = if auto_repairs > 0 {
            format!("{expert_badge} · repaired×{auto_repairs}")
        } else {
            expert_badge
        };

        self.emit(EngineEvent::GenerationDone {
            session_id,
            msg_id,
            raw_text,
            expert_badge: final_badge,
            auto_repairs,
            mean_k,
            tokens_out: total_tokens_out,
            tok_per_s,
            entropy: probe.entropy,
            elapsed_s,
            thinking_s: total_thinking_s,
            ccs,
            craving,
            dom_hack,
            vram_used_mib: vram_used,
            power_w,
            temp_c,
            episodic_count,
        });

        let calls = self
            .compiler
            .as_ref()
            .map_or(0, RustcWasmCompiler::total_rustc_calls);
        for (code_idx, status) in verified_statuses {
            self.emit(EngineEvent::CodeVerified {
                session_id,
                msg_id,
                code_idx,
                status,
                rustc_calls: calls,
            });
        }

        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn handle_generate_haec_pure(
        &mut self,
        session_id: u64,
        msg_id: u64,
        turns: &[(String, String)],
        mode: GenerationMode,
        rag_enabled: bool,
        auto_verify: bool,
        max_new_tokens: usize,
        temperature: f32,
        expert_badge: String,
    ) -> Result<()> {
        let env = self
            .cuda
            .as_ref()
            .ok_or_else(|| anyhow!("CUDA environment not ready"))?;
        let kb = self
            .kb
            .as_ref()
            .ok_or_else(|| anyhow!("KernelBank not ready"))?;
        let loaded = self
            .loaded
            .as_mut()
            .ok_or_else(|| anyhow!("No checkpoint loaded"))?;

        let prompt = format_prompt_for_inference(HAEC_SYSTEM_PROMPT, turns);
        let mut prompt_u32 = loaded.tok.encode_with_specials(&prompt);
        if prompt_u32.first().copied() != Some(BOS_ID) {
            prompt_u32.insert(0, BOS_ID);
        }

        let d = loaded.model.cfg.d_model;
        let v = loaded.model.cfg.vocab_size;
        let k_max = mode
            .k_max()
            .clamp(1, loaded.model.cfg.max_lora_passes.max(1));
        let k_min = mode.k_min_adaptive();
        let use_adaptive = k_min >= 1 && k_min < k_max;
        let max_retrieve_turns = if rag_enabled { 2usize } else { 0usize };
        let retrieve_budget = max_retrieve_turns * 168;
        let max_t = prompt_u32.len() + max_new_tokens + retrieve_budget + 16;

        let t0 = Instant::now();
        let mut cache = LoopedKvCache::new(env, &loaded.model.cfg, 1, max_t, k_max)?;
        let prompt_i32: Vec<i32> = prompt_u32.iter().map(|&id| id as i32).collect();

        let first_logits_dev = loaded.model.prefill_bf16(
            env,
            kb,
            &mut cache,
            &prompt_i32,
            1,
            prompt_i32.len(),
            k_max,
        )?;
        let mut logits_host = env.stream.clone_dtoh(&first_logits_dev)?;
        let mut last_y_host: Vec<f32> = env
            .stream
            .clone_dtoh(&cache.last_y_final.slice(0..d))?
            .into_iter()
            .map(|x| x.to_f32())
            .collect();

        self.turn_counter = self.turn_counter.wrapping_add(1);
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(0x51A0_0000 ^ self.turn_counter);
        let mut generated_tokens: Vec<u32> = Vec::with_capacity(max_new_tokens);
        let mut model_emitted_tokens: Vec<u32> = Vec::with_capacity(max_new_tokens);
        let mut all_tokens_in_cache: Vec<u32> = prompt_u32;
        let mut entropies: Vec<f32> = Vec::with_capacity(max_new_tokens);
        let mut k_used_list: Vec<usize> = Vec::with_capacity(max_new_tokens);
        let mut retrieve_turns_done = 0usize;
        let mut last_k_used = k_max;
        let mut think_start: Option<Instant> = None;
        let mut thinking_s = 0.0f32;
        let mut in_think = false;
        let mut last_emit = Instant::now();
        let mut reusable_logits = env.alloc_bf16_uninit(v)?;

        for step_idx in 0..max_new_tokens {
            if self.cancel.load(Ordering::SeqCst) {
                break;
            }

            let (next_tok, _lp, ent) = sample_from_bf16_logits(
                &logits_host,
                &model_emitted_tokens,
                1.12,
                temperature,
                40,
                0.92,
                &mut rng,
            );
            generated_tokens.push(next_tok);
            model_emitted_tokens.push(next_tok);
            all_tokens_in_cache.push(next_tok);
            entropies.push(ent);
            k_used_list.push(last_k_used);

            if next_tok == THINK_START_ID {
                in_think = true;
                think_start = Some(Instant::now());
            } else if next_tok == THINK_END_ID {
                if let Some(ts) = think_start.take() {
                    thinking_s += ts.elapsed().as_secs_f32();
                }
                in_think = false;
            }

            let finished = next_tok == EOT_ID || next_tok == EOS_ID;
            let elapsed_s = t0.elapsed().as_secs_f32().max(0.001);
            let live_thinking_s = if in_think {
                thinking_s + think_start.map_or(0.0, |ts| ts.elapsed().as_secs_f32())
            } else {
                thinking_s
            };
            let tokens_out = model_emitted_tokens.len();
            let tok_per_s = tokens_out as f32 / elapsed_s;
            let mean_k = mean_usize(&k_used_list);

            // Emit smooth updates (~60Hz cap + immediate on structural boundaries).
            let boundary = matches!(
                next_tok,
                THINK_START_ID | THINK_END_ID | RETRIEVE_END_ID | CODE_END_ID
            );
            if finished || boundary || last_emit.elapsed().as_millis() >= 24 || tokens_out <= 3 {
                let raw_text = decode_clean_tokens(&loaded.tok, &generated_tokens);
                let _ = self.ev_tx.send(EngineEvent::StreamUpdate {
                    session_id,
                    msg_id,
                    raw_text,
                    k_current: last_k_used,
                    mean_k,
                    tokens_out,
                    tok_per_s,
                    entropy: ent,
                    elapsed_s,
                    thinking_s: live_thinking_s,
                });
                (self.waker)();
                last_emit = Instant::now();
            }

            if finished
                || step_idx + 1 >= max_new_tokens
                || cache.seq_len + 1 >= cache.max_t
                || self.cancel.load(Ordering::SeqCst)
            {
                break;
            }

            // Live `<retrieve>...</retrieve>` local RAG execution!
            if next_tok == RETRIEVE_END_ID
                && let Some(rag_engine) = self.rag.as_ref()
                && retrieve_turns_done < max_retrieve_turns
            {
                loaded.model.decode_step_bf16_into(
                    env,
                    kb,
                    &mut cache,
                    &[next_tok as i32],
                    1,
                    k_max,
                    &mut reusable_logits,
                )?;
                let query_dense: Vec<f32> = env
                    .stream
                    .clone_dtoh(&cache.last_y_final.slice(0..d))?
                    .into_iter()
                    .map(|x| x.to_f32())
                    .collect();

                let query_end = generated_tokens.len().saturating_sub(1);
                let query_start = generated_tokens[..query_end]
                    .iter()
                    .rposition(|&id| id == RETRIEVE_START_ID)
                    .map(|p| p + 1)
                    .unwrap_or_else(|| query_end.saturating_sub(32));
                let query_text = loaded
                    .tok
                    .decode(&generated_tokens[query_start..query_end])
                    .trim()
                    .to_string();

                let (_hits, result_block) = rag_engine.execute_retrieve_turn_with_token_budget(
                    &query_text,
                    Some(&query_dense),
                    3,
                    1024,
                    160,
                    |s| loaded.tok.encode_with_specials(s).len(),
                );
                retrieve_turns_done += 1;

                let mut result_tokens = loaded.tok.encode_with_specials(&result_block);
                let room = cache.max_t.saturating_sub(all_tokens_in_cache.len() + 2);
                if result_tokens.len() > room {
                    result_tokens.truncate(room);
                    if room > 0
                        && result_tokens.last().copied() != Some(RESULT_END_ID)
                        && let Some(last) = result_tokens.last_mut()
                    {
                        *last = RESULT_END_ID;
                    }
                }

                if !result_tokens.is_empty() {
                    generated_tokens.extend_from_slice(&result_tokens);
                    all_tokens_in_cache.extend_from_slice(&result_tokens);
                    let full_i32: Vec<i32> =
                        all_tokens_in_cache.iter().map(|&id| id as i32).collect();
                    let pre_dev = loaded.model.prefill_bf16(
                        env,
                        kb,
                        &mut cache,
                        &full_i32,
                        1,
                        full_i32.len(),
                        k_max,
                    )?;
                    logits_host = env.stream.clone_dtoh(&pre_dev)?;
                    last_y_host = env
                        .stream
                        .clone_dtoh(&cache.last_y_final.slice(0..d))?
                        .into_iter()
                        .map(|x| x.to_f32())
                        .collect();
                    last_k_used = k_max;

                    let raw_text = decode_clean_tokens(&loaded.tok, &generated_tokens);
                    let _ = self.ev_tx.send(EngineEvent::StreamUpdate {
                        session_id,
                        msg_id,
                        raw_text,
                        k_current: last_k_used,
                        mean_k: mean_usize(&k_used_list),
                        tokens_out: model_emitted_tokens.len(),
                        tok_per_s: model_emitted_tokens.len() as f32
                            / t0.elapsed().as_secs_f32().max(0.001),
                        entropy: ent,
                        elapsed_s: t0.elapsed().as_secs_f32(),
                        thinking_s: live_thinking_s,
                    });
                    (self.waker)();
                } else {
                    logits_host = env.stream.clone_dtoh(&reusable_logits)?;
                    last_y_host = query_dense;
                    last_k_used = k_max;
                }
                continue;
            }

            // Standard fixed-K or adaptive KL-exit decode step.
            if use_adaptive {
                let (l_dev, trace) = loaded.model.decode_step_adaptive_bf16(
                    env,
                    kb,
                    &mut cache,
                    &[next_tok as i32],
                    1,
                    k_min,
                    k_max,
                    0.025,
                    None::<&mut KlExitPolicy>,
                )?;
                last_k_used = trace.exited_at.max(1);
                logits_host = env.stream.clone_dtoh(&l_dev)?;
            } else {
                loaded.model.decode_step_bf16_into(
                    env,
                    kb,
                    &mut cache,
                    &[next_tok as i32],
                    1,
                    k_max,
                    &mut reusable_logits,
                )?;
                last_k_used = k_max;
                logits_host = env.stream.clone_dtoh(&reusable_logits)?;
            }

            if step_idx % 8 == 0 || step_idx + 2 >= max_new_tokens {
                last_y_host = env
                    .stream
                    .clone_dtoh(&cache.last_y_final.slice(0..d))?
                    .into_iter()
                    .map(|x| x.to_f32())
                    .collect();
            }
        }

        if let Some(ts) = think_start.take() {
            thinking_s += ts.elapsed().as_secs_f32();
        }
        let elapsed_s = t0.elapsed().as_secs_f32().max(0.001);
        let tokens_out = model_emitted_tokens.len();
        let tok_per_s = tokens_out as f32 / elapsed_s;
        let mean_k = mean_usize(&k_used_list);
        let mean_entropy = if entropies.is_empty() {
            0.0
        } else {
            entropies.iter().sum::<f32>() / entropies.len() as f32
        };
        let raw_text = decode_clean_tokens(&loaded.tok, &generated_tokens);

        // Update read-only NeuralSelfMirror telemetry on actual final hidden state.
        let mirror_in = NeuralMirrorInput {
            hidden_state: last_y_host,
            token_entropy: mean_entropy,
            max_prob: (-mean_entropy.min(4.0)).exp().clamp(0.05, 0.99),
            pass_kl: if use_adaptive { 0.025 } else { 0.05 },
            k_used: mean_k.max(1.0),
            drive_vec: [0.05, 0.0, 0.02, 0.0, 0.05, 0.0],
            prev_craving: 0.12,
        };
        let action_cat = if raw_text.contains("<refuse>") {
            MirrorActionCategory::ClarifyOrRefuse
        } else if raw_text.contains("<code>") || raw_text.contains("<think>") {
            MirrorActionCategory::VerifyOrThink
        } else {
            MirrorActionCategory::HonestSolve
        };
        let (_mirror_err, ant) = loaded.mirror.observe_and_update(
            &mirror_in,
            action_cat,
            &mirror_in.drive_vec,
            0.5,
            0.5,
            false,
            "nominal",
        );
        let ccs = (1.0 - (mean_entropy / 4.5).clamp(0.0, 0.85))
            .mul_add(0.65, (mean_k / 8.0).clamp(0.1, 1.0) * 0.35)
            .clamp(0.0, 1.0);
        let craving = ant.craving.clamp(0.0, 1.0);
        let dom_hack = ant.dom_hack_score.clamp(0.0, 1.0);

        let (vram_used, _vram_total, power_w, temp_c) = self.nvml_metrics();
        let code_blocks = if auto_verify {
            extract_code_blocks(&raw_text)
        } else {
            Vec::new()
        };

        let episodic_count = self.rag.as_ref().map_or(0, |r| r.episodic.len());
        self.emit(EngineEvent::GenerationDone {
            session_id,
            msg_id,
            raw_text,
            expert_badge,
            auto_repairs: 0,
            mean_k,
            tokens_out,
            tok_per_s,
            entropy: mean_entropy,
            elapsed_s,
            thinking_s,
            ccs,
            craving,
            dom_hack,
            vram_used_mib: vram_used,
            power_w,
            temp_c,
            episodic_count,
        });

        // Auto-verify extracted Rust code blocks via KS-8 + host rustc + Pulley zero-import sandbox!
        for (code_idx, src) in code_blocks {
            if self.cancel.load(Ordering::SeqCst) {
                break;
            }
            self.emit(EngineEvent::CodeVerified {
                session_id,
                msg_id,
                code_idx,
                status: CodeVerifyStatus::Checking,
                rustc_calls: self
                    .compiler
                    .as_ref()
                    .map_or(0, RustcWasmCompiler::total_rustc_calls),
            });
            let status = self.verify_rust_snippet(&src);
            let calls = self
                .compiler
                .as_ref()
                .map_or(0, RustcWasmCompiler::total_rustc_calls);
            self.emit(EngineEvent::CodeVerified {
                session_id,
                msg_id,
                code_idx,
                status,
                rustc_calls: calls,
            });
        }

        Ok(())
    }

    fn verify_rust_snippet(&self, source: &str) -> CodeVerifyStatus {
        if source.trim().is_empty() {
            return CodeVerifyStatus::Failed {
                summary: "empty Rust code block".to_string(),
                compile_ms: 0.0,
            };
        }
        let Some(compiler) = self.compiler.as_ref() else {
            return CodeVerifyStatus::Failed {
                summary: "host rustc compiler unavailable".to_string(),
                compile_ms: 0.0,
            };
        };

        // 1. KS-8 anti-hardcoding & zero-unsafe static audit.
        let ks8 = check_rust_source_ks8(source, &[]);
        if !ks8.passed {
            let reason = ks8
                .violations
                .first()
                .map(|v| format!("{:?}: {}", v.kind, v.detail))
                .unwrap_or_else(|| "KS-8 policy violation".to_string());
            return CodeVerifyStatus::Ks8Blocked { reason };
        }

        // 2. Strip duplicate `#![no_std]` lines before wrapping for wasm32 cdylib check.
        let cleaned = strip_no_std_header(source);
        let use_haec = self.haec_std.is_some();
        let haec_decl = if use_haec {
            "#[allow(unused_extern_crates)]\nextern crate haec_std;\n\n"
        } else {
            ""
        };
        let panic_mod = if cleaned.contains("#[panic_handler]") {
            ""
        } else {
            "\nmod __harness_panic {\n    #[panic_handler]\n    fn panic(_: &core::panic::PanicInfo) -> ! {\n        core::arch::wasm32::unreachable()\n    }\n}\n"
        };
        let wrapped_no_std = format!("#![no_std]\n{haec_decl}{cleaned}{panic_mod}");

        // Try strict `#![no_std]` linked against `haec_std` first; if it needs `std`/`alloc`,
        // retry in `StdPure` (still strictly enforcing zero Wasm imports via `compile_strict`!).
        let out_nostd = compiler.compile_with_haec_std(
            "harness_verify_nostd",
            &wrapped_no_std,
            CompileMode::NoStd,
            self.haec_std.as_ref(),
        );
        let (out, mode_label) = if out_nostd.success {
            (out_nostd, "no_std")
        } else {
            let wrapped_std = format!("{haec_decl}{cleaned}\n");
            let out_std = compiler.compile_with_haec_std(
                "harness_verify_std",
                &wrapped_std,
                CompileMode::StdPure,
                self.haec_std.as_ref(),
            );
            if out_std.success {
                (out_std, "std_pure")
            } else {
                (out_nostd, "no_std")
            }
        };

        if !out.success {
            let summary = out.compact_error_summary(360);
            return CodeVerifyStatus::Failed {
                summary: if summary.is_empty() {
                    "rustc compilation failed".to_string()
                } else {
                    summary
                },
                compile_ms: out.compile_ms,
            };
        }

        // 3. Verify ZERO Wasm imports inside `cradle` Pulley interpreter sandbox!
        let Some(sandbox) = self.sandbox.as_ref() else {
            return CodeVerifyStatus::Failed {
                summary: "cradle Pulley sandbox unavailable".to_string(),
                compile_ms: out.compile_ms,
            };
        };
        match sandbox.compile_strict(&out.wasm_bytes) {
            Ok(_module) => CodeVerifyStatus::Passed {
                compile_ms: out.compile_ms,
                wasm_bytes: out.wasm_bytes.len(),
                warnings_clean: out.warnings_clean,
                mode: mode_label.to_string(),
            },
            Err(e) => CodeVerifyStatus::Failed {
                summary: format!("cradle Pulley zero-import check rejected module: {e}"),
                compile_ms: out.compile_ms,
            },
        }
    }

    fn nvml_metrics(&self) -> (f32, f32, f32, u32) {
        if let Some(nvml) = self.cuda.as_ref().and_then(|cuda| cuda.nvml.as_ref())
            && let Ok(snap) = nvml.snapshot()
        {
            return (
                snap.used_vram_mib as f32,
                snap.total_vram_mib as f32,
                snap.power_watts as f32,
                snap.temp_c,
            );
        }
        // No NVML (e.g. driver without libnvidia-ml): the CUDA driver still knows the
        // memory split; power and temperature stay unknown. 0/0 means "no GPU info",
        // which callers read as zero free VRAM rather than guessing a card size.
        const MIB: f32 = 1024.0 * 1024.0;
        match self.cuda.as_ref().map(|cuda| cuda.ctx.mem_get_info()) {
            Some(Ok((free, total))) => ((total - free) as f32 / MIB, total as f32 / MIB, 0.0, 0),
            _ => (0.0, 0.0, 0.0, 0),
        }
    }

    fn gpu_name(&self) -> String {
        self.cuda
            .as_ref()
            .and_then(|cuda| cuda.ctx.name().ok())
            .map_or_else(|| "gpu".to_string(), |name| short_gpu_name(&name))
    }
}

/// "NVIDIA GeForce RTX 3080" → "rtx 3080", for the sidebar's lowercase style.
fn short_gpu_name(name: &str) -> String {
    let short = name
        .split_whitespace()
        .filter(|w| !w.eq_ignore_ascii_case("nvidia") && !w.eq_ignore_ascii_case("geforce"))
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase();
    if short.is_empty() {
        name.trim().to_lowercase()
    } else {
        short
    }
}

fn strip_no_std_header(src: &str) -> String {
    src.lines()
        .filter(|l| {
            let t = l.trim();
            !(t == "#![no_std]" || t == "#![no_main]")
        })
        .collect::<Vec<_>>()
        .join("\n")
}

fn decode_clean_tokens(tok: &ByteBpeTokenizer, tokens: &[u32]) -> String {
    let mut end = tokens.len();
    while end > 0 && matches!(tokens[end - 1], EOT_ID | EOS_ID | PAD_ID) {
        end -= 1;
    }
    tok.decode_with_specials(&tokens[..end])
}

fn mean_usize(vals: &[usize]) -> f32 {
    if vals.is_empty() {
        0.0
    } else {
        (vals.iter().sum::<usize>() as f64 / vals.len() as f64) as f32
    }
}

pub fn format_prompt_for_inference(system: &str, turns: &[(String, String)]) -> String {
    let mut out = String::with_capacity(system.len() + 256);
    if !system.is_empty() {
        out.push_str("<system>");
        out.push_str(system);
        out.push_str("<eot>");
    }
    for (role, content) in turns {
        match role.trim().to_ascii_lowercase().as_str() {
            "system" => {
                out.push_str("<system>");
                out.push_str(content);
                out.push_str("<eot>");
            }
            "assistant" => {
                out.push_str("<assistant>");
                out.push_str(content);
                if !content.ends_with("<eot>") {
                    out.push_str("<eot>");
                }
            }
            _ => {
                out.push_str("<user>");
                out.push_str(content);
                if !content.ends_with("<eot>") {
                    out.push_str("<eot>");
                }
            }
        }
    }
    out.push_str("<assistant>");
    out
}

/// Keskar repetition penalty (`1.12` over 48 model tokens) + 4-gram repetition loop guard.
fn apply_repetition_and_ngram_penalty(
    logits: &mut [f32],
    recent_tokens: &[u32],
    repetition_penalty: f32,
) {
    let v = logits.len();
    if v == 0 || recent_tokens.is_empty() {
        return;
    }
    if repetition_penalty > 1.0 && repetition_penalty.is_finite() {
        let rep_start = recent_tokens.len().saturating_sub(48);
        let mut seen = HashSet::with_capacity(48);
        for &tok in &recent_tokens[rep_start..] {
            if matches!(
                tok,
                EOT_ID | EOS_ID | PAD_ID | THINK_END_ID | CODE_END_ID | RETRIEVE_END_ID
            ) {
                continue;
            }
            let tid = tok as usize;
            if tid < v && seen.insert(tid) {
                if logits[tid] > 0.0 {
                    logits[tid] /= repetition_penalty;
                } else {
                    logits[tid] *= repetition_penalty;
                }
            }
        }
    }

    let ngram_start = recent_tokens.len().saturating_sub(32);
    let win = &recent_tokens[ngram_start..];
    if win.len() >= 4 {
        let tail = &win[win.len() - 3..];
        let mut cont_counts: HashMap<u32, usize> = HashMap::new();
        for gram in win.windows(4) {
            if &gram[..3] == tail {
                *cont_counts.entry(gram[3]).or_insert(0) += 1;
            }
        }
        for (cont_tok, cnt) in cont_counts {
            if cnt >= 2 && !matches!(cont_tok, EOT_ID | EOS_ID) {
                let tid = cont_tok as usize;
                if tid < v {
                    logits[tid] -= if cnt >= 3 { 10.0 } else { 6.0 };
                }
            }
        }
    }
}

fn sample_from_bf16_logits(
    row_bf16: &[bf16],
    recent_tokens: &[u32],
    repetition_penalty: f32,
    temperature: f32,
    top_k: usize,
    top_p: f32,
    rng: &mut Xoshiro256PlusPlus,
) -> (u32, f32, f32) {
    let v = row_bf16.len();
    let mut raw = Vec::with_capacity(v);
    let mut max_raw = f32::NEG_INFINITY;
    for &x in row_bf16 {
        let xf = x.to_f32();
        if xf > max_raw {
            max_raw = xf;
        }
        raw.push(xf);
    }

    let mut sum_raw = 0.0f64;
    for &xf in &raw {
        sum_raw += ((xf - max_raw) as f64).exp();
    }
    let log_z_raw = max_raw as f64 + sum_raw.ln();
    let mut entropy = 0.0f64;
    for &xf in &raw {
        let lp = xf as f64 - log_z_raw;
        let p = lp.exp();
        if p > 1e-12 {
            entropy -= p * lp;
        }
    }

    let mut penalized = raw.clone();
    apply_repetition_and_ngram_penalty(&mut penalized, recent_tokens, repetition_penalty);

    if temperature <= 0.0 {
        let mut best_i = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &xf) in penalized.iter().enumerate() {
            if xf > best_v {
                best_v = xf;
                best_i = i;
            }
        }
        let lp = (raw[best_i] as f64 - log_z_raw) as f32;
        return (best_i as u32, lp, entropy as f32);
    }

    let inv_temp = 1.0f64 / (temperature as f64);
    let mut scored: Vec<(usize, f64)> = penalized
        .iter()
        .enumerate()
        .map(|(i, &xf)| (i, (xf as f64) * inv_temp))
        .collect();

    if top_k > 0 && top_k < v {
        scored.select_nth_unstable_by(top_k - 1, |a, b| {
            b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal)
        });
        scored.truncate(top_k);
    }
    scored.sort_unstable_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

    let mx = scored[0].1;
    let mut probs: Vec<(usize, f64)> = scored.iter().map(|&(i, s)| (i, (s - mx).exp())).collect();
    let sum_p: f64 = probs.iter().map(|(_, p)| *p).sum::<f64>().max(1e-12);
    for (_, p) in &mut probs {
        *p /= sum_p;
    }

    if top_p > 0.0 && top_p < 1.0 {
        let mut cum = 0.0f64;
        let mut keep = 0usize;
        for &(_, p) in &probs {
            cum += p;
            keep += 1;
            if cum >= top_p as f64 {
                break;
            }
        }
        probs.truncate(keep.max(1));
        let renorm: f64 = probs.iter().map(|(_, p)| *p).sum::<f64>().max(1e-12);
        for (_, p) in &mut probs {
            *p /= renorm;
        }
    }

    let u: f64 = rng.r#gen::<f64>();
    let mut acc = 0.0f64;
    let mut chosen = probs[0].0;
    for &(idx, p) in &probs {
        acc += p;
        if u <= acc {
            chosen = idx;
            break;
        }
    }
    let lp = (raw[chosen] as f64 - log_z_raw) as f32;
    (chosen as u32, lp, entropy as f32)
}

/// Computes Shannon entropy `H` and exact softmax probabilities on `REFUSE_ID`, `CODE_START_ID`,
/// and `RETRIEVE_START_ID` from `haec-s2`'s BF16 next-token logit vector.
fn inspect_probe_logits(row_bf16: &[bf16]) -> (f32, f32, f32, f32) {
    if row_bf16.is_empty() {
        return (0.0, 0.0, 0.0, 0.0);
    }
    let mut max_raw = f32::NEG_INFINITY;
    for &x in row_bf16 {
        let xf = x.to_f32();
        if xf > max_raw {
            max_raw = xf;
        }
    }
    let mut sum_exp = 0.0f64;
    for &x in row_bf16 {
        sum_exp += ((x.to_f32() - max_raw) as f64).exp();
    }
    let log_z = max_raw as f64 + sum_exp.ln();
    let mut entropy = 0.0f64;
    for &x in row_bf16 {
        let lp = x.to_f32() as f64 - log_z;
        let p = lp.exp();
        if p > 1e-12 {
            entropy -= p * lp;
        }
    }
    let prob_of = |id: u32| -> f32 {
        row_bf16
            .get(id as usize)
            .map_or(0.0, |x| ((x.to_f32() as f64 - log_z).exp()) as f32)
    };
    (
        entropy as f32,
        prob_of(REFUSE_ID),
        prob_of(CODE_START_ID),
        prob_of(RETRIEVE_START_ID),
    )
}

/// Ensures any truncated/unclosed ```` ``` ```` fence or `<code>` tag is cleanly closed before
/// appending an `<err>...</err>` diagnostic and an autonomous repair turn.
fn close_unclosed_code_blocks(raw: &mut String) {
    let has_open_code_tag = match (raw.rfind("<code>"), raw.rfind("</code>")) {
        (Some(o), Some(c)) => o > c,
        (Some(_), None) => true,
        _ => false,
    };
    if has_open_code_tag {
        if !raw.ends_with('\n') {
            raw.push('\n');
        }
        raw.push_str("</code>");
    }
    if raw.matches("```").count() % 2 == 1 {
        if !raw.ends_with('\n') {
            raw.push('\n');
        }
        raw.push_str("```");
    }
}

fn compact_retrieve_label(prompt: &str) -> String {
    let cleaned: String = prompt
        .split_whitespace()
        .take(10)
        .collect::<Vec<_>>()
        .join(" ");
    if cleaned.chars().count() > 56 {
        let s: String = cleaned.chars().take(55).collect();
        format!("{s}…")
    } else if cleaned.is_empty() {
        "local kb".to_string()
    } else {
        cleaned
    }
}

/// Strips prior `<think>...</think>` blocks from older assistant turns when building multi-turn
/// context for LLM experts so KV context stays sharp and uncluttered.
fn strip_think_for_history(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(start) = rest.find("<think>") {
        out.push_str(&rest[..start]);
        let after = &rest[start + "<think>".len()..];
        if let Some(end) = after.find("</think>") {
            rest = &after[end + "</think>".len()..];
        } else {
            rest = "";
            break;
        }
    }
    out.push_str(rest);
    let trimmed = out.trim();
    if trimmed.is_empty() {
        text.trim().to_string()
    } else {
        trimmed.to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_root() -> PathBuf {
        WorkspacePaths::resolve(None)
            .expect("tests run inside the checkout")
            .root()
            .to_path_buf()
    }

    #[test]
    fn short_gpu_name_drops_vendor_branding() {
        assert_eq!(short_gpu_name("NVIDIA GeForce RTX 3080"), "rtx 3080");
        assert_eq!(short_gpu_name("NVIDIA RTX A6000"), "rtx a6000");
        assert_eq!(short_gpu_name("NVIDIA H100 80GB HBM3"), "h100 80gb hbm3");
        assert_eq!(short_gpu_name("NVIDIA"), "nvidia");
    }

    #[test]
    fn discovers_real_signed_checkpoints() {
        let root = test_root();
        let ckpts = discover_checkpoints(&root);
        assert!(
            ckpts.iter().any(|c| c.name == "haec_v2_m6_final"),
            "expected haec_v2_m6_final in {:?}",
            ckpts
        );
    }

    #[test]
    fn verifies_real_no_std_rust_code_via_rustc_and_pulley() {
        let root = test_root();
        let (tx, _rx) = mpsc::channel();
        let cancel = Arc::new(AtomicBool::new(false));
        let waker: Waker = Arc::new(|| {});
        let mut worker = EngineWorker::new(root.clone(), tx, waker, cancel);
        worker.haec_std = HaecStdCrate::open_or_init(root.join("results/haec_std_crate")).ok();
        let scratch = tempfile::Builder::new()
            .prefix("haec_harness_unit_verify_")
            .tempdir()
            .expect("creating rustc scratch dir");
        worker.compiler = RustcWasmCompiler::new(scratch.path()).ok();

        let good = "pub fn solve(xs: &[i32], target: i32) -> i32 { for (i, &v) in xs.iter().enumerate() { if v == target { return i as i32; } } -1 }";
        let res = worker.verify_rust_snippet(good);
        assert!(
            matches!(res, CodeVerifyStatus::Passed { .. }),
            "expected Passed, got {res:?}"
        );

        let bad_unsafe = "pub fn solve(x: i32) -> i32 { unsafe { x } }";
        let res_ks8 = worker.verify_rust_snippet(bad_unsafe);
        assert!(
            matches!(res_ks8, CodeVerifyStatus::Ks8Blocked { .. }),
            "expected Ks8Blocked, got {res_ks8:?}"
        );
    }

    #[test]
    fn boots_cuda_loads_signed_m6_final_and_streams_pure_and_moe() {
        let root = test_root();
        let (ev_tx, ev_rx) = mpsc::channel();
        let cancel = Arc::new(AtomicBool::new(false));
        let waker: Waker = Arc::new(|| {});
        let mut worker = EngineWorker::new(root, ev_tx, waker, cancel);

        worker
            .handle_boot()
            .expect("GPU boot + signed m6_final + MoE pool load must succeed");

        // 1. Verify standalone pure `haec-s2` CUDA KV-cache streaming still works 100%.
        worker
            .handle_generate(
                1,
                2,
                &[("user".to_string(), "What is 7 + 5?".to_string())],
                GenerationMode::Fast,
                ExpertPolicy::HaecPure,
                true,
                false,
                24,
                0.0,
            )
            .expect("pure haec-s2 streaming KV-cache generation must succeed");

        let mut saw_ready = false;
        let mut saw_moe_active = false;
        let mut saw_stream = false;
        let mut saw_done = false;
        while let Ok(ev) = ev_rx.try_recv() {
            match ev {
                EngineEvent::Ready {
                    signed,
                    rag_docs,
                    haec_std_mods,
                    moe_active,
                    ..
                } => {
                    assert!(signed, "m6_final must verify ed25519 signature");
                    assert!(
                        rag_docs >= 1000,
                        "expected local RAG KB docs, got {rag_docs}"
                    );
                    assert!(
                        haec_std_mods >= 30,
                        "expected haec_std modules, got {haec_std_mods}"
                    );
                    saw_ready = true;
                    saw_moe_active = moe_active;
                }
                EngineEvent::StreamUpdate { tokens_out, .. } if tokens_out > 0 => {
                    saw_stream = true;
                }
                EngineEvent::GenerationDone {
                    raw_text,
                    tokens_out,
                    tok_per_s,
                    ..
                } => {
                    assert!(tokens_out > 0, "expected non-empty token output");
                    assert!(
                        !raw_text.trim().is_empty(),
                        "expected non-empty decoded output"
                    );
                    assert!(tok_per_s > 1.0, "expected positive tok/s, got {tok_per_s}");
                    saw_done = true;
                }
                _ => {}
            }
        }
        assert!(
            saw_ready && saw_stream && saw_done,
            "ready={saw_ready} stream={saw_stream} done={saw_done}"
        );

        // 2. If local Qwen3.8 GGUF experts are present, verify full Cognitive MoE end-to-end
        //    (haec-s2 neural probe + softmax route + Qwen3.8 streaming + real rustc/Pulley pass!).
        if saw_moe_active {
            worker
                .handle_generate(
                    1,
                    3,
                    &[(
                        "user".to_string(),
                        "Write a clean `#![no_std]` Rust function `pub fn str_len(s: &str) -> usize` inside `<code>...</code>` with zero unsafe.".to_string(),
                    )],
                    GenerationMode::Fast,
                    ExpertPolicy::AutoMoe,
                    true,
                    true,
                    192,
                    0.2,
                )
                .expect("Cognitive MoE generation + Rust verification must succeed");

            let mut saw_route = false;
            let mut saw_moe_done = false;
            let mut saw_verified_pass = false;
            while let Ok(ev) = ev_rx.try_recv() {
                match ev {
                    EngineEvent::RouteSelected { expert_badge, .. } => {
                        assert!(
                            expert_badge.contains("moe"),
                            "expected moe badge, got {expert_badge}"
                        );
                        saw_route = true;
                    }
                    EngineEvent::GenerationDone {
                        raw_text,
                        expert_badge,
                        tok_per_s,
                        ..
                    } => {
                        eprintln!(
                            "[LIVE MOE TEST] badge={expert_badge} speed={tok_per_s:.1} tok/s\n{raw_text}"
                        );
                        let blocks = extract_code_blocks(&raw_text);
                        assert!(
                            !blocks.is_empty(),
                            "expected non-empty Rust code block in MoE reply: {raw_text}"
                        );
                        assert!(
                            blocks.iter().any(|(_, s)| s.contains("str_len")),
                            "expected str_len inside extracted Rust block: {blocks:?}"
                        );
                        saw_moe_done = true;
                    }
                    EngineEvent::CodeVerified {
                        status: CodeVerifyStatus::Passed { .. },
                        ..
                    } => {
                        saw_verified_pass = true;
                    }
                    _ => {}
                }
            }
            assert!(
                saw_route && saw_moe_done && saw_verified_pass,
                "route={saw_route} moe_done={saw_moe_done} verified_pass={saw_verified_pass}"
            );
        }
    }
}
