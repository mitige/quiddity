//! Command loop, boot, checkpoint loading, generation dispatch and GPU telemetry.

use super::*;

impl EngineWorker {
    pub(super) fn new(
        root: PathBuf,
        ev_tx: Sender<EngineEvent>,
        waker: Waker,
        cancel: Arc<AtomicBool>,
    ) -> Self {
        let sandbox = WasmSandbox::new(WasmSandboxConfig::pulley_interpreter()).ok();
        let (router, warning) = RouterConfig::load(&root);
        if let Some(warning) = warning {
            eprintln!("MoE gate config ignored: {warning}");
        }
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
            bodies: HashMap::new(),
            router,
        }
    }

    pub(super) fn emit(&self, ev: EngineEvent) {
        let _ = self.ev_tx.send(ev);
        (self.waker)();
    }

    pub(super) fn run(&mut self, cmd_rx: Receiver<EngineCmd>) {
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
                    // The UI sends the whole list, so a missing id is a deleted session.
                    self.bodies
                        .retain(|id, _| sessions.iter().any(|s| s.id == *id));
                    let _ = storage::save_sessions(&self.root, &sessions);
                }
            }
        }
    }

    pub(super) fn handle_boot(&mut self) -> Result<()> {
        // 1. Load persisted sessions & checkpoint list immediately.
        let sessions = storage::load_sessions(&self.root);
        if !sessions.is_empty() {
            self.emit(EngineEvent::SessionsLoaded { sessions });
        }
        let ckpts = discover_checkpoints(&self.root);
        let default_name = match std::env::var("HAEC_CHECKPOINT") {
            Ok(name) if !name.trim().is_empty() => {
                if !ckpts.iter().any(|c| c.name == name) {
                    return Err(anyhow!(
                        "HAEC_CHECKPOINT={name:?} is not a discovered bf16_full checkpoint under {}",
                        self.root.join("results").join("checkpoints").display()
                    ));
                }
                name
            }
            _ => ckpts
                .first()
                .map(|c| c.name.clone())
                .unwrap_or_else(|| "haec_v2_m6_final".to_string()),
        };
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

    pub(super) fn handle_load_checkpoint(&mut self, name: &str) -> Result<()> {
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
        if name.is_empty()
            || name.contains('/')
            || name.contains('\\')
            || name.contains("..")
            || name.contains('\0')
        {
            anyhow::bail!("invalid checkpoint name (path traversal rejected): {name:?}");
        }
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
    pub(super) fn handle_generate(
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
            &self.router,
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

    pub(super) fn nvml_metrics(&self) -> (f32, f32, f32, u32) {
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

    pub(super) fn gpu_name(&self) -> String {
        self.cuda
            .as_ref()
            .and_then(|cuda| cuda.ctx.name().ok())
            .map_or_else(|| "gpu".to_string(), |name| short_gpu_name(&name))
    }
}

/// "NVIDIA GeForce RTX 3080" → "rtx 3080", for the sidebar's lowercase style.
pub(super) fn short_gpu_name(name: &str) -> String {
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
