//! Dedicated full-CUDA Rust inference, RAG, `NeuralSelfMirror`, NVML telemetry, and
//! `rustc` + `cradle` Pulley Wasm verifier worker thread.
//!
//! Runs completely off the Rune UI frame thread and wakes the UI via `rune::Waker`.

use std::collections::HashMap;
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
    load_bf16_checkpoint, sample_from_bf16_logits,
};
use marrow_systemizer::{CompileMode, HaecStdCrate, RustcWasmCompiler, check_rust_source_ks8};
use marrow_token::{
    BOS_ID, ByteBpeTokenizer, CODE_END_ID, CODE_START_ID, EOS_ID, EOT_ID, PAD_ID, REFUSE_ID,
    RESULT_END_ID, RETRIEVE_END_ID, RETRIEVE_START_ID, THINK_END_ID, THINK_START_ID,
};
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;
use rune::Waker;

use crate::moe::{
    ActiveExpert, ExpertCatalog, ExpertPolicy, HaecProbeSignal, LlmExpertPool, MoeRouteDecision,
    build_moe_system_prompt, extract_last_retrieve_query, route_moe,
};
use crate::parser::{extract_code_blocks, parse_assistant_raw};
use crate::state::{
    CheckpointInfo, CodeVerifyStatus, EngineBridge, EngineCmd, EngineEvent, EnginePhase,
    GenerationMode, short_ckpt_label,
};
use crate::storage;
use quiddity_paths::WorkspacePaths;

mod body;
mod haec_pure;
mod moe_turn;
mod probe;
mod verify;
mod worker;

use marrow_token::prompt::{HAEC_SYSTEM_PROMPT, format_prompt_for_inference};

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
    /// Homeostatic drives and CCS estimator of each chat session, keyed by session id.
    bodies: HashMap<u64, body::SessionBody>,
}

#[cfg(test)]
mod tests {
    use super::worker::short_gpu_name;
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
