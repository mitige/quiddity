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
use cradle::{WasmSandbox, WasmSandboxConfig, WasmSandboxError};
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
    BOS_ID, ByteBpeTokenizer, CODE_END_ID, CODE_START_ID, EOS_ID, EOT_ID, ERR_END_ID, PAD_ID,
    REFUSE_ID, RESULT_END_ID, RETRIEVE_END_ID, RETRIEVE_START_ID, THINK_END_ID, THINK_START_ID,
};
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;
use rune::Waker;

use crate::moe::{
    ActiveExpert, ExpertCatalog, ExpertPolicy, HaecProbeSignal, LlmExpertPool, MoeRouteDecision,
    RouterConfig, build_moe_system_prompt, extract_last_retrieve_query, route_moe,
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
pub mod jobs;
mod moe_turn;
mod probe;
mod selftest;
mod verify;
mod worker;

use verify::{VerifyRound, close_unclosed_code_blocks};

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
    /// MoE gate tuning, read from `config/moe.toml` when the worker starts.
    router: RouterConfig,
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

    /// A worker with `haec_std`, a host `rustc` and the Pulley sandbox, but no GPU.
    fn verifying_worker(scratch: &Path) -> EngineWorker {
        let root = test_root();
        let (tx, _rx) = mpsc::channel();
        let cancel = Arc::new(AtomicBool::new(false));
        let waker: Waker = Arc::new(|| {});
        let mut worker = EngineWorker::new(root.clone(), tx, waker, cancel);
        worker.haec_std = HaecStdCrate::open_or_init(root.join("results/haec_std_crate")).ok();
        worker.compiler = RustcWasmCompiler::new(scratch).ok();
        worker
    }

    fn scratch_dir() -> tempfile::TempDir {
        tempfile::Builder::new()
            .prefix("haec_harness_unit_verify_")
            .tempdir()
            .expect("creating rustc scratch dir")
    }

    #[test]
    fn verifies_real_no_std_rust_code_via_rustc_and_pulley() {
        let scratch = scratch_dir();
        let worker = verifying_worker(scratch.path());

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
    fn runs_snippet_tests_in_pulley_and_names_the_failing_one() {
        let scratch = scratch_dir();
        let worker = verifying_worker(scratch.path());
        let verify = |src: &str| worker.verify_rust_snippet(src);

        let no_std = "pub fn add(a: i32, b: i32) -> i32 { a.wrapping_add(b) }\n\n\
                      #[cfg(test)]\nmod tests {\n    use super::*;\n\n\
                      #[test]\n    fn adds() {\n        assert_eq!(add(2, 3), 5);\n    }\n\n\
                      #[test]\n    #[should_panic]\n    fn overflow_check() {\n        \
                      assert!(add(i32::MAX, 1) > 0);\n    }\n}\n";
        match verify(no_std) {
            CodeVerifyStatus::Passed {
                tests_passed, mode, ..
            } => assert_eq!((tests_passed, mode.as_str()), (2, "no_std")),
            other => panic!("expected 2 passing no_std tests, got {other:?}"),
        }

        let wrong = no_std.replace("add(2, 3), 5", "add(2, 2), 5");
        match verify(&wrong) {
            CodeVerifyStatus::Failed { summary, .. } => {
                assert!(summary.contains("`tests::adds` panicked"), "{summary}")
            }
            other => panic!("a failing assert must fail verification, got {other:?}"),
        }

        let with_std = "pub fn total(xs: &[i32]) -> i32 { xs.iter().sum() }\n\
                        pub fn self_test() -> bool {\n    let v: Vec<i32> = (1..=4).collect();\n    \
                        total(&v) == 10\n}\n";
        match verify(with_std) {
            CodeVerifyStatus::Passed {
                tests_passed, mode, ..
            } => assert_eq!((tests_passed, mode.as_str()), (1, "std_pure")),
            other => panic!("expected a passing std self_test, got {other:?}"),
        }

        let lying = with_std.replace("== 10", "== 11");
        match verify(&lying) {
            CodeVerifyStatus::Failed { summary, .. } => {
                assert!(
                    summary.contains("`self_test` returned a failure"),
                    "{summary}"
                )
            }
            other => panic!("self_test() == false must fail, got {other:?}"),
        }

        let spins = "pub fn spin(n: u32) -> u32 {\n    let mut i = n;\n    \
                     while i != 0 { i = i.wrapping_add(2); }\n    i\n}\n\
                     pub fn self_test() { core::hint::black_box(spin(core::hint::black_box(1))); }\n";
        match verify(spins) {
            CodeVerifyStatus::Failed { summary, .. } => {
                assert!(summary.contains("exceeded the sandbox budget"), "{summary}")
            }
            other => panic!("a non-terminating test must be stopped, got {other:?}"),
        }

        let broken = no_std.replace("assert_eq!(add(2, 3), 5);", "assert_eq!(add(2, 3), \"5\");");
        match verify(&broken) {
            CodeVerifyStatus::Failed { summary, .. } => {
                assert!(summary.starts_with("tests do not compile"), "{summary}")
            }
            other => panic!("a test that does not type-check must fail, got {other:?}"),
        }
    }

    #[test]
    fn verify_rounds_check_only_new_blocks_and_gate_repair_on_the_latest() {
        let scratch = scratch_dir();
        let worker = verifying_worker(scratch.path());
        let bad = "<code>\n```rust\npub fn f() -> i32 { \"no\" }\n```\n</code>";
        let good = "<code>\n```rust\npub fn g(x: i32) -> i32 { x.wrapping_mul(2) }\n```\n</code>";

        let first = worker.verify_new_blocks(1, 1, bad, 0).expect("one block");
        assert_eq!(first.statuses.len(), 1);
        assert!(!first.latest_passed());
        assert!(
            first
                .repair_diag(0, 1)
                .is_some_and(|d| d.contains("mismatched types"))
        );
        assert_eq!(first.repair_diag(1, 1), None, "no hop left");

        let repaired = format!("{bad}\n<err>e</err>\n{good}");
        let second = worker
            .verify_new_blocks(1, 1, &repaired, first.next_idx)
            .expect("the repair block is new");
        assert_eq!(
            second.statuses.len(),
            1,
            "the failed block is not re-checked"
        );
        assert_eq!(second.statuses[0].0, first.next_idx);
        assert!(second.latest_passed());
        assert_eq!(second.repair_diag(0, 1), None);
        assert_eq!(second.passed.len(), 1);
        assert!(
            worker
                .verify_new_blocks(1, 1, &repaired, second.next_idx)
                .is_none()
        );
    }

    #[test]
    #[ignore = "live GPU boot/stream/verify: needs a free CUDA device; run with --ignored when the GPU is free"]
    fn boots_selected_signed_checkpoint_and_streams_pure_and_moe() {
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
                    checkpoint,
                    signed,
                    rag_docs,
                    haec_std_mods,
                    moe_active,
                    moe_status,
                    ..
                } => {
                    let expected = std::env::var("HAEC_CHECKPOINT")
                        .unwrap_or_else(|_| "haec_v2_m6_final".to_string());
                    assert_eq!(checkpoint, expected, "boot loaded a different checkpoint");
                    assert!(signed, "selected checkpoint must verify ed25519 signature");
                    let expected_deep = std::env::var("HAEC_DEEP_MODEL")
                        .unwrap_or_else(|_| "Qwen3.8-9B-Q4_K_M".to_string());
                    assert!(
                        moe_status.contains(&expected_deep),
                        "expected deep model {expected_deep:?} in MoE status {moe_status:?}"
                    );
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
        assert!(
            saw_moe_active,
            "release smoke test requires the Qwen MoE pool; native-only success is insufficient"
        );

        // 1b. Pure haec-s2 with verification on: code is checked before the turn completes, and
        //     a failing block gets at most `REPAIR_HOPS` in-context `<err>` repairs.
        worker
            .handle_generate(
                1,
                4,
                &[(
                    "user".to_string(),
                    "Write `pub fn add(a: i32, b: i32) -> i32` in Rust inside <code>...</code>."
                        .to_string(),
                )],
                GenerationMode::Fast,
                ExpertPolicy::HaecPure,
                false,
                true,
                160,
                0.0,
            )
            .expect("pure haec-s2 generation with verification must succeed");
        let mut done = None;
        let mut verified_after_done = 0;
        let mut repairs_seen = 0;
        while let Ok(ev) = ev_rx.try_recv() {
            match ev {
                EngineEvent::PhaseChanged(EnginePhase::Repairing) => repairs_seen += 1,
                EngineEvent::CodeVerified { .. } if done.is_some() => verified_after_done += 1,
                EngineEvent::GenerationDone {
                    raw_text,
                    auto_repairs,
                    ..
                } => done = Some((raw_text, auto_repairs)),
                _ => {}
            }
        }
        let (raw_text, auto_repairs) = done.expect("pure turn with verification must finish");
        eprintln!("[LIVE PURE VERIFY] repairs={auto_repairs}\n{raw_text}");
        assert_eq!(
            verified_after_done, 0,
            "verification must finish before the turn does"
        );
        assert_eq!(auto_repairs, repairs_seen);
        assert!(auto_repairs <= haec_pure::REPAIR_HOPS);
        assert_eq!(auto_repairs > 0, raw_text.contains("<err>"));

        // 2. Verify deterministic MoE code generation end-to-end with the required
        //    expert pool. RAG is exercised above; disable it here to isolate the
        //    model + rustc/Pulley gate from stochastic retrieval content.
        if saw_moe_active {
            worker
                .handle_generate(
                    1,
                    3,
                    &[(
                        "user".to_string(),
                        "Write a clean `#![no_std]` Rust function `pub fn str_len(s: &str) -> usize` inside `<code>...</code>` with zero unsafe.".to_string(),
                    )],
                    GenerationMode::Adaptive,
                    ExpertPolicy::AutoMoe,
                    false,
                    true,
                    256,
                    0.0,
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
