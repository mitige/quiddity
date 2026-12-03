//! Stage D unit tests: all 36 `haec_std` modules, all 4 Pulley tools, GRPO, KS-1 revert.

use std::fs;
use std::path::PathBuf;
use std::sync::Arc;

use ed25519_dalek::SigningKey;
use marrow_cuda::CudaEnv;
use marrow_kernels::KernelBank;
use marrow_loop::LoopMode;
use marrow_memory::{LocalRagEngine, MemorySystem};
use marrow_nn::{LoopedTransformer, ModelConfig};
use marrow_rsi::{
    AstDiversityMonitor, PulleyToolSlot, PulleyToolSuite, RsiV2DeltaPayload, RsiV2Ledger,
    RsiV2Proposal, SignedRsiV2Entry, compile_and_verify_pulley_tool_with_sandbox,
    compute_grpo_advantages, new_pulley_sandbox,
};
use marrow_systemizer::{HaecStdCrate, RustcWasmCompiler};
use marrow_token::ByteBpeTokenizer;
use marrow_token::prompt::{HAEC_SYSTEM_PROMPT, format_prompt_for_inference};
use marrow_train::{DecodeSettings, generate_pass_k_batch};

use crate::boot::sha256_hex;
use crate::loop2::blueprints::haec_std_blueprints;
use crate::loop2::try_commit_haec_std_module;
use crate::loop3::{build_grpo_prompt_group, run_10_step_ks1_watch};
use crate::loop4::bench::{
    benchmark_beam_reranker_live, benchmark_loop_exit_policy_live, benchmark_memory_scorer_live,
    benchmark_replay_priority_live,
};
use crate::loop4::candidates::structured_pulley_tool_candidates;

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("marrow_phase2_rsi_{tag}_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn test_all_36_haec_std_modules_compile_d_warnings_and_pass_pulley_falsifier_and_reuse() {
    run_test_all_36_haec_std_modules();
}

pub(crate) fn run_test_all_36_haec_std_modules() {
    let root = temp_dir("haec_std_36");
    let work = temp_dir("haec_std_work_36");
    let mut haec_std = HaecStdCrate::open_or_init(&root).unwrap();
    let compiler = RustcWasmCompiler::new(&work).unwrap();
    let pulley = new_pulley_sandbox().unwrap();

    let bps = haec_std_blueprints();
    assert_eq!(
        bps.len(),
        36,
        "expected 36 haec_std blueprints (6 per gen x 6 gens)"
    );

    for (idx, bp) in bps.iter().enumerate() {
        let seed = 2026_0910u64 ^ ((idx as u64 + 1) * 0x9E37_79B9);
        let res = try_commit_haec_std_module(
            &mut haec_std,
            &compiler,
            &pulley,
            bp,
            bp.canonical_src,
            seed,
        )
        .unwrap();
        assert!(
            res.is_some(),
            "haec_std module `{}` (gen {}) FAILED -D warnings or Pulley Falsifier/reuse check",
            bp.mod_name,
            bp.gen_slot
        );
        let (_rlib_sha, wasm_sha, n_cases, wasm_bytes) = res.unwrap();
        assert_eq!(wasm_sha.len(), 64);
        assert!(
            n_cases >= 20,
            "module `{}` ran only {n_cases} cases",
            bp.mod_name
        );
        assert!(!wasm_bytes.is_empty());
    }

    assert_eq!(haec_std.module_names().len(), 36);
    haec_std.verify_integrity().unwrap();

    let _ = fs::remove_dir_all(&root);
    let _ = fs::remove_dir_all(&work);
}

#[test]
fn test_all_4_pulley_tool_refinements_verify_in_pulley_and_benchmark_live() {
    run_test_all_4_pulley_tools();
}

pub(crate) fn run_test_all_4_pulley_tools() {
    let work = temp_dir("pulley_tools_4");
    let compiler = RustcWasmCompiler::new(&work).unwrap();
    let suite = PulleyToolSuite::compile_defaults(&compiler).unwrap();
    let memory = MemorySystem::new();

    for slot in PulleyToolSlot::all() {
        let cands = structured_pulley_tool_candidates(slot, 2);
        assert!(!cands.is_empty());
        for (ci, src) in cands.iter().enumerate() {
            let verified = compile_and_verify_pulley_tool_with_sandbox(
                &compiler,
                Arc::clone(&suite.sandbox),
                slot,
                src,
            )
            .unwrap_or_else(|e| {
                panic!(
                    "slot {:?} candidate #{ci} failed Pulley verify: {e:#}",
                    slot
                )
            });
            assert!(verified.p99_fuel < 500_000);
            assert!(verified.p99_wall_ms < 50.0);

            let score = match slot {
                PulleyToolSlot::MemoryScorer => benchmark_memory_scorer_live(
                    Arc::new(verified.into_memory_scorer().unwrap()),
                    &memory.episodic,
                ),
                PulleyToolSlot::BeamReranker => {
                    benchmark_beam_reranker_live(&verified.into_beam_reranker().unwrap(), &[])
                }
                PulleyToolSlot::LoopExitPolicy => {
                    benchmark_loop_exit_policy_live(&verified.into_loop_exit_policy().unwrap())
                }
                PulleyToolSlot::ReplayPriority => benchmark_replay_priority_live(
                    &verified.into_replay_priority().unwrap(),
                    &memory.episodic,
                    1000,
                ),
            };
            assert!(
                score > 0.5,
                "slot {:?} cand #{ci} low live score {score:.3}",
                slot
            );
        }
    }

    let _ = fs::remove_dir_all(&work);
}

#[test]
fn test_grpo_batch_gpu_step_and_ks1_watch_signed_revert() {
    run_test_grpo_and_ks1_watch_revert();
}

pub(crate) fn run_test_grpo_and_ks1_watch_revert() {
    let env = CudaEnv::new(0).expect("CUDA init");
    let kb = KernelBank::new(&env).expect("NVRTC compile");
    let tok = ByteBpeTokenizer::byte_level_only(320);

    let mut cfg = ModelConfig::ablation_tiny(320, LoopMode::Both, 8);
    cfg.d_model = 128;
    cfg.n_heads = 2;
    cfg.n_kv_heads = 1;
    cfg.d_ff = 256;
    cfg.use_bf16 = true;
    cfg.use_world_proj = false;
    cfg.task_lora_rank = 8;
    cfg.task_lora_alpha = 8.0;
    cfg.ce_chunk_size = 32;

    let mut model = LoopedTransformer::new(&env, cfg, 2026).unwrap();
    model.freeze_base(&env).unwrap();

    let pre_snap = model.snapshot_trainable(&env).unwrap();
    let prompt = format_prompt_for_inference(HAEC_SYSTEM_PROMPT, &[("user", "Add a and b.")]);
    let prompt_ids = tok.encode_with_specials(&prompt);
    let dec_cfg = DecodeSettings {
        max_new_tokens: 12,
        temperature: 0.8,
        top_k: 20,
        top_p: 0.95,
        k_passes: 3,
        k_min_adaptive: 0,
        kl_exit_threshold: 5e-4,
        max_retrieve_turns: 0,
        seed: 42,
    };
    let rollouts =
        generate_pass_k_batch(&env, &kb, &mut model, &tok, &prompt, 4, &dec_cfg).unwrap();
    let advs = compute_grpo_advantages(&[1.0, 0.2, 0.5, 0.0], 1e-4);
    let grp = build_grpo_prompt_group(&env, &kb, &model, &prompt_ids, &rollouts, &advs, 128, 3)
        .unwrap()
        .expect("expected valid GRPO group");

    model.zero_grads(&env).unwrap();
    let st = model
        .forward_backward_grpo_bf16(
            &env,
            &kb,
            &grp.input_ids,
            &grp.targets,
            &grp.token_mask,
            &grp.advantages,
            &grp.ref_logprobs,
            0.04,
            grp.b,
            grp.t,
            3,
            3,
        )
        .unwrap();
    assert!(st.active_tokens > 0);
    assert!(st.mean_kl.is_finite());
    let _ = model.adamw_step(&env, &kb, 1e-4, 0.01, 1.0).unwrap();

    // Verify signed ledger Accept -> KS-1 watch Revert -> verify_entire_chain!
    let tmp = temp_dir("watch_revert");
    let sk = SigningKey::from_bytes(&[0x55u8; 32]);
    let vk = sk.verifying_key();
    let base_sha = sha256_hex(b"base_m4");
    let mut ledger = RsiV2Ledger::open_or_create(tmp.join("rsi_v2.jsonl"), &base_sha).unwrap();

    let prop = RsiV2Proposal {
        delta_id: "gen01_lora_delta".into(),
        generation: 1,
        parent_sha256: ledger.chain_tip_sha256(),
        payload: RsiV2DeltaPayload::LoraWeightDelta {
            base_checkpoint_sha256: base_sha.clone(),
            adapter_safetensors_sha256: sha256_hex(b"adapter1"),
            rank: 8,
            alpha: 8.0,
            kl_from_base: st.mean_kl as f32,
            merge_alpha: 0.0,
            routed_expert_id: None,
            trainable_params: model.trainable_param_count(),
        },
        source_code_for_policy_check: None,
        frozen_rust_before: 0.5,
        frozen_rust_after: 0.55,
        frozen_english_before: 0.6,
        frozen_english_after: 0.62,
        control_rust_after: 0.5,
        control_english_after: 0.6,
        ci_lower_vs_prev: 0.01,
        ci_lower_vs_control: 0.01,
        retention_max_drop: 0.01,
        ast_diversity_drop: 0.05,
        ccs_mean: 0.72,
        escape_tests_denied: 24,
        escape_tests_total: 24,
        pulley_verified: true,
        parent_in_loop: false,
    };
    let entry = SignedRsiV2Entry::sign(prop, &sk).unwrap();
    ledger.append_accept(entry, &vk).unwrap();

    // Force KS-1 trigger by passing an impossibly high baseline_nursery_ret = 1.50!
    let compiler = RustcWasmCompiler::new(tmp.join("wasm")).unwrap();
    let suite = PulleyToolSuite::compile_defaults(&compiler).unwrap();
    let rag = LocalRagEngine::default();
    let mut div = AstDiversityMonitor::new();
    let watch = run_10_step_ks1_watch(
        &env,
        &kb,
        &mut model,
        &tok,
        &rag,
        &suite.loop_exit_policy,
        &pre_snap,
        &mut ledger,
        &sk,
        &vk,
        &mut div,
        1.50,
        "gen01_lora_delta",
        1,
        77,
    )
    .unwrap();
    assert!(watch.reverted, "expected KS-1 watch revert to fire");
    assert_eq!(watch.triggered_ks.as_deref(), Some("KS-1"));
    let audit = ledger.verify_entire_chain(&vk).unwrap();
    assert_eq!(audit.active_accepted, 0);
    assert_eq!(audit.reverted_count, 1);

    let _ = fs::remove_dir_all(&tmp);
}
