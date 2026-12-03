//! Runtime tests: code extraction, Wasm verification, GPU decoding and Dusk consolidation.

use std::fs::{self};
use std::path::Path;

use cradle::WasmSandbox;
use cradle::WasmSandboxConfig;
use marrow_cuda::CudaEnv;
use marrow_curriculum::DialogueExample;
use marrow_curriculum::{DialogueTurn, encode_dialogue_full_lm, pack_full_lm_batches};
use marrow_dusk::{DuskConfig, DuskEngine, RetentionProbe};
use marrow_eval::FrozenRustOodSuite;
use marrow_kernels::KernelBank;
use marrow_loop::LoopMode;
use marrow_memory::LocalRagEngine;
use marrow_memory::{EpisodeRecord, KnowledgeDoc, KnowledgePartition, MemorySystem};
use marrow_nn::LoopedTransformer;
use marrow_nn::ModelConfig;
use marrow_systemizer::RustcWasmCompiler;
use marrow_token::prompt::{HAEC_SYSTEM_PROMPT, format_prompt_for_inference};
use marrow_token::{BOS_ID, ByteBpeTokenizer, EOT_ID};

use super::*;
use crate::decode::text::parse_outcome_texts;

#[test]
fn test_extract_rust_code_block_and_property_test_harness() {
    let with_tags = "<think>draft: <code>fn wrong() {}</code></think>Here is the fix:\n<code>\npub fn solve(a: i32, b: i32, c: i32, d: i32) -> i32 { a + b + c + d }\n</code>";
    assert_eq!(
        extract_rust_code_block(with_tags).as_deref(),
        Some("pub fn solve(a: i32, b: i32, c: i32, d: i32) -> i32 { a + b + c + d }")
    );

    let with_fence = "Solution:\n```rust\npub fn check_invariant(xs: &[i32]) -> i32 { 1 }\n```";
    assert_eq!(
        extract_rust_code_block(with_fence).as_deref(),
        Some("pub fn check_invariant(xs: &[i32]) -> i32 { 1 }")
    );

    // Verify real host rustc + WasmSandbox execution on Family 11 PropertyTestAuthoring!
    let suite = FrozenRustOodSuite::canonical_v2();
    let prop_task = suite
        .tasks
        .iter()
        .find(|t| t.id == "rust_prop_01_sorted_nondecreasing")
        .unwrap();
    let tmp = std::env::temp_dir().join(format!("marrow_p2c_prop_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    let compiler = RustcWasmCompiler::new(&tmp).unwrap();
    let sandbox = WasmSandbox::new(WasmSandboxConfig::cranelift()).unwrap();

    let good_src = "pub fn check_invariant(xs: &[i32]) -> i32 { i32::from(xs.windows(2).all(|w| w[0] <= w[1])) }";
    let chk_good =
        verify_frozen_rust_candidate(&compiler, &sandbox, None, prop_task, Some(good_src));
    assert!(
        chk_good.passed,
        "expected good property test to pass: {chk_good:?}"
    );
    assert!(chk_good.ref_cases_total > 0 && chk_good.mutants_total > 0);
    assert_eq!(chk_good.ref_cases_passed, chk_good.ref_cases_total);
    assert_eq!(chk_good.mutants_rejected, chk_good.mutants_total);

    let trivial_src = "pub fn check_invariant(_xs: &[i32]) -> i32 { 1 }";
    let chk_bad =
        verify_frozen_rust_candidate(&compiler, &sandbox, None, prop_task, Some(trivial_src));
    assert!(
        !chk_bad.passed,
        "trivial always-1 check_invariant MUST fail broken mutants"
    );
    assert_eq!(chk_bad.mutants_rejected, 0);

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn test_gpu_generate_rag_dusk_consolidator_and_evaluators_smoke() {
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

    // 1. Live KV-cached generation + LocalRagEngine
    let mut rag = LocalRagEngine::default();
    rag.add_partition(KnowledgePartition::from_docs(
        "test_kb",
        vec![KnowledgeDoc {
            id: "doc1".into(),
            title: "E0382".into(),
            category: "rust".into(),
            tags: vec!["borrow".into()],
            text: "E0382 occurs when a moved value is used again; borrow with & or clone.".into(),
            dense_vec: Vec::new(),
            provenance: Some("test".into()),
        }],
    ));
    let dec_cfg = DecodeSettings {
        max_new_tokens: 12,
        temperature: 0.0,
        top_k: 16,
        top_p: 0.95,
        k_passes: 3,
        k_min_adaptive: 2,
        kl_exit_threshold: 5e-4,
        max_retrieve_turns: 2,
        seed: 42,
    };
    let prompt = format_prompt_for_inference(HAEC_SYSTEM_PROMPT, &[("user", "What is E0382?")]);
    let out = generate_with_rag(
        &env,
        &kb,
        &mut model,
        &tok,
        Some(&rag),
        &prompt,
        &dec_cfg,
        None,
    )
    .unwrap();
    assert!(!out.tokens.is_empty());
    assert_eq!(out.last_hidden_state.len(), 128);

    let batch_outs =
        generate_pass_k_batch(&env, &kb, &mut model, &tok, &prompt, 4, &dec_cfg).unwrap();
    assert_eq!(batch_outs.len(), 4);

    // 2. Real GPU DuskEngine consolidation + TrainableSnapshot KS-1 probe
    let mut memory = MemorySystem::new();
    memory
        .episodic
        .append(EpisodeRecord {
            id: 0,
            valid_from: 1,
            valid_to: None,
            recorded_at: 1,
            superseded_by: None,
            coord: [0.25; 4],
            text: "<user>What is E0382?<eot><assistant>Use of moved value.<eot>".into(),
            dense_vec: vec![0.1; 16],
            tag_strength: 0.9,
            drive_state: [0.0; 6],
            k_passes: 3,
            ccs: 0.8,
            links: Vec::new(),
            distilled_into: None,
            archived: false,
        })
        .unwrap();
    let mut dusk_cfg = DuskConfig::default();
    dusk_cfg.consolidate.steps = 2;
    dusk_cfg.consolidate.ripple_k = 3;
    dusk_cfg.distill.num_clusters = 1;
    dusk_cfg.distill.min_cluster_size = 1;
    let dusk = DuskEngine::new(dusk_cfg);
    {
        let mut target = GpuDuskConsolidator::new(&env, &kb, &mut model, &tok)
            .with_batch_shape(2, 64)
            .with_max_k(3, 2)
            .with_anchor_texts(vec!["Pure Rust avoids unsafe code.".to_string()]);
        let probes = vec![RetentionProbe::new(
            "legacy_nursery",
            |t: &GpuDuskConsolidator<'_>| {
                eval_legacy_nursery_retention(t.env, t.kb, t.model, t.tok, 4).unwrap_or(0.0) * 100.0
            },
        )];
        let dusk_rep = dusk
            .run_dusk_cycle(&mut memory, &mut target, &probes, &[], &[], 10)
            .unwrap();
        assert_eq!(dusk_rep.consolidation.steps_executed, 2);
        assert!(dusk_rep.consolidation.mean_loss.is_finite());
    }

    // 3. Real Neural P1-P8 evaluator backed by live LoopedTransformer (1 seed smoke)
    let p_sum =
        eval_neural_p1_p8(&env, &kb, &model, &tok, &[1], Path::new("/nonexistent")).unwrap();
    assert_eq!(p_sum.d_model, 128);
    assert_eq!(p_sum.protocols_tested, 8);

    // 4. Held-in ZPD validation loss evaluator (full-LM & assistant-masked)
    let val_ex = vec![DialogueExample {
        id: "val1".into(),
        category: "english_reading".into(),
        turns: vec![
            DialogueTurn::system(HAEC_SYSTEM_PROMPT),
            DialogueTurn::user("Passage: Alpha holds 5 units. Question: How many units?"),
            DialogueTurn::assistant("<think>Read 5.</think>Alpha holds 5 units."),
        ],
        requires_retrieve: false,
        is_refusal: false,
        is_anti_sycophancy: false,
        rust_code: None,
    }];
    let val_full =
        pack_full_lm_batches(&["Pure Rust is safe.".to_string()], &val_ex, &tok, 2, 64, 7);
    let val_loss = eval_heldin_val_loss(&env, &kb, &model, &val_full, 3, 4).unwrap();
    assert!(
        val_loss.is_finite() && val_loss > 0.0,
        "expected finite positive val loss, got {val_loss}"
    );
}

#[test]
fn test_full_lm_packing_rep_penalty_and_unclosed_think_fallback() {
    let tok = ByteBpeTokenizer::byte_level_only(512);
    let turns = vec![
        DialogueTurn::system("Stay grounded."),
        DialogueTurn::user("Read this passage carefully."),
        DialogueTurn::assistant(
            "<think>Check facts.</think><retrieve>rust</retrieve><result>borrow</result>Answer text.",
        ),
    ];
    let (ids, ws) = encode_dialogue_full_lm(&tok, &turns);
    assert_eq!(ids.len(), ws.len());
    assert!(
        ws.iter().all(|&w| (w - 1.0).abs() < 1e-6),
        "full LM must set weight=1.0 on ALL dialogue tokens"
    );

    let ex = DialogueExample {
        id: "flm_1".into(),
        category: "english_reading".into(),
        turns,
        requires_retrieve: true,
        is_refusal: false,
        is_anti_sycophancy: false,
        rust_code: None,
    };
    let raw_texts = vec![
        "Deterministic CUDA kernels avoid non-deterministic floating-point atomics.".to_string(),
        "pub fn add(a: i32, b: i32) -> i32 { a.saturating_add(b) }".to_string(),
    ];
    let batches = pack_full_lm_batches(&raw_texts, &[ex], &tok, 2, 96, 123);
    assert!(!batches.is_empty());
    let mut supervised = 0usize;
    for pb in &batches {
        assert_eq!(pb.input_ids.len(), 2 * 96);
        for i in 0..pb.targets.len() {
            if pb.targets[i] == BOS_ID as i32 {
                assert_eq!(pb.weights[i], 0.0, "BOS boundary must be masked");
            }
            if pb.targets[i] == -1 {
                assert_eq!(pb.weights[i], 0.0, "target=-1 must have weight 0.0");
            } else {
                assert!(
                    (pb.weights[i] - 1.0).abs() < 1e-6,
                    "in-doc full-LM token must have weight 1.0"
                );
                supervised += 1;
            }
        }
    }
    assert!(supervised > 50);

    // Verify Keskar sign-aware repetition penalty + 4-gram loop guard!
    let mut logits = vec![0.0f32; 64];
    logits[40] = 4.0; // positive logit -> divided by 1.12
    logits[41] = -2.0; // negative logit -> multiplied by 1.12
    logits[42] = 5.0; // 4-gram loop continuation -> penalized AND suppressed!
    logits[EOT_ID as usize] = 3.0; // closing/stop token -> exempt!
    // Build a 4-gram [33, 34, 35, 42] repeated twice + trailing [33, 34, 35]
    let recent = vec![40, 41, EOT_ID, 33, 34, 35, 42, 33, 34, 35, 42, 33, 34, 35];
    apply_repetition_and_ngram_penalty(&mut logits, &recent, DEFAULT_REPETITION_PENALTY);
    assert!(
        (logits[40] - (4.0 / 1.12)).abs() < 1e-4,
        "positive logit divided by rep_penalty"
    );
    assert!(
        (logits[41] - (-2.0 * 1.12)).abs() < 1e-4,
        "negative logit multiplied by rep_penalty"
    );
    assert!(
        (logits[EOT_ID as usize] - 3.0).abs() < 1e-6,
        "EOT_ID must stay exempt"
    );
    assert!(
        logits[42] < 0.0,
        "4-gram loop continuation must be softly suppressed, got {}",
        logits[42]
    );

    // Verify unclosed `<think>` fallback vs clean closed `<think>` stripping!
    let closed_toks =
        tok.encode_with_specials("<think>Scratchpad math.</think>Final answer is 42.<eot>");
    let closed_out = parse_outcome_texts(&tok, &closed_toks, vec![], &[-0.2], &[0.5], &[4], vec![]);
    assert_eq!(closed_out.answer_text, "Final answer is 42.");
    assert_eq!(closed_out.think_text.as_deref(), Some("Scratchpad math."));

    let unclosed_toks =
        tok.encode_with_specials("<think>Truncated reasoning: throughput is 1200 frames/sec");
    let unclosed_out =
        parse_outcome_texts(&tok, &unclosed_toks, vec![], &[-0.3], &[0.6], &[4], vec![]);
    assert_eq!(
        unclosed_out.answer_text,
        "Truncated reasoning: throughput is 1200 frames/sec"
    );
    assert!(!unclosed_out.answer_text.is_empty());

    let mixed_toks =
        tok.encode_with_specials("<think>Step 1.</think>Clean answer.<think>stray tail");
    let mixed_out = parse_outcome_texts(&tok, &mixed_toks, vec![], &[-0.2], &[0.5], &[4], vec![]);
    assert_eq!(mixed_out.answer_text, "Clean answer.");
}
