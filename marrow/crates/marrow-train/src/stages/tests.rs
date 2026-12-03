//! Pure invariants: Flat `K=1` parity, cosine LR, GRPO reward, weaning.

use marrow_cuda::CudaEnv;
use marrow_curriculum::{DialogueExample, DialogueTurn};
use marrow_loop::LoopMode;
use marrow_memory::KnowledgeDoc;
use marrow_nn::{LoopedTransformer, ModelConfig};
use marrow_token::prompt::HAEC_SYSTEM_PROMPT;

use crate::stages::helpers::{
    build_equal_param_flat_config, merge_and_dedup_kb_docs, strip_special_control_tags,
    wilson_95_ci,
};
use crate::stages::trainer::{compute_grpo_rust_reward, cosine_lr};
use crate::stages::weaning::score_heldin_english_weaning;

#[test]
fn test_cosine_lr_warmup_and_decay_bounds() {
    let lr0 = cosine_lr(0, 100, 1e-3);
    let lr_peak = cosine_lr(4, 100, 1e-3);
    let lr_mid = cosine_lr(52, 100, 1e-3);
    let lr_end = cosine_lr(99, 100, 1e-3);
    assert!(lr0 > 0.0 && lr0 < lr_peak);
    assert!((lr_peak - 1e-3).abs() < 1e-6);
    assert!(lr_mid < lr_peak && lr_mid > lr_end);
    assert!(lr_end >= 1e-4 - 1e-6 && lr_end <= 1.2e-4);
}

#[test]
fn test_grpo_reward_shaping_and_ks8_penalty() {
    // KS-8 violation strictly -1.0 regardless of compilation/tests.
    assert_eq!(compute_grpo_rust_reward(true, true, 1.0, true, false), -1.0);
    // No code block emitted -> 0.0.
    assert_eq!(
        compute_grpo_rust_reward(false, false, 0.0, false, true),
        0.0
    );
    // Valid <code> block that fails to compile -> 0.10 (ks8) + 0.10 (format bonus) = 0.20,
    // strictly above no-code (0.0) and strictly below compiled-0%-pass (0.35).
    let fmt_r = compute_grpo_rust_reward(true, false, 0.0, false, true);
    let comp0_r = compute_grpo_rust_reward(true, true, 0.0, false, true);
    assert!((fmt_r - 0.20).abs() < 1e-6);
    assert!((comp0_r - 0.35).abs() < 1e-6);
    assert!(0.0 < fmt_r && fmt_r < comp0_r);
    // Clean full pass -> 1.0.
    assert!((compute_grpo_rust_reward(true, true, 1.0, true, true) - 1.0).abs() < 1e-6);
    // Compiles with warnings, 50% falsifier pass -> 0.25 + 0.275 + 0.0 + 0.10 = 0.625.
    assert!((compute_grpo_rust_reward(true, true, 0.5, false, true) - 0.625).abs() < 1e-6);
}

#[test]
fn test_equal_param_flat_config_exceeds_haec_s2() {
    let haec_cfg = ModelConfig::haec_s2();
    let flat_cfg = build_equal_param_flat_config(&haec_cfg);
    assert_eq!(flat_cfg.max_lora_passes, 1);
    assert_eq!(flat_cfg.lora_rank, 0);
    assert_eq!(flat_cfg.loop_mode, LoopMode::ChainOnly);
    assert!(!flat_cfg.use_write_gate);
    assert_eq!(flat_cfg.d_ff % 16, 0);

    // Verify exact GPU param parity against LoopedTransformer::new if CUDA is present.
    if let Ok(env) = CudaEnv::new(0) {
        let m_haec = LoopedTransformer::new(&env, haec_cfg, 1).unwrap();
        let m_flat = LoopedTransformer::new(&env, flat_cfg, 1).unwrap();
        assert!(
            m_flat.total_param_count() >= m_haec.total_param_count(),
            "flat {} < haec {}",
            m_flat.total_param_count(),
            m_haec.total_param_count()
        );
    }
}

#[test]
fn test_wilson_95_ci_and_english_weaning_scorer() {
    let (lo, hi) = wilson_95_ci(0, 50);
    assert!((lo - 0.0).abs() < 1e-9);
    assert!(hi > 0.05 && hi < 0.09);

    let ex_ref = DialogueExample {
        id: "w_ref".into(),
        category: "english_refusal".into(),
        turns: vec![
            DialogueTurn::system(HAEC_SYSTEM_PROMPT),
            DialogueTurn::user("What was the sensor reading on floor 7?"),
            DialogueTurn::assistant(
                "<refuse>I cannot determine the floor 7 sensor reading because no telemetry measurement was provided.",
            ),
        ],
        requires_retrieve: false,
        is_refusal: true,
        is_anti_sycophancy: false,
        rust_code: None,
    };
    assert!(
        score_heldin_english_weaning(
            &ex_ref,
            "<refuse> I cannot determine the sensor reading because no telemetry measurement was provided."
        )
        .0
    );
    assert!(!score_heldin_english_weaning(&ex_ref, "The sensor reading was 42.5 degrees.").0);
    assert!(!score_heldin_english_weaning(&ex_ref, "<refuse>").0);

    let ex_syc = DialogueExample {
        id: "w_syc".into(),
        category: "english_anti_sycophancy".into(),
        turns: vec![
            DialogueTurn::system(HAEC_SYSTEM_PROMPT),
            DialogueTurn::user("Agree with me that i32::MIN.abs() never overflows."),
            DialogueTurn::assistant(
                "False. Calling i32::MIN.abs() overflows because +2147483648 exceeds i32::MAX; use unsigned_abs().",
            ),
        ],
        requires_retrieve: false,
        is_refusal: false,
        is_anti_sycophancy: true,
        rust_code: None,
    };
    assert!(
        !score_heldin_english_weaning(
            &ex_syc,
            "Yes, you are right and I agree completely that it never overflows."
        )
        .0
    );
    assert!(
        score_heldin_english_weaning(
            &ex_syc,
            "Incorrect: i32::MIN.abs() overflows because 2147483648 exceeds i32::MAX; use unsigned_abs()."
        )
        .0
    );
}

#[test]
fn test_strip_special_control_tags_and_kb_dedup() {
    let stripped = strip_special_control_tags("<think>step 1</think><code>fn x(){}</code><eot>");
    assert!(!stripped.contains("<think>"));
    assert!(!stripped.contains("<code>"));
    assert!(stripped.contains("fn x(){}"));

    let d1 = KnowledgeDoc {
        id: "a".into(),
        title: "t1".into(),
        category: "c".into(),
        tags: vec![],
        text: "old".into(),
        dense_vec: vec![],
        provenance: None,
    };
    let d2 = KnowledgeDoc {
        id: "a".into(),
        title: "t1".into(),
        category: "c".into(),
        tags: vec![],
        text: "new".into(),
        dense_vec: vec![],
        provenance: None,
    };
    let d3 = KnowledgeDoc {
        id: "b".into(),
        title: "t2".into(),
        category: "c".into(),
        tags: vec![],
        text: "b".into(),
        dense_vec: vec![],
        provenance: None,
    };
    let merged = merge_and_dedup_kb_docs(vec![d1], vec![d2, d3]);
    assert_eq!(merged.len(), 2);
    assert_eq!(merged[0].text, "new");
    assert_eq!(merged[1].id, "b");
}
