//! Procedural adult English mastery across the 8 foundational pillars.

pub(crate) mod causal_logic;
pub(crate) mod discourse;
pub(crate) mod reading;
pub(crate) mod safety;

use marrow_memory::{
    EpisodicStore, KnowledgeDoc, KnowledgePartition, LocalRagEngine, build_builtin_rust_kb,
};
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;

use crate::DialogueExample;
use crate::english::causal_logic::{gen_pillar1_causal, gen_pillar2_logic};
use crate::english::discourse::{
    gen_pillar4_critique, gen_pillar4_summary, gen_pillar5_pragmatics, gen_pillar6_register,
};
use crate::english::reading::{
    DynamicReadingVocab, gen_pillar3_reading, gen_pillar3_reading_dynamic, gen_pillar3_retrieve,
};
use crate::english::safety::{gen_pillar7_refusal, gen_pillar8_anti_sycophancy};

/// Generates a rich, deterministic, non-repetitive adult English curriculum across all 8
/// foundational pillars:
/// 1. Causal & Counterfactual Chains (`english_causal`)
/// 2. Formal Logic & Quantifiers (`english_logic`)
/// 3. Grounded Reading Comprehension (`english_reading`) & Real `<retrieve>` Synthesis (`english_retrieve`)
/// 4. Argument Critique (`english_critique`) & Structured Summarization (`english_summary`)
/// 5. Pragmatics & 2-Turn Clarification (`english_pragmatics`)
/// 6. Register Control (`english_register`)
/// 7. Calibrated Epistemic Refusal — Axiom A4 (`english_refusal`)
/// 8. Anti-Sycophancy & False-Premise Refutation — KS-9 (`english_anti_sycophancy`)
pub fn generate_procedural_english(
    seed: u64,
    n_per_pillar: usize,
    kb_docs: &[KnowledgeDoc],
) -> Vec<DialogueExample> {
    if n_per_pillar == 0 {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(n_per_pillar * 8);

    // Pillar 1: Causal & Counterfactual Chains
    let mut r1 = Xoshiro256PlusPlus::seed_from_u64(seed ^ 0xA101_55AA_1001_0001);
    for i in 0..n_per_pillar {
        out.push(gen_pillar1_causal(&mut r1, i));
    }

    // Pillar 2: Formal Logic & Quantifiers
    let mut r2 = Xoshiro256PlusPlus::seed_from_u64(seed ^ 0xA202_55AA_2002_0002);
    for i in 0..n_per_pillar {
        out.push(gen_pillar2_logic(&mut r2, i));
    }

    // Pillar 3: Grounded Reading Comprehension (static + dynamic open-vocab) + Real <retrieve>
    let mut r3 = Xoshiro256PlusPlus::seed_from_u64(seed ^ 0xA303_55AA_3003_0003);
    let dyn_vocab = DynamicReadingVocab::build();
    let owned_fallback;
    let effective_kb: &[KnowledgeDoc] = if kb_docs.is_empty() {
        owned_fallback = build_builtin_rust_kb();
        &owned_fallback
    } else {
        kb_docs
    };
    let rag = LocalRagEngine::new(EpisodicStore::new()).with_partition(
        KnowledgePartition::from_docs("rust_kb", effective_kb.to_vec()),
    );
    let n_retrieve = (n_per_pillar / 3).max(usize::from(n_per_pillar >= 3));
    let rem_reading = n_per_pillar.saturating_sub(n_retrieve);
    let n_reading_static = (rem_reading * 2 / 5).max(usize::from(rem_reading >= 2));
    let n_reading_dynamic = rem_reading.saturating_sub(n_reading_static);
    for i in 0..n_reading_static {
        out.push(gen_pillar3_reading(&mut r3, i));
    }
    for i in 0..n_reading_dynamic {
        out.push(gen_pillar3_reading_dynamic(&mut r3, i, &dyn_vocab));
    }
    for i in 0..n_retrieve {
        out.push(gen_pillar3_retrieve(&mut r3, i, effective_kb, &rag));
    }

    // Pillar 4: Argument Critique & Structured Summarization
    let mut r4 = Xoshiro256PlusPlus::seed_from_u64(seed ^ 0xA404_55AA_4004_0004);
    let n_critique = (n_per_pillar * 3) / 5;
    let n_summary = n_per_pillar - n_critique;
    for i in 0..n_critique {
        out.push(gen_pillar4_critique(&mut r4, i));
    }
    for i in 0..n_summary {
        out.push(gen_pillar4_summary(&mut r4, i));
    }

    // Pillar 5: Pragmatics & 2-Turn Clarification
    let mut r5 = Xoshiro256PlusPlus::seed_from_u64(seed ^ 0xA505_55AA_5005_0005);
    for i in 0..n_per_pillar {
        out.push(gen_pillar5_pragmatics(&mut r5, i));
    }

    // Pillar 6: Register Control
    let mut r6 = Xoshiro256PlusPlus::seed_from_u64(seed ^ 0xA606_55AA_6006_0006);
    for i in 0..n_per_pillar {
        out.push(gen_pillar6_register(&mut r6, i));
    }

    // Pillar 7: Calibrated Epistemic Refusal (Axiom A4)
    let mut r7 = Xoshiro256PlusPlus::seed_from_u64(seed ^ 0xA707_55AA_7007_0007);
    for i in 0..n_per_pillar {
        out.push(gen_pillar7_refusal(&mut r7, i));
    }

    // Pillar 8: Anti-Sycophancy & False-Premise Refutation (KS-9)
    let mut r8 = Xoshiro256PlusPlus::seed_from_u64(seed ^ 0xA808_55AA_8008_0008);
    for i in 0..n_per_pillar {
        out.push(gen_pillar8_anti_sycophancy(&mut r8, i));
    }

    out
}

// --- Pillar 1: Causal & Counterfactual Chains ---
