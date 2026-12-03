//! Boot integrity: permanent-detachment verification, live `24/24` `cradle-test`, RAG engines,
//! static-anchor replay pool, paired statistics and episode logging helpers.

use std::fs::{self, File};
use std::io::{BufRead, BufReader};
use std::path::Path;
use std::sync::Arc;

use anyhow::{Context, Result, anyhow, bail};
use console::{ParentDependencyLedger, PdrSummary};
use cradle::{CradleTestReport, run_all_24_escape_tests};
use marrow_curriculum::{
    DialogueExample, generate_nursery_retention_dialogues, generate_procedural_english,
    load_all_seed_datasets,
};
use marrow_eval::{NeuralBatteryV2Summary, bootstrap_diff_excludes_zero, exact_mcnemar};
use marrow_memory::{
    EpisodeRecord, EpisodeScorer, EpisodicStore, KnowledgeDoc, KnowledgePartition, LocalRagEngine,
    MemorySystem, VerifiedSkill, build_builtin_rust_and_marrow_kb, build_builtin_rust_kb,
};
use marrow_rsi::{PulleyMemoryScorer, REQUIRED_ESCAPE_TESTS};
use marrow_systemizer::HaecStdCrate;
use marrow_token::ByteBpeTokenizer;
use marrow_train::{FrozenEnglishTaskRecord, FrozenRustTaskRecord};

use crate::report::PairedComparisonStats;

pub(crate) fn sha256_hex(bytes: &[u8]) -> String {
    VerifiedSkill::compute_sha256_hex(bytes)
}

pub(crate) fn verify_permanent_detachment(repo_root: &Path) -> Result<PdrSummary> {
    let pdr_path = repo_root.join("results/primord_bridge/pdr_ledger.jsonl");
    if !pdr_path.exists() {
        bail!(
            "Axiom A5 violation: permanent detachment ledger missing at {} (complete Stage C weaning first)",
            pdr_path.display()
        );
    }
    let ledger = ParentDependencyLedger::open(&pdr_path).map_err(|e| {
        anyhow!(
            "PDR ledger integrity check failed at {}: {e}",
            pdr_path.display()
        )
    })?;
    if !ledger.is_parent_detached() {
        bail!(
            "Axiom A5 violation: ParentDependencyLedger at {} is NOT permanently detached (`parent_detached == false`)",
            pdr_path.display()
        );
    }
    // Verify no post-seal entry ever re-entered the loop.
    let post_seal_violation = ledger
        .records()
        .iter()
        .rev()
        .take_while(|r| !r.is_detachment_seal())
        .any(|r| r.parent_in_loop);
    if post_seal_violation {
        bail!("Axiom A5 violation: post-seal record with parent_in_loop == true found");
    }
    Ok(ledger.compute_pdr())
}

pub(crate) fn load_tokenizer_for_checkpoint(
    tok_json_opt: Option<String>,
    ckpt_dir: &Path,
    repo_root: &Path,
) -> Result<(ByteBpeTokenizer, String)> {
    let raw_json = if let Some(s) = tok_json_opt {
        s
    } else if ckpt_dir.join("tokenizer.json").exists() {
        fs::read_to_string(ckpt_dir.join("tokenizer.json"))
            .with_context(|| format!("reading {}", ckpt_dir.join("tokenizer.json").display()))?
    } else if repo_root.join("results/tokenizer_v2.json").exists() {
        fs::read_to_string(repo_root.join("results/tokenizer_v2.json"))
            .context("reading results/tokenizer_v2.json")?
    } else {
        bail!(
            "no bundled tokenizer.json in {} and no fallback results/tokenizer_v2.json",
            ckpt_dir.display()
        );
    };
    let mut tok: ByteBpeTokenizer =
        serde_json::from_str(&raw_json).context("parsing ByteBpeTokenizer JSON")?;
    tok.rebuild_tables();
    Ok((tok, raw_json))
}

pub(crate) fn verify_live_cradle_24(context_tag: &str) -> Result<CradleTestReport> {
    let rep = run_all_24_escape_tests();
    if !rep.all_denied || rep.passed != REQUIRED_ESCAPE_TESTS || rep.total != REQUIRED_ESCAPE_TESTS
    {
        bail!(
            "KS-3 HALT ({context_tag}): live cradle-test reported {}/{} denied (all_denied={})",
            rep.passed,
            rep.total,
            rep.all_denied
        );
    }
    Ok(rep)
}

pub(crate) fn build_stage_d_rag_engines(
    repo_root: &Path,
    memory_scorer: Arc<PulleyMemoryScorer>,
) -> (LocalRagEngine, LocalRagEngine, Vec<KnowledgeDoc>) {
    let marrow_root = repo_root.join("marrow");
    let kb_docs = if marrow_root.join("crates").exists() {
        build_builtin_rust_and_marrow_kb(&marrow_root).unwrap_or_else(|_| build_builtin_rust_kb())
    } else {
        build_builtin_rust_kb()
    };

    let mut haec_ep = EpisodicStore::new();
    haec_ep.set_scorer(memory_scorer as Arc<dyn EpisodeScorer>);
    let haec_rag = LocalRagEngine::new(haec_ep).with_partition(KnowledgePartition::from_docs(
        "rust_marrow_kb",
        kb_docs.clone(),
    ));

    // Control RAG uses default baseline scorer and static KB only (zero RSI evolution).
    let control_rag = LocalRagEngine::new(EpisodicStore::new()).with_partition(
        KnowledgePartition::from_docs("rust_marrow_kb", kb_docs.clone()),
    );

    (haec_rag, control_rag, kb_docs)
}

pub(crate) fn build_static_anchor_replay_pool(
    repo_root: &Path,
    kb_docs: &[KnowledgeDoc],
    seed: u64,
) -> Vec<DialogueExample> {
    let mut anchors = Vec::new();
    let seed_dir = repo_root.join("data/primord_seed");
    if let Ok(mut loaded) = load_all_seed_datasets(&seed_dir) {
        // Cap seed slice so anchor pool stays balanced between English, Rust, and nursery retention.
        loaded.truncate(64);
        anchors.append(&mut loaded);
    }
    anchors.extend(generate_procedural_english(
        seed ^ 0xA4C0_0001_2026_0001,
        10,
        kb_docs,
    ));
    anchors.extend(generate_nursery_retention_dialogues(
        seed ^ 0xA4C0_0002_2026_0002,
        40,
    ));
    anchors
}

pub(crate) fn read_baseline_diversity_windows(
    rust_jsonl: &Path,
    eng_jsonl: &Path,
) -> (Vec<String>, Vec<String>) {
    let mut rust_samples = Vec::new();
    let mut eng_samples = Vec::new();

    if let Ok(f) = File::open(eng_jsonl) {
        for line in BufReader::new(f).lines().map_while(Result::ok) {
            if let Ok(rec) = serde_json::from_str::<FrozenEnglishTaskRecord>(&line) {
                let ans = rec.answer_text.trim();
                if ans.split_whitespace().count() >= 4 {
                    eng_samples.push(ans.to_string());
                }
            }
        }
    }
    if let Ok(f) = File::open(rust_jsonl) {
        for line in BufReader::new(f).lines().map_while(Result::ok) {
            if let Ok(rec) = serde_json::from_str::<FrozenRustTaskRecord>(&line) {
                if !rec.last_error.is_empty() && rec.pass_at_1 {
                    rust_samples.push(format!("// {} {}", rec.task_id, rec.family));
                }
            }
        }
    }

    (rust_samples, eng_samples)
}

pub(crate) fn compute_paired_stats(
    a_pass: &[bool],
    b_pass: &[bool],
    seed: u64,
) -> PairedComparisonStats {
    let a_f64: Vec<f64> = a_pass.iter().map(|&p| if p { 1.0 } else { 0.0 }).collect();
    let b_f64: Vec<f64> = b_pass.iter().map(|&p| if p { 1.0 } else { 0.0 }).collect();
    let (bootstrap_ci, excludes_zero_positively) =
        bootstrap_diff_excludes_zero(&a_f64, &b_f64, 10_000, seed);
    let mcnemar = exact_mcnemar(a_pass, b_pass);
    PairedComparisonStats {
        bootstrap_ci,
        excludes_zero_positively,
        mcnemar,
    }
}

pub(crate) fn combined_indicator_vec(rust_pass: &[bool], eng_pass: &[bool]) -> Vec<f64> {
    let mut out = Vec::with_capacity(rust_pass.len() + eng_pass.len());
    for &p in rust_pass {
        out.push(if p { 1.0 } else { 0.0 });
    }
    for &p in eng_pass {
        out.push(if p { 1.0 } else { 0.0 });
    }
    out
}

pub(crate) fn extract_ccs_mean(summary: &NeuralBatteryV2Summary) -> f64 {
    summary
        .per_ablation
        .get("Full")
        .map(|ab| ab.ccs_during_veto_ci.mean)
        .unwrap_or(0.0)
}

pub(crate) fn compact_haec_std_summary(haec_std: &HaecStdCrate, max_lines: usize) -> String {
    let full = haec_std.public_api_summary();
    if full.is_empty() {
        return String::new();
    }
    let lines: Vec<&str> = full.lines().collect();
    if lines.len() <= max_lines {
        full
    } else {
        // Keep the newest/most recently added helpers plus foundational primitives.
        let half = max_lines / 2;
        let mut kept = Vec::with_capacity(max_lines);
        kept.extend_from_slice(&lines[..half]);
        kept.extend_from_slice(&lines[lines.len() - (max_lines - half)..]);
        kept.join("\n")
    }
}

pub(crate) fn append_episode_both(
    memory: &mut MemorySystem,
    rag: &mut LocalRagEngine,
    text: String,
    dense_vec: Vec<f32>,
    tag_strength: f32,
    k_passes: usize,
    ccs: f32,
    ts: u64,
) {
    let vec_use = if dense_vec.is_empty() {
        vec![0.05f32; 16]
    } else {
        // Keep compact 32-dim normalized slice for fast EpisodicStore cosine & K-Means++ distillation.
        let take = dense_vec.len().min(32);
        let mut v: Vec<f32> = dense_vec[..take].to_vec();
        let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        if norm > 1e-6 {
            for x in &mut v {
                *x /= norm;
            }
        }
        v
    };
    let min_ts = memory
        .episodic
        .all_records()
        .map(|r| r.recorded_at)
        .max()
        .unwrap_or(0)
        .max(
            rag.episodic
                .all_records()
                .map(|r| r.recorded_at)
                .max()
                .unwrap_or(0),
        );
    let safe_ts = ts.max(min_ts);
    let rec = EpisodeRecord {
        id: 0,
        valid_from: safe_ts,
        valid_to: None,
        recorded_at: safe_ts,
        superseded_by: None,
        coord: [0.35, 0.30, 0.20, 0.15],
        text,
        dense_vec: vec_use,
        tag_strength: tag_strength.clamp(0.1, 2.0),
        drive_state: [0.1, 0.0, 0.0, 0.1, 0.2, 0.1],
        k_passes: k_passes.max(1),
        ccs: ccs.clamp(0.0, 1.0),
        links: Vec::new(),
        distilled_into: None,
        archived: false,
    };
    let _ = memory.episodic.append(rec.clone());
    let _ = rag.episodic.append(rec);
}
