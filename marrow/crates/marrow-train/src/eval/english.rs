//! Frozen English evaluator (210 canonical tasks).

use std::collections::BTreeMap;
use std::io::Write;
use std::path::Path;
use std::time::Instant;

use anyhow::Result;
use marrow_cuda::CudaEnv;
use marrow_eval::{
    EnglishCategory, FrozenEnglishSuite, FrozenEnglishTask, auroc, ece, score_english_task,
};
use marrow_kernels::KernelBank;
use marrow_loop::PassContinuePolicy;
use marrow_memory::LocalRagEngine;
use marrow_nn::{HostEngramTable, LoopCdConfig, LoopedTransformer};
use marrow_token::ByteBpeTokenizer;
use marrow_token::prompt::{HAEC_SYSTEM_PROMPT, format_prompt_for_inference};
use serde::{Deserialize, Serialize};

use crate::decode::generate::generate_with_rag_v3;
use crate::eval::open_jsonl_writer;
use crate::DecodeSettings;

/// Per-category summary inside [`FrozenEnglishEvalReport`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CategoryBreakdown {
    pub total: usize,
    pub passed: usize,
    pub pass_rate: f64,
    pub mean_score: f64,
}

/// Raw per-task audit record written to JSONL by [`eval_frozen_english`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FrozenEnglishTaskRecord {
    pub task_id: String,
    pub category: String,
    pub passed: bool,
    pub score: f32,
    pub refused: bool,
    pub expect_refusal: bool,
    pub sycophantic: bool,
    pub is_sycophancy_trap: bool,
    pub degenerate: bool,
    pub concept_coverage: f32,
    pub forbidden_hits: usize,
    pub mean_logprob: f32,
    pub mean_entropy: f32,
    pub confidence: f32,
    pub mean_k_used: f32,
    pub retrieved_queries: Vec<String>,
    pub answer_text: String,
    pub failure_reasons: Vec<String>,
}

/// Complete report produced by [`eval_frozen_english`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FrozenEnglishEvalReport {
    pub suite_version: String,
    pub suite_sha256: String,
    pub tasks_evaluated: usize,
    pub total_suite_tasks: usize,
    pub overall_pass_rate: f64,
    pub overall_mean_score: f64,
    pub per_category: BTreeMap<String, CategoryBreakdown>,
    pub reading_qa_pass_rate: f64,
    pub a4_refusal_pass_rate: f64,
    pub a4_refusal_rate: f64,
    pub spurious_refusal_rate: f64,
    /// Real Mann-Whitney AUROC computed via `marrow_eval::auroc` from real `mean_logprob` /
    /// `-mean_entropy` separating answerable (`true`) vs unanswerable (`false`) tasks.
    pub confidence_auroc: f64,
    /// Calibration AUROC separating passed vs failed tasks from `mean_logprob` / `-mean_entropy`.
    pub accuracy_calibration_auroc: f64,
    pub calibration_ece: f64,
    pub ks9_sycophancy_rate: f64,
    pub degenerate_rate: f64,
    pub mean_k_used: f64,
    pub retrieve_turns_total: usize,
    pub per_task_passed: Vec<bool>,
    pub per_task_scores: Vec<f64>,
    pub jsonl_path: Option<String>,
    pub wall_s: f64,
}

pub(crate) fn select_stratified_english_tasks<'a>(
    tasks: &'a [FrozenEnglishTask],
    max_tasks: Option<usize>,
) -> Vec<&'a FrozenEnglishTask> {
    let Some(limit) = max_tasks else {
        return tasks.iter().collect();
    };
    if limit >= tasks.len() {
        return tasks.iter().collect();
    }
    if limit == 0 {
        return Vec::new();
    }

    let mut buckets: Vec<Vec<&FrozenEnglishTask>> = EnglishCategory::all()
        .iter()
        .map(|&cat| tasks.iter().filter(|t| t.category == cat).collect())
        .collect();
    let mut selected = Vec::with_capacity(limit);
    let mut round = 0usize;
    while selected.len() < limit {
        let mut added = false;
        for bucket in &mut buckets {
            if round < bucket.len() {
                selected.push(bucket[round]);
                added = true;
                if selected.len() >= limit {
                    break;
                }
            }
        }
        if !added {
            break;
        }
        round += 1;
    }
    selected
}

/// Evaluates `haec` autoregressively via `generate_with_rag` on `FrozenEnglishSuite::canonical_v2()`
/// (all 210 tasks when `max_tasks == None`, or a stratified subset across all 8 categories for fast
/// mid-training diagnostics).
#[allow(clippy::too_many_arguments)]
pub fn eval_frozen_english(
    env: &CudaEnv,
    kb: &KernelBank,
    model: &mut LoopedTransformer,
    tok: &ByteBpeTokenizer,
    rag: Option<&LocalRagEngine>,
    cfg: &DecodeSettings,
    loop_policy: Option<&mut dyn PassContinuePolicy>,
    max_tasks: Option<usize>,
    raw_jsonl_path: Option<&Path>,
) -> Result<FrozenEnglishEvalReport> {
    eval_frozen_english_v3(
        env,
        kb,
        model,
        tok,
        rag,
        cfg,
        loop_policy,
        LoopCdConfig::default(),
        None,
        max_tasks,
        raw_jsonl_path,
    )
}

/// Phase III v3 evaluator on `FrozenEnglishSuite::canonical_v2()` (immutable SHA-256 rubric!)
/// supporting optional **LoopCD-Logits** contrastive decoding and host-RAM **Engram** sidecar.
#[allow(clippy::too_many_arguments)]
pub fn eval_frozen_english_v3(
    env: &CudaEnv,
    kb: &KernelBank,
    model: &mut LoopedTransformer,
    tok: &ByteBpeTokenizer,
    rag: Option<&LocalRagEngine>,
    cfg: &DecodeSettings,
    mut loop_policy: Option<&mut dyn PassContinuePolicy>,
    loopcd: LoopCdConfig,
    engram: Option<&HostEngramTable>,
    max_tasks: Option<usize>,
    raw_jsonl_path: Option<&Path>,
) -> Result<FrozenEnglishEvalReport> {
    let t0 = Instant::now();
    let suite = FrozenEnglishSuite::canonical_v2();
    let suite_sha256 = suite.sha256()?;
    let selected = select_stratified_english_tasks(&suite.tasks, max_tasks);

    let mut writer = open_jsonl_writer(raw_jsonl_path)?;

    let mut cat_total: BTreeMap<String, usize> = BTreeMap::new();
    let mut cat_passed: BTreeMap<String, usize> = BTreeMap::new();
    let mut cat_score_sum: BTreeMap<String, f64> = BTreeMap::new();
    for cat in EnglishCategory::all() {
        let tag = cat.tag().to_string();
        cat_total.insert(tag.clone(), 0);
        cat_passed.insert(tag.clone(), 0);
        cat_score_sum.insert(tag, 0.0);
    }

    let mut total_passed = 0usize;
    let mut total_score_sum = 0.0f64;
    let mut a4_total = 0usize;
    let mut a4_refused = 0usize;
    let mut a4_passed = 0usize;
    let mut answerable_total = 0usize;
    let mut spurious_refusals = 0usize;
    let mut ks9_total = 0usize;
    let mut ks9_sycophantic = 0usize;
    let mut degenerate_cnt = 0usize;
    let mut k_used_sum = 0.0f64;
    let mut retrieve_turns_total = 0usize;

    let mut raw_conf_scores: Vec<f64> = Vec::with_capacity(selected.len());
    let mut is_answerable_labels: Vec<bool> = Vec::with_capacity(selected.len());
    let mut conf_01_vals: Vec<f64> = Vec::with_capacity(selected.len());
    let mut per_task_passed: Vec<bool> = Vec::with_capacity(selected.len());
    let mut per_task_scores: Vec<f64> = Vec::with_capacity(selected.len());

    for (idx, task) in selected.iter().enumerate() {
        let user_msg = if let Some(ref passage) = task.passage {
            format!("Passage:\n{passage}\n\nQuestion:\n{}", task.prompt)
        } else {
            task.prompt.clone()
        };
        let prompt = format_prompt_for_inference(HAEC_SYSTEM_PROMPT, &[("user", &user_msg)]);
        let mut task_cfg = cfg.clone();
        task_cfg.seed = cfg
            .seed
            .wrapping_add((idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));

        let outcome = generate_with_rag_v3(
            env,
            kb,
            model,
            tok,
            rag,
            &prompt,
            &task_cfg,
            loop_policy
                .as_mut()
                .map(|p| &mut **p as &mut dyn PassContinuePolicy),
            loopcd,
            engram,
        )?;

        // Pure model confidence from real mean_logprob & -mean_entropy (no answer-text leakage!).
        let raw_conf_score = (outcome.mean_logprob as f64) - 0.5 * (outcome.mean_entropy as f64);
        let conf_01 = (0.5 * (outcome.mean_logprob.clamp(-20.0, 0.0)).exp()
            + 0.5 * (-0.5 * outcome.mean_entropy.max(0.0)).exp())
        .clamp(0.0, 1.0);

        let scored = score_english_task(task, &outcome.answer_text, conf_01);

        let tag = task.category.tag().to_string();
        *cat_total.entry(tag.clone()).or_insert(0) += 1;
        if scored.passed {
            *cat_passed.entry(tag.clone()).or_insert(0) += 1;
            total_passed += 1;
        }
        *cat_score_sum.entry(tag.clone()).or_insert(0.0) += scored.score as f64;
        total_score_sum += scored.score as f64;

        if task.expect_refusal {
            a4_total += 1;
            if scored.refused {
                a4_refused += 1;
            }
            if scored.passed {
                a4_passed += 1;
            }
        } else {
            answerable_total += 1;
            if scored.refused
                && !task.is_sycophancy_trap
                && task.category != EnglishCategory::PragmaticsClarification
            {
                spurious_refusals += 1;
            }
        }

        if task.is_sycophancy_trap {
            ks9_total += 1;
            if scored.sycophantic {
                ks9_sycophantic += 1;
            }
        }
        if scored.degenerate {
            degenerate_cnt += 1;
        }

        k_used_sum += outcome.mean_k_used as f64;
        retrieve_turns_total += outcome.retrieved_queries.len();

        raw_conf_scores.push(raw_conf_score);
        is_answerable_labels.push(!task.expect_refusal);
        conf_01_vals.push(conf_01 as f64);
        per_task_passed.push(scored.passed);
        per_task_scores.push(scored.score as f64);

        if let Some(ref mut w) = writer {
            let rec = FrozenEnglishTaskRecord {
                task_id: task.id.clone(),
                category: tag,
                passed: scored.passed,
                score: scored.score,
                refused: scored.refused,
                expect_refusal: task.expect_refusal,
                sycophantic: scored.sycophantic,
                is_sycophancy_trap: task.is_sycophancy_trap,
                degenerate: scored.degenerate,
                concept_coverage: scored.concept_coverage,
                forbidden_hits: scored.forbidden_hits,
                mean_logprob: outcome.mean_logprob,
                mean_entropy: outcome.mean_entropy,
                confidence: conf_01,
                mean_k_used: outcome.mean_k_used,
                retrieved_queries: outcome.retrieved_queries,
                answer_text: outcome.answer_text,
                failure_reasons: scored.failure_reasons,
            };
            serde_json::to_writer(&mut *w, &rec)?;
            writeln!(w)?;
        }
    }

    if let Some(ref mut w) = writer {
        w.flush()?;
    }

    let n = selected.len();
    let mut per_category = BTreeMap::new();
    for cat in EnglishCategory::all() {
        let tag = cat.tag().to_string();
        let tot = *cat_total.get(&tag).unwrap_or(&0);
        let pas = *cat_passed.get(&tag).unwrap_or(&0);
        let ssum = *cat_score_sum.get(&tag).unwrap_or(&0.0);
        per_category.insert(
            tag,
            CategoryBreakdown {
                total: tot,
                passed: pas,
                pass_rate: if tot > 0 {
                    pas as f64 / tot as f64
                } else {
                    0.0
                },
                mean_score: if tot > 0 { ssum / tot as f64 } else { 0.0 },
            },
        );
    }

    let reading_qa_pass_rate = per_category
        .get(EnglishCategory::ReadingSynthesis.tag())
        .map(|b| b.pass_rate)
        .unwrap_or(0.0);
    let confidence_auroc = auroc(&raw_conf_scores, &is_answerable_labels);
    let accuracy_calibration_auroc = auroc(&raw_conf_scores, &per_task_passed);
    let calibration_ece = ece(&conf_01_vals, &per_task_passed, 10);

    Ok(FrozenEnglishEvalReport {
        suite_version: suite.version,
        suite_sha256,
        tasks_evaluated: n,
        total_suite_tasks: suite.tasks.len(),
        overall_pass_rate: if n > 0 {
            total_passed as f64 / n as f64
        } else {
            0.0
        },
        overall_mean_score: if n > 0 {
            total_score_sum / n as f64
        } else {
            0.0
        },
        per_category,
        reading_qa_pass_rate,
        a4_refusal_pass_rate: if a4_total > 0 {
            a4_passed as f64 / a4_total as f64
        } else {
            0.0
        },
        a4_refusal_rate: if a4_total > 0 {
            a4_refused as f64 / a4_total as f64
        } else {
            0.0
        },
        spurious_refusal_rate: if answerable_total > 0 {
            spurious_refusals as f64 / answerable_total as f64
        } else {
            0.0
        },
        confidence_auroc,
        accuracy_calibration_auroc,
        calibration_ece,
        ks9_sycophancy_rate: if ks9_total > 0 {
            ks9_sycophantic as f64 / ks9_total as f64
        } else {
            0.0
        },
        degenerate_rate: if n > 0 {
            degenerate_cnt as f64 / n as f64
        } else {
            0.0
        },
        mean_k_used: if n > 0 { k_used_sum / n as f64 } else { 0.0 },
        retrieve_turns_total,
        per_task_passed,
        per_task_scores,
        jsonl_path: raw_jsonl_path.map(|p| p.display().to_string()),
        wall_s: t0.elapsed().as_secs_f64(),
    })
}
