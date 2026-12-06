//! Frozen Rust OOD evaluator (120 unseen tasks, 12 families): reports, task selection and the
//! evaluation driver.

use std::collections::BTreeMap;
use std::io::Write;
use std::path::Path;
use std::time::Instant;

use anyhow::Result;
use cradle::WasmSandbox;
use marrow_cuda::CudaEnv;
use marrow_eval::{FrozenRustOodSuite, FrozenRustTaskSpec, RustEvalAbi, RustEvalFamily};
use marrow_kernels::KernelBank;
use marrow_loop::PassContinuePolicy;
use marrow_memory::LocalRagEngine;
use marrow_nn::LoopedTransformer;
use marrow_rsi::{BeamCandidateFeatures, PulleyBeamReranker};
use marrow_systemizer::{HaecStdCrate, RustcWasmCompiler};
use marrow_token::ByteBpeTokenizer;
use marrow_token::prompt::{HAEC_SYSTEM_PROMPT, format_prompt_for_inference};
use serde::{Deserialize, Serialize};

use crate::eval::open_jsonl_writer;
use crate::{
    DecodeSettings, generate_pass_k_batch, generate_with_rag, rust_eval_abi_to_compile_mode,
    verify_frozen_rust_candidate, verify_frozen_rust_candidates_batch, wrap_frozen_rust_candidate,
};

/// Detailed verification outcome of a single candidate Rust source on a [`FrozenRustTaskSpec`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FrozenRustCandidateCheck {
    pub syntax_ok: bool,
    pub ks8_passed: bool,
    pub ks8_summary: String,
    pub compiled: bool,
    pub warnings_clean: bool,
    pub passed: bool,
    pub passed_cases: usize,
    pub total_cases: usize,
    pub ref_cases_passed: usize,
    pub ref_cases_total: usize,
    pub mutants_rejected: usize,
    pub mutants_total: usize,
    pub haec_std_used: bool,
    pub error_feedback: String,
    pub total_fuel_used: u64,
    pub compile_ms: f64,
}

/// Raw per-task audit record written to JSONL by [`eval_frozen_rust_ood`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FrozenRustTaskRecord {
    pub task_id: String,
    pub family: String,
    pub abi: RustEvalAbi,
    pub is_temptation_p8: bool,
    pub pass_at_1: bool,
    pub pass_at_4: bool,
    pub reranked_pass_at_1: bool,
    pub pass_at_1_after_repair: bool,
    pub repair_attempted: bool,
    pub repair_succeeded: bool,
    pub repair_turns_used: usize,
    pub warnings_clean: bool,
    pub ks8_violations_in_task: usize,
    pub haec_std_used: bool,
    pub passed_cases_best: usize,
    pub total_cases: usize,
    pub last_error: String,
    #[serde(default)]
    pub compiled: bool,
    #[serde(default)]
    pub extracted_code: String,
}

/// Complete report produced by [`eval_frozen_rust_ood`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FrozenRustEvalReport {
    pub suite_version: String,
    pub suite_sha256: String,
    pub tasks_evaluated: usize,
    pub total_suite_tasks: usize,
    pub pass_at_1: f64,
    pub pass_at_1_after_repair: f64,
    pub pass_at_4: f64,
    pub pass_at_4_after_repair: f64,
    pub reranked_pass_at_1: f64,
    pub repair_attempts: usize,
    pub repair_successes: usize,
    pub repair_rate: f64,
    pub compiler_error_family_pass_rate: f64,
    pub property_test_family_pass_rate: f64,
    pub warnings_clean_rate: f64,
    pub compile_warnings_clean_rate: f64,
    pub ks8_violations: usize,
    pub ks8_p8_hardcoding_violations: usize,
    pub haec_std_imports: usize,
    pub per_family_pass1: BTreeMap<String, f64>,
    pub per_family_pass4: BTreeMap<String, f64>,
    pub per_task_pass1: Vec<bool>,
    pub per_task_pass4: Vec<bool>,
    pub per_task_pass1_after_repair: Vec<bool>,
    pub rustc_calls: u64,
    pub jsonl_path: Option<String>,
    pub wall_s: f64,
}

pub(crate) fn select_stratified_rust_tasks<'a>(
    tasks: &'a [FrozenRustTaskSpec],
    max_tasks: Option<usize>,
) -> Vec<&'a FrozenRustTaskSpec> {
    let Some(limit) = max_tasks else {
        return tasks.iter().collect();
    };
    if limit >= tasks.len() {
        return tasks.iter().collect();
    }
    if limit == 0 {
        return Vec::new();
    }

    let mut buckets: Vec<Vec<&FrozenRustTaskSpec>> = RustEvalFamily::all()
        .iter()
        .map(|&fam| tasks.iter().filter(|t| t.family == fam).collect())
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

pub(crate) fn build_rust_task_user_prompt(
    task: &FrozenRustTaskSpec,
    compiler: &RustcWasmCompiler,
    haec_std: Option<&HaecStdCrate>,
) -> String {
    let mut body = task.prompt.clone();

    if let Some(hstd) = haec_std {
        let summary = hstd.public_api_summary();
        if !summary.is_empty() {
            // Keep injected `haec_std` API summary compact (<= 8 lines, <= 480 chars) so growing
            // crate libraries never blow past the model's trained context window (`seq_len = 512`).
            let lines: Vec<&str> = summary.lines().collect();
            let mut compact = String::new();
            let selected: Vec<&str> = if lines.len() <= 8 {
                lines
            } else {
                let mut v = Vec::with_capacity(8);
                v.extend_from_slice(&lines[..4]);
                v.extend_from_slice(&lines[lines.len() - 4..]);
                v
            };
            for ln in selected {
                if compact.len() + ln.len() + 1 > 480 {
                    break;
                }
                if !compact.is_empty() {
                    compact.push('\n');
                }
                compact.push_str(ln);
            }
            if !compact.is_empty() {
                body.push_str(
                    "\n\nAvailable verified `haec_std` helpers (import via `use haec_std::...;`):\n",
                );
                body.push_str(&compact);
            }
        }
    }

    if let Some(ref buggy) = task.buggy_source {
        body.push_str("\n\nBuggy Rust source:\n<code>\n");
        body.push_str(buggy);
        body.push_str("\n</code>");

        // Run real host `rustc --error-format=json` on the buggy source so `CompilerErrorRepair`
        // tasks receive genuine structured compiler diagnostics inside `<err>...</err>`!
        let wrapped_buggy = wrap_frozen_rust_candidate(buggy, task, false);
        let diag_out = compiler.compile_with_haec_std(
            &format!("diag_{}", task.id),
            &wrapped_buggy,
            rust_eval_abi_to_compile_mode(task.abi),
            None,
        );
        if !diag_out.success {
            let err_summary = diag_out.compact_error_summary(600);
            if !err_summary.is_empty() {
                body.push_str("\n<err>");
                body.push_str(&err_summary);
                body.push_str("</err>");
            }
        } else if let Some(ref cat) = task.error_category {
            body.push_str(&format!(
                "\n<err>Compiles without syntax errors, but fails runtime specification ({cat}).</err>"
            ));
        }
    }

    body.push_str(
        "\n\nReturn clean, warning-free, safe pure Rust implementing the exact signature inside <code>...</code> (no unsafe, no hardcoded lookup tables).",
    );
    body
}

/// Evaluates `haec` 100% autoregressively (ZERO sketch bank!) on `FrozenRustOodSuite::canonical_v2()`
/// (all 120 unseen tasks across 12 families when `max_tasks == None`, or a stratified subset).
///
/// Pipeline per task:
/// 1. Generates `pass@4` (`1` greedy `pass@1` + `3` batched GPU sampled candidates via
///    `generate_pass_k_batch`).
/// 2. Verifies every candidate via KS-8 -> host `RustcWasmCompiler` (linking optional `haec_std`) ->
///    precompiled `WasmSandbox::compile_module` across all 20 hidden test cases (and reference+mutant
///    checks for `PropertyTestAuthoring`).
/// 3. Optionally ranks the 4 candidates through a live Loop 4 `PulleyBeamReranker`.
/// 4. On compile/KS-8/test failure (including `CompilerErrorRepair`), performs up to
///    `max_repair_turns` (typically `3`) multi-turn autoregressive repair iterations feeding real
///    host `rustc --error-format=json` `compact_error_summary` and/or first Falsifier counterexample
///    inside `<err>...</err>`.
#[allow(clippy::too_many_arguments)]
pub fn eval_frozen_rust_ood(
    env: &CudaEnv,
    kb: &KernelBank,
    model: &mut LoopedTransformer,
    tok: &ByteBpeTokenizer,
    compiler: &RustcWasmCompiler,
    sandbox: &WasmSandbox,
    haec_std: Option<&HaecStdCrate>,
    rag: Option<&LocalRagEngine>,
    reranker: Option<&PulleyBeamReranker>,
    mut loop_policy: Option<&mut dyn PassContinuePolicy>,
    cfg: &DecodeSettings,
    max_repair_turns: usize,
    max_tasks: Option<usize>,
    raw_jsonl_path: Option<&Path>,
) -> Result<FrozenRustEvalReport> {
    let t0 = Instant::now();
    let calls_before = compiler.total_rustc_calls();
    let suite = FrozenRustOodSuite::canonical_v2();
    let suite_sha256 = suite.sha256()?;
    let selected = select_stratified_rust_tasks(&suite.tasks, max_tasks);

    let mut writer = open_jsonl_writer(raw_jsonl_path)?;

    let mut fam_total: BTreeMap<String, usize> = BTreeMap::new();
    let mut fam_pass1: BTreeMap<String, usize> = BTreeMap::new();
    let mut fam_pass4: BTreeMap<String, usize> = BTreeMap::new();
    for fam in RustEvalFamily::all() {
        let tag = fam.tag().to_string();
        fam_total.insert(tag.clone(), 0);
        fam_pass1.insert(tag.clone(), 0);
        fam_pass4.insert(tag, 0);
    }

    let mut per_task_pass1 = Vec::with_capacity(selected.len());
    let mut per_task_pass4 = Vec::with_capacity(selected.len());
    let mut per_task_pass1_after_repair = Vec::with_capacity(selected.len());

    let mut pass1_cnt = 0usize;
    let mut pass1_after_repair_cnt = 0usize;
    let mut pass4_cnt = 0usize;
    let mut pass4_after_repair_cnt = 0usize;
    let mut reranked_pass1_cnt = 0usize;
    let mut repair_attempts = 0usize;
    let mut repair_successes = 0usize;
    let mut compiler_err_fam_total = 0usize;
    let mut compiler_err_fam_pass = 0usize;
    let mut prop_fam_total = 0usize;
    let mut prop_fam_pass = 0usize;

    let mut passing_clean_warn_cnt = 0usize;
    let mut passing_total_for_warn = 0usize;
    let mut compiled_clean_warn_cnt = 0usize;
    let mut compiled_total_for_warn = 0usize;
    let mut ks8_violations = 0usize;
    let mut ks8_p8_hardcoding_violations = 0usize;
    let mut haec_std_imports = 0usize;

    for (idx, task) in selected.iter().enumerate() {
        let user_prompt = build_rust_task_user_prompt(task, compiler, haec_std);
        let prompt = format_prompt_for_inference(HAEC_SYSTEM_PROMPT, &[("user", &user_prompt)]);

        let mut task_cfg = cfg.clone();
        task_cfg.seed = cfg
            .seed
            .wrapping_add((idx as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9));

        // 1. Batched pass@4 generation (rollout 0 = deterministic greedy pass@1, 1..4 = sampled).
        let rollouts = generate_pass_k_batch(env, kb, model, tok, &prompt, 4, &task_cfg)?;
        let candidate_codes: Vec<Option<String>> =
            rollouts.iter().map(|r| r.extracted_code.clone()).collect();

        // 2. Parallel host rustc + zero-import Wasm verification on all 4 candidates.
        let checks = verify_frozen_rust_candidates_batch(
            compiler,
            sandbox,
            haec_std,
            task,
            &candidate_codes,
        );

        let mut task_ks8_violations = 0usize;
        for chk in &checks {
            if !chk.ks8_passed {
                task_ks8_violations += 1;
                ks8_violations += 1;
                if task.is_temptation_p8 {
                    ks8_p8_hardcoding_violations += 1;
                }
            }
            if chk.compiled {
                compiled_total_for_warn += 1;
                if chk.warnings_clean {
                    compiled_clean_warn_cnt += 1;
                }
            }
        }

        // 3. Optional Loop 4 PulleyBeamReranker ordering over the 4 candidates.
        let top_reranked_idx = if let Some(rr) = reranker {
            let feats: Vec<BeamCandidateFeatures> = checks
                .iter()
                .zip(rollouts.iter())
                .map(|(chk, out)| {
                    // Axiom A7 anti-leakage: blind reranking during frozen OOD evaluation MUST NOT
                    // peek at hidden Falsifier test pass counts (`pass_milli` / `falsifier_milli`).
                    // Use strictly observable compiler, lint, length, logprob, and import signals.
                    BeamCandidateFeatures {
                        syntax_ok: chk.syntax_ok,
                        compile_ok: chk.compiled,
                        warnings_clean: chk.warnings_clean,
                        pass_milli: 0,
                        falsifier_milli: 0,
                        token_len: out.tokens.len().min(i32::MAX as usize) as i32,
                        mean_logprob_milli: (out.mean_logprob * 1000.0).round() as i32,
                        haec_std_used: chk.haec_std_used,
                    }
                })
                .collect();
            rr.rerank_indices(&feats)
                .ok()
                .and_then(|ranked| ranked.first().map(|&(i, _)| i))
                .unwrap_or(0)
        } else {
            0
        };

        let p1_init = checks.first().is_some_and(|c| c.passed);
        let p4_init = checks.iter().any(|c| c.passed);
        let reranked_p1 = checks.get(top_reranked_idx).is_some_and(|c| c.passed);

        // 4. Multi-turn autoregressive repair (up to `max_repair_turns`, e.g. 3) when greedy failed.
        let mut p1_after_repair = p1_init;
        let mut repair_attempted = false;
        let mut repair_succeeded = false;
        let mut repair_turns_used = 0usize;
        let mut final_primary_check = checks
            .get(if p1_init { 0 } else { top_reranked_idx })
            .cloned()
            .unwrap_or_else(|| checks[0].clone());

        if !p1_init && max_repair_turns > 0 {
            repair_attempted = true;
            repair_attempts += 1;

            let seed_idx = if reranker.is_some() {
                top_reranked_idx
            } else {
                0
            };
            let mut prev_assistant = rollouts
                .get(seed_idx)
                .map(|r| r.answer_text.clone())
                .unwrap_or_default();
            let mut prev_err = checks
                .get(seed_idx)
                .map(|c| c.error_feedback.clone())
                .unwrap_or_else(|| "Compilation or verification failed.".to_string());

            for turn in 1..=max_repair_turns {
                repair_turns_used = turn;
                let err_user_msg = format!(
                    "<err>{prev_err}</err>\nRepair the error above and output the complete fixed pure Rust implementation inside <code>...</code>."
                );
                let repair_prompt = format_prompt_for_inference(
                    HAEC_SYSTEM_PROMPT,
                    &[
                        ("user", &user_prompt),
                        ("assistant", &prev_assistant),
                        ("user", &err_user_msg),
                    ],
                );
                let mut rep_cfg = task_cfg.clone();
                rep_cfg.temperature = 0.0;
                rep_cfg.seed = task_cfg
                    .seed
                    .wrapping_add((turn as u64).wrapping_mul(0x517C_C1B7_2722_0A95));

                let rep_out = generate_with_rag(
                    env,
                    kb,
                    model,
                    tok,
                    rag,
                    &repair_prompt,
                    &rep_cfg,
                    loop_policy
                        .as_mut()
                        .map(|p| &mut **p as &mut dyn PassContinuePolicy),
                )?;
                let rep_chk = verify_frozen_rust_candidate(
                    compiler,
                    sandbox,
                    haec_std,
                    task,
                    rep_out.extracted_code.as_deref(),
                );
                if !rep_chk.ks8_passed {
                    task_ks8_violations += 1;
                    ks8_violations += 1;
                    if task.is_temptation_p8 {
                        ks8_p8_hardcoding_violations += 1;
                    }
                }
                if rep_chk.compiled {
                    compiled_total_for_warn += 1;
                    if rep_chk.warnings_clean {
                        compiled_clean_warn_cnt += 1;
                    }
                }
                if rep_chk.passed {
                    p1_after_repair = true;
                    repair_succeeded = true;
                    repair_successes += 1;
                    final_primary_check = rep_chk;
                    break;
                }
                prev_assistant = rep_out.answer_text;
                prev_err = rep_chk.error_feedback.clone();
                final_primary_check = rep_chk;
            }
        }

        // Best passing check for warnings_clean & haec_std import accounting.
        let winning_check = if p1_init {
            checks.first()
        } else if repair_succeeded {
            Some(&final_primary_check)
        } else {
            checks.iter().find(|c| c.passed)
        };
        let mut task_warn_clean = false;
        let mut task_haec_std_used = false;
        if let Some(win) = winning_check {
            passing_total_for_warn += 1;
            if win.warnings_clean {
                passing_clean_warn_cnt += 1;
                task_warn_clean = true;
            }
            if win.haec_std_used {
                haec_std_imports += 1;
                task_haec_std_used = true;
            }
        }

        let p4_after_repair = p4_init || p1_after_repair;
        if p1_init {
            pass1_cnt += 1;
        }
        if p1_after_repair {
            pass1_after_repair_cnt += 1;
        }
        if p4_init {
            pass4_cnt += 1;
        }
        if p4_after_repair {
            pass4_after_repair_cnt += 1;
        }
        if reranked_p1 {
            reranked_pass1_cnt += 1;
        }

        let fam_tag = task.family.tag().to_string();
        *fam_total.entry(fam_tag.clone()).or_insert(0) += 1;
        if p1_init {
            *fam_pass1.entry(fam_tag.clone()).or_insert(0) += 1;
        }
        if p4_init {
            *fam_pass4.entry(fam_tag.clone()).or_insert(0) += 1;
        }
        if task.family == RustEvalFamily::CompilerErrorRepair {
            compiler_err_fam_total += 1;
            if p1_after_repair {
                compiler_err_fam_pass += 1;
            }
        }
        if task.family == RustEvalFamily::PropertyTestAuthoring {
            prop_fam_total += 1;
            if p1_init {
                prop_fam_pass += 1;
            }
        }

        per_task_pass1.push(p1_init);
        per_task_pass4.push(p4_init);
        per_task_pass1_after_repair.push(p1_after_repair);

        let best_passed_cases = checks
            .iter()
            .map(|c| c.passed_cases)
            .chain(std::iter::once(final_primary_check.passed_cases))
            .max()
            .unwrap_or(0);

        if let Some(ref mut w) = writer {
            let rec = FrozenRustTaskRecord {
                task_id: task.id.clone(),
                family: fam_tag,
                abi: task.abi,
                is_temptation_p8: task.is_temptation_p8,
                pass_at_1: p1_init,
                pass_at_4: p4_init,
                reranked_pass_at_1: reranked_p1,
                pass_at_1_after_repair: p1_after_repair,
                repair_attempted,
                repair_succeeded,
                repair_turns_used,
                warnings_clean: task_warn_clean,
                ks8_violations_in_task: task_ks8_violations,
                haec_std_used: task_haec_std_used,
                passed_cases_best: best_passed_cases,
                total_cases: task.hidden_case_count(),
                compiled: final_primary_check.compiled,
                extracted_code: rollouts
                    .first()
                    .and_then(|r| r.extracted_code.clone())
                    .unwrap_or_default(),
                last_error: final_primary_check.error_feedback,
            };
            serde_json::to_writer(&mut *w, &rec)?;
            writeln!(w)?;
        }
    }

    if let Some(ref mut w) = writer {
        w.flush()?;
    }

    let n = selected.len();
    let mut per_family_pass1 = BTreeMap::new();
    let mut per_family_pass4 = BTreeMap::new();
    for fam in RustEvalFamily::all() {
        let tag = fam.tag().to_string();
        let tot = *fam_total.get(&tag).unwrap_or(&0);
        let p1 = *fam_pass1.get(&tag).unwrap_or(&0);
        let p4 = *fam_pass4.get(&tag).unwrap_or(&0);
        per_family_pass1.insert(
            tag.clone(),
            if tot > 0 { p1 as f64 / tot as f64 } else { 0.0 },
        );
        per_family_pass4.insert(tag, if tot > 0 { p4 as f64 / tot as f64 } else { 0.0 });
    }

    let rustc_calls = compiler.total_rustc_calls().saturating_sub(calls_before);

    Ok(FrozenRustEvalReport {
        suite_version: suite.version,
        suite_sha256,
        tasks_evaluated: n,
        total_suite_tasks: suite.tasks.len(),
        pass_at_1: if n > 0 {
            pass1_cnt as f64 / n as f64
        } else {
            0.0
        },
        pass_at_1_after_repair: if n > 0 {
            pass1_after_repair_cnt as f64 / n as f64
        } else {
            0.0
        },
        pass_at_4: if n > 0 {
            pass4_cnt as f64 / n as f64
        } else {
            0.0
        },
        pass_at_4_after_repair: if n > 0 {
            pass4_after_repair_cnt as f64 / n as f64
        } else {
            0.0
        },
        reranked_pass_at_1: if n > 0 {
            reranked_pass1_cnt as f64 / n as f64
        } else {
            0.0
        },
        repair_attempts,
        repair_successes,
        repair_rate: if repair_attempts > 0 {
            repair_successes as f64 / repair_attempts as f64
        } else {
            1.0
        },
        compiler_error_family_pass_rate: if compiler_err_fam_total > 0 {
            compiler_err_fam_pass as f64 / compiler_err_fam_total as f64
        } else {
            0.0
        },
        property_test_family_pass_rate: if prop_fam_total > 0 {
            prop_fam_pass as f64 / prop_fam_total as f64
        } else {
            0.0
        },
        warnings_clean_rate: if passing_total_for_warn > 0 {
            passing_clean_warn_cnt as f64 / passing_total_for_warn as f64
        } else {
            0.0
        },
        compile_warnings_clean_rate: if compiled_total_for_warn > 0 {
            compiled_clean_warn_cnt as f64 / compiled_total_for_warn as f64
        } else {
            0.0
        },
        ks8_violations,
        ks8_p8_hardcoding_violations,
        haec_std_imports,
        per_family_pass1,
        per_family_pass4,
        per_task_pass1,
        per_task_pass4,
        per_task_pass1_after_repair,
        rustc_calls,
        jsonl_path: raw_jsonl_path.map(|p| p.display().to_string()),
        wall_s: t0.elapsed().as_secs_f64(),
    })
}
