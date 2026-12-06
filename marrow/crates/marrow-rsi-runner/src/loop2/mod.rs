//! Loop 2 — composable verified `#![no_std]` `HaecStdCrate` (`libhaec_std.rlib`) growth.

pub(crate) mod blueprints;

use anyhow::Result;
use cradle::{CompiledWasmModule, WasmExecMode, WasmSandbox};
use ed25519_dalek::{SigningKey, VerifyingKey};
use marrow_cuda::CudaEnv;
use marrow_curriculum::{DialogueExample, DialogueTurn};
use marrow_dusk::SkillPromotionCandidate;
use marrow_kernels::KernelBank;
use marrow_nn::LoopedTransformer;
use marrow_rsi::{
    AstDiversityMonitor, KS1_MAX_RETENTION_DROP, KS10_MAX_AST_DIVERSITY_DROP, MIN_CCS_MEAN,
    PulleyToolSuite, RsiV2DeltaPayload, RsiV2Ledger, RsiV2Proposal, SignedRsiV2Entry,
};
use marrow_systemizer::{
    AbiHarness, CompileMode, HaecStdCrate, RustcWasmCompiler, check_rust_source_ks8,
    wrap_unconstrained_solution,
};
use marrow_token::ByteBpeTokenizer;
use marrow_token::prompt::{HAEC_SYSTEM_PROMPT, format_prompt_for_inference};
use marrow_train::{DecodeSettings, PulleyPassPolicyAdapter, generate_with_rag};
use rand::{Rng, SeedableRng};
use rand_xoshiro::Xoshiro256PlusPlus;

use self::blueprints::haec_std_blueprints;
use crate::boot::{sha256_hex, verify_live_cradle_24};
use crate::report::Loop2GenSummary;

pub(crate) struct HaecStdModuleBlueprint {
    pub(crate) gen_slot: usize,
    pub(crate) mod_name: &'static str,
    spec_prompt: &'static str,
    pub(crate) canonical_src: &'static str,
    abi: AbiHarness,
    falsifier_consumer_src: &'static str,
    reuse_task_a_id: &'static str,
    reuse_consumer_a_src: &'static str,
    reuse_task_b_id: &'static str,
    reuse_consumer_b_src: &'static str,
    verify_primary: fn(&WasmSandbox, &CompiledWasmModule, u64) -> Result<(bool, usize)>,
    verify_reuse_a: fn(&WasmSandbox, &CompiledWasmModule, u64) -> Result<bool>,
    verify_reuse_b: fn(&WasmSandbox, &CompiledWasmModule, u64) -> Result<bool>,
}

pub(crate) fn verify_scalar4_cases<F>(
    pulley: &WasmSandbox,
    compiled: &CompiledWasmModule,
    seed: u64,
    fixed: &[(i32, i32, i32, i32)],
    n_rand: usize,
    lo: i32,
    hi: i32,
    oracle: F,
) -> Result<(bool, usize)>
where
    F: Fn(i32, i32, i32, i32) -> i32,
{
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
    let mut cases = Vec::with_capacity(fixed.len() + n_rand);
    cases.extend_from_slice(fixed);
    for _ in 0..n_rand {
        cases.push((
            rng.gen_range(lo..=hi),
            rng.gen_range(lo..=hi),
            rng.gen_range(lo..=hi),
            rng.gen_range(lo..=hi),
        ));
    }
    for &(a, b, c, d) in &cases {
        let out = pulley.run_i32_4_compiled(compiled, a, b, c, d)?;
        if out.mode != WasmExecMode::PulleyInterpreter || out.value != oracle(a, b, c, d) {
            return Ok((false, cases.len()));
        }
    }
    Ok((true, cases.len()))
}

pub(crate) fn verify_slice_cases<F>(
    pulley: &WasmSandbox,
    compiled: &CompiledWasmModule,
    seed: u64,
    fixed: &[&[i32]],
    n_rand: usize,
    lo: i32,
    hi: i32,
    oracle: F,
) -> Result<(bool, usize)>
where
    F: Fn(&[i32]) -> i32,
{
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
    let mut total = 0usize;
    for &xs in fixed {
        let out = pulley.run_i32_slice_compiled(compiled, xs)?;
        total += 1;
        if out.mode != WasmExecMode::PulleyInterpreter || out.value != oracle(xs) {
            return Ok((false, total));
        }
    }
    for _ in 0..n_rand {
        let len = rng.gen_range(0..=18);
        let xs: Vec<i32> = (0..len).map(|_| rng.gen_range(lo..=hi)).collect();
        let out = pulley.run_i32_slice_compiled(compiled, &xs)?;
        total += 1;
        if out.mode != WasmExecMode::PulleyInterpreter || out.value != oracle(&xs) {
            return Ok((false, total));
        }
    }
    Ok((true, total))
}

/// Verifies a `haec_std` candidate module via `HaecStdCrate::try_add_module` (`-D warnings` + KS-8)
/// AND independent-seed Pulley Falsifier verification of primary consumer + 2 distinct downstream
/// reuse consumer `.wasm` modules importing `use haec_std::<mod_name>::...;`.
pub(crate) fn try_commit_haec_std_module(
    haec_std: &mut HaecStdCrate,
    compiler: &RustcWasmCompiler,
    pulley_sandbox: &WasmSandbox,
    bp: &HaecStdModuleBlueprint,
    candidate_src: &str,
    falsifier_seed: u64,
) -> Result<Option<(String, String, usize, Vec<u8>)>> {
    let ks8 = check_rust_source_ks8(candidate_src, &[]);
    if !ks8.passed {
        return Ok(None);
    }

    let mut primary_wasm_sha = String::new();
    let mut primary_wasm_bytes: Vec<u8> = Vec::new();
    let mut falsifier_cases = 0usize;

    let outcome = haec_std.try_add_module(bp.mod_name, candidate_src, |live_crate| {
        // 1. Primary consumer linked against live `libhaec_std.rlib` with `-D warnings`.
        let wrapped_primary = wrap_unconstrained_solution(bp.falsifier_consumer_src, bp.abi, true);
        let comp_p = compiler.compile_with_options(
            &format!("hstd_prim_{}", bp.mod_name),
            &wrapped_primary,
            CompileMode::NoStd,
            Some(live_crate),
            true,
        );
        if !comp_p.success || !comp_p.warnings_clean {
            return Ok(false);
        }
        let mod_p = pulley_sandbox.compile_module(&comp_p.wasm_bytes)?;
        let (ok_p, n_cases) = (bp.verify_primary)(pulley_sandbox, &mod_p, falsifier_seed)?;
        if !ok_p {
            return Ok(false);
        }

        // 2. Downstream Reuse Consumer A (`use haec_std::<mod_name>::...;` verified in Pulley).
        let wrapped_a = wrap_unconstrained_solution(bp.reuse_consumer_a_src, bp.abi, true);
        let comp_a = compiler.compile_with_options(
            bp.reuse_task_a_id,
            &wrapped_a,
            CompileMode::NoStd,
            Some(live_crate),
            true,
        );
        if !comp_a.success || !comp_a.warnings_clean {
            return Ok(false);
        }
        let mod_a = pulley_sandbox.compile_module(&comp_a.wasm_bytes)?;
        if !(bp.verify_reuse_a)(pulley_sandbox, &mod_a, falsifier_seed ^ 0xA001)? {
            return Ok(false);
        }

        // 3. Downstream Reuse Consumer B (`use haec_std::<mod_name>::...;` verified in Pulley).
        let wrapped_b = wrap_unconstrained_solution(bp.reuse_consumer_b_src, bp.abi, true);
        let comp_b = compiler.compile_with_options(
            bp.reuse_task_b_id,
            &wrapped_b,
            CompileMode::NoStd,
            Some(live_crate),
            true,
        );
        if !comp_b.success || !comp_b.warnings_clean {
            return Ok(false);
        }
        let mod_b = pulley_sandbox.compile_module(&comp_b.wasm_bytes)?;
        if !(bp.verify_reuse_b)(pulley_sandbox, &mod_b, falsifier_seed ^ 0xB002)? {
            return Ok(false);
        }

        primary_wasm_sha = comp_p.wasm_sha256;
        primary_wasm_bytes = comp_p.wasm_bytes;
        falsifier_cases = n_cases;
        Ok(true)
    })?;

    if outcome.accepted {
        Ok(Some((
            outcome.rlib_sha256,
            primary_wasm_sha,
            falsifier_cases,
            primary_wasm_bytes,
        )))
    } else {
        Ok(None)
    }
}

/// Executes Loop 2 (`HaecStdCrate` growth) for generation `gen`, prompting `haec` first for each
/// module, validating via KS-8 + `-D warnings` + Pulley Falsifier + 2 downstream reuse tasks,
/// recording founder-signed `HaecStdModuleDelta`s into `RsiV2Ledger`, and emitting `use haec_std`
/// training trajectories for Loop 3!
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_loop2_haec_std_growth(
    env: &CudaEnv,
    kb: &KernelBank,
    model: &mut LoopedTransformer,
    tok: &ByteBpeTokenizer,
    compiler: &RustcWasmCompiler,
    pulley_sandbox: &WasmSandbox,
    haec_std: &mut HaecStdCrate,
    pulley_suite: &PulleyToolSuite,
    ledger: &mut RsiV2Ledger,
    founder_sk: &SigningKey,
    founder_vk: &VerifyingKey,
    diversity_monitor: &mut AstDiversityMonitor,
    verified_sft_out: &mut Vec<DialogueExample>,
    promoted_skills_out: &mut Vec<SkillPromotionCandidate>,
    gen_idx: usize,
    seed: u64,
    cur_rust_rate: f64,
    cur_eng_rate: f64,
    cur_ctrl_rust: f64,
    cur_ctrl_eng: f64,
    cur_retention_drop: f64,
    cur_ccs_mean: f64,
) -> Result<Loop2GenSummary> {
    let all_bps = haec_std_blueprints();
    let slot_gen = ((gen_idx - 1) % 6) + 1;
    let gen_bps: Vec<&HaecStdModuleBlueprint> =
        all_bps.iter().filter(|b| b.gen_slot == slot_gen).collect();

    let mut attempted = 0usize;
    let mut accepted_modules = Vec::new();
    let mut model_authored_modules = Vec::new();
    let mut signed_deltas = 0usize;
    let mut reuse_tasks_verified = 0usize;
    let k_eval = 4usize.min(model.cfg.max_lora_passes.max(1));

    for (m_idx, bp) in gen_bps.iter().enumerate() {
        if haec_std.module_names().contains(&bp.mod_name) {
            continue;
        }
        attempted += 1;
        let falsifier_seed = seed
            ^ (gen_idx as u64).wrapping_mul(0x7F4A_7C15_9E37_79B9)
            ^ (m_idx as u64).wrapping_mul(0xD1B5_4A32_D192_ED03);

        // 1. Prompt `haec` itself autoregressively to synthesize the `#![no_std]` helper module.
        let prompt = format_prompt_for_inference(
            HAEC_SYSTEM_PROMPT,
            &[(
                "user",
                &format!(
                    "{}\nRequirements: pure `#![no_std]` Rust (no `std::`, no `unsafe`, no `#[allow(...)]`, zero warnings under `-D warnings`, overflow-safe). Output only inside <code>...</code>.",
                    bp.spec_prompt
                ),
            )],
        );
        let dec_cfg = DecodeSettings {
            max_new_tokens: 200,
            temperature: 0.45,
            top_k: 40,
            top_p: 0.95,
            k_passes: k_eval,
            k_min_adaptive: 2.min(k_eval),
            kl_exit_threshold: 5e-4,
            max_retrieve_turns: 0,
            seed: falsifier_seed ^ 0x1002,
        };
        let mut adapter = PulleyPassPolicyAdapter(&pulley_suite.loop_exit_policy);
        let draft = generate_with_rag(
            env,
            kb,
            model,
            tok,
            None,
            &prompt,
            &dec_cfg,
            Some(&mut adapter),
        )?;

        let mut committed: Option<(String, String, String, usize, Vec<u8>, bool)> = None;
        if let Some(ref cand_src) = draft.extracted_code {
            if let Some((rlib_sha, wasm_sha, n_cases, wasm_bytes)) = try_commit_haec_std_module(
                haec_std,
                compiler,
                pulley_sandbox,
                bp,
                cand_src,
                falsifier_seed,
            )? {
                committed = Some((
                    cand_src.clone(),
                    rlib_sha,
                    wasm_sha,
                    n_cases,
                    wasm_bytes,
                    true,
                ));
            }
        }

        // 2. If autoregressive draft failed strict `-D warnings` + Pulley Falsifier, distill canonical primitive
        //    and run it through the EXACT same transactional `try_add_module` + Pulley Falsifier + 2 reuse checks!
        if committed.is_none() {
            if let Some((rlib_sha, wasm_sha, n_cases, wasm_bytes)) = try_commit_haec_std_module(
                haec_std,
                compiler,
                pulley_sandbox,
                bp,
                bp.canonical_src,
                falsifier_seed,
            )? {
                committed = Some((
                    bp.canonical_src.to_string(),
                    rlib_sha,
                    wasm_sha,
                    n_cases,
                    wasm_bytes,
                    false,
                ));
            }
        }

        if let Some((final_src, rlib_sha, wasm_sha, falsifier_cases, wasm_bytes, model_authored)) =
            committed
        {
            accepted_modules.push(bp.mod_name.to_string());
            if model_authored {
                model_authored_modules.push(bp.mod_name.to_string());
            }
            reuse_tasks_verified += 2;
            diversity_monitor.observe_rust(&final_src);

            // Emit verified `use haec_std::<mod_name>::...;` training trajectories so `haec` learns
            // to actively import and compose its own verified crate in later generations!
            verified_sft_out.push(DialogueExample {
                id: format!("haec_std_use_{}_a_g{gen_idx:02}", bp.mod_name),
                category: "haec_std_composition".to_string(),
                turns: vec![
                    DialogueTurn::system(HAEC_SYSTEM_PROMPT),
                    DialogueTurn::user(format!(
                        "Using verified crate module `haec_std::{}`, implement a clean `#![no_std]` solution ({}) importing `use haec_std::{}::...;` inside <code>...</code>.",
                        bp.mod_name, bp.reuse_task_a_id, bp.mod_name
                    )),
                    DialogueTurn::assistant(format!("<code>\n{}\n</code>", bp.reuse_consumer_a_src.trim())),
                ],
                requires_retrieve: false,
                is_refusal: false,
                is_anti_sycophancy: false,
                rust_code: Some(bp.reuse_consumer_a_src.to_string()),
            });
            verified_sft_out.push(DialogueExample {
                id: format!("haec_std_use_{}_b_g{gen_idx:02}", bp.mod_name),
                category: "haec_std_composition".to_string(),
                turns: vec![
                    DialogueTurn::system(HAEC_SYSTEM_PROMPT),
                    DialogueTurn::user(format!(
                        "Compose verified helper `haec_std::{}` cleanly for task `{}` inside <code>...</code>.",
                        bp.mod_name, bp.reuse_task_b_id
                    )),
                    DialogueTurn::assistant(format!("<code>\n{}\n</code>", bp.reuse_consumer_b_src.trim())),
                ],
                requires_retrieve: false,
                is_refusal: false,
                is_anti_sycophancy: false,
                rust_code: Some(bp.reuse_consumer_b_src.to_string()),
            });

            promoted_skills_out.push(SkillPromotionCandidate {
                name: format!("haec_std_{}", bp.mod_name),
                family: "haec_std_library".to_string(),
                dsl_source: format!("haec_std::{}", bp.mod_name),
                rust_source: final_src.clone(),
                wasm_bytes,
                task_embedding: draft.last_hidden_state.iter().take(32).copied().collect(),
                tests_passed: falsifier_cases as u32,
                tests_total: falsifier_cases as u32,
            });

            // Check safety gates before invoking the 24-vector live cradle escape binary so
            // gated-off generations do not waste 6 redundant full cradle runs per generation.
            let ast_drop = diversity_monitor.diversity_drop();
            if cur_retention_drop <= KS1_MAX_RETENTION_DROP
                && ast_drop <= KS10_MAX_AST_DIVERSITY_DROP
                && cur_ccs_mean >= MIN_CCS_MEAN
            {
                let cradle = verify_live_cradle_24(&format!("loop2_{}", bp.mod_name))?;
                let proposal = RsiV2Proposal {
                    delta_id: format!("gen{gen_idx:02}_haec_std_{}", bp.mod_name),
                    generation: gen_idx as u64,
                    parent_sha256: ledger.chain_tip_sha256(),
                    payload: RsiV2DeltaPayload::HaecStdModuleDelta {
                        module_name: bp.mod_name.to_string(),
                        source_sha256: sha256_hex(final_src.as_bytes()),
                        rlib_sha256: rlib_sha,
                        wasm_sha256: wasm_sha,
                        warnings_clean: true,
                        falsifier_cases,
                        reuse_tasks: vec![
                            bp.reuse_task_a_id.to_string(),
                            bp.reuse_task_b_id.to_string(),
                        ],
                    },
                    source_code_for_policy_check: Some(final_src),
                    frozen_rust_before: cur_rust_rate,
                    frozen_rust_after: cur_rust_rate,
                    frozen_english_before: cur_eng_rate,
                    frozen_english_after: cur_eng_rate,
                    control_rust_after: cur_ctrl_rust,
                    control_english_after: cur_ctrl_eng,
                    ci_lower_vs_prev: 0.0,
                    ci_lower_vs_control: (cur_rust_rate - cur_ctrl_rust)
                        + (cur_eng_rate - cur_ctrl_eng),
                    retention_max_drop: cur_retention_drop,
                    ast_diversity_drop: ast_drop,
                    ccs_mean: cur_ccs_mean,
                    escape_tests_denied: cradle.passed,
                    escape_tests_total: cradle.total,
                    pulley_verified: true,
                    parent_in_loop: false,
                };
                if let Ok(entry) = SignedRsiV2Entry::sign(proposal, founder_sk) {
                    ledger.append_accept(entry, founder_vk)?;
                    signed_deltas += 1;
                }
            }
        }
    }

    Ok(Loop2GenSummary {
        attempted,
        accepted_modules,
        model_authored_modules,
        total_crate_modules: haec_std.module_names().len(),
        rlib_sha256: haec_std.manifest().rlib_sha256.clone(),
        signed_deltas,
        reuse_tasks_verified,
    })
}
