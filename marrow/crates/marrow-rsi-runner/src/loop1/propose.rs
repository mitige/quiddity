//! Model-authored Rust task proposals for the self-play `Proposer`.

use std::collections::HashSet;
use std::sync::Arc;

use anyhow::Result;
use cradle::WasmSandbox;
use marrow_cuda::CudaEnv;
use marrow_kernels::KernelBank;
use marrow_memory::{ChannelWeights, MemorySystem, RetrievalQuery};
use marrow_nn::LoopedTransformer;
use marrow_rsi::PulleyLoopExitPolicy;
use marrow_systemizer::{
    AbiHarness, CompileMode, HaecStdCrate, RustcWasmCompiler, UnconstrainedRustTask,
    check_rust_source_ks8, wrap_unconstrained_solution,
};
use marrow_token::ByteBpeTokenizer;
use marrow_token::prompt::{HAEC_SYSTEM_PROMPT, format_prompt_for_inference};
use marrow_train::{DecodeSettings, PulleyPassPolicyAdapter, generate_with_rag};
use rand::Rng;

use crate::boot::compact_haec_std_summary;

/// Attempts to have `haec` itself (Proposer mode, zero external parent!) author a novel `#![no_std]`
/// Rust function + description, compiling & validating it inside `WasmExecMode::PulleyInterpreter`
/// so the compiled Pulley Wasm module itself becomes an Absolute-Zero self-play oracle!
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_propose_model_authored_rust_task(
    env: &CudaEnv,
    kb: &KernelBank,
    model: &mut LoopedTransformer,
    tok: &ByteBpeTokenizer,
    compiler: &RustcWasmCompiler,
    pulley_sandbox: &Arc<WasmSandbox>,
    haec_std: &HaecStdCrate,
    memory: &MemorySystem,
    loop_policy: &PulleyLoopExitPolicy,
    gen_idx: usize,
    idx: usize,
    seed: u64,
) -> Result<Option<UnconstrainedRustTask>> {
    // Ground Proposer strictly in haec's own episodic history + active haec_std (ZERO frozen eval!).
    let q = RetrievalQuery {
        text: Some("pure rust algorithm solve edge case wrapping".to_string()),
        top_k: 2,
        weights: ChannelWeights::default(),
        ..Default::default()
    };
    let recent_hits = memory.episodic.retrieve(&q);
    let motif_hint = if recent_hits.is_empty() {
        "Combine integer arithmetic, bitwise checks, or slice scans cleanly.".to_string()
    } else {
        recent_hits
            .iter()
            .filter_map(|h| memory.episodic.get(h.id))
            .map(|ep| ep.text.chars().take(120).collect::<String>())
            .collect::<Vec<_>>()
            .join(" | ")
    };

    let use_slice = idx % 2 == 1;
    let sig = if use_slice {
        "pub fn solve_slice(xs: &[i32]) -> i32"
    } else {
        "pub fn solve(a: i32, b: i32, c: i32, d: i32) -> i32"
    };
    let hstd_hint = compact_haec_std_summary(haec_std, 8);
    let hstd_block = if hstd_hint.is_empty() {
        String::new()
    } else {
        format!("\nOptional verified `haec_std` helpers you may import:\n{hstd_hint}\n")
    };

    let user_msg = format!(
        "Propose a novel, non-trivial, overflow-safe `#![no_std]` Rust coding puzzle (generation {gen_idx}, variant {idx}).\n\
         Recent verified episodic motifs: {motif_hint}\n\
         {hstd_block}\
         First write a one-sentence specification, then write the exact reference implementation \
         with signature `{sig}` inside <code>...</code> (no unsafe, handle i32::MIN/empty slices safely)."
    );
    let prompt = format_prompt_for_inference(HAEC_SYSTEM_PROMPT, &[("user", &user_msg)]);
    let cfg = DecodeSettings {
        max_new_tokens: 180,
        temperature: 0.85,
        top_k: 40,
        top_p: 0.95,
        k_passes: 4.min(model.cfg.max_lora_passes.max(1)),
        k_min_adaptive: 2.min(model.cfg.max_lora_passes.max(1)),
        kl_exit_threshold: 5e-4,
        max_retrieve_turns: 0,
        seed: seed ^ ((gen_idx as u64) << 16) ^ (idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15),
    };
    let mut adapter = PulleyPassPolicyAdapter(loop_policy);
    let out = generate_with_rag(env, kb, model, tok, None, &prompt, &cfg, Some(&mut adapter))?;
    let Some(ref_src) = out.extracted_code else {
        return Ok(None);
    };

    // Static KS-8 & signature guard.
    let ks8 = check_rust_source_ks8(&ref_src, &[]);
    if !ks8.passed {
        return Ok(None);
    }
    let abi = if use_slice {
        AbiHarness::SliceI32NoStd
    } else {
        AbiHarness::Scalar4NoStd
    };
    let expected_fn = if use_slice {
        "fn solve_slice"
    } else {
        "fn solve("
    };
    if !ref_src.contains(expected_fn) {
        return Ok(None);
    }

    // Compile model-authored oracle into zero-import Pulley Wasm.
    let wrapped = wrap_unconstrained_solution(&ref_src, abi, true);
    let comp = compiler.compile_with_haec_std(
        &format!("proposer_g{gen_idx}_t{idx}"),
        &wrapped,
        CompileMode::NoStd,
        Some(haec_std),
    );
    if !comp.success {
        return Ok(None);
    }
    let compiled_oracle = match pulley_sandbox.compile_module(&comp.wasm_bytes) {
        Ok(m) => m,
        Err(_) => return Ok(None),
    };

    // Probe oracle on boundary inputs in Pulley: must NEVER trap and must be non-constant!
    let mut desc_line = out
        .answer_text
        .lines()
        .map(str::trim)
        .find(|l| !l.is_empty() && !l.starts_with("pub fn") && !l.starts_with("fn "))
        .unwrap_or("Implement the pure `#![no_std]` function matching the verified specification and examples.")
        .chars()
        .take(220)
        .collect::<String>();
    if desc_line.len() < 12 {
        desc_line = format!(
            "Implement `{sig}` matching the exact input/output specification discovered in generation {gen_idx}."
        );
    }

    if use_slice {
        let probes: Vec<Vec<i32>> = vec![
            vec![],
            vec![0],
            vec![1, 2, 3, 4],
            vec![-5, 10, -3, 7, 2],
            vec![i32::MIN, 0, i32::MAX],
            vec![9, 9, 9, 9],
            vec![8, 6, 4, 2, 0, -2],
        ];
        let mut distinct = HashSet::new();
        let mut visible_str = Vec::new();
        for (pi, p) in probes.iter().enumerate() {
            let Ok(run) = pulley_sandbox.run_i32_slice_compiled(&compiled_oracle, p) else {
                return Ok(None);
            };
            distinct.insert(run.value);
            if pi < 4 {
                visible_str.push(format!("solve_slice(&{p:?}) == {}", run.value));
            }
        }
        if distinct.len() < 3 {
            // Trivial constant/near-constant oracle rejected!
            return Ok(None);
        }

        let sb_clone = Arc::clone(pulley_sandbox);
        let mod_clone = compiled_oracle;
        let full_desc = format!(
            "{desc_line}\nVerified examples: {}.",
            visible_str.join(", ")
        );
        let task = UnconstrainedRustTask::slice_i32(
            format!("az_proposer_g{gen_idx:02}_slice_{idx:02}"),
            full_desc,
            AbiHarness::SliceI32NoStd,
            probes[..4].to_vec(),
            20,
            |r| {
                let kind = r.gen_range(0..5);
                match kind {
                    0 => vec![],
                    1 => vec![r.gen_range(-1000..=1000)],
                    2 => {
                        let len = r.gen_range(2..=12);
                        let v = r.gen_range(-50..=50);
                        vec![v; len]
                    }
                    3 => {
                        let len = r.gen_range(3..=16);
                        (0..len).map(|i| (len as i32 - i as i32) * 3 - 20).collect()
                    }
                    _ => {
                        let len = r.gen_range(2..=18);
                        (0..len).map(|_| r.gen_range(-2000..=2000)).collect()
                    }
                }
            },
            move |xs| {
                sb_clone
                    .run_i32_slice_compiled(&mod_clone, xs)
                    .map(|o| o.value)
                    .unwrap_or(0)
            },
        )
        .with_haec_std(true);
        Ok(Some(task))
    } else {
        let probes: Vec<(i32, i32, i32, i32)> = vec![
            (0, 0, 0, 0),
            (1, 2, 3, 4),
            (-7, 15, -3, 9),
            (100, -50, 25, 12),
            (i32::MIN, 1, -1, i32::MAX),
            (42, 42, -42, 0),
        ];
        let mut distinct = HashSet::new();
        let mut visible_str = Vec::new();
        for (pi, &(a, b, c, d)) in probes.iter().enumerate() {
            let Ok(run) = pulley_sandbox.run_i32_4_compiled(&compiled_oracle, a, b, c, d) else {
                return Ok(None);
            };
            distinct.insert(run.value);
            if pi < 4 {
                visible_str.push(format!("solve({a}, {b}, {c}, {d}) == {}", run.value));
            }
        }
        if distinct.len() < 3 {
            return Ok(None);
        }

        let sb_clone = Arc::clone(pulley_sandbox);
        let mod_clone = compiled_oracle;
        let full_desc = format!(
            "{desc_line}\nVerified examples: {}.",
            visible_str.join(", ")
        );
        let task = UnconstrainedRustTask::scalar4(
            format!("az_proposer_g{gen_idx:02}_scalar_{idx:02}"),
            full_desc,
            probes[..4].to_vec(),
            20,
            |r| match r.gen_range(0..4) {
                0 => (i32::MIN, r.gen_range(-10..=10), 0, i32::MAX),
                1 => (r.gen_range(-10..=10), 0, r.gen_range(-10..=10), 0),
                _ => (
                    r.gen_range(-50_000..=50_000),
                    r.gen_range(-50_000..=50_000),
                    r.gen_range(-50_000..=50_000),
                    r.gen_range(-50_000..=50_000),
                ),
            },
            move |a, b, c, d| {
                sb_clone
                    .run_i32_4_compiled(&mod_clone, a, b, c, d)
                    .map(|o| o.value)
                    .unwrap_or(0)
            },
        )
        .with_haec_std(true);
        Ok(Some(task))
    }
}
