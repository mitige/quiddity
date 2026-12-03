//! R02 `bench`: looped-transformer training-step throughput, MFU, VRAM and energy.

use std::time::Instant;

use anyhow::Result;
use marrow_cuda::CudaEnv;
use marrow_cuda::provenance::{ProvenanceLedger, ProvenanceSpan};
use marrow_kernels::KernelBank;
use marrow_nn::{LoopedTransformer, ModelConfig};
use quiddity_paths::WorkspacePaths;
use rand::{Rng, SeedableRng};
use rand_xoshiro::Xoshiro256PlusPlus;
use serde::Serialize;

#[derive(Serialize)]
pub(crate) struct BenchReport {
    model_name: String,
    num_params: usize,
    d_model: usize,
    unique_layers: String,
    effective_layers: usize,
    batch: usize,
    seq_len: usize,
    k_passes: usize,
    iters: usize,
    step_ms_avg: f64,
    tok_per_s: f64,
    flops_per_token: f64,
    effective_tflops: f64,
    mfu_vs_tf32_peak_pct: f64,
    mfu_vs_bf16_peak_pct: f64,
    vram_baseline_mib: f64,
    vram_peak_mib: f64,
    vram_delta_mib: f64,
    vram_under_hard_cap: bool,
    track_g_mfu_b_tok_s: f64,
    ratio_to_track_g_mfu_b: f64,
    joules: f64,
    first_loss: f64,
    last_loss: f64,
}

pub(crate) fn run_bench(
    paths: &WorkspacePaths,
    batch: usize,
    seq_len: usize,
    k_passes: usize,
    iters: usize,
    m_core: bool,
) -> Result<()> {
    let env = CudaEnv::new(0)?;
    let bank = KernelBank::new(&env)?;
    let vram_baseline_mib = env
        .nvml
        .as_ref()
        .and_then(|n| n.snapshot().ok())
        .map(|s| s.used_vram_mib)
        .unwrap_or(0.0);
    let mut span = ProvenanceSpan::start("R02", "bench_core", env.nvml.as_ref());

    let cfg = if m_core {
        ModelConfig::m_80m()
    } else {
        ModelConfig::s_35m()
    };
    let mut model = LoopedTransformer::new(&env, cfg.clone(), 42)?;
    let num_params = model.num_params();
    span.sample_vram();

    let n = batch * seq_len;
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(1234);
    let tokens: Vec<i32> = (0..n)
        .map(|_| rng.gen_range(16..(cfg.vocab_size as i32)))
        .collect();
    let targets: Vec<i32> = (0..n).map(|i| tokens[(i + 1) % n]).collect();

    // Micro-profile 1 layer's GEMMs vs FlashAttention vs Elementwise at (batch, seq_len)
    {
        let d = cfg.d_model;
        let kv_d = cfg.kv_dim();
        let d_ff = cfg.d_ff;
        let hq = cfg.n_heads;
        let hkv = cfg.n_kv_heads;
        let dh = cfg.head_dim();
        let q = env.alloc_f32(n * d)?;
        let k = env.alloc_f32(n * kv_d)?;
        let v = env.alloc_f32(n * kv_d)?;
        let mut o = env.alloc_f32(n * d)?;
        let lse = env.alloc_f32(batch * hq * seq_len)?;
        let d_scr = env.alloc_f32(batch * hq * seq_len)?;
        let mut dq = env.alloc_f32(n * d)?;
        let mut dk = env.alloc_f32(n * kv_d)?;
        let mut dv = env.alloc_f32(n * kv_d)?;
        let w_up = env.alloc_f32(d * d_ff)?;
        let mut ff_buf = env.alloc_f32(n * d_ff)?;
        let attn_scale = 1.0f32 / (dh as f32).sqrt();
        // Warmup
        bank.tc_attn_fwd(
            &env, &q, &k, &v, &mut o, None, batch, seq_len, hq, hkv, dh, attn_scale, true, 0, false,
        )?;
        bank.tc_attn_bwd(
            &env, &q, &k, &v, &q, &mut dq, &mut dk, &mut dv, batch, seq_len, hq, hkv, dh,
            attn_scale, true, false,
        )?;
        env.gemm_f32_tf32(false, false, n, d_ff, d, 1.0, &q, &w_up, 0.0, &mut ff_buf)?;
        env.sync()?;

        let ta = Instant::now();
        for _ in 0..10 {
            bank.tc_attn_fwd(
                &env, &q, &k, &v, &mut o, None, batch, seq_len, hq, hkv, dh, attn_scale, true, 0,
                false,
            )?;
        }
        env.sync()?;
        let attn_fwd_ms = ta.elapsed().as_secs_f64() * 100.0;

        let tb = Instant::now();
        for _ in 0..10 {
            bank.tc_attn_bwd(
                &env, &q, &k, &v, &q, &mut dq, &mut dk, &mut dv, batch, seq_len, hq, hkv, dh,
                attn_scale, true, false,
            )?;
        }
        env.sync()?;
        let attn_bwd_ms = tb.elapsed().as_secs_f64() * 100.0;

        let tg = Instant::now();
        for _ in 0..10 {
            env.gemm_f32_tf32(false, false, n, d_ff, d, 1.0, &q, &w_up, 0.0, &mut ff_buf)?;
        }
        env.sync()?;
        let one_ffn_gemm_ms = tg.elapsed().as_secs_f64() * 100.0;
        let _ = (&lse, &d_scr);
        eprintln!(
            "[R02 profile B={batch} T={seq_len}] 1-layer tc_attn_fwd={attn_fwd_ms:.2}ms tc_attn_bwd={attn_bwd_ms:.2}ms 1-ffn-gemm={one_ffn_gemm_ms:.2}ms"
        );
    }

    // Warmup 1 step
    model.zero_grads(&env)?;
    let first = model.forward_backward_lm(
        &env, &bank, &tokens, &targets, batch, seq_len, k_passes, k_passes, 1.0, 0,
    )?;
    model.adamw_step(&env, &bank, 3e-4, 0.1, 1.0)?;
    env.sync()?;
    span.sample_vram();
    let vram_under_hard_cap = env.check_vram_cap().is_ok();

    let mut last_loss = first.loss;
    let t0 = Instant::now();
    for _ in 0..iters {
        model.zero_grads(&env)?;
        let m = model.forward_backward_lm(
            &env, &bank, &tokens, &targets, batch, seq_len, k_passes, k_passes, 1.0, 0,
        )?;
        model.adamw_step(&env, &bank, 3e-4, 0.1, 1.0)?;
        last_loss = m.loss;
        span.sample_vram();
    }
    env.sync()?;
    let elapsed_s = t0.elapsed().as_secs_f64();

    let total_tokens = (batch * seq_len * iters) as f64;
    let tok_per_s = total_tokens / elapsed_s;
    let step_ms_avg = (elapsed_s * 1000.0) / (iters as f64);
    let flops_per_token = model.flops_per_token(seq_len, k_passes);
    let effective_tflops = (flops_per_token * tok_per_s) / 1e12;
    let mfu_vs_tf32_peak_pct = (effective_tflops / 12.74) * 100.0;
    let mfu_vs_bf16_peak_pct = (effective_tflops / 25.5) * 100.0;

    let entry = span.finish(
        elapsed_s,
        format!(
            "bench {} N={} B={} T={} K={} tok/s={:.1} eff_TFLOPS={:.2} MFU_TF32={:.1}%",
            cfg.name,
            num_params,
            batch,
            seq_len,
            k_passes,
            tok_per_s,
            effective_tflops,
            mfu_vs_tf32_peak_pct
        ),
    );
    ProvenanceLedger::new(paths.provenance_ledger()).append(&entry)?;

    let track_g_mfu_b = if m_core { 4800.0 } else { 10500.0 };
    let report = BenchReport {
        model_name: cfg.name,
        num_params,
        d_model: cfg.d_model,
        unique_layers: format!("{}+{}+{}", cfg.n_prelude, cfg.n_loop, cfg.n_coda),
        effective_layers: cfg.n_prelude + cfg.n_loop * k_passes + cfg.n_coda,
        batch,
        seq_len,
        k_passes,
        iters,
        step_ms_avg,
        tok_per_s,
        flops_per_token,
        effective_tflops,
        mfu_vs_tf32_peak_pct,
        mfu_vs_bf16_peak_pct,
        vram_baseline_mib,
        vram_peak_mib: entry.peak_vram_mib,
        vram_delta_mib: (entry.peak_vram_mib - vram_baseline_mib).max(0.0),
        vram_under_hard_cap,
        track_g_mfu_b_tok_s: track_g_mfu_b,
        ratio_to_track_g_mfu_b: tok_per_s / track_g_mfu_b,
        joules: entry.joules,
        first_loss: first.loss,
        last_loss,
    };
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}
