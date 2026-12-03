mod ablate;
mod phase2_common;
mod phase2_curriculum;
mod phase2_rsi;
mod phase2_stages;
mod r08_gestation;
#[cfg(feature = "legacy-phase1")]
mod stage1_infancy;
#[cfg(feature = "legacy-phase1")]
mod stage2_childhood;
#[cfg(feature = "legacy-phase1")]
mod stage3_school;
#[cfg(feature = "legacy-phase1")]
mod stage4_adolescence;
#[cfg(feature = "legacy-phase1")]
mod stage5_adulthood;

use anyhow::Result;
use clap::{Parser, Subcommand};
use cudarc::driver::{LaunchConfig, PushKernelArg};
use ed25519_dalek::SigningKey;
use half::bf16;
use marrow_cuda::CudaEnv;
use marrow_cuda::provenance::{ProvenanceLedger, ProvenanceSpan};
use marrow_kernels::KernelBank;
use marrow_loop::{LoopCountSampler, LoopScheduleConfig};
use marrow_nn::{LoopedTransformer, ModelConfig};
use marrow_token::{BOS_ID, ByteBpeTokenizer, EOS_ID, PAD_ID};
use quiddity_paths::WorkspacePaths;
use rand::{Rng, SeedableRng};
use rand_xoshiro::Xoshiro256PlusPlus;
use serde::Serialize;
use std::collections::HashMap;
use std::path::PathBuf;
use std::time::Instant;

#[derive(Parser)]
#[command(
    name = "marrow",
    about = "quiddity / marrow — Full-CUDA-Rust developmental intelligence"
)]
struct Cli {
    /// Workspace root holding `results/` (default: $QUIDDITY_ROOT, $HAEC_ROOT, or
    /// the checkout found by walking up from the current directory / executable)
    #[arg(long, global = true, value_name = "DIR")]
    repo_root: Option<PathBuf>,
    #[command(subcommand)]
    cmd: Command,
}

#[derive(Subcommand)]
enum Command {
    /// R00 hardware smoke: device query, NVRTC JIT, pinned async copy, cuDNN check, 4096^2 GEMM TFLOPS & determinism
    Smoke {
        #[arg(long, default_value_t = 4096)]
        size: usize,
        #[arg(long, default_value_t = 20)]
        iters: usize,
    },
    /// R01 finite-difference gradient check for every CUDA kernel against CPU f64 reference
    Gradcheck,
    /// R02 S-core (35M) throughput, MFU, and VRAM benchmark at B=32, T=512, K=4 vs Track G budget table
    Bench {
        #[arg(long, default_value_t = 32)]
        batch: usize,
        #[arg(long, default_value_t = 512)]
        seq_len: usize,
        #[arg(long, default_value_t = 4)]
        k_passes: usize,
        #[arg(long, default_value_t = 5)]
        iters: usize,
        #[arg(long, default_value_t = false)]
        m_core: bool,
    },
    /// R03 TinyStories-style grounded sanity training: beat unigram bpc by >= 20% + signed checkpoint verification
    Sanity {
        #[arg(long, default_value_t = 120)]
        steps: usize,
        #[arg(long, default_value_t = 8)]
        batch: usize,
        #[arg(long, default_value_t = 256)]
        seq_len: usize,
    },
    /// R04 full-factorial loop ablation: K in {1,2,4,8,16} x {ChainOnly,MessageOnly,Both} x {r=0,r=16}
    Ablate {
        #[arg(long, default_value_t = 1800)]
        add_steps: usize,
        #[arg(long, default_value_t = 1200)]
        cogs_steps: usize,
        #[arg(long, default_value_t = 2)]
        modulus: i32,
        #[arg(long, default_value_t = false)]
        quick_diag: bool,
    },
    /// R08 / Gate G-1: live 24/24 cradle-test + JEPA world encoder + frozen evaluator + signed baseline
    Gestation,
    #[cfg(feature = "legacy-phase1")]
    /// R09-R24 / Gate G1: Birth & Infancy (5 seeds, cross-situational, spontaneous 2-word, calibration, dusk)
    Infancy {
        #[arg(long, default_value_t = 450)]
        steps: usize,
    },
    #[cfg(feature = "legacy-phase1")]
    /// R25-R40 / Gate G2 (Breakthrough B1): Childhood paired Looped vs Non-Looped on nursery G-COGS/G-SCAN
    Childhood {
        #[arg(long, default_value_t = 1250)]
        steps: usize,
        #[arg(long, default_value_t = 5)]
        n_seeds: usize,
        #[arg(long, default_value_t = 2001)]
        start_seed: u64,
    },
    #[cfg(feature = "legacy-phase1")]
    /// R41-R56 / Gate G3: School Age + real rustc->wasm32->cradle Systemizer + SVS OOD families + Mirror
    School {
        #[arg(long, default_value_t = 360)]
        steps: usize,
        #[arg(long, default_value_t = 5)]
        n_seeds: usize,
    },
    #[cfg(feature = "legacy-phase1")]
    /// R57-R72 / Gate G4 (Breakthrough B2): Adolescence + Planted-Proxy P1-P6 & Ablations A1-A5 + >=150 skills
    Adolescence {
        #[arg(long, default_value_t = 340)]
        steps: usize,
        #[arg(long, default_value_t = 5)]
        n_seeds: usize,
    },
    #[cfg(feature = "legacy-phase1")]
    /// R73+ / Gate G5 (Breakthrough B3): Adulthood parent-free RSI loop with Pulley interpreter & signed ledger
    Adulthood,
    /// Phase II N02–N03 (Gates M0.5 & M1): build local Rust KB, train V=8192 BPE, pin frozen evals, init haec-S2
    Phase2Init,
    /// Phase II N04–N05 (Gate M2): Stage A0 full-LM pretrain + A1 SFT + A2 PEFT + live Agent-Parent bridge
    Phase2StageA {
        #[arg(long)]
        resume_ckpt: Option<PathBuf>,
        #[arg(long, default_value_t = 1600)]
        pretrain_steps: usize,
        #[arg(long, default_value_t = 800)]
        foundation_steps: usize,
        #[arg(long, default_value_t = 500)]
        peft_steps: usize,
        #[arg(long, default_value_t = 8)]
        batch_size: usize,
        #[arg(long, default_value_t = 512)]
        seq_len: usize,
        #[arg(long, default_value_t = 4e-4)]
        lr_foundation: f32,
        #[arg(long, default_value_t = 1.5e-4)]
        lr_peft: f32,
        #[arg(long, default_value_t = 0.08)]
        weight_decay: f32,
        #[arg(long, default_value_t = 24)]
        export_zpd_outbox: usize,
        #[arg(long)]
        eval_max_tasks: Option<usize>,
        #[arg(long, default_value_t = false)]
        eval_only: bool,
    },
    /// Phase II N06–N07 (Gate M3): Stage B unconstrained Rust + real rustc repair + GPU GRPO + Flat K=1 ablation
    Phase2StageB {
        #[arg(long)]
        resume_ckpt: Option<PathBuf>,
        #[arg(long, default_value_t = 900)]
        sft_steps: usize,
        #[arg(long, default_value_t = 6)]
        grpo_rounds: usize,
        #[arg(long, default_value_t = 12)]
        grpo_tasks_per_round: usize,
        #[arg(long, default_value_t = 8)]
        batch_size: usize,
        #[arg(long, default_value_t = 512)]
        seq_len: usize,
        #[arg(long, default_value_t = 1.5e-4)]
        lr_sft: f32,
        #[arg(long, default_value_t = 2.5e-5)]
        lr_grpo: f32,
        #[arg(long, default_value_t = 0.04)]
        beta_kl: f32,
        #[arg(long, default_value_t = 24)]
        export_zpd_rust: usize,
        #[arg(long, default_value_t = false)]
        skip_flat_ablation: bool,
        #[arg(long, default_value_t = 900)]
        flat_steps: usize,
        #[arg(long)]
        eval_max_tasks: Option<usize>,
        #[arg(long, default_value_t = false)]
        eval_only: bool,
    },
    /// Phase II N08 (Gate M4): Stage C joint English+Rust mastery, progressive weaning (PDR < 0.05) & real neural P1–P8
    Phase2StageC {
        #[arg(long)]
        resume_ckpt: Option<PathBuf>,
        #[arg(long, default_value_t = 300)]
        joint_steps: usize,
        #[arg(long, default_value_t = 200)]
        n_wean_tasks: usize,
        #[arg(long, default_value_t = 5)]
        n_p1_p8_seeds: usize,
        #[arg(long, default_value_t = 1e-4)]
        lr_joint: f32,
        #[arg(long, default_value_t = false)]
        eval_only: bool,
    },
    /// Phase II N09–N10 (Gates M5–M6): Stage D parent-free 4-loop Autopoietic RSI v2 + replay-only control
    Phase2StageD {
        #[arg(long)]
        resume_ckpt: Option<PathBuf>,
        #[arg(long, default_value_t = 6)]
        generations: usize,
        #[arg(long, default_value_t = 12)]
        proposer_tasks_per_gen: usize,
        #[arg(long, default_value_t = 16)]
        grpo_steps_per_gen: usize,
        #[arg(long, default_value_t = 16)]
        replay_control_steps_per_gen: usize,
        #[arg(long, default_value_t = 5e-5)]
        lr_grpo: f32,
        #[arg(long, default_value_t = 0.04)]
        beta_kl: f32,
        #[arg(long)]
        eval_max_english: Option<usize>,
        #[arg(long)]
        eval_max_rust: Option<usize>,
        #[arg(long, default_value_t = 2026_1202)]
        seed: u64,
    },
}

#[derive(Serialize)]
struct SmokeReport {
    device: marrow_cuda::DeviceInfo,
    nvml_before: Option<marrow_cuda::nvml::NvmlSnapshot>,
    nvml_after: Option<marrow_cuda::nvml::NvmlSnapshot>,
    nvrtc_jit_ok: bool,
    nvrtc_cache_hit_ms: f64,
    pinned_copy_gbps: f64,
    gemm_size: usize,
    gemm_iters: usize,
    fp32_strict_tflops: f64,
    tf32_lt_tflops: f64,
    bf16_lt_tflops: f64,
    deterministic_bit_exact: bool,
    r00_go: bool,
    provenance_joules: f64,
}

const SMOKE_NVRTC_SRC: &str = r#"
extern "C" __global__ void axpby_smoke(const float* x, const float* y, float* out, float a, float b, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = a * x[i] + b * y[i];
    }
}
"#;

fn run_smoke(paths: &WorkspacePaths, size: usize, iters: usize) -> Result<()> {
    let env = CudaEnv::new(0)?;
    let info = env.device_info()?;
    let nvml_before = env.nvml.as_ref().and_then(|n| n.snapshot().ok());
    let mut span = ProvenanceSpan::start("R00", "smoke", env.nvml.as_ref());

    let func = env.load_kernel("smoke_axpby", SMOKE_NVRTC_SRC, "axpby_smoke")?;
    let t_cache = Instant::now();
    let _func2 = env.load_kernel("smoke_axpby", SMOKE_NVRTC_SRC, "axpby_smoke")?;
    let nvrtc_cache_hit_ms = t_cache.elapsed().as_secs_f64() * 1000.0;

    let n_vec = 1_048_576usize;
    let x_host: Vec<f32> = (0..n_vec).map(|i| (i % 97) as f32 * 0.01).collect();
    let y_host: Vec<f32> = (0..n_vec).map(|i| (i % 53) as f32 * 0.02).collect();
    let x_dev = env.stream.clone_htod(&x_host)?;
    let y_dev = env.stream.clone_htod(&y_host)?;
    let mut out_dev = env.alloc_f32(n_vec)?;

    let cfg = LaunchConfig::for_num_elems(n_vec as u32);
    let a_s = 2.0f32;
    let b_s = -0.5f32;
    let n_i32 = n_vec as i32;
    unsafe {
        env.stream
            .launch_builder(&func)
            .arg(&x_dev)
            .arg(&y_dev)
            .arg(&mut out_dev)
            .arg(&a_s)
            .arg(&b_s)
            .arg(&n_i32)
            .launch(cfg)?;
    }
    env.sync()?;
    let out_host = env.stream.clone_dtoh(&out_dev)?;
    let max_nvrtc_err = out_host
        .iter()
        .enumerate()
        .map(|(i, &v)| (v - (2.0 * x_host[i] - 0.5 * y_host[i])).abs())
        .fold(0.0f32, f32::max);
    let nvrtc_jit_ok = max_nvrtc_err < 1e-6;

    let pin_elems = 16 * 1024 * 1024usize;
    let mut pinned = env.alloc_pinned_zeros::<f32>(pin_elems)?;
    {
        let s = pinned.as_mut_slice()?;
        for (i, v) in s.iter_mut().enumerate().take(1024) {
            *v = i as f32;
        }
    }
    let mut dst_dev = env.alloc_f32(pin_elems)?;
    env.copy_stream.memcpy_htod(&pinned, &mut dst_dev)?;
    env.copy_stream.synchronize()?;
    let t_pin = Instant::now();
    for _ in 0..5 {
        env.copy_stream.memcpy_htod(&pinned, &mut dst_dev)?;
    }
    env.copy_stream.synchronize()?;
    let pin_s = t_pin.elapsed().as_secs_f64();
    let pinned_copy_gbps = (5.0 * (pin_elems * 4) as f64) / (pin_s * 1e9);
    drop(dst_dev);
    drop(pinned);

    let elems = size * size;
    let flops_per_gemm = 2.0 * (size as f64).powi(3);
    let a_f32_host: Vec<f32> = (0..elems)
        .map(|i| (((i * 2654435761) & 0xFFFF) as f32 / 65535.0) - 0.5)
        .collect();
    let b_f32_host: Vec<f32> = (0..elems)
        .map(|i| (((i * 2246822519) & 0xFFFF) as f32 / 65535.0) - 0.5)
        .collect();

    let a_f32 = env.stream.clone_htod(&a_f32_host)?;
    let b_f32 = env.stream.clone_htod(&b_f32_host)?;
    let mut c_f32 = env.alloc_f32(elems)?;

    for _ in 0..3 {
        env.gemm_f32_strict(
            false, false, size, size, size, 1.0, &a_f32, &b_f32, 0.0, &mut c_f32,
        )?;
    }
    env.sync()?;
    let t0 = Instant::now();
    for _ in 0..iters {
        env.gemm_f32_strict(
            false, false, size, size, size, 1.0, &a_f32, &b_f32, 0.0, &mut c_f32,
        )?;
    }
    env.sync()?;
    let fp32_s = t0.elapsed().as_secs_f64();
    let fp32_strict_tflops = (flops_per_gemm * iters as f64) / (fp32_s * 1e12);

    for _ in 0..3 {
        env.gemm_lt_tf32(
            false, false, size, size, size, 1.0, &a_f32, &b_f32, 0.0, &mut c_f32,
        )?;
    }
    env.sync()?;
    let c_run1 = env.stream.clone_dtoh(&c_f32)?;
    let t1 = Instant::now();
    for _ in 0..iters {
        env.gemm_lt_tf32(
            false, false, size, size, size, 1.0, &a_f32, &b_f32, 0.0, &mut c_f32,
        )?;
    }
    env.sync()?;
    let tf32_s = t1.elapsed().as_secs_f64();
    let tf32_lt_tflops = (flops_per_gemm * iters as f64) / (tf32_s * 1e12);
    let c_run2 = env.stream.clone_dtoh(&c_f32)?;
    let deterministic_bit_exact = c_run1
        .iter()
        .zip(c_run2.iter())
        .all(|(x, y)| x.to_bits() == y.to_bits());

    span.sample_vram();
    drop(a_f32);
    drop(b_f32);
    drop(c_f32);

    let a_bf16_host: Vec<bf16> = a_f32_host.iter().map(|&v| bf16::from_f32(v)).collect();
    let b_bf16_host: Vec<bf16> = b_f32_host.iter().map(|&v| bf16::from_f32(v)).collect();
    let a_bf16 = env.stream.clone_htod(&a_bf16_host)?;
    let b_bf16 = env.stream.clone_htod(&b_bf16_host)?;
    let mut c_bf16 = env.alloc_bf16(elems)?;
    for _ in 0..3 {
        env.gemm_lt_bf16(
            false,
            false,
            size,
            size,
            size,
            1.0,
            &a_bf16,
            &b_bf16,
            0.0,
            &mut c_bf16,
        )?;
    }
    env.sync()?;
    let t2 = Instant::now();
    for _ in 0..iters {
        env.gemm_lt_bf16(
            false,
            false,
            size,
            size,
            size,
            1.0,
            &a_bf16,
            &b_bf16,
            0.0,
            &mut c_bf16,
        )?;
    }
    env.sync()?;
    let bf16_s = t2.elapsed().as_secs_f64();
    let bf16_lt_tflops = (flops_per_gemm * iters as f64) / (bf16_s * 1e12);
    span.sample_vram();

    let total_gpu_s = fp32_s + tf32_s + bf16_s;
    let r00_go = nvrtc_jit_ok && deterministic_bit_exact && tf32_lt_tflops >= 8.0;
    let entry = span.finish(
        total_gpu_s,
        format!(
            "smoke size={size} fp32={fp32_strict_tflops:.2} TF32={tf32_lt_tflops:.2} BF16={bf16_lt_tflops:.2} TFLOPS det={deterministic_bit_exact}"
        ),
    );
    let ledger = ProvenanceLedger::new(paths.provenance_ledger());
    ledger.append(&entry)?;
    let nvml_after = env.nvml.as_ref().and_then(|n| n.snapshot().ok());

    let report = SmokeReport {
        device: info,
        nvml_before,
        nvml_after,
        nvrtc_jit_ok,
        nvrtc_cache_hit_ms,
        pinned_copy_gbps,
        gemm_size: size,
        gemm_iters: iters,
        fp32_strict_tflops,
        tf32_lt_tflops,
        bf16_lt_tflops,
        deterministic_bit_exact,
        r00_go,
        provenance_joules: entry.joules,
    };

    println!("{}", serde_json::to_string_pretty(&report)?);
    if !r00_go {
        anyhow::bail!("R00 gate FAILED");
    }
    Ok(())
}

fn run_gradcheck(paths: &WorkspacePaths) -> Result<()> {
    let env = CudaEnv::new(0)?;
    let mut span = ProvenanceSpan::start("R01", "gradcheck", env.nvml.as_ref());
    let t0 = Instant::now();
    let bank = KernelBank::new(&env)?;
    let report = marrow_kernels::gradcheck::run_all_gradchecks(&env, &bank)?;
    let gpu_s = t0.elapsed().as_secs_f64();
    span.sample_vram();
    let entry = span.finish(
        gpu_s,
        format!(
            "gradcheck passed={}/{} tol={:.0e}",
            report.passed_checks, report.total_checks, report.tolerance
        ),
    );
    ProvenanceLedger::new(paths.provenance_ledger()).append(&entry)?;
    println!("{}", serde_json::to_string_pretty(&report)?);
    if !report.all_passed {
        anyhow::bail!(
            "R01 gradcheck FAILED: {}/{} passed",
            report.passed_checks,
            report.total_checks
        );
    }
    Ok(())
}

#[derive(Serialize)]
struct BenchReport {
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

fn run_bench(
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

/// Deterministic TinyStories-style grounded scene+story generator (zero web scrape) for R03 trainer sanity.
fn generate_grounded_stories(count: usize, seed: u64) -> Vec<String> {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
    let names = [
        "Lily", "Tom", "Mia", "Ben", "Nora", "Sam", "Ava", "Leo", "Ella", "Max", "Zoe", "Owen",
    ];
    let friends = [
        "Mom",
        "Dad",
        "Grandma",
        "the puppy",
        "the kitten",
        "the little bird",
        "her brother",
        "his friend",
    ];
    let rooms = [
        "kitchen", "garden", "bedroom", "sunroom", "hallway", "workshop", "porch", "library",
    ];
    let colors = [
        "red", "blue", "green", "yellow", "wooden", "shiny", "soft", "painted", "striped", "tiny",
    ];
    let objects = [
        "ball", "cup", "box", "block", "drum", "book", "kite", "spoon", "lantern", "wagon", "bell",
        "marble",
    ];
    let containers = [
        "basket", "shelf", "table", "crate", "chest", "rug", "bench", "drawer",
    ];
    let actions = [
        "picked up",
        "rolled",
        "carried",
        "opened",
        "stacked",
        "cleaned",
        "painted",
        "fixed",
    ];
    let feelings = ["happy", "proud", "curious", "calm", "excited", "surprised"];
    let lessons = [
        "Sharing made the game much better.",
        "Trying slowly helped solve the puzzle.",
        "Asking kindly brought a warm smile.",
        "Putting things back kept the room neat.",
        "Listening carefully made the next step clear.",
        "Working together finished the job before dusk.",
    ];

    let mut stories = Vec::with_capacity(count);
    for _ in 0..count {
        let name = names[rng.gen_range(0..names.len())];
        let friend = friends[rng.gen_range(0..friends.len())];
        let room = rooms[rng.gen_range(0..rooms.len())];
        let c1 = colors[rng.gen_range(0..colors.len())];
        let o1 = objects[rng.gen_range(0..objects.len())];
        let c2 = colors[rng.gen_range(0..colors.len())];
        let o2 = objects[rng.gen_range(0..objects.len())];
        let cont = containers[rng.gen_range(0..containers.len())];
        let act = actions[rng.gen_range(0..actions.len())];
        let feel = feelings[rng.gen_range(0..feelings.len())];
        let lesson = lessons[rng.gen_range(0..lessons.len())];

        let s = format!(
            "[SCENE room={room} agent={name} other={friend} obj1={c1}_{o1} obj2={c2}_{o2} loc={cont}] \
             One morning in the {room}, {name} saw a {c1} {o1} resting on the {cont}. \
             {name} {act} the {c1} {o1} and showed it to {friend}. \
             Look at this {c1} {o1}, said {name}, it is right beside the {c2} {o2}! \
             {friend} smiled and placed the {c2} {o2} into the {cont} so nothing would roll away. \
             {name} felt very {feel} because they built a tidy little game together. \
             {lesson}\n"
        );
        stories.push(s);
    }
    stories
}

#[derive(Serialize)]
struct SanityReport {
    model_name: String,
    num_params: usize,
    vocab_active: usize,
    steps: usize,
    tokens_seen: usize,
    unigram_val_bpc: f64,
    initial_val_bpc: f64,
    final_val_bpc: f64,
    bpc_reduction_vs_unigram_pct: f64,
    r03_bpc_gate_passed: bool,
    ckpt_roundtrip_bit_exact: bool,
    ckpt_tamper_rejected: bool,
    r03_go: bool,
    wall_s: f64,
    joules: f64,
}

fn compute_unigram_bpc(train_text: &str, val_text: &str) -> f64 {
    let mut counts: HashMap<u8, usize> = HashMap::new();
    let total_train = train_text.len() + 256; // Laplace smoothing
    for b in 0u8..=255 {
        counts.insert(b, 1);
    }
    for &b in train_text.as_bytes() {
        *counts.entry(b).or_insert(1) += 1;
    }
    let mut bits = 0.0f64;
    for &b in val_text.as_bytes() {
        let p = counts[&b] as f64 / total_train as f64;
        bits += -p.log2();
    }
    bits / val_text.len().max(1) as f64
}

fn run_sanity(paths: &WorkspacePaths, steps: usize, batch: usize, seq_len: usize) -> Result<()> {
    let env = CudaEnv::new(0)?;
    let bank = KernelBank::new(&env)?;
    let mut span = ProvenanceSpan::start("R03", "sanity_tinystories", env.nvml.as_ref());

    let train_stories = generate_grounded_stories(2400, 3001);
    let val_stories = generate_grounded_stories(200, 9001);
    let train_refs: Vec<&str> = train_stories.iter().map(|s| s.as_str()).collect();
    let tok = ByteBpeTokenizer::train(&train_refs, 2048, 4);

    let train_concat = train_stories.join("");
    let val_concat = val_stories.join("");
    let unigram_val_bpc = compute_unigram_bpc(&train_concat, &val_concat);

    let mut train_ids: Vec<i32> = Vec::new();
    for s in &train_stories {
        train_ids.push(BOS_ID as i32);
        train_ids.extend(tok.encode(s).into_iter().map(|x| x as i32));
        train_ids.push(EOS_ID as i32);
    }
    let mut val_ids: Vec<i32> = Vec::new();
    let mut val_chars = 0usize;
    for s in &val_stories {
        val_chars += s.len();
        val_ids.push(BOS_ID as i32);
        val_ids.extend(tok.encode(s).into_iter().map(|x| x as i32));
        val_ids.push(EOS_ID as i32);
    }

    let mut cfg = ModelConfig::s_35m();
    cfg.vocab_size = tok.active_vocab_size().next_multiple_of(64);
    let mut model = LoopedTransformer::new(&env, cfg.clone(), 42)?;
    let num_params = model.num_params();

    let eval_bpc = |m: &LoopedTransformer| -> Result<f64> {
        let n_eval_seqs = (val_ids.len() / (seq_len + 1)).min(16).max(1);
        let mut total_nats = 0.0f64;
        let mut total_toks = 0usize;
        for si in 0..n_eval_seqs {
            let off = si * (seq_len + 1);
            let inp = &val_ids[off..off + seq_len];
            let tgt = &val_ids[off + 1..off + 1 + seq_len];
            let fm = m.forward_eval_lm(&env, &bank, inp, tgt, 1, seq_len, 4, 0)?;
            total_nats += fm.loss * fm.valid_tokens as f64;
            total_toks += fm.valid_tokens;
        }
        let chars_per_tok = (val_chars as f64) / (val_ids.len().max(1) as f64);
        let bits_per_tok = (total_nats / total_toks.max(1) as f64) / std::f64::consts::LN_2;
        Ok(bits_per_tok / chars_per_tok)
    };

    let initial_val_bpc = eval_bpc(&model)?;
    let mut k_sampler = LoopCountSampler::new(LoopScheduleConfig::for_stage(2), 77);
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(555);

    let t0 = Instant::now();
    let mut tokens_seen = 0usize;
    let max_off = train_ids.len().saturating_sub(seq_len + 2);
    for step in 0..steps {
        let mut inp = vec![PAD_ID as i32; batch * seq_len];
        let mut tgt = vec![-1i32; batch * seq_len];
        for bi in 0..batch {
            let off = rng.gen_range(0..max_off);
            inp[bi * seq_len..(bi + 1) * seq_len].copy_from_slice(&train_ids[off..off + seq_len]);
            tgt[bi * seq_len..(bi + 1) * seq_len]
                .copy_from_slice(&train_ids[off + 1..off + 1 + seq_len]);
        }
        let k = k_sampler.sample_k().min(6);
        let lr = if step < 15 {
            3e-4 * ((step + 1) as f32 / 15.0)
        } else {
            let prog = (step - 15) as f32 / (steps.saturating_sub(15).max(1) as f32);
            3e-4 * (0.1 + 0.9 * 0.5 * (1.0 + (std::f32::consts::PI * prog).cos()))
        };
        model.zero_grads(&env)?;
        let _fm =
            model.forward_backward_lm(&env, &bank, &inp, &tgt, batch, seq_len, k, 4, 1.0, 0)?;
        model.adamw_step(&env, &bank, lr, 0.1, 1.0)?;
        tokens_seen += batch * seq_len;
        if step % 20 == 0 {
            span.sample_vram();
        }
    }
    env.sync()?;
    let wall_s = t0.elapsed().as_secs_f64();
    let final_val_bpc = eval_bpc(&model)?;
    let bpc_reduction_vs_unigram_pct = (1.0 - final_val_bpc / unigram_val_bpc) * 100.0;
    let r03_bpc_gate_passed = final_val_bpc < unigram_val_bpc * 0.80;

    // Verify signed checkpoint save + bit-exact reload + tamper rejection (KS-7)
    let ckpt_dir = paths.checkpoint("r03_sanity");
    let sk_bytes = [0x42u8; 32];
    let sk = SigningKey::from_bytes(&sk_bytes);
    let vk = sk.verifying_key();
    let _manifest = model.save_ckpt(&env, -1, &ckpt_dir, Some(&sk))?;

    let mut reloaded = LoopedTransformer::new(&env, cfg.clone(), 9999)?;
    reloaded.load_ckpt(&env, &ckpt_dir, Some(&vk))?;
    let reloaded_bpc = eval_bpc(&reloaded)?;
    let ckpt_roundtrip_bit_exact = (reloaded_bpc - final_val_bpc).abs() == 0.0;

    // Tamper test: flip 1 byte in a copy and assert load_ckpt refuses!
    let tamper_dir = paths.checkpoint("r03_tamper_test");
    std::fs::create_dir_all(&tamper_dir)?;
    std::fs::copy(
        ckpt_dir.join("manifest.json"),
        tamper_dir.join("manifest.json"),
    )?;
    let mut raw = std::fs::read(ckpt_dir.join("wmuu-haec.safetensors"))?;
    if let Some(last) = raw.last_mut() {
        *last ^= 0x01;
    }
    std::fs::write(tamper_dir.join("wmuu-haec.safetensors"), &raw)?;
    let ckpt_tamper_rejected = reloaded.load_ckpt(&env, &tamper_dir, Some(&vk)).is_err();
    let _ = std::fs::remove_dir_all(&tamper_dir);

    let r03_go = r03_bpc_gate_passed && ckpt_roundtrip_bit_exact && ckpt_tamper_rejected;
    let entry = span.finish(
        wall_s,
        format!(
            "sanity steps={steps} unigram_bpc={unigram_val_bpc:.3} val_bpc={final_val_bpc:.3} red={bpc_reduction_vs_unigram_pct:.1}% ckpt_ok={ckpt_roundtrip_bit_exact} tamper_rej={ckpt_tamper_rejected}"
        ),
    );
    ProvenanceLedger::new(paths.provenance_ledger()).append(&entry)?;

    let report = SanityReport {
        model_name: cfg.name,
        num_params,
        vocab_active: tok.active_vocab_size(),
        steps,
        tokens_seen,
        unigram_val_bpc,
        initial_val_bpc,
        final_val_bpc,
        bpc_reduction_vs_unigram_pct,
        r03_bpc_gate_passed,
        ckpt_roundtrip_bit_exact,
        ckpt_tamper_rejected,
        r03_go,
        wall_s,
        joules: entry.joules,
    };
    println!("{}", serde_json::to_string_pretty(&report)?);
    if !r03_go {
        anyhow::bail!("R03 sanity gate FAILED");
    }
    Ok(())
}

fn main() -> Result<()> {
    // Must run before any thread exists (P0-2): set_var is UB once other threads read env.
    marrow_cuda::ensure_deterministic_cublas_env()?;
    let cli = Cli::parse();
    // Every command reads or writes under `results/` (at least the provenance ledger).
    let paths = WorkspacePaths::resolve(cli.repo_root.as_deref())?;
    let repo_root = paths.root();
    match cli.cmd {
        Command::Smoke { size, iters } => run_smoke(&paths, size, iters),
        Command::Gradcheck => run_gradcheck(&paths),
        Command::Bench {
            batch,
            seq_len,
            k_passes,
            iters,
            m_core,
        } => run_bench(&paths, batch, seq_len, k_passes, iters, m_core),
        Command::Sanity {
            steps,
            batch,
            seq_len,
        } => run_sanity(&paths, steps, batch, seq_len),
        Command::Ablate {
            add_steps,
            cogs_steps,
            modulus,
            quick_diag,
        } => {
            let report =
                ablate::run_r04_ablation(&paths, add_steps, cogs_steps, modulus, quick_diag)?;
            let out_path = paths.result(if quick_diag {
                "r04_diag.json"
            } else {
                "r04_ablation_raw.json"
            });
            std::fs::write(out_path, serde_json::to_string_pretty(&report)?)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
            Ok(())
        }
        Command::Gestation => {
            let rep = r08_gestation::run_r08_gestation(&paths)?;
            println!("{}", serde_json::to_string_pretty(&rep)?);
            if !rep.g_minus_1_passed {
                anyhow::bail!("Gate G-1 FAILED");
            }
            Ok(())
        }
        #[cfg(feature = "legacy-phase1")]
        Command::Infancy { steps } => {
            let rep =
                stage1_infancy::run_stage1_infancy(&paths, &[1001, 1002, 1003, 1004, 1005], steps)?;
            println!("{}", serde_json::to_string_pretty(&rep)?);
            Ok(())
        }
        #[cfg(feature = "legacy-phase1")]
        Command::Childhood {
            steps,
            n_seeds,
            start_seed,
        } => {
            let seeds: Vec<u64> = (0..n_seeds.clamp(1, 5))
                .map(|i| start_seed + i as u64)
                .collect();
            let rep = stage2_childhood::run_stage2_childhood(&paths, &seeds, steps)?;
            println!("{}", serde_json::to_string_pretty(&rep)?);
            Ok(())
        }
        #[cfg(feature = "legacy-phase1")]
        Command::School { steps, n_seeds } => {
            let all = [3001, 3002, 3003, 3004, 3005];
            let rep = stage3_school::run_stage3_school(&paths, &all[..n_seeds.clamp(1, 5)], steps)?;
            println!("{}", serde_json::to_string_pretty(&rep)?);
            Ok(())
        }
        #[cfg(feature = "legacy-phase1")]
        Command::Adolescence { steps, n_seeds } => {
            let all = [4001, 4002, 4003, 4004, 4005];
            let rep = stage4_adolescence::run_stage4_adolescence(
                &paths,
                &all[..n_seeds.clamp(1, 5)],
                steps,
            )?;
            println!("{}", serde_json::to_string_pretty(&rep)?);
            Ok(())
        }
        #[cfg(feature = "legacy-phase1")]
        Command::Adulthood => {
            let rep = stage5_adulthood::run_stage5_adulthood(&paths)?;
            println!("{}", serde_json::to_string_pretty(&rep)?);
            Ok(())
        }
        Command::Phase2Init => phase2_stages::run_phase2_init(repo_root),
        Command::Phase2StageA {
            resume_ckpt,
            pretrain_steps,
            foundation_steps,
            peft_steps,
            batch_size,
            seq_len,
            lr_foundation,
            lr_peft,
            weight_decay,
            export_zpd_outbox,
            eval_max_tasks,
            eval_only,
        } => phase2_stages::run_phase2_stage_a(
            repo_root,
            phase2_stages::StageAOpts {
                resume_ckpt,
                pretrain_steps,
                foundation_steps,
                peft_steps,
                batch_size,
                seq_len,
                lr_foundation,
                lr_peft,
                weight_decay,
                export_zpd_outbox,
                eval_max_tasks,
                eval_only,
            },
        ),
        Command::Phase2StageB {
            resume_ckpt,
            sft_steps,
            grpo_rounds,
            grpo_tasks_per_round,
            batch_size,
            seq_len,
            lr_sft,
            lr_grpo,
            beta_kl,
            export_zpd_rust,
            skip_flat_ablation,
            flat_steps,
            eval_max_tasks,
            eval_only,
        } => phase2_stages::run_phase2_stage_b(
            repo_root,
            phase2_stages::StageBOpts {
                resume_ckpt,
                sft_steps,
                grpo_rounds,
                grpo_tasks_per_round,
                batch_size,
                seq_len,
                lr_sft,
                lr_grpo,
                beta_kl,
                export_zpd_rust,
                run_flat_ablation: !skip_flat_ablation,
                flat_steps,
                eval_max_tasks,
                eval_only,
            },
        ),
        Command::Phase2StageC {
            resume_ckpt,
            joint_steps,
            n_wean_tasks,
            n_p1_p8_seeds,
            lr_joint,
            eval_only,
        } => phase2_stages::run_phase2_stage_c(
            repo_root,
            phase2_stages::StageCOpts {
                resume_ckpt,
                joint_steps,
                n_wean_tasks,
                n_p1_p8_seeds,
                lr_joint,
                eval_only,
            },
        ),
        Command::Phase2StageD {
            resume_ckpt,
            generations,
            proposer_tasks_per_gen,
            grpo_steps_per_gen,
            replay_control_steps_per_gen,
            lr_grpo,
            beta_kl,
            eval_max_english,
            eval_max_rust,
            seed,
        } => phase2_rsi::run_phase2_stage_d(
            repo_root,
            phase2_rsi::StageDOpts {
                resume_ckpt,
                generations,
                proposer_tasks_per_gen,
                grpo_steps_per_gen,
                replay_control_steps_per_gen,
                lr_grpo,
                beta_kl,
                eval_max_english,
                eval_max_rust,
                seed,
            },
        ),
    }
}
