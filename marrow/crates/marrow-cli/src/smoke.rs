//! R00 `smoke` (NVRTC kernel round-trip and determinism) and R01 `gradcheck`.

use std::time::Instant;

use anyhow::Result;
use cudarc::driver::{LaunchConfig, PushKernelArg};
use half::bf16;
use marrow_cuda::CudaEnv;
use marrow_cuda::provenance::{ProvenanceLedger, ProvenanceSpan};
use marrow_kernels::KernelBank;
use quiddity_paths::WorkspacePaths;
use serde::Serialize;

#[derive(Serialize)]
pub(crate) struct SmokeReport {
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

pub(crate) const SMOKE_NVRTC_SRC: &str = r#"
extern "C" __global__ void axpby_smoke(const float* x, const float* y, float* out, float a, float b, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = a * x[i] + b * y[i];
    }
}
"#;

pub(crate) fn run_smoke(paths: &WorkspacePaths, size: usize, iters: usize) -> Result<()> {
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

pub(crate) fn run_gradcheck(paths: &WorkspacePaths) -> Result<()> {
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
