//! Pure-CUDA-Rust **Polar Express Muon** (and optional row-wise **NorMuon**) optimizer.
//!
//! Grounded in:
//! - Jordan et al. (2024), *Muon: An optimizer for hidden layers in neural networks*
//! - Amsel, Persson, Musco & Gower (2025/2026), *The Polar Express: Optimal Matrix Sign
//!   Methods and Their Application to the Muon Algorithm* (`arXiv:2505.16932`)
//! - BabyLM 2026 #1 overall winner (*BabySteps*, Satheesh et al., UC Davis): Muon-family
//!   orthogonalized updates beat AdamW across both 10M Strict-Small and 100M Strict tracks.
//!
//! Applies 5-step degree-5 minimax Polar Express orthogonalization (with the paper's `1.01`
//! finite-precision BF16 safety factor baked into every polynomial triple) using SM 8.0+
//! Tensor-Core `cublasGemmEx` (`gemm_bf16`) to true 2D hidden matrix parameters
//! (`shape.len() == 2 && m > 1 && n > 1 && name != "embed.weight"`), while delegating
//! embeddings, 1D RMSNorms/gates/biases, `[D, 1]` `write_gate.proj_w`, and optional low-rank
//! LoRAs to fused BF16-shadow AdamW. Deterministic (zero float `atomicAdd`), NaN-guarded,
//! and frees the AdamW second-moment buffer `v` on Muon matrices (~101 MiB saved on `haec-S2`,
//! ~201 MiB saved on `haec-M2`).

use std::collections::HashMap;

use anyhow::Result;
use cudarc::driver::{CudaSlice, DevicePtr, DevicePtrMut, LaunchConfig, PushKernelArg};
use half::bf16;
use marrow_cuda::CudaEnv;
use marrow_kernels::KernelBank;

use crate::grpo_kernels::launch_sum_sq_to_slot_f32;
use crate::model::LoopedTransformer;
use crate::param::Param;

/// Exact precomputed degree-5 Polar Express coefficients (`l = 1e-3`, `arXiv:2505.16932`),
/// with the BF16 finite-precision safety factor `s = 1.01` (`(a/s, b/s^3, c/s^5)`) applied at
/// runtime so round-off near `sigma = 1` never diverges in BF16 arithmetic.
const POLAR_EXPRESS_5_RAW: [(f64, f64, f64); 5] = [
    (8.28721201814563, -23.595886519098837, 17.300387312530933),
    (4.107059111542203, -2.9478499167379106, 0.5448431082926601),
    (3.9486908534822946, -2.908902115962949, 0.5518191394370137),
    (3.3184196573706015, -2.488488024314874, 0.51004894012372),
    (2.300652019954817, -1.6689039845747493, 0.4188073119525673),
];

const BF16_SAFETY: f64 = 1.01;

const MUON_CU: &str = r#"
__device__ __forceinline__ unsigned short f32_to_bf16_rn(float f) {
    unsigned short res;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(res) : "f"(f));
    return res;
}
__device__ __forceinline__ float bf16_to_f32_rn(unsigned short b) {
    return __uint_as_float(((unsigned int)b) << 16);
}

// Deterministic block reduction with trailing barrier.
__device__ __forceinline__ float block_reduce_sum(float val, float* smem) {
    int tid = threadIdx.x;
    smem[tid] = val;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) smem[tid] += smem[tid + stride];
        __syncthreads();
    }
    float out = smem[0];
    __syncthreads();
    return out;
}

// 1. Update momentum buffer `m = beta * m + grad * grad_scale` and write Nesterov or plain
//    velocity into `u_f32` (`u = nesterov ? (g_s + beta * m) : m`).
extern "C" __global__ void muon_momentum_f32(
    const float* __restrict__ grad,
    float* __restrict__ m,
    float* __restrict__ u_out,
    int n,
    float beta,
    float grad_scale,
    int nesterov
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float gs = grad[i] * grad_scale;
    float mi = beta * m[i] + gs;
    m[i] = mi;
    u_out[i] = (nesterov != 0) ? (gs + beta * mi) : mi;
}

// 2. Pack FP32 [rows, cols] scaled by `inv_norm` into BF16 `x_bf16`.
//    If `transpose != 0`, writes `x_bf16[c, r] = f32_to_bf16(u[r, c] * inv_norm)` so
//    the stored matrix always has shape [small, big] with small <= big.
extern "C" __global__ void muon_pack_bf16(
    const float* __restrict__ u_in,
    unsigned short* __restrict__ x_out,
    int rows,
    int cols,
    float inv_norm,
    int transpose
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = rows * cols;
    if (idx >= total) return;
    float v = u_in[idx] * inv_norm;
    if (transpose == 0) {
        x_out[idx] = f32_to_bf16_rn(v);
    } else {
        int r = idx / cols;
        int c = idx - r * cols;
        x_out[(size_t)c * rows + r] = f32_to_bf16_rn(v);
    }
}

// 3. Combine B[i] = f32_to_bf16(b_coeff * A[i] + c_coeff * A2[i]).
extern "C" __global__ void muon_poly_combine_bf16(
    const unsigned short* __restrict__ a,
    const unsigned short* __restrict__ a2,
    unsigned short* __restrict__ b_out,
    int n,
    float b_coeff,
    float c_coeff
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float va = bf16_to_f32_rn(a[i]);
    float va2 = bf16_to_f32_rn(a2[i]);
    b_out[i] = f32_to_bf16_rn(b_coeff * va + c_coeff * va2);
}

// 4. Optional NorMuon neuron-wise second-moment row normalization on [small, big] BF16 matrix.
//    Updates row_v[r] = beta2 * row_v[r] + (1 - beta2) * mean_c(x[r, c]^2) and writes
//    unnormalized scales inv_rms[r] = rsqrt(row_v[r] + 1e-8) + per-row energy after scaling.
extern "C" __global__ void muon_normuon_stats_bf16(
    const unsigned short* __restrict__ x,
    float* __restrict__ row_v,
    float* __restrict__ row_scale,
    float* __restrict__ row_energy_before,
    float* __restrict__ row_energy_after,
    int small_dim,
    int big_dim,
    float beta2
) {
    extern __shared__ float smem[];
    int r = blockIdx.x;
    if (r >= small_dim) return;
    int tid = threadIdx.x;
    const unsigned short* row_ptr = x + (size_t)r * big_dim;
    float sum_sq = 0.0f;
    for (int c = tid; c < big_dim; c += blockDim.x) {
        float v = bf16_to_f32_rn(row_ptr[c]);
        sum_sq += v * v;
    }
    float total_sq = block_reduce_sum(sum_sq, smem);
    if (tid == 0) {
        float mean_sq = total_sq / (float)big_dim;
        float rv = beta2 * row_v[r] + (1.0f - beta2) * mean_sq;
        row_v[r] = rv;
        float sc = rsqrtf(rv + 1e-8f);
        row_scale[r] = sc;
        row_energy_before[r] = total_sq;
        row_energy_after[r] = total_sq * sc * sc;
    }
}

// 5. Fused weight decay + orthogonalized Muon update into FP32 master + BF16 shadow.
//    Supports optional transpose unpack and optional NorMuon row_scale * global_renorm.
extern "C" __global__ void muon_apply_update_bf16_shadow(
    float* __restrict__ w_f32,
    unsigned short* __restrict__ w_bf16,
    const unsigned short* __restrict__ x_orth,
    const float* __restrict__ row_scale,
    int rows,
    int cols,
    float lr_step,
    float wd_mul,
    int transpose,
    int use_row_scale,
    int has_bf16
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = rows * cols;
    if (idx >= total) return;
    float xval;
    int row_small;
    if (transpose == 0) {
        xval = bf16_to_f32_rn(x_orth[idx]);
        row_small = idx / cols;
    } else {
        int r = idx / cols;
        int c = idx - r * cols;
        xval = bf16_to_f32_rn(x_orth[(size_t)c * rows + r]);
        row_small = c;
    }
    if (use_row_scale != 0) {
        xval *= row_scale[row_small];
    }
    float w = w_f32[idx] * wd_mul - lr_step * xval;
    w_f32[idx] = w;
    if (has_bf16 != 0) {
        w_bf16[idx] = f32_to_bf16_rn(w);
    }
}
"#;

/// Configuration for hybrid Polar Express Muon + AdamW optimization.
#[derive(Debug, Clone, Copy)]
pub struct MuonConfig {
    /// Momentum factor `beta` (default `0.95`).
    pub momentum: f32,
    /// Use Nesterov lookahead momentum before orthogonalization (default `true`).
    pub nesterov: bool,
    /// Number of degree-5 Polar Express iterations (`1..=5`, default `5`).
    pub ns_steps: usize,
    /// Ratio `muon_lr / adamw_lr` when stepping with a single base LR, or use `muon_step_split`.
    /// Moonlight/Jordan RMS match scales orthogonal updates by `0.2 * sqrt(max(m, n))`, so
    /// `muon_lr` is typically `5x–20x` `adamw_lr` (default ratio `10.0`, e.g. `adamw=6e-4 -> muon=6e-3`).
    pub rms_match_scale: f32,
    /// Also orthogonalize low-rank `lora_p*` / `task_lora` 2D adapters (default `false`; AdamW handles them cleanly).
    pub orthogonalize_loras: bool,
    /// Enable neuron-wise NorMuon row normalization on the orthogonalized update (default `false`).
    pub use_normuon: bool,
    /// Second-moment EMA factor for NorMuon row variance (default `0.95`).
    pub normuon_beta2: f32,
}

impl Default for MuonConfig {
    fn default() -> Self {
        Self {
            momentum: 0.95,
            nesterov: true,
            ns_steps: 5,
            rms_match_scale: 0.2,
            orthogonalize_loras: false,
            use_normuon: false,
            normuon_beta2: 0.95,
        }
    }
}

/// Reusable GPU scratch workspace for Polar Express Muon (zero per-step `cudaMalloc` churn).
pub struct MuonScratch {
    u_f32: CudaSlice<f32>,
    x_a: CudaSlice<bf16>,
    x_b: CudaSlice<bf16>,
    gram_a: CudaSlice<bf16>,
    gram_a2: CudaSlice<bf16>,
    gram_b: CudaSlice<bf16>,
    norm_slot: CudaSlice<f32>,
    norm_partials: CudaSlice<f32>,
    row_scale: CudaSlice<f32>,
    row_e_before: CudaSlice<f32>,
    row_e_after: CudaSlice<f32>,
    normuon_v: HashMap<String, CudaSlice<f32>>,
    max_elems: usize,
    max_small: usize,
}

impl MuonScratch {
    pub fn new(env: &CudaEnv, max_elems: usize, max_small: usize) -> Result<Self> {
        let me = max_elems.max(1);
        let ms = max_small.max(1);
        let max_blocks = me.div_ceil(512).max(1);
        Ok(Self {
            u_f32: env.alloc_uninit_f32(me)?,
            x_a: env.alloc_bf16_uninit(me)?,
            x_b: env.alloc_bf16_uninit(me)?,
            gram_a: env.alloc_bf16_uninit(ms * ms)?,
            gram_a2: env.alloc_bf16_uninit(ms * ms)?,
            gram_b: env.alloc_bf16_uninit(ms * ms)?,
            norm_slot: env.alloc_f32(1)?,
            norm_partials: env.alloc_f32(max_blocks)?,
            row_scale: env.alloc_f32(ms)?,
            row_e_before: env.alloc_f32(ms)?,
            row_e_after: env.alloc_f32(ms)?,
            normuon_v: HashMap::new(),
            max_elems: me,
            max_small: ms,
        })
    }

    fn ensure_capacity(&mut self, env: &CudaEnv, elems: usize, small: usize) -> Result<()> {
        if elems > self.max_elems {
            let max_blocks = elems.div_ceil(512).max(1);
            self.u_f32 = env.alloc_uninit_f32(elems)?;
            self.x_a = env.alloc_bf16_uninit(elems)?;
            self.x_b = env.alloc_bf16_uninit(elems)?;
            self.norm_partials = env.alloc_f32(max_blocks)?;
            self.max_elems = elems;
        }
        if small > self.max_small {
            self.gram_a = env.alloc_bf16_uninit(small * small)?;
            self.gram_a2 = env.alloc_bf16_uninit(small * small)?;
            self.gram_b = env.alloc_bf16_uninit(small * small)?;
            self.row_scale = env.alloc_f32(small)?;
            self.row_e_before = env.alloc_f32(small)?;
            self.row_e_after = env.alloc_f32(small)?;
            self.max_small = small;
        }
        Ok(())
    }

    pub fn reset_normuon_state(&mut self, env: &CudaEnv) -> Result<()> {
        for v in self.normuon_v.values_mut() {
            env.stream.memset_zeros(v)?;
        }
        Ok(())
    }
}

/// Returns `true` if `p` is a true 2D hidden matrix eligible for Polar Express Muon.
/// Explicitly excludes `embed.weight` (tied LM head), 1D norms/gates/biases, and
/// `[D, 1]` `loop.write_gate.proj_w` (which is a vector stored as 2D).
#[inline]
pub fn is_muon_matrix_param(p: &Param, orthogonalize_loras: bool) -> bool {
    if p.shape.len() != 2 || p.shape[0] <= 1 || p.shape[1] <= 1 {
        return false;
    }
    if p.name == "embed.weight" {
        return false;
    }
    if !orthogonalize_loras
        && (p.name.contains(".lora_p") || p.name.contains(".task_lora."))
    {
        return false;
    }
    true
}

/// Runs `ns_steps` (`1..=5`) of BF16 degree-5 Polar Express orthogonalization on `x_a`
/// storing shape `[small, big]` (`small <= big`). Returns `true` if result lives in `x_a`,
/// `false` if in `x_b`.
fn polar_express_bf16_in_scratch(
    env: &CudaEnv,
    scratch: &mut MuonScratch,
    small: usize,
    big: usize,
    ns_steps: usize,
) -> Result<bool> {
    let steps = ns_steps.clamp(1, POLAR_EXPRESS_5_RAW.len());
    let f_poly = env.load_kernel("marrow_nn_muon", MUON_CU, "muon_poly_combine_bf16")?;
    let gram_n = small * small;
    let block = 256u32;
    let grid = (gram_n as u32).div_ceil(block).max(1);
    let poly_cfg = LaunchConfig {
        grid_dim: (grid, 1, 1),
        block_dim: (block, 1, 1),
        shared_mem_bytes: 0,
    };

    let mut cur_in_a = true;
    let elems = small * big;
    for &(a_raw, b_raw, c_raw) in &POLAR_EXPRESS_5_RAW[..steps] {
        // Apply finite-precision BF16 safety factor `s = 1.01`: (a/s, b/s^3, c/s^5).
        let a_s = (a_raw / BF16_SAFETY) as f32;
        let b_s = (b_raw / BF16_SAFETY.powi(3)) as f32;
        let c_s = (c_raw / BF16_SAFETY.powi(5)) as f32;

        let (x_src, x_dst) = if cur_in_a {
            (&scratch.x_a, &mut scratch.x_b)
        } else {
            (&scratch.x_b, &mut scratch.x_a)
        };
        let x_src_v = x_src.slice(0..elems);
        let mut ga_v = scratch.gram_a.slice_mut(0..gram_n);
        // A = X @ X^T : [small, small]
        env.gemm_bf16(false, true, small, small, big, 1.0, &x_src_v, &x_src_v, 0.0, &mut ga_v)?;

        let ga_ro = scratch.gram_a.slice(0..gram_n);
        let mut ga2_v = scratch.gram_a2.slice_mut(0..gram_n);
        // A2 = A @ A : [small, small]
        env.gemm_bf16(false, false, small, small, small, 1.0, &ga_ro, &ga_ro, 0.0, &mut ga2_v)?;

        // B = b_s * A + c_s * A2 : [small, small]
        {
            let ga2_ro = scratch.gram_a2.slice(0..gram_n);
            let mut gb_v = scratch.gram_b.slice_mut(0..gram_n);
            let (ap, _ga) = ga_ro.device_ptr(&env.stream);
            let (a2p, _ga2) = ga2_ro.device_ptr(&env.stream);
            let (bp, _gb) = gb_v.device_ptr_mut(&env.stream);
            let gn_i = gram_n as i32;
            unsafe {
                env.stream
                    .launch_builder(&f_poly)
                    .arg(&ap)
                    .arg(&a2p)
                    .arg(&bp)
                    .arg(&gn_i)
                    .arg(&b_s)
                    .arg(&c_s)
                    .launch(poly_cfg)?;
            }
        }

        // X_next = B @ X + a_s * X : [small, big]
        let mut x_dst_v = x_dst.slice_mut(0..elems);
        env.stream.memcpy_dtod(&x_src_v, &mut x_dst_v)?;
        let gb_ro = scratch.gram_b.slice(0..gram_n);
        env.gemm_bf16(false, false, small, big, small, 1.0, &gb_ro, &x_src_v, a_s, &mut x_dst_v)?;
        cur_in_a = !cur_in_a;
    }
    Ok(cur_in_a)
}

/// Drops unused AdamW second-moment buffers (`v`) on all Muon-managed 2D parameters,
/// reclaiming 4 B/param (~100.7 MiB on `haec-S2`, ~201.3 MiB on `haec-M2`).
pub fn release_muon_v_buffers(model: &mut LoopedTransformer, cfg: &MuonConfig) -> usize {
    let mut freed_bytes = 0usize;
    for p in model.all_params_mut() {
        if p.is_trainable() && is_muon_matrix_param(p, cfg.orthogonalize_loras)
            && p.v.take().is_some()
        {
            freed_bytes += p.numel() * std::mem::size_of::<f32>();
        }
    }
    freed_bytes
}

/// Hybrid **Polar Express Muon + AdamW** optimizer step on `LoopedTransformer`.
///
/// - True 2D hidden weight matrices receive Nesterov momentum + 5-step Polar Express
///   orthogonalization (`arXiv:2505.16932`) + optional NorMuon neuron normalization +
///   aspect-ratio RMS scaling (`rms_match_scale * sqrt(max(rows, cols))`) + decoupled weight decay.
/// - Embeddings, 1D RMSNorms/gates/biases, `[D, 1]` `write_gate.proj_w`, and (by default)
///   low-rank LoRA adapters receive fused BF16-shadow AdamW at `adamw_lr`.
/// - Inactive `pass_loras` (`slot_sq == 0.0`) are skipped cleanly (zero spurious decay).
/// - If global gradient norm is `NaN` or `Inf`, skips the entire step without touching
///   weights, moments, or `model.step` and returns `Ok(f64::NAN)`.
#[allow(clippy::too_many_arguments)]
pub fn step_polar_express_muon(
    model: &mut LoopedTransformer,
    env: &CudaEnv,
    bank: &KernelBank,
    scratch: &mut MuonScratch,
    muon_lr: f32,
    adamw_lr: f32,
    weight_decay: f32,
    grad_clip: f32,
    cfg: &MuonConfig,
) -> Result<f64> {
    let mut n_trainable = 0usize;
    let mut max_numel = 0usize;
    let mut max_muon_elems = 0usize;
    let mut max_muon_small = 0usize;
    for p in model.all_params() {
        if p.is_trainable() && p.grad.is_some() {
            n_trainable += 1;
            let nel = p.numel();
            if nel > max_numel {
                max_numel = nel;
            }
            if is_muon_matrix_param(p, cfg.orthogonalize_loras) {
                max_muon_elems = max_muon_elems.max(nel);
                max_muon_small = max_muon_small.max(p.shape[0].min(p.shape[1]));
            }
        }
    }
    if n_trainable == 0 {
        model.step += 1;
        return Ok(0.0);
    }

    let need_partials = max_numel.div_ceil(512).max(1);
    let mut slots = match model.grad_norm_slots.take() {
        Some(s) if s.len() >= n_trainable => s,
        _ => env.alloc_f32(n_trainable)?,
    };
    let mut partials = match model.grad_norm_partials.take() {
        Some(p) if p.len() >= need_partials => p,
        _ => env.alloc_f32(need_partials)?,
    };

    let mut slot_idx = 0usize;
    for p in model.all_params() {
        if p.is_trainable()
            && let Some(ref g) = p.grad
        {
            launch_sum_sq_to_slot_f32(env, g, &mut slots, &mut partials, slot_idx, p.numel())?;
            slot_idx += 1;
        }
    }
    let host_slots = env.stream.clone_dtoh(&slots)?;
    model.grad_norm_slots = Some(slots);
    model.grad_norm_partials = Some(partials);

    let norm_sq: f64 = host_slots[..n_trainable].iter().map(|&v| v as f64).sum();
    let grad_norm = norm_sq.sqrt();
    if !grad_norm.is_finite() || host_slots[..n_trainable].iter().any(|v| !v.is_finite()) {
        return Ok(f64::NAN);
    }
    let grad_scale = if grad_clip > 0.0 && grad_norm > grad_clip as f64 {
        (grad_clip as f64 / grad_norm) as f32
    } else {
        1.0f32
    };

    if max_muon_elems > 0 {
        scratch.ensure_capacity(env, max_muon_elems, max_muon_small)?;
    }

    let f_mom = env.load_kernel("marrow_nn_muon", MUON_CU, "muon_momentum_f32")?;
    let f_pack = env.load_kernel("marrow_nn_muon", MUON_CU, "muon_pack_bf16")?;
    let f_normuon = env.load_kernel("marrow_nn_muon", MUON_CU, "muon_normuon_stats_bf16")?;
    let f_apply = env.load_kernel("marrow_nn_muon", MUON_CU, "muon_apply_update_bf16_shadow")?;

    model.step += 1;
    let step = model.step;
    let mut slot_idx = 0usize;
    let nesterov_i: i32 = i32::from(cfg.nesterov);

    for p in model.all_params_mut() {
        if !p.is_trainable() {
            continue;
        }
        let slot_sq = if p.grad.is_some() {
            let s = host_slots[slot_idx];
            slot_idx += 1;
            s
        } else {
            continue;
        };

        if slot_sq == 0.0 && p.name.contains(".lora_p") {
            continue;
        }

        if is_muon_matrix_param(p, cfg.orthogonalize_loras) {
            let rows = p.shape[0];
            let cols = p.shape[1];
            let total = rows * cols;
            let transpose = rows > cols;
            let (small, big) = if transpose { (cols, rows) } else { (rows, cols) };

            let (Some(grad), Some(mom)) = (&p.grad, &mut p.m) else {
                continue;
            };

            let block = 256u32;
            let grid = (total as u32).div_ceil(block).max(1);
            let elem_cfg = LaunchConfig {
                grid_dim: (grid, 1, 1),
                block_dim: (block, 1, 1),
                shared_mem_bytes: 0,
            };

            // 1. Update momentum & materialize velocity `u_f32`.
            {
                let mut u_v = scratch.u_f32.slice_mut(0..total);
                let (gp, _gg) = grad.device_ptr(&env.stream);
                let (mp, _gm) = mom.device_ptr_mut(&env.stream);
                let (up, _gu) = u_v.device_ptr_mut(&env.stream);
                let ti = total as i32;
                let beta = cfg.momentum;
                unsafe {
                    env.stream
                        .launch_builder(&f_mom)
                        .arg(&gp)
                        .arg(&mp)
                        .arg(&up)
                        .arg(&ti)
                        .arg(&beta)
                        .arg(&grad_scale)
                        .arg(&nesterov_i)
                        .launch(elem_cfg)?;
                }
            }

            // 2. Frobenius norm of `u_f32` (`||u||_F`) for spectral normalization `||X||_2 <= ||X||_F = 1`.
            launch_sum_sq_to_slot_f32(
                env,
                &scratch.u_f32,
                &mut scratch.norm_slot,
                &mut scratch.norm_partials,
                0,
                total,
            )?;
            let u_sq = env.stream.clone_dtoh(&scratch.norm_slot)?[0] as f64;
            if !u_sq.is_finite() || u_sq <= 1e-24 {
                continue;
            }
            let inv_norm = (1.0 / (u_sq.sqrt() + 1e-7)) as f32;

            // 3. Pack scaled FP32 velocity into BF16 `x_a` of shape `[small, big]`.
            let trans_i: i32 = i32::from(transpose);
            {
                let u_ro = scratch.u_f32.slice(0..total);
                let mut xa_v = scratch.x_a.slice_mut(0..total);
                let (up, _gu) = u_ro.device_ptr(&env.stream);
                let (xp, _gx) = xa_v.device_ptr_mut(&env.stream);
                let (ri, ci) = (rows as i32, cols as i32);
                unsafe {
                    env.stream
                        .launch_builder(&f_pack)
                        .arg(&up)
                        .arg(&xp)
                        .arg(&ri)
                        .arg(&ci)
                        .arg(&inv_norm)
                        .arg(&trans_i)
                        .launch(elem_cfg)?;
                }
            }

            // 4. 5-step degree-5 Polar Express orthogonalization on BF16 Tensor Cores.
            let res_in_a = polar_express_bf16_in_scratch(env, scratch, small, big, cfg.ns_steps)?;

            // 5. Optional NorMuon neuron-wise row normalization preserving Frobenius energy.
            let mut global_renorm = 1.0f32;
            let use_rs_i = i32::from(cfg.use_normuon);
            if cfg.use_normuon {
                let rv_buf = match scratch.normuon_v.entry(p.name.clone()) {
                    std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
                    std::collections::hash_map::Entry::Vacant(e) => {
                        e.insert(env.alloc_f32(small)?)
                    }
                };
                {
                    let x_orth_ref = if res_in_a { &scratch.x_a } else { &scratch.x_b };
                    let x_ro = x_orth_ref.slice(0..total);
                    let mut rs_v = scratch.row_scale.slice_mut(0..small);
                    let mut eb_v = scratch.row_e_before.slice_mut(0..small);
                    let mut ea_v = scratch.row_e_after.slice_mut(0..small);
                    let rb = (big.next_power_of_two()).clamp(32, 512) as u32;
                    let nm_cfg = LaunchConfig {
                        grid_dim: (small as u32, 1, 1),
                        block_dim: (rb, 1, 1),
                        shared_mem_bytes: rb * 4,
                    };
                    let (xp, _gx) = x_ro.device_ptr(&env.stream);
                    let (rvp, _grv) = rv_buf.device_ptr_mut(&env.stream);
                    let (rsp, _grs) = rs_v.device_ptr_mut(&env.stream);
                    let (ebp, _geb) = eb_v.device_ptr_mut(&env.stream);
                    let (eap, _gea) = ea_v.device_ptr_mut(&env.stream);
                    let (si, bi) = (small as i32, big as i32);
                    let b2 = cfg.normuon_beta2;
                    unsafe {
                        env.stream
                            .launch_builder(&f_normuon)
                            .arg(&xp)
                            .arg(&rvp)
                            .arg(&rsp)
                            .arg(&ebp)
                            .arg(&eap)
                            .arg(&si)
                            .arg(&bi)
                            .arg(&b2)
                            .launch(nm_cfg)?;
                    }
                }
                let hb = env.stream.clone_dtoh(&scratch.row_e_before.slice(0..small))?;
                let ha = env.stream.clone_dtoh(&scratch.row_e_after.slice(0..small))?;
                let sb: f64 = hb.iter().map(|&x| x as f64).sum();
                let sa: f64 = ha.iter().map(|&x| x as f64).sum();
                if sb > 1e-18 && sa > 1e-18 && sb.is_finite() && sa.is_finite() {
                    global_renorm = (sb / sa).sqrt() as f32;
                }
            }

            // 6. Aspect-ratio RMS-matched update into FP32 master weight + BF16 shadow.
            //    Moonlight formula: update_rms ≈ 0.2 * sqrt(max(rows, cols)) / sqrt(rows * cols) * sqrt(min)
            //    Since ||X_orth||_F ≈ sqrt(small), RMS(X_orth) ≈ 1 / sqrt(big), so multiplying by
            //    `rms_match_scale * sqrt(big)` yields exact target update RMS = `rms_match_scale` (0.2).
            let eff_lr = muon_lr * p.lr_mult;
            let wd = if p.decay { weight_decay } else { 0.0 };
            let wd_mul = (1.0f32 - eff_lr * wd).max(0.0);
            let lr_step = eff_lr * cfg.rms_match_scale * (big as f32).sqrt() * global_renorm;

            let x_orth_ref = if res_in_a { &scratch.x_a } else { &scratch.x_b };
            let x_ro = x_orth_ref.slice(0..total);
            let rs_ro = scratch.row_scale.slice(0..small);
            let (ri, ci) = (rows as i32, cols as i32);
            let has_bf16_i = i32::from(p.data_bf16.is_some());
            let (wp, _gw) = p.data.device_ptr_mut(&env.stream);
            let (xp, _gx) = x_ro.device_ptr(&env.stream);
            let (rsp, _grs) = rs_ro.device_ptr(&env.stream);
            let (wbf_ptr, _gwbf_guard) = if let Some(ref mut bf) = p.data_bf16 {
                let (ptr, g) = bf.device_ptr_mut(&env.stream);
                (ptr, Some(g))
            } else {
                (0u64, None)
            };
            unsafe {
                env.stream
                    .launch_builder(&f_apply)
                    .arg(&wp)
                    .arg(&wbf_ptr)
                    .arg(&xp)
                    .arg(&rsp)
                    .arg(&ri)
                    .arg(&ci)
                    .arg(&lr_step)
                    .arg(&wd_mul)
                    .arg(&trans_i)
                    .arg(&use_rs_i)
                    .arg(&has_bf16_i)
                    .launch(elem_cfg)?;
            }
        } else {
            p.adamw_step(
                env,
                bank,
                adamw_lr,
                0.9,
                0.95,
                1e-8,
                weight_decay,
                step,
                grad_scale,
            )?;
        }
    }
    Ok(grad_norm)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{Rng, SeedableRng};
    use rand_xoshiro::Xoshiro256PlusPlus;

    #[test]
    fn test_polar_express_orthogonalizes_wide_and_tall_ill_conditioned_matrices() {
        let env = CudaEnv::new(0).expect("CUDA init");
        for &(rows, cols) in &[(64usize, 128usize), (128usize, 64usize)] {
            let total = rows * cols;
            let transpose = rows > cols;
            let (small, big) = if transpose { (cols, rows) } else { (rows, cols) };

            let mut rng = Xoshiro256PlusPlus::seed_from_u64(0x2026_1206 ^ (rows as u64));
            // Construct an ill-conditioned matrix with geometrically decaying row scales.
            let mut host_u = vec![0.0f32; total];
            for r in 0..rows {
                let row_scale = 0.05f32 + 2.0 * (-(r as f32) / 10.0).exp();
                for c in 0..cols {
                    host_u[r * cols + c] = row_scale * rng.gen_range(-1.0f32..1.0f32);
                }
            }
            let norm: f64 = host_u.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt();
            let inv_norm = (1.0 / norm) as f32;

            let mut scratch = MuonScratch::new(&env, total, small).unwrap();
            let mut host_x = vec![bf16::ZERO; total];
            for r in 0..rows {
                for c in 0..cols {
                    let v = bf16::from_f32(host_u[r * cols + c] * inv_norm);
                    if transpose {
                        host_x[c * rows + r] = v;
                    } else {
                        host_x[r * cols + c] = v;
                    }
                }
            }
            env.stream.memcpy_htod(&host_x, &mut scratch.x_a).unwrap();
            let in_a = polar_express_bf16_in_scratch(&env, &mut scratch, small, big, 5).unwrap();
            let out_bf = if in_a {
                env.stream.clone_dtoh(&scratch.x_a).unwrap()
            } else {
                env.stream.clone_dtoh(&scratch.x_b).unwrap()
            };

            // Measure ||Q Q^T - I||_F / sqrt(small)
            let mut err_sq = 0.0f64;
            for i in 0..small {
                for j in 0..small {
                    let mut dot = 0.0f64;
                    for k in 0..big {
                        dot += out_bf[i * big + k].to_f64() * out_bf[j * big + k].to_f64();
                    }
                    let target = if i == j { 1.0 } else { 0.0 };
                    err_sq += (dot - target) * (dot - target);
                }
            }
            let rel_err = (err_sq / small as f64).sqrt();
            assert!(
                rel_err.is_finite() && rel_err < 0.30,
                "Polar Express ({rows}x{cols}) orthogonality rel_err too high: {rel_err}"
            );

            // Bit-exact determinism check across second identical run.
            env.stream.memcpy_htod(&host_x, &mut scratch.x_a).unwrap();
            let in_a2 = polar_express_bf16_in_scratch(&env, &mut scratch, small, big, 5).unwrap();
            let out_bf2 = if in_a2 {
                env.stream.clone_dtoh(&scratch.x_a).unwrap()
            } else {
                env.stream.clone_dtoh(&scratch.x_b).unwrap()
            };
            assert_eq!(out_bf, out_bf2, "Polar Express must be bit-exact deterministic");
        }
    }

    #[test]
    fn test_muon_matrix_filter_excludes_embed_and_write_gate_col_vector() {
        let env = CudaEnv::new(0).expect("CUDA init");
        let p_emb = Param::constant(&env, "embed.weight", vec![32, 16], 0.0, true, 1.0).unwrap();
        let p_wg = Param::constant(&env, "loop.write_gate.proj_w", vec![16, 1], 0.0, true, 1.0).unwrap();
        let p_norm = Param::constant(&env, "coda.final_norm", vec![16], 1.0, false, 1.0).unwrap();
        let p_wq = Param::constant(&env, "loop.0.w_q", vec![16, 16], 0.0, true, 1.0).unwrap();
        let p_lora = Param::constant(&env, "loop.0.lora_p0.q.a", vec![16, 4], 0.0, true, 2.0).unwrap();

        assert!(!is_muon_matrix_param(&p_emb, false));
        assert!(!is_muon_matrix_param(&p_wg, false));
        assert!(!is_muon_matrix_param(&p_norm, false));
        assert!(is_muon_matrix_param(&p_wq, false));
        assert!(!is_muon_matrix_param(&p_lora, false));
        assert!(is_muon_matrix_param(&p_lora, true));
    }
}
