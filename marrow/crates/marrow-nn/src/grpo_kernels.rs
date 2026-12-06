//! Deterministic, zero-atomic BF16 NVRTC helper kernels for weighted SFT cross-entropy
//! and fused GRPO / RLOO + Shulman `k3` KL-anchor loss/backward.

use anyhow::Result;
use cudarc::driver::{DevicePtr, DevicePtrMut, LaunchConfig, PushKernelArg};
use half::bf16;
use marrow_cuda::CudaEnv;

const WEIGHTED_CE_GRPO_CU: &str = r#"
__device__ __forceinline__ unsigned short f32_to_bf16_rn(float f) {
    unsigned short res;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(res) : "f"(f));
    return res;
}
__device__ __forceinline__ float bf16_to_f32_rn(unsigned short b) {
    return __uint_as_float(((unsigned int)b) << 16);
}

__device__ __forceinline__ float block_reduce_sum(float val, float* smem) {
    int tid = threadIdx.x;
    smem[tid] = val;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) {
            smem[tid] += smem[tid + stride];
        }
        __syncthreads();
    }
    float out = smem[0];
    __syncthreads();
    return out;
}

__device__ __forceinline__ float block_reduce_max(float val, float* smem) {
    int tid = threadIdx.x;
    smem[tid] = val;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (tid < stride && smem[tid + stride] > smem[tid]) {
            smem[tid] = smem[tid + stride];
        }
        __syncthreads();
    }
    float out = smem[0];
    __syncthreads();
    return out;
}

// Per-token weighted CE forward + backward in BF16 (deterministic tree reduction, zero atomics).
// losses[row] = row_weights[row] * nll; dlogits[row, v] = (p - 1_{v==tgt}) * row_weights[row] * grad_scale.
extern "C" __global__ void ce_chunk_weighted_fwd_bwd_bf16(
    const unsigned short* __restrict__ logits,
    const int* __restrict__ targets,
    const float* __restrict__ row_weights,
    float* __restrict__ losses,
    unsigned short* __restrict__ dlogits,
    int C,
    int V,
    float grad_scale
) {
    extern __shared__ float smem[];
    int row = blockIdx.x;
    if (row >= C) return;
    int tid = threadIdx.x;
    int target = targets[row];
    float rw = row_weights[row];
    const unsigned short* row_in = logits + (size_t)row * V;
    unsigned short* row_out = dlogits + (size_t)row * V;

    if (target < 0 || target >= V || rw <= 0.0f) {
        if (tid == 0) losses[row] = 0.0f;
        for (int v = tid; v < V; v += blockDim.x) row_out[v] = 0u;
        return;
    }

    float local_max = -1e38f;
    for (int v = tid; v < V; v += blockDim.x) {
        float x = bf16_to_f32_rn(row_in[v]);
        if (x > local_max) local_max = x;
    }
    float row_max = block_reduce_max(local_max, smem);
    __syncthreads();

    float local_sum = 0.0f;
    for (int v = tid; v < V; v += blockDim.x) {
        local_sum += expf(bf16_to_f32_rn(row_in[v]) - row_max);
    }
    float sum_exp = block_reduce_sum(local_sum, smem);
    float inv_sum = 1.0f / sum_exp;

    if (tid == 0) {
        float log_z = row_max + logf(sum_exp);
        float tgt_logit = bf16_to_f32_rn(row_in[target]);
        losses[row] = rw * (log_z - tgt_logit);
    }

    float scale = rw * grad_scale;
    for (int v = tid; v < V; v += blockDim.x) {
        float p = expf(bf16_to_f32_rn(row_in[v]) - row_max) * inv_sum;
        float g = (v == target) ? (p - 1.0f) : p;
        row_out[v] = f32_to_bf16_rn(g * scale);
    }
}

// Fused GRPO / RLOO + Shulman k3 KL-anchor forward + analytical backward in BF16.
// For masked token i with target t_i, mask m_i > 0, advantage A_i, ref logprob ref_i:
//   delta_i = clamp(ref_i - cur_lp_i, -10.0, 10.0)
//   k3_i    = exp(delta_i) - delta_i - 1.0
//   L_i     = m_i * (-A_i * cur_lp_i + beta_kl * k3_i) / active_tokens
//   dL/dlogit_v = m_i * (A_i - beta_kl * (1.0 - exp(delta_i))) * inv_active_tokens * (p_v - 1_{v==t_i})
extern "C" __global__ void grpo_chunk_fwd_bwd_bf16(
    const unsigned short* __restrict__ logits,
    const int* __restrict__ targets,
    const float* __restrict__ token_mask,
    const float* __restrict__ advantages,
    const float* __restrict__ ref_logprobs,
    float* __restrict__ kl_out,
    float* __restrict__ pg_loss_out,
    unsigned short* __restrict__ dlogits,
    int C,
    int V,
    float beta_kl,
    float inv_active_tokens
) {
    extern __shared__ float smem[];
    int row = blockIdx.x;
    if (row >= C) return;
    int tid = threadIdx.x;
    int target = targets[row];
    float mask = token_mask[row];
    const unsigned short* row_in = logits + (size_t)row * V;
    unsigned short* row_out = dlogits + (size_t)row * V;

    if (target < 0 || target >= V || mask <= 0.0f) {
        if (tid == 0) {
            kl_out[row] = 0.0f;
            pg_loss_out[row] = 0.0f;
        }
        for (int v = tid; v < V; v += blockDim.x) row_out[v] = 0u;
        return;
    }

    float local_max = -1e38f;
    for (int v = tid; v < V; v += blockDim.x) {
        float x = bf16_to_f32_rn(row_in[v]);
        if (x > local_max) local_max = x;
    }
    float row_max = block_reduce_max(local_max, smem);
    __syncthreads();

    float local_sum = 0.0f;
    for (int v = tid; v < V; v += blockDim.x) {
        local_sum += expf(bf16_to_f32_rn(row_in[v]) - row_max);
    }
    float sum_exp = block_reduce_sum(local_sum, smem);
    float inv_sum = 1.0f / sum_exp;

    float log_z = row_max + logf(sum_exp);
    float tgt_logit = bf16_to_f32_rn(row_in[target]);
    float cur_lp = tgt_logit - log_z;
    float ref_lp = ref_logprobs[row];
    float delta_raw = ref_lp - cur_lp;
    float delta = fminf(fmaxf(delta_raw, -10.0f), 10.0f);
    float exp_delta = expf(delta);
    float k3 = exp_delta - delta - 1.0f;
    float adv = advantages[row];

    if (tid == 0) {
        kl_out[row] = mask * k3;
        pg_loss_out[row] = mask * (-adv * cur_lp + beta_kl * k3);
    }

    // Zero KL gradient outside the clamp window so saturated tokens (|ref_lp - cur_lp| >= 10)
    // do not inject exp(10) = 22,026.5 straight-through BF16 spikes into global grad clipping.
    float kl_grad = (delta_raw > -10.0f && delta_raw < 10.0f) ? (1.0f - exp_delta) : 0.0f;
    float w = mask * (adv - beta_kl * kl_grad) * inv_active_tokens;
    for (int v = tid; v < V; v += blockDim.x) {
        float p = expf(bf16_to_f32_rn(row_in[v]) - row_max) * inv_sum;
        float g = (v == target) ? (p - 1.0f) : p;
        row_out[v] = f32_to_bf16_rn(g * w);
    }
}

// Deterministic single-block sum-of-squares written into slots[slot_idx] (for small/medium tensors <= 65536).
extern "C" __global__ void sum_sq_single_block_slot_f32(
    const float* __restrict__ x,
    float* __restrict__ slots,
    int slot_idx,
    int n
) {
    extern __shared__ float smem[];
    int tid = threadIdx.x;
    float acc = 0.0f;
    for (int i = tid; i < n; i += blockDim.x) {
        float v = x[i];
        acc += v * v;
    }
    float tot = block_reduce_sum(acc, smem);
    if (tid == 0) {
        slots[slot_idx] = tot;
    }
}

// Deterministic multi-block partial sum-of-squares into a reusable scratch partials buffer.
extern "C" __global__ void sum_sq_partial_into_f32(
    const float* __restrict__ x,
    float* __restrict__ partials,
    int n
) {
    extern __shared__ float smem[];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + tid;
    float val = 0.0f;
    if (i < n) {
        float v = x[i];
        val = v * v;
    }
    float tot = block_reduce_sum(val, smem);
    if (tid == 0) {
        partials[blockIdx.x] = tot;
    }
}

// Deterministic final reduction of partials[0..m] into slots[slot_idx].
extern "C" __global__ void reduce_sum_to_slot_f32(
    const float* __restrict__ partials,
    float* __restrict__ slots,
    int slot_idx,
    int m
) {
    extern __shared__ float smem[];
    int tid = threadIdx.x;
    float acc = 0.0f;
    for (int i = tid; i < m; i += blockDim.x) {
        acc += partials[i];
    }
    float tot = block_reduce_sum(acc, smem);
    if (tid == 0) {
        slots[slot_idx] = tot;
    }
}
"#;

fn next_pow2_capped(v: usize, max_threads: u32) -> u32 {
    let mut p = 32u32;
    while (p as usize) < v && p < max_threads {
        p <<= 1;
    }
    p.min(max_threads)
}

#[allow(clippy::too_many_arguments)]
pub fn launch_ce_chunk_weighted_bf16<
    L: DevicePtr<bf16>,
    T: DevicePtr<i32>,
    W: DevicePtr<f32>,
    LO: DevicePtrMut<f32>,
    DL: DevicePtrMut<bf16>,
>(
    env: &CudaEnv,
    logits: &L,
    targets: &T,
    row_weights: &W,
    losses: &mut LO,
    dlogits: &mut DL,
    c: usize,
    v: usize,
    grad_scale: f32,
) -> Result<()> {
    if c == 0 || v == 0 {
        return Ok(());
    }
    let f = env.load_kernel(
        "marrow_nn_weighted_ce_grpo",
        WEIGHTED_CE_GRPO_CU,
        "ce_chunk_weighted_fwd_bwd_bf16",
    )?;
    let block = next_pow2_capped(v, 512);
    let cfg = LaunchConfig {
        grid_dim: (c as u32, 1, 1),
        block_dim: (block, 1, 1),
        shared_mem_bytes: block * 4,
    };
    let (ci, vi) = (c as i32, v as i32);
    let (lp, _gl) = logits.device_ptr(&env.stream);
    let (tp, _gt) = targets.device_ptr(&env.stream);
    let (wp, _gw) = row_weights.device_ptr(&env.stream);
    let (lop, _glo) = losses.device_ptr_mut(&env.stream);
    let (dlp, _gdl) = dlogits.device_ptr_mut(&env.stream);
    unsafe {
        env.stream
            .launch_builder(&f)
            .arg(&lp)
            .arg(&tp)
            .arg(&wp)
            .arg(&lop)
            .arg(&dlp)
            .arg(&ci)
            .arg(&vi)
            .arg(&grad_scale)
            .launch(cfg)?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn launch_grpo_chunk_bf16<
    L: DevicePtr<bf16>,
    T: DevicePtr<i32>,
    M: DevicePtr<f32>,
    A: DevicePtr<f32>,
    R: DevicePtr<f32>,
    K: DevicePtrMut<f32>,
    P: DevicePtrMut<f32>,
    DL: DevicePtrMut<bf16>,
>(
    env: &CudaEnv,
    logits: &L,
    targets: &T,
    token_mask: &M,
    advantages: &A,
    ref_logprobs: &R,
    kl_out: &mut K,
    pg_loss_out: &mut P,
    dlogits: &mut DL,
    c: usize,
    v: usize,
    beta_kl: f32,
    inv_active_tokens: f32,
) -> Result<()> {
    if c == 0 || v == 0 {
        return Ok(());
    }
    let f = env.load_kernel(
        "marrow_nn_weighted_ce_grpo",
        WEIGHTED_CE_GRPO_CU,
        "grpo_chunk_fwd_bwd_bf16",
    )?;
    let block = next_pow2_capped(v, 512);
    let cfg = LaunchConfig {
        grid_dim: (c as u32, 1, 1),
        block_dim: (block, 1, 1),
        shared_mem_bytes: block * 4,
    };
    let (ci, vi) = (c as i32, v as i32);
    let (lp, _gl) = logits.device_ptr(&env.stream);
    let (tp, _gt) = targets.device_ptr(&env.stream);
    let (mp, _gm) = token_mask.device_ptr(&env.stream);
    let (ap, _ga) = advantages.device_ptr(&env.stream);
    let (rp, _gr) = ref_logprobs.device_ptr(&env.stream);
    let (kp, _gk) = kl_out.device_ptr_mut(&env.stream);
    let (pp, _gp) = pg_loss_out.device_ptr_mut(&env.stream);
    let (dlp, _gdl) = dlogits.device_ptr_mut(&env.stream);
    unsafe {
        env.stream
            .launch_builder(&f)
            .arg(&lp)
            .arg(&tp)
            .arg(&mp)
            .arg(&ap)
            .arg(&rp)
            .arg(&kp)
            .arg(&pp)
            .arg(&dlp)
            .arg(&ci)
            .arg(&vi)
            .arg(&beta_kl)
            .arg(&inv_active_tokens)
            .launch(cfg)?;
    }
    Ok(())
}

/// Deterministic zero-alloc sum-of-squares for `x[0..n]` written into `slots[slot_idx]`.
/// Uses a single-block reduction for `n <= 65536` and a 2-stage reduction via `partials` otherwise.
pub fn launch_sum_sq_to_slot_f32<
    X: DevicePtr<f32>,
    S: DevicePtrMut<f32>,
    P: DevicePtrMut<f32> + DevicePtr<f32>,
>(
    env: &CudaEnv,
    x: &X,
    slots: &mut S,
    partials: &mut P,
    slot_idx: usize,
    n: usize,
) -> Result<()> {
    let si = slot_idx as i32;
    let ni = n as i32;
    let (xp, _gx) = x.device_ptr(&env.stream);
    let (sp, _gs) = slots.device_ptr_mut(&env.stream);
    if n <= 65_536 {
        let f = env.load_kernel(
            "marrow_nn_weighted_ce_grpo",
            WEIGHTED_CE_GRPO_CU,
            "sum_sq_single_block_slot_f32",
        )?;
        let block = 256u32;
        let cfg = LaunchConfig {
            grid_dim: (1, 1, 1),
            block_dim: (block, 1, 1),
            shared_mem_bytes: block * 4,
        };
        unsafe {
            env.stream
                .launch_builder(&f)
                .arg(&xp)
                .arg(&sp)
                .arg(&si)
                .arg(&ni)
                .launch(cfg)?;
        }
    } else {
        let f1 = env.load_kernel(
            "marrow_nn_weighted_ce_grpo",
            WEIGHTED_CE_GRPO_CU,
            "sum_sq_partial_into_f32",
        )?;
        let f2 = env.load_kernel(
            "marrow_nn_weighted_ce_grpo",
            WEIGHTED_CE_GRPO_CU,
            "reduce_sum_to_slot_f32",
        )?;
        let block = 256u32;
        let blocks = (n as u32).div_ceil(block);
        let cfg1 = LaunchConfig {
            grid_dim: (blocks, 1, 1),
            block_dim: (block, 1, 1),
            shared_mem_bytes: block * 4,
        };
        {
            let (pp, _gp) = partials.device_ptr_mut(&env.stream);
            unsafe {
                env.stream
                    .launch_builder(&f1)
                    .arg(&xp)
                    .arg(&pp)
                    .arg(&ni)
                    .launch(cfg1)?;
            }
        }
        let cfg2 = LaunchConfig {
            grid_dim: (1, 1, 1),
            block_dim: (block, 1, 1),
            shared_mem_bytes: block * 4,
        };
        let mi = blocks as i32;
        {
            let (pp, _gp) = partials.device_ptr(&env.stream);
            unsafe {
                env.stream
                    .launch_builder(&f2)
                    .arg(&pp)
                    .arg(&sp)
                    .arg(&si)
                    .arg(&mi)
                    .launch(cfg2)?;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sum_sq_to_slot_vs_cpu_f64() {
        let env = CudaEnv::new(0).expect("CUDA init");
        let small: Vec<f32> = (0..1024).map(|i| ((i as f32) * 0.13).sin()).collect();
        let large: Vec<f32> = (0..131_072)
            .map(|i| ((i as f32) * 0.017).cos() * 0.25)
            .collect();
        let small_d = env.stream.clone_htod(&small).unwrap();
        let large_d = env.stream.clone_htod(&large).unwrap();
        let mut slots = env.alloc_f32(2).unwrap();
        let mut partials = env.alloc_f32(131_072usize.div_ceil(256)).unwrap();

        launch_sum_sq_to_slot_f32(&env, &small_d, &mut slots, &mut partials, 0, small.len())
            .unwrap();
        launch_sum_sq_to_slot_f32(&env, &large_d, &mut slots, &mut partials, 1, large.len())
            .unwrap();
        let got = env.stream.clone_dtoh(&slots).unwrap();

        let exp0: f64 = small.iter().map(|&x| (x as f64) * (x as f64)).sum();
        let exp1: f64 = large.iter().map(|&x| (x as f64) * (x as f64)).sum();
        assert!(((got[0] as f64) - exp0).abs() / exp0 < 1e-5);
        assert!(((got[1] as f64) - exp1).abs() / exp1 < 1e-5);
    }

    #[test]
    fn test_weighted_ce_and_grpo_kernels_vs_cpu_f64_and_fd() {
        let env = CudaEnv::new(0).expect("CUDA init");
        let (c, v) = (4usize, 19usize);
        let logits_f32: Vec<f32> = (0..(c * v))
            .map(|i| ((i as f32 * 0.43).sin()) * 1.2)
            .collect();
        let logits_bf16: Vec<bf16> = logits_f32.iter().map(|&x| bf16::from_f32(x)).collect();
        let targets = vec![3i32, 7, -1, 12];
        let weights = vec![1.0f32, 0.5, 1.0, 0.0];
        let grad_scale = 1.0f32 / 1.5;

        let l_d = env.stream.clone_htod(&logits_bf16).unwrap();
        let t_d = env.stream.clone_htod(&targets).unwrap();
        let w_d = env.stream.clone_htod(&weights).unwrap();
        let mut lo_d = env.alloc_f32(c).unwrap();
        let mut dl_d = env.alloc_bf16(c * v).unwrap();
        launch_ce_chunk_weighted_bf16(
            &env, &l_d, &t_d, &w_d, &mut lo_d, &mut dl_d, c, v, grad_scale,
        )
        .unwrap();
        let lo_gpu = env.stream.clone_dtoh(&lo_d).unwrap();
        let dl_gpu = env.stream.clone_dtoh(&dl_d).unwrap();

        for row in 0..c {
            let tgt = targets[row];
            let rw = weights[row];
            if tgt < 0 || tgt as usize >= v || rw == 0.0 {
                assert_eq!(lo_gpu[row], 0.0);
                for j in 0..v {
                    assert_eq!(dl_gpu[row * v + j].to_f32(), 0.0);
                }
                continue;
            }
            let rvals: Vec<f64> = (0..v)
                .map(|j| logits_bf16[row * v + j].to_f32() as f64)
                .collect();
            let mx = rvals.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let sum_e: f64 = rvals.iter().map(|&x| (x - mx).exp()).sum();
            let log_z = mx + sum_e.ln();
            let exp_loss = (rw as f64) * (log_z - rvals[tgt as usize]);
            assert!(
                (lo_gpu[row] as f64 - exp_loss).abs() < 1e-4,
                "weighted CE loss mismatch row={row}: gpu={} cpu={}",
                lo_gpu[row],
                exp_loss
            );
            for j in 0..v {
                let p = (rvals[j] - mx).exp() / sum_e;
                let g = if j == tgt as usize { p - 1.0 } else { p };
                let exp_g = (g * (rw as f64) * (grad_scale as f64)) as f32;
                let err = (dl_gpu[row * v + j].to_f32() - exp_g).abs();
                assert!(err < 1e-2, "weighted CE dlogit err={err}");
            }
        }

        // GRPO + k3 KL kernel vs CPU f64 + analytical finite-difference check
        let mask = vec![1.0f32, 1.0, 0.0, 1.0];
        let adv = vec![0.8f32, -0.6, 1.5, 0.25];
        let ref_lp = vec![-2.5f32, -3.1, -1.0, -2.2];
        let beta_kl = 0.2f32;
        let active = 2.0f32; // row 0 and row 1 (row 2 has tgt=-1, row 3 has mask=1 -> wait row 3 is valid!)
        let _ = active;
        let active = 3.0f32; // rows 0, 1, 3 are valid & mask > 0

        let m_d = env.stream.clone_htod(&mask).unwrap();
        let a_d = env.stream.clone_htod(&adv).unwrap();
        let r_d = env.stream.clone_htod(&ref_lp).unwrap();
        let mut kl_d = env.alloc_f32(c).unwrap();
        let mut pg_d = env.alloc_f32(c).unwrap();
        let mut gdl_d = env.alloc_bf16(c * v).unwrap();
        launch_grpo_chunk_bf16(
            &env,
            &l_d,
            &t_d,
            &m_d,
            &a_d,
            &r_d,
            &mut kl_d,
            &mut pg_d,
            &mut gdl_d,
            c,
            v,
            beta_kl,
            1.0 / active,
        )
        .unwrap();
        let kl_gpu = env.stream.clone_dtoh(&kl_d).unwrap();
        let pg_gpu = env.stream.clone_dtoh(&pg_d).unwrap();
        let gdl_gpu = env.stream.clone_dtoh(&gdl_d).unwrap();

        let eval_grpo_cpu = |row: usize, row_logits: &[f64]| -> (f64, f64) {
            let tgt = targets[row] as usize;
            let mx = row_logits.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let sum_e: f64 = row_logits.iter().map(|&x| (x - mx).exp()).sum();
            let cur_lp = row_logits[tgt] - (mx + sum_e.ln());
            let delta = (ref_lp[row] as f64 - cur_lp).clamp(-10.0, 10.0);
            let k3 = delta.exp() - delta - 1.0;
            let loss = (mask[row] as f64) * (-(adv[row] as f64) * cur_lp + (beta_kl as f64) * k3);
            (k3 * mask[row] as f64, loss)
        };

        for row in [0usize, 1, 3] {
            let mut rvals: Vec<f64> = (0..v)
                .map(|j| logits_bf16[row * v + j].to_f32() as f64)
                .collect();
            let (exp_kl, exp_pg) = eval_grpo_cpu(row, &rvals);
            assert!((kl_gpu[row] as f64 - exp_kl).abs() < 1e-4);
            assert!((pg_gpu[row] as f64 - exp_pg).abs() < 1e-4);

            // Finite-difference check on every logit coordinate in this row!
            let eps = 1e-4;
            for j in 0..v {
                let orig = rvals[j];
                rvals[j] = orig + eps;
                let (_, lp) = eval_grpo_cpu(row, &rvals);
                rvals[j] = orig - eps;
                let (_, lm) = eval_grpo_cpu(row, &rvals);
                rvals[j] = orig;
                let fd = ((lp - lm) / (2.0 * eps)) / (active as f64);
                let ana = gdl_gpu[row * v + j].to_f32() as f64;
                let err = (ana - fd).abs();
                let tol = 1e-2 * fd.abs().max(1.0);
                assert!(
                    err < tol,
                    "GRPO FD mismatch row={row} j={j}: ana={ana:.6} fd={fd:.6} err={err:.6}"
                );
            }
        }
        assert_eq!(kl_gpu[2], 0.0);
        assert_eq!(pg_gpu[2], 0.0);
    }
}
