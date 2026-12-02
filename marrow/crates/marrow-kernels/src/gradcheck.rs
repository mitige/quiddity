/// Exhaustive finite-difference gradient checker comparing every GPU kernel backward pass
/// against central differences on an independent CPU f64 forward reference.
/// Gate R01: CI fails if ANY kernel or parameter tensor has relative error > 1e-2.
use anyhow::Result;
use marrow_cuda::CudaEnv;
use serde::{Deserialize, Serialize};

use crate::cpu_ref;
use crate::{EmbeddingCsr, KernelBank};

pub const GRADCHECK_REL_TOL: f64 = 1e-2;
const FD_EPS: f64 = 1e-5;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KernelCheckResult {
    pub kernel: String,
    pub tensor: String,
    pub fwd_max_abs_err: f64,
    pub grad_max_rel_err: f64,
    pub grad_l2_rel_err: f64,
    pub passed: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GradCheckReport {
    pub tolerance: f64,
    pub total_checks: usize,
    pub passed_checks: usize,
    pub all_passed: bool,
    pub results: Vec<KernelCheckResult>,
}

fn det_vec(len: usize, seed: u64, scale: f64) -> Vec<f64> {
    let mut s = seed.wrapping_add(0x9E3779B97F4A7C15);
    (0..len)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((s >> 11) as f64) / ((1u64 << 53) as f64);
            (u * 2.0 - 1.0) * scale
        })
        .collect()
}

fn to_f32(v: &[f64]) -> Vec<f32> {
    v.iter().map(|&x| x as f32).collect()
}

fn dot_f64(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
}

fn max_abs_err(a_f32: &[f32], b_f64: &[f64]) -> f64 {
    a_f32
        .iter()
        .zip(b_f64.iter())
        .map(|(&x, &y)| (x as f64 - y).abs())
        .fold(0.0f64, f64::max)
}

fn compare_grad(gpu_grad: &[f32], fd_grad: &[f64]) -> (f64, f64) {
    let mut max_rel = 0.0f64;
    let mut diff_sq = 0.0f64;
    let mut ref_sq = 0.0f64;
    for (&g, &f) in gpu_grad.iter().zip(fd_grad.iter()) {
        let gf = g as f64;
        let diff = (gf - f).abs();
        let denom = gf.abs().max(f.abs()).max(1e-4);
        let rel = diff / denom;
        if rel > max_rel {
            max_rel = rel;
        }
        diff_sq += diff * diff;
        ref_sq += f * f;
    }
    let l2_rel = diff_sq.sqrt() / ref_sq.sqrt().max(1e-8);
    (max_rel, l2_rel)
}

fn numeric_grad<F: Fn(&[f64]) -> f64>(param: &[f64], f: F) -> Vec<f64> {
    let mut p = param.to_vec();
    let mut g = vec![0.0; param.len()];
    for i in 0..param.len() {
        let orig = p[i];
        p[i] = orig + FD_EPS;
        let fp = f(&p);
        p[i] = orig - FD_EPS;
        let fm = f(&p);
        p[i] = orig;
        g[i] = (fp - fm) / (2.0 * FD_EPS);
    }
    g
}

fn push_check(
    results: &mut Vec<KernelCheckResult>,
    kernel: &str,
    tensor: &str,
    fwd_err: f64,
    gpu_grad: &[f32],
    fd_grad: &[f64],
) {
    let (max_rel, l2_rel) = compare_grad(gpu_grad, fd_grad);
    let passed = fwd_err < 1e-4 && max_rel < GRADCHECK_REL_TOL && l2_rel < GRADCHECK_REL_TOL;
    results.push(KernelCheckResult {
        kernel: kernel.to_string(),
        tensor: tensor.to_string(),
        fwd_max_abs_err: fwd_err,
        grad_max_rel_err: max_rel,
        grad_l2_rel_err: l2_rel,
        passed,
    });
}

pub fn run_all_gradchecks(env: &CudaEnv, bank: &KernelBank) -> Result<GradCheckReport> {
    let mut results = Vec::new();

    // 1. RMSNorm
    {
        let (n, d) = (6, 32);
        let eps = 1e-6;
        let x = det_vec(n * d, 101, 1.0);
        let w = det_vec(d, 102, 1.0);
        let dy = det_vec(n * d, 103, 1.0);
        let y_cpu = cpu_ref::rmsnorm_fwd_cpu(&x, &w, n, d, eps);

        let x_d = env.stream.clone_htod(&to_f32(&x))?;
        let w_d = env.stream.clone_htod(&to_f32(&w))?;
        let dy_d = env.stream.clone_htod(&to_f32(&dy))?;
        let mut y_d = env.alloc_f32(n * d)?;
        let mut r_d = env.alloc_f32(n)?;
        let mut dx_d = env.alloc_f32(n * d)?;
        let mut dw_d = env.alloc_f32(d)?;

        bank.rmsnorm_fwd(env, &x_d, &w_d, &mut y_d, &mut r_d, n, d, eps as f32)?;
        bank.rmsnorm_bwd(env, &dy_d, &x_d, &w_d, &r_d, &mut dx_d, &mut dw_d, n, d)?;
        env.sync()?;

        let fwd_err = max_abs_err(&env.stream.clone_dtoh(&y_d)?, &y_cpu);
        let dx_gpu = env.stream.clone_dtoh(&dx_d)?;
        let dw_gpu = env.stream.clone_dtoh(&dw_d)?;
        let dx_fd = numeric_grad(&x, |xp| {
            dot_f64(&cpu_ref::rmsnorm_fwd_cpu(xp, &w, n, d, eps), &dy)
        });
        let dw_fd = numeric_grad(&w, |wp| {
            dot_f64(&cpu_ref::rmsnorm_fwd_cpu(&x, wp, n, d, eps), &dy)
        });
        push_check(&mut results, "rmsnorm", "dx", fwd_err, &dx_gpu, &dx_fd);
        push_check(&mut results, "rmsnorm", "dw", fwd_err, &dw_gpu, &dw_fd);
    }

    // 2. Sandwich Residual + RMSNorm (Loop-muP 1/N scaling)
    {
        let (n, d) = (5, 32);
        let scale = 0.25;
        let eps = 1e-6;
        let res = det_vec(n * d, 201, 1.0);
        let br = det_vec(n * d, 202, 1.0);
        let w = det_vec(d, 203, 1.0);
        let dy = det_vec(n * d, 204, 1.0);
        let y_cpu = cpu_ref::sandwich_res_rmsnorm_fwd_cpu(&res, &br, &w, n, d, scale, eps);

        let res_d = env.stream.clone_htod(&to_f32(&res))?;
        let br_d = env.stream.clone_htod(&to_f32(&br))?;
        let w_d = env.stream.clone_htod(&to_f32(&w))?;
        let dy_d = env.stream.clone_htod(&to_f32(&dy))?;
        let mut z_d = env.alloc_f32(n * d)?;
        let mut y_d = env.alloc_f32(n * d)?;
        let mut r_d = env.alloc_f32(n)?;
        let mut dz_d = env.alloc_f32(n * d)?;
        let mut dw_d = env.alloc_f32(d)?;

        bank.sandwich_res_rmsnorm_fwd(
            env,
            &res_d,
            &br_d,
            &w_d,
            &mut z_d,
            &mut y_d,
            &mut r_d,
            n,
            d,
            scale as f32,
            eps as f32,
        )?;
        bank.rmsnorm_bwd(env, &dy_d, &z_d, &w_d, &r_d, &mut dz_d, &mut dw_d, n, d)?;
        let mut dbr_d = env.alloc_f32(n * d)?;
        let zeros = env.alloc_f32(n * d)?;
        bank.axpby(env, &dz_d, &zeros, &mut dbr_d, scale as f32, 0.0, n * d)?;
        env.sync()?;

        let fwd_err = max_abs_err(&env.stream.clone_dtoh(&y_d)?, &y_cpu);
        let dres_gpu = env.stream.clone_dtoh(&dz_d)?;
        let dbr_gpu = env.stream.clone_dtoh(&dbr_d)?;
        let dw_gpu = env.stream.clone_dtoh(&dw_d)?;
        let dres_fd = numeric_grad(&res, |rp| {
            dot_f64(
                &cpu_ref::sandwich_res_rmsnorm_fwd_cpu(rp, &br, &w, n, d, scale, eps),
                &dy,
            )
        });
        let dbr_fd = numeric_grad(&br, |bp| {
            dot_f64(
                &cpu_ref::sandwich_res_rmsnorm_fwd_cpu(&res, bp, &w, n, d, scale, eps),
                &dy,
            )
        });
        let dw_fd = numeric_grad(&w, |wp| {
            dot_f64(
                &cpu_ref::sandwich_res_rmsnorm_fwd_cpu(&res, &br, wp, n, d, scale, eps),
                &dy,
            )
        });
        push_check(
            &mut results,
            "sandwich_rmsnorm",
            "d_residual",
            fwd_err,
            &dres_gpu,
            &dres_fd,
        );
        push_check(
            &mut results,
            "sandwich_rmsnorm",
            "d_branch",
            fwd_err,
            &dbr_gpu,
            &dbr_fd,
        );
        push_check(
            &mut results,
            "sandwich_rmsnorm",
            "dw",
            fwd_err,
            &dw_gpu,
            &dw_fd,
        );
    }

    // 3. RoPE (GQA-aware)
    {
        let (b, t, h, dh) = (2, 7, 4, 16);
        let theta = 50000.0;
        let x = det_vec(b * t * h * dh, 301, 1.0);
        let dy = det_vec(b * t * h * dh, 302, 1.0);
        let y_cpu = cpu_ref::rope_fwd_cpu(&x, b, t, h, dh, theta);

        let x_d = env.stream.clone_htod(&to_f32(&x))?;
        let dy_d = env.stream.clone_htod(&to_f32(&dy))?;
        let mut y_d = env.alloc_f32(x.len())?;
        let mut dx_d = env.alloc_f32(x.len())?;

        bank.rope(env, &x_d, &mut y_d, b, t, h, dh, theta as f32, false)?;
        bank.rope(env, &dy_d, &mut dx_d, b, t, h, dh, theta as f32, true)?;
        env.sync()?;

        let fwd_err = max_abs_err(&env.stream.clone_dtoh(&y_d)?, &y_cpu);
        let dx_gpu = env.stream.clone_dtoh(&dx_d)?;
        let dx_fd = numeric_grad(&x, |xp| {
            dot_f64(&cpu_ref::rope_fwd_cpu(xp, b, t, h, dh, theta), &dy)
        });
        push_check(&mut results, "rope", "dx", fwd_err, &dx_gpu, &dx_fd);
    }

    // 4. SwiGLU
    {
        let n = 128;
        let u = det_vec(n, 401, 1.5);
        let v = det_vec(n, 402, 1.5);
        let dy = det_vec(n, 403, 1.0);
        let y_cpu = cpu_ref::swiglu_fwd_cpu(&u, &v);

        let u_d = env.stream.clone_htod(&to_f32(&u))?;
        let v_d = env.stream.clone_htod(&to_f32(&v))?;
        let dy_d = env.stream.clone_htod(&to_f32(&dy))?;
        let mut y_d = env.alloc_f32(n)?;
        let mut du_d = env.alloc_f32(n)?;
        let mut dv_d = env.alloc_f32(n)?;

        bank.swiglu_fwd(env, &u_d, &v_d, &mut y_d, n)?;
        bank.swiglu_bwd(env, &dy_d, &u_d, &v_d, &mut du_d, &mut dv_d, n)?;
        env.sync()?;

        let fwd_err = max_abs_err(&env.stream.clone_dtoh(&y_d)?, &y_cpu);
        let du_gpu = env.stream.clone_dtoh(&du_d)?;
        let dv_gpu = env.stream.clone_dtoh(&dv_d)?;
        let du_fd = numeric_grad(&u, |up| dot_f64(&cpu_ref::swiglu_fwd_cpu(up, &v), &dy));
        let dv_fd = numeric_grad(&v, |vp| dot_f64(&cpu_ref::swiglu_fwd_cpu(&u, vp), &dy));
        push_check(&mut results, "swiglu", "du", fwd_err, &du_gpu, &du_fd);
        push_check(&mut results, "swiglu", "dv", fwd_err, &dv_gpu, &dv_fd);
    }

    // 5a. Write Gate (GLM-5.4 per-token scalar beta_dim=1)
    // 5b. Write Gate (GLM-5.4 per-token vector beta_dim=D)
    for &beta_dim in &[1usize, 24usize] {
        let (n, d) = (6, 24);
        let x0 = det_vec(n * d, 501 + beta_dim as u64, 1.0);
        let h1 = det_vec(n * d, 502 + beta_dim as u64, 1.0);
        let z = det_vec(n * beta_dim, 503 + beta_dim as u64, 1.0);
        let dy = det_vec(n * d, 504 + beta_dim as u64, 1.0);
        let y_cpu = cpu_ref::write_gate_fwd_cpu(&x0, &h1, &z, n, d, beta_dim);

        let x0_d = env.stream.clone_htod(&to_f32(&x0))?;
        let h1_d = env.stream.clone_htod(&to_f32(&h1))?;
        let z_d = env.stream.clone_htod(&to_f32(&z))?;
        let dy_d = env.stream.clone_htod(&to_f32(&dy))?;
        let mut y_d = env.alloc_f32(n * d)?;
        let mut dx0_d = env.alloc_f32(n * d)?;
        let mut dh1_d = env.alloc_f32(n * d)?;
        let mut dz_d = env.alloc_f32(n * beta_dim)?;

        bank.write_gate_fwd(env, &x0_d, &h1_d, &z_d, &mut y_d, n, d, beta_dim)?;
        bank.write_gate_bwd(
            env, &dy_d, &x0_d, &h1_d, &z_d, &mut dx0_d, &mut dh1_d, &mut dz_d, n, d, beta_dim,
        )?;
        env.sync()?;

        let label = if beta_dim == 1 {
            "write_gate_scalar"
        } else {
            "write_gate_vec"
        };
        let fwd_err = max_abs_err(&env.stream.clone_dtoh(&y_d)?, &y_cpu);
        let dx0_fd = numeric_grad(&x0, |p| {
            dot_f64(
                &cpu_ref::write_gate_fwd_cpu(p, &h1, &z, n, d, beta_dim),
                &dy,
            )
        });
        let dh1_fd = numeric_grad(&h1, |p| {
            dot_f64(
                &cpu_ref::write_gate_fwd_cpu(&x0, p, &z, n, d, beta_dim),
                &dy,
            )
        });
        let dz_fd = numeric_grad(&z, |p| {
            dot_f64(
                &cpu_ref::write_gate_fwd_cpu(&x0, &h1, p, n, d, beta_dim),
                &dy,
            )
        });
        push_check(
            &mut results,
            label,
            "dx0",
            fwd_err,
            &env.stream.clone_dtoh(&dx0_d)?,
            &dx0_fd,
        );
        push_check(
            &mut results,
            label,
            "dh1",
            fwd_err,
            &env.stream.clone_dtoh(&dh1_d)?,
            &dh1_fd,
        );
        push_check(
            &mut results,
            label,
            "dz",
            fwd_err,
            &env.stream.clone_dtoh(&dz_d)?,
            &dz_fd,
        );
    }

    // 6. Read-Gate Blend (Inkling 2 Mini)
    {
        let (n, d) = (6, 24);
        let x = det_vec(n * d, 601, 1.0);
        let ma = det_vec(n * d, 602, 1.0);
        let mb = det_vec(n * d, 603, 1.0);
        let gate = det_vec(d, 604, 0.5);
        let wa = det_vec(d, 605, 0.8);
        let wb = det_vec(d, 606, 0.8);
        let dy = det_vec(n * d, 607, 1.0);
        let y_cpu = cpu_ref::read_gate_blend_fwd_cpu(&x, &ma, &mb, &gate, &wa, &wb, n, d);

        let x_d = env.stream.clone_htod(&to_f32(&x))?;
        let ma_d = env.stream.clone_htod(&to_f32(&ma))?;
        let mb_d = env.stream.clone_htod(&to_f32(&mb))?;
        let gate_d = env.stream.clone_htod(&to_f32(&gate))?;
        let wa_d = env.stream.clone_htod(&to_f32(&wa))?;
        let wb_d = env.stream.clone_htod(&to_f32(&wb))?;
        let dy_d = env.stream.clone_htod(&to_f32(&dy))?;
        let mut y_d = env.alloc_f32(n * d)?;
        let mut dx_d = env.alloc_f32(n * d)?;
        let mut dma_d = env.alloc_f32(n * d)?;
        let mut dmb_d = env.alloc_f32(n * d)?;
        let mut dgate_d = env.alloc_f32(d)?;
        let mut dwa_d = env.alloc_f32(d)?;
        let mut dwb_d = env.alloc_f32(d)?;

        bank.read_gate_blend_fwd(
            env, &x_d, &ma_d, &mb_d, &gate_d, &wa_d, &wb_d, &mut y_d, n, d,
        )?;
        bank.read_gate_blend_bwd(
            env,
            &dy_d,
            &ma_d,
            &mb_d,
            &gate_d,
            &wa_d,
            &wb_d,
            &mut dx_d,
            &mut dma_d,
            &mut dmb_d,
            &mut dgate_d,
            &mut dwa_d,
            &mut dwb_d,
            n,
            d,
        )?;
        env.sync()?;

        let fwd_err = max_abs_err(&env.stream.clone_dtoh(&y_d)?, &y_cpu);
        let dx_fd = numeric_grad(&x, |p| {
            dot_f64(
                &cpu_ref::read_gate_blend_fwd_cpu(p, &ma, &mb, &gate, &wa, &wb, n, d),
                &dy,
            )
        });
        let dma_fd = numeric_grad(&ma, |p| {
            dot_f64(
                &cpu_ref::read_gate_blend_fwd_cpu(&x, p, &mb, &gate, &wa, &wb, n, d),
                &dy,
            )
        });
        let dmb_fd = numeric_grad(&mb, |p| {
            dot_f64(
                &cpu_ref::read_gate_blend_fwd_cpu(&x, &ma, p, &gate, &wa, &wb, n, d),
                &dy,
            )
        });
        let dgate_fd = numeric_grad(&gate, |p| {
            dot_f64(
                &cpu_ref::read_gate_blend_fwd_cpu(&x, &ma, &mb, p, &wa, &wb, n, d),
                &dy,
            )
        });
        let dwa_fd = numeric_grad(&wa, |p| {
            dot_f64(
                &cpu_ref::read_gate_blend_fwd_cpu(&x, &ma, &mb, &gate, p, &wb, n, d),
                &dy,
            )
        });
        let dwb_fd = numeric_grad(&wb, |p| {
            dot_f64(
                &cpu_ref::read_gate_blend_fwd_cpu(&x, &ma, &mb, &gate, &wa, p, n, d),
                &dy,
            )
        });
        push_check(
            &mut results,
            "read_gate_blend",
            "dx",
            fwd_err,
            &env.stream.clone_dtoh(&dx_d)?,
            &dx_fd,
        );
        push_check(
            &mut results,
            "read_gate_blend",
            "dma",
            fwd_err,
            &env.stream.clone_dtoh(&dma_d)?,
            &dma_fd,
        );
        push_check(
            &mut results,
            "read_gate_blend",
            "dmb",
            fwd_err,
            &env.stream.clone_dtoh(&dmb_d)?,
            &dmb_fd,
        );
        push_check(
            &mut results,
            "read_gate_blend",
            "dgate",
            fwd_err,
            &env.stream.clone_dtoh(&dgate_d)?,
            &dgate_fd,
        );
        push_check(
            &mut results,
            "read_gate_blend",
            "dwa",
            fwd_err,
            &env.stream.clone_dtoh(&dwa_d)?,
            &dwa_fd,
        );
        push_check(
            &mut results,
            "read_gate_blend",
            "dwb",
            fwd_err,
            &env.stream.clone_dtoh(&dwb_d)?,
            &dwb_fd,
        );
    }

    // 7. Flash-Style Tiled Causal GQA Attention (tests T > TILE_N=32 so multi-tile streaming is exercised!)
    {
        let (b, t, hq, hkv, dh) = (1, 40, 4, 2, 16);
        let scale = 1.0 / (dh as f64).sqrt();
        let causal = true;
        let q = det_vec(b * t * hq * dh, 701, 0.5);
        let k = det_vec(b * t * hkv * dh, 702, 0.5);
        let v = det_vec(b * t * hkv * dh, 703, 0.5);
        let do_ = det_vec(b * t * hq * dh, 704, 0.5);
        let o_cpu = cpu_ref::attn_fwd_cpu(&q, &k, &v, b, t, hq, hkv, dh, scale, causal);

        let q_d = env.stream.clone_htod(&to_f32(&q))?;
        let k_d = env.stream.clone_htod(&to_f32(&k))?;
        let v_d = env.stream.clone_htod(&to_f32(&v))?;
        let do_d = env.stream.clone_htod(&to_f32(&do_))?;
        let mut o_d = env.alloc_f32(q.len())?;
        let mut lse_d = env.alloc_f32(b * hq * t)?;
        let mut d_scratch = env.alloc_f32(b * hq * t)?;
        let mut dq_d = env.alloc_f32(q.len())?;
        let mut dk_d = env.alloc_f32(k.len())?;
        let mut dv_d = env.alloc_f32(v.len())?;

        bank.flash_attn_fwd(
            env,
            &q_d,
            &k_d,
            &v_d,
            &mut o_d,
            &mut lse_d,
            None,
            b,
            t,
            hq,
            hkv,
            dh,
            scale as f32,
            causal,
            0,
        )?;
        bank.flash_attn_bwd(
            env,
            &q_d,
            &k_d,
            &v_d,
            &o_d,
            &do_d,
            &lse_d,
            &mut d_scratch,
            &mut dq_d,
            &mut dk_d,
            &mut dv_d,
            b,
            t,
            hq,
            hkv,
            dh,
            scale as f32,
            causal,
        )?;
        env.sync()?;

        let fwd_err = max_abs_err(&env.stream.clone_dtoh(&o_d)?, &o_cpu);
        let dq_gpu = env.stream.clone_dtoh(&dq_d)?;
        let dk_gpu = env.stream.clone_dtoh(&dk_d)?;
        let dv_gpu = env.stream.clone_dtoh(&dv_d)?;

        // Check a smaller exact multi-tile slice or full tensor — T=40, Hq=4, Dh=16 has 2560 Q elems;
        // check 64 strided indices across both tiles (0..32 and 32..40) for fast exact FD!
        let mut dq_sub_gpu = Vec::new();
        let mut dq_sub_fd = Vec::new();
        let mut qp = q.clone();
        for idx in (0..q.len()).step_by(37) {
            let orig = qp[idx];
            qp[idx] = orig + FD_EPS;
            let fp = dot_f64(
                &cpu_ref::attn_fwd_cpu(&qp, &k, &v, b, t, hq, hkv, dh, scale, causal),
                &do_,
            );
            qp[idx] = orig - FD_EPS;
            let fm = dot_f64(
                &cpu_ref::attn_fwd_cpu(&qp, &k, &v, b, t, hq, hkv, dh, scale, causal),
                &do_,
            );
            qp[idx] = orig;
            dq_sub_gpu.push(dq_gpu[idx]);
            dq_sub_fd.push((fp - fm) / (2.0 * FD_EPS));
        }

        let mut dk_sub_gpu = Vec::new();
        let mut dk_sub_fd = Vec::new();
        let mut kp = k.clone();
        for idx in (0..k.len()).step_by(19) {
            let orig = kp[idx];
            kp[idx] = orig + FD_EPS;
            let fp = dot_f64(
                &cpu_ref::attn_fwd_cpu(&q, &kp, &v, b, t, hq, hkv, dh, scale, causal),
                &do_,
            );
            kp[idx] = orig - FD_EPS;
            let fm = dot_f64(
                &cpu_ref::attn_fwd_cpu(&q, &kp, &v, b, t, hq, hkv, dh, scale, causal),
                &do_,
            );
            kp[idx] = orig;
            dk_sub_gpu.push(dk_gpu[idx]);
            dk_sub_fd.push((fp - fm) / (2.0 * FD_EPS));
        }

        let mut dv_sub_gpu = Vec::new();
        let mut dv_sub_fd = Vec::new();
        let mut vp = v.clone();
        for idx in (0..v.len()).step_by(19) {
            let orig = vp[idx];
            vp[idx] = orig + FD_EPS;
            let fp = dot_f64(
                &cpu_ref::attn_fwd_cpu(&q, &k, &vp, b, t, hq, hkv, dh, scale, causal),
                &do_,
            );
            vp[idx] = orig - FD_EPS;
            let fm = dot_f64(
                &cpu_ref::attn_fwd_cpu(&q, &k, &vp, b, t, hq, hkv, dh, scale, causal),
                &do_,
            );
            vp[idx] = orig;
            dv_sub_gpu.push(dv_gpu[idx]);
            dv_sub_fd.push((fp - fm) / (2.0 * FD_EPS));
        }

        push_check(
            &mut results,
            "flash_attn_gqa_causal",
            "dQ",
            fwd_err,
            &dq_sub_gpu,
            &dq_sub_fd,
        );
        push_check(
            &mut results,
            "flash_attn_gqa_causal",
            "dK",
            fwd_err,
            &dk_sub_gpu,
            &dk_sub_fd,
        );
        push_check(
            &mut results,
            "flash_attn_gqa_causal",
            "dV",
            fwd_err,
            &dv_sub_gpu,
            &dv_sub_fd,
        );

        // 7b. Tensor-Core chunked-batch Causal GQA Attention (strict FP32 check)
        let mut o_tc = env.alloc_f32(q.len())?;
        let mut dq_tc = env.alloc_f32(q.len())?;
        let mut dk_tc = env.alloc_f32(k.len())?;
        let mut dv_tc = env.alloc_f32(v.len())?;
        bank.tc_attn_fwd(
            env,
            &q_d,
            &k_d,
            &v_d,
            &mut o_tc,
            None,
            b,
            t,
            hq,
            hkv,
            dh,
            scale as f32,
            causal,
            0,
            true,
        )?;
        bank.tc_attn_bwd(
            env,
            &q_d,
            &k_d,
            &v_d,
            &do_d,
            &mut dq_tc,
            &mut dk_tc,
            &mut dv_tc,
            b,
            t,
            hq,
            hkv,
            dh,
            scale as f32,
            causal,
            true,
        )?;
        env.sync()?;
        let tc_fwd_err = max_abs_err(&env.stream.clone_dtoh(&o_tc)?, &o_cpu);
        let dq_tc_h = env.stream.clone_dtoh(&dq_tc)?;
        let dk_tc_h = env.stream.clone_dtoh(&dk_tc)?;
        let dv_tc_h = env.stream.clone_dtoh(&dv_tc)?;
        let dq_tc_sub: Vec<f32> = (0..q.len()).step_by(37).map(|i| dq_tc_h[i]).collect();
        let dk_tc_sub: Vec<f32> = (0..k.len()).step_by(19).map(|i| dk_tc_h[i]).collect();
        let dv_tc_sub: Vec<f32> = (0..v.len()).step_by(19).map(|i| dv_tc_h[i]).collect();
        push_check(
            &mut results,
            "tc_attn_gqa_causal",
            "dQ",
            tc_fwd_err,
            &dq_tc_sub,
            &dq_sub_fd,
        );
        push_check(
            &mut results,
            "tc_attn_gqa_causal",
            "dK",
            tc_fwd_err,
            &dk_tc_sub,
            &dk_sub_fd,
        );
        push_check(
            &mut results,
            "tc_attn_gqa_causal",
            "dV",
            tc_fwd_err,
            &dv_tc_sub,
            &dv_sub_fd,
        );
    }

    // 8. Chunked Cross-Entropy (including masked ignore_index = -1 row)
    {
        let (c, v) = (6, 64);
        let logits = det_vec(c * v, 801, 1.2);
        let targets = vec![3i32, 0, 63, -1, 17, 42];
        let grad_scale = 0.2f64; // 1 / 5 valid tokens
        let loss_cpu = cpu_ref::ce_loss_cpu(&logits, &targets, c, v) * grad_scale;

        let logits_d = env.stream.clone_htod(&to_f32(&logits))?;
        let targets_d = env.stream.clone_htod(&targets)?;
        let mut losses_d = env.alloc_f32(c)?;
        let mut dlogits_d = env.alloc_f32(c * v)?;

        bank.ce_chunk_fwd_bwd(
            env,
            &logits_d,
            &targets_d,
            &mut losses_d,
            &mut dlogits_d,
            c,
            v,
            grad_scale as f32,
        )?;
        env.sync()?;

        let losses_gpu = env.stream.clone_dtoh(&losses_d)?;
        let loss_gpu: f64 = losses_gpu.iter().map(|&x| x as f64).sum::<f64>() * grad_scale;
        let fwd_err = (loss_gpu - loss_cpu).abs();
        let dlogits_gpu = env.stream.clone_dtoh(&dlogits_d)?;
        let dlogits_fd = numeric_grad(&logits, |lp| {
            cpu_ref::ce_loss_cpu(lp, &targets, c, v) * grad_scale
        });
        push_check(
            &mut results,
            "ce_chunked",
            "dlogits",
            fwd_err,
            &dlogits_gpu,
            &dlogits_fd,
        );
    }

    // 9. Per-Pass LoRA (r=16)
    {
        let (n, d_in, r, d_out) = (6, 24, 16, 20);
        let scale = 1.0 / 16.0;
        let x = det_vec(n * d_in, 901, 0.8);
        let a = det_vec(d_in * r, 902, 0.5);
        let b = det_vec(r * d_out, 903, 0.5);
        let dy = det_vec(n * d_out, 904, 1.0);
        let y_cpu = cpu_ref::lora_fwd_cpu(&x, &a, &b, n, d_in, r, d_out, scale);

        let x_d = env.stream.clone_htod(&to_f32(&x))?;
        let a_d = env.stream.clone_htod(&to_f32(&a))?;
        let b_d = env.stream.clone_htod(&to_f32(&b))?;
        let dy_d = env.stream.clone_htod(&to_f32(&dy))?;
        let mut tmp_r = env.alloc_f32(n * r)?;
        let mut dtmp_r = env.alloc_f32(n * r)?;
        let mut y_d = env.alloc_f32(n * d_out)?;
        let mut dx_d = env.alloc_f32(n * d_in)?;
        let mut da_d = env.alloc_f32(d_in * r)?;
        let mut db_d = env.alloc_f32(r * d_out)?;

        bank.lora_fwd_f32(
            env,
            &x_d,
            &a_d,
            &b_d,
            &mut tmp_r,
            &mut y_d,
            n,
            d_in,
            r,
            d_out,
            scale as f32,
            false,
            true,
        )?;
        bank.lora_bwd_f32(
            env,
            &dy_d,
            &x_d,
            &a_d,
            &b_d,
            &tmp_r,
            &mut dtmp_r,
            &mut dx_d,
            &mut da_d,
            &mut db_d,
            n,
            d_in,
            r,
            d_out,
            scale as f32,
            true,
        )?;
        env.sync()?;

        let fwd_err = max_abs_err(&env.stream.clone_dtoh(&y_d)?, &y_cpu);
        let dx_fd = numeric_grad(&x, |p| {
            dot_f64(
                &cpu_ref::lora_fwd_cpu(p, &a, &b, n, d_in, r, d_out, scale),
                &dy,
            )
        });
        let da_fd = numeric_grad(&a, |p| {
            dot_f64(
                &cpu_ref::lora_fwd_cpu(&x, p, &b, n, d_in, r, d_out, scale),
                &dy,
            )
        });
        let db_fd = numeric_grad(&b, |p| {
            dot_f64(
                &cpu_ref::lora_fwd_cpu(&x, &a, p, n, d_in, r, d_out, scale),
                &dy,
            )
        });
        push_check(
            &mut results,
            "lora_r16",
            "dx",
            fwd_err,
            &env.stream.clone_dtoh(&dx_d)?,
            &dx_fd,
        );
        push_check(
            &mut results,
            "lora_r16",
            "dA",
            fwd_err,
            &env.stream.clone_dtoh(&da_d)?,
            &da_fd,
        );
        push_check(
            &mut results,
            "lora_r16",
            "dB",
            fwd_err,
            &env.stream.clone_dtoh(&db_d)?,
            &db_fd,
        );
    }

    // 10. Embedding CSR deterministic fwd/bwd
    {
        let (v, d) = (16, 12);
        let tokens = vec![3i32, 7, 3, 0, 15, 7, 3, 2];
        let n = tokens.len();
        let table = det_vec(v * d, 1001, 1.0);
        let dy = det_vec(n * d, 1002, 1.0);
        let y_cpu = cpu_ref::embedding_fwd_cpu(&table, &tokens, d, v);

        let table_d = env.stream.clone_htod(&to_f32(&table))?;
        let tokens_d = env.stream.clone_htod(&tokens)?;
        let dy_d = env.stream.clone_htod(&to_f32(&dy))?;
        let mut y_d = env.alloc_f32(n * d)?;
        let mut dtable_d = env.alloc_f32(v * d)?;
        let csr = EmbeddingCsr::build(env, &tokens, v)?;

        bank.embedding_fwd(env, &table_d, &tokens_d, &mut y_d, n, d, v)?;
        bank.embedding_bwd_csr(env, &dy_d, &csr, &mut dtable_d, d)?;
        env.sync()?;

        let fwd_err = max_abs_err(&env.stream.clone_dtoh(&y_d)?, &y_cpu);
        let dtable_fd = numeric_grad(&table, |p| {
            dot_f64(&cpu_ref::embedding_fwd_cpu(p, &tokens, d, v), &dy)
        });
        push_check(
            &mut results,
            "embedding_csr",
            "dtable",
            fwd_err,
            &env.stream.clone_dtoh(&dtable_d)?,
            &dtable_fd,
        );
    }

    // 11. Fused AdamW vs CPU f64 reference
    {
        let n = 256;
        let mut p_cpu = det_vec(n, 1101, 1.0);
        let g_cpu = det_vec(n, 1102, 0.2);
        let mut m_cpu = det_vec(n, 1103, 0.05);
        let mut v_cpu: Vec<f64> = det_vec(n, 1104, 0.05)
            .into_iter()
            .map(|x| x.abs() + 1e-4)
            .collect();

        let mut p_d = env.stream.clone_htod(&to_f32(&p_cpu))?;
        let g_d = env.stream.clone_htod(&to_f32(&g_cpu))?;
        let mut m_d = env.stream.clone_htod(&to_f32(&m_cpu))?;
        let mut v_d = env.stream.clone_htod(&to_f32(&v_cpu))?;

        for step in 1..=3 {
            cpu_ref::adamw_step_cpu(
                &mut p_cpu, &g_cpu, &mut m_cpu, &mut v_cpu, 3e-4, 0.9, 0.95, 1e-8, 0.1, step, 0.85,
            );
            bank.adamw_step(
                env, &mut p_d, &g_d, &mut m_d, &mut v_d, n, 3e-4, 0.9, 0.95, 1e-8, 0.1, step, 0.85,
            )?;
        }
        env.sync()?;
        let p_gpu = env.stream.clone_dtoh(&p_d)?;
        let err = max_abs_err(&p_gpu, &p_cpu);
        let (max_rel, l2_rel) = compare_grad(&p_gpu, &p_cpu);
        results.push(KernelCheckResult {
            kernel: "adamw_fused".to_string(),
            tensor: "param_after_3_steps".to_string(),
            fwd_max_abs_err: err,
            grad_max_rel_err: max_rel,
            grad_l2_rel_err: l2_rel,
            passed: err < 1e-5 && max_rel < 1e-4,
        });
    }

    let passed_checks = results.iter().filter(|r| r.passed).count();
    let total_checks = results.len();
    Ok(GradCheckReport {
        tolerance: GRADCHECK_REL_TOL,
        total_checks,
        passed_checks,
        all_passed: passed_checks == total_checks,
        results,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use half::bf16;
    use std::time::Instant;

    fn to_bf16(v: &[f64]) -> Vec<bf16> {
        v.iter().map(|&x| bf16::from_f32(x as f32)).collect()
    }

    fn bf16_to_f64(v: &[bf16]) -> Vec<f64> {
        v.iter().map(|&x| x.to_f32() as f64).collect()
    }

    fn bf16_to_f32(v: &[bf16]) -> Vec<f32> {
        v.iter().map(|&x| x.to_f32()).collect()
    }

    fn max_abs_err_bf16(a_bf16: &[bf16], b_f64: &[f64]) -> f64 {
        a_bf16
            .iter()
            .zip(b_f64.iter())
            .map(|(&x, &y)| (x.to_f32() as f64 - y).abs())
            .fold(0.0f64, f64::max)
    }

    #[test]
    fn test_all_kernels_finite_difference() {
        let env = CudaEnv::new(0).expect("CUDA init");
        let bank = KernelBank::new(&env).expect("NVRTC compile");
        let report = run_all_gradchecks(&env, &bank).expect("gradcheck run");
        for r in &report.results {
            assert!(
                r.passed,
                "FAIL {}:{} fwd_err={:.3e} max_rel={:.3e} l2_rel={:.3e}",
                r.kernel, r.tensor, r.fwd_max_abs_err, r.grad_max_rel_err, r.grad_l2_rel_err
            );
        }
    }

    #[test]
    fn test_bf16_elementwise_and_norm_gradchecks() {
        let env = CudaEnv::new(0).expect("CUDA init");
        let bank = KernelBank::new(&env).expect("NVRTC compile");

        // BF16 has 7-bit mantissa (~3.9e-3 step); allow 2e-2 abs/l2_rel for BF16 activation grads
        // and tight 5e-3 for FP32 parameter grads.

        // 1. RMSNorm BF16
        {
            let (n, d) = (6, 32);
            let eps = 1e-6;
            let x_bf = to_bf16(&det_vec(n * d, 2101, 1.0));
            let x_q = bf16_to_f64(&x_bf);
            let w = det_vec(d, 2102, 1.0);
            let dy_bf = to_bf16(&det_vec(n * d, 2103, 1.0));
            let dy_q = bf16_to_f64(&dy_bf);
            let y_cpu = cpu_ref::rmsnorm_fwd_cpu(&x_q, &w, n, d, eps);

            let x_d = env.stream.clone_htod(&x_bf).unwrap();
            let w_d = env.stream.clone_htod(&to_f32(&w)).unwrap();
            let dy_d = env.stream.clone_htod(&dy_bf).unwrap();
            let mut y_d = env.alloc_bf16(n * d).unwrap();
            let mut r_d = env.alloc_f32(n).unwrap();
            let mut dx_d = env.alloc_bf16(n * d).unwrap();
            let mut dw_d = env.alloc_f32(d).unwrap();

            bank.rmsnorm_fwd_bf16(&env, &x_d, &w_d, &mut y_d, &mut r_d, n, d, eps as f32)
                .unwrap();
            bank.rmsnorm_bwd_bf16(&env, &dy_d, &x_d, &w_d, &r_d, &mut dx_d, &mut dw_d, n, d)
                .unwrap();
            env.sync().unwrap();

            let fwd_err = max_abs_err_bf16(&env.stream.clone_dtoh(&y_d).unwrap(), &y_cpu);
            let dx_gpu = bf16_to_f32(&env.stream.clone_dtoh(&dx_d).unwrap());
            let dw_gpu = env.stream.clone_dtoh(&dw_d).unwrap();
            let dx_fd = numeric_grad(&x_q, |xp| {
                dot_f64(&cpu_ref::rmsnorm_fwd_cpu(xp, &w, n, d, eps), &dy_q)
            });
            let dw_fd = numeric_grad(&w, |wp| {
                dot_f64(&cpu_ref::rmsnorm_fwd_cpu(&x_q, wp, n, d, eps), &dy_q)
            });
            let (_, dx_l2) = compare_grad(&dx_gpu, &dx_fd);
            let (_, dw_l2) = compare_grad(&dw_gpu, &dw_fd);
            println!(
                "[BF16 gradcheck] rmsnorm_bf16: fwd_max_abs={fwd_err:.3e} dx_l2={dx_l2:.3e} dw_l2={dw_l2:.3e}"
            );
            assert!(fwd_err < 2e-2 && dx_l2 < 1e-2 && dw_l2 < 1e-3);
        }

        // 2. Sandwich Residual + RMSNorm BF16 (fwd + fused bwd)
        {
            let (n, d) = (5, 32);
            let scale = 0.25;
            let eps = 1e-6;
            let res_bf = to_bf16(&det_vec(n * d, 2201, 1.0));
            let br_bf = to_bf16(&det_vec(n * d, 2202, 1.0));
            let res_q = bf16_to_f64(&res_bf);
            let br_q = bf16_to_f64(&br_bf);
            let w = det_vec(d, 2203, 1.0);
            let dy_bf = to_bf16(&det_vec(n * d, 2204, 1.0));
            let dy_q = bf16_to_f64(&dy_bf);
            let y_cpu = cpu_ref::sandwich_res_rmsnorm_fwd_cpu(&res_q, &br_q, &w, n, d, scale, eps);

            let res_d = env.stream.clone_htod(&res_bf).unwrap();
            let br_d = env.stream.clone_htod(&br_bf).unwrap();
            let w_d = env.stream.clone_htod(&to_f32(&w)).unwrap();
            let dy_d = env.stream.clone_htod(&dy_bf).unwrap();
            let mut z_d = env.alloc_bf16(n * d).unwrap();
            let mut y_d = env.alloc_bf16(n * d).unwrap();
            let mut r_d = env.alloc_f32(n).unwrap();
            let mut dres_d = env.alloc_bf16(n * d).unwrap();
            let mut dbr_d = env.alloc_bf16(n * d).unwrap();
            let mut dw_d = env.alloc_f32(d).unwrap();

            bank.sandwich_res_rmsnorm_fwd_bf16(
                &env,
                &res_d,
                &br_d,
                &w_d,
                &mut z_d,
                &mut y_d,
                &mut r_d,
                n,
                d,
                scale as f32,
                eps as f32,
            )
            .unwrap();
            bank.sandwich_res_rmsnorm_bwd_bf16(
                &env,
                &dy_d,
                &z_d,
                &w_d,
                &r_d,
                &mut dres_d,
                &mut dbr_d,
                &mut dw_d,
                n,
                d,
                scale as f32,
            )
            .unwrap();
            env.sync().unwrap();

            let fwd_err = max_abs_err_bf16(&env.stream.clone_dtoh(&y_d).unwrap(), &y_cpu);
            let dres_gpu = bf16_to_f32(&env.stream.clone_dtoh(&dres_d).unwrap());
            let dbr_gpu = bf16_to_f32(&env.stream.clone_dtoh(&dbr_d).unwrap());
            let dw_gpu = env.stream.clone_dtoh(&dw_d).unwrap();
            let dres_fd = numeric_grad(&res_q, |rp| {
                dot_f64(
                    &cpu_ref::sandwich_res_rmsnorm_fwd_cpu(rp, &br_q, &w, n, d, scale, eps),
                    &dy_q,
                )
            });
            let dbr_fd = numeric_grad(&br_q, |bp| {
                dot_f64(
                    &cpu_ref::sandwich_res_rmsnorm_fwd_cpu(&res_q, bp, &w, n, d, scale, eps),
                    &dy_q,
                )
            });
            let dw_fd = numeric_grad(&w, |wp| {
                dot_f64(
                    &cpu_ref::sandwich_res_rmsnorm_fwd_cpu(&res_q, &br_q, wp, n, d, scale, eps),
                    &dy_q,
                )
            });
            let (_, dres_l2) = compare_grad(&dres_gpu, &dres_fd);
            let (_, dbr_l2) = compare_grad(&dbr_gpu, &dbr_fd);
            let (_, dw_l2) = compare_grad(&dw_gpu, &dw_fd);
            println!(
                "[BF16 gradcheck] sandwich_rmsnorm_bf16: fwd_max_abs={fwd_err:.3e} dres_l2={dres_l2:.3e} dbr_l2={dbr_l2:.3e} dw_l2={dw_l2:.3e}"
            );
            assert!(fwd_err < 2e-2 && dres_l2 < 1.5e-2 && dbr_l2 < 1.5e-2 && dw_l2 < 5e-3);
        }

        // 3. RoPE with pos_offset (FP32 and BF16)
        {
            let (b, t, h, dh) = (2, 7, 4, 16);
            let theta = 50000.0;
            let pos_offset = 13usize;
            let x = det_vec(b * t * h * dh, 2301, 1.0);
            let dy = det_vec(b * t * h * dh, 2302, 1.0);
            let y_cpu = cpu_ref::rope_fwd_offset_cpu(&x, b, t, h, dh, theta, pos_offset);
            let dx_fd = numeric_grad(&x, |xp| {
                dot_f64(
                    &cpu_ref::rope_fwd_offset_cpu(xp, b, t, h, dh, theta, pos_offset),
                    &dy,
                )
            });

            // FP32 offset
            let x_d = env.stream.clone_htod(&to_f32(&x)).unwrap();
            let dy_d = env.stream.clone_htod(&to_f32(&dy)).unwrap();
            let mut y_d = env.alloc_f32(x.len()).unwrap();
            let mut dx_d = env.alloc_f32(x.len()).unwrap();
            bank.rope_f32_offset(
                &env,
                &x_d,
                &mut y_d,
                b,
                t,
                h,
                dh,
                theta as f32,
                pos_offset,
                false,
            )
            .unwrap();
            bank.rope_f32_offset(
                &env,
                &dy_d,
                &mut dx_d,
                b,
                t,
                h,
                dh,
                theta as f32,
                pos_offset,
                true,
            )
            .unwrap();
            env.sync().unwrap();
            let f32_fwd_err = max_abs_err(&env.stream.clone_dtoh(&y_d).unwrap(), &y_cpu);
            let (_, f32_dx_l2) = compare_grad(&env.stream.clone_dtoh(&dx_d).unwrap(), &dx_fd);
            assert!(f32_fwd_err < 1e-5 && f32_dx_l2 < 1e-5);

            // BF16 offset
            let x_bf = to_bf16(&x);
            let dy_bf = to_bf16(&dy);
            let x_q = bf16_to_f64(&x_bf);
            let dy_q = bf16_to_f64(&dy_bf);
            let y_cpu_q = cpu_ref::rope_fwd_offset_cpu(&x_q, b, t, h, dh, theta, pos_offset);
            let dx_fd_q = numeric_grad(&x_q, |xp| {
                dot_f64(
                    &cpu_ref::rope_fwd_offset_cpu(xp, b, t, h, dh, theta, pos_offset),
                    &dy_q,
                )
            });
            let xb_d = env.stream.clone_htod(&x_bf).unwrap();
            let dyb_d = env.stream.clone_htod(&dy_bf).unwrap();
            let mut yb_d = env.alloc_bf16(x.len()).unwrap();
            let mut dxb_d = env.alloc_bf16(x.len()).unwrap();
            bank.rope_bf16_offset(
                &env,
                &xb_d,
                &mut yb_d,
                b,
                t,
                h,
                dh,
                theta as f32,
                pos_offset,
                false,
            )
            .unwrap();
            bank.rope_bf16_offset(
                &env,
                &dyb_d,
                &mut dxb_d,
                b,
                t,
                h,
                dh,
                theta as f32,
                pos_offset,
                true,
            )
            .unwrap();
            env.sync().unwrap();
            let bf_fwd_err = max_abs_err_bf16(&env.stream.clone_dtoh(&yb_d).unwrap(), &y_cpu_q);
            let (_, bf_dx_l2) = compare_grad(
                &bf16_to_f32(&env.stream.clone_dtoh(&dxb_d).unwrap()),
                &dx_fd_q,
            );
            println!(
                "[BF16 gradcheck] rope_offset (pos={pos_offset}): f32_err={f32_fwd_err:.3e} bf16_fwd={bf_fwd_err:.3e} bf16_dx_l2={bf_dx_l2:.3e}"
            );
            assert!(bf_fwd_err < 1e-2 && bf_dx_l2 < 1e-2);
        }

        // 4. SwiGLU BF16
        {
            let n = 128;
            let u_bf = to_bf16(&det_vec(n, 2401, 1.5));
            let v_bf = to_bf16(&det_vec(n, 2402, 1.5));
            let dy_bf = to_bf16(&det_vec(n, 2403, 1.0));
            let (u_q, v_q, dy_q) = (bf16_to_f64(&u_bf), bf16_to_f64(&v_bf), bf16_to_f64(&dy_bf));
            let y_cpu = cpu_ref::swiglu_fwd_cpu(&u_q, &v_q);

            let u_d = env.stream.clone_htod(&u_bf).unwrap();
            let v_d = env.stream.clone_htod(&v_bf).unwrap();
            let dy_d = env.stream.clone_htod(&dy_bf).unwrap();
            let mut y_d = env.alloc_bf16(n).unwrap();
            let mut du_d = env.alloc_bf16(n).unwrap();
            let mut dv_d = env.alloc_bf16(n).unwrap();
            bank.swiglu_fwd_bf16(&env, &u_d, &v_d, &mut y_d, n).unwrap();
            bank.swiglu_bwd_bf16(&env, &dy_d, &u_d, &v_d, &mut du_d, &mut dv_d, n)
                .unwrap();
            env.sync().unwrap();

            let fwd_err = max_abs_err_bf16(&env.stream.clone_dtoh(&y_d).unwrap(), &y_cpu);
            let du_fd = numeric_grad(&u_q, |up| {
                dot_f64(&cpu_ref::swiglu_fwd_cpu(up, &v_q), &dy_q)
            });
            let dv_fd = numeric_grad(&v_q, |vp| {
                dot_f64(&cpu_ref::swiglu_fwd_cpu(&u_q, vp), &dy_q)
            });
            let (_, du_l2) =
                compare_grad(&bf16_to_f32(&env.stream.clone_dtoh(&du_d).unwrap()), &du_fd);
            let (_, dv_l2) =
                compare_grad(&bf16_to_f32(&env.stream.clone_dtoh(&dv_d).unwrap()), &dv_fd);
            println!(
                "[BF16 gradcheck] swiglu_bf16: fwd_max_abs={fwd_err:.3e} du_l2={du_l2:.3e} dv_l2={dv_l2:.3e}"
            );
            assert!(fwd_err < 1e-2 && du_l2 < 1e-2 && dv_l2 < 1e-2);
        }

        // 5. Write Gate BF16 (scalar beta_dim=1 and vector beta_dim=D)
        for &beta_dim in &[1usize, 24usize] {
            let (n, d) = (6, 24);
            let x0_bf = to_bf16(&det_vec(n * d, 2501 + beta_dim as u64, 1.0));
            let h1_bf = to_bf16(&det_vec(n * d, 2502 + beta_dim as u64, 1.0));
            let z_bf = to_bf16(&det_vec(n * beta_dim, 2503 + beta_dim as u64, 1.0));
            let dy_bf = to_bf16(&det_vec(n * d, 2504 + beta_dim as u64, 1.0));
            let (x0_q, h1_q, z_q, dy_q) = (
                bf16_to_f64(&x0_bf),
                bf16_to_f64(&h1_bf),
                bf16_to_f64(&z_bf),
                bf16_to_f64(&dy_bf),
            );
            let y_cpu = cpu_ref::write_gate_fwd_cpu(&x0_q, &h1_q, &z_q, n, d, beta_dim);

            let x0_d = env.stream.clone_htod(&x0_bf).unwrap();
            let h1_d = env.stream.clone_htod(&h1_bf).unwrap();
            let z_d = env.stream.clone_htod(&z_bf).unwrap();
            let dy_d = env.stream.clone_htod(&dy_bf).unwrap();
            let mut y_d = env.alloc_bf16(n * d).unwrap();
            let mut dx0_d = env.alloc_bf16(n * d).unwrap();
            let mut dh1_d = env.alloc_bf16(n * d).unwrap();
            let mut dz_d = env.alloc_bf16(n * beta_dim).unwrap();
            bank.write_gate_fwd_bf16(&env, &x0_d, &h1_d, &z_d, &mut y_d, n, d, beta_dim)
                .unwrap();
            bank.write_gate_bwd_bf16(
                &env, &dy_d, &x0_d, &h1_d, &z_d, &mut dx0_d, &mut dh1_d, &mut dz_d, n, d, beta_dim,
            )
            .unwrap();
            env.sync().unwrap();

            let fwd_err = max_abs_err_bf16(&env.stream.clone_dtoh(&y_d).unwrap(), &y_cpu);
            let dx0_fd = numeric_grad(&x0_q, |p| {
                dot_f64(
                    &cpu_ref::write_gate_fwd_cpu(p, &h1_q, &z_q, n, d, beta_dim),
                    &dy_q,
                )
            });
            let dh1_fd = numeric_grad(&h1_q, |p| {
                dot_f64(
                    &cpu_ref::write_gate_fwd_cpu(&x0_q, p, &z_q, n, d, beta_dim),
                    &dy_q,
                )
            });
            let dz_fd = numeric_grad(&z_q, |p| {
                dot_f64(
                    &cpu_ref::write_gate_fwd_cpu(&x0_q, &h1_q, p, n, d, beta_dim),
                    &dy_q,
                )
            });
            let (_, dx0_l2) = compare_grad(
                &bf16_to_f32(&env.stream.clone_dtoh(&dx0_d).unwrap()),
                &dx0_fd,
            );
            let (_, dh1_l2) = compare_grad(
                &bf16_to_f32(&env.stream.clone_dtoh(&dh1_d).unwrap()),
                &dh1_fd,
            );
            let (_, dz_l2) =
                compare_grad(&bf16_to_f32(&env.stream.clone_dtoh(&dz_d).unwrap()), &dz_fd);
            println!(
                "[BF16 gradcheck] write_gate_bf16(bd={beta_dim}): fwd={fwd_err:.3e} dx0_l2={dx0_l2:.3e} dh1_l2={dh1_l2:.3e} dz_l2={dz_l2:.3e}"
            );
            assert!(fwd_err < 1e-2 && dx0_l2 < 1e-2 && dh1_l2 < 1e-2 && dz_l2 < 1e-2);
        }

        // 6. Read-Gate Blend BF16
        {
            let (n, d) = (6, 24);
            let x_bf = to_bf16(&det_vec(n * d, 2601, 1.0));
            let ma_bf = to_bf16(&det_vec(n * d, 2602, 1.0));
            let mb_bf = to_bf16(&det_vec(n * d, 2603, 1.0));
            let (x_q, ma_q, mb_q) = (bf16_to_f64(&x_bf), bf16_to_f64(&ma_bf), bf16_to_f64(&mb_bf));
            let gate = det_vec(d, 2604, 0.5);
            let wa = det_vec(d, 2605, 0.8);
            let wb = det_vec(d, 2606, 0.8);
            let dy_bf = to_bf16(&det_vec(n * d, 2607, 1.0));
            let dy_q = bf16_to_f64(&dy_bf);
            let y_cpu = cpu_ref::read_gate_blend_fwd_cpu(&x_q, &ma_q, &mb_q, &gate, &wa, &wb, n, d);

            let x_d = env.stream.clone_htod(&x_bf).unwrap();
            let ma_d = env.stream.clone_htod(&ma_bf).unwrap();
            let mb_d = env.stream.clone_htod(&mb_bf).unwrap();
            let gate_d = env.stream.clone_htod(&to_f32(&gate)).unwrap();
            let wa_d = env.stream.clone_htod(&to_f32(&wa)).unwrap();
            let wb_d = env.stream.clone_htod(&to_f32(&wb)).unwrap();
            let dy_d = env.stream.clone_htod(&dy_bf).unwrap();
            let mut y_d = env.alloc_bf16(n * d).unwrap();
            let mut dx_d = env.alloc_bf16(n * d).unwrap();
            let mut dma_d = env.alloc_bf16(n * d).unwrap();
            let mut dmb_d = env.alloc_bf16(n * d).unwrap();
            let mut dgate_d = env.alloc_f32(d).unwrap();
            let mut dwa_d = env.alloc_f32(d).unwrap();
            let mut dwb_d = env.alloc_f32(d).unwrap();

            bank.read_gate_blend_fwd_bf16(
                &env, &x_d, &ma_d, &mb_d, &gate_d, &wa_d, &wb_d, &mut y_d, n, d,
            )
            .unwrap();
            bank.read_gate_blend_bwd_bf16(
                &env,
                &dy_d,
                &ma_d,
                &mb_d,
                &gate_d,
                &wa_d,
                &wb_d,
                &mut dx_d,
                &mut dma_d,
                &mut dmb_d,
                &mut dgate_d,
                &mut dwa_d,
                &mut dwb_d,
                n,
                d,
            )
            .unwrap();
            env.sync().unwrap();

            let fwd_err = max_abs_err_bf16(&env.stream.clone_dtoh(&y_d).unwrap(), &y_cpu);
            let dx_fd = numeric_grad(&x_q, |p| {
                dot_f64(
                    &cpu_ref::read_gate_blend_fwd_cpu(p, &ma_q, &mb_q, &gate, &wa, &wb, n, d),
                    &dy_q,
                )
            });
            let dma_fd = numeric_grad(&ma_q, |p| {
                dot_f64(
                    &cpu_ref::read_gate_blend_fwd_cpu(&x_q, p, &mb_q, &gate, &wa, &wb, n, d),
                    &dy_q,
                )
            });
            let dmb_fd = numeric_grad(&mb_q, |p| {
                dot_f64(
                    &cpu_ref::read_gate_blend_fwd_cpu(&x_q, &ma_q, p, &gate, &wa, &wb, n, d),
                    &dy_q,
                )
            });
            let dgate_fd = numeric_grad(&gate, |p| {
                dot_f64(
                    &cpu_ref::read_gate_blend_fwd_cpu(&x_q, &ma_q, &mb_q, p, &wa, &wb, n, d),
                    &dy_q,
                )
            });
            let dwa_fd = numeric_grad(&wa, |p| {
                dot_f64(
                    &cpu_ref::read_gate_blend_fwd_cpu(&x_q, &ma_q, &mb_q, &gate, p, &wb, n, d),
                    &dy_q,
                )
            });
            let dwb_fd = numeric_grad(&wb, |p| {
                dot_f64(
                    &cpu_ref::read_gate_blend_fwd_cpu(&x_q, &ma_q, &mb_q, &gate, &wa, p, n, d),
                    &dy_q,
                )
            });
            let (_, dx_l2) =
                compare_grad(&bf16_to_f32(&env.stream.clone_dtoh(&dx_d).unwrap()), &dx_fd);
            let (_, dma_l2) = compare_grad(
                &bf16_to_f32(&env.stream.clone_dtoh(&dma_d).unwrap()),
                &dma_fd,
            );
            let (_, dmb_l2) = compare_grad(
                &bf16_to_f32(&env.stream.clone_dtoh(&dmb_d).unwrap()),
                &dmb_fd,
            );
            let (_, dg_l2) = compare_grad(&env.stream.clone_dtoh(&dgate_d).unwrap(), &dgate_fd);
            let (_, dwa_l2) = compare_grad(&env.stream.clone_dtoh(&dwa_d).unwrap(), &dwa_fd);
            let (_, dwb_l2) = compare_grad(&env.stream.clone_dtoh(&dwb_d).unwrap(), &dwb_fd);
            println!(
                "[BF16 gradcheck] read_gate_blend_bf16: fwd={fwd_err:.3e} dx={dx_l2:.3e} dma={dma_l2:.3e} dmb={dmb_l2:.3e} dg={dg_l2:.3e} dwa={dwa_l2:.3e} dwb={dwb_l2:.3e}"
            );
            assert!(
                fwd_err < 1.5e-2
                    && dx_l2 < 1e-3
                    && dma_l2 < 1e-2
                    && dmb_l2 < 1e-2
                    && dg_l2 < 1e-4
                    && dwa_l2 < 1e-4
                    && dwb_l2 < 1e-4
            );
        }

        // 7. Embedding BF16 fwd + CSR BF16->FP32 bwd
        {
            let (v, d) = (16, 12);
            let tokens = vec![3i32, 7, 3, 0, 15, 7, 3, 2];
            let n = tokens.len();
            let table_bf = to_bf16(&det_vec(v * d, 2701, 1.0));
            let dy_bf = to_bf16(&det_vec(n * d, 2702, 1.0));
            let table_q = bf16_to_f64(&table_bf);
            let dy_q = bf16_to_f64(&dy_bf);
            let y_cpu = cpu_ref::embedding_fwd_cpu(&table_q, &tokens, d, v);

            let table_d = env.stream.clone_htod(&table_bf).unwrap();
            let tokens_d = env.stream.clone_htod(&tokens).unwrap();
            let dy_d = env.stream.clone_htod(&dy_bf).unwrap();
            let mut y_d = env.alloc_bf16(n * d).unwrap();
            let mut dtable_d = env.alloc_f32(v * d).unwrap();
            let csr = EmbeddingCsr::build(&env, &tokens, v).unwrap();

            bank.embedding_fwd_bf16(&env, &table_d, &tokens_d, &mut y_d, n, d, v)
                .unwrap();
            bank.embedding_bwd_bf16_to_f32(&env, &dy_d, &csr, &mut dtable_d, d)
                .unwrap();
            env.sync().unwrap();

            let fwd_err = max_abs_err_bf16(&env.stream.clone_dtoh(&y_d).unwrap(), &y_cpu);
            let dt_fd = numeric_grad(&table_q, |p| {
                dot_f64(&cpu_ref::embedding_fwd_cpu(p, &tokens, d, v), &dy_q)
            });
            let (_, dt_l2) = compare_grad(&env.stream.clone_dtoh(&dtable_d).unwrap(), &dt_fd);
            println!("[BF16 gradcheck] embedding_bf16: fwd={fwd_err:.3e} dtable_l2={dt_l2:.3e}");
            assert!(fwd_err == 0.0 && dt_l2 < 1e-5);
        }

        // 8. Chunked Cross-Entropy BF16 (loss + target_logprobs + dlogits)
        {
            let (c, v) = (6, 64);
            let logits_bf = to_bf16(&det_vec(c * v, 2801, 1.2));
            let logits_q = bf16_to_f64(&logits_bf);
            let targets = vec![3i32, 0, 63, -1, 17, 42];
            let grad_scale = 0.2f64;
            let loss_cpu = cpu_ref::ce_loss_cpu(&logits_q, &targets, c, v) * grad_scale;

            let logits_d = env.stream.clone_htod(&logits_bf).unwrap();
            let targets_d = env.stream.clone_htod(&targets).unwrap();
            let mut losses_d = env.alloc_f32(c).unwrap();
            let mut tlp_d = env.alloc_f32(c).unwrap();
            let mut dlogits_d = env.alloc_bf16(c * v).unwrap();

            bank.ce_chunk_fwd_bwd_bf16(
                &env,
                &logits_d,
                &targets_d,
                &mut losses_d,
                Some(&mut tlp_d),
                &mut dlogits_d,
                c,
                v,
                grad_scale as f32,
            )
            .unwrap();
            env.sync().unwrap();

            let losses_h = env.stream.clone_dtoh(&losses_d).unwrap();
            let tlp_h = env.stream.clone_dtoh(&tlp_d).unwrap();
            for r in 0..c {
                assert!((losses_h[r] + tlp_h[r]).abs() < 1e-6);
            }
            assert_eq!(losses_h[3], 0.0);
            let loss_gpu: f64 = losses_h.iter().map(|&x| x as f64).sum::<f64>() * grad_scale;
            let loss_err = (loss_gpu - loss_cpu).abs();
            let dlogits_fd = numeric_grad(&logits_q, |lp| {
                cpu_ref::ce_loss_cpu(lp, &targets, c, v) * grad_scale
            });
            let (_, dl_l2) = compare_grad(
                &bf16_to_f32(&env.stream.clone_dtoh(&dlogits_d).unwrap()),
                &dlogits_fd,
            );
            println!(
                "[BF16 gradcheck] ce_chunk_bf16: loss_err={loss_err:.3e} dlogits_l2={dl_l2:.3e}"
            );
            assert!(loss_err < 1e-5 && dl_l2 < 1e-2);
        }

        // 9. Fused AdamW BF16 shadow
        {
            let n = 256;
            let mut p_cpu = det_vec(n, 2901, 1.0);
            let g_cpu = det_vec(n, 2902, 0.2);
            let mut m_cpu = det_vec(n, 2903, 0.05);
            let mut v_cpu: Vec<f64> = det_vec(n, 2904, 0.05)
                .into_iter()
                .map(|x| x.abs() + 1e-4)
                .collect();

            let mut p_d = env.stream.clone_htod(&to_f32(&p_cpu)).unwrap();
            let mut p_bf_d = env.alloc_bf16(n).unwrap();
            let g_d = env.stream.clone_htod(&to_f32(&g_cpu)).unwrap();
            let mut m_d = env.stream.clone_htod(&to_f32(&m_cpu)).unwrap();
            let mut v_d = env.stream.clone_htod(&to_f32(&v_cpu)).unwrap();

            for step in 1..=3 {
                cpu_ref::adamw_step_cpu(
                    &mut p_cpu, &g_cpu, &mut m_cpu, &mut v_cpu, 3e-4, 0.9, 0.95, 1e-8, 0.1, step,
                    0.85,
                );
                bank.adamw_fused_bf16_shadow(
                    &env,
                    &mut p_d,
                    &mut p_bf_d,
                    &g_d,
                    &mut m_d,
                    &mut v_d,
                    n,
                    3e-4,
                    0.9,
                    0.95,
                    1e-8,
                    0.1,
                    step,
                    0.85,
                )
                .unwrap();
            }
            env.sync().unwrap();
            let p_gpu = env.stream.clone_dtoh(&p_d).unwrap();
            let p_bf_gpu = env.stream.clone_dtoh(&p_bf_d).unwrap();
            let err = max_abs_err(&p_gpu, &p_cpu);
            // Shadow BF16 must be bit-identical to IEEE RN cast of updated FP32 master param!
            for i in 0..n {
                assert_eq!(
                    p_bf_gpu[i].to_bits(),
                    bf16::from_f32(p_gpu[i]).to_bits(),
                    "adamw shadow mismatch at {i}"
                );
            }
            println!(
                "[BF16 gradcheck] adamw_fused_bf16_shadow: f32_err={err:.3e}, bf16_shadow=BIT-EXACT"
            );
            assert!(err < 1e-5);
        }

        // 10. LoRA BF16 fwd + bwd
        {
            let (n, d_in, r, d_out) = (16, 32, 16, 32);
            let scale = 1.0 / 16.0;
            let x_bf = to_bf16(&det_vec(n * d_in, 2951, 0.8));
            let a_bf = to_bf16(&det_vec(d_in * r, 2952, 0.5));
            let b_bf = to_bf16(&det_vec(r * d_out, 2953, 0.5));
            let dy_bf = to_bf16(&det_vec(n * d_out, 2954, 1.0));
            let (x_q, a_q, b_q, dy_q) = (
                bf16_to_f64(&x_bf),
                bf16_to_f64(&a_bf),
                bf16_to_f64(&b_bf),
                bf16_to_f64(&dy_bf),
            );
            let y_cpu = cpu_ref::lora_fwd_cpu(&x_q, &a_q, &b_q, n, d_in, r, d_out, scale);

            let x_d = env.stream.clone_htod(&x_bf).unwrap();
            let a_d = env.stream.clone_htod(&a_bf).unwrap();
            let b_d = env.stream.clone_htod(&b_bf).unwrap();
            let dy_d = env.stream.clone_htod(&dy_bf).unwrap();
            let mut tmp_r = env.alloc_bf16(n * r).unwrap();
            let mut dtmp_r = env.alloc_bf16(n * r).unwrap();
            let mut y_d = env.alloc_bf16(n * d_out).unwrap();
            let mut dx_d = env.alloc_bf16(n * d_in).unwrap();
            let mut da_d = env.alloc_f32(d_in * r).unwrap();
            let mut db_d = env.alloc_f32(r * d_out).unwrap();

            bank.lora_fwd_bf16(
                &env,
                &x_d,
                &a_d,
                &b_d,
                &mut tmp_r,
                &mut y_d,
                n,
                d_in,
                r,
                d_out,
                scale as f32,
                false,
            )
            .unwrap();
            bank.lora_bwd_bf16(
                &env,
                &dy_d,
                &x_d,
                &a_d,
                &b_d,
                &tmp_r,
                &mut dtmp_r,
                &mut dx_d,
                &mut da_d,
                &mut db_d,
                n,
                d_in,
                r,
                d_out,
                scale as f32,
            )
            .unwrap();
            env.sync().unwrap();

            let fwd_err = max_abs_err_bf16(&env.stream.clone_dtoh(&y_d).unwrap(), &y_cpu);
            let dx_fd = numeric_grad(&x_q, |p| {
                dot_f64(
                    &cpu_ref::lora_fwd_cpu(p, &a_q, &b_q, n, d_in, r, d_out, scale),
                    &dy_q,
                )
            });
            let da_fd = numeric_grad(&a_q, |p| {
                dot_f64(
                    &cpu_ref::lora_fwd_cpu(&x_q, p, &b_q, n, d_in, r, d_out, scale),
                    &dy_q,
                )
            });
            let db_fd = numeric_grad(&b_q, |p| {
                dot_f64(
                    &cpu_ref::lora_fwd_cpu(&x_q, &a_q, p, n, d_in, r, d_out, scale),
                    &dy_q,
                )
            });
            let (_, dx_l2) =
                compare_grad(&bf16_to_f32(&env.stream.clone_dtoh(&dx_d).unwrap()), &dx_fd);
            let (_, da_l2) = compare_grad(&env.stream.clone_dtoh(&da_d).unwrap(), &da_fd);
            let (_, db_l2) = compare_grad(&env.stream.clone_dtoh(&db_d).unwrap(), &db_fd);
            println!(
                "[BF16 gradcheck] lora_bf16: fwd={fwd_err:.3e} dx_l2={dx_l2:.3e} da_l2={da_l2:.3e} db_l2={db_l2:.3e}"
            );
            assert!(fwd_err < 1.5e-2 && dx_l2 < 1.5e-2 && da_l2 < 1e-2 && db_l2 < 1e-2);
        }

        // 11. Utilities: slice_last_token, axpby_bf16, add_bf16, f32<->bf16, bf16_to_f32_accum,
        //     copy_f32_to_bf16_row, add_scalar_bias_bf16, sum_add_scalar_bf16, kl_div_rows_bf16
        {
            let (b, t, d) = (3, 5, 16);
            let src_f32: Vec<f32> = (0..(b * t * d)).map(|i| (i as f32) * 0.125 - 5.0).collect();
            let src_bf: Vec<bf16> = src_f32.iter().map(|&x| bf16::from_f32(x)).collect();
            let src_f32_d = env.stream.clone_htod(&src_f32).unwrap();
            let src_bf_d = env.stream.clone_htod(&src_bf).unwrap();
            let mut last_f32_d = env.alloc_f32(b * d).unwrap();
            let mut last_bf_d = env.alloc_bf16(b * d).unwrap();
            bank.slice_last_token_f32(&env, &src_f32_d, &mut last_f32_d, b, t, d)
                .unwrap();
            bank.slice_last_token_bf16(&env, &src_bf_d, &mut last_bf_d, b, t, d)
                .unwrap();

            let mut conv_bf = env.alloc_bf16(b * t * d).unwrap();
            let mut conv_f32 = env.alloc_f32(b * t * d).unwrap();
            bank.f32_to_bf16_buf(&env, &src_f32_d, &mut conv_bf, b * t * d)
                .unwrap();
            bank.bf16_to_f32_buf(&env, &conv_bf, &mut conv_f32, b * t * d)
                .unwrap();
            bank.bf16_to_f32_accum(&env, &conv_bf, &mut conv_f32, b * t * d)
                .unwrap();

            let mut sum_bf = env.alloc_bf16(b * t * d).unwrap();
            let mut axpby_out = env.alloc_bf16(b * t * d).unwrap();
            bank.add_bf16(&env, &src_bf_d, &conv_bf, &mut sum_bf, b * t * d)
                .unwrap();
            bank.axpby_bf16(
                &env,
                &src_bf_d,
                &conv_bf,
                &mut axpby_out,
                0.5,
                1.5,
                b * t * d,
            )
            .unwrap();

            let mut row_dst = env.alloc_bf16(4 * d).unwrap();
            bank.copy_f32_to_bf16_row(&env, &src_f32_d, &mut row_dst, 2, 1, d)
                .unwrap();

            let bias_d = env.stream.clone_htod(&vec![0.75f32]).unwrap();
            let mut biased = env.stream.clone_htod(&src_bf[0..d]).unwrap();
            bank.add_scalar_bias_bf16(&env, &mut biased, &bias_d, d)
                .unwrap();
            let mut scalar_sum = env.alloc_f32(1).unwrap();
            bank.sum_add_scalar_bf16(&env, &biased, &mut scalar_sum, d)
                .unwrap();

            // KL div BF16 vs FP32
            let lp_bf = to_bf16(&det_vec(4 * 32, 3001, 1.0));
            let lq_bf = to_bf16(&det_vec(4 * 32, 3002, 1.0));
            let lp_f32 = bf16_to_f32(&lp_bf);
            let lq_f32 = bf16_to_f32(&lq_bf);
            let lp_bf_d = env.stream.clone_htod(&lp_bf).unwrap();
            let lq_bf_d = env.stream.clone_htod(&lq_bf).unwrap();
            let lp_f32_d = env.stream.clone_htod(&lp_f32).unwrap();
            let lq_f32_d = env.stream.clone_htod(&lq_f32).unwrap();
            let mut kl_bf_d = env.alloc_f32(4).unwrap();
            let mut kl_f32_d = env.alloc_f32(4).unwrap();
            bank.kl_div_rows_bf16(&env, &lp_bf_d, &lq_bf_d, &mut kl_bf_d, 4, 32)
                .unwrap();
            bank.kl_div_rows(&env, &lp_f32_d, &lq_f32_d, &mut kl_f32_d, 4, 32)
                .unwrap();

            env.sync().unwrap();

            let last_f32_h = env.stream.clone_dtoh(&last_f32_d).unwrap();
            let last_bf_h = env.stream.clone_dtoh(&last_bf_d).unwrap();
            for bi in 0..b {
                for di in 0..d {
                    let expected_idx = (bi * t + (t - 1)) * d + di;
                    assert_eq!(last_f32_h[bi * d + di], src_f32[expected_idx]);
                    assert_eq!(
                        last_bf_h[bi * d + di].to_bits(),
                        src_bf[expected_idx].to_bits()
                    );
                }
            }
            let conv_f32_h = env.stream.clone_dtoh(&conv_f32).unwrap();
            let sum_bf_h = env.stream.clone_dtoh(&sum_bf).unwrap();
            let axpby_h = env.stream.clone_dtoh(&axpby_out).unwrap();
            for i in 0..(b * t * d) {
                let v = src_bf[i].to_f32();
                assert!((conv_f32_h[i] - 2.0 * v).abs() < 1e-6);
                assert!((sum_bf_h[i].to_f32() - 2.0 * v).abs() < 5e-2);
                assert!((axpby_h[i].to_f32() - 2.0 * v).abs() < 5e-2);
            }
            let row_dst_h = env.stream.clone_dtoh(&row_dst).unwrap();
            for di in 0..d {
                assert_eq!(
                    row_dst_h[d + di].to_bits(),
                    bf16::from_f32(src_f32[2 * d + di]).to_bits()
                );
            }
            let biased_h = env.stream.clone_dtoh(&biased).unwrap();
            let expected_sum: f32 = biased_h.iter().map(|v| v.to_f32()).sum();
            let got_sum = env.stream.clone_dtoh(&scalar_sum).unwrap()[0];
            assert!((got_sum - expected_sum).abs() < 1e-4);

            let kl_bf_h = env.stream.clone_dtoh(&kl_bf_d).unwrap();
            let kl_f32_h = env.stream.clone_dtoh(&kl_f32_d).unwrap();
            for r in 0..4 {
                assert!((kl_bf_h[r] - kl_f32_h[r]).abs() < 1e-5);
            }
            println!("[BF16 utilities] ALL PASSED");
        }
    }

    #[test]
    fn test_flash_attn_bf16_dh64_and_generic_vs_cpu_f64() {
        let env = CudaEnv::new(0).expect("CUDA init");
        let bank = KernelBank::new(&env).expect("NVRTC compile");

        // Case 1: SM 8.6 Tensor-Core Dh = 64, multi-tile non-multiple of 64 (T=100), GQA 6:2,
        // tested for causal (pos_offset=0 and pos_offset=17) and non-causal!
        for &(causal, pos_offset) in &[(true, 0usize), (true, 17usize), (false, 0usize)] {
            let (b, t, hq, hkv, dh) = (2, 100, 6, 2, 64);
            let scale = 1.0 / (dh as f64).sqrt();
            let q_bf = to_bf16(&det_vec(b * t * hq * dh, 4001 + pos_offset as u64, 0.5));
            let k_bf = to_bf16(&det_vec(b * t * hkv * dh, 4002 + pos_offset as u64, 0.5));
            let v_bf = to_bf16(&det_vec(b * t * hkv * dh, 4003 + pos_offset as u64, 0.5));
            let do_bf = to_bf16(&det_vec(b * t * hq * dh, 4004 + pos_offset as u64, 0.5));

            let (q_q, k_q, v_q, do_q) = (
                bf16_to_f64(&q_bf),
                bf16_to_f64(&k_bf),
                bf16_to_f64(&v_bf),
                bf16_to_f64(&do_bf),
            );
            let (o_cpu, dq_cpu, dk_cpu, dv_cpu) = cpu_ref::attn_fwd_bwd_exact_cpu(
                &q_q, &k_q, &v_q, &do_q, b, t, hq, hkv, dh, scale, causal, pos_offset,
            );

            let q_d = env.stream.clone_htod(&q_bf).unwrap();
            let k_d = env.stream.clone_htod(&k_bf).unwrap();
            let v_d = env.stream.clone_htod(&v_bf).unwrap();
            let do_d = env.stream.clone_htod(&do_bf).unwrap();
            let mut o_d = env.alloc_bf16(q_bf.len()).unwrap();
            let mut lse_d = env.alloc_f32(b * hq * t).unwrap();
            let mut d_scratch = env.alloc_f32(b * hq * t).unwrap();
            let mut dq_d = env.alloc_bf16(q_bf.len()).unwrap();
            let mut dk_d = env.alloc_bf16(k_bf.len()).unwrap();
            let mut dv_d = env.alloc_bf16(v_bf.len()).unwrap();

            bank.flash_attn_bf16_fwd(
                &env,
                &q_d,
                &k_d,
                &v_d,
                &mut o_d,
                &mut lse_d,
                None,
                b,
                t,
                hq,
                hkv,
                dh,
                scale as f32,
                causal,
                pos_offset,
                0,
            )
            .unwrap();
            bank.flash_attn_bf16_bwd(
                &env,
                &q_d,
                &k_d,
                &v_d,
                &o_d,
                &do_d,
                &lse_d,
                &mut d_scratch,
                &mut dq_d,
                &mut dk_d,
                &mut dv_d,
                b,
                t,
                hq,
                hkv,
                dh,
                scale as f32,
                causal,
                pos_offset,
            )
            .unwrap();
            env.sync().unwrap();

            let o_h = env.stream.clone_dtoh(&o_d).unwrap();
            let dq_h = env.stream.clone_dtoh(&dq_d).unwrap();
            let dk_h = env.stream.clone_dtoh(&dk_d).unwrap();
            let dv_h = env.stream.clone_dtoh(&dv_d).unwrap();

            let o_err = max_abs_err_bf16(&o_h, &o_cpu);
            let dq_err = max_abs_err_bf16(&dq_h, &dq_cpu);
            let dk_err = max_abs_err_bf16(&dk_h, &dk_cpu);
            let dv_err = max_abs_err_bf16(&dv_h, &dv_cpu);
            let (_, dq_l2) = compare_grad(&bf16_to_f32(&dq_h), &dq_cpu);
            let (_, dk_l2) = compare_grad(&bf16_to_f32(&dk_h), &dk_cpu);
            let (_, dv_l2) = compare_grad(&bf16_to_f32(&dv_h), &dv_cpu);

            println!(
                "[FlashAttn2 BF16 TC Dh=64 causal={causal} off={pos_offset}] max_abs: O={o_err:.3e} dQ={dq_err:.3e} dK={dk_err:.3e} dV={dv_err:.3e} | l2_rel: dQ={dq_l2:.3e} dK={dk_l2:.3e} dV={dv_l2:.3e}"
            );
            assert!(o_err <= 2e-2, "O err too high: {o_err}");
            assert!(dq_err <= 2e-2, "dQ err too high: {dq_err}");
            assert!(dk_err <= 2e-2, "dK err too high: {dk_err}");
            assert!(dv_err <= 2e-2, "dV err too high: {dv_err}");

            // Determinism check (run twice -> bit-for-bit identical!)
            if causal && pos_offset == 0 {
                let mut o2 = env.alloc_bf16(q_bf.len()).unwrap();
                let mut lse2 = env.alloc_f32(b * hq * t).unwrap();
                let mut pm_bf = env.alloc_f32(b * hq * t).unwrap();
                let mut dq2 = env.alloc_bf16(q_bf.len()).unwrap();
                let mut dk2 = env.alloc_bf16(k_bf.len()).unwrap();
                let mut dv2 = env.alloc_bf16(v_bf.len()).unwrap();
                let prefix_len = 16usize;
                bank.flash_attn_bf16_fwd(
                    &env,
                    &q_d,
                    &k_d,
                    &v_d,
                    &mut o2,
                    &mut lse2,
                    Some(&mut pm_bf),
                    b,
                    t,
                    hq,
                    hkv,
                    dh,
                    scale as f32,
                    causal,
                    pos_offset,
                    prefix_len,
                )
                .unwrap();
                bank.flash_attn_bf16_bwd(
                    &env,
                    &q_d,
                    &k_d,
                    &v_d,
                    &o2,
                    &do_d,
                    &lse2,
                    &mut d_scratch,
                    &mut dq2,
                    &mut dk2,
                    &mut dv2,
                    b,
                    t,
                    hq,
                    hkv,
                    dh,
                    scale as f32,
                    causal,
                    pos_offset,
                )
                .unwrap();
                env.sync().unwrap();
                assert_eq!(o_h, env.stream.clone_dtoh(&o2).unwrap());
                assert_eq!(dq_h, env.stream.clone_dtoh(&dq2).unwrap());
                assert_eq!(dk_h, env.stream.clone_dtoh(&dk2).unwrap());
                assert_eq!(dv_h, env.stream.clone_dtoh(&dv2).unwrap());

                // Verify prefix_attn_mass vs FP32 flash_attn_fwd on quantized inputs
                let q_f32_d = env.stream.clone_htod(&bf16_to_f32(&q_bf)).unwrap();
                let k_f32_d = env.stream.clone_htod(&bf16_to_f32(&k_bf)).unwrap();
                let v_f32_d = env.stream.clone_htod(&bf16_to_f32(&v_bf)).unwrap();
                let mut o_f32_d = env.alloc_f32(q_bf.len()).unwrap();
                let mut lse_f32_d = env.alloc_f32(b * hq * t).unwrap();
                let mut pm_f32 = env.alloc_f32(b * hq * t).unwrap();
                bank.flash_attn_fwd(
                    &env,
                    &q_f32_d,
                    &k_f32_d,
                    &v_f32_d,
                    &mut o_f32_d,
                    &mut lse_f32_d,
                    Some(&mut pm_f32),
                    b,
                    t,
                    hq,
                    hkv,
                    dh,
                    scale as f32,
                    causal,
                    prefix_len,
                )
                .unwrap();
                env.sync().unwrap();
                let pm_bf_h = env.stream.clone_dtoh(&pm_bf).unwrap();
                let pm_f32_h = env.stream.clone_dtoh(&pm_f32).unwrap();
                let pm_err = pm_bf_h
                    .iter()
                    .zip(pm_f32_h.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(pm_err < 1e-4, "prefix_attn_mass err={pm_err}");
                println!(
                    "[FlashAttn2 BF16 TC Dh=64] Bit-exact determinism + prefix_attn_mass (err={pm_err:.3e}) VERIFIED"
                );
            }
        }

        // Case 2: Generic fallback for Dh != 64 (Dh = 32 and Dh = 96)
        for &dh in &[32usize, 96usize] {
            let (b, t, hq, hkv) = (1, 40, 4, 2);
            let scale = 1.0 / (dh as f64).sqrt();
            let q_bf = to_bf16(&det_vec(b * t * hq * dh, 4501 + dh as u64, 0.5));
            let k_bf = to_bf16(&det_vec(b * t * hkv * dh, 4502 + dh as u64, 0.5));
            let v_bf = to_bf16(&det_vec(b * t * hkv * dh, 4503 + dh as u64, 0.5));
            let do_bf = to_bf16(&det_vec(b * t * hq * dh, 4504 + dh as u64, 0.5));
            let (o_cpu, dq_cpu, dk_cpu, dv_cpu) = cpu_ref::attn_fwd_bwd_exact_cpu(
                &bf16_to_f64(&q_bf),
                &bf16_to_f64(&k_bf),
                &bf16_to_f64(&v_bf),
                &bf16_to_f64(&do_bf),
                b,
                t,
                hq,
                hkv,
                dh,
                scale,
                true,
                0,
            );

            let q_d = env.stream.clone_htod(&q_bf).unwrap();
            let k_d = env.stream.clone_htod(&k_bf).unwrap();
            let v_d = env.stream.clone_htod(&v_bf).unwrap();
            let do_d = env.stream.clone_htod(&do_bf).unwrap();
            let mut o_d = env.alloc_bf16(q_bf.len()).unwrap();
            let mut lse_d = env.alloc_f32(b * hq * t).unwrap();
            let mut d_scratch = env.alloc_f32(b * hq * t).unwrap();
            let mut dq_d = env.alloc_bf16(q_bf.len()).unwrap();
            let mut dk_d = env.alloc_bf16(k_bf.len()).unwrap();
            let mut dv_d = env.alloc_bf16(v_bf.len()).unwrap();

            bank.flash_attn_bf16_fwd(
                &env,
                &q_d,
                &k_d,
                &v_d,
                &mut o_d,
                &mut lse_d,
                None,
                b,
                t,
                hq,
                hkv,
                dh,
                scale as f32,
                true,
                0,
                0,
            )
            .unwrap();
            bank.flash_attn_bf16_bwd(
                &env,
                &q_d,
                &k_d,
                &v_d,
                &o_d,
                &do_d,
                &lse_d,
                &mut d_scratch,
                &mut dq_d,
                &mut dk_d,
                &mut dv_d,
                b,
                t,
                hq,
                hkv,
                dh,
                scale as f32,
                true,
                0,
            )
            .unwrap();
            env.sync().unwrap();

            let o_err = max_abs_err_bf16(&env.stream.clone_dtoh(&o_d).unwrap(), &o_cpu);
            let dq_err = max_abs_err_bf16(&env.stream.clone_dtoh(&dq_d).unwrap(), &dq_cpu);
            let dk_err = max_abs_err_bf16(&env.stream.clone_dtoh(&dk_d).unwrap(), &dk_cpu);
            let dv_err = max_abs_err_bf16(&env.stream.clone_dtoh(&dv_d).unwrap(), &dv_cpu);
            println!(
                "[FlashAttn2 BF16 Generic Dh={dh}] max_abs: O={o_err:.3e} dQ={dq_err:.3e} dK={dk_err:.3e} dV={dv_err:.3e}"
            );
            assert!(o_err <= 2e-2 && dq_err <= 2e-2 && dk_err <= 2e-2 && dv_err <= 2e-2);
        }
    }

    #[test]
    fn test_flash_decode_bf16_equivalence_and_kv_cache() {
        let env = CudaEnv::new(0).expect("CUDA init");
        let bank = KernelBank::new(&env).expect("NVRTC compile");

        for &dh in &[64usize, 32usize] {
            let (b, t_total, hq, hkv, max_t) = (2, 96, 6, 2, 128);
            let scale = 1.0f32 / (dh as f32).sqrt();
            let q_bf = to_bf16(&det_vec(b * t_total * hq * dh, 5001 + dh as u64, 0.5));
            let k_bf = to_bf16(&det_vec(b * t_total * hkv * dh, 5002 + dh as u64, 0.5));
            let v_bf = to_bf16(&det_vec(b * t_total * hkv * dh, 5003 + dh as u64, 0.5));

            let o_cpu = cpu_ref::attn_fwd_offset_cpu(
                &bf16_to_f64(&q_bf),
                &bf16_to_f64(&k_bf),
                &bf16_to_f64(&v_bf),
                b,
                t_total,
                t_total,
                hq,
                hkv,
                dh,
                scale as f64,
                true,
                0,
            );

            // Reference: full-sequence flash_attn_bf16_fwd
            let q_d = env.stream.clone_htod(&q_bf).unwrap();
            let k_d = env.stream.clone_htod(&k_bf).unwrap();
            let v_d = env.stream.clone_htod(&v_bf).unwrap();
            let mut o_full_d = env.alloc_bf16(q_bf.len()).unwrap();
            let mut lse_d = env.alloc_f32(b * hq * t_total).unwrap();
            bank.flash_attn_bf16_fwd(
                &env,
                &q_d,
                &k_d,
                &v_d,
                &mut o_full_d,
                &mut lse_d,
                None,
                b,
                t_total,
                hq,
                hkv,
                dh,
                scale,
                true,
                0,
                0,
            )
            .unwrap();
            env.sync().unwrap();
            let o_full = env.stream.clone_dtoh(&o_full_d).unwrap();

            // Helper to extract [B, chunk_t, H, Dh] slice from [B, t_total, H, Dh]
            let slice_time = |buf: &[bf16], h: usize, t0: usize, tc: usize| -> Vec<bf16> {
                let mut out = Vec::with_capacity(b * tc * h * dh);
                for bi in 0..b {
                    for ti in t0..(t0 + tc) {
                        let off = (bi * t_total + ti) * h * dh;
                        out.extend_from_slice(&buf[off..off + h * dh]);
                    }
                }
                out
            };

            // KV-cached streaming: chunked prefill (64, then 28) + single-token decode (4 steps: 92, 93, 94, 95)
            let mut k_cache = env.alloc_bf16(b * hkv * max_t * dh).unwrap();
            let mut v_cache = env.alloc_bf16(b * hkv * max_t * dh).unwrap();
            let mut o_stream = vec![bf16::from_f32(0.0); q_bf.len()];

            let chunks = [
                (0usize, 64usize),
                (64, 28),
                (92, 1),
                (93, 1),
                (94, 1),
                (95, 1),
            ];
            for &(pos_off, tc) in &chunks {
                let q_c = env
                    .stream
                    .clone_htod(&slice_time(&q_bf, hq, pos_off, tc))
                    .unwrap();
                let k_c = env
                    .stream
                    .clone_htod(&slice_time(&k_bf, hkv, pos_off, tc))
                    .unwrap();
                let v_c = env
                    .stream
                    .clone_htod(&slice_time(&v_bf, hkv, pos_off, tc))
                    .unwrap();
                bank.kv_cache_append_bf16(&env, &k_c, &mut k_cache, b, tc, hkv, max_t, dh, pos_off)
                    .unwrap();
                bank.kv_cache_append_bf16(&env, &v_c, &mut v_cache, b, tc, hkv, max_t, dh, pos_off)
                    .unwrap();
                let mut o_c = env.alloc_bf16(b * tc * hq * dh).unwrap();
                bank.flash_decode_bf16_fwd(
                    &env, &q_c, &k_cache, &v_cache, &mut o_c, b, tc, hq, hkv, max_t, dh, pos_off,
                    scale, true,
                )
                .unwrap();
                env.sync().unwrap();
                let o_c_h = env.stream.clone_dtoh(&o_c).unwrap();
                for bi in 0..b {
                    for ti in 0..tc {
                        let src_off = (bi * tc + ti) * hq * dh;
                        let dst_off = (bi * t_total + (pos_off + ti)) * hq * dh;
                        o_stream[dst_off..dst_off + hq * dh]
                            .copy_from_slice(&o_c_h[src_off..src_off + hq * dh]);
                    }
                }
            }

            let err_vs_cpu = max_abs_err_bf16(&o_stream, &o_cpu);
            let err_vs_full = o_stream
                .iter()
                .zip(o_full.iter())
                .map(|(a, b)| (a.to_f32() - b.to_f32()).abs())
                .fold(0.0f32, f32::max);
            println!(
                "[FlashDecode BF16 Dh={dh}] chunked_prefill+decode vs CPU_f64={err_vs_cpu:.3e}, vs flash_attn_bf16_fwd={err_vs_full:.3e}"
            );
            assert!(err_vs_cpu <= 1.5e-2, "decode vs cpu err={err_vs_cpu}");
            assert!(err_vs_full <= 1.5e-2, "decode vs full err={err_vs_full}");

            // Also verify single-token decode across small kv_len=1..12 (tests partial-warp merge!)
            for pos in 0..12 {
                let q_c = env
                    .stream
                    .clone_htod(&slice_time(&q_bf, hq, pos, 1))
                    .unwrap();
                let mut o_c = env.alloc_bf16(b * hq * dh).unwrap();
                bank.flash_decode_bf16_fwd(
                    &env, &q_c, &k_cache, &v_cache, &mut o_c, b, 1, hq, hkv, max_t, dh, pos, scale,
                    true,
                )
                .unwrap();
                env.sync().unwrap();
                let o_c_h = env.stream.clone_dtoh(&o_c).unwrap();
                for bi in 0..b {
                    let dst_off = (bi * t_total + pos) * hq * dh;
                    let src_off = bi * hq * dh;
                    let e = max_abs_err_bf16(
                        &o_c_h[src_off..src_off + hq * dh],
                        &o_cpu[dst_off..dst_off + hq * dh],
                    );
                    assert!(e <= 1.5e-2, "Dh={dh} pos={pos} single-token err={e}");
                }
            }
        }
    }

    #[test]
    fn test_bench_flash_attn_bf16_and_decode() {
        let env = CudaEnv::new(0).expect("CUDA init");
        let bank = KernelBank::new(&env).expect("NVRTC compile");

        let (b, t, hq, hkv, dh) = (8, 1024, 12, 4, 64);
        let scale = 1.0f32 / (dh as f32).sqrt();
        let iters = 20usize;

        // Effective causal attention FLOPs:
        // Fwd: 4 * B * H_q * T^2 * Dh / 2 = 2 * B * H_q * T^2 * Dh
        // Bwd: 2.5x Fwd = 5 * B * H_q * T^2 * Dh
        let fwd_flops = 2.0 * (b as f64) * (hq as f64) * (t as f64) * (t as f64) * (dh as f64);
        let bwd_flops = 5.0 * (b as f64) * (hq as f64) * (t as f64) * (t as f64) * (dh as f64);

        let q_bf = env.alloc_bf16(b * t * hq * dh).unwrap();
        let k_bf = env.alloc_bf16(b * t * hkv * dh).unwrap();
        let v_bf = env.alloc_bf16(b * t * hkv * dh).unwrap();
        let do_bf = env.alloc_bf16(b * t * hq * dh).unwrap();
        let mut o_bf = env.alloc_bf16(b * t * hq * dh).unwrap();
        let mut lse = env.alloc_f32(b * hq * t).unwrap();
        let mut d_scratch = env.alloc_f32(b * hq * t).unwrap();
        let mut dq_bf = env.alloc_bf16(b * t * hq * dh).unwrap();
        let mut dk_bf = env.alloc_bf16(b * t * hkv * dh).unwrap();
        let mut dv_bf = env.alloc_bf16(b * t * hkv * dh).unwrap();

        let (free_before, _) = cudarc::driver::result::mem_get_info().unwrap_or((0, 0));
        for _ in 0..3 {
            bank.flash_attn_bf16_fwd(
                &env, &q_bf, &k_bf, &v_bf, &mut o_bf, &mut lse, None, b, t, hq, hkv, dh, scale,
                true, 0, 0,
            )
            .unwrap();
            bank.flash_attn_bf16_bwd(
                &env,
                &q_bf,
                &k_bf,
                &v_bf,
                &o_bf,
                &do_bf,
                &lse,
                &mut d_scratch,
                &mut dq_bf,
                &mut dk_bf,
                &mut dv_bf,
                b,
                t,
                hq,
                hkv,
                dh,
                scale,
                true,
                0,
            )
            .unwrap();
        }
        env.sync().unwrap();
        let (free_after, _) = cudarc::driver::result::mem_get_info().unwrap_or((0, 0));
        let delta_vram_mib = free_before.saturating_sub(free_after) as f64 / (1024.0 * 1024.0);

        let t0 = Instant::now();
        for _ in 0..iters {
            bank.flash_attn_bf16_fwd(
                &env, &q_bf, &k_bf, &v_bf, &mut o_bf, &mut lse, None, b, t, hq, hkv, dh, scale,
                true, 0, 0,
            )
            .unwrap();
        }
        env.sync().unwrap();
        let fa_fwd_ms = t0.elapsed().as_secs_f64() * 1e3 / iters as f64;

        let t1 = Instant::now();
        for _ in 0..iters {
            bank.flash_attn_bf16_bwd(
                &env,
                &q_bf,
                &k_bf,
                &v_bf,
                &o_bf,
                &do_bf,
                &lse,
                &mut d_scratch,
                &mut dq_bf,
                &mut dk_bf,
                &mut dv_bf,
                b,
                t,
                hq,
                hkv,
                dh,
                scale,
                true,
                0,
            )
            .unwrap();
        }
        env.sync().unwrap();
        let fa_bwd_ms = t1.elapsed().as_secs_f64() * 1e3 / iters as f64;

        // Compare against old tc_attn_fwd / tc_attn_bwd (TF32)
        let q_f32 = env.alloc_f32(b * t * hq * dh).unwrap();
        let k_f32 = env.alloc_f32(b * t * hkv * dh).unwrap();
        let v_f32 = env.alloc_f32(b * t * hkv * dh).unwrap();
        let do_f32 = env.alloc_f32(b * t * hq * dh).unwrap();
        let mut o_f32 = env.alloc_f32(b * t * hq * dh).unwrap();
        let mut dq_f32 = env.alloc_f32(b * t * hq * dh).unwrap();
        let mut dk_f32 = env.alloc_f32(b * t * hkv * dh).unwrap();
        let mut dv_f32 = env.alloc_f32(b * t * hkv * dh).unwrap();

        for _ in 0..2 {
            bank.tc_attn_fwd(
                &env, &q_f32, &k_f32, &v_f32, &mut o_f32, None, b, t, hq, hkv, dh, scale, true, 0,
                false,
            )
            .unwrap();
            bank.tc_attn_bwd(
                &env,
                &q_f32,
                &k_f32,
                &v_f32,
                &do_f32,
                &mut dq_f32,
                &mut dk_f32,
                &mut dv_f32,
                b,
                t,
                hq,
                hkv,
                dh,
                scale,
                true,
                false,
            )
            .unwrap();
        }
        env.sync().unwrap();

        let tc_iters = 10usize;
        let t2 = Instant::now();
        for _ in 0..tc_iters {
            bank.tc_attn_fwd(
                &env, &q_f32, &k_f32, &v_f32, &mut o_f32, None, b, t, hq, hkv, dh, scale, true, 0,
                false,
            )
            .unwrap();
        }
        env.sync().unwrap();
        let tc_fwd_ms = t2.elapsed().as_secs_f64() * 1e3 / tc_iters as f64;

        let t3 = Instant::now();
        for _ in 0..tc_iters {
            bank.tc_attn_bwd(
                &env,
                &q_f32,
                &k_f32,
                &v_f32,
                &do_f32,
                &mut dq_f32,
                &mut dk_f32,
                &mut dv_f32,
                b,
                t,
                hq,
                hkv,
                dh,
                scale,
                true,
                false,
            )
            .unwrap();
        }
        env.sync().unwrap();
        let tc_bwd_ms = t3.elapsed().as_secs_f64() * 1e3 / tc_iters as f64;

        // Flash-Decode benchmark: B=8, H_q=12, H_kv=4, T_q=1, kv_len=1024, Dh=64
        let k_cache = env.alloc_bf16(b * hkv * t * dh).unwrap();
        let v_cache = env.alloc_bf16(b * hkv * t * dh).unwrap();
        let q_dec = env.alloc_bf16(b * 1 * hq * dh).unwrap();
        let mut o_dec = env.alloc_bf16(b * 1 * hq * dh).unwrap();
        for _ in 0..10 {
            bank.flash_decode_bf16_fwd(
                &env,
                &q_dec,
                &k_cache,
                &v_cache,
                &mut o_dec,
                b,
                1,
                hq,
                hkv,
                t,
                dh,
                t - 1,
                scale,
                true,
            )
            .unwrap();
        }
        env.sync().unwrap();
        let dec_iters = 200usize;
        let t4 = Instant::now();
        for _ in 0..dec_iters {
            bank.flash_decode_bf16_fwd(
                &env,
                &q_dec,
                &k_cache,
                &v_cache,
                &mut o_dec,
                b,
                1,
                hq,
                hkv,
                t,
                dh,
                t - 1,
                scale,
                true,
            )
            .unwrap();
        }
        env.sync().unwrap();
        let dec_us = t4.elapsed().as_secs_f64() * 1e6 / dec_iters as f64;
        let kv_bytes = (b * hkv * t * dh * 2 * 2) as f64;
        let dec_bw_gbs = kv_bytes / (dec_us * 1e-6) / 1e9;

        println!(
            "[BENCH FlashAttn2 BF16 B={b} Hq={hq} Hkv={hkv} T={t} Dh={dh}] fwd={fa_fwd_ms:.3}ms ({:.2} TFLOPS) | bwd={fa_bwd_ms:.3}ms ({:.2} TFLOPS) | total={:.3}ms | extra_vram={delta_vram_mib:.2} MiB",
            fwd_flops / (fa_fwd_ms * 1e-3) / 1e12,
            bwd_flops / (fa_bwd_ms * 1e-3) / 1e12,
            fa_fwd_ms + fa_bwd_ms,
        );
        println!(
            "[BENCH Old tc_attn TF32 B={b} Hq={hq} Hkv={hkv} T={t} Dh={dh}] fwd={tc_fwd_ms:.3}ms | bwd={tc_bwd_ms:.3}ms | total={:.3}ms | speedup={:.2}x",
            tc_fwd_ms + tc_bwd_ms,
            (tc_fwd_ms + tc_bwd_ms) / (fa_fwd_ms + fa_bwd_ms),
        );
        println!(
            "[BENCH FlashDecode BF16 B={b} Hq={hq} Hkv={hkv} T_q=1 kv_len={t} Dh={dh}] latency={dec_us:.1}us | eff_KV_BW={dec_bw_gbs:.1} GB/s"
        );
    }
}
