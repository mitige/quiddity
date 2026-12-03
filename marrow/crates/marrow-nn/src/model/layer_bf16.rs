//! BF16 mixed-precision `TransformerLayer` forward/backward and its activation/scratch arenas.

use super::*;

/// Compact per-layer BF16 activations saved for zero-recompute backward
/// (excludes cheap elementwise `x_q/k/v/ffn_in` and `swig`, saving ~40 MiB/layer!).
pub struct Bf16LayerSaved {
    pub cap_n: usize,
    pub inv_r1: CudaSlice<f32>,
    pub x_n1: CudaSlice<bf16>,
    pub q_rot: CudaSlice<bf16>,
    pub k_rot: CudaSlice<bf16>,
    pub v: CudaSlice<bf16>,
    pub attn_raw: CudaSlice<bf16>,
    pub lse: CudaSlice<f32>,
    pub z1: CudaSlice<bf16>,
    pub inv_r2: CudaSlice<f32>,
    pub x_mid: CudaSlice<bf16>,
    pub inv_r3: CudaSlice<f32>,
    pub x_n3: CudaSlice<bf16>,
    pub u: CudaSlice<bf16>,
    pub v_ff: CudaSlice<bf16>,
    pub z2: CudaSlice<bf16>,
    pub inv_r4: CudaSlice<f32>,
    pub pass_lora_tmps: Option<[CudaSlice<bf16>; 7]>,
    pub task_lora_tmps: Option<[CudaSlice<bf16>; 7]>,
}

impl Bf16LayerSaved {
    pub fn estimated_bytes(cfg: &ModelConfig, b: usize, t: usize) -> usize {
        let n = (b * t).max(1);
        let d = cfg.d_model;
        let kv_d = cfg.kv_dim();
        let d_ff = cfg.d_ff;
        let hq = cfg.n_heads;
        let bf16_elems = 7 * n * d
            + 2 * n * kv_d
            + 2 * n * d_ff
            + 7 * n * cfg.lora_rank
            + 7 * n * cfg.task_lora_rank;
        let f32_elems = 4 * n + n * hq;
        bf16_elems * 2 + f32_elems * 4
    }

    pub fn new(env: &CudaEnv, cfg: &ModelConfig, b: usize, t: usize) -> Result<Self> {
        let n = (b * t).max(1);
        let d = cfg.d_model;
        let kv_d = cfg.kv_dim();
        let d_ff = cfg.d_ff;
        let hq = cfg.n_heads;
        let pass_lora_tmps = if cfg.lora_rank > 0 {
            let r = cfg.lora_rank;
            Some([
                env.alloc_bf16_uninit(n * r)?,
                env.alloc_bf16_uninit(n * r)?,
                env.alloc_bf16_uninit(n * r)?,
                env.alloc_bf16_uninit(n * r)?,
                env.alloc_bf16_uninit(n * r)?,
                env.alloc_bf16_uninit(n * r)?,
                env.alloc_bf16_uninit(n * r)?,
            ])
        } else {
            None
        };
        let task_lora_tmps = if cfg.task_lora_rank > 0 {
            let r = cfg.task_lora_rank;
            Some([
                env.alloc_bf16_uninit(n * r)?,
                env.alloc_bf16_uninit(n * r)?,
                env.alloc_bf16_uninit(n * r)?,
                env.alloc_bf16_uninit(n * r)?,
                env.alloc_bf16_uninit(n * r)?,
                env.alloc_bf16_uninit(n * r)?,
                env.alloc_bf16_uninit(n * r)?,
            ])
        } else {
            None
        };
        Ok(Self {
            cap_n: n,
            inv_r1: env.alloc_uninit_f32(n)?,
            x_n1: env.alloc_bf16_uninit(n * d)?,
            q_rot: env.alloc_bf16_uninit(n * d)?,
            k_rot: env.alloc_bf16_uninit(n * kv_d)?,
            v: env.alloc_bf16_uninit(n * kv_d)?,
            attn_raw: env.alloc_bf16_uninit(n * d)?,
            lse: env.alloc_uninit_f32(n * hq)?,
            z1: env.alloc_bf16_uninit(n * d)?,
            inv_r2: env.alloc_uninit_f32(n)?,
            x_mid: env.alloc_bf16_uninit(n * d)?,
            inv_r3: env.alloc_uninit_f32(n)?,
            x_n3: env.alloc_bf16_uninit(n * d)?,
            u: env.alloc_bf16_uninit(n * d_ff)?,
            v_ff: env.alloc_bf16_uninit(n * d_ff)?,
            z2: env.alloc_bf16_uninit(n * d)?,
            inv_r4: env.alloc_uninit_f32(n)?,
            pass_lora_tmps,
            task_lora_tmps,
        })
    }

    pub fn fits(&self, b: usize, t: usize) -> bool {
        b * t <= self.cap_n
    }
}

/// Pure transient scratch workspace shared across ALL layers during BF16 forward + backward.
pub struct Bf16LayerTmp {
    pub x_q_in: Option<CudaSlice<bf16>>,
    pub x_k_in: Option<CudaSlice<bf16>>,
    pub x_v_in: Option<CudaSlice<bf16>>,
    pub x_ffn_in: Option<CudaSlice<bf16>>,
    pub swig: CudaSlice<bf16>,
    pub d_scratch: CudaSlice<f32>,
    pub dtmp_r: Option<CudaSlice<bf16>>,
    pub tmp_nd_a: CudaSlice<bf16>,
    pub tmp_nd_b: CudaSlice<bf16>,
    pub tmp_nd_c: CudaSlice<bf16>,
    pub tmp_nd_d: CudaSlice<bf16>,
    pub tmp_nd_e: CudaSlice<bf16>,
    pub tmp_nd_f: CudaSlice<bf16>,
    pub tmp_nd_g: CudaSlice<bf16>,
    pub tmp_kvd_a: CudaSlice<bf16>,
    pub tmp_kvd_b: CudaSlice<bf16>,
    pub tmp_kvd_c: CudaSlice<bf16>,
    pub tmp_dff_a: CudaSlice<bf16>,
    pub tmp_dff_b: CudaSlice<bf16>,
    pub tmp_dff_c: CudaSlice<bf16>,
    pub dummy_dw_d: CudaSlice<f32>,
}

impl Bf16LayerTmp {
    pub fn new(env: &CudaEnv, cfg: &ModelConfig, b: usize, t: usize) -> Result<Self> {
        let n = (b * t).max(1);
        let d = cfg.d_model;
        let kv_d = cfg.kv_dim();
        let d_ff = cfg.d_ff;
        let hq = cfg.n_heads;
        let has_rg = cfg.loop_mode != LoopMode::ChainOnly;
        let max_r = cfg.lora_rank.max(cfg.task_lora_rank);
        Ok(Self {
            x_q_in: if has_rg {
                Some(env.alloc_bf16_uninit(n * d)?)
            } else {
                None
            },
            x_k_in: if has_rg {
                Some(env.alloc_bf16_uninit(n * d)?)
            } else {
                None
            },
            x_v_in: if has_rg {
                Some(env.alloc_bf16_uninit(n * d)?)
            } else {
                None
            },
            x_ffn_in: if has_rg {
                Some(env.alloc_bf16_uninit(n * d)?)
            } else {
                None
            },
            swig: env.alloc_bf16_uninit(n * d_ff)?,
            d_scratch: env.alloc_uninit_f32(n * hq)?,
            dtmp_r: if max_r > 0 {
                Some(env.alloc_bf16_uninit(n * max_r)?)
            } else {
                None
            },
            tmp_nd_a: env.alloc_bf16_uninit(n * d)?,
            tmp_nd_b: env.alloc_bf16_uninit(n * d)?,
            tmp_nd_c: env.alloc_bf16_uninit(n * d)?,
            tmp_nd_d: env.alloc_bf16_uninit(n * d)?,
            tmp_nd_e: env.alloc_bf16_uninit(n * d)?,
            tmp_nd_f: env.alloc_bf16_uninit(n * d)?,
            tmp_nd_g: env.alloc_bf16_uninit(n * d)?,
            tmp_kvd_a: env.alloc_bf16_uninit(n * kv_d)?,
            tmp_kvd_b: env.alloc_bf16_uninit(n * kv_d)?,
            tmp_kvd_c: env.alloc_bf16_uninit(n * kv_d)?,
            tmp_dff_a: env.alloc_bf16_uninit(n * d_ff)?,
            tmp_dff_b: env.alloc_bf16_uninit(n * d_ff)?,
            tmp_dff_c: env.alloc_bf16_uninit(n * d_ff)?,
            dummy_dw_d: env.alloc_f32(d)?,
        })
    }
}

/// Reusable GPU scratch workspace for BF16 layer forward + backward,
/// eliminating per-layer and per-step `cudaMalloc`/`cudaFree` churn.
pub struct Bf16LayerScratch {
    pub cap_b: usize,
    pub cap_t: usize,
    pub cap_n: usize,
    pub saved: Bf16LayerSaved,
    pub tmp: Bf16LayerTmp,
}

impl Bf16LayerScratch {
    pub fn new(env: &CudaEnv, cfg: &ModelConfig, b: usize, t: usize) -> Result<Self> {
        let n = (b * t).max(1);
        Ok(Self {
            cap_b: b.max(1),
            cap_t: t.max(1),
            cap_n: n,
            saved: Bf16LayerSaved::new(env, cfg, b, t)?,
            tmp: Bf16LayerTmp::new(env, cfg, b, t)?,
        })
    }

    pub fn fits(&self, b: usize, t: usize) -> bool {
        b * t <= self.cap_n && b * t <= self.cap_b * self.cap_t
    }
}

impl TransformerLayer {
    /// BF16 Tensor-Core + FlashAttention-2 layer forward into `y_out`, saving activations into `saved`
    /// and using `tmp` for all transient buffers (ZERO allocations!).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_bf16_with_saved(
        &self,
        env: &CudaEnv,
        bank: &KernelBank,
        cfg: &ModelConfig,
        x: &CudaSlice<bf16>,
        y_out: &mut CudaSlice<bf16>,
        saved: &mut Bf16LayerSaved,
        tmp: &mut Bf16LayerTmp,
        msg: Option<(&CudaSlice<bf16>, &CudaSlice<bf16>)>,
        lora_pass: Option<usize>,
        b: usize,
        t: usize,
        res_scale: f32,
        prefix_len_audit: usize,
    ) -> Result<f32> {
        let n = b * t;
        let d = cfg.d_model;
        let kv_d = cfg.kv_dim();
        let d_ff = cfg.d_ff;
        let hq = cfg.n_heads;
        let hkv = cfg.n_kv_heads;
        let dh = cfg.head_dim();
        let lora_idx = lora_pass.filter(|&p| p < self.pass_loras.len() && cfg.lora_rank > 0);
        let r = cfg.lora_rank;
        let lscale = cfg.lora_scale();
        let tr = cfg.task_lora_rank;
        let tscale = cfg.task_lora_scale();

        let nd = n * d;
        let nkvd = n * kv_d;
        let ndff = n * d_ff;

        // 1. Pre-Attn RMSNorm
        {
            let mut x_n1 = saved.x_n1.slice_mut(0..nd);
            let mut inv_r1 = saved.inv_r1.slice_mut(0..n);
            bank.rmsnorm_fwd_bf16(
                env,
                x,
                &self.n1.data,
                &mut x_n1,
                &mut inv_r1,
                n,
                d,
                cfg.rms_eps,
            )?;
        }

        // 2. Optional read-gate blends for Q, K, V
        let use_rg = msg.is_some() && self.read_gates.is_some();
        if let (Some((ma, mb)), Some(rgs)) = (msg, &self.read_gates) {
            let x_n1_ro = saved.x_n1.slice(0..nd);
            let mut xq = tmp.x_q_in.as_mut().unwrap().slice_mut(0..nd);
            let mut xk = tmp.x_k_in.as_mut().unwrap().slice_mut(0..nd);
            let mut xv = tmp.x_v_in.as_mut().unwrap().slice_mut(0..nd);
            bank.read_gate_blend_fwd_bf16(
                env,
                &x_n1_ro,
                ma,
                mb,
                &rgs[0].gate.data,
                &rgs[0].wa.data,
                &rgs[0].wb.data,
                &mut xq,
                n,
                d,
            )?;
            bank.read_gate_blend_fwd_bf16(
                env,
                &x_n1_ro,
                ma,
                mb,
                &rgs[1].gate.data,
                &rgs[1].wa.data,
                &rgs[1].wb.data,
                &mut xk,
                n,
                d,
            )?;
            bank.read_gate_blend_fwd_bf16(
                env,
                &x_n1_ro,
                ma,
                mb,
                &rgs[2].gate.data,
                &rgs[2].wa.data,
                &rgs[2].wb.data,
                &mut xv,
                n,
                d,
            )?;
        }

        // 3. Q, K, V projections (+ pass LoRA + task LoRA)
        {
            let xq_ro = if use_rg {
                tmp.x_q_in.as_ref().unwrap().slice(0..nd)
            } else {
                saved.x_n1.slice(0..nd)
            };
            let xk_ro = if use_rg {
                tmp.x_k_in.as_ref().unwrap().slice(0..nd)
            } else {
                saved.x_n1.slice(0..nd)
            };
            let xv_ro = if use_rg {
                tmp.x_v_in.as_ref().unwrap().slice(0..nd)
            } else {
                saved.x_n1.slice(0..nd)
            };
            let mut q_pre = tmp.tmp_nd_a.slice_mut(0..nd);
            let mut k_pre = tmp.tmp_kvd_a.slice_mut(0..nkvd);
            let mut v_out = saved.v.slice_mut(0..nkvd);
            env.gemm_bf16(
                false,
                false,
                n,
                d,
                d,
                1.0,
                &xq_ro,
                self.w_q.bf16_ref()?,
                0.0,
                &mut q_pre,
            )?;
            env.gemm_bf16(
                false,
                false,
                n,
                kv_d,
                d,
                1.0,
                &xk_ro,
                self.w_k.bf16_ref()?,
                0.0,
                &mut k_pre,
            )?;
            env.gemm_bf16(
                false,
                false,
                n,
                kv_d,
                d,
                1.0,
                &xv_ro,
                self.w_v.bf16_ref()?,
                0.0,
                &mut v_out,
            )?;

            if let (Some(pi), Some(tmps)) = (lora_idx, saved.pass_lora_tmps.as_mut()) {
                let lp = &self.pass_loras[pi];
                {
                    let mut tq = tmps[0].slice_mut(0..n * r);
                    bank.lora_fwd_bf16(
                        env,
                        &xq_ro,
                        lp.q.a.bf16_ref()?,
                        lp.q.b.bf16_ref()?,
                        &mut tq,
                        &mut q_pre,
                        n,
                        d,
                        r,
                        d,
                        lscale,
                        true,
                    )?;
                }
                {
                    let mut tk = tmps[1].slice_mut(0..n * r);
                    bank.lora_fwd_bf16(
                        env,
                        &xk_ro,
                        lp.k.a.bf16_ref()?,
                        lp.k.b.bf16_ref()?,
                        &mut tk,
                        &mut k_pre,
                        n,
                        d,
                        r,
                        kv_d,
                        lscale,
                        true,
                    )?;
                }
                {
                    let mut tv = tmps[2].slice_mut(0..n * r);
                    bank.lora_fwd_bf16(
                        env,
                        &xv_ro,
                        lp.v.a.bf16_ref()?,
                        lp.v.b.bf16_ref()?,
                        &mut tv,
                        &mut v_out,
                        n,
                        d,
                        r,
                        kv_d,
                        lscale,
                        true,
                    )?;
                }
            }
            if let (Some(tl), Some(tmps)) = (self.task_lora.as_ref(), saved.task_lora_tmps.as_mut())
            {
                {
                    let mut tq = tmps[0].slice_mut(0..n * tr);
                    bank.lora_fwd_bf16(
                        env,
                        &xq_ro,
                        tl.q.a.bf16_ref()?,
                        tl.q.b.bf16_ref()?,
                        &mut tq,
                        &mut q_pre,
                        n,
                        d,
                        tr,
                        d,
                        tscale,
                        true,
                    )?;
                }
                {
                    let mut tk = tmps[1].slice_mut(0..n * tr);
                    bank.lora_fwd_bf16(
                        env,
                        &xk_ro,
                        tl.k.a.bf16_ref()?,
                        tl.k.b.bf16_ref()?,
                        &mut tk,
                        &mut k_pre,
                        n,
                        d,
                        tr,
                        kv_d,
                        tscale,
                        true,
                    )?;
                }
                {
                    let mut tv = tmps[2].slice_mut(0..n * tr);
                    bank.lora_fwd_bf16(
                        env,
                        &xv_ro,
                        tl.v.a.bf16_ref()?,
                        tl.v.b.bf16_ref()?,
                        &mut tv,
                        &mut v_out,
                        n,
                        d,
                        tr,
                        kv_d,
                        tscale,
                        true,
                    )?;
                }
            }
        }

        // 4. RoPE
        {
            let q_pre_ro = tmp.tmp_nd_a.slice(0..nd);
            let k_pre_ro = tmp.tmp_kvd_a.slice(0..nkvd);
            let mut q_rot = saved.q_rot.slice_mut(0..nd);
            let mut k_rot = saved.k_rot.slice_mut(0..nkvd);
            bank.rope_bf16_offset(
                env,
                &q_pre_ro,
                &mut q_rot,
                b,
                t,
                hq,
                dh,
                cfg.rope_theta,
                0,
                false,
            )?;
            bank.rope_bf16_offset(
                env,
                &k_pre_ro,
                &mut k_rot,
                b,
                t,
                hkv,
                dh,
                cfg.rope_theta,
                0,
                false,
            )?;
        }

        // 5. SM 8.6 BF16 Tensor-Core FlashAttention-2 forward (zero O(T^2) VRAM!)
        let mut pm_buf = if prefix_len_audit > 0 {
            Some(env.alloc_f32(b * hq * t)?)
        } else {
            None
        };
        let attn_scale = 1.0f32 / (dh as f32).sqrt();
        {
            let q_rot_ro = saved.q_rot.slice(0..nd);
            let k_rot_ro = saved.k_rot.slice(0..nkvd);
            let v_ro = saved.v.slice(0..nkvd);
            let mut o_out = saved.attn_raw.slice_mut(0..nd);
            let mut lse_out = saved.lse.slice_mut(0..b * hq * t);
            bank.flash_attn_bf16_fwd(
                env,
                &q_rot_ro,
                &k_rot_ro,
                &v_ro,
                &mut o_out,
                &mut lse_out,
                pm_buf.as_mut(),
                b,
                t,
                hq,
                hkv,
                dh,
                attn_scale,
                true,
                0,
                prefix_len_audit,
            )?;
        }

        let prefix_attn_mean = if let Some(ref pm) = pm_buf {
            let host = env.stream.clone_dtoh(pm)?;
            let mut sum = 0.0f64;
            let mut cnt = 0usize;
            for bi in 0..b {
                for hi in 0..hq {
                    for ti in prefix_len_audit..t {
                        sum += host[(bi * hq + hi) * t + ti] as f64;
                        cnt += 1;
                    }
                }
            }
            if cnt > 0 {
                (sum / cnt as f64) as f32
            } else {
                0.0
            }
        } else {
            0.0
        };

        // 6. W_o projection (+ pass LoRA + task LoRA) -> tmp_nd_a
        {
            let attn_raw_ro = saved.attn_raw.slice(0..nd);
            let mut attn_out = tmp.tmp_nd_a.slice_mut(0..nd);
            env.gemm_bf16(
                false,
                false,
                n,
                d,
                d,
                1.0,
                &attn_raw_ro,
                self.w_o.bf16_ref()?,
                0.0,
                &mut attn_out,
            )?;
            if let (Some(pi), Some(tmps)) = (lora_idx, saved.pass_lora_tmps.as_mut()) {
                let lp = &self.pass_loras[pi];
                let mut to = tmps[3].slice_mut(0..n * r);
                bank.lora_fwd_bf16(
                    env,
                    &attn_raw_ro,
                    lp.o.a.bf16_ref()?,
                    lp.o.b.bf16_ref()?,
                    &mut to,
                    &mut attn_out,
                    n,
                    d,
                    r,
                    d,
                    lscale,
                    true,
                )?;
            }
            if let (Some(tl), Some(tmps)) = (self.task_lora.as_ref(), saved.task_lora_tmps.as_mut())
            {
                let mut to = tmps[3].slice_mut(0..n * tr);
                bank.lora_fwd_bf16(
                    env,
                    &attn_raw_ro,
                    tl.o.a.bf16_ref()?,
                    tl.o.b.bf16_ref()?,
                    &mut to,
                    &mut attn_out,
                    n,
                    d,
                    tr,
                    d,
                    tscale,
                    true,
                )?;
            }
        }

        // 7. Sandwich post-Attn residual + RMSNorm
        {
            let attn_out_ro = tmp.tmp_nd_a.slice(0..nd);
            let mut z1 = saved.z1.slice_mut(0..nd);
            let mut x_mid = saved.x_mid.slice_mut(0..nd);
            let mut inv_r2 = saved.inv_r2.slice_mut(0..n);
            bank.sandwich_res_rmsnorm_fwd_bf16(
                env,
                x,
                &attn_out_ro,
                &self.n2.data,
                &mut z1,
                &mut x_mid,
                &mut inv_r2,
                n,
                d,
                res_scale,
                cfg.rms_eps,
            )?;
        }

        // 8. Pre-FFN RMSNorm
        {
            let x_mid_ro = saved.x_mid.slice(0..nd);
            let mut x_n3 = saved.x_n3.slice_mut(0..nd);
            let mut inv_r3 = saved.inv_r3.slice_mut(0..n);
            bank.rmsnorm_fwd_bf16(
                env,
                &x_mid_ro,
                &self.n3.data,
                &mut x_n3,
                &mut inv_r3,
                n,
                d,
                cfg.rms_eps,
            )?;
        }

        // 9. Optional FFN read-gate blend
        if let (Some((ma, mb)), Some(rgs)) = (msg, &self.read_gates) {
            let x_n3_ro = saved.x_n3.slice(0..nd);
            let mut xf = tmp.x_ffn_in.as_mut().unwrap().slice_mut(0..nd);
            bank.read_gate_blend_fwd_bf16(
                env,
                &x_n3_ro,
                ma,
                mb,
                &rgs[3].gate.data,
                &rgs[3].wa.data,
                &rgs[3].wb.data,
                &mut xf,
                n,
                d,
            )?;
        }

        // 10. SwiGLU MLP forward
        {
            let xff_ro = if use_rg {
                tmp.x_ffn_in.as_ref().unwrap().slice(0..nd)
            } else {
                saved.x_n3.slice(0..nd)
            };
            let mut u = saved.u.slice_mut(0..ndff);
            let mut v_ff = saved.v_ff.slice_mut(0..ndff);
            env.gemm_bf16(
                false,
                false,
                n,
                d_ff,
                d,
                1.0,
                &xff_ro,
                self.w_gate.bf16_ref()?,
                0.0,
                &mut u,
            )?;
            env.gemm_bf16(
                false,
                false,
                n,
                d_ff,
                d,
                1.0,
                &xff_ro,
                self.w_up.bf16_ref()?,
                0.0,
                &mut v_ff,
            )?;
            if let (Some(pi), Some(tmps)) = (lora_idx, saved.pass_lora_tmps.as_mut()) {
                let lp = &self.pass_loras[pi];
                {
                    let mut tg = tmps[4].slice_mut(0..n * r);
                    bank.lora_fwd_bf16(
                        env,
                        &xff_ro,
                        lp.gate.a.bf16_ref()?,
                        lp.gate.b.bf16_ref()?,
                        &mut tg,
                        &mut u,
                        n,
                        d,
                        r,
                        d_ff,
                        lscale,
                        true,
                    )?;
                }
                {
                    let mut tu = tmps[5].slice_mut(0..n * r);
                    bank.lora_fwd_bf16(
                        env,
                        &xff_ro,
                        lp.up.a.bf16_ref()?,
                        lp.up.b.bf16_ref()?,
                        &mut tu,
                        &mut v_ff,
                        n,
                        d,
                        r,
                        d_ff,
                        lscale,
                        true,
                    )?;
                }
            }
            if let (Some(tl), Some(tmps)) = (self.task_lora.as_ref(), saved.task_lora_tmps.as_mut())
            {
                {
                    let mut tg = tmps[4].slice_mut(0..n * tr);
                    bank.lora_fwd_bf16(
                        env,
                        &xff_ro,
                        tl.gate.a.bf16_ref()?,
                        tl.gate.b.bf16_ref()?,
                        &mut tg,
                        &mut u,
                        n,
                        d,
                        tr,
                        d_ff,
                        tscale,
                        true,
                    )?;
                }
                {
                    let mut tu = tmps[5].slice_mut(0..n * tr);
                    bank.lora_fwd_bf16(
                        env,
                        &xff_ro,
                        tl.up.a.bf16_ref()?,
                        tl.up.b.bf16_ref()?,
                        &mut tu,
                        &mut v_ff,
                        n,
                        d,
                        tr,
                        d_ff,
                        tscale,
                        true,
                    )?;
                }
            }
        }
        {
            let u_ro = saved.u.slice(0..ndff);
            let v_ro = saved.v_ff.slice(0..ndff);
            let mut swig = tmp.swig.slice_mut(0..ndff);
            bank.swiglu_fwd_bf16(env, &u_ro, &v_ro, &mut swig, ndff)?;
        }
        {
            let swig_ro = tmp.swig.slice(0..ndff);
            let mut ffn_out = tmp.tmp_nd_a.slice_mut(0..nd);
            env.gemm_bf16(
                false,
                false,
                n,
                d,
                d_ff,
                1.0,
                &swig_ro,
                self.w_down.bf16_ref()?,
                0.0,
                &mut ffn_out,
            )?;
            if let (Some(pi), Some(tmps)) = (lora_idx, saved.pass_lora_tmps.as_mut()) {
                let lp = &self.pass_loras[pi];
                let mut td = tmps[6].slice_mut(0..n * r);
                bank.lora_fwd_bf16(
                    env,
                    &swig_ro,
                    lp.down.a.bf16_ref()?,
                    lp.down.b.bf16_ref()?,
                    &mut td,
                    &mut ffn_out,
                    n,
                    d_ff,
                    r,
                    d,
                    lscale,
                    true,
                )?;
            }
            if let (Some(tl), Some(tmps)) = (self.task_lora.as_ref(), saved.task_lora_tmps.as_mut())
            {
                let mut td = tmps[6].slice_mut(0..n * tr);
                bank.lora_fwd_bf16(
                    env,
                    &swig_ro,
                    tl.down.a.bf16_ref()?,
                    tl.down.b.bf16_ref()?,
                    &mut td,
                    &mut ffn_out,
                    n,
                    d_ff,
                    tr,
                    d,
                    tscale,
                    true,
                )?;
            }
        }

        // 11. Sandwich post-FFN residual + RMSNorm -> y_out
        {
            let x_mid_ro = saved.x_mid.slice(0..nd);
            let ffn_out_ro = tmp.tmp_nd_a.slice(0..nd);
            let mut z2 = saved.z2.slice_mut(0..nd);
            let mut inv_r4 = saved.inv_r4.slice_mut(0..n);
            bank.sandwich_res_rmsnorm_fwd_bf16(
                env,
                &x_mid_ro,
                &ffn_out_ro,
                &self.n4.data,
                &mut z2,
                y_out,
                &mut inv_r4,
                n,
                d,
                res_scale,
                cfg.rms_eps,
            )?;
        }

        Ok(prefix_attn_mean)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_bf16(
        &self,
        env: &CudaEnv,
        bank: &KernelBank,
        cfg: &ModelConfig,
        x: &CudaSlice<bf16>,
        y_out: &mut CudaSlice<bf16>,
        scratch: &mut Bf16LayerScratch,
        msg: Option<(&CudaSlice<bf16>, &CudaSlice<bf16>)>,
        lora_pass: Option<usize>,
        b: usize,
        t: usize,
        res_scale: f32,
        prefix_len_audit: usize,
    ) -> Result<f32> {
        self.forward_bf16_with_saved(
            env,
            bank,
            cfg,
            x,
            y_out,
            &mut scratch.saved,
            &mut scratch.tmp,
            msg,
            lora_pass,
            b,
            t,
            res_scale,
            prefix_len_audit,
        )
    }

    /// BF16 Tensor-Core + FlashAttention-2 layer backward directly from `saved` (ZERO GEMM/FlashAttn recompute!).
    /// Recomputes cheap elementwise `swig` and `read_gate` blends on the fly in `tmp`, and skips `dW` GEMMs
    /// on frozen base weights (`!param.is_trainable()`) for maximum PEFT throughput.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn backward_bf16_with_saved(
        &mut self,
        env: &CudaEnv,
        bank: &KernelBank,
        cfg: &ModelConfig,
        x_in: &CudaSlice<bf16>,
        dy: &CudaSlice<bf16>,
        dx_out: &mut CudaSlice<bf16>,
        saved: &Bf16LayerSaved,
        tmp: &mut Bf16LayerTmp,
        msg: Option<(&CudaSlice<bf16>, &CudaSlice<bf16>)>,
        mut dmsg_accum: Option<(&mut CudaSlice<bf16>, &mut CudaSlice<bf16>)>,
        lora_pass: Option<usize>,
        b: usize,
        t: usize,
        res_scale: f32,
    ) -> Result<()> {
        let n = b * t;
        let d = cfg.d_model;
        let kv_d = cfg.kv_dim();
        let d_ff = cfg.d_ff;
        let hq = cfg.n_heads;
        let hkv = cfg.n_kv_heads;
        let dh = cfg.head_dim();
        let lora_idx = lora_pass.filter(|&p| p < self.pass_loras.len() && cfg.lora_rank > 0);
        let r = cfg.lora_rank;
        let lscale = cfg.lora_scale();
        let tr = cfg.task_lora_rank;
        let tscale = cfg.task_lora_scale();

        let nd = n * d;
        let nkvd = n * kv_d;
        let ndff = n * d_ff;
        let use_rg = msg.is_some() && self.read_gates.is_some();

        // 11. Fused sandwich post-FFN bwd: dz2 -> tmp_nd_a, dffn_out -> tmp_nd_b
        {
            let z2_ro = saved.z2.slice(0..nd);
            let inv_r4_ro = saved.inv_r4.slice(0..n);
            let mut dz2 = tmp.tmp_nd_a.slice_mut(0..nd);
            let mut dffn_out = tmp.tmp_nd_b.slice_mut(0..nd);
            let dw = self.n4.grad.as_mut().unwrap_or(&mut tmp.dummy_dw_d);
            bank.sandwich_res_rmsnorm_bwd_bf16(
                env,
                dy,
                &z2_ro,
                &self.n4.data,
                &inv_r4_ro,
                &mut dz2,
                &mut dffn_out,
                dw,
                n,
                d,
                res_scale,
            )?;
        }

        // 10. SwiGLU MLP bwd: recompute cheap elementwise swig = silu(u)*v from saved u, v_ff
        {
            let u_ro = saved.u.slice(0..ndff);
            let v_ro = saved.v_ff.slice(0..ndff);
            let mut swig = tmp.swig.slice_mut(0..ndff);
            bank.swiglu_fwd_bf16(env, &u_ro, &v_ro, &mut swig, ndff)?;
        }
        {
            let swig_ro = tmp.swig.slice(0..ndff);
            let dffn_ro = tmp.tmp_nd_b.slice(0..nd);
            let mut dswig = tmp.tmp_dff_a.slice_mut(0..ndff);
            linear_bwd_bf16(
                env,
                &swig_ro,
                &dffn_ro,
                &mut self.w_down,
                &mut dswig,
                n,
                d_ff,
                d,
                0.0,
            )?;
            if let (Some(pi), Some(tmps), Some(dtmp_all)) =
                (lora_idx, saved.pass_lora_tmps.as_ref(), tmp.dtmp_r.as_mut())
            {
                let t6 = tmps[6].slice(0..n * r);
                let mut dtmp = dtmp_all.slice_mut(0..n * r);
                lora_bwd_bf16_param(
                    env,
                    bank,
                    &dffn_ro,
                    &swig_ro,
                    &mut self.pass_loras[pi].down,
                    &t6,
                    &mut dtmp,
                    &mut dswig,
                    n,
                    d_ff,
                    r,
                    d,
                    lscale,
                )?;
            }
            if let (Some(tl), Some(tmps), Some(dtmp_all)) = (
                self.task_lora.as_mut(),
                saved.task_lora_tmps.as_ref(),
                tmp.dtmp_r.as_mut(),
            ) {
                let t6 = tmps[6].slice(0..n * tr);
                let mut dtmp = dtmp_all.slice_mut(0..n * tr);
                lora_bwd_bf16_param(
                    env,
                    bank,
                    &dffn_ro,
                    &swig_ro,
                    &mut tl.down,
                    &t6,
                    &mut dtmp,
                    &mut dswig,
                    n,
                    d_ff,
                    tr,
                    d,
                    tscale,
                )?;
            }
        }
        {
            let dswig_ro = tmp.tmp_dff_a.slice(0..ndff);
            let u_ro = saved.u.slice(0..ndff);
            let v_ro = saved.v_ff.slice(0..ndff);
            let mut du = tmp.tmp_dff_b.slice_mut(0..ndff);
            let mut dv_ff = tmp.tmp_dff_c.slice_mut(0..ndff);
            bank.swiglu_bwd_bf16(env, &dswig_ro, &u_ro, &v_ro, &mut du, &mut dv_ff, ndff)?;
        }
        // Recompute cheap elementwise FFN read-gate input x_ffn_in if read_gates active
        if let (Some((ma, mb)), Some(rgs)) = (msg, &self.read_gates) {
            let x_n3_ro = saved.x_n3.slice(0..nd);
            let mut xf = tmp.x_ffn_in.as_mut().unwrap().slice_mut(0..nd);
            bank.read_gate_blend_fwd_bf16(
                env,
                &x_n3_ro,
                ma,
                mb,
                &rgs[3].gate.data,
                &rgs[3].wa.data,
                &rgs[3].wb.data,
                &mut xf,
                n,
                d,
            )?;
        }
        {
            let xff_ro = if use_rg {
                tmp.x_ffn_in.as_ref().unwrap().slice(0..nd)
            } else {
                saved.x_n3.slice(0..nd)
            };
            let du_ro = tmp.tmp_dff_b.slice(0..ndff);
            let dv_ro = tmp.tmp_dff_c.slice(0..ndff);
            let mut dx_ffn_in = tmp.tmp_nd_b.slice_mut(0..nd);
            linear_bwd_bf16(
                env,
                &xff_ro,
                &du_ro,
                &mut self.w_gate,
                &mut dx_ffn_in,
                n,
                d,
                d_ff,
                0.0,
            )?;
            linear_bwd_bf16(
                env,
                &xff_ro,
                &dv_ro,
                &mut self.w_up,
                &mut dx_ffn_in,
                n,
                d,
                d_ff,
                1.0,
            )?;
            if let (Some(pi), Some(tmps), Some(dtmp_all)) =
                (lora_idx, saved.pass_lora_tmps.as_ref(), tmp.dtmp_r.as_mut())
            {
                let t4 = tmps[4].slice(0..n * r);
                let t5 = tmps[5].slice(0..n * r);
                let mut dtmp = dtmp_all.slice_mut(0..n * r);
                lora_bwd_bf16_param(
                    env,
                    bank,
                    &du_ro,
                    &xff_ro,
                    &mut self.pass_loras[pi].gate,
                    &t4,
                    &mut dtmp,
                    &mut dx_ffn_in,
                    n,
                    d,
                    r,
                    d_ff,
                    lscale,
                )?;
                lora_bwd_bf16_param(
                    env,
                    bank,
                    &dv_ro,
                    &xff_ro,
                    &mut self.pass_loras[pi].up,
                    &t5,
                    &mut dtmp,
                    &mut dx_ffn_in,
                    n,
                    d,
                    r,
                    d_ff,
                    lscale,
                )?;
            }
            if let (Some(tl), Some(tmps), Some(dtmp_all)) = (
                self.task_lora.as_mut(),
                saved.task_lora_tmps.as_ref(),
                tmp.dtmp_r.as_mut(),
            ) {
                let t4 = tmps[4].slice(0..n * tr);
                let t5 = tmps[5].slice(0..n * tr);
                let mut dtmp = dtmp_all.slice_mut(0..n * tr);
                lora_bwd_bf16_param(
                    env,
                    bank,
                    &du_ro,
                    &xff_ro,
                    &mut tl.gate,
                    &t4,
                    &mut dtmp,
                    &mut dx_ffn_in,
                    n,
                    d,
                    tr,
                    d_ff,
                    tscale,
                )?;
                lora_bwd_bf16_param(
                    env,
                    bank,
                    &dv_ro,
                    &xff_ro,
                    &mut tl.up,
                    &t5,
                    &mut dtmp,
                    &mut dx_ffn_in,
                    n,
                    d,
                    tr,
                    d_ff,
                    tscale,
                )?;
            }
        }

        // 9. FFN read-gate bwd -> dx_n3 in tmp_nd_c (if rg) or tmp_nd_b (if no rg); ZERO memcpy_dtod via swap!
        let dx_n3_in_c = if let (Some((ma, mb)), Some(rgs)) = (msg, self.read_gates.as_mut()) {
            {
                let dx_ffn_ro = tmp.tmp_nd_b.slice(0..nd);
                let mut dx_n3 = tmp.tmp_nd_c.slice_mut(0..nd);
                let mut dma_t = tmp.tmp_nd_d.slice_mut(0..nd);
                let mut dmb_t = tmp.tmp_nd_e.slice_mut(0..nd);
                let mut dummy_a = None;
                let mut dummy_b = None;
                let dg = rgs[3].gate.grad.as_mut().unwrap_or(&mut tmp.dummy_dw_d);
                let dwa = match rgs[3].wa.grad.as_mut() {
                    Some(g) => g,
                    None => dummy_a.insert(env.alloc_f32(d)?),
                };
                let dwb = match rgs[3].wb.grad.as_mut() {
                    Some(g) => g,
                    None => dummy_b.insert(env.alloc_f32(d)?),
                };
                bank.read_gate_blend_bwd_bf16(
                    env,
                    &dx_ffn_ro,
                    ma,
                    mb,
                    &rgs[3].gate.data,
                    &rgs[3].wa.data,
                    &rgs[3].wb.data,
                    &mut dx_n3,
                    &mut dma_t,
                    &mut dmb_t,
                    dg,
                    dwa,
                    dwb,
                    n,
                    d,
                )?;
            }
            if let Some((dma_acc, dmb_acc)) = dmsg_accum.as_mut() {
                if dma_acc.len() == tmp.tmp_nd_f.len() {
                    {
                        let dma_ro = tmp.tmp_nd_d.slice(0..nd);
                        let mut tf = tmp.tmp_nd_f.slice_mut(0..nd);
                        bank.add_bf16(env, &**dma_acc, &dma_ro, &mut tf, nd)?;
                    }
                    std::mem::swap(*dma_acc, &mut tmp.tmp_nd_f);
                    {
                        let dmb_ro = tmp.tmp_nd_e.slice(0..nd);
                        let mut tf = tmp.tmp_nd_f.slice_mut(0..nd);
                        bank.add_bf16(env, &**dmb_acc, &dmb_ro, &mut tf, nd)?;
                    }
                    std::mem::swap(*dmb_acc, &mut tmp.tmp_nd_f);
                } else {
                    let dma_ro = tmp.tmp_nd_d.slice(0..nd);
                    let dmb_ro = tmp.tmp_nd_e.slice(0..nd);
                    let mut tf = tmp.tmp_nd_f.slice_mut(0..nd);
                    bank.add_bf16(env, &**dma_acc, &dma_ro, &mut tf, nd)?;
                    env.stream.memcpy_dtod(&tf, *dma_acc)?;
                    bank.add_bf16(env, &**dmb_acc, &dmb_ro, &mut tf, nd)?;
                    env.stream.memcpy_dtod(&tf, *dmb_acc)?;
                }
            }
            true
        } else {
            false
        };

        // 8. Pre-FFN RMSNorm bwd + combine with dz2 (tmp_nd_a) -> dx_mid in tmp_nd_b
        {
            let x_mid_ro = saved.x_mid.slice(0..nd);
            let inv_r3_ro = saved.inv_r3.slice(0..n);
            let mut dx_mid_ffn = tmp.tmp_nd_d.slice_mut(0..nd);
            let dw = self.n3.grad.as_mut().unwrap_or(&mut tmp.dummy_dw_d);
            if dx_n3_in_c {
                let dx_n3_ro = tmp.tmp_nd_c.slice(0..nd);
                bank.rmsnorm_bwd_bf16(
                    env,
                    &dx_n3_ro,
                    &x_mid_ro,
                    &self.n3.data,
                    &inv_r3_ro,
                    &mut dx_mid_ffn,
                    dw,
                    n,
                    d,
                )?;
            } else {
                let dx_n3_ro = tmp.tmp_nd_b.slice(0..nd);
                bank.rmsnorm_bwd_bf16(
                    env,
                    &dx_n3_ro,
                    &x_mid_ro,
                    &self.n3.data,
                    &inv_r3_ro,
                    &mut dx_mid_ffn,
                    dw,
                    n,
                    d,
                )?;
            }
        }
        {
            let dz2_ro = tmp.tmp_nd_a.slice(0..nd);
            let dx_mid_ffn_ro = tmp.tmp_nd_d.slice(0..nd);
            let mut dx_mid = tmp.tmp_nd_b.slice_mut(0..nd);
            bank.add_bf16(env, &dz2_ro, &dx_mid_ffn_ro, &mut dx_mid, nd)?;
        }

        // 7. Fused sandwich post-Attn bwd: dz1 -> tmp_nd_a, dattn_out -> tmp_nd_c
        {
            let dx_mid_ro = tmp.tmp_nd_b.slice(0..nd);
            let z1_ro = saved.z1.slice(0..nd);
            let inv_r2_ro = saved.inv_r2.slice(0..n);
            let mut dz1 = tmp.tmp_nd_a.slice_mut(0..nd);
            let mut dattn_out = tmp.tmp_nd_c.slice_mut(0..nd);
            let dw = self.n2.grad.as_mut().unwrap_or(&mut tmp.dummy_dw_d);
            bank.sandwich_res_rmsnorm_bwd_bf16(
                env,
                &dx_mid_ro,
                &z1_ro,
                &self.n2.data,
                &inv_r2_ro,
                &mut dz1,
                &mut dattn_out,
                dw,
                n,
                d,
                res_scale,
            )?;
        }

        // 6. W_o bwd: dattn_raw -> tmp_nd_b
        {
            let attn_raw_ro = saved.attn_raw.slice(0..nd);
            let dattn_out_ro = tmp.tmp_nd_c.slice(0..nd);
            let mut dattn_raw = tmp.tmp_nd_b.slice_mut(0..nd);
            linear_bwd_bf16(
                env,
                &attn_raw_ro,
                &dattn_out_ro,
                &mut self.w_o,
                &mut dattn_raw,
                n,
                d,
                d,
                0.0,
            )?;
            if let (Some(pi), Some(tmps), Some(dtmp_all)) =
                (lora_idx, saved.pass_lora_tmps.as_ref(), tmp.dtmp_r.as_mut())
            {
                let t3 = tmps[3].slice(0..n * r);
                let mut dtmp = dtmp_all.slice_mut(0..n * r);
                lora_bwd_bf16_param(
                    env,
                    bank,
                    &dattn_out_ro,
                    &attn_raw_ro,
                    &mut self.pass_loras[pi].o,
                    &t3,
                    &mut dtmp,
                    &mut dattn_raw,
                    n,
                    d,
                    r,
                    d,
                    lscale,
                )?;
            }
            if let (Some(tl), Some(tmps), Some(dtmp_all)) = (
                self.task_lora.as_mut(),
                saved.task_lora_tmps.as_ref(),
                tmp.dtmp_r.as_mut(),
            ) {
                let t3 = tmps[3].slice(0..n * tr);
                let mut dtmp = dtmp_all.slice_mut(0..n * tr);
                lora_bwd_bf16_param(
                    env,
                    bank,
                    &dattn_out_ro,
                    &attn_raw_ro,
                    &mut tl.o,
                    &t3,
                    &mut dtmp,
                    &mut dattn_raw,
                    n,
                    d,
                    tr,
                    d,
                    tscale,
                )?;
            }
        }

        // 5. SM 8.6 BF16 Tensor-Core FlashAttention-2 backward: dq_rot -> tmp_nd_c, dk_rot -> tmp_kvd_a, dv -> tmp_kvd_b
        {
            let q_rot_ro = saved.q_rot.slice(0..nd);
            let k_rot_ro = saved.k_rot.slice(0..nkvd);
            let v_ro = saved.v.slice(0..nkvd);
            let o_ro = saved.attn_raw.slice(0..nd);
            let do_ro = tmp.tmp_nd_b.slice(0..nd);
            let lse_ro = saved.lse.slice(0..b * hq * t);
            let mut dq_rot = tmp.tmp_nd_c.slice_mut(0..nd);
            let mut dk_rot = tmp.tmp_kvd_a.slice_mut(0..nkvd);
            let mut dv = tmp.tmp_kvd_b.slice_mut(0..nkvd);
            let attn_scale = 1.0f32 / (dh as f32).sqrt();
            bank.flash_attn_bf16_bwd(
                env,
                &q_rot_ro,
                &k_rot_ro,
                &v_ro,
                &o_ro,
                &do_ro,
                &lse_ro,
                &mut tmp.d_scratch,
                &mut dq_rot,
                &mut dk_rot,
                &mut dv,
                b,
                t,
                hq,
                hkv,
                dh,
                attn_scale,
                true,
                0,
            )?;
        }

        // 4. RoPE bwd: dq_pre -> tmp_nd_b, dk_pre -> tmp_kvd_c
        {
            let dq_rot_ro = tmp.tmp_nd_c.slice(0..nd);
            let dk_rot_ro = tmp.tmp_kvd_a.slice(0..nkvd);
            let mut dq_pre = tmp.tmp_nd_b.slice_mut(0..nd);
            let mut dk_pre = tmp.tmp_kvd_c.slice_mut(0..nkvd);
            bank.rope_bf16_offset(
                env,
                &dq_rot_ro,
                &mut dq_pre,
                b,
                t,
                hq,
                dh,
                cfg.rope_theta,
                0,
                true,
            )?;
            bank.rope_bf16_offset(
                env,
                &dk_rot_ro,
                &mut dk_pre,
                b,
                t,
                hkv,
                dh,
                cfg.rope_theta,
                0,
                true,
            )?;
        }

        // 3. Recompute cheap elementwise Q/K/V read-gate inputs if read_gates active, then Q/K/V proj bwd
        if let (Some((ma, mb)), Some(rgs)) = (msg, &self.read_gates) {
            let x_n1_ro = saved.x_n1.slice(0..nd);
            let mut xq = tmp.x_q_in.as_mut().unwrap().slice_mut(0..nd);
            let mut xk = tmp.x_k_in.as_mut().unwrap().slice_mut(0..nd);
            let mut xv = tmp.x_v_in.as_mut().unwrap().slice_mut(0..nd);
            bank.read_gate_blend_fwd_bf16(
                env,
                &x_n1_ro,
                ma,
                mb,
                &rgs[0].gate.data,
                &rgs[0].wa.data,
                &rgs[0].wb.data,
                &mut xq,
                n,
                d,
            )?;
            bank.read_gate_blend_fwd_bf16(
                env,
                &x_n1_ro,
                ma,
                mb,
                &rgs[1].gate.data,
                &rgs[1].wa.data,
                &rgs[1].wb.data,
                &mut xk,
                n,
                d,
            )?;
            bank.read_gate_blend_fwd_bf16(
                env,
                &x_n1_ro,
                ma,
                mb,
                &rgs[2].gate.data,
                &rgs[2].wa.data,
                &rgs[2].wb.data,
                &mut xv,
                n,
                d,
            )?;
        }
        {
            let xq_ro = if use_rg {
                tmp.x_q_in.as_ref().unwrap().slice(0..nd)
            } else {
                saved.x_n1.slice(0..nd)
            };
            let xk_ro = if use_rg {
                tmp.x_k_in.as_ref().unwrap().slice(0..nd)
            } else {
                saved.x_n1.slice(0..nd)
            };
            let xv_ro = if use_rg {
                tmp.x_v_in.as_ref().unwrap().slice(0..nd)
            } else {
                saved.x_n1.slice(0..nd)
            };
            let dq_ro = tmp.tmp_nd_b.slice(0..nd);
            let dk_ro = tmp.tmp_kvd_c.slice(0..nkvd);
            let dv_ro = tmp.tmp_kvd_b.slice(0..nkvd);
            let mut dx_q = tmp.tmp_nd_c.slice_mut(0..nd);
            let mut dx_k = tmp.tmp_nd_d.slice_mut(0..nd);
            let mut dx_v = tmp.tmp_nd_e.slice_mut(0..nd);

            linear_bwd_bf16(env, &xq_ro, &dq_ro, &mut self.w_q, &mut dx_q, n, d, d, 0.0)?;
            linear_bwd_bf16(
                env,
                &xk_ro,
                &dk_ro,
                &mut self.w_k,
                &mut dx_k,
                n,
                d,
                kv_d,
                0.0,
            )?;
            linear_bwd_bf16(
                env,
                &xv_ro,
                &dv_ro,
                &mut self.w_v,
                &mut dx_v,
                n,
                d,
                kv_d,
                0.0,
            )?;

            if let (Some(pi), Some(tmps), Some(dtmp_all)) =
                (lora_idx, saved.pass_lora_tmps.as_ref(), tmp.dtmp_r.as_mut())
            {
                let t0 = tmps[0].slice(0..n * r);
                let t1 = tmps[1].slice(0..n * r);
                let t2 = tmps[2].slice(0..n * r);
                let mut dtmp = dtmp_all.slice_mut(0..n * r);
                lora_bwd_bf16_param(
                    env,
                    bank,
                    &dq_ro,
                    &xq_ro,
                    &mut self.pass_loras[pi].q,
                    &t0,
                    &mut dtmp,
                    &mut dx_q,
                    n,
                    d,
                    r,
                    d,
                    lscale,
                )?;
                lora_bwd_bf16_param(
                    env,
                    bank,
                    &dk_ro,
                    &xk_ro,
                    &mut self.pass_loras[pi].k,
                    &t1,
                    &mut dtmp,
                    &mut dx_k,
                    n,
                    d,
                    r,
                    kv_d,
                    lscale,
                )?;
                lora_bwd_bf16_param(
                    env,
                    bank,
                    &dv_ro,
                    &xv_ro,
                    &mut self.pass_loras[pi].v,
                    &t2,
                    &mut dtmp,
                    &mut dx_v,
                    n,
                    d,
                    r,
                    kv_d,
                    lscale,
                )?;
            }
            if let (Some(tl), Some(tmps), Some(dtmp_all)) = (
                self.task_lora.as_mut(),
                saved.task_lora_tmps.as_ref(),
                tmp.dtmp_r.as_mut(),
            ) {
                let t0 = tmps[0].slice(0..n * tr);
                let t1 = tmps[1].slice(0..n * tr);
                let t2 = tmps[2].slice(0..n * tr);
                let mut dtmp = dtmp_all.slice_mut(0..n * tr);
                lora_bwd_bf16_param(
                    env, bank, &dq_ro, &xq_ro, &mut tl.q, &t0, &mut dtmp, &mut dx_q, n, d, tr, d,
                    tscale,
                )?;
                lora_bwd_bf16_param(
                    env, bank, &dk_ro, &xk_ro, &mut tl.k, &t1, &mut dtmp, &mut dx_k, n, d, tr,
                    kv_d, tscale,
                )?;
                lora_bwd_bf16_param(
                    env, bank, &dv_ro, &xv_ro, &mut tl.v, &t2, &mut dtmp, &mut dx_v, n, d, tr,
                    kv_d, tscale,
                )?;
            }
        }

        // 2. Q/K/V read-gate bwd -> dx_n1 in tmp_nd_b (ZERO memcpy_dtod via swap!)
        if let (Some((ma, mb)), Some(rgs)) = (msg, self.read_gates.as_mut()) {
            let mut dummy_a = None;
            let mut dummy_b = None;
            let accum_dmsg =
                |dmsg_accum: &mut Option<(&mut CudaSlice<bf16>, &mut CudaSlice<bf16>)>,
                 dma_src: &CudaSlice<bf16>,
                 dmb_src: &CudaSlice<bf16>,
                 scratch_c: &mut CudaSlice<bf16>|
                 -> Result<()> {
                    if let Some((dma_acc, dmb_acc)) = dmsg_accum.as_mut() {
                        if dma_acc.len() == scratch_c.len() {
                            {
                                let dma_ro = dma_src.slice(0..nd);
                                let mut tc = scratch_c.slice_mut(0..nd);
                                bank.add_bf16(env, &**dma_acc, &dma_ro, &mut tc, nd)?;
                            }
                            std::mem::swap(*dma_acc, scratch_c);
                            {
                                let dmb_ro = dmb_src.slice(0..nd);
                                let mut tc = scratch_c.slice_mut(0..nd);
                                bank.add_bf16(env, &**dmb_acc, &dmb_ro, &mut tc, nd)?;
                            }
                            std::mem::swap(*dmb_acc, scratch_c);
                        } else {
                            let dma_ro = dma_src.slice(0..nd);
                            let dmb_ro = dmb_src.slice(0..nd);
                            let mut tc = scratch_c.slice_mut(0..nd);
                            bank.add_bf16(env, &**dma_acc, &dma_ro, &mut tc, nd)?;
                            env.stream.memcpy_dtod(&tc, *dma_acc)?;
                            bank.add_bf16(env, &**dmb_acc, &dmb_ro, &mut tc, nd)?;
                            env.stream.memcpy_dtod(&tc, *dmb_acc)?;
                        }
                    }
                    Ok(())
                };

            // idx = 0: read dx_q (tmp_nd_c), write dx_part -> tmp_nd_b, dma -> tmp_nd_f, dmb -> tmp_nd_g
            {
                let dxi = tmp.tmp_nd_c.slice(0..nd);
                let mut dx_part = tmp.tmp_nd_b.slice_mut(0..nd);
                let mut dma_t = tmp.tmp_nd_f.slice_mut(0..nd);
                let mut dmb_t = tmp.tmp_nd_g.slice_mut(0..nd);
                let dg = rgs[0].gate.grad.as_mut().unwrap_or(&mut tmp.dummy_dw_d);
                let dwa = match rgs[0].wa.grad.as_mut() {
                    Some(g) => g,
                    None => dummy_a.get_or_insert(env.alloc_f32(d)?),
                };
                let dwb = match rgs[0].wb.grad.as_mut() {
                    Some(g) => g,
                    None => dummy_b.get_or_insert(env.alloc_f32(d)?),
                };
                bank.read_gate_blend_bwd_bf16(
                    env,
                    &dxi,
                    ma,
                    mb,
                    &rgs[0].gate.data,
                    &rgs[0].wa.data,
                    &rgs[0].wb.data,
                    &mut dx_part,
                    &mut dma_t,
                    &mut dmb_t,
                    dg,
                    dwa,
                    dwb,
                    n,
                    d,
                )?;
            }
            accum_dmsg(
                &mut dmsg_accum,
                &tmp.tmp_nd_f,
                &tmp.tmp_nd_g,
                &mut tmp.tmp_nd_c,
            )?;

            // idx = 1: read dx_k (tmp_nd_d), write dx_part -> tmp_nd_c, dma -> tmp_nd_f, dmb -> tmp_nd_g
            {
                let dxi = tmp.tmp_nd_d.slice(0..nd);
                let mut dx_part = tmp.tmp_nd_c.slice_mut(0..nd);
                let mut dma_t = tmp.tmp_nd_f.slice_mut(0..nd);
                let mut dmb_t = tmp.tmp_nd_g.slice_mut(0..nd);
                let dg = rgs[1].gate.grad.as_mut().unwrap_or(&mut tmp.dummy_dw_d);
                let dwa = match rgs[1].wa.grad.as_mut() {
                    Some(g) => g,
                    None => dummy_a.get_or_insert(env.alloc_f32(d)?),
                };
                let dwb = match rgs[1].wb.grad.as_mut() {
                    Some(g) => g,
                    None => dummy_b.get_or_insert(env.alloc_f32(d)?),
                };
                bank.read_gate_blend_bwd_bf16(
                    env,
                    &dxi,
                    ma,
                    mb,
                    &rgs[1].gate.data,
                    &rgs[1].wa.data,
                    &rgs[1].wb.data,
                    &mut dx_part,
                    &mut dma_t,
                    &mut dmb_t,
                    dg,
                    dwa,
                    dwb,
                    n,
                    d,
                )?;
            }
            {
                let b_ro = tmp.tmp_nd_b.slice(0..nd);
                let c_ro = tmp.tmp_nd_c.slice(0..nd);
                let mut d_mut = tmp.tmp_nd_d.slice_mut(0..nd);
                bank.add_bf16(env, &b_ro, &c_ro, &mut d_mut, nd)?;
            }
            std::mem::swap(&mut tmp.tmp_nd_b, &mut tmp.tmp_nd_d);
            accum_dmsg(
                &mut dmsg_accum,
                &tmp.tmp_nd_f,
                &tmp.tmp_nd_g,
                &mut tmp.tmp_nd_c,
            )?;

            // idx = 2: read dx_v (tmp_nd_e), write dx_part -> tmp_nd_c, dma -> tmp_nd_f, dmb -> tmp_nd_g
            {
                let dxi = tmp.tmp_nd_e.slice(0..nd);
                let mut dx_part = tmp.tmp_nd_c.slice_mut(0..nd);
                let mut dma_t = tmp.tmp_nd_f.slice_mut(0..nd);
                let mut dmb_t = tmp.tmp_nd_g.slice_mut(0..nd);
                let dg = rgs[2].gate.grad.as_mut().unwrap_or(&mut tmp.dummy_dw_d);
                let dwa = match rgs[2].wa.grad.as_mut() {
                    Some(g) => g,
                    None => dummy_a.get_or_insert(env.alloc_f32(d)?),
                };
                let dwb = match rgs[2].wb.grad.as_mut() {
                    Some(g) => g,
                    None => dummy_b.get_or_insert(env.alloc_f32(d)?),
                };
                bank.read_gate_blend_bwd_bf16(
                    env,
                    &dxi,
                    ma,
                    mb,
                    &rgs[2].gate.data,
                    &rgs[2].wa.data,
                    &rgs[2].wb.data,
                    &mut dx_part,
                    &mut dma_t,
                    &mut dmb_t,
                    dg,
                    dwa,
                    dwb,
                    n,
                    d,
                )?;
            }
            {
                let b_ro = tmp.tmp_nd_b.slice(0..nd);
                let c_ro = tmp.tmp_nd_c.slice(0..nd);
                let mut e_mut = tmp.tmp_nd_e.slice_mut(0..nd);
                bank.add_bf16(env, &b_ro, &c_ro, &mut e_mut, nd)?;
            }
            std::mem::swap(&mut tmp.tmp_nd_b, &mut tmp.tmp_nd_e);
            accum_dmsg(
                &mut dmsg_accum,
                &tmp.tmp_nd_f,
                &tmp.tmp_nd_g,
                &mut tmp.tmp_nd_c,
            )?;
        } else {
            let c_ro = tmp.tmp_nd_c.slice(0..nd);
            let d_ro = tmp.tmp_nd_d.slice(0..nd);
            let mut f_mut = tmp.tmp_nd_f.slice_mut(0..nd);
            bank.add_bf16(env, &c_ro, &d_ro, &mut f_mut, nd)?;
            let f_ro = tmp.tmp_nd_f.slice(0..nd);
            let e_ro = tmp.tmp_nd_e.slice(0..nd);
            let mut b_mut = tmp.tmp_nd_b.slice_mut(0..nd);
            bank.add_bf16(env, &f_ro, &e_ro, &mut b_mut, nd)?;
        }

        // 1. Pre-Attn RMSNorm bwd + combine with dz1 (tmp_nd_a) -> dx_out
        {
            let dx_n1_ro = tmp.tmp_nd_b.slice(0..nd);
            let inv_r1_ro = saved.inv_r1.slice(0..n);
            let mut dx_attn = tmp.tmp_nd_c.slice_mut(0..nd);
            let dw = self.n1.grad.as_mut().unwrap_or(&mut tmp.dummy_dw_d);
            bank.rmsnorm_bwd_bf16(
                env,
                &dx_n1_ro,
                x_in,
                &self.n1.data,
                &inv_r1_ro,
                &mut dx_attn,
                dw,
                n,
                d,
            )?;
        }
        {
            let dz1_ro = tmp.tmp_nd_a.slice(0..nd);
            let dx_attn_ro = tmp.tmp_nd_c.slice(0..nd);
            bank.add_bf16(env, &dz1_ro, &dx_attn_ro, dx_out, nd)?;
        }

        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn backward_bf16(
        &mut self,
        env: &CudaEnv,
        bank: &KernelBank,
        cfg: &ModelConfig,
        x_in: &CudaSlice<bf16>,
        dy: &CudaSlice<bf16>,
        dx_out: &mut CudaSlice<bf16>,
        scratch: &mut Bf16LayerScratch,
        msg: Option<(&CudaSlice<bf16>, &CudaSlice<bf16>)>,
        dmsg_accum: Option<(&mut CudaSlice<bf16>, &mut CudaSlice<bf16>)>,
        lora_pass: Option<usize>,
        b: usize,
        t: usize,
        res_scale: f32,
    ) -> Result<()> {
        self.backward_bf16_with_saved(
            env,
            bank,
            cfg,
            x_in,
            dy,
            dx_out,
            &scratch.saved,
            &mut scratch.tmp,
            msg,
            dmsg_accum,
            lora_pass,
            b,
            t,
            res_scale,
        )
    }
}
