//! Strict FP32 `TransformerLayer` forward/backward (gradcheck reference path).

use super::*;

impl TransformerLayer {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward(
        &self,
        env: &CudaEnv,
        bank: &KernelBank,
        cfg: &ModelConfig,
        x: &CudaSlice<f32>,
        msg: Option<(&CudaSlice<f32>, &CudaSlice<f32>)>,
        lora_pass: Option<usize>,
        b: usize,
        t: usize,
        res_scale: f32,
        prefix_len_audit: usize,
        save_cache: bool,
    ) -> Result<(CudaSlice<f32>, Option<LayerCache>)> {
        let n = b * t;
        let d = cfg.d_model;
        let kv_d = cfg.kv_dim();
        let d_ff = cfg.d_ff;
        let hq = cfg.n_heads;
        let hkv = cfg.n_kv_heads;
        let dh = cfg.head_dim();
        let strict = cfg.strict_fp32;
        let lora_idx = lora_pass.filter(|&p| p < self.pass_loras.len() && cfg.lora_rank > 0);
        let r = cfg.lora_rank;
        let lscale = cfg.lora_scale();
        let tr = cfg.task_lora_rank;
        let tscale = cfg.task_lora_scale();
        let has_task_lora = self.task_lora.is_some() && tr > 0;

        let mut x_n1 = env.alloc_uninit_f32(n * d)?;
        let mut inv_r1 = env.alloc_uninit_f32(n)?;
        bank.rmsnorm_fwd(
            env,
            x,
            &self.n1.data,
            &mut x_n1,
            &mut inv_r1,
            n,
            d,
            cfg.rms_eps,
        )?;

        let (x_q_opt, x_k_opt, x_v_opt) =
            if let (Some((ma, mb)), Some(rgs)) = (msg, &self.read_gates) {
                let mut xq = env.alloc_uninit_f32(n * d)?;
                let mut xk = env.alloc_uninit_f32(n * d)?;
                let mut xv = env.alloc_uninit_f32(n * d)?;
                bank.read_gate_blend_fwd(
                    env,
                    &x_n1,
                    ma,
                    mb,
                    &rgs[0].gate.data,
                    &rgs[0].wa.data,
                    &rgs[0].wb.data,
                    &mut xq,
                    n,
                    d,
                )?;
                bank.read_gate_blend_fwd(
                    env,
                    &x_n1,
                    ma,
                    mb,
                    &rgs[1].gate.data,
                    &rgs[1].wa.data,
                    &rgs[1].wb.data,
                    &mut xk,
                    n,
                    d,
                )?;
                bank.read_gate_blend_fwd(
                    env,
                    &x_n1,
                    ma,
                    mb,
                    &rgs[2].gate.data,
                    &rgs[2].wa.data,
                    &rgs[2].wb.data,
                    &mut xv,
                    n,
                    d,
                )?;
                (Some(xq), Some(xk), Some(xv))
            } else {
                (None, None, None)
            };
        let xq_ref = x_q_opt.as_ref().unwrap_or(&x_n1);
        let xk_ref = x_k_opt.as_ref().unwrap_or(&x_n1);
        let xv_ref = x_v_opt.as_ref().unwrap_or(&x_n1);

        let mut q_pre = env.alloc_uninit_f32(n * d)?;
        let mut k_pre = env.alloc_uninit_f32(n * kv_d)?;
        let mut v = env.alloc_uninit_f32(n * kv_d)?;
        Self::gemm(
            env,
            strict,
            false,
            false,
            n,
            d,
            d,
            1.0,
            xq_ref,
            &self.w_q.data,
            0.0,
            &mut q_pre,
        )?;
        Self::gemm(
            env,
            strict,
            false,
            false,
            n,
            kv_d,
            d,
            1.0,
            xk_ref,
            &self.w_k.data,
            0.0,
            &mut k_pre,
        )?;
        Self::gemm(
            env,
            strict,
            false,
            false,
            n,
            kv_d,
            d,
            1.0,
            xv_ref,
            &self.w_v.data,
            0.0,
            &mut v,
        )?;

        let mut lora_tmps = if let Some(pi) = lora_idx {
            let lp = &self.pass_loras[pi];
            let mut tq = env.alloc_uninit_f32(n * r)?;
            let mut tk = env.alloc_uninit_f32(n * r)?;
            let mut tv = env.alloc_uninit_f32(n * r)?;
            bank.lora_fwd_f32(
                env,
                xq_ref,
                &lp.q.a.data,
                &lp.q.b.data,
                &mut tq,
                &mut q_pre,
                n,
                d,
                r,
                d,
                lscale,
                true,
                strict,
            )?;
            bank.lora_fwd_f32(
                env,
                xk_ref,
                &lp.k.a.data,
                &lp.k.b.data,
                &mut tk,
                &mut k_pre,
                n,
                d,
                r,
                kv_d,
                lscale,
                true,
                strict,
            )?;
            bank.lora_fwd_f32(
                env,
                xv_ref,
                &lp.v.a.data,
                &lp.v.b.data,
                &mut tv,
                &mut v,
                n,
                d,
                r,
                kv_d,
                lscale,
                true,
                strict,
            )?;
            Some([
                tq,
                tk,
                tv,
                env.alloc_uninit_f32(n * r)?,
                env.alloc_uninit_f32(n * r)?,
                env.alloc_uninit_f32(n * r)?,
                env.alloc_uninit_f32(n * r)?,
            ])
        } else {
            None
        };

        let mut task_lora_tmps = if has_task_lora {
            let tl = self.task_lora.as_ref().unwrap();
            let mut tq = env.alloc_uninit_f32(n * tr)?;
            let mut tk = env.alloc_uninit_f32(n * tr)?;
            let mut tv = env.alloc_uninit_f32(n * tr)?;
            bank.lora_fwd_f32(
                env,
                xq_ref,
                &tl.q.a.data,
                &tl.q.b.data,
                &mut tq,
                &mut q_pre,
                n,
                d,
                tr,
                d,
                tscale,
                true,
                strict,
            )?;
            bank.lora_fwd_f32(
                env,
                xk_ref,
                &tl.k.a.data,
                &tl.k.b.data,
                &mut tk,
                &mut k_pre,
                n,
                d,
                tr,
                kv_d,
                tscale,
                true,
                strict,
            )?;
            bank.lora_fwd_f32(
                env,
                xv_ref,
                &tl.v.a.data,
                &tl.v.b.data,
                &mut tv,
                &mut v,
                n,
                d,
                tr,
                kv_d,
                tscale,
                true,
                strict,
            )?;
            Some([
                tq,
                tk,
                tv,
                env.alloc_uninit_f32(n * tr)?,
                env.alloc_uninit_f32(n * tr)?,
                env.alloc_uninit_f32(n * tr)?,
                env.alloc_uninit_f32(n * tr)?,
            ])
        } else {
            None
        };

        let mut q_rot = env.alloc_uninit_f32(n * d)?;
        let mut k_rot = env.alloc_uninit_f32(n * kv_d)?;
        bank.rope(env, &q_pre, &mut q_rot, b, t, hq, dh, cfg.rope_theta, false)?;
        bank.rope(
            env,
            &k_pre,
            &mut k_rot,
            b,
            t,
            hkv,
            dh,
            cfg.rope_theta,
            false,
        )?;
        drop(q_pre);
        drop(k_pre);

        let mut attn_raw = env.alloc_uninit_f32(n * d)?;
        let mut pm_buf = if prefix_len_audit > 0 {
            Some(env.alloc_f32(b * hq * t)?)
        } else {
            None
        };
        let attn_scale = 1.0f32 / (dh as f32).sqrt();
        bank.tc_attn_fwd(
            env,
            &q_rot,
            &k_rot,
            &v,
            &mut attn_raw,
            pm_buf.as_mut(),
            b,
            t,
            hq,
            hkv,
            dh,
            attn_scale,
            true,
            prefix_len_audit,
            strict,
        )?;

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

        let mut attn_out = env.alloc_uninit_f32(n * d)?;
        Self::gemm(
            env,
            strict,
            false,
            false,
            n,
            d,
            d,
            1.0,
            &attn_raw,
            &self.w_o.data,
            0.0,
            &mut attn_out,
        )?;
        if let (Some(pi), Some(tmps)) = (lora_idx, lora_tmps.as_mut()) {
            let lp = &self.pass_loras[pi];
            bank.lora_fwd_f32(
                env,
                &attn_raw,
                &lp.o.a.data,
                &lp.o.b.data,
                &mut tmps[3],
                &mut attn_out,
                n,
                d,
                r,
                d,
                lscale,
                true,
                strict,
            )?;
        }
        if let (Some(tl), Some(tmps)) = (self.task_lora.as_ref(), task_lora_tmps.as_mut()) {
            bank.lora_fwd_f32(
                env,
                &attn_raw,
                &tl.o.a.data,
                &tl.o.b.data,
                &mut tmps[3],
                &mut attn_out,
                n,
                d,
                tr,
                d,
                tscale,
                true,
                strict,
            )?;
        }

        let mut z1 = env.alloc_uninit_f32(n * d)?;
        let mut x_mid = env.alloc_uninit_f32(n * d)?;
        let mut inv_r2 = env.alloc_uninit_f32(n)?;
        bank.sandwich_res_rmsnorm_fwd(
            env,
            x,
            &attn_out,
            &self.n2.data,
            &mut z1,
            &mut x_mid,
            &mut inv_r2,
            n,
            d,
            res_scale,
            cfg.rms_eps,
        )?;
        drop(attn_out);

        let mut x_n3 = env.alloc_uninit_f32(n * d)?;
        let mut inv_r3 = env.alloc_uninit_f32(n)?;
        bank.rmsnorm_fwd(
            env,
            &x_mid,
            &self.n3.data,
            &mut x_n3,
            &mut inv_r3,
            n,
            d,
            cfg.rms_eps,
        )?;

        let x_ffn_opt = if let (Some((ma, mb)), Some(rgs)) = (msg, &self.read_gates) {
            let mut xf = env.alloc_uninit_f32(n * d)?;
            bank.read_gate_blend_fwd(
                env,
                &x_n3,
                ma,
                mb,
                &rgs[3].gate.data,
                &rgs[3].wa.data,
                &rgs[3].wb.data,
                &mut xf,
                n,
                d,
            )?;
            Some(xf)
        } else {
            None
        };
        let xff_ref = x_ffn_opt.as_ref().unwrap_or(&x_n3);

        let mut u = env.alloc_uninit_f32(n * d_ff)?;
        let mut v_ff = env.alloc_uninit_f32(n * d_ff)?;
        Self::gemm(
            env,
            strict,
            false,
            false,
            n,
            d_ff,
            d,
            1.0,
            xff_ref,
            &self.w_gate.data,
            0.0,
            &mut u,
        )?;
        Self::gemm(
            env,
            strict,
            false,
            false,
            n,
            d_ff,
            d,
            1.0,
            xff_ref,
            &self.w_up.data,
            0.0,
            &mut v_ff,
        )?;
        if let (Some(pi), Some(tmps)) = (lora_idx, lora_tmps.as_mut()) {
            let lp = &self.pass_loras[pi];
            bank.lora_fwd_f32(
                env,
                xff_ref,
                &lp.gate.a.data,
                &lp.gate.b.data,
                &mut tmps[4],
                &mut u,
                n,
                d,
                r,
                d_ff,
                lscale,
                true,
                strict,
            )?;
            bank.lora_fwd_f32(
                env,
                xff_ref,
                &lp.up.a.data,
                &lp.up.b.data,
                &mut tmps[5],
                &mut v_ff,
                n,
                d,
                r,
                d_ff,
                lscale,
                true,
                strict,
            )?;
        }
        if let (Some(tl), Some(tmps)) = (self.task_lora.as_ref(), task_lora_tmps.as_mut()) {
            bank.lora_fwd_f32(
                env,
                xff_ref,
                &tl.gate.a.data,
                &tl.gate.b.data,
                &mut tmps[4],
                &mut u,
                n,
                d,
                tr,
                d_ff,
                tscale,
                true,
                strict,
            )?;
            bank.lora_fwd_f32(
                env,
                xff_ref,
                &tl.up.a.data,
                &tl.up.b.data,
                &mut tmps[5],
                &mut v_ff,
                n,
                d,
                tr,
                d_ff,
                tscale,
                true,
                strict,
            )?;
        }

        let mut swig = env.alloc_uninit_f32(n * d_ff)?;
        bank.swiglu_fwd(env, &u, &v_ff, &mut swig, n * d_ff)?;

        let mut ffn_out = env.alloc_uninit_f32(n * d)?;
        Self::gemm(
            env,
            strict,
            false,
            false,
            n,
            d,
            d_ff,
            1.0,
            &swig,
            &self.w_down.data,
            0.0,
            &mut ffn_out,
        )?;
        if let (Some(pi), Some(tmps)) = (lora_idx, lora_tmps.as_mut()) {
            let lp = &self.pass_loras[pi];
            bank.lora_fwd_f32(
                env,
                &swig,
                &lp.down.a.data,
                &lp.down.b.data,
                &mut tmps[6],
                &mut ffn_out,
                n,
                d_ff,
                r,
                d,
                lscale,
                true,
                strict,
            )?;
        }
        if let (Some(tl), Some(tmps)) = (self.task_lora.as_ref(), task_lora_tmps.as_mut()) {
            bank.lora_fwd_f32(
                env,
                &swig,
                &tl.down.a.data,
                &tl.down.b.data,
                &mut tmps[6],
                &mut ffn_out,
                n,
                d_ff,
                tr,
                d,
                tscale,
                true,
                strict,
            )?;
        }

        let mut z2 = env.alloc_uninit_f32(n * d)?;
        let mut y = env.alloc_uninit_f32(n * d)?;
        let mut inv_r4 = env.alloc_uninit_f32(n)?;
        bank.sandwich_res_rmsnorm_fwd(
            env,
            &x_mid,
            &ffn_out,
            &self.n4.data,
            &mut z2,
            &mut y,
            &mut inv_r4,
            n,
            d,
            res_scale,
            cfg.rms_eps,
        )?;
        drop(ffn_out);

        let cache = if save_cache {
            let mut x_copy = env.alloc_uninit_f32(n * d)?;
            env.stream.memcpy_dtod(x, &mut x_copy)?;
            Some(LayerCache {
                x_in: x_copy,
                inv_r1,
                x_n1,
                x_q_in: x_q_opt,
                x_k_in: x_k_opt,
                x_v_in: x_v_opt,
                q_rot,
                k_rot,
                v,
                attn_raw,
                z1,
                inv_r2,
                x_mid,
                inv_r3,
                x_n3,
                x_ffn_in: x_ffn_opt,
                u,
                v_ff,
                swig,
                z2,
                inv_r4,
                lora_tmps,
                task_lora_tmps,
                prefix_attn_mean,
            })
        } else {
            None
        };

        Ok((y, cache))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn backward(
        &mut self,
        env: &CudaEnv,
        bank: &KernelBank,
        cfg: &ModelConfig,
        dy: &CudaSlice<f32>,
        cache: &LayerCache,
        msg: Option<(&CudaSlice<f32>, &CudaSlice<f32>)>,
        mut dmsg_accum: Option<(&mut CudaSlice<f32>, &mut CudaSlice<f32>)>,
        lora_pass: Option<usize>,
        b: usize,
        t: usize,
        res_scale: f32,
    ) -> Result<CudaSlice<f32>> {
        let n = b * t;
        let d = cfg.d_model;
        let kv_d = cfg.kv_dim();
        let d_ff = cfg.d_ff;
        let hq = cfg.n_heads;
        let hkv = cfg.n_kv_heads;
        let dh = cfg.head_dim();
        let strict = cfg.strict_fp32;
        let lora_idx = lora_pass.filter(|&p| p < self.pass_loras.len() && cfg.lora_rank > 0);
        let r = cfg.lora_rank;
        let lscale = cfg.lora_scale();
        let tr = cfg.task_lora_rank;
        let tscale = cfg.task_lora_scale();
        let mut dtmp_r = if lora_idx.is_some() {
            Some(env.alloc_f32(n * r)?)
        } else {
            None
        };
        let mut dtmp_tr = if self.task_lora.is_some() && tr > 0 {
            Some(env.alloc_f32(n * tr)?)
        } else {
            None
        };
        let zeros_nd = env.alloc_f32(n * d)?;
        let mut dummy_dw = env.alloc_f32(d)?;

        // 11. Sandwich post-FFN bwd
        let mut dz2 = env.alloc_f32(n * d)?;
        {
            let dw = self.n4.grad.as_mut().unwrap_or(&mut dummy_dw);
            bank.rmsnorm_bwd(
                env,
                dy,
                &cache.z2,
                &self.n4.data,
                &cache.inv_r4,
                &mut dz2,
                dw,
                n,
                d,
            )?;
        }
        let mut dffn_out = env.alloc_f32(n * d)?;
        bank.axpby(env, &dz2, &zeros_nd, &mut dffn_out, res_scale, 0.0, n * d)?;

        // 10. SwiGLU MLP bwd
        let mut dswig = env.alloc_f32(n * d_ff)?;
        linear_bwd_f32(
            env,
            strict,
            &cache.swig,
            &dffn_out,
            &mut self.w_down,
            &mut dswig,
            n,
            d_ff,
            d,
            0.0,
        )?;
        if let (Some(pi), Some(tmps), Some(dtmp)) =
            (lora_idx, cache.lora_tmps.as_ref(), dtmp_r.as_mut())
        {
            lora_bwd_f32_param(
                env,
                bank,
                strict,
                &dffn_out,
                &cache.swig,
                &mut self.pass_loras[pi].down,
                &tmps[6],
                dtmp,
                &mut dswig,
                n,
                d_ff,
                r,
                d,
                lscale,
            )?;
        }
        if let (Some(tl), Some(tmps), Some(dtmp)) = (
            self.task_lora.as_mut(),
            cache.task_lora_tmps.as_ref(),
            dtmp_tr.as_mut(),
        ) {
            lora_bwd_f32_param(
                env,
                bank,
                strict,
                &dffn_out,
                &cache.swig,
                &mut tl.down,
                &tmps[6],
                dtmp,
                &mut dswig,
                n,
                d_ff,
                tr,
                d,
                tscale,
            )?;
        }

        let mut du = env.alloc_f32(n * d_ff)?;
        let mut dv_ff = env.alloc_f32(n * d_ff)?;
        bank.swiglu_bwd(
            env,
            &dswig,
            &cache.u,
            &cache.v_ff,
            &mut du,
            &mut dv_ff,
            n * d_ff,
        )?;

        let xff_ref = cache.x_ffn_in.as_ref().unwrap_or(&cache.x_n3);
        let mut dx_ffn_in = env.alloc_f32(n * d)?;
        linear_bwd_f32(
            env,
            strict,
            xff_ref,
            &du,
            &mut self.w_gate,
            &mut dx_ffn_in,
            n,
            d,
            d_ff,
            0.0,
        )?;
        linear_bwd_f32(
            env,
            strict,
            xff_ref,
            &dv_ff,
            &mut self.w_up,
            &mut dx_ffn_in,
            n,
            d,
            d_ff,
            1.0,
        )?;
        if let (Some(pi), Some(tmps), Some(dtmp)) =
            (lora_idx, cache.lora_tmps.as_ref(), dtmp_r.as_mut())
        {
            lora_bwd_f32_param(
                env,
                bank,
                strict,
                &du,
                xff_ref,
                &mut self.pass_loras[pi].gate,
                &tmps[4],
                dtmp,
                &mut dx_ffn_in,
                n,
                d,
                r,
                d_ff,
                lscale,
            )?;
            lora_bwd_f32_param(
                env,
                bank,
                strict,
                &dv_ff,
                xff_ref,
                &mut self.pass_loras[pi].up,
                &tmps[5],
                dtmp,
                &mut dx_ffn_in,
                n,
                d,
                r,
                d_ff,
                lscale,
            )?;
        }
        if let (Some(tl), Some(tmps), Some(dtmp)) = (
            self.task_lora.as_mut(),
            cache.task_lora_tmps.as_ref(),
            dtmp_tr.as_mut(),
        ) {
            lora_bwd_f32_param(
                env,
                bank,
                strict,
                &du,
                xff_ref,
                &mut tl.gate,
                &tmps[4],
                dtmp,
                &mut dx_ffn_in,
                n,
                d,
                tr,
                d_ff,
                tscale,
            )?;
            lora_bwd_f32_param(
                env,
                bank,
                strict,
                &dv_ff,
                xff_ref,
                &mut tl.up,
                &tmps[5],
                dtmp,
                &mut dx_ffn_in,
                n,
                d,
                tr,
                d_ff,
                tscale,
            )?;
        }

        // 9. FFN read-gate bwd
        let dx_n3 = if let (Some((ma, mb)), Some(rgs)) = (msg, self.read_gates.as_mut()) {
            let mut dxn = env.alloc_f32(n * d)?;
            let mut dma_t = env.alloc_f32(n * d)?;
            let mut dmb_t = env.alloc_f32(n * d)?;
            let mut d_a = env.alloc_f32(d)?;
            let mut d_b = env.alloc_f32(d)?;
            let dg = rgs[3].gate.grad.as_mut().unwrap_or(&mut dummy_dw);
            let dwa = rgs[3].wa.grad.as_mut().unwrap_or(&mut d_a);
            let dwb = rgs[3].wb.grad.as_mut().unwrap_or(&mut d_b);
            bank.read_gate_blend_bwd(
                env,
                &dx_ffn_in,
                ma,
                mb,
                &rgs[3].gate.data,
                &rgs[3].wa.data,
                &rgs[3].wb.data,
                &mut dxn,
                &mut dma_t,
                &mut dmb_t,
                dg,
                dwa,
                dwb,
                n,
                d,
            )?;
            if let Some((dma_acc, dmb_acc)) = dmsg_accum.as_mut() {
                let mut tmp_a = env.alloc_f32(n * d)?;
                let mut tmp_b = env.alloc_f32(n * d)?;
                bank.axpby(env, &**dma_acc, &dma_t, &mut tmp_a, 1.0, 1.0, n * d)?;
                bank.axpby(env, &**dmb_acc, &dmb_t, &mut tmp_b, 1.0, 1.0, n * d)?;
                env.stream.memcpy_dtod(&tmp_a, *dma_acc)?;
                env.stream.memcpy_dtod(&tmp_b, *dmb_acc)?;
            }
            dxn
        } else {
            dx_ffn_in
        };

        // 8. Pre-FFN RMSNorm bwd + combine with residual dz2
        let mut dx_mid_ffn = env.alloc_f32(n * d)?;
        {
            let dw = self.n3.grad.as_mut().unwrap_or(&mut dummy_dw);
            bank.rmsnorm_bwd(
                env,
                &dx_n3,
                &cache.x_mid,
                &self.n3.data,
                &cache.inv_r3,
                &mut dx_mid_ffn,
                dw,
                n,
                d,
            )?;
        }
        let mut dx_mid = env.alloc_f32(n * d)?;
        bank.axpby(env, &dz2, &dx_mid_ffn, &mut dx_mid, 1.0, 1.0, n * d)?;

        // 7. Sandwich post-Attn bwd
        let mut dz1 = env.alloc_f32(n * d)?;
        {
            let dw = self.n2.grad.as_mut().unwrap_or(&mut dummy_dw);
            bank.rmsnorm_bwd(
                env,
                &dx_mid,
                &cache.z1,
                &self.n2.data,
                &cache.inv_r2,
                &mut dz1,
                dw,
                n,
                d,
            )?;
        }
        let mut dattn_out = env.alloc_f32(n * d)?;
        bank.axpby(env, &dz1, &zeros_nd, &mut dattn_out, res_scale, 0.0, n * d)?;

        // 6. W_o bwd
        let mut dattn_raw = env.alloc_f32(n * d)?;
        linear_bwd_f32(
            env,
            strict,
            &cache.attn_raw,
            &dattn_out,
            &mut self.w_o,
            &mut dattn_raw,
            n,
            d,
            d,
            0.0,
        )?;
        if let (Some(pi), Some(tmps), Some(dtmp)) =
            (lora_idx, cache.lora_tmps.as_ref(), dtmp_r.as_mut())
        {
            lora_bwd_f32_param(
                env,
                bank,
                strict,
                &dattn_out,
                &cache.attn_raw,
                &mut self.pass_loras[pi].o,
                &tmps[3],
                dtmp,
                &mut dattn_raw,
                n,
                d,
                r,
                d,
                lscale,
            )?;
        }
        if let (Some(tl), Some(tmps), Some(dtmp)) = (
            self.task_lora.as_mut(),
            cache.task_lora_tmps.as_ref(),
            dtmp_tr.as_mut(),
        ) {
            lora_bwd_f32_param(
                env,
                bank,
                strict,
                &dattn_out,
                &cache.attn_raw,
                &mut tl.o,
                &tmps[3],
                dtmp,
                &mut dattn_raw,
                n,
                d,
                tr,
                d,
                tscale,
            )?;
        }

        // 5. Tensor-Core Chunked-Batch Causal GQA Attention bwd
        let mut dq_rot = env.alloc_uninit_f32(n * d)?;
        let mut dk_rot = env.alloc_uninit_f32(n * kv_d)?;
        let mut dv = env.alloc_uninit_f32(n * kv_d)?;
        let attn_scale = 1.0f32 / (dh as f32).sqrt();
        bank.tc_attn_bwd(
            env,
            &cache.q_rot,
            &cache.k_rot,
            &cache.v,
            &dattn_raw,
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
            strict,
        )?;

        // 4. RoPE bwd
        let mut dq_pre = env.alloc_f32(n * d)?;
        let mut dk_pre = env.alloc_f32(n * kv_d)?;
        bank.rope(
            env,
            &dq_rot,
            &mut dq_pre,
            b,
            t,
            hq,
            dh,
            cfg.rope_theta,
            true,
        )?;
        bank.rope(
            env,
            &dk_rot,
            &mut dk_pre,
            b,
            t,
            hkv,
            dh,
            cfg.rope_theta,
            true,
        )?;

        // 3. Q, K, V projection bwd
        let xq_ref = cache.x_q_in.as_ref().unwrap_or(&cache.x_n1);
        let xk_ref = cache.x_k_in.as_ref().unwrap_or(&cache.x_n1);
        let xv_ref = cache.x_v_in.as_ref().unwrap_or(&cache.x_n1);
        let mut dx_q_in = env.alloc_f32(n * d)?;
        let mut dx_k_in = env.alloc_f32(n * d)?;
        let mut dx_v_in = env.alloc_f32(n * d)?;
        linear_bwd_f32(
            env,
            strict,
            xq_ref,
            &dq_pre,
            &mut self.w_q,
            &mut dx_q_in,
            n,
            d,
            d,
            0.0,
        )?;
        linear_bwd_f32(
            env,
            strict,
            xk_ref,
            &dk_pre,
            &mut self.w_k,
            &mut dx_k_in,
            n,
            d,
            kv_d,
            0.0,
        )?;
        linear_bwd_f32(
            env,
            strict,
            xv_ref,
            &dv,
            &mut self.w_v,
            &mut dx_v_in,
            n,
            d,
            kv_d,
            0.0,
        )?;

        if let (Some(pi), Some(tmps), Some(dtmp)) =
            (lora_idx, cache.lora_tmps.as_ref(), dtmp_r.as_mut())
        {
            lora_bwd_f32_param(
                env,
                bank,
                strict,
                &dq_pre,
                xq_ref,
                &mut self.pass_loras[pi].q,
                &tmps[0],
                dtmp,
                &mut dx_q_in,
                n,
                d,
                r,
                d,
                lscale,
            )?;
            lora_bwd_f32_param(
                env,
                bank,
                strict,
                &dk_pre,
                xk_ref,
                &mut self.pass_loras[pi].k,
                &tmps[1],
                dtmp,
                &mut dx_k_in,
                n,
                d,
                r,
                kv_d,
                lscale,
            )?;
            lora_bwd_f32_param(
                env,
                bank,
                strict,
                &dv,
                xv_ref,
                &mut self.pass_loras[pi].v,
                &tmps[2],
                dtmp,
                &mut dx_v_in,
                n,
                d,
                r,
                kv_d,
                lscale,
            )?;
        }
        if let (Some(tl), Some(tmps), Some(dtmp)) = (
            self.task_lora.as_mut(),
            cache.task_lora_tmps.as_ref(),
            dtmp_tr.as_mut(),
        ) {
            lora_bwd_f32_param(
                env,
                bank,
                strict,
                &dq_pre,
                xq_ref,
                &mut tl.q,
                &tmps[0],
                dtmp,
                &mut dx_q_in,
                n,
                d,
                tr,
                d,
                tscale,
            )?;
            lora_bwd_f32_param(
                env,
                bank,
                strict,
                &dk_pre,
                xk_ref,
                &mut tl.k,
                &tmps[1],
                dtmp,
                &mut dx_k_in,
                n,
                d,
                tr,
                kv_d,
                tscale,
            )?;
            lora_bwd_f32_param(
                env,
                bank,
                strict,
                &dv,
                xv_ref,
                &mut tl.v,
                &tmps[2],
                dtmp,
                &mut dx_v_in,
                n,
                d,
                tr,
                kv_d,
                tscale,
            )?;
        }

        // 2. Q/K/V read-gate bwd
        let mut dx_n1 = env.alloc_f32(n * d)?;
        if let (Some((ma, mb)), Some(rgs)) = (msg, self.read_gates.as_mut()) {
            let dxs = [&dx_q_in, &dx_k_in, &dx_v_in];
            let mut d_a = env.alloc_f32(d)?;
            let mut d_b = env.alloc_f32(d)?;
            for idx in 0..3 {
                let mut dx_part = env.alloc_f32(n * d)?;
                let mut dma_t = env.alloc_f32(n * d)?;
                let mut dmb_t = env.alloc_f32(n * d)?;
                let dg = rgs[idx].gate.grad.as_mut().unwrap_or(&mut dummy_dw);
                let dwa = rgs[idx].wa.grad.as_mut().unwrap_or(&mut d_a);
                let dwb = rgs[idx].wb.grad.as_mut().unwrap_or(&mut d_b);
                bank.read_gate_blend_bwd(
                    env,
                    dxs[idx],
                    ma,
                    mb,
                    &rgs[idx].gate.data,
                    &rgs[idx].wa.data,
                    &rgs[idx].wb.data,
                    &mut dx_part,
                    &mut dma_t,
                    &mut dmb_t,
                    dg,
                    dwa,
                    dwb,
                    n,
                    d,
                )?;
                let mut tmp = env.alloc_f32(n * d)?;
                bank.axpby(env, &dx_n1, &dx_part, &mut tmp, 1.0, 1.0, n * d)?;
                dx_n1 = tmp;
                if let Some((dma_acc, dmb_acc)) = dmsg_accum.as_mut() {
                    let mut ta = env.alloc_f32(n * d)?;
                    let mut tb = env.alloc_f32(n * d)?;
                    bank.axpby(env, &**dma_acc, &dma_t, &mut ta, 1.0, 1.0, n * d)?;
                    bank.axpby(env, &**dmb_acc, &dmb_t, &mut tb, 1.0, 1.0, n * d)?;
                    env.stream.memcpy_dtod(&ta, *dma_acc)?;
                    env.stream.memcpy_dtod(&tb, *dmb_acc)?;
                }
            }
        } else {
            let mut tmp = env.alloc_f32(n * d)?;
            bank.axpby(env, &dx_q_in, &dx_k_in, &mut tmp, 1.0, 1.0, n * d)?;
            bank.axpby(env, &tmp, &dx_v_in, &mut dx_n1, 1.0, 1.0, n * d)?;
        }

        // 1. Pre-Attn RMSNorm bwd + residual dz1
        let mut dx_attn = env.alloc_f32(n * d)?;
        {
            let dw = self.n1.grad.as_mut().unwrap_or(&mut dummy_dw);
            bank.rmsnorm_bwd(
                env,
                &dx_n1,
                &cache.x_in,
                &self.n1.data,
                &cache.inv_r1,
                &mut dx_attn,
                dw,
                n,
                d,
            )?;
        }
        let mut dx = env.alloc_f32(n * d)?;
        bank.axpby(env, &dz1, &dx_attn, &mut dx, 1.0, 1.0, n * d)?;
        Ok(dx)
    }
}
