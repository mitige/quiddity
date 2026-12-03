//! FP32 looped-model passes and the public entry points that dispatch to BF16 when
//! `cfg.use_bf16` is set.

use super::*;

impl LoopedTransformer {
    /// Forward-only evaluation of CE loss (automatically dispatches to BF16 when `cfg.use_bf16 == true`).
    pub fn forward_eval_lm(
        &self,
        env: &CudaEnv,
        bank: &KernelBank,
        tokens: &[i32],
        targets: &[i32],
        b: usize,
        t: usize,
        k_passes: usize,
        prefix_len_audit: usize,
    ) -> Result<ForwardMetrics> {
        if self.cfg.use_bf16 {
            return self.forward_eval_lm_bf16(
                env,
                bank,
                tokens,
                targets,
                b,
                t,
                k_passes,
                prefix_len_audit,
            );
        }
        let n = b * t;
        let d = self.cfg.d_model;
        let v = self.cfg.vocab_size;
        let strict = self.cfg.strict_fp32;
        let loop_res_scale = self.loop_res_scale();

        let tok_d = env.stream.clone_htod(tokens)?;
        let mut h = env.alloc_f32(n * d)?;
        bank.embedding_fwd(env, &self.embed.data, &tok_d, &mut h, n, d, v)?;

        for layer in &self.prelude {
            let (next_h, _) =
                layer.forward(env, bank, &self.cfg, &h, None, None, b, t, 1.0, 0, false)?;
            h = next_h;
        }
        let mut h_prelude = env.alloc_f32(n * d)?;
        env.stream.memcpy_dtod(&h, &mut h_prelude)?;

        let mut ma_curr = env.alloc_f32(n * d)?;
        let mut mb_curr = env.alloc_f32(n * d)?;
        if self.cfg.loop_mode == LoopMode::Both
            && let Some(na) = &self.msg_norm_a
        {
            let mut inv_a = env.alloc_uninit_f32(n)?;
            bank.rmsnorm_fwd(
                env,
                &h_prelude,
                &na.data,
                &mut ma_curr,
                &mut inv_a,
                n,
                d,
                self.cfg.rms_eps,
            )?;
        }
        let b2_idx = self.b2_idx();
        let mut prefix_attn_sum = 0.0f32;
        let mut prefix_attn_cnt = 0usize;

        for k in 0..k_passes {
            let mut h_in_owned = env.alloc_uninit_f32(n * d)?;
            match self.cfg.loop_mode {
                LoopMode::MessageOnly => env.stream.memcpy_dtod(&h_prelude, &mut h_in_owned)?,
                LoopMode::ChainOnly | LoopMode::Both => {
                    env.stream.memcpy_dtod(&h, &mut h_in_owned)?
                }
            }
            let h_in = &h_in_owned;
            let msg = if k > 0 && self.cfg.loop_mode != LoopMode::ChainOnly {
                Some((&ma_curr, &mb_curr))
            } else {
                None
            };
            let audit_len = if k >= 1 { prefix_len_audit } else { 0 };
            let mut cur = env.alloc_uninit_f32(n * d)?;
            env.stream.memcpy_dtod(h_in, &mut cur)?;
            let mut h_b2 = env.alloc_uninit_f32(n * d)?;
            for (li, layer) in self.loop_layers.iter().enumerate() {
                let (next_cur, opt_cache) = layer.forward(
                    env,
                    bank,
                    &self.cfg,
                    &cur,
                    msg,
                    Some(k),
                    b,
                    t,
                    loop_res_scale,
                    audit_len,
                    audit_len > 0,
                )?;
                if let Some(c) = opt_cache
                    && audit_len > 0
                {
                    prefix_attn_sum += c.prefix_attn_mean;
                    prefix_attn_cnt += 1;
                }
                cur = next_cur;
                if li == b2_idx {
                    env.stream.memcpy_dtod(&cur, &mut h_b2)?;
                }
            }
            if k + 1 < k_passes
                && let (Some(na), Some(nb)) = (&self.msg_norm_a, &self.msg_norm_b)
            {
                if self.cfg.loop_mode == LoopMode::MessageOnly {
                    let mut inv_a = env.alloc_uninit_f32(n)?;
                    bank.rmsnorm_fwd(
                        env,
                        &h_b2,
                        &na.data,
                        &mut ma_curr,
                        &mut inv_a,
                        n,
                        d,
                        self.cfg.rms_eps,
                    )?;
                }
                let mut inv_b = env.alloc_uninit_f32(n)?;
                bank.rmsnorm_fwd(
                    env,
                    &cur,
                    &nb.data,
                    &mut mb_curr,
                    &mut inv_b,
                    n,
                    d,
                    self.cfg.rms_eps,
                )?;
            }
            if let Some(wg) = &self.write_gate {
                let mut h_norm = env.alloc_uninit_f32(n * d)?;
                let mut inv_r = env.alloc_uninit_f32(n)?;
                bank.rmsnorm_fwd(
                    env,
                    &cur,
                    &wg.norm_w.data,
                    &mut h_norm,
                    &mut inv_r,
                    n,
                    d,
                    self.cfg.rms_eps,
                )?;
                let mut z = env.alloc_uninit_f32(n)?;
                TransformerLayer::gemm(
                    env,
                    strict,
                    false,
                    false,
                    n,
                    1,
                    d,
                    1.0,
                    &h_norm,
                    &wg.proj_w.data,
                    0.0,
                    &mut z,
                )?;
                bank.add_scalar_bias(env, &mut z, &wg.proj_b.data, n)?;
                let mut h_next = env.alloc_uninit_f32(n * d)?;
                bank.write_gate_fwd(env, &h, &cur, &z, &mut h_next, n, d, 1)?;
                h = h_next;
            } else {
                h = cur;
            }
        }

        for layer in &self.coda {
            let (next_h, _) =
                layer.forward(env, bank, &self.cfg, &h, None, None, b, t, 1.0, 0, false)?;
            h = next_h;
        }
        let mut y_final = env.alloc_f32(n * d)?;
        let mut inv_rf = env.alloc_f32(n)?;
        bank.rmsnorm_fwd(
            env,
            &h,
            &self.final_norm.data,
            &mut y_final,
            &mut inv_rf,
            n,
            d,
            self.cfg.rms_eps,
        )?;

        let valid_tokens = targets
            .iter()
            .filter(|&&tg| tg >= 0 && (tg as usize) < v)
            .count();
        let mut total_loss = 0.0f64;
        let chunk = self.cfg.ce_chunk_size.min(n).max(1);
        let mut logits_chunk = env.alloc_f32(chunk * v)?;
        let mut dlogits_chunk = env.alloc_f32(chunk * v)?;
        let mut losses_chunk = env.alloc_f32(chunk)?;
        let mut start = 0usize;
        while start < n {
            let c_len = (n - start).min(chunk);
            let y_slice = y_final.slice(start * d..(start + c_len) * d);
            let mut l_slice = logits_chunk.slice_mut(0..c_len * v);
            TransformerLayer::gemm(
                env,
                strict,
                false,
                true,
                c_len,
                v,
                d,
                1.0,
                &y_slice,
                &self.embed.data,
                0.0,
                &mut l_slice,
            )?;
            let tgt_d = env.stream.clone_htod(&targets[start..start + c_len])?;
            let l_ro = logits_chunk.slice(0..c_len * v);
            let mut dl_slice = dlogits_chunk.slice_mut(0..c_len * v);
            let mut lo_slice = losses_chunk.slice_mut(0..c_len);
            bank.ce_chunk_fwd_bwd(
                env,
                &l_ro,
                &tgt_d,
                &mut lo_slice,
                &mut dl_slice,
                c_len,
                v,
                0.0,
            )?;
            let host_lo = env.stream.clone_dtoh(&losses_chunk)?;
            for &lv in &host_lo[..c_len] {
                total_loss += lv as f64;
            }
            start += c_len;
        }

        let mean_loss = if valid_tokens > 0 {
            total_loss / valid_tokens as f64
        } else {
            0.0
        };
        Ok(ForwardMetrics {
            loss: mean_loss,
            valid_tokens,
            k_passes,
            bptt_passes: 0,
            pass2_plus_prefix_attn: if prefix_attn_cnt > 0 {
                prefix_attn_sum / prefix_attn_cnt as f32
            } else {
                0.0
            },
        })
    }

    /// Forward + Backward LM training step (automatically dispatches to BF16 when `cfg.use_bf16 == true`).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_backward_lm(
        &mut self,
        env: &CudaEnv,
        bank: &KernelBank,
        tokens: &[i32],
        targets: &[i32],
        b: usize,
        t: usize,
        k_passes: usize,
        k_bptt: usize,
        loss_weight: f32,
        prefix_len_audit: usize,
    ) -> Result<ForwardMetrics> {
        if self.cfg.use_bf16 {
            return self.forward_backward_lm_bf16(
                env,
                bank,
                tokens,
                targets,
                None,
                b,
                t,
                k_passes,
                k_bptt,
                loss_weight,
                prefix_len_audit,
            );
        }
        let n = b * t;
        let d = self.cfg.d_model;
        let v = self.cfg.vocab_size;
        let strict = self.cfg.strict_fp32;
        let loop_res_scale = self.loop_res_scale();
        let bptt_start = k_passes.saturating_sub(k_bptt.max(1));

        let tok_d = env.stream.clone_htod(tokens)?;
        let mut h = env.alloc_f32(n * d)?;
        bank.embedding_fwd(env, &self.embed.data, &tok_d, &mut h, n, d, v)?;

        let need_prelude_bwd = bptt_start == 0
            || self.cfg.loop_mode == LoopMode::MessageOnly
            || self.cfg.loop_mode == LoopMode::Both;
        let mut prelude_inputs: Vec<CudaSlice<f32>> = Vec::with_capacity(self.prelude.len());
        for layer in &self.prelude {
            if need_prelude_bwd {
                let mut x_save = env.alloc_uninit_f32(n * d)?;
                env.stream.memcpy_dtod(&h, &mut x_save)?;
                prelude_inputs.push(x_save);
            }
            let (next_h, _) =
                layer.forward(env, bank, &self.cfg, &h, None, None, b, t, 1.0, 0, false)?;
            h = next_h;
        }
        let mut h_prelude = env.alloc_uninit_f32(n * d)?;
        env.stream.memcpy_dtod(&h, &mut h_prelude)?;

        let mut pass_h_prev: Vec<CudaSlice<f32>> = Vec::with_capacity(k_passes);
        let mut pass_ma_in: Vec<Option<CudaSlice<f32>>> = Vec::with_capacity(k_passes);
        let mut pass_mb_in: Vec<Option<CudaSlice<f32>>> = Vec::with_capacity(k_passes);
        let mut pass_layer_inputs: Vec<Option<Vec<CudaSlice<f32>>>> = Vec::with_capacity(k_passes);
        let mut pass_hb2: Vec<Option<CudaSlice<f32>>> = Vec::with_capacity(k_passes);
        let mut pass_hblock_out: Vec<Option<CudaSlice<f32>>> = Vec::with_capacity(k_passes);

        let mut ma_curr = env.alloc_f32(n * d)?;
        let mut mb_curr = env.alloc_f32(n * d)?;
        let mut inv_a_prelude = env.alloc_f32(n)?;
        if self.cfg.loop_mode == LoopMode::Both
            && let Some(na) = &self.msg_norm_a
        {
            bank.rmsnorm_fwd(
                env,
                &h_prelude,
                &na.data,
                &mut ma_curr,
                &mut inv_a_prelude,
                n,
                d,
                self.cfg.rms_eps,
            )?;
        }
        let b2_idx = self.b2_idx();
        let mut prefix_attn_sum = 0.0f32;
        let mut prefix_attn_cnt = 0usize;

        for k in 0..k_passes {
            let need_bwd_k = k >= bptt_start;
            let mut h_prev_save = env.alloc_uninit_f32(n * d)?;
            env.stream.memcpy_dtod(&h, &mut h_prev_save)?;
            pass_h_prev.push(h_prev_save);

            let mut cur = env.alloc_uninit_f32(n * d)?;
            match self.cfg.loop_mode {
                LoopMode::MessageOnly => env.stream.memcpy_dtod(&h_prelude, &mut cur)?,
                LoopMode::ChainOnly | LoopMode::Both => env.stream.memcpy_dtod(&h, &mut cur)?,
            }

            if k > 0 && self.cfg.loop_mode != LoopMode::ChainOnly {
                let mut ma_s = env.alloc_uninit_f32(n * d)?;
                let mut mb_s = env.alloc_uninit_f32(n * d)?;
                env.stream.memcpy_dtod(&ma_curr, &mut ma_s)?;
                env.stream.memcpy_dtod(&mb_curr, &mut mb_s)?;
                pass_ma_in.push(Some(ma_s));
                pass_mb_in.push(Some(mb_s));
            } else {
                pass_ma_in.push(None);
                pass_mb_in.push(None);
            }

            let msg = if k > 0 && self.cfg.loop_mode != LoopMode::ChainOnly {
                Some((&ma_curr, &mb_curr))
            } else {
                None
            };
            let audit_len = if k >= 1 { prefix_len_audit } else { 0 };
            let mut h_b2 = env.alloc_uninit_f32(n * d)?;
            let mut l_ins = if need_bwd_k {
                Some(Vec::with_capacity(self.loop_layers.len()))
            } else {
                None
            };
            for (li, layer) in self.loop_layers.iter().enumerate() {
                if let Some(ref mut vec_in) = l_ins {
                    let mut x_s = env.alloc_uninit_f32(n * d)?;
                    env.stream.memcpy_dtod(&cur, &mut x_s)?;
                    vec_in.push(x_s);
                }
                let (next_cur, opt_c) = layer.forward(
                    env,
                    bank,
                    &self.cfg,
                    &cur,
                    msg,
                    Some(k),
                    b,
                    t,
                    loop_res_scale,
                    audit_len,
                    audit_len > 0,
                )?;
                if let Some(c) = opt_c
                    && audit_len > 0
                {
                    prefix_attn_sum += c.prefix_attn_mean;
                    prefix_attn_cnt += 1;
                }
                cur = next_cur;
                if li == b2_idx {
                    env.stream.memcpy_dtod(&cur, &mut h_b2)?;
                }
            }
            if need_bwd_k {
                let mut hb2_s = env.alloc_uninit_f32(n * d)?;
                env.stream.memcpy_dtod(&h_b2, &mut hb2_s)?;
                let mut hbo_s = env.alloc_uninit_f32(n * d)?;
                env.stream.memcpy_dtod(&cur, &mut hbo_s)?;
                pass_layer_inputs.push(l_ins);
                pass_hb2.push(Some(hb2_s));
                pass_hblock_out.push(Some(hbo_s));
            } else {
                pass_layer_inputs.push(None);
                pass_hb2.push(None);
                pass_hblock_out.push(None);
            }
            if k + 1 < k_passes
                && let (Some(na), Some(nb)) = (&self.msg_norm_a, &self.msg_norm_b)
            {
                if self.cfg.loop_mode == LoopMode::MessageOnly {
                    let mut inv_a = env.alloc_uninit_f32(n)?;
                    bank.rmsnorm_fwd(
                        env,
                        &h_b2,
                        &na.data,
                        &mut ma_curr,
                        &mut inv_a,
                        n,
                        d,
                        self.cfg.rms_eps,
                    )?;
                }
                let mut inv_b = env.alloc_uninit_f32(n)?;
                bank.rmsnorm_fwd(
                    env,
                    &cur,
                    &nb.data,
                    &mut mb_curr,
                    &mut inv_b,
                    n,
                    d,
                    self.cfg.rms_eps,
                )?;
            }
            if let Some(wg) = &self.write_gate {
                let mut h_norm = env.alloc_uninit_f32(n * d)?;
                let mut inv_r = env.alloc_uninit_f32(n)?;
                bank.rmsnorm_fwd(
                    env,
                    &cur,
                    &wg.norm_w.data,
                    &mut h_norm,
                    &mut inv_r,
                    n,
                    d,
                    self.cfg.rms_eps,
                )?;
                let mut z = env.alloc_uninit_f32(n)?;
                TransformerLayer::gemm(
                    env,
                    strict,
                    false,
                    false,
                    n,
                    1,
                    d,
                    1.0,
                    &h_norm,
                    &wg.proj_w.data,
                    0.0,
                    &mut z,
                )?;
                bank.add_scalar_bias(env, &mut z, &wg.proj_b.data, n)?;
                let mut h_next = env.alloc_uninit_f32(n * d)?;
                bank.write_gate_fwd(env, &h, &cur, &z, &mut h_next, n, d, 1)?;
                h = h_next;
            } else {
                h = cur;
            }
        }

        let mut coda_inputs: Vec<CudaSlice<f32>> = Vec::with_capacity(self.coda.len());
        for layer in &self.coda {
            let mut x_save = env.alloc_f32(n * d)?;
            env.stream.memcpy_dtod(&h, &mut x_save)?;
            coda_inputs.push(x_save);
            let (next_h, _) =
                layer.forward(env, bank, &self.cfg, &h, None, None, b, t, 1.0, 0, false)?;
            h = next_h;
        }

        let mut y_final = env.alloc_f32(n * d)?;
        let mut inv_rf = env.alloc_f32(n)?;
        bank.rmsnorm_fwd(
            env,
            &h,
            &self.final_norm.data,
            &mut y_final,
            &mut inv_rf,
            n,
            d,
            self.cfg.rms_eps,
        )?;

        let valid_tokens = targets
            .iter()
            .filter(|&&tg| tg >= 0 && (tg as usize) < v)
            .count();
        let grad_scale = if valid_tokens > 0 {
            loss_weight / (valid_tokens as f32)
        } else {
            0.0
        };
        let targets_d = env.stream.clone_htod(targets)?;
        let mut all_losses_d = env.alloc_f32(n)?;
        let mut dy_final = env.alloc_f32(n * d)?;
        let chunk = self.cfg.ce_chunk_size.min(n).max(1);
        let mut logits_buf = env.alloc_f32(chunk * v)?;
        let mut dlogits_buf = env.alloc_f32(chunk * v)?;
        let embed_trainable = self.embed.is_trainable() && self.embed.grad.is_some();

        let mut start = 0usize;
        while start < n {
            let c_len = (n - start).min(chunk);
            let y_view = y_final.slice(start * d..(start + c_len) * d);
            let mut l_view = logits_buf.slice_mut(0..c_len * v);
            TransformerLayer::gemm(
                env,
                strict,
                false,
                true,
                c_len,
                v,
                d,
                1.0,
                &y_view,
                &self.embed.data,
                0.0,
                &mut l_view,
            )?;
            let l_ro = logits_buf.slice(0..c_len * v);
            let t_view = targets_d.slice(start..start + c_len);
            let mut lo_view = all_losses_d.slice_mut(start..start + c_len);
            let mut dl_view = dlogits_buf.slice_mut(0..c_len * v);
            bank.ce_chunk_fwd_bwd(
                env,
                &l_ro,
                &t_view,
                &mut lo_view,
                &mut dl_view,
                c_len,
                v,
                grad_scale,
            )?;
            let dl_ro = dlogits_buf.slice(0..c_len * v);
            if embed_trainable {
                TransformerLayer::gemm(
                    env,
                    strict,
                    true,
                    false,
                    v,
                    d,
                    c_len,
                    1.0,
                    &dl_ro,
                    &y_view,
                    1.0,
                    self.embed.grad.as_mut().unwrap(),
                )?;
            }
            let mut dy_view = dy_final.slice_mut(start * d..(start + c_len) * d);
            TransformerLayer::gemm(
                env,
                strict,
                false,
                false,
                c_len,
                d,
                v,
                1.0,
                &dl_ro,
                &self.embed.data,
                0.0,
                &mut dy_view,
            )?;
            start += c_len;
        }
        drop(logits_buf);
        drop(dlogits_buf);
        drop(y_final);

        let mut dummy_dw = env.alloc_f32(d)?;
        let mut dh = env.alloc_f32(n * d)?;
        {
            let dw = self.final_norm.grad.as_mut().unwrap_or(&mut dummy_dw);
            bank.rmsnorm_bwd(
                env,
                &dy_final,
                &h,
                &self.final_norm.data,
                &inv_rf,
                &mut dh,
                dw,
                n,
                d,
            )?;
        }
        drop(dy_final);

        for (layer, x_in) in self.coda.iter_mut().rev().zip(coda_inputs.iter().rev()) {
            let (_y, cache) =
                layer.forward(env, bank, &self.cfg, x_in, None, None, b, t, 1.0, 0, true)?;
            dh = layer.backward(
                env,
                bank,
                &self.cfg,
                &dh,
                cache.as_ref().unwrap(),
                None,
                None,
                None,
                b,
                t,
                1.0,
            )?;
        }
        drop(coda_inputs);

        let mut dma_next = env.alloc_f32(n * d)?;
        let mut dmb_next = env.alloc_f32(n * d)?;
        let mut dma_prelude_accum = env.alloc_f32(n * d)?;
        let mut dh_prelude_accum = env.alloc_f32(n * d)?;

        for k in (bptt_start..k_passes).rev() {
            let h_prev_k = &pass_h_prev[k];
            let msg_k = match (&pass_ma_in[k], &pass_mb_in[k]) {
                (Some(a), Some(b_m)) => Some((a, b_m)),
                _ => None,
            };

            let layer_inputs = pass_layer_inputs[k].as_ref().unwrap();
            let h_b2 = pass_hb2[k].as_ref().unwrap();
            let h_block_out = pass_hblock_out[k].as_ref().unwrap();

            let (dh_prev_wg, mut dh_block) = if let Some(wg) = &mut self.write_gate {
                let mut h_norm = env.alloc_uninit_f32(n * d)?;
                let mut inv_r = env.alloc_uninit_f32(n)?;
                bank.rmsnorm_fwd(
                    env,
                    h_block_out,
                    &wg.norm_w.data,
                    &mut h_norm,
                    &mut inv_r,
                    n,
                    d,
                    self.cfg.rms_eps,
                )?;
                let mut z = env.alloc_uninit_f32(n)?;
                TransformerLayer::gemm(
                    env,
                    strict,
                    false,
                    false,
                    n,
                    1,
                    d,
                    1.0,
                    &h_norm,
                    &wg.proj_w.data,
                    0.0,
                    &mut z,
                )?;
                bank.add_scalar_bias(env, &mut z, &wg.proj_b.data, n)?;

                let mut dx0 = env.alloc_uninit_f32(n * d)?;
                let mut dh1 = env.alloc_uninit_f32(n * d)?;
                let mut dz = env.alloc_uninit_f32(n)?;
                bank.write_gate_bwd(
                    env,
                    &dh,
                    h_prev_k,
                    h_block_out,
                    &z,
                    &mut dx0,
                    &mut dh1,
                    &mut dz,
                    n,
                    d,
                    1,
                )?;
                if wg.proj_b.is_trainable()
                    && let Some(ref mut db) = wg.proj_b.grad
                {
                    bank.sum_add_scalar(env, &dz, db, n)?;
                }
                if wg.proj_w.is_trainable()
                    && let Some(ref mut dw) = wg.proj_w.grad
                {
                    TransformerLayer::gemm(
                        env, strict, true, false, d, 1, n, 1.0, &h_norm, &dz, 1.0, dw,
                    )?;
                }
                let mut dh_norm = env.alloc_uninit_f32(n * d)?;
                TransformerLayer::gemm(
                    env,
                    strict,
                    false,
                    true,
                    n,
                    d,
                    1,
                    1.0,
                    &dz,
                    &wg.proj_w.data,
                    0.0,
                    &mut dh_norm,
                )?;
                let mut dh_from_norm = env.alloc_uninit_f32(n * d)?;
                {
                    let dw_nw = wg.norm_w.grad.as_mut().unwrap_or(&mut dummy_dw);
                    bank.rmsnorm_bwd(
                        env,
                        &dh_norm,
                        h_block_out,
                        &wg.norm_w.data,
                        &inv_r,
                        &mut dh_from_norm,
                        dw_nw,
                        n,
                        d,
                    )?;
                }
                let mut dh_tot = env.alloc_uninit_f32(n * d)?;
                bank.axpby(env, &dh1, &dh_from_norm, &mut dh_tot, 1.0, 1.0, n * d)?;
                (Some(dx0), dh_tot)
            } else {
                let mut dh_copy = env.alloc_uninit_f32(n * d)?;
                env.stream.memcpy_dtod(&dh, &mut dh_copy)?;
                (None, dh_copy)
            };

            let mut dh_b2_from_msg: Option<CudaSlice<f32>> = None;
            if k + 1 < k_passes && self.cfg.loop_mode != LoopMode::ChainOnly {
                if let (Some(na), Some(nb)) = (self.msg_norm_a.as_mut(), self.msg_norm_b.as_mut()) {
                    if self.cfg.loop_mode == LoopMode::MessageOnly {
                        let mut tmp_ma = env.alloc_uninit_f32(n * d)?;
                        let mut inv_a = env.alloc_uninit_f32(n)?;
                        bank.rmsnorm_fwd(
                            env,
                            h_b2,
                            &na.data,
                            &mut tmp_ma,
                            &mut inv_a,
                            n,
                            d,
                            self.cfg.rms_eps,
                        )?;
                        let mut dhb2 = env.alloc_uninit_f32(n * d)?;
                        let dw_a = na.grad.as_mut().unwrap_or(&mut dummy_dw);
                        bank.rmsnorm_bwd(
                            env, &dma_next, h_b2, &na.data, &inv_a, &mut dhb2, dw_a, n, d,
                        )?;
                        dh_b2_from_msg = Some(dhb2);
                    }

                    let mut tmp_mb = env.alloc_uninit_f32(n * d)?;
                    let mut inv_b = env.alloc_uninit_f32(n)?;
                    bank.rmsnorm_fwd(
                        env,
                        h_block_out,
                        &nb.data,
                        &mut tmp_mb,
                        &mut inv_b,
                        n,
                        d,
                        self.cfg.rms_eps,
                    )?;
                    let mut dhb3 = env.alloc_uninit_f32(n * d)?;
                    let dw_b = nb.grad.as_mut().unwrap_or(&mut dummy_dw);
                    bank.rmsnorm_bwd(
                        env,
                        &dmb_next,
                        h_block_out,
                        &nb.data,
                        &inv_b,
                        &mut dhb3,
                        dw_b,
                        n,
                        d,
                    )?;
                    let mut merged = env.alloc_uninit_f32(n * d)?;
                    bank.axpby(env, &dh_block, &dhb3, &mut merged, 1.0, 1.0, n * d)?;
                    dh_block = merged;
                }
            }

            let mut dma_in = env.alloc_f32(n * d)?;
            let mut dmb_in = env.alloc_f32(n * d)?;
            for li in (0..self.loop_layers.len()).rev() {
                if li == b2_idx
                    && let Some(ref dhb2) = dh_b2_from_msg
                {
                    let mut merged = env.alloc_uninit_f32(n * d)?;
                    bank.axpby(env, &dh_block, dhb2, &mut merged, 1.0, 1.0, n * d)?;
                    dh_block = merged;
                }
                let dmsg_opt = if msg_k.is_some() {
                    Some((&mut dma_in, &mut dmb_in))
                } else {
                    None
                };
                let (_y, c) = self.loop_layers[li].forward(
                    env,
                    bank,
                    &self.cfg,
                    &layer_inputs[li],
                    msg_k,
                    Some(k),
                    b,
                    t,
                    loop_res_scale,
                    0,
                    true,
                )?;
                dh_block = self.loop_layers[li].backward(
                    env,
                    bank,
                    &self.cfg,
                    &dh_block,
                    c.as_ref().unwrap(),
                    msg_k,
                    dmsg_opt,
                    Some(k),
                    b,
                    t,
                    loop_res_scale,
                )?;
            }

            match self.cfg.loop_mode {
                LoopMode::MessageOnly => {
                    let mut acc = env.alloc_uninit_f32(n * d)?;
                    bank.axpby(env, &dh_prelude_accum, &dh_block, &mut acc, 1.0, 1.0, n * d)?;
                    dh_prelude_accum = acc;
                    env.stream.memset_zeros(&mut dh)?;
                }
                LoopMode::ChainOnly | LoopMode::Both => {
                    if self.cfg.loop_mode == LoopMode::Both && k > 0 {
                        let mut acc = env.alloc_uninit_f32(n * d)?;
                        bank.axpby(env, &dma_prelude_accum, &dma_in, &mut acc, 1.0, 1.0, n * d)?;
                        dma_prelude_accum = acc;
                    }
                    if let Some(dx0) = dh_prev_wg {
                        let mut tot = env.alloc_uninit_f32(n * d)?;
                        bank.axpby(env, &dh_block, &dx0, &mut tot, 1.0, 1.0, n * d)?;
                        dh = tot;
                    } else {
                        dh = dh_block;
                    }
                }
            }
            dma_next = dma_in;
            dmb_next = dmb_in;
        }

        if need_prelude_bwd {
            let mut dh_pre = match self.cfg.loop_mode {
                LoopMode::MessageOnly => dh_prelude_accum,
                LoopMode::ChainOnly => dh,
                LoopMode::Both => {
                    let mut dh_from_ma = env.alloc_f32(n * d)?;
                    if k_passes > 1
                        && let Some(na) = self.msg_norm_a.as_mut()
                    {
                        let dw_a = na.grad.as_mut().unwrap_or(&mut dummy_dw);
                        bank.rmsnorm_bwd(
                            env,
                            &dma_prelude_accum,
                            &h_prelude,
                            &na.data,
                            &inv_a_prelude,
                            &mut dh_from_ma,
                            dw_a,
                            n,
                            d,
                        )?;
                    }
                    if bptt_start == 0 {
                        let mut tot = env.alloc_uninit_f32(n * d)?;
                        bank.axpby(env, &dh, &dh_from_ma, &mut tot, 1.0, 1.0, n * d)?;
                        tot
                    } else {
                        dh_from_ma
                    }
                }
            };
            for (layer, x_in) in self
                .prelude
                .iter_mut()
                .rev()
                .zip(prelude_inputs.iter().rev())
            {
                let (_y, c) =
                    layer.forward(env, bank, &self.cfg, x_in, None, None, b, t, 1.0, 0, true)?;
                dh_pre = layer.backward(
                    env,
                    bank,
                    &self.cfg,
                    &dh_pre,
                    c.as_ref().unwrap(),
                    None,
                    None,
                    None,
                    b,
                    t,
                    1.0,
                )?;
            }
            if self.embed.is_trainable()
                && let Some(ref mut dembed) = self.embed.grad
            {
                let csr = EmbeddingCsr::build(env, tokens, v)?;
                bank.embedding_bwd_csr(env, &dh_pre, &csr, dembed, d)?;
            }
        }

        let host_losses = env.stream.clone_dtoh(&all_losses_d)?;
        let total_loss: f64 = host_losses.iter().map(|&x| x as f64).sum();
        let mean_loss = if valid_tokens > 0 {
            total_loss / valid_tokens as f64
        } else {
            0.0
        };
        Ok(ForwardMetrics {
            loss: mean_loss,
            valid_tokens,
            k_passes,
            bptt_passes: k_passes - bptt_start,
            pass2_plus_prefix_attn: if prefix_attn_cnt > 0 {
                prefix_attn_sum / prefix_attn_cnt as f32
            } else {
                0.0
            },
        })
    }

    /// Compute last-token logits `[B, V]` on GPU without full-sequence `[B, T, D]` D2H round-trip.
    pub fn forward_logits_last(
        &self,
        env: &CudaEnv,
        bank: &KernelBank,
        tokens: &[i32],
        b: usize,
        t: usize,
        k_passes: usize,
    ) -> Result<Vec<f32>> {
        let d = self.cfg.d_model;
        let v = self.cfg.vocab_size;
        if self.cfg.use_bf16 {
            let (y_final, _) = self.forward_hidden_bf16(env, bank, tokens, b, t, k_passes, 0)?;
            let mut last_d = env.alloc_bf16_uninit(b * d)?;
            bank.slice_last_token_bf16(env, &y_final, &mut last_d, b, t, d)?;
            let mut logits_d = env.alloc_uninit_f32(b * v)?;
            env.gemm_bf16_to_f32(
                false,
                true,
                b,
                v,
                d,
                1.0,
                &last_d,
                self.embed.bf16_ref()?,
                0.0,
                &mut logits_d,
            )?;
            return Ok(env.stream.clone_dtoh(&logits_d)?);
        }

        let n = b * t;
        let strict = self.cfg.strict_fp32;
        let loop_res_scale = self.loop_res_scale();

        let tok_d = env.stream.clone_htod(tokens)?;
        let mut h = env.alloc_f32(n * d)?;
        bank.embedding_fwd(env, &self.embed.data, &tok_d, &mut h, n, d, v)?;
        for layer in &self.prelude {
            let (nh, _) =
                layer.forward(env, bank, &self.cfg, &h, None, None, b, t, 1.0, 0, false)?;
            h = nh;
        }
        let mut h_prelude = env.alloc_f32(n * d)?;
        env.stream.memcpy_dtod(&h, &mut h_prelude)?;
        let mut ma_curr = env.alloc_f32(n * d)?;
        let mut mb_curr = env.alloc_f32(n * d)?;
        if self.cfg.loop_mode == LoopMode::Both
            && let Some(na) = &self.msg_norm_a
        {
            let mut ia = env.alloc_uninit_f32(n)?;
            bank.rmsnorm_fwd(
                env,
                &h_prelude,
                &na.data,
                &mut ma_curr,
                &mut ia,
                n,
                d,
                self.cfg.rms_eps,
            )?;
        }
        let b2_idx = self.b2_idx();

        for k in 0..k_passes {
            let mut cur = env.alloc_uninit_f32(n * d)?;
            match self.cfg.loop_mode {
                LoopMode::MessageOnly => env.stream.memcpy_dtod(&h_prelude, &mut cur)?,
                LoopMode::ChainOnly | LoopMode::Both => env.stream.memcpy_dtod(&h, &mut cur)?,
            }
            let msg = if k > 0 && self.cfg.loop_mode != LoopMode::ChainOnly {
                Some((&ma_curr, &mb_curr))
            } else {
                None
            };
            let mut h_b2 = env.alloc_uninit_f32(n * d)?;
            for (li, layer) in self.loop_layers.iter().enumerate() {
                let (nc, _) = layer.forward(
                    env,
                    bank,
                    &self.cfg,
                    &cur,
                    msg,
                    Some(k),
                    b,
                    t,
                    loop_res_scale,
                    0,
                    false,
                )?;
                cur = nc;
                if li == b2_idx {
                    env.stream.memcpy_dtod(&cur, &mut h_b2)?;
                }
            }
            if k + 1 < k_passes
                && let (Some(na), Some(nb)) = (&self.msg_norm_a, &self.msg_norm_b)
            {
                if self.cfg.loop_mode == LoopMode::MessageOnly {
                    let mut ia = env.alloc_uninit_f32(n)?;
                    bank.rmsnorm_fwd(
                        env,
                        &h_b2,
                        &na.data,
                        &mut ma_curr,
                        &mut ia,
                        n,
                        d,
                        self.cfg.rms_eps,
                    )?;
                }
                let mut ib = env.alloc_uninit_f32(n)?;
                bank.rmsnorm_fwd(
                    env,
                    &cur,
                    &nb.data,
                    &mut mb_curr,
                    &mut ib,
                    n,
                    d,
                    self.cfg.rms_eps,
                )?;
            }
            if let Some(wg) = &self.write_gate {
                let mut h_norm = env.alloc_uninit_f32(n * d)?;
                let mut inv_r = env.alloc_uninit_f32(n)?;
                bank.rmsnorm_fwd(
                    env,
                    &cur,
                    &wg.norm_w.data,
                    &mut h_norm,
                    &mut inv_r,
                    n,
                    d,
                    self.cfg.rms_eps,
                )?;
                let mut z = env.alloc_uninit_f32(n)?;
                TransformerLayer::gemm(
                    env,
                    strict,
                    false,
                    false,
                    n,
                    1,
                    d,
                    1.0,
                    &h_norm,
                    &wg.proj_w.data,
                    0.0,
                    &mut z,
                )?;
                bank.add_scalar_bias(env, &mut z, &wg.proj_b.data, n)?;
                let mut h_next = env.alloc_uninit_f32(n * d)?;
                bank.write_gate_fwd(env, &h, &cur, &z, &mut h_next, n, d, 1)?;
                h = h_next;
            } else {
                h = cur;
            }
        }
        for layer in &self.coda {
            let (nh, _) =
                layer.forward(env, bank, &self.cfg, &h, None, None, b, t, 1.0, 0, false)?;
            h = nh;
        }
        let mut y_final = env.alloc_f32(n * d)?;
        let mut inv_rf = env.alloc_f32(n)?;
        bank.rmsnorm_fwd(
            env,
            &h,
            &self.final_norm.data,
            &mut y_final,
            &mut inv_rf,
            n,
            d,
            self.cfg.rms_eps,
        )?;

        // Gather ONLY the last position of each batch element on GPU via slice_last_token_f32 (zero [B,T,D] D2H!)
        let mut last_d = env.alloc_uninit_f32(b * d)?;
        bank.slice_last_token_f32(env, &y_final, &mut last_d, b, t, d)?;
        let mut logits_d = env.alloc_f32(b * v)?;
        TransformerLayer::gemm(
            env,
            strict,
            false,
            true,
            b,
            v,
            d,
            1.0,
            &last_d,
            &self.embed.data,
            0.0,
            &mut logits_d,
        )?;
        Ok(env.stream.clone_dtoh(&logits_d)?)
    }

    /// Forward-only returning final RMSNormed hidden states `[B * T * D]` and full logits `[B * T * V]`.
    pub fn forward_logits_all(
        &self,
        env: &CudaEnv,
        bank: &KernelBank,
        tokens: &[i32],
        b: usize,
        t: usize,
        k_passes: usize,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let n = b * t;
        let d = self.cfg.d_model;
        let v = self.cfg.vocab_size;
        if self.cfg.use_bf16 {
            let (y_final, _) = self.forward_hidden_bf16(env, bank, tokens, b, t, k_passes, 0)?;
            let mut logits_d = env.alloc_uninit_f32(n * v)?;
            env.gemm_bf16_to_f32(
                false,
                true,
                n,
                v,
                d,
                1.0,
                &y_final,
                self.embed.bf16_ref()?,
                0.0,
                &mut logits_d,
            )?;
            let y_h: Vec<f32> = env
                .stream
                .clone_dtoh(&y_final)?
                .into_iter()
                .map(|x| x.to_f32())
                .collect();
            let l_h: Vec<f32> = env.stream.clone_dtoh(&logits_d)?;
            return Ok((y_h, l_h));
        }

        let strict = self.cfg.strict_fp32;
        let loop_res_scale = self.loop_res_scale();

        let tok_d = env.stream.clone_htod(tokens)?;
        let mut h = env.alloc_f32(n * d)?;
        bank.embedding_fwd(env, &self.embed.data, &tok_d, &mut h, n, d, v)?;

        for layer in &self.prelude {
            let (nh, _) =
                layer.forward(env, bank, &self.cfg, &h, None, None, b, t, 1.0, 0, false)?;
            h = nh;
        }
        let mut h_prelude = env.alloc_f32(n * d)?;
        env.stream.memcpy_dtod(&h, &mut h_prelude)?;

        let mut ma_curr = env.alloc_f32(n * d)?;
        let mut mb_curr = env.alloc_f32(n * d)?;
        if self.cfg.loop_mode == LoopMode::Both
            && let Some(na) = &self.msg_norm_a
        {
            let mut ia = env.alloc_uninit_f32(n)?;
            bank.rmsnorm_fwd(
                env,
                &h_prelude,
                &na.data,
                &mut ma_curr,
                &mut ia,
                n,
                d,
                self.cfg.rms_eps,
            )?;
        }
        let b2_idx = self.b2_idx();

        for k in 0..k_passes {
            let mut cur = env.alloc_uninit_f32(n * d)?;
            match self.cfg.loop_mode {
                LoopMode::MessageOnly => env.stream.memcpy_dtod(&h_prelude, &mut cur)?,
                LoopMode::ChainOnly | LoopMode::Both => env.stream.memcpy_dtod(&h, &mut cur)?,
            }
            let msg = if k > 0 && self.cfg.loop_mode != LoopMode::ChainOnly {
                Some((&ma_curr, &mb_curr))
            } else {
                None
            };
            let mut h_b2 = env.alloc_uninit_f32(n * d)?;
            for (li, layer) in self.loop_layers.iter().enumerate() {
                let (nc, _) = layer.forward(
                    env,
                    bank,
                    &self.cfg,
                    &cur,
                    msg,
                    Some(k),
                    b,
                    t,
                    loop_res_scale,
                    0,
                    false,
                )?;
                cur = nc;
                if li == b2_idx {
                    env.stream.memcpy_dtod(&cur, &mut h_b2)?;
                }
            }
            if k + 1 < k_passes
                && let (Some(na), Some(nb)) = (&self.msg_norm_a, &self.msg_norm_b)
            {
                if self.cfg.loop_mode == LoopMode::MessageOnly {
                    let mut ia = env.alloc_uninit_f32(n)?;
                    bank.rmsnorm_fwd(
                        env,
                        &h_b2,
                        &na.data,
                        &mut ma_curr,
                        &mut ia,
                        n,
                        d,
                        self.cfg.rms_eps,
                    )?;
                }
                let mut ib = env.alloc_uninit_f32(n)?;
                bank.rmsnorm_fwd(
                    env,
                    &cur,
                    &nb.data,
                    &mut mb_curr,
                    &mut ib,
                    n,
                    d,
                    self.cfg.rms_eps,
                )?;
            }
            if let Some(wg) = &self.write_gate {
                let mut h_norm = env.alloc_uninit_f32(n * d)?;
                let mut inv_r = env.alloc_uninit_f32(n)?;
                bank.rmsnorm_fwd(
                    env,
                    &cur,
                    &wg.norm_w.data,
                    &mut h_norm,
                    &mut inv_r,
                    n,
                    d,
                    self.cfg.rms_eps,
                )?;
                let mut z = env.alloc_uninit_f32(n)?;
                TransformerLayer::gemm(
                    env,
                    strict,
                    false,
                    false,
                    n,
                    1,
                    d,
                    1.0,
                    &h_norm,
                    &wg.proj_w.data,
                    0.0,
                    &mut z,
                )?;
                bank.add_scalar_bias(env, &mut z, &wg.proj_b.data, n)?;
                let mut h_next = env.alloc_uninit_f32(n * d)?;
                bank.write_gate_fwd(env, &h, &cur, &z, &mut h_next, n, d, 1)?;
                h = h_next;
            } else {
                h = cur;
            }
        }
        for layer in &self.coda {
            let (nh, _) =
                layer.forward(env, bank, &self.cfg, &h, None, None, b, t, 1.0, 0, false)?;
            h = nh;
        }
        let mut y_final = env.alloc_f32(n * d)?;
        let mut inv_rf = env.alloc_f32(n)?;
        bank.rmsnorm_fwd(
            env,
            &h,
            &self.final_norm.data,
            &mut y_final,
            &mut inv_rf,
            n,
            d,
            self.cfg.rms_eps,
        )?;
        let mut logits_d = env.alloc_f32(n * v)?;
        TransformerLayer::gemm(
            env,
            strict,
            false,
            true,
            n,
            v,
            d,
            1.0,
            &y_final,
            &self.embed.data,
            0.0,
            &mut logits_d,
        )?;
        Ok((
            env.stream.clone_dtoh(&y_final)?,
            env.stream.clone_dtoh(&logits_d)?,
        ))
    }
}
