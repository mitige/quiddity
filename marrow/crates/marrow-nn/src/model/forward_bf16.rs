//! BF16 looped-model passes: hidden states, evaluation, and the unified forward+backward engine.

use super::*;

impl LoopedTransformer {
    /// Forward-only BF16 pass through embed -> prelude -> loop x K -> coda -> final_norm.
    /// Returns `(y_final: [B*T, D] BF16, pass2_plus_prefix_attn)`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_hidden_bf16(
        &self,
        env: &CudaEnv,
        bank: &KernelBank,
        tokens: &[i32],
        b: usize,
        t: usize,
        k_passes: usize,
        prefix_len_audit: usize,
    ) -> Result<(CudaSlice<bf16>, f32)> {
        self.forward_hidden_bf16_with_engram(
            env,
            bank,
            tokens,
            None,
            b,
            t,
            k_passes,
            prefix_len_audit,
        )
    }

    /// Forward-only BF16 pass with optional host-RAM `Engram` conditional-memory residual `[B*T, D]`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_hidden_bf16_with_engram(
        &self,
        env: &CudaEnv,
        bank: &KernelBank,
        tokens: &[i32],
        engram_residual: Option<&CudaSlice<bf16>>,
        b: usize,
        t: usize,
        k_passes: usize,
        prefix_len_audit: usize,
    ) -> Result<(CudaSlice<bf16>, f32)> {
        let n = b * t;
        let d = self.cfg.d_model;
        let v = self.cfg.vocab_size;
        let loop_res_scale = self.loop_res_scale();

        let mut scratch = Bf16LayerScratch::new(env, &self.cfg, b, t)?;
        let tok_d = env.stream.clone_htod(tokens)?;
        let mut h = env.alloc_bf16_uninit(n * d)?;
        let mut h_next = env.alloc_bf16_uninit(n * d)?;
        bank.embedding_fwd_bf16(env, self.embed.bf16_ref()?, &tok_d, &mut h, n, d, v)?;
        if let Some(eng) = engram_residual {
            bank.add_bf16(env, &h, eng, &mut h_next, n * d)?;
            std::mem::swap(&mut h, &mut h_next);
        }

        for layer in &self.prelude {
            layer.forward_bf16(
                env,
                bank,
                &self.cfg,
                &h,
                &mut h_next,
                &mut scratch,
                None,
                None,
                b,
                t,
                1.0,
                0,
            )?;
            std::mem::swap(&mut h, &mut h_next);
        }
        let mut h_prelude = env.alloc_bf16_uninit(n * d)?;
        env.stream.memcpy_dtod(&h, &mut h_prelude)?;

        let mut ma_curr = env.alloc_bf16(n * d)?;
        let mut mb_curr = env.alloc_bf16(n * d)?;
        let mut inv_tmp = env.alloc_uninit_f32(n)?;
        if self.cfg.loop_mode == LoopMode::Both
            && let Some(na) = &self.msg_norm_a
        {
            bank.rmsnorm_fwd_bf16(
                env,
                &h_prelude,
                &na.data,
                &mut ma_curr,
                &mut inv_tmp,
                n,
                d,
                self.cfg.rms_eps,
            )?;
        }

        let b2_idx = self.b2_idx();
        let mut cur = env.alloc_bf16_uninit(n * d)?;
        let mut cur_next = env.alloc_bf16_uninit(n * d)?;
        let mut h_b2 = env.alloc_bf16_uninit(n * d)?;
        let mut wg_h_norm = if self.write_gate.is_some() {
            Some(env.alloc_bf16_uninit(n * d)?)
        } else {
            None
        };
        let mut wg_z = if self.write_gate.is_some() {
            Some(env.alloc_bf16_uninit(n)?)
        } else {
            None
        };

        let mut prefix_attn_sum = 0.0f32;
        let mut prefix_attn_cnt = 0usize;

        for k in 0..k_passes {
            match self.cfg.loop_mode {
                LoopMode::MessageOnly => env.stream.memcpy_dtod(&h_prelude, &mut cur)?,
                LoopMode::ChainOnly | LoopMode::Both => env.stream.memcpy_dtod(&h, &mut cur)?,
            }
            let msg = if k > 0 && self.cfg.loop_mode != LoopMode::ChainOnly {
                Some((&ma_curr, &mb_curr))
            } else {
                None
            };
            let audit_len = if k >= 1 { prefix_len_audit } else { 0 };
            for (li, layer) in self.loop_layers.iter().enumerate() {
                let pm = layer.forward_bf16(
                    env,
                    bank,
                    &self.cfg,
                    &cur,
                    &mut cur_next,
                    &mut scratch,
                    msg,
                    Some(k),
                    b,
                    t,
                    loop_res_scale,
                    audit_len,
                )?;
                if audit_len > 0 {
                    prefix_attn_sum += pm;
                    prefix_attn_cnt += 1;
                }
                std::mem::swap(&mut cur, &mut cur_next);
                if li == b2_idx && self.cfg.loop_mode == LoopMode::MessageOnly {
                    env.stream.memcpy_dtod(&cur, &mut h_b2)?;
                }
            }
            if k + 1 < k_passes
                && let (Some(na), Some(nb)) = (&self.msg_norm_a, &self.msg_norm_b)
            {
                if self.cfg.loop_mode == LoopMode::MessageOnly {
                    bank.rmsnorm_fwd_bf16(
                        env,
                        &h_b2,
                        &na.data,
                        &mut ma_curr,
                        &mut inv_tmp,
                        n,
                        d,
                        self.cfg.rms_eps,
                    )?;
                }
                bank.rmsnorm_fwd_bf16(
                    env,
                    &cur,
                    &nb.data,
                    &mut mb_curr,
                    &mut inv_tmp,
                    n,
                    d,
                    self.cfg.rms_eps,
                )?;
            }
            if let Some(wg) = &self.write_gate {
                let h_norm = wg_h_norm.as_mut().unwrap();
                let z = wg_z.as_mut().unwrap();
                bank.rmsnorm_fwd_bf16(
                    env,
                    &cur,
                    &wg.norm_w.data,
                    h_norm,
                    &mut inv_tmp,
                    n,
                    d,
                    self.cfg.rms_eps,
                )?;
                env.gemm_bf16(
                    false,
                    false,
                    n,
                    1,
                    d,
                    1.0,
                    h_norm,
                    wg.proj_w.bf16_ref()?,
                    0.0,
                    z,
                )?;
                bank.add_scalar_bias_bf16(env, z, &wg.proj_b.data, n)?;
                bank.write_gate_fwd_bf16(env, &h, &cur, z, &mut h_next, n, d, 1)?;
                std::mem::swap(&mut h, &mut h_next);
            } else {
                std::mem::swap(&mut h, &mut cur);
            }
        }

        for layer in &self.coda {
            layer.forward_bf16(
                env,
                bank,
                &self.cfg,
                &h,
                &mut h_next,
                &mut scratch,
                None,
                None,
                b,
                t,
                1.0,
                0,
            )?;
            std::mem::swap(&mut h, &mut h_next);
        }

        let mut y_final = env.alloc_bf16_uninit(n * d)?;
        bank.rmsnorm_fwd_bf16(
            env,
            &h,
            &self.final_norm.data,
            &mut y_final,
            &mut inv_tmp,
            n,
            d,
            self.cfg.rms_eps,
        )?;

        let mean_pm = if prefix_attn_cnt > 0 {
            prefix_attn_sum / prefix_attn_cnt as f32
        } else {
            0.0
        };
        Ok((y_final, mean_pm))
    }

    /// Forward-only BF16 evaluation of cross-entropy loss (zero backward graph / activation caches).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_eval_lm_bf16(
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
        let n = b * t;
        let d = self.cfg.d_model;
        let v = self.cfg.vocab_size;
        let (y_final, pass2_plus_prefix_attn) =
            self.forward_hidden_bf16(env, bank, tokens, b, t, k_passes, prefix_len_audit)?;

        let valid_tokens = targets
            .iter()
            .filter(|&&tg| tg >= 0 && (tg as usize) < v)
            .count();
        let targets_d = env.stream.clone_htod(targets)?;
        let mut all_losses_d = env.alloc_f32(n)?;
        let chunk = self.cfg.ce_chunk_size.min(n).max(1);
        let mut logits_buf = env.alloc_bf16_uninit(chunk * v)?;
        let mut dlogits_buf = env.alloc_bf16_uninit(chunk * v)?;
        let embed_bf16 = self.embed.bf16_ref()?;

        let mut start = 0usize;
        while start < n {
            let c_len = (n - start).min(chunk);
            let y_view = y_final.slice(start * d..(start + c_len) * d);
            let mut l_view = logits_buf.slice_mut(0..c_len * v);
            env.gemm_bf16(
                false,
                true,
                c_len,
                v,
                d,
                1.0,
                &y_view,
                embed_bf16,
                0.0,
                &mut l_view,
            )?;
            let l_ro = logits_buf.slice(0..c_len * v);
            let t_view = targets_d.slice(start..start + c_len);
            let mut lo_view = all_losses_d.slice_mut(start..start + c_len);
            let mut dl_view = dlogits_buf.slice_mut(0..c_len * v);
            bank.ce_chunk_fwd_bwd_bf16(
                env,
                &l_ro,
                &t_view,
                &mut lo_view,
                None,
                &mut dl_view,
                c_len,
                v,
                0.0,
            )?;
            start += c_len;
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
            bptt_passes: 0,
            pass2_plus_prefix_attn,
        })
    }

    /// Forward-only BF16 evaluation of cross-entropy loss with optional `Engram` residual `[B*T, D]`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_eval_lm_bf16_with_engram(
        &self,
        env: &CudaEnv,
        bank: &KernelBank,
        tokens: &[i32],
        targets: &[i32],
        engram_residual: Option<&CudaSlice<bf16>>,
        b: usize,
        t: usize,
        k_passes: usize,
        prefix_len_audit: usize,
    ) -> Result<ForwardMetrics> {
        let n = b * t;
        let d = self.cfg.d_model;
        let v = self.cfg.vocab_size;
        let (y_final, pass2_plus_prefix_attn) = self.forward_hidden_bf16_with_engram(
            env,
            bank,
            tokens,
            engram_residual,
            b,
            t,
            k_passes,
            prefix_len_audit,
        )?;
        let targets_d = env.stream.clone_htod(targets)?;
        let mut all_losses_d = env.alloc_f32(n)?;
        let valid_tokens = targets
            .iter()
            .filter(|&&tg| tg >= 0 && (tg as usize) < v)
            .count();
        let chunk = self.cfg.ce_chunk_size.min(n).max(1);
        let mut logits_buf = env.alloc_bf16_uninit(chunk * v)?;
        let mut dlogits_buf = env.alloc_bf16_uninit(chunk * v)?;
        let embed_bf16 = self.embed.bf16_ref()?;
        let mut start = 0usize;
        while start < n {
            let c_len = (n - start).min(chunk);
            let y_view = y_final.slice(start * d..(start + c_len) * d);
            let mut l_view = logits_buf.slice_mut(0..c_len * v);
            env.gemm_bf16(false, true, c_len, v, d, 1.0, &y_view, embed_bf16, 0.0, &mut l_view)?;
            let l_ro = logits_buf.slice(0..c_len * v);
            let t_view = targets_d.slice(start..start + c_len);
            let mut lo_view = all_losses_d.slice_mut(start..start + c_len);
            let mut dl_view = dlogits_buf.slice_mut(0..c_len * v);
            bank.ce_chunk_fwd_bwd_bf16(
                env,
                &l_ro,
                &t_view,
                &mut lo_view,
                None,
                &mut dl_view,
                c_len,
                v,
                0.0,
            )?;
            start += c_len;
        }
        let host_losses = env.stream.clone_dtoh(&all_losses_d)?;
        let total: f64 = host_losses.iter().map(|&x| x as f64).sum();
        let loss = if valid_tokens > 0 {
            total / (valid_tokens as f64)
        } else {
            f64::NAN
        };
        Ok(ForwardMetrics {
            loss,
            valid_tokens,
            k_passes,
            bptt_passes: 0,
            pass2_plus_prefix_attn,
        })
    }

    /// Unified BF16 mixed-precision forward + backward engine supporting Standard/Weighted CE,
    /// Deep Loop Supervision (`Ouro` / LoopLM, `arXiv:2510.25741`), optional `Engram` host-RAM
    /// conditional-memory residual injection (`arXiv:2601.07372`), and fused GRPO + Shulman `k3` KL.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_backward_bf16_core(
        &mut self,
        env: &CudaEnv,
        bank: &KernelBank,
        tokens: &[i32],
        objective: Bf16HeadObjective<'_>,
        b: usize,
        t: usize,
        k_passes: usize,
        k_bptt: usize,
        prefix_len_audit: usize,
        deep_sup_weight: f32,
        engram_residual: Option<&CudaSlice<bf16>>,
        mut d_engram_out: Option<&mut CudaSlice<bf16>>,
    ) -> Result<(ForwardMetrics, GrpoStepStats, f64)> {
        let n = b * t;
        let d = self.cfg.d_model;
        let v = self.cfg.vocab_size;
        let loop_res_scale = self.loop_res_scale();
        let bptt_start = k_passes.saturating_sub(k_bptt.max(1));
        let pass_level_ckpt = self.cfg.pass_level_checkpoint;
        let need_prelude_bwd = bptt_start == 0
            || self.cfg.loop_mode == LoopMode::MessageOnly
            || self.cfg.loop_mode == LoopMode::Both
            || d_engram_out.is_some();

        // Plan compact BF16 saved-activation pool (default 2.40 GiB for RTX 3060; override with
        // MARROW_SAVED_POOL_MIB on 24–96 GiB GPUs for larger zero-recompute batches).
        let saved_pool_budget_bytes: usize = std::env::var("MARROW_SAVED_POOL_MIB")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .filter(|&mib| mib >= 256)
            .map(|mib| mib.saturating_mul(1024 * 1024))
            .unwrap_or(2_520_000_000);
        let per_layer_bytes = Bf16LayerSaved::estimated_bytes(&self.cfg, b, t).max(1);
        let mut prelude_slots: Vec<Option<usize>> = vec![None; self.prelude.len()];
        let mut loop_slots: Vec<Vec<Option<usize>>> =
            vec![vec![None; self.loop_layers.len()]; k_passes];
        let mut coda_slots: Vec<Option<usize>> = vec![None; self.coda.len()];
        let use_pass_recomp_pool = pass_level_ckpt
            && !self.loop_layers.is_empty()
            && self.loop_layers.len().saturating_mul(per_layer_bytes) <= saved_pool_budget_bytes;

        let saved_pool_count = if pass_level_ckpt {
            if use_pass_recomp_pool {
                self.loop_layers.len()
            } else {
                0
            }
        } else {
            let max_slots = saved_pool_budget_bytes / per_layer_bytes;
            let mut next_slot = 0usize;
            for ci in 0..self.coda.len() {
                if next_slot < max_slots {
                    coda_slots[ci] = Some(next_slot);
                    next_slot += 1;
                }
            }
            for k in (bptt_start..k_passes).rev() {
                for li in 0..self.loop_layers.len() {
                    if next_slot < max_slots {
                        loop_slots[k][li] = Some(next_slot);
                        next_slot += 1;
                    }
                }
            }
            if need_prelude_bwd {
                for li in 0..self.prelude.len() {
                    if next_slot < max_slots {
                        prelude_slots[li] = Some(next_slot);
                        next_slot += 1;
                    }
                }
            }
            next_slot
        };

        let mut scratch = self.take_or_alloc_bf16_scratch(env, b, t)?;
        let mut saved_pool = self.take_or_alloc_bf16_saved_pool(env, saved_pool_count, b, t)?;
        let tok_d = env.stream.clone_htod(tokens)?;
        let mut h = env.alloc_bf16_uninit(n * d)?;
        let mut h_next = env.alloc_bf16_uninit(n * d)?;
        bank.embedding_fwd_bf16(env, self.embed.bf16_ref()?, &tok_d, &mut h, n, d, v)?;
        if let Some(eng) = engram_residual {
            bank.add_bf16(env, &h, eng, &mut h_next, n * d)?;
            std::mem::swap(&mut h, &mut h_next);
        }

        // Prelude (save each layer's [N, D] BF16 input; optionally cache layer activations in saved_pool)
        let mut prelude_inputs: Vec<CudaSlice<bf16>> = Vec::with_capacity(self.prelude.len());
        for (li, layer) in self.prelude.iter().enumerate() {
            if need_prelude_bwd {
                let mut x_save = env.alloc_bf16_uninit(n * d)?;
                env.stream.memcpy_dtod(&h, &mut x_save)?;
                prelude_inputs.push(x_save);
            }
            if let Some(slot) = prelude_slots[li] {
                layer.forward_bf16_with_saved(
                    env,
                    bank,
                    &self.cfg,
                    &h,
                    &mut h_next,
                    &mut saved_pool[slot],
                    &mut scratch.tmp,
                    None,
                    None,
                    b,
                    t,
                    1.0,
                    0,
                )?;
            } else {
                layer.forward_bf16(
                    env,
                    bank,
                    &self.cfg,
                    &h,
                    &mut h_next,
                    &mut scratch,
                    None,
                    None,
                    b,
                    t,
                    1.0,
                    0,
                )?;
            }
            std::mem::swap(&mut h, &mut h_next);
        }
        let mut h_prelude = env.alloc_bf16_uninit(n * d)?;
        env.stream.memcpy_dtod(&h, &mut h_prelude)?;

        // Forward loop: skip saving pass checkpoints for k < bptt_start!
        let mut pass_h_prev: Vec<Option<CudaSlice<bf16>>> = Vec::with_capacity(k_passes);
        let mut pass_ma_in: Vec<Option<CudaSlice<bf16>>> = Vec::with_capacity(k_passes);
        let mut pass_mb_in: Vec<Option<CudaSlice<bf16>>> = Vec::with_capacity(k_passes);
        let mut pass_layer_inputs: Vec<Option<Vec<CudaSlice<bf16>>>> = Vec::with_capacity(k_passes);
        let mut pass_hb2: Vec<Option<CudaSlice<bf16>>> = Vec::with_capacity(k_passes);
        let mut pass_hblock_out: Vec<Option<CudaSlice<bf16>>> = Vec::with_capacity(k_passes);

        let mut ma_curr = env.alloc_bf16(n * d)?;
        let mut mb_curr = env.alloc_bf16(n * d)?;
        let mut inv_a_prelude = env.alloc_f32(n)?;
        let mut inv_tmp = env.alloc_uninit_f32(n)?;
        if self.cfg.loop_mode == LoopMode::Both
            && let Some(na) = &self.msg_norm_a
        {
            bank.rmsnorm_fwd_bf16(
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
        // In Both mode, ma is constant across all k >= 1 (equals RMSNorm(h_prelude, msg_norm_a)); keep one shared copy!
        let ma_prelude_shared = if self.cfg.loop_mode == LoopMode::Both {
            let mut cp = env.alloc_bf16_uninit(n * d)?;
            env.stream.memcpy_dtod(&ma_curr, &mut cp)?;
            Some(cp)
        } else {
            None
        };

        let b2_idx = self.b2_idx();
        let mut cur = env.alloc_bf16_uninit(n * d)?;
        let mut cur_next = env.alloc_bf16_uninit(n * d)?;
        let mut h_b2 = env.alloc_bf16_uninit(n * d)?;
        let mut wg_h_norm = if self.write_gate.is_some() {
            Some(env.alloc_bf16_uninit(n * d)?)
        } else {
            None
        };
        let mut wg_z = if self.write_gate.is_some() {
            Some(env.alloc_bf16_uninit(n)?)
        } else {
            None
        };

        let mut prefix_attn_sum = 0.0f32;
        let mut prefix_attn_cnt = 0usize;

        for k in 0..k_passes {
            let need_bwd_k = k >= bptt_start;
            if need_bwd_k {
                let mut h_prev_save = env.alloc_bf16_uninit(n * d)?;
                env.stream.memcpy_dtod(&h, &mut h_prev_save)?;
                pass_h_prev.push(Some(h_prev_save));
            } else {
                pass_h_prev.push(None);
            }

            match self.cfg.loop_mode {
                LoopMode::MessageOnly => env.stream.memcpy_dtod(&h_prelude, &mut cur)?,
                LoopMode::ChainOnly | LoopMode::Both => env.stream.memcpy_dtod(&h, &mut cur)?,
            }

            if need_bwd_k && k > 0 && self.cfg.loop_mode != LoopMode::ChainOnly {
                if self.cfg.loop_mode == LoopMode::MessageOnly {
                    let mut ma_s = env.alloc_bf16_uninit(n * d)?;
                    env.stream.memcpy_dtod(&ma_curr, &mut ma_s)?;
                    pass_ma_in.push(Some(ma_s));
                } else {
                    // Both mode reuses `ma_prelude_shared` — zero per-pass ma VRAM!
                    pass_ma_in.push(None);
                }
                let mut mb_s = env.alloc_bf16_uninit(n * d)?;
                env.stream.memcpy_dtod(&mb_curr, &mut mb_s)?;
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
            let save_layers_now = need_bwd_k && !pass_level_ckpt;
            let mut l_ins = if save_layers_now {
                Some(Vec::with_capacity(self.loop_layers.len()))
            } else {
                None
            };

            for (li, layer) in self.loop_layers.iter().enumerate() {
                if let Some(ref mut vec_in) = l_ins {
                    let mut x_s = env.alloc_bf16_uninit(n * d)?;
                    env.stream.memcpy_dtod(&cur, &mut x_s)?;
                    vec_in.push(x_s);
                }
                let pm = if let Some(slot) = loop_slots[k][li] {
                    layer.forward_bf16_with_saved(
                        env,
                        bank,
                        &self.cfg,
                        &cur,
                        &mut cur_next,
                        &mut saved_pool[slot],
                        &mut scratch.tmp,
                        msg,
                        Some(k),
                        b,
                        t,
                        loop_res_scale,
                        audit_len,
                    )?
                } else {
                    layer.forward_bf16(
                        env,
                        bank,
                        &self.cfg,
                        &cur,
                        &mut cur_next,
                        &mut scratch,
                        msg,
                        Some(k),
                        b,
                        t,
                        loop_res_scale,
                        audit_len,
                    )?
                };
                if audit_len > 0 {
                    prefix_attn_sum += pm;
                    prefix_attn_cnt += 1;
                }
                std::mem::swap(&mut cur, &mut cur_next);
                if li == b2_idx && self.cfg.loop_mode == LoopMode::MessageOnly {
                    env.stream.memcpy_dtod(&cur, &mut h_b2)?;
                }
            }

            if save_layers_now {
                if self.cfg.loop_mode == LoopMode::MessageOnly {
                    let mut hb2_s = env.alloc_bf16_uninit(n * d)?;
                    env.stream.memcpy_dtod(&h_b2, &mut hb2_s)?;
                    pass_hb2.push(Some(hb2_s));
                } else {
                    pass_hb2.push(None);
                }
                let mut hbo_s = env.alloc_bf16_uninit(n * d)?;
                env.stream.memcpy_dtod(&cur, &mut hbo_s)?;
                pass_layer_inputs.push(l_ins);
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
                    bank.rmsnorm_fwd_bf16(
                        env,
                        &h_b2,
                        &na.data,
                        &mut ma_curr,
                        &mut inv_tmp,
                        n,
                        d,
                        self.cfg.rms_eps,
                    )?;
                }
                bank.rmsnorm_fwd_bf16(
                    env,
                    &cur,
                    &nb.data,
                    &mut mb_curr,
                    &mut inv_tmp,
                    n,
                    d,
                    self.cfg.rms_eps,
                )?;
            }
            if let Some(wg) = &self.write_gate {
                let h_norm = wg_h_norm.as_mut().unwrap();
                let z = wg_z.as_mut().unwrap();
                bank.rmsnorm_fwd_bf16(
                    env,
                    &cur,
                    &wg.norm_w.data,
                    h_norm,
                    &mut inv_tmp,
                    n,
                    d,
                    self.cfg.rms_eps,
                )?;
                env.gemm_bf16(
                    false,
                    false,
                    n,
                    1,
                    d,
                    1.0,
                    h_norm,
                    wg.proj_w.bf16_ref()?,
                    0.0,
                    z,
                )?;
                bank.add_scalar_bias_bf16(env, z, &wg.proj_b.data, n)?;
                bank.write_gate_fwd_bf16(env, &h, &cur, z, &mut h_next, n, d, 1)?;
                std::mem::swap(&mut h, &mut h_next);
            } else {
                std::mem::swap(&mut h, &mut cur);
            }
        }
        drop(ma_curr);
        drop(mb_curr);

        // Coda (save each layer's [N, D] BF16 input; optionally cache layer activations in saved_pool)
        let mut coda_inputs: Vec<CudaSlice<bf16>> = Vec::with_capacity(self.coda.len());
        for (ci, layer) in self.coda.iter().enumerate() {
            let mut x_save = env.alloc_bf16_uninit(n * d)?;
            env.stream.memcpy_dtod(&h, &mut x_save)?;
            coda_inputs.push(x_save);
            if let Some(slot) = coda_slots[ci] {
                layer.forward_bf16_with_saved(
                    env,
                    bank,
                    &self.cfg,
                    &h,
                    &mut h_next,
                    &mut saved_pool[slot],
                    &mut scratch.tmp,
                    None,
                    None,
                    b,
                    t,
                    1.0,
                    0,
                )?;
            } else {
                layer.forward_bf16(
                    env,
                    bank,
                    &self.cfg,
                    &h,
                    &mut h_next,
                    &mut scratch,
                    None,
                    None,
                    b,
                    t,
                    1.0,
                    0,
                )?;
            }
            std::mem::swap(&mut h, &mut h_next);
        }

        let mut y_final = env.alloc_bf16_uninit(n * d)?;
        let mut inv_rf = env.alloc_uninit_f32(n)?;
        bank.rmsnorm_fwd_bf16(
            env,
            &h,
            &self.final_norm.data,
            &mut y_final,
            &mut inv_rf,
            n,
            d,
            self.cfg.rms_eps,
        )?;

        // Chunked LM head forward + backward (Standard CE, Weighted CE, or GRPO+k3).
        // Defer small D2H loss/KL read until end-of-step so there is ZERO mid-step GPU sync stall!
        enum DeferredHeadMetrics {
            Ce {
                all_losses_d: CudaSlice<f32>,
                denom: f64,
                valid_tokens: usize,
            },
            Grpo {
                all_kl_d: CudaSlice<f32>,
                all_pg_d: CudaSlice<f32>,
                active_tokens: usize,
            },
        }
        let mut dy_final = env.alloc_bf16_uninit(n * d)?;
        let chunk = self.cfg.ce_chunk_size.min(n).max(1);
        let mut logits_buf = env.alloc_bf16_uninit(chunk * v)?;
        let mut dlogits_buf = env.alloc_bf16_uninit(chunk * v)?;
        let embed_trainable = self.embed.is_trainable() && self.embed.grad.is_some();

        // Capture CE targets/weights/denom when Ouro-style Deep Loop Supervision is active
        // (`deep_sup_weight > 0.0` with >= 2 BPTT loop passes). Uses already-saved `pass_h_prev[k+1]`
        // (exact post-write-gate hidden state exiting pass `k`) — zero extra persistent VRAM!
        let mut deep_sup_ctx: Option<(CudaSlice<i32>, Option<CudaSlice<f32>>, f64, f32)> = None;
        let deferred_metrics = match objective {
            Bf16HeadObjective::StandardCe {
                targets,
                token_weights,
                loss_weight,
            } => {
                let targets_d = env.stream.clone_htod(targets)?;
                let mut all_losses_d = env.alloc_f32(n)?;
                let (valid_cnt, denom, weights_d_opt) = if let Some(tw) = token_weights {
                    if tw.len() != n {
                        return Err(anyhow!("token_weights len {} != b*t {}", tw.len(), n));
                    }
                    let mut w_sum = 0.0f64;
                    let mut cnt = 0usize;
                    for (&tg, &w) in targets.iter().zip(tw.iter()) {
                        if tg >= 0 && (tg as usize) < v && w > 0.0 {
                            w_sum += w as f64;
                            cnt += 1;
                        }
                    }
                    (cnt, w_sum, Some(env.stream.clone_htod(tw)?))
                } else {
                    let cnt = targets
                        .iter()
                        .filter(|&&tg| tg >= 0 && (tg as usize) < v)
                        .count();
                    (cnt, cnt as f64, None)
                };
                let grad_scale = if denom > 0.0 {
                    (loss_weight as f64 / denom) as f32
                } else {
                    0.0
                };

                let mut start = 0usize;
                while start < n {
                    let c_len = (n - start).min(chunk);
                    let y_view = y_final.slice(start * d..(start + c_len) * d);
                    let mut l_view = logits_buf.slice_mut(0..c_len * v);
                    env.gemm_bf16(
                        false,
                        true,
                        c_len,
                        v,
                        d,
                        1.0,
                        &y_view,
                        self.embed.bf16_ref()?,
                        0.0,
                        &mut l_view,
                    )?;
                    let l_ro = logits_buf.slice(0..c_len * v);
                    let t_view = targets_d.slice(start..start + c_len);
                    let mut lo_view = all_losses_d.slice_mut(start..start + c_len);
                    let mut dl_view = dlogits_buf.slice_mut(0..c_len * v);
                    if let Some(ref wd) = weights_d_opt {
                        let w_view = wd.slice(start..start + c_len);
                        launch_ce_chunk_weighted_bf16(
                            env,
                            &l_ro,
                            &t_view,
                            &w_view,
                            &mut lo_view,
                            &mut dl_view,
                            c_len,
                            v,
                            grad_scale,
                        )?;
                    } else {
                        bank.ce_chunk_fwd_bwd_bf16(
                            env,
                            &l_ro,
                            &t_view,
                            &mut lo_view,
                            None,
                            &mut dl_view,
                            c_len,
                            v,
                            grad_scale,
                        )?;
                    }
                    let dl_ro = dlogits_buf.slice(0..c_len * v);
                    if embed_trainable {
                        env.gemm_bf16_to_f32(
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
                    env.gemm_bf16(
                        false,
                        false,
                        c_len,
                        d,
                        v,
                        1.0,
                        &dl_ro,
                        self.embed.bf16_ref()?,
                        0.0,
                        &mut dy_view,
                    )?;
                    start += c_len;
                }
                if deep_sup_weight > 0.0 && k_passes >= bptt_start + 2 && denom > 0.0 {
                    deep_sup_ctx = Some((targets_d, weights_d_opt, denom, loss_weight));
                }
                DeferredHeadMetrics::Ce {
                    all_losses_d,
                    denom,
                    valid_tokens: valid_cnt,
                }
            }
            Bf16HeadObjective::Grpo {
                targets,
                token_mask,
                seq_advantages,
                ref_logprobs,
                beta_kl,
            } => {
                if targets.len() != n
                    || token_mask.len() != n
                    || ref_logprobs.len() != n
                    || seq_advantages.len() != b
                {
                    return Err(anyhow!(
                        "GRPO shape mismatch: n={n}, b={b}, targets={}, mask={}, ref_lp={}, adv={}",
                        targets.len(),
                        token_mask.len(),
                        ref_logprobs.len(),
                        seq_advantages.len()
                    ));
                }
                let mut per_tok_adv = vec![0.0f32; n];
                let mut active_tokens = 0usize;
                for bi in 0..b {
                    let adv = seq_advantages[bi];
                    for ti in 0..t {
                        let idx = bi * t + ti;
                        per_tok_adv[idx] = adv;
                        if token_mask[idx] > 0.0 && targets[idx] >= 0 && (targets[idx] as usize) < v
                        {
                            active_tokens += 1;
                        }
                    }
                }
                let inv_active = if active_tokens > 0 {
                    1.0f32 / (active_tokens as f32)
                } else {
                    0.0
                };
                let targets_d = env.stream.clone_htod(targets)?;
                let mask_d = env.stream.clone_htod(token_mask)?;
                let adv_d = env.stream.clone_htod(&per_tok_adv)?;
                let ref_d = env.stream.clone_htod(ref_logprobs)?;
                let mut all_kl_d = env.alloc_f32(n)?;
                let mut all_pg_d = env.alloc_f32(n)?;

                let mut start = 0usize;
                while start < n {
                    let c_len = (n - start).min(chunk);
                    let y_view = y_final.slice(start * d..(start + c_len) * d);
                    let mut l_view = logits_buf.slice_mut(0..c_len * v);
                    env.gemm_bf16(
                        false,
                        true,
                        c_len,
                        v,
                        d,
                        1.0,
                        &y_view,
                        self.embed.bf16_ref()?,
                        0.0,
                        &mut l_view,
                    )?;
                    let l_ro = logits_buf.slice(0..c_len * v);
                    let t_view = targets_d.slice(start..start + c_len);
                    let m_view = mask_d.slice(start..start + c_len);
                    let a_view = adv_d.slice(start..start + c_len);
                    let r_view = ref_d.slice(start..start + c_len);
                    let mut kl_view = all_kl_d.slice_mut(start..start + c_len);
                    let mut pg_view = all_pg_d.slice_mut(start..start + c_len);
                    let mut dl_view = dlogits_buf.slice_mut(0..c_len * v);
                    launch_grpo_chunk_bf16(
                        env,
                        &l_ro,
                        &t_view,
                        &m_view,
                        &a_view,
                        &r_view,
                        &mut kl_view,
                        &mut pg_view,
                        &mut dl_view,
                        c_len,
                        v,
                        beta_kl,
                        inv_active,
                    )?;
                    let dl_ro = dlogits_buf.slice(0..c_len * v);
                    if embed_trainable {
                        env.gemm_bf16_to_f32(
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
                    env.gemm_bf16(
                        false,
                        false,
                        c_len,
                        d,
                        v,
                        1.0,
                        &dl_ro,
                        self.embed.bf16_ref()?,
                        0.0,
                        &mut dy_view,
                    )?;
                    start += c_len;
                }
                DeferredHeadMetrics::Grpo {
                    all_kl_d,
                    all_pg_d,
                    active_tokens,
                }
            }
        };
        drop(logits_buf);
        drop(dlogits_buf);
        drop(y_final);

        // Final RMSNorm backward
        let mut dh = env.alloc_bf16_uninit(n * d)?;
        let mut dh_next = env.alloc_bf16_uninit(n * d)?;
        {
            let dw = self
                .final_norm
                .grad
                .as_mut()
                .unwrap_or(&mut scratch.tmp.dummy_dw_d);
            bank.rmsnorm_bwd_bf16(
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

        // Track auxiliary Deep Loop Supervision losses across intermediate BPTT passes.
        let mut aux_loss_sum = 0.0f64;
        let mut aux_loss_cnt = 0usize;
        let aux_n_passes = k_passes.saturating_sub(bptt_start + 1);
        let aux_ramp_sum: f64 = ((aux_n_passes * (aux_n_passes + 1)) / 2).max(1) as f64;

        // Coda backward (zero-recompute when cached in saved_pool, else recompute via reused `scratch`)
        for ci in (0..self.coda.len()).rev() {
            let x_in = &coda_inputs[ci];
            if let Some(slot) = coda_slots[ci] {
                self.coda[ci].backward_bf16_with_saved(
                    env,
                    bank,
                    &self.cfg,
                    x_in,
                    &dh,
                    &mut dh_next,
                    &saved_pool[slot],
                    &mut scratch.tmp,
                    None,
                    None,
                    None,
                    b,
                    t,
                    1.0,
                )?;
            } else {
                self.coda[ci].forward_bf16(
                    env,
                    bank,
                    &self.cfg,
                    x_in,
                    &mut h_next,
                    &mut scratch,
                    None,
                    None,
                    b,
                    t,
                    1.0,
                    0,
                )?;
                self.coda[ci].backward_bf16(
                    env,
                    bank,
                    &self.cfg,
                    x_in,
                    &dh,
                    &mut dh_next,
                    &mut scratch,
                    None,
                    None,
                    None,
                    b,
                    t,
                    1.0,
                )?;
            }
            std::mem::swap(&mut dh, &mut dh_next);
        }
        drop(coda_inputs);

        // Loop truncated BPTT backward (reuses `scratch`, optional pass-level recompute)
        let mut dma_next = env.alloc_bf16(n * d)?;
        let mut dmb_next = env.alloc_bf16(n * d)?;
        let mut dma_in = env.alloc_bf16(n * d)?;
        let mut dmb_in = env.alloc_bf16(n * d)?;
        let mut dma_prelude_accum = env.alloc_bf16(n * d)?;
        let mut dh_prelude_accum = env.alloc_bf16(n * d)?;
        let mut loop_tmp_nd = env.alloc_bf16_uninit(n * d)?;
        let mut wg_dx0 = if self.write_gate.is_some() {
            Some(env.alloc_bf16_uninit(n * d)?)
        } else {
            None
        };
        let mut wg_dh1 = if self.write_gate.is_some() {
            Some(env.alloc_bf16_uninit(n * d)?)
        } else {
            None
        };
        let mut wg_dz = if self.write_gate.is_some() {
            Some(env.alloc_bf16_uninit(n)?)
        } else {
            None
        };
        let mut wg_dh_norm = if self.write_gate.is_some() {
            Some(env.alloc_bf16_uninit(n * d)?)
        } else {
            None
        };
        let mut wg_dh_from_norm = if self.write_gate.is_some() {
            Some(env.alloc_bf16_uninit(n * d)?)
        } else {
            None
        };

        // Reusable pass-level recompute buffers (only allocated when pass_level_ckpt == true)
        let mut recomp_layer_inputs: Vec<CudaSlice<bf16>> = if pass_level_ckpt {
            let mut v_buf = Vec::with_capacity(self.loop_layers.len());
            for _ in 0..self.loop_layers.len() {
                v_buf.push(env.alloc_bf16_uninit(n * d)?);
            }
            v_buf
        } else {
            Vec::new()
        };
        let mut recomp_hb2 = if pass_level_ckpt && self.cfg.loop_mode == LoopMode::MessageOnly {
            Some(env.alloc_bf16_uninit(n * d)?)
        } else {
            None
        };
        let mut recomp_hblock_out = if pass_level_ckpt {
            Some(env.alloc_bf16_uninit(n * d)?)
        } else {
            None
        };
        let mut dh_b2_from_msg = if self.cfg.loop_mode == LoopMode::MessageOnly {
            Some(env.alloc_bf16_uninit(n * d)?)
        } else {
            None
        };
        let mut msg_tmp_nd = if self.cfg.loop_mode != LoopMode::ChainOnly {
            Some(env.alloc_bf16_uninit(n * d)?)
        } else {
            None
        };
        let mut msg_dh_b = if self.cfg.loop_mode != LoopMode::ChainOnly {
            Some(env.alloc_bf16_uninit(n * d)?)
        } else {
            None
        };

        for k in (bptt_start..k_passes).rev() {
            let h_prev_k = pass_h_prev[k].as_ref().unwrap();
            let msg_k: Option<(&CudaSlice<bf16>, &CudaSlice<bf16>)> =
                if k > 0 && self.cfg.loop_mode != LoopMode::ChainOnly {
                    let ma_ref = match self.cfg.loop_mode {
                        LoopMode::Both => ma_prelude_shared.as_ref().unwrap(),
                        LoopMode::MessageOnly => pass_ma_in[k].as_ref().unwrap(),
                        LoopMode::ChainOnly => unreachable!(),
                    };
                    let mb_ref = pass_mb_in[k].as_ref().unwrap();
                    Some((ma_ref, mb_ref))
                } else {
                    None
                };

            // If pass_level_checkpoint is active, recompute layer inputs + h_b2 + h_block_out for active pass k
            // (and populate reused `saved_pool[0..n_loop]` so Step C does ZERO second recompute!)
            if pass_level_ckpt {
                match self.cfg.loop_mode {
                    LoopMode::MessageOnly => env.stream.memcpy_dtod(&h_prelude, &mut cur)?,
                    LoopMode::ChainOnly | LoopMode::Both => {
                        env.stream.memcpy_dtod(h_prev_k, &mut cur)?
                    }
                }
                for (li, layer) in self.loop_layers.iter().enumerate() {
                    env.stream.memcpy_dtod(&cur, &mut recomp_layer_inputs[li])?;
                    if use_pass_recomp_pool {
                        layer.forward_bf16_with_saved(
                            env,
                            bank,
                            &self.cfg,
                            &cur,
                            &mut cur_next,
                            &mut saved_pool[li],
                            &mut scratch.tmp,
                            msg_k,
                            Some(k),
                            b,
                            t,
                            loop_res_scale,
                            0,
                        )?;
                    } else {
                        layer.forward_bf16(
                            env,
                            bank,
                            &self.cfg,
                            &cur,
                            &mut cur_next,
                            &mut scratch,
                            msg_k,
                            Some(k),
                            b,
                            t,
                            loop_res_scale,
                            0,
                        )?;
                    }
                    std::mem::swap(&mut cur, &mut cur_next);
                    if li == b2_idx
                        && let Some(ref mut hb2_buf) = recomp_hb2
                    {
                        env.stream.memcpy_dtod(&cur, hb2_buf)?;
                    }
                }
                env.stream
                    .memcpy_dtod(&cur, recomp_hblock_out.as_mut().unwrap())?;
            }

            let layer_inputs_k: &[CudaSlice<bf16>] = if pass_level_ckpt {
                &recomp_layer_inputs
            } else {
                pass_layer_inputs[k].as_ref().unwrap().as_slice()
            };
            let h_b2_k: Option<&CudaSlice<bf16>> = if pass_level_ckpt {
                recomp_hb2.as_ref()
            } else {
                pass_hb2[k].as_ref()
            };
            let h_block_out_k: &CudaSlice<bf16> = if pass_level_ckpt {
                recomp_hblock_out.as_ref().unwrap()
            } else {
                pass_hblock_out[k].as_ref().unwrap()
            };

            // Deep Loop Supervision (Ouro / LoopLM, arXiv:2510.25741): supervise intermediate
            // post-write-gate hidden state `h_k_out = pass_h_prev[k + 1]` via `final_norm -> embed^T`
            // and add `dh_aux_k` straight into `dh` before Step A write-gate backward.
            if let Some((ref targets_d, ref weights_d_opt, aux_denom, aux_lw)) = deep_sup_ctx
                && k + 1 < k_passes
                && let Some(ref h_k_out) = pass_h_prev[k + 1]
            {
                let rank = (k - bptt_start + 1) as f64;
                let w_k = (deep_sup_weight as f64) * (rank / aux_ramp_sum);
                let aux_gscale = ((aux_lw as f64) * w_k / aux_denom) as f32;
                let mut aux_y = env.alloc_bf16_uninit(n * d)?;
                let mut aux_dy = env.alloc_bf16_uninit(n * d)?;
                let mut aux_inv_r = env.alloc_uninit_f32(n)?;
                bank.rmsnorm_fwd_bf16(
                    env,
                    h_k_out,
                    &self.final_norm.data,
                    &mut aux_y,
                    &mut aux_inv_r,
                    n,
                    d,
                    self.cfg.rms_eps,
                )?;
                let mut aux_logits = env.alloc_bf16_uninit(chunk * v)?;
                let mut aux_dlogits = env.alloc_bf16_uninit(chunk * v)?;
                let mut aux_losses_d = env.alloc_f32(n)?;
                let mut a_start = 0usize;
                while a_start < n {
                    let c_len = (n - a_start).min(chunk);
                    let y_v = aux_y.slice(a_start * d..(a_start + c_len) * d);
                    let mut l_v = aux_logits.slice_mut(0..c_len * v);
                    env.gemm_bf16(
                        false,
                        true,
                        c_len,
                        v,
                        d,
                        1.0,
                        &y_v,
                        self.embed.bf16_ref()?,
                        0.0,
                        &mut l_v,
                    )?;
                    let l_ro = aux_logits.slice(0..c_len * v);
                    let t_v = targets_d.slice(a_start..a_start + c_len);
                    let mut lo_v = aux_losses_d.slice_mut(a_start..a_start + c_len);
                    let mut dl_v = aux_dlogits.slice_mut(0..c_len * v);
                    if let Some(wd) = weights_d_opt {
                        let w_v = wd.slice(a_start..a_start + c_len);
                        launch_ce_chunk_weighted_bf16(
                            env,
                            &l_ro,
                            &t_v,
                            &w_v,
                            &mut lo_v,
                            &mut dl_v,
                            c_len,
                            v,
                            aux_gscale,
                        )?;
                    } else {
                        bank.ce_chunk_fwd_bwd_bf16(
                            env,
                            &l_ro,
                            &t_v,
                            &mut lo_v,
                            None,
                            &mut dl_v,
                            c_len,
                            v,
                            aux_gscale,
                        )?;
                    }
                    let dl_ro = aux_dlogits.slice(0..c_len * v);
                    if embed_trainable {
                        env.gemm_bf16_to_f32(
                            true,
                            false,
                            v,
                            d,
                            c_len,
                            1.0,
                            &dl_ro,
                            &y_v,
                            1.0,
                            self.embed.grad.as_mut().unwrap(),
                        )?;
                    }
                    let mut dy_v = aux_dy.slice_mut(a_start * d..(a_start + c_len) * d);
                    env.gemm_bf16(
                        false,
                        false,
                        c_len,
                        d,
                        v,
                        1.0,
                        &dl_ro,
                        self.embed.bf16_ref()?,
                        0.0,
                        &mut dy_v,
                    )?;
                    a_start += c_len;
                }
                let mut aux_dh = env.alloc_bf16_uninit(n * d)?;
                {
                    let dw = self
                        .final_norm
                        .grad
                        .as_mut()
                        .unwrap_or(&mut scratch.tmp.dummy_dw_d);
                    bank.rmsnorm_bwd_bf16(
                        env,
                        &aux_dy,
                        h_k_out,
                        &self.final_norm.data,
                        &aux_inv_r,
                        &mut aux_dh,
                        dw,
                        n,
                        d,
                    )?;
                }
                bank.add_bf16(env, &dh, &aux_dh, &mut dh_next, n * d)?;
                std::mem::swap(&mut dh, &mut dh_next);
                let host_al = env.stream.clone_dtoh(&aux_losses_d)?;
                let al_total: f64 = host_al.iter().map(|&x| x as f64).sum();
                aux_loss_sum += al_total / aux_denom;
                aux_loss_cnt += 1;
            }

            // Step A: Write gate backward (if enabled) -> dh_block in `cur`
            let has_dx0 = if let Some(wg) = &mut self.write_gate {
                let h_norm = wg_h_norm.as_mut().unwrap();
                let z = wg_z.as_mut().unwrap();
                let dx0 = wg_dx0.as_mut().unwrap();
                let dh1 = wg_dh1.as_mut().unwrap();
                let dz = wg_dz.as_mut().unwrap();
                let dh_norm = wg_dh_norm.as_mut().unwrap();
                let dh_from_norm = wg_dh_from_norm.as_mut().unwrap();

                bank.rmsnorm_fwd_bf16(
                    env,
                    h_block_out_k,
                    &wg.norm_w.data,
                    h_norm,
                    &mut inv_tmp,
                    n,
                    d,
                    self.cfg.rms_eps,
                )?;
                env.gemm_bf16(
                    false,
                    false,
                    n,
                    1,
                    d,
                    1.0,
                    h_norm,
                    wg.proj_w.bf16_ref()?,
                    0.0,
                    z,
                )?;
                bank.add_scalar_bias_bf16(env, z, &wg.proj_b.data, n)?;

                bank.write_gate_bwd_bf16(
                    env,
                    &dh,
                    h_prev_k,
                    h_block_out_k,
                    z,
                    dx0,
                    dh1,
                    dz,
                    n,
                    d,
                    1,
                )?;
                if wg.proj_b.is_trainable()
                    && let Some(ref mut db) = wg.proj_b.grad
                {
                    bank.sum_add_scalar_bf16(env, dz, db, n)?;
                }
                if wg.proj_w.is_trainable()
                    && let Some(ref mut dw) = wg.proj_w.grad
                {
                    env.gemm_bf16_to_f32(true, false, d, 1, n, 1.0, h_norm, dz, 1.0, dw)?;
                }
                env.gemm_bf16(
                    false,
                    true,
                    n,
                    d,
                    1,
                    1.0,
                    dz,
                    wg.proj_w.bf16_ref()?,
                    0.0,
                    dh_norm,
                )?;
                let dw_nw = wg
                    .norm_w
                    .grad
                    .as_mut()
                    .unwrap_or(&mut scratch.tmp.dummy_dw_d);
                bank.rmsnorm_bwd_bf16(
                    env,
                    dh_norm,
                    h_block_out_k,
                    &wg.norm_w.data,
                    &inv_tmp,
                    dh_from_norm,
                    dw_nw,
                    n,
                    d,
                )?;
                bank.add_bf16(env, dh1, dh_from_norm, &mut cur, n * d)?;
                true
            } else {
                env.stream.memcpy_dtod(&dh, &mut cur)?;
                false
            };

            // Step B: Message norm backward
            let mut have_dh_b2 = false;
            if k + 1 < k_passes && self.cfg.loop_mode != LoopMode::ChainOnly {
                if let (Some(na), Some(nb)) = (self.msg_norm_a.as_mut(), self.msg_norm_b.as_mut()) {
                    let mtmp = msg_tmp_nd.as_mut().unwrap();
                    let mdhb = msg_dh_b.as_mut().unwrap();
                    if self.cfg.loop_mode == LoopMode::MessageOnly {
                        let hb2_ref = h_b2_k.unwrap();
                        bank.rmsnorm_fwd_bf16(
                            env,
                            hb2_ref,
                            &na.data,
                            mtmp,
                            &mut inv_tmp,
                            n,
                            d,
                            self.cfg.rms_eps,
                        )?;
                        let dw_a = na.grad.as_mut().unwrap_or(&mut scratch.tmp.dummy_dw_d);
                        bank.rmsnorm_bwd_bf16(
                            env,
                            &dma_next,
                            hb2_ref,
                            &na.data,
                            &inv_tmp,
                            dh_b2_from_msg.as_mut().unwrap(),
                            dw_a,
                            n,
                            d,
                        )?;
                        have_dh_b2 = true;
                    }

                    bank.rmsnorm_fwd_bf16(
                        env,
                        h_block_out_k,
                        &nb.data,
                        mtmp,
                        &mut inv_tmp,
                        n,
                        d,
                        self.cfg.rms_eps,
                    )?;
                    let dw_b = nb.grad.as_mut().unwrap_or(&mut scratch.tmp.dummy_dw_d);
                    bank.rmsnorm_bwd_bf16(
                        env,
                        &dmb_next,
                        h_block_out_k,
                        &nb.data,
                        &inv_tmp,
                        mdhb,
                        dw_b,
                        n,
                        d,
                    )?;
                    bank.add_bf16(env, &cur, mdhb, &mut loop_tmp_nd, n * d)?;
                    std::mem::swap(&mut cur, &mut loop_tmp_nd);
                }
            }

            // Step C: Block layers backward (`cur` carries `dh_block`, ping-ponging with `cur_next`)
            env.stream.memset_zeros(&mut dma_in)?;
            env.stream.memset_zeros(&mut dmb_in)?;
            for li in (0..self.loop_layers.len()).rev() {
                if li == b2_idx && have_dh_b2 {
                    bank.add_bf16(
                        env,
                        &cur,
                        dh_b2_from_msg.as_ref().unwrap(),
                        &mut loop_tmp_nd,
                        n * d,
                    )?;
                    std::mem::swap(&mut cur, &mut loop_tmp_nd);
                }
                let dmsg_opt = if msg_k.is_some() {
                    Some((&mut dma_in, &mut dmb_in))
                } else {
                    None
                };
                if use_pass_recomp_pool {
                    self.loop_layers[li].backward_bf16_with_saved(
                        env,
                        bank,
                        &self.cfg,
                        &layer_inputs_k[li],
                        &cur,
                        &mut cur_next,
                        &saved_pool[li],
                        &mut scratch.tmp,
                        msg_k,
                        dmsg_opt,
                        Some(k),
                        b,
                        t,
                        loop_res_scale,
                    )?;
                } else if let Some(slot) = loop_slots[k][li] {
                    self.loop_layers[li].backward_bf16_with_saved(
                        env,
                        bank,
                        &self.cfg,
                        &layer_inputs_k[li],
                        &cur,
                        &mut cur_next,
                        &saved_pool[slot],
                        &mut scratch.tmp,
                        msg_k,
                        dmsg_opt,
                        Some(k),
                        b,
                        t,
                        loop_res_scale,
                    )?;
                } else {
                    self.loop_layers[li].forward_bf16(
                        env,
                        bank,
                        &self.cfg,
                        &layer_inputs_k[li],
                        &mut h_next,
                        &mut scratch,
                        msg_k,
                        Some(k),
                        b,
                        t,
                        loop_res_scale,
                        0,
                    )?;
                    self.loop_layers[li].backward_bf16(
                        env,
                        bank,
                        &self.cfg,
                        &layer_inputs_k[li],
                        &cur,
                        &mut cur_next,
                        &mut scratch,
                        msg_k,
                        dmsg_opt,
                        Some(k),
                        b,
                        t,
                        loop_res_scale,
                    )?;
                }
                std::mem::swap(&mut cur, &mut cur_next);
            }

            // Step D: Route gradients through message / write-gate residual
            match self.cfg.loop_mode {
                LoopMode::MessageOnly => {
                    bank.add_bf16(env, &dh_prelude_accum, &cur, &mut loop_tmp_nd, n * d)?;
                    std::mem::swap(&mut dh_prelude_accum, &mut loop_tmp_nd);
                    env.stream.memset_zeros(&mut dh)?;
                }
                LoopMode::ChainOnly | LoopMode::Both => {
                    if self.cfg.loop_mode == LoopMode::Both && k > 0 {
                        bank.add_bf16(env, &dma_prelude_accum, &dma_in, &mut loop_tmp_nd, n * d)?;
                        std::mem::swap(&mut dma_prelude_accum, &mut loop_tmp_nd);
                    }
                    if has_dx0 {
                        bank.add_bf16(env, &cur, wg_dx0.as_ref().unwrap(), &mut dh, n * d)?;
                    } else {
                        std::mem::swap(&mut dh, &mut cur);
                    }
                }
            }
            std::mem::swap(&mut dma_next, &mut dma_in);
            std::mem::swap(&mut dmb_next, &mut dmb_in);
        }

        // Prelude + (optional) CSR embedding backward
        if need_prelude_bwd {
            let mut dh_pre = match self.cfg.loop_mode {
                LoopMode::MessageOnly => dh_prelude_accum,
                LoopMode::ChainOnly => dh,
                LoopMode::Both => {
                    let mut dh_from_ma = env.alloc_bf16(n * d)?;
                    if k_passes > 1
                        && let Some(na) = self.msg_norm_a.as_mut()
                    {
                        let dw_a = na.grad.as_mut().unwrap_or(&mut scratch.tmp.dummy_dw_d);
                        bank.rmsnorm_bwd_bf16(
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
                        bank.add_bf16(env, &dh, &dh_from_ma, &mut loop_tmp_nd, n * d)?;
                        loop_tmp_nd
                    } else {
                        dh_from_ma
                    }
                }
            };
            for li in (0..self.prelude.len()).rev() {
                let x_in = &prelude_inputs[li];
                if let Some(slot) = prelude_slots[li] {
                    self.prelude[li].backward_bf16_with_saved(
                        env,
                        bank,
                        &self.cfg,
                        x_in,
                        &dh_pre,
                        &mut dh_next,
                        &saved_pool[slot],
                        &mut scratch.tmp,
                        None,
                        None,
                        None,
                        b,
                        t,
                        1.0,
                    )?;
                } else {
                    self.prelude[li].forward_bf16(
                        env,
                        bank,
                        &self.cfg,
                        x_in,
                        &mut h_next,
                        &mut scratch,
                        None,
                        None,
                        b,
                        t,
                        1.0,
                        0,
                    )?;
                    self.prelude[li].backward_bf16(
                        env,
                        bank,
                        &self.cfg,
                        x_in,
                        &dh_pre,
                        &mut dh_next,
                        &mut scratch,
                        None,
                        None,
                        None,
                        b,
                        t,
                        1.0,
                    )?;
                }
                std::mem::swap(&mut dh_pre, &mut dh_next);
            }
            if let Some(d_eng) = d_engram_out.as_deref_mut() {
                env.stream.memcpy_dtod(&dh_pre, d_eng)?;
            }
            if self.embed.is_trainable()
                && let Some(ref mut dembed) = self.embed.grad
            {
                let csr = EmbeddingCsr::build(env, tokens, v)?;
                bank.embedding_bwd_bf16_to_f32(env, &dh_pre, &csr, dembed, d)?;
            }
        }

        // Keep reusable BF16 scratch + saved-activation pool alive on `self` across steps (zero churn!)
        self.bf16_scratch = Some(scratch);
        self.bf16_saved_pool = saved_pool;

        // Read deferred loss/KL/PG scalars at end-of-step (zero mid-step GPU pipeline stall!)
        let (mean_loss, valid_tokens, grpo_stats) = match deferred_metrics {
            DeferredHeadMetrics::Ce {
                all_losses_d,
                denom,
                valid_tokens,
            } => {
                let host_losses = env.stream.clone_dtoh(&all_losses_d)?;
                let total_loss: f64 = host_losses.iter().map(|&x| x as f64).sum();
                let mean = if denom > 0.0 { total_loss / denom } else { 0.0 };
                (mean, valid_tokens, GrpoStepStats::default())
            }
            DeferredHeadMetrics::Grpo {
                all_kl_d,
                all_pg_d,
                active_tokens,
            } => {
                let host_kl = env.stream.clone_dtoh(&all_kl_d)?;
                let host_pg = env.stream.clone_dtoh(&all_pg_d)?;
                let sum_kl: f64 = host_kl.iter().map(|&x| x as f64).sum();
                let sum_pg: f64 = host_pg.iter().map(|&x| x as f64).sum();
                let denom = (active_tokens.max(1)) as f64;
                let stats = GrpoStepStats {
                    mean_kl: if active_tokens > 0 {
                        sum_kl / denom
                    } else {
                        0.0
                    },
                    policy_loss: if active_tokens > 0 {
                        sum_pg / denom
                    } else {
                        0.0
                    },
                    active_tokens,
                };
                (stats.policy_loss, active_tokens, stats)
            }
        };

        let metrics = ForwardMetrics {
            loss: mean_loss,
            valid_tokens,
            k_passes,
            bptt_passes: k_passes - bptt_start,
            pass2_plus_prefix_attn: if prefix_attn_cnt > 0 {
                prefix_attn_sum / prefix_attn_cnt as f32
            } else {
                0.0
            },
        };
        let aux_loss_mean = if aux_loss_cnt > 0 {
            aux_loss_sum / aux_loss_cnt as f64
        } else {
            0.0
        };
        Ok((metrics, grpo_stats, aux_loss_mean))
    }

    /// Full BF16 mixed-precision forward + backward LM training step with FlashAttention-2,
    /// reusable `Bf16LayerScratch`, optional `pass_level_checkpoint`, PEFT frozen-base dW skip,
    /// and optional per-token loss weights/masks `token_weights` (e.g. for masking prompts / `<result>` RAG snippets).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_backward_lm_bf16(
        &mut self,
        env: &CudaEnv,
        bank: &KernelBank,
        tokens: &[i32],
        targets: &[i32],
        token_weights: Option<&[f32]>,
        b: usize,
        t: usize,
        k_passes: usize,
        k_bptt: usize,
        loss_weight: f32,
        prefix_len_audit: usize,
    ) -> Result<ForwardMetrics> {
        let (metrics, _, _) = self.forward_backward_bf16_core(
            env,
            bank,
            tokens,
            Bf16HeadObjective::StandardCe {
                targets,
                token_weights,
                loss_weight,
            },
            b,
            t,
            k_passes,
            k_bptt,
            prefix_len_audit,
            0.0,
            None,
            None,
        )?;
        Ok(metrics)
    }

    /// Phase III v3 BF16 LM training step adding Ouro-style **Deep Loop Supervision** across
    /// intermediate BPTT loop passes (`deep_sup_weight`, `arXiv:2510.25741`) and optional host-RAM
    /// **Engram** conditional-memory residual injection + exact gradient output (`arXiv:2601.07372`).
    /// Returns `(final_pass_metrics, mean_intermediate_aux_loss)`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_backward_lm_bf16_v3(
        &mut self,
        env: &CudaEnv,
        bank: &KernelBank,
        tokens: &[i32],
        targets: &[i32],
        token_weights: Option<&[f32]>,
        b: usize,
        t: usize,
        k_passes: usize,
        k_bptt: usize,
        loss_weight: f32,
        deep_sup_weight: f32,
        engram_residual: Option<&CudaSlice<bf16>>,
        d_engram_out: Option<&mut CudaSlice<bf16>>,
    ) -> Result<(ForwardMetrics, f64)> {
        let (metrics, _, aux_loss) = self.forward_backward_bf16_core(
            env,
            bank,
            tokens,
            Bf16HeadObjective::StandardCe {
                targets,
                token_weights,
                loss_weight,
            },
            b,
            t,
            k_passes,
            k_bptt,
            0,
            deep_sup_weight,
            engram_residual,
            d_engram_out,
        )?;
        Ok((metrics, aux_loss))
    }

    /// Extract `(mean_pooled_hidden: Vec<Vec<f32>>, last_token_hidden: Vec<Vec<f32>>)` of dim `D`
    /// in BF16 forward pass for neural self-mirror, probes, and local RAG dense embeddings.
    pub fn extract_hidden_states_bf16(
        &self,
        env: &CudaEnv,
        kb: &KernelBank,
        input_ids: &[i32],
        b: usize,
        t: usize,
        k_passes: usize,
    ) -> Result<(Vec<Vec<f32>>, Vec<Vec<f32>>)> {
        let d = self.cfg.d_model;
        if t == 0 || b == 0 {
            return Ok((Vec::new(), Vec::new()));
        }
        let (y_final, _) = self.forward_hidden_bf16(env, kb, input_ids, b, t, k_passes, 0)?;
        let host_bf16 = env.stream.clone_dtoh(&y_final)?;
        let mut mean_pooled = Vec::with_capacity(b);
        let mut last_token = Vec::with_capacity(b);
        let inv_t = 1.0f64 / (t as f64);
        for bi in 0..b {
            let mut sum = vec![0.0f64; d];
            for ti in 0..t {
                let off = (bi * t + ti) * d;
                for di in 0..d {
                    sum[di] += host_bf16[off + di].to_f32() as f64;
                }
            }
            mean_pooled.push(sum.into_iter().map(|s| (s * inv_t) as f32).collect());
            let last_off = (bi * t + (t - 1)) * d;
            let last_vec: Vec<f32> = host_bf16[last_off..last_off + d]
                .iter()
                .map(|v| v.to_f32())
                .collect();
            last_token.push(last_vec);
        }
        Ok((mean_pooled, last_token))
    }
}
