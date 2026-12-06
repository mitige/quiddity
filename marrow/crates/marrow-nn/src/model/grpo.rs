//! GRPO / RLOO training step and per-token log-probabilities in BF16.

use super::*;

impl LoopedTransformer {
    /// Forward-only GPU per-token `log p(target_t | context)` computation in BF16 without building backward graphs.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_logprobs_bf16(
        &self,
        env: &CudaEnv,
        kb: &KernelBank,
        input_ids: &[i32],
        targets: &[i32],
        b: usize,
        t: usize,
        k_passes: usize,
    ) -> Result<Vec<f32>> {
        self.forward_logprobs_bf16_with_engram(env, kb, input_ids, targets, None, b, t, k_passes)
    }

    /// Forward-only GPU per-token `log p(target_t | context)` in BF16 with optional `Engram` residual.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_logprobs_bf16_with_engram(
        &self,
        env: &CudaEnv,
        kb: &KernelBank,
        input_ids: &[i32],
        targets: &[i32],
        engram_residual: Option<&CudaSlice<bf16>>,
        b: usize,
        t: usize,
        k_passes: usize,
    ) -> Result<Vec<f32>> {
        let n = b * t;
        let d = self.cfg.d_model;
        let v = self.cfg.vocab_size;
        if input_ids.len() != n || targets.len() != n {
            return Err(anyhow!(
                "forward_logprobs_bf16 length mismatch: n={n}, input_ids={}, targets={}",
                input_ids.len(),
                targets.len()
            ));
        }
        let (y_final, _) = self.forward_hidden_bf16_with_engram(
            env,
            kb,
            input_ids,
            engram_residual,
            b,
            t,
            k_passes,
            0,
        )?;
        let targets_d = env.stream.clone_htod(targets)?;
        let mut all_lp_d = env.alloc_f32(n)?;
        let chunk = self.cfg.ce_chunk_size.min(n).max(1);
        let mut logits_buf = env.alloc_bf16_uninit(chunk * v)?;
        let mut dlogits_buf = env.alloc_bf16_uninit(chunk * v)?;
        let mut losses_buf = env.alloc_f32(chunk)?;
        let mut lp_chunk = env.alloc_f32(chunk)?;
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
            let mut lo_view = losses_buf.slice_mut(0..c_len);
            let mut dl_view = dlogits_buf.slice_mut(0..c_len * v);
            kb.ce_chunk_fwd_bwd_bf16(
                env,
                &l_ro,
                &t_view,
                &mut lo_view,
                Some(&mut lp_chunk),
                &mut dl_view,
                c_len,
                v,
                0.0,
            )?;
            let mut dst_lp = all_lp_d.slice_mut(start..start + c_len);
            env.stream
                .memcpy_dtod(&lp_chunk.slice(0..c_len), &mut dst_lp)?;
            start += c_len;
        }
        Ok(env.stream.clone_dtoh(&all_lp_d)?)
    }

    /// Real GPU GRPO / RLOO + Shulman `k3` KL-anchor training step in BF16.
    /// Accumulates analytical policy + KL gradients into trainable `Param.grad` buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_backward_grpo_bf16(
        &mut self,
        env: &CudaEnv,
        kb: &KernelBank,
        input_ids: &[i32],
        targets: &[i32],
        token_mask: &[f32],
        seq_advantages: &[f32],
        ref_logprobs: &[f32],
        beta_kl: f32,
        b: usize,
        t: usize,
        k_passes: usize,
        bptt_passes: usize,
    ) -> Result<GrpoStepStats> {
        let (_, stats, _) = self.forward_backward_bf16_core(
            env,
            kb,
            input_ids,
            Bf16HeadObjective::Grpo {
                targets,
                token_mask,
                seq_advantages,
                ref_logprobs,
                beta_kl,
            },
            b,
            t,
            k_passes,
            bptt_passes,
            0,
            0.0,
            None,
            None,
        )?;
        Ok(stats)
    }
}
