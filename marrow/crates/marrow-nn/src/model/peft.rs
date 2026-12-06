//! PEFT: freezing the base, adapter parameter views, trainable snapshots and LoRA merging.

use super::*;

/// Compact host snapshot of ONLY trainable parameter weights & optimizer states
/// for instant `DuskEngine` KS-1 rollback or RSI candidate revert.
#[derive(Clone)]
pub struct TrainableSnapshot {
    pub step: usize,
    pub tensors: Vec<(String, Vec<f32>, Option<Vec<f32>>, Option<Vec<f32>>)>,
}

impl TrainableSnapshot {
    pub fn total_numel(&self) -> usize {
        self.tensors.iter().map(|(_, d, _, _)| d.len()).sum()
    }
}

impl LoopedTransformer {
    /// Returns ONLY the PEFT adapter parameters: `pass_loras`, `task_lora`, `read_gates`,
    /// `write_gate`, `msg_norm_a/b`, and all layer + final RMSNorm weights.
    pub fn adapter_params(&self) -> Vec<&Param> {
        let mut out = Vec::new();
        for l in &self.prelude {
            l.adapter_params(&mut out);
        }
        for l in &self.loop_layers {
            l.adapter_params(&mut out);
        }
        if let Some(wg) = &self.write_gate {
            out.push(&wg.norm_w);
            out.push(&wg.proj_w);
            out.push(&wg.proj_b);
        }
        if let Some(m) = &self.msg_norm_a {
            out.push(m);
        }
        if let Some(m) = &self.msg_norm_b {
            out.push(m);
        }
        for l in &self.coda {
            l.adapter_params(&mut out);
        }
        out.push(&self.final_norm);
        out
    }

    pub fn adapter_params_mut(&mut self) -> Vec<&mut Param> {
        let mut out = Vec::new();
        for l in &mut self.prelude {
            l.adapter_params_mut(&mut out);
        }
        for l in &mut self.loop_layers {
            l.adapter_params_mut(&mut out);
        }
        if let Some(wg) = &mut self.write_gate {
            out.push(&mut wg.norm_w);
            out.push(&mut wg.proj_w);
            out.push(&mut wg.proj_b);
        }
        if let Some(m) = &mut self.msg_norm_a {
            out.push(m);
        }
        if let Some(m) = &mut self.msg_norm_b {
            out.push(m);
        }
        for l in &mut self.coda {
            l.adapter_params_mut(&mut out);
        }
        out.push(&mut self.final_norm);
        out
    }

    pub fn trainable_param_count(&self) -> usize {
        self.all_params()
            .iter()
            .filter(|p| p.is_trainable())
            .map(|p| p.numel())
            .sum()
    }

    /// Freeze `embed` and all base projection weights `w_q/k/v/o/gate/up/down` (and `world_proj` if present),
    /// immediately dropping their `grad/m/v` buffers (freeing 12 B/param VRAM), while keeping
    /// `pass_loras`, `task_lora`, `read_gates`, `write_gate`, `msg_norm_a/b`, and all norms trainable.
    pub fn freeze_base(&mut self, env: &CudaEnv) -> Result<()> {
        self.embed.set_trainable(env, false)?;
        for l in &mut self.prelude {
            l.freeze_base(env)?;
        }
        for l in &mut self.loop_layers {
            l.freeze_base(env)?;
        }
        for l in &mut self.coda {
            l.freeze_base(env)?;
        }
        if let Some(wg) = &mut self.write_gate {
            wg.norm_w.set_trainable(env, true)?;
            wg.proj_w.set_trainable(env, true)?;
            wg.proj_b.set_trainable(env, true)?;
        }
        if let Some(m) = &mut self.msg_norm_a {
            m.set_trainable(env, true)?;
        }
        if let Some(m) = &mut self.msg_norm_b {
            m.set_trainable(env, true)?;
        }
        self.final_norm.set_trainable(env, true)?;
        if let Some(wp) = &mut self.world_proj {
            wp.set_trainable(env, false)?;
        }
        Ok(())
    }

    /// Unfreeze all model parameters, allocating zeroed `grad/m/v` for any previously frozen tensors.
    pub fn unfreeze_all(&mut self, env: &CudaEnv) -> Result<()> {
        for p in self.all_params_mut() {
            p.set_trainable(env, true)?;
        }
        Ok(())
    }

    /// Capture a compact host snapshot of ONLY trainable parameters (`data`, `m`, `v`) for fast rollback.
    pub fn snapshot_trainable(&self, env: &CudaEnv) -> Result<TrainableSnapshot> {
        env.sync()?;
        let mut tensors = Vec::new();
        for p in self.all_params() {
            if !p.is_trainable() {
                continue;
            }
            let data = env.stream.clone_dtoh(&p.data)?;
            let m = match &p.m {
                Some(buf) => Some(env.stream.clone_dtoh(buf)?),
                None => None,
            };
            let v = match &p.v {
                Some(buf) => Some(env.stream.clone_dtoh(buf)?),
                None => None,
            };
            tensors.push((p.name.clone(), data, m, v));
        }
        Ok(TrainableSnapshot {
            step: self.step,
            tensors,
        })
    }

    /// Restore trainable parameters from a [`TrainableSnapshot`], syncing BF16 shadow weights on GPU.
    pub fn restore_trainable(
        &mut self,
        env: &CudaEnv,
        kb: &KernelBank,
        snap: &TrainableSnapshot,
    ) -> Result<()> {
        let map: std::collections::HashMap<&str, (&[f32], Option<&[f32]>, Option<&[f32]>)> = snap
            .tensors
            .iter()
            .map(|(n, d, m, v)| (n.as_str(), (d.as_slice(), m.as_deref(), v.as_deref())))
            .collect();
        let use_bf16 = self.cfg.use_bf16;
        for p in self.all_params_mut() {
            if let Some(&(data_h, m_h, v_h)) = map.get(p.name.as_str()) {
                env.stream.memcpy_htod(data_h, &mut p.data)?;
                if use_bf16 && p.data_bf16.is_some() {
                    p.sync_bf16(env, kb)?;
                }
                if let (Some(mh), Some(m_dev)) = (m_h, p.m.as_mut()) {
                    env.stream.memcpy_htod(mh, m_dev)?;
                }
                if let (Some(vh), Some(v_dev)) = (v_h, p.v.as_mut()) {
                    env.stream.memcpy_htod(vh, v_dev)?;
                }
            }
        }
        self.step = snap.step;
        env.sync()?;
        Ok(())
    }

    /// Fold `alpha_scale * task_lora_scale * (A @ B)` cleanly into base weights (`W += ...`)
    /// across all prelude, loop, and coda layers, sync BF16 shadows, and reset task LoRA `B` to zero.
    pub fn merge_task_lora_into_base(
        &mut self,
        env: &CudaEnv,
        kb: &KernelBank,
        alpha_scale: f32,
    ) -> Result<()> {
        if self.cfg.task_lora_rank == 0 {
            return Ok(());
        }
        let r = self.cfg.task_lora_rank;
        let eff_scale = alpha_scale * self.cfg.task_lora_scale();
        let use_bf16 = self.cfg.use_bf16;

        let merge_pair = |w: &mut Param, pair: &mut LoraPair| -> Result<()> {
            let d_in = w.shape[0];
            let d_out = w.shape[1];
            env.gemm_f32_strict(
                false,
                false,
                d_in,
                d_out,
                r,
                eff_scale,
                &pair.a.data,
                &pair.b.data,
                1.0,
                &mut w.data,
            )?;
            if use_bf16 || w.data_bf16.is_some() {
                w.sync_bf16(env, kb)?;
            }
            env.stream.memset_zeros(&mut pair.b.data)?;
            if let Some(ref mut bf) = pair.b.data_bf16 {
                env.stream.memset_zeros(bf)?;
            }
            pair.a.reset_optimizer_state(env)?;
            pair.b.reset_optimizer_state(env)?;
            Ok(())
        };

        for layer in self
            .prelude
            .iter_mut()
            .chain(self.loop_layers.iter_mut())
            .chain(self.coda.iter_mut())
        {
            if let Some(ref mut tl) = layer.task_lora {
                merge_pair(&mut layer.w_q, &mut tl.q)?;
                merge_pair(&mut layer.w_k, &mut tl.k)?;
                merge_pair(&mut layer.w_v, &mut tl.v)?;
                merge_pair(&mut layer.w_o, &mut tl.o)?;
                merge_pair(&mut layer.w_gate, &mut tl.gate)?;
                merge_pair(&mut layer.w_up, &mut tl.up)?;
                merge_pair(&mut layer.w_down, &mut tl.down)?;
            }
        }
        Ok(())
    }
}
