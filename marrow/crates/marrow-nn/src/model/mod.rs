//! The looped transformer (`haec`): parameters, construction, optimizer and checkpoint plumbing.
//! Layer math, BF16/FP32 passes, GRPO and PEFT live in the submodules.

use anyhow::{Result, anyhow};
use cudarc::driver::{CudaSlice, DevicePtr, DevicePtrMut};
use ed25519_dalek::{SigningKey, VerifyingKey};
use half::bf16;
use marrow_cuda::CudaEnv;
use marrow_kernels::{EmbeddingCsr, KernelBank};
use marrow_loop::LoopMode;
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;
use std::path::Path;

use crate::checkpoint::{CheckpointManifest, load_checkpoint, save_checkpoint};
use crate::config::ModelConfig;
use crate::grpo_kernels::{
    launch_ce_chunk_weighted_bf16, launch_grpo_chunk_bf16, launch_sum_sq_to_slot_f32,
};
use crate::param::Param;

mod forward_bf16;
mod forward_f32;
mod grpo;
mod layer_bf16;
mod layer_f32;
mod layers;
mod peft;

pub use layer_bf16::{Bf16LayerSaved, Bf16LayerScratch, Bf16LayerTmp};
use layers::{
    LayerCache, linear_bwd_bf16, linear_bwd_f32, lora_bwd_bf16_param, lora_bwd_f32_param,
};
pub use layers::{LayerLora, LoraPair, ReadGateParams, TransformerLayer};
pub use peft::TrainableSnapshot;

pub struct WriteGateParams {
    pub norm_w: Param, // [D]
    pub proj_w: Param, // [D, 1] -> per-token scalar beta logit
    pub proj_b: Param, // [1], init -1.5 (GLM-5.4 conservative write gate beta_0 ~ 0.18; proven stable at K=8..16)
}

impl WriteGateParams {
    fn new(env: &CudaEnv, rng: &mut Xoshiro256PlusPlus, d: usize, with_bf16: bool) -> Result<Self> {
        let std = (1.0 / (d as f64)).sqrt();
        Ok(Self {
            norm_w: Param::constant(env, "loop.write_gate.norm_w", vec![d], 1.0, false, 1.0)?,
            proj_w: Param::trunc_normal_opt(
                env,
                rng,
                "loop.write_gate.proj_w",
                vec![d, 1],
                std,
                true,
                1.0,
                with_bf16,
                true,
            )?,
            proj_b: Param::constant(env, "loop.write_gate.proj_b", vec![1], -1.5, false, 1.0)?,
        })
    }
}

#[derive(Debug, Clone)]
pub struct ForwardMetrics {
    pub loss: f64,
    pub valid_tokens: usize,
    pub k_passes: usize,
    pub bptt_passes: usize,
    pub pass2_plus_prefix_attn: f32,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct GrpoStepStats {
    pub mean_kl: f64,
    pub policy_loss: f64,
    pub active_tokens: usize,
}

/// Internal forward/backward objective selector for the unified BF16 looped engine.
enum Bf16HeadObjective<'a> {
    StandardCe {
        targets: &'a [i32],
        token_weights: Option<&'a [f32]>,
        loss_weight: f32,
    },
    Grpo {
        targets: &'a [i32],
        token_mask: &'a [f32],
        seq_advantages: &'a [f32],
        ref_logprobs: &'a [f32],
        beta_kl: f32,
    },
}

/// Complete Looped Transformer core (`haec`): Prelude -> Shared Block x K -> Coda -> Tied LM Head
/// with GLM-5.4 per-token write gate, Inkling 2 Mini read-gate blends, per-pass LoRA, persistent task LoRA,
/// Geiping sandwich RMSNorm + truncated BPTT + KL-exit ponder, BF16 Tensor-Core + FlashAttention-2, and PEFT.
pub struct LoopedTransformer {
    pub cfg: ModelConfig,
    pub embed: Param, // [V, D], tied with LM output head
    pub prelude: Vec<TransformerLayer>,
    pub loop_layers: Vec<TransformerLayer>,
    pub coda: Vec<TransformerLayer>,
    pub write_gate: Option<WriteGateParams>,
    pub msg_norm_a: Option<Param>, // [D]
    pub msg_norm_b: Option<Param>, // [D]
    pub final_norm: Param,         // [D]
    pub world_proj: Option<Param>, // [world_latent_dim, D] (allocated only when cfg.use_world_proj == true)
    pub step: usize,
    pub(crate) bf16_scratch: Option<Bf16LayerScratch>,
    pub(crate) bf16_saved_pool: Vec<Bf16LayerSaved>,
    pub(crate) grad_norm_slots: Option<CudaSlice<f32>>,
    pub(crate) grad_norm_partials: Option<CudaSlice<f32>>,
}

impl LoopedTransformer {
    pub fn new(env: &CudaEnv, cfg: ModelConfig, seed: u64) -> Result<Self> {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
        let d = cfg.d_model;
        let bf = cfg.use_bf16;
        let l_unique = (cfg.n_prelude + cfg.n_loop + cfg.n_coda).max(1);
        let std_emb = (2.0 / (5.0 * d as f64)).sqrt();

        let embed = Param::trunc_normal_opt(
            env,
            &mut rng,
            "embed.weight",
            vec![cfg.vocab_size, d],
            std_emb,
            true,
            1.0,
            bf,
            true,
        )?;
        let mut prelude = Vec::with_capacity(cfg.n_prelude);
        for i in 0..cfg.n_prelude {
            prelude.push(TransformerLayer::new(
                env,
                &mut rng,
                &format!("prelude.{i}"),
                &cfg,
                false,
                l_unique,
            )?);
        }
        let mut loop_layers = Vec::with_capacity(cfg.n_loop);
        for i in 0..cfg.n_loop {
            loop_layers.push(TransformerLayer::new(
                env,
                &mut rng,
                &format!("loop.{i}"),
                &cfg,
                true,
                l_unique,
            )?);
        }
        let mut coda = Vec::with_capacity(cfg.n_coda);
        for i in 0..cfg.n_coda {
            coda.push(TransformerLayer::new(
                env,
                &mut rng,
                &format!("coda.{i}"),
                &cfg,
                false,
                l_unique,
            )?);
        }

        let write_gate = if cfg.use_write_gate && cfg.loop_mode != LoopMode::MessageOnly {
            Some(WriteGateParams::new(env, &mut rng, d, bf)?)
        } else {
            None
        };
        let (msg_norm_a, msg_norm_b) = if cfg.loop_mode != LoopMode::ChainOnly {
            (
                Some(Param::constant(
                    env,
                    "loop.msg_norm_a",
                    vec![d],
                    1.0,
                    false,
                    1.0,
                )?),
                Some(Param::constant(
                    env,
                    "loop.msg_norm_b",
                    vec![d],
                    1.0,
                    false,
                    1.0,
                )?),
            )
        } else {
            (None, None)
        };
        let final_norm = Param::constant(env, "coda.final_norm", vec![d], 1.0, false, 1.0)?;
        let world_proj = if cfg.use_world_proj {
            Some(Param::trunc_normal_opt(
                env,
                &mut rng,
                "world.proj",
                vec![cfg.world_latent_dim, d],
                std_emb,
                true,
                1.0,
                bf,
                true,
            )?)
        } else {
            None
        };

        Ok(Self {
            cfg,
            embed,
            prelude,
            loop_layers,
            coda,
            write_gate,
            msg_norm_a,
            msg_norm_b,
            final_norm,
            world_proj,
            step: 0,
            bf16_scratch: None,
            bf16_saved_pool: Vec::new(),
            grad_norm_slots: None,
            grad_norm_partials: None,
        })
    }

    /// Release cached BF16 training scratch, saved-activation pool, and grad-norm reduction buffers
    /// to reclaim training VRAM immediately (e.g., before switching to inference or changing batch size).
    pub fn release_training_cache(&mut self) {
        self.bf16_scratch = None;
        self.bf16_saved_pool.clear();
        self.grad_norm_slots = None;
        self.grad_norm_partials = None;
    }

    pub fn all_params(&self) -> Vec<&Param> {
        let mut out = Vec::new();
        out.push(&self.embed);
        for l in &self.prelude {
            l.params(&mut out);
        }
        for l in &self.loop_layers {
            l.params(&mut out);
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
            l.params(&mut out);
        }
        out.push(&self.final_norm);
        if let Some(wp) = &self.world_proj {
            out.push(wp);
        }
        out
    }

    pub fn all_params_mut(&mut self) -> Vec<&mut Param> {
        let mut out = Vec::new();
        out.push(&mut self.embed);
        for l in &mut self.prelude {
            l.params_mut(&mut out);
        }
        for l in &mut self.loop_layers {
            l.params_mut(&mut out);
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
            l.params_mut(&mut out);
        }
        out.push(&mut self.final_norm);
        if let Some(wp) = &mut self.world_proj {
            out.push(wp);
        }
        out
    }

    pub fn num_params(&self) -> usize {
        self.all_params().iter().map(|p| p.numel()).sum()
    }

    pub fn total_param_count(&self) -> usize {
        self.num_params()
    }

    /// Synchronize BF16 shadow weights from FP32 master `data` across all 2D+ matrix weights.
    pub fn sync_all_bf16(&mut self, env: &CudaEnv, kb: &KernelBank) -> Result<()> {
        self.embed.sync_bf16(env, kb)?;
        for l in &mut self.prelude {
            l.sync_bf16(env, kb)?;
        }
        for l in &mut self.loop_layers {
            l.sync_bf16(env, kb)?;
        }
        if let Some(wg) = &mut self.write_gate {
            wg.proj_w.sync_bf16(env, kb)?;
        }
        for l in &mut self.coda {
            l.sync_bf16(env, kb)?;
        }
        if let Some(wp) = &mut self.world_proj {
            wp.sync_bf16(env, kb)?;
        }
        Ok(())
    }

    pub fn zero_grads(&mut self, env: &CudaEnv) -> Result<()> {
        for p in self.all_params_mut() {
            p.zero_grad(env)?;
        }
        Ok(())
    }

    pub fn reset_optimizer_state(&mut self, env: &CudaEnv) -> Result<()> {
        for p in self.all_params_mut() {
            p.reset_optimizer_state(env)?;
        }
        self.step = 0;
        Ok(())
    }

    pub fn adamw_step(
        &mut self,
        env: &CudaEnv,
        bank: &KernelBank,
        lr: f32,
        weight_decay: f32,
        grad_clip: f32,
    ) -> Result<f64> {
        // Count trainable params & max tensor length (zero per-tensor cudaMalloc/sync/D2H!)
        let mut n_trainable = 0usize;
        let mut max_numel = 0usize;
        for p in self.all_params() {
            if p.is_trainable() && p.grad.is_some() {
                n_trainable += 1;
                max_numel = max_numel.max(p.numel());
            }
        }
        if n_trainable == 0 {
            return Ok(0.0);
        }

        let need_partials = max_numel.div_ceil(256).max(1);
        let mut slots = match self.grad_norm_slots.take() {
            Some(s) if s.len() >= n_trainable => s,
            _ => env.alloc_f32(n_trainable)?,
        };
        let mut partials = match self.grad_norm_partials.take() {
            Some(p) if p.len() >= need_partials => p,
            _ => env.alloc_f32(need_partials)?,
        };

        // Launch deterministic per-param sum-of-squares asynchronously into contiguous `slots`
        let mut slot_idx = 0usize;
        for p in self.all_params() {
            if p.is_trainable()
                && let Some(ref g) = p.grad
            {
                launch_sum_sq_to_slot_f32(env, g, &mut slots, &mut partials, slot_idx, p.numel())?;
                slot_idx += 1;
            }
        }

        // Single small D2H copy (~4 KiB) instead of 1,100+ individual D2H syncs!
        let host_slots = env.stream.clone_dtoh(&slots)?;
        self.grad_norm_slots = Some(slots);
        self.grad_norm_partials = Some(partials);

        let norm_sq: f64 = host_slots[..n_trainable].iter().map(|&v| v as f64).sum();
        let grad_norm = norm_sq.sqrt();
        // Guard against NaN / Inf gradients: skip the update entirely so weights, moments,
        // and BF16 shadows are never poisoned (NaN > clip is false; Inf produces grad * 0 = NaN).
        if !grad_norm.is_finite() || host_slots[..n_trainable].iter().any(|v| !v.is_finite()) {
            return Ok(f64::NAN);
        }
        let grad_scale = if grad_clip > 0.0 && grad_norm > grad_clip as f64 {
            (grad_clip as f64 / grad_norm) as f32
        } else {
            1.0f32
        };

        self.step += 1;
        let step = self.step;
        let mut slot_idx = 0usize;
        for p in self.all_params_mut() {
            if p.is_trainable() && p.grad.is_some() {
                let slot_sq = host_slots[slot_idx];
                slot_idx += 1;
                // Skip inactive per-pass LoRA adapters (e.g. lora_p8..15 when training at K <= 8)
                // so decoupled weight decay does not silently shrink unused depth adapters or
                // burn ~400-800 unnecessary kernel launches per step.
                if slot_sq == 0.0 && p.name.contains(".lora_p") {
                    continue;
                }
            }
            p.adamw_step(
                env,
                bank,
                lr,
                0.9,
                0.95,
                1e-8,
                weight_decay,
                step,
                grad_scale,
            )?;
        }
        Ok(grad_norm)
    }

    pub fn save_ckpt(
        &self,
        env: &CudaEnv,
        stage: i32,
        dir: impl AsRef<Path>,
        signing_key: Option<&SigningKey>,
    ) -> Result<CheckpointManifest> {
        let params = self.all_params();
        save_checkpoint(env, &params, &self.cfg, self.step, stage, dir, signing_key)
    }

    pub fn load_ckpt(
        &mut self,
        env: &CudaEnv,
        dir: impl AsRef<Path>,
        verifying_key: Option<&VerifyingKey>,
    ) -> Result<CheckpointManifest> {
        let mut params = self.all_params_mut();
        let manifest = load_checkpoint(env, &mut params, dir, verifying_key)?;
        self.step = manifest.step;
        Ok(manifest)
    }

    pub(crate) fn b2_idx(&self) -> usize {
        (self.cfg.n_loop / 2).saturating_sub(1)
    }

    pub(crate) fn loop_res_scale(&self) -> f32 {
        1.0 / (self.cfg.n_loop.max(1) as f32).sqrt()
    }

    fn take_or_alloc_bf16_scratch(
        &mut self,
        env: &CudaEnv,
        b: usize,
        t: usize,
    ) -> Result<Bf16LayerScratch> {
        if let Some(s) = self.bf16_scratch.take() {
            if s.fits(b, t) {
                return Ok(s);
            }
        }
        Bf16LayerScratch::new(env, &self.cfg, b, t)
    }

    fn take_or_alloc_bf16_saved_pool(
        &mut self,
        env: &CudaEnv,
        count: usize,
        b: usize,
        t: usize,
    ) -> Result<Vec<Bf16LayerSaved>> {
        if count == 0 {
            self.bf16_saved_pool.clear();
            return Ok(Vec::new());
        }
        let mut pool = std::mem::take(&mut self.bf16_saved_pool);
        if pool.len() >= count && pool.iter().take(count).all(|s| s.fits(b, t)) {
            pool.truncate(count);
            return Ok(pool);
        }
        // Drop old pool before allocating so VRAM does not spike 2x on resize
        drop(pool);
        let mut fresh = Vec::with_capacity(count);
        for _ in 0..count {
            fresh.push(Bf16LayerSaved::new(env, &self.cfg, b, t)?);
        }
        Ok(fresh)
    }

    /// Estimate theoretical FLOPs per token (fwd + bwd) for honest MFU calculation.
    /// Matches Track G formula: `6 * N_active + 12 * T * d_model * L_eff`.
    /// Fixes v1 LoRA accounting (`q` + `o` each have `2*d*r`, total `4*d*r`) and includes `task_lora`.
    pub fn flops_per_token(&self, t: usize, k_passes: usize) -> f64 {
        let d = self.cfg.d_model as f64;
        let kv_d = self.cfg.kv_dim() as f64;
        let d_ff = self.cfg.d_ff as f64;
        let v = self.cfg.vocab_size as f64;
        let per_layer_dense = 2.0 * d * d + 2.0 * d * kv_d + 3.0 * d * d_ff;
        let lora_params_for_rank = |rank: usize| -> f64 {
            if rank == 0 {
                0.0
            } else {
                let r = rank as f64;
                // q (d->d): 2*d*r, o (d->d): 2*d*r => 4*d*r;
                // k,v (d->kv_d): 2*(d+kv_d)*r; gate,up,down (d<->d_ff): 3*(d+d_ff)*r.
                r * (4.0 * d + 2.0 * (d + kv_d) + 3.0 * (d + d_ff))
            }
        };
        let pass_lora_per_layer = lora_params_for_rank(self.cfg.lora_rank);
        let task_lora_per_layer = lora_params_for_rank(self.cfg.task_lora_rank);
        let l_eff = (self.cfg.n_prelude + self.cfg.n_loop * k_passes + self.cfg.n_coda) as f64;
        let n_active = (per_layer_dense + task_lora_per_layer) * l_eff
            + pass_lora_per_layer * (self.cfg.n_loop * k_passes) as f64
            + d * v;
        let dense_flops = 6.0 * n_active;
        let attn_flops = 12.0 * (t as f64) * d * l_eff;
        dense_flops + attn_flops
    }
}

/// End-to-end finite-difference check across the entire LoopedTransformer (all 3 LoopModes).
#[cfg(test)]
mod tests {
    use super::*;

    fn test_e2e_gradcheck_mode(mode: LoopMode) {
        let env = CudaEnv::new(0).expect("CUDA init");
        let bank = KernelBank::new(&env).expect("NVRTC compile");
        let mut cfg = ModelConfig::ablation_tiny(16, mode, 4);
        cfg.d_model = 16;
        cfg.n_heads = 2;
        cfg.n_kv_heads = 1;
        cfg.d_ff = 32;
        cfg.strict_fp32 = true;
        cfg.ce_chunk_size = 8;

        let mut model = LoopedTransformer::new(&env, cfg, 777).unwrap();
        for p in model.all_params_mut() {
            if p.name.ends_with(".gate") {
                let n = p.numel();
                let vals: Vec<f32> = (0..n).map(|i| 0.7 * ((i as f32 + 1.0).sin())).collect();
                env.stream.memcpy_htod(&vals, &mut p.data).unwrap();
            } else if p.name.ends_with(".b") {
                let n = p.numel();
                let vals: Vec<f32> = (0..n).map(|i| 0.25 * ((i as f32 + 1.0).sin())).collect();
                env.stream.memcpy_htod(&vals, &mut p.data).unwrap();
            }
        }

        let tokens = vec![1i32, 3, 5, 2, 7, 4, 6, 8];
        let targets = vec![3i32, 5, 2, 7, 4, 6, 8, 9];
        let (b, t, k_passes) = (1, 8, 3);

        model.zero_grads(&env).unwrap();
        let _m = model
            .forward_backward_lm(
                &env, &bank, &tokens, &targets, b, t, k_passes, k_passes, 1.0, 0,
            )
            .unwrap();
        env.sync().unwrap();

        let probe_names: Vec<String> = model
            .all_params()
            .iter()
            .filter(|p| {
                p.name == "embed.weight"
                    || p.name == "prelude.0.w_q"
                    || p.name == "loop.0.w_q"
                    || p.name == "loop.1.w_down"
                    || p.name == "loop.0.rg_q.gate"
                    || p.name == "loop.0.lora_p1.q.b"
                    || p.name == "loop.write_gate.proj_w"
                    || p.name == "loop.write_gate.proj_b"
                    || p.name == "loop.msg_norm_a"
                    || p.name == "coda.0.w_o"
                    || p.name == "coda.final_norm"
            })
            .map(|p| p.name.clone())
            .collect();

        for (pidx, pname) in probe_names.iter().enumerate() {
            let (orig_vec, dir_vec, ana_dot, eps) = {
                let p = model
                    .all_params()
                    .into_iter()
                    .find(|p| &p.name == pname)
                    .unwrap();
                let d_h = env.stream.clone_dtoh(&p.data).unwrap();
                let g_h = env.stream.clone_dtoh(p.grad.as_ref().unwrap()).unwrap();
                let g_norm = g_h
                    .iter()
                    .map(|&x| (x as f64) * (x as f64))
                    .sum::<f64>()
                    .sqrt()
                    .max(1e-12);
                let mut s = (pidx as u64 + 1).wrapping_mul(0x9E3779B97F4A7C15);
                let mut r_vec: Vec<f64> = (0..d_h.len())
                    .map(|_| {
                        s = s
                            .wrapping_mul(6364136223846793005)
                            .wrapping_add(1442695040888963407);
                        let v = ((s >> 11) as f64) / ((1u64 << 53) as f64);
                        v * 2.0 - 1.0
                    })
                    .collect();
                let r_norm = r_vec.iter().map(|&x| x * x).sum::<f64>().sqrt().max(1e-12);
                for x in &mut r_vec {
                    *x /= r_norm;
                }
                let mut u: Vec<f32> = g_h
                    .iter()
                    .zip(r_vec.iter())
                    .map(|(&g, &r)| (0.7 * (g as f64 / g_norm) + 0.3 * r) as f32)
                    .collect();
                let norm = u
                    .iter()
                    .map(|&x| (x as f64) * (x as f64))
                    .sum::<f64>()
                    .sqrt();
                for x in &mut u {
                    *x = (*x as f64 / norm) as f32;
                }
                let dot: f64 = g_h
                    .iter()
                    .zip(u.iter())
                    .map(|(&g, &ui)| g as f64 * ui as f64)
                    .sum();
                let eps = (5e-4 / dot.abs().max(1e-6)).clamp(1e-3, 5e-2) as f32;
                (d_h, u, dot, eps)
            };

            {
                let p = model
                    .all_params_mut()
                    .into_iter()
                    .find(|p| &p.name == pname)
                    .unwrap();
                let plus: Vec<f32> = orig_vec
                    .iter()
                    .zip(dir_vec.iter())
                    .map(|(&w, &u)| w + eps * u)
                    .collect();
                env.stream.memcpy_htod(&plus, &mut p.data).unwrap();
            }
            let lp = model
                .forward_eval_lm(&env, &bank, &tokens, &targets, b, t, k_passes, 0)
                .unwrap()
                .loss;

            {
                let p = model
                    .all_params_mut()
                    .into_iter()
                    .find(|p| &p.name == pname)
                    .unwrap();
                let minus: Vec<f32> = orig_vec
                    .iter()
                    .zip(dir_vec.iter())
                    .map(|(&w, &u)| w - eps * u)
                    .collect();
                env.stream.memcpy_htod(&minus, &mut p.data).unwrap();
            }
            let lm = model
                .forward_eval_lm(&env, &bank, &tokens, &targets, b, t, k_passes, 0)
                .unwrap()
                .loss;

            {
                let p = model
                    .all_params_mut()
                    .into_iter()
                    .find(|p| &p.name == pname)
                    .unwrap();
                env.stream.memcpy_htod(&orig_vec, &mut p.data).unwrap();
            }

            let fd = (lp - lm) / (2.0 * eps as f64);
            let denom = ana_dot.abs().max(fd.abs()).max(1e-4);
            let rel_err = (ana_dot - fd).abs() / denom;
            assert!(
                rel_err < 1e-2,
                "E2E gradcheck FAILED mode={mode:?} param={pname}: ana_dot={ana_dot:.6e} fd={fd:.6e} rel={rel_err:.3e}"
            );
        }
    }

    #[test]
    fn test_e2e_gradcheck_all_loop_modes() {
        test_e2e_gradcheck_mode(LoopMode::ChainOnly);
        test_e2e_gradcheck_mode(LoopMode::MessageOnly);
        test_e2e_gradcheck_mode(LoopMode::Both);
    }
}
