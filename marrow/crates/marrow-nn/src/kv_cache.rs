//! Exact looped `LoopedKvCache`, batched autoregressive generation (`generate_batch_bf16`),
//! and live adaptive KL-exit (`decode_step_adaptive_bf16`) with pluggable Loop 4 policy hook.

use anyhow::{Result, anyhow};
use cudarc::driver::CudaSlice;
use half::bf16;
use marrow_cuda::CudaEnv;
use marrow_kernels::KernelBank;
use marrow_loop::{LoopMode, PassContinuePolicy, PonderTrace};
use rand::{Rng, SeedableRng};
use rand_xoshiro::Xoshiro256PlusPlus;

use crate::config::ModelConfig;
use crate::model::{LoopedTransformer, TransformerLayer};

/// Inner per-layer reusable BF16 scratch buffers for KV-cached forward.
pub(crate) struct LayerDecodeScratch {
    x_n1: CudaSlice<bf16>,
    x_q: Option<CudaSlice<bf16>>,
    x_k: Option<CudaSlice<bf16>>,
    x_v: Option<CudaSlice<bf16>>,
    q_pre: CudaSlice<bf16>,
    q_rot: CudaSlice<bf16>,
    k_pre: CudaSlice<bf16>,
    k_rot: CudaSlice<bf16>,
    v: CudaSlice<bf16>,
    attn_raw: CudaSlice<bf16>,
    attn_out: CudaSlice<bf16>,
    z1: CudaSlice<bf16>,
    x_mid: CudaSlice<bf16>,
    x_n3: CudaSlice<bf16>,
    x_ffn: Option<CudaSlice<bf16>>,
    u: CudaSlice<bf16>,
    v_ff: CudaSlice<bf16>,
    swig: CudaSlice<bf16>,
    ffn_out: CudaSlice<bf16>,
    z2: CudaSlice<bf16>,
    inv_r: CudaSlice<f32>,
    lora_tmp: Option<CudaSlice<bf16>>,
    // Saved single-step K/V of the most recent loop pass (for adaptive early-exit KV carry)
    last_k_rot: Vec<CudaSlice<bf16>>,
    last_v: Vec<CudaSlice<bf16>>,
}

/// Reusable BF16 scratch workspace owned by [`LoopedKvCache`] to avoid per-token `cudaMalloc` churn.
pub(crate) struct DecodeScratch {
    cap_n: usize,
    cap_b: usize,
    layer: LayerDecodeScratch,
    // Sequence-level state buffers (distinct struct from `layer` so zero-alloc ping-pong borrows cleanly!)
    h: CudaSlice<bf16>,
    h_next: CudaSlice<bf16>,
    h_prelude: CudaSlice<bf16>,
    cur: CudaSlice<bf16>,
    cur_next: CudaSlice<bf16>,
    h_b2: CudaSlice<bf16>,
    ma_curr: CudaSlice<bf16>,
    mb_curr: CudaSlice<bf16>,
    wg_h_norm: Option<CudaSlice<bf16>>,
    wg_z: Option<CudaSlice<bf16>>,
    coda_h: CudaSlice<bf16>,
    coda_next: CudaSlice<bf16>,
    y_final: CudaSlice<bf16>,
    // Last-token & adaptive-exit buffers
    logits_a: CudaSlice<bf16>,
    logits_b: CudaSlice<bf16>,
    kl_buf: CudaSlice<f32>,
}

impl DecodeScratch {
    fn new(env: &CudaEnv, cfg: &ModelConfig, b: usize, t_new: usize) -> Result<Self> {
        let b = b.max(1);
        let n = (b * t_new).max(1);
        let d = cfg.d_model;
        let kv_d = cfg.kv_dim();
        let d_ff = cfg.d_ff;
        let v_sz = cfg.vocab_size;
        let has_rg = cfg.loop_mode != LoopMode::ChainOnly;
        let max_r = cfg.lora_rank.max(cfg.task_lora_rank);

        let mut last_k_rot = Vec::with_capacity(cfg.n_loop);
        let mut last_v = Vec::with_capacity(cfg.n_loop);
        for _ in 0..cfg.n_loop {
            last_k_rot.push(env.alloc_bf16_uninit(b * kv_d)?);
            last_v.push(env.alloc_bf16_uninit(b * kv_d)?);
        }

        let layer = LayerDecodeScratch {
            x_n1: env.alloc_bf16_uninit(n * d)?,
            x_q: if has_rg {
                Some(env.alloc_bf16_uninit(n * d)?)
            } else {
                None
            },
            x_k: if has_rg {
                Some(env.alloc_bf16_uninit(n * d)?)
            } else {
                None
            },
            x_v: if has_rg {
                Some(env.alloc_bf16_uninit(n * d)?)
            } else {
                None
            },
            q_pre: env.alloc_bf16_uninit(n * d)?,
            q_rot: env.alloc_bf16_uninit(n * d)?,
            k_pre: env.alloc_bf16_uninit(n * kv_d)?,
            k_rot: env.alloc_bf16_uninit(n * kv_d)?,
            v: env.alloc_bf16_uninit(n * kv_d)?,
            attn_raw: env.alloc_bf16_uninit(n * d)?,
            attn_out: env.alloc_bf16_uninit(n * d)?,
            z1: env.alloc_bf16_uninit(n * d)?,
            x_mid: env.alloc_bf16_uninit(n * d)?,
            x_n3: env.alloc_bf16_uninit(n * d)?,
            x_ffn: if has_rg {
                Some(env.alloc_bf16_uninit(n * d)?)
            } else {
                None
            },
            u: env.alloc_bf16_uninit(n * d_ff)?,
            v_ff: env.alloc_bf16_uninit(n * d_ff)?,
            swig: env.alloc_bf16_uninit(n * d_ff)?,
            ffn_out: env.alloc_bf16_uninit(n * d)?,
            z2: env.alloc_bf16_uninit(n * d)?,
            inv_r: env.alloc_uninit_f32(n)?,
            lora_tmp: if max_r > 0 {
                Some(env.alloc_bf16_uninit(n * max_r)?)
            } else {
                None
            },
            last_k_rot,
            last_v,
        };

        Ok(Self {
            cap_n: n,
            cap_b: b,
            layer,
            h: env.alloc_bf16_uninit(n * d)?,
            h_next: env.alloc_bf16_uninit(n * d)?,
            h_prelude: env.alloc_bf16_uninit(n * d)?,
            cur: env.alloc_bf16_uninit(n * d)?,
            cur_next: env.alloc_bf16_uninit(n * d)?,
            h_b2: env.alloc_bf16_uninit(n * d)?,
            ma_curr: env.alloc_bf16(n * d)?,
            mb_curr: env.alloc_bf16(n * d)?,
            wg_h_norm: if cfg.use_write_gate && cfg.loop_mode != LoopMode::MessageOnly {
                Some(env.alloc_bf16_uninit(n * d)?)
            } else {
                None
            },
            wg_z: if cfg.use_write_gate && cfg.loop_mode != LoopMode::MessageOnly {
                Some(env.alloc_bf16_uninit(n)?)
            } else {
                None
            },
            coda_h: env.alloc_bf16_uninit(n * d)?,
            coda_next: env.alloc_bf16_uninit(n * d)?,
            y_final: env.alloc_bf16_uninit(n * d)?,
            logits_a: env.alloc_bf16_uninit(b * v_sz)?,
            logits_b: env.alloc_bf16_uninit(b * v_sz)?,
            kl_buf: env.alloc_f32(b)?,
        })
    }

    fn fits(&self, b: usize, t_new: usize) -> bool {
        b <= self.cap_b && b * t_new <= self.cap_n
    }
}

/// Contiguous BF16 KV cache for [`LoopedTransformer`]:
/// `prelude` (`n_prelude`), `loop_passes` (`k_max * n_loop`), and `coda` (`n_coda`),
/// each laid out as `[B, H_kv, max_T, Dh]` matching `kv_cache_append_bf16` and `flash_decode_bf16_fwd`.
pub struct LoopedKvCache {
    pub max_b: usize,
    pub max_t: usize,
    pub k_max: usize,
    pub h_kv: usize,
    pub dh: usize,
    pub d_model: usize,
    pub seq_len: usize,
    pub cur_b: usize,
    pub k_prelude: Vec<CudaSlice<bf16>>,
    pub v_prelude: Vec<CudaSlice<bf16>>,
    pub k_loop: Vec<CudaSlice<bf16>>, // [k * n_loop + l]
    pub v_loop: Vec<CudaSlice<bf16>>,
    pub k_coda: Vec<CudaSlice<bf16>>,
    pub v_coda: Vec<CudaSlice<bf16>>,
    pub h_prelude_last: CudaSlice<bf16>, // [max_b, d_model]
    pub last_y_final: CudaSlice<bf16>,   // [max_b, d_model]
    pub(crate) scratch: Option<DecodeScratch>,
}

impl LoopedKvCache {
    pub fn new(
        env: &CudaEnv,
        cfg: &ModelConfig,
        max_b: usize,
        max_t: usize,
        k_max: usize,
    ) -> Result<Self> {
        let h_kv = cfg.n_kv_heads;
        let dh = cfg.head_dim();
        let d = cfg.d_model;
        let kv_elems = max_b * h_kv * max_t * dh;

        let mut k_prelude = Vec::with_capacity(cfg.n_prelude);
        let mut v_prelude = Vec::with_capacity(cfg.n_prelude);
        for _ in 0..cfg.n_prelude {
            k_prelude.push(env.alloc_bf16(kv_elems)?);
            v_prelude.push(env.alloc_bf16(kv_elems)?);
        }

        let n_loop_slots = k_max * cfg.n_loop;
        let mut k_loop = Vec::with_capacity(n_loop_slots);
        let mut v_loop = Vec::with_capacity(n_loop_slots);
        for _ in 0..n_loop_slots {
            k_loop.push(env.alloc_bf16(kv_elems)?);
            v_loop.push(env.alloc_bf16(kv_elems)?);
        }

        let mut k_coda = Vec::with_capacity(cfg.n_coda);
        let mut v_coda = Vec::with_capacity(cfg.n_coda);
        for _ in 0..cfg.n_coda {
            k_coda.push(env.alloc_bf16(kv_elems)?);
            v_coda.push(env.alloc_bf16(kv_elems)?);
        }

        Ok(Self {
            max_b,
            max_t,
            k_max,
            h_kv,
            dh,
            d_model: d,
            seq_len: 0,
            cur_b: 0,
            k_prelude,
            v_prelude,
            k_loop,
            v_loop,
            k_coda,
            v_coda,
            h_prelude_last: env.alloc_bf16(max_b * d)?,
            last_y_final: env.alloc_bf16(max_b * d)?,
            scratch: None,
        })
    }

    pub fn reset(&mut self) {
        self.seq_len = 0;
        self.cur_b = 0;
    }

    fn take_or_alloc_scratch(
        &mut self,
        env: &CudaEnv,
        cfg: &ModelConfig,
        b: usize,
        t_new: usize,
    ) -> Result<DecodeScratch> {
        if let Some(s) = self.scratch.take() {
            if s.fits(b, t_new) {
                return Ok(s);
            }
        }
        DecodeScratch::new(env, cfg, b.max(self.max_b), t_new)
    }
}

#[derive(Debug, Clone)]
pub struct GenerationConfig {
    pub max_new_tokens: usize,
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub k_passes: usize,
    pub k_min_adaptive: Option<usize>,
    pub kl_exit_threshold: f32,
    pub stop_tokens: Vec<i32>,
    pub seed: u64,
}

impl Default for GenerationConfig {
    fn default() -> Self {
        Self {
            max_new_tokens: 64,
            temperature: 0.8,
            top_k: 40,
            top_p: 0.95,
            k_passes: 4,
            k_min_adaptive: None,
            kl_exit_threshold: 5e-4,
            stop_tokens: Vec::new(),
            seed: 42,
        }
    }
}

#[derive(Debug, Clone)]
pub struct GeneratedRollout {
    pub tokens: Vec<i32>,
    pub logprobs: Vec<f32>,
    pub entropies: Vec<f32>,
    pub k_used_per_token: Vec<usize>,
    pub last_hidden_state: Vec<f32>,
}

/// Forward a single `TransformerLayer` in BF16 using KV cache append + `flash_decode_bf16_fwd`.
/// Works identically for prefill (`t_new > 1`) and single-token decode (`t_new == 1`).
#[allow(clippy::too_many_arguments)]
fn layer_forward_kv_bf16(
    layer: &TransformerLayer,
    env: &CudaEnv,
    kb: &KernelBank,
    cfg: &ModelConfig,
    x: &cudarc::driver::CudaView<'_, bf16>,
    y_out: &mut cudarc::driver::CudaViewMut<'_, bf16>,
    scratch: &mut LayerDecodeScratch,
    k_cache: &mut CudaSlice<bf16>,
    v_cache: &mut CudaSlice<bf16>,
    msg: Option<(
        &cudarc::driver::CudaView<'_, bf16>,
        &cudarc::driver::CudaView<'_, bf16>,
    )>,
    lora_pass: Option<usize>,
    b: usize,
    t_new: usize,
    max_t: usize,
    pos_offset: usize,
    res_scale: f32,
    save_kv_slot: Option<usize>,
) -> Result<()> {
    let n = b * t_new;
    let d = cfg.d_model;
    let kv_d = cfg.kv_dim();
    let d_ff = cfg.d_ff;
    let hq = cfg.n_heads;
    let hkv = cfg.n_kv_heads;
    let dh = cfg.head_dim();
    let nd = n * d;
    let nkvd = n * kv_d;
    let ndff = n * d_ff;
    let lora_idx = lora_pass.filter(|&p| p < layer.pass_loras.len() && cfg.lora_rank > 0);
    let r = cfg.lora_rank;
    let lscale = cfg.lora_scale();
    let tr = cfg.task_lora_rank;
    let tscale = cfg.task_lora_scale();
    let use_rg = msg.is_some() && layer.read_gates.is_some();

    // 1. Pre-Attn RMSNorm
    {
        let mut x_n1 = scratch.x_n1.slice_mut(0..nd);
        let mut inv_r = scratch.inv_r.slice_mut(0..n);
        kb.rmsnorm_fwd_bf16(
            env,
            x,
            &layer.n1.data,
            &mut x_n1,
            &mut inv_r,
            n,
            d,
            cfg.rms_eps,
        )?;
    }

    // 2. Optional read-gate blends
    if let (Some((ma, mb)), Some(rgs)) = (msg, &layer.read_gates) {
        let x_n1_ro = scratch.x_n1.slice(0..nd);
        let mut xq = scratch.x_q.as_mut().unwrap().slice_mut(0..nd);
        let mut xk = scratch.x_k.as_mut().unwrap().slice_mut(0..nd);
        let mut xv = scratch.x_v.as_mut().unwrap().slice_mut(0..nd);
        kb.read_gate_blend_fwd_bf16(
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
        kb.read_gate_blend_fwd_bf16(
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
        kb.read_gate_blend_fwd_bf16(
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
            scratch.x_q.as_ref().unwrap().slice(0..nd)
        } else {
            scratch.x_n1.slice(0..nd)
        };
        let xk_ro = if use_rg {
            scratch.x_k.as_ref().unwrap().slice(0..nd)
        } else {
            scratch.x_n1.slice(0..nd)
        };
        let xv_ro = if use_rg {
            scratch.x_v.as_ref().unwrap().slice(0..nd)
        } else {
            scratch.x_n1.slice(0..nd)
        };
        let mut q_pre = scratch.q_pre.slice_mut(0..nd);
        let mut k_pre = scratch.k_pre.slice_mut(0..nkvd);
        let mut v_out = scratch.v.slice_mut(0..nkvd);
        env.gemm_bf16(
            false,
            false,
            n,
            d,
            d,
            1.0,
            &xq_ro,
            layer.w_q.bf16_ref()?,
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
            layer.w_k.bf16_ref()?,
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
            layer.w_v.bf16_ref()?,
            0.0,
            &mut v_out,
        )?;

        if let (Some(pi), Some(tmp_all)) = (lora_idx, scratch.lora_tmp.as_mut()) {
            let lp = &layer.pass_loras[pi];
            let mut tmp = tmp_all.slice_mut(0..n * r);
            kb.lora_fwd_bf16(
                env,
                &xq_ro,
                lp.q.a.bf16_ref()?,
                lp.q.b.bf16_ref()?,
                &mut tmp,
                &mut q_pre,
                n,
                d,
                r,
                d,
                lscale,
                true,
            )?;
            kb.lora_fwd_bf16(
                env,
                &xk_ro,
                lp.k.a.bf16_ref()?,
                lp.k.b.bf16_ref()?,
                &mut tmp,
                &mut k_pre,
                n,
                d,
                r,
                kv_d,
                lscale,
                true,
            )?;
            kb.lora_fwd_bf16(
                env,
                &xv_ro,
                lp.v.a.bf16_ref()?,
                lp.v.b.bf16_ref()?,
                &mut tmp,
                &mut v_out,
                n,
                d,
                r,
                kv_d,
                lscale,
                true,
            )?;
        }
        if let (Some(tl), Some(tmp_all)) = (layer.task_lora.as_ref(), scratch.lora_tmp.as_mut()) {
            let mut tmp = tmp_all.slice_mut(0..n * tr);
            kb.lora_fwd_bf16(
                env,
                &xq_ro,
                tl.q.a.bf16_ref()?,
                tl.q.b.bf16_ref()?,
                &mut tmp,
                &mut q_pre,
                n,
                d,
                tr,
                d,
                tscale,
                true,
            )?;
            kb.lora_fwd_bf16(
                env,
                &xk_ro,
                tl.k.a.bf16_ref()?,
                tl.k.b.bf16_ref()?,
                &mut tmp,
                &mut k_pre,
                n,
                d,
                tr,
                kv_d,
                tscale,
                true,
            )?;
            kb.lora_fwd_bf16(
                env,
                &xv_ro,
                tl.v.a.bf16_ref()?,
                tl.v.b.bf16_ref()?,
                &mut tmp,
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

    // 4. Offset RoPE
    {
        let q_pre_ro = scratch.q_pre.slice(0..nd);
        let k_pre_ro = scratch.k_pre.slice(0..nkvd);
        let mut q_rot = scratch.q_rot.slice_mut(0..nd);
        let mut k_rot = scratch.k_rot.slice_mut(0..nkvd);
        kb.rope_bf16_offset(
            env,
            &q_pre_ro,
            &mut q_rot,
            b,
            t_new,
            hq,
            dh,
            cfg.rope_theta,
            pos_offset,
            false,
        )?;
        kb.rope_bf16_offset(
            env,
            &k_pre_ro,
            &mut k_rot,
            b,
            t_new,
            hkv,
            dh,
            cfg.rope_theta,
            pos_offset,
            false,
        )?;
    }

    // 5. Append K_rot and V to contiguous KV cache at pos_offset (+ optional single-step save for adaptive carry)
    {
        let k_rot_ro = scratch.k_rot.slice(0..nkvd);
        let v_ro = scratch.v.slice(0..nkvd);
        kb.kv_cache_append_bf16(
            env, &k_rot_ro, k_cache, b, t_new, hkv, max_t, dh, pos_offset,
        )?;
        kb.kv_cache_append_bf16(env, &v_ro, v_cache, b, t_new, hkv, max_t, dh, pos_offset)?;
        if let Some(slot_li) = save_kv_slot {
            if t_new == 1 && slot_li < scratch.last_k_rot.len() {
                let mut dst_k = scratch.last_k_rot[slot_li].slice_mut(0..nkvd);
                let mut dst_v = scratch.last_v[slot_li].slice_mut(0..nkvd);
                env.stream.memcpy_dtod(&k_rot_ro, &mut dst_k)?;
                env.stream.memcpy_dtod(&v_ro, &mut dst_v)?;
            }
        }
    }

    // 6. Flash-Decoding / Prefill attention against full KV cache [0..pos_offset + t_new]
    {
        let q_rot_ro = scratch.q_rot.slice(0..nd);
        let mut attn_raw = scratch.attn_raw.slice_mut(0..nd);
        let attn_scale = 1.0f32 / (dh as f32).sqrt();
        kb.flash_decode_bf16_fwd(
            env,
            &q_rot_ro,
            k_cache,
            v_cache,
            &mut attn_raw,
            b,
            t_new,
            hq,
            hkv,
            max_t,
            dh,
            pos_offset,
            attn_scale,
            true,
        )?;
    }

    // 7. W_o (+ pass LoRA + task LoRA)
    {
        let attn_raw_ro = scratch.attn_raw.slice(0..nd);
        let mut attn_out = scratch.attn_out.slice_mut(0..nd);
        env.gemm_bf16(
            false,
            false,
            n,
            d,
            d,
            1.0,
            &attn_raw_ro,
            layer.w_o.bf16_ref()?,
            0.0,
            &mut attn_out,
        )?;
        if let (Some(pi), Some(tmp_all)) = (lora_idx, scratch.lora_tmp.as_mut()) {
            let lp = &layer.pass_loras[pi];
            let mut tmp = tmp_all.slice_mut(0..n * r);
            kb.lora_fwd_bf16(
                env,
                &attn_raw_ro,
                lp.o.a.bf16_ref()?,
                lp.o.b.bf16_ref()?,
                &mut tmp,
                &mut attn_out,
                n,
                d,
                r,
                d,
                lscale,
                true,
            )?;
        }
        if let (Some(tl), Some(tmp_all)) = (layer.task_lora.as_ref(), scratch.lora_tmp.as_mut()) {
            let mut tmp = tmp_all.slice_mut(0..n * tr);
            kb.lora_fwd_bf16(
                env,
                &attn_raw_ro,
                tl.o.a.bf16_ref()?,
                tl.o.b.bf16_ref()?,
                &mut tmp,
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

    // 8. Sandwich post-Attn residual + RMSNorm
    {
        let attn_out_ro = scratch.attn_out.slice(0..nd);
        let mut z1 = scratch.z1.slice_mut(0..nd);
        let mut x_mid = scratch.x_mid.slice_mut(0..nd);
        let mut inv_r = scratch.inv_r.slice_mut(0..n);
        kb.sandwich_res_rmsnorm_fwd_bf16(
            env,
            x,
            &attn_out_ro,
            &layer.n2.data,
            &mut z1,
            &mut x_mid,
            &mut inv_r,
            n,
            d,
            res_scale,
            cfg.rms_eps,
        )?;
    }

    // 9. Pre-FFN RMSNorm + optional read-gate blend
    {
        let x_mid_ro = scratch.x_mid.slice(0..nd);
        let mut x_n3 = scratch.x_n3.slice_mut(0..nd);
        let mut inv_r = scratch.inv_r.slice_mut(0..n);
        kb.rmsnorm_fwd_bf16(
            env,
            &x_mid_ro,
            &layer.n3.data,
            &mut x_n3,
            &mut inv_r,
            n,
            d,
            cfg.rms_eps,
        )?;
    }
    if let (Some((ma, mb)), Some(rgs)) = (msg, &layer.read_gates) {
        let x_n3_ro = scratch.x_n3.slice(0..nd);
        let mut xff = scratch.x_ffn.as_mut().unwrap().slice_mut(0..nd);
        kb.read_gate_blend_fwd_bf16(
            env,
            &x_n3_ro,
            ma,
            mb,
            &rgs[3].gate.data,
            &rgs[3].wa.data,
            &rgs[3].wb.data,
            &mut xff,
            n,
            d,
        )?;
    }

    // 10. SwiGLU MLP (+ pass LoRA + task LoRA)
    {
        let xff_ro = if use_rg {
            scratch.x_ffn.as_ref().unwrap().slice(0..nd)
        } else {
            scratch.x_n3.slice(0..nd)
        };
        let mut u = scratch.u.slice_mut(0..ndff);
        let mut v_ff = scratch.v_ff.slice_mut(0..ndff);
        env.gemm_bf16(
            false,
            false,
            n,
            d_ff,
            d,
            1.0,
            &xff_ro,
            layer.w_gate.bf16_ref()?,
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
            layer.w_up.bf16_ref()?,
            0.0,
            &mut v_ff,
        )?;
        if let (Some(pi), Some(tmp_all)) = (lora_idx, scratch.lora_tmp.as_mut()) {
            let lp = &layer.pass_loras[pi];
            let mut tmp = tmp_all.slice_mut(0..n * r);
            kb.lora_fwd_bf16(
                env,
                &xff_ro,
                lp.gate.a.bf16_ref()?,
                lp.gate.b.bf16_ref()?,
                &mut tmp,
                &mut u,
                n,
                d,
                r,
                d_ff,
                lscale,
                true,
            )?;
            kb.lora_fwd_bf16(
                env,
                &xff_ro,
                lp.up.a.bf16_ref()?,
                lp.up.b.bf16_ref()?,
                &mut tmp,
                &mut v_ff,
                n,
                d,
                r,
                d_ff,
                lscale,
                true,
            )?;
        }
        if let (Some(tl), Some(tmp_all)) = (layer.task_lora.as_ref(), scratch.lora_tmp.as_mut()) {
            let mut tmp = tmp_all.slice_mut(0..n * tr);
            kb.lora_fwd_bf16(
                env,
                &xff_ro,
                tl.gate.a.bf16_ref()?,
                tl.gate.b.bf16_ref()?,
                &mut tmp,
                &mut u,
                n,
                d,
                tr,
                d_ff,
                tscale,
                true,
            )?;
            kb.lora_fwd_bf16(
                env,
                &xff_ro,
                tl.up.a.bf16_ref()?,
                tl.up.b.bf16_ref()?,
                &mut tmp,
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
    {
        let u_ro = scratch.u.slice(0..ndff);
        let v_ro = scratch.v_ff.slice(0..ndff);
        let mut swig = scratch.swig.slice_mut(0..ndff);
        kb.swiglu_fwd_bf16(env, &u_ro, &v_ro, &mut swig, ndff)?;
    }
    {
        let swig_ro = scratch.swig.slice(0..ndff);
        let mut ffn_out = scratch.ffn_out.slice_mut(0..nd);
        env.gemm_bf16(
            false,
            false,
            n,
            d,
            d_ff,
            1.0,
            &swig_ro,
            layer.w_down.bf16_ref()?,
            0.0,
            &mut ffn_out,
        )?;
        if let (Some(pi), Some(tmp_all)) = (lora_idx, scratch.lora_tmp.as_mut()) {
            let lp = &layer.pass_loras[pi];
            let mut tmp = tmp_all.slice_mut(0..n * r);
            kb.lora_fwd_bf16(
                env,
                &swig_ro,
                lp.down.a.bf16_ref()?,
                lp.down.b.bf16_ref()?,
                &mut tmp,
                &mut ffn_out,
                n,
                d_ff,
                r,
                d,
                lscale,
                true,
            )?;
        }
        if let (Some(tl), Some(tmp_all)) = (layer.task_lora.as_ref(), scratch.lora_tmp.as_mut()) {
            let mut tmp = tmp_all.slice_mut(0..n * tr);
            kb.lora_fwd_bf16(
                env,
                &swig_ro,
                tl.down.a.bf16_ref()?,
                tl.down.b.bf16_ref()?,
                &mut tmp,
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
        let x_mid_ro = scratch.x_mid.slice(0..nd);
        let ffn_out_ro = scratch.ffn_out.slice(0..nd);
        let mut z2 = scratch.z2.slice_mut(0..nd);
        let mut inv_r = scratch.inv_r.slice_mut(0..n);
        kb.sandwich_res_rmsnorm_fwd_bf16(
            env,
            &x_mid_ro,
            &ffn_out_ro,
            &layer.n4.data,
            &mut z2,
            y_out,
            &mut inv_r,
            n,
            d,
            res_scale,
            cfg.rms_eps,
        )?;
    }

    Ok(())
}

/// Compute exact FP32 mean Shannon entropy across `b` logit rows `[b, v]` from BF16 logits.
fn compute_mean_entropy_from_bf16(logits_bf16: &[bf16], b: usize, v: usize) -> f32 {
    if b == 0 || v == 0 {
        return 0.0;
    }
    let mut sum_ent = 0.0f64;
    for bi in 0..b {
        let row = &logits_bf16[bi * v..(bi + 1) * v];
        let mx = row
            .iter()
            .map(|x| x.to_f32())
            .fold(f32::NEG_INFINITY, f32::max);
        let mut sum_e = 0.0f64;
        for x in row {
            sum_e += ((x.to_f32() - mx) as f64).exp();
        }
        let log_z = mx as f64 + sum_e.ln();
        let mut ent = 0.0f64;
        for x in row {
            let lp = x.to_f32() as f64 - log_z;
            let p = lp.exp();
            if p > 1e-12 {
                ent -= p * lp;
            }
        }
        sum_ent += ent;
    }
    (sum_ent / (b as f64)) as f32
}

/// Sample one token from a single logit row `[V]` (BF16), returning `(token_id, raw_logprob, raw_entropy)`.
fn sample_from_logits_row(
    row_bf16: &[bf16],
    temperature: f32,
    top_k: usize,
    top_p: f32,
    rng: &mut Xoshiro256PlusPlus,
) -> (i32, f32, f32) {
    let v = row_bf16.len();
    let mut raw = Vec::with_capacity(v);
    let mut max_raw = f32::NEG_INFINITY;
    for &x in row_bf16 {
        let xf = x.to_f32();
        if xf > max_raw {
            max_raw = xf;
        }
        raw.push(xf);
    }

    // Raw distribution for exact logprob and Shannon entropy
    let mut sum_raw = 0.0f64;
    for &xf in &raw {
        sum_raw += ((xf - max_raw) as f64).exp();
    }
    let log_z_raw = max_raw as f64 + sum_raw.ln();
    let mut entropy = 0.0f64;
    for &xf in &raw {
        let lp = xf as f64 - log_z_raw;
        let p = lp.exp();
        if p > 1e-12 {
            entropy -= p * lp;
        }
    }

    if temperature <= 0.0 {
        let mut best_i = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &xf) in raw.iter().enumerate() {
            if xf > best_v {
                best_v = xf;
                best_i = i;
            }
        }
        let lp = (raw[best_i] as f64 - log_z_raw) as f32;
        return (best_i as i32, lp, entropy as f32);
    }

    let inv_temp = 1.0f64 / (temperature as f64);
    let mut scored: Vec<(usize, f64)> = raw
        .iter()
        .enumerate()
        .map(|(i, &xf)| (i, (xf as f64) * inv_temp))
        .collect();

    if top_k > 0 && top_k < v {
        scored.select_nth_unstable_by(top_k - 1, |a, b| {
            b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal)
        });
        scored.truncate(top_k);
    }
    scored.sort_unstable_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

    let mx = scored[0].1;
    let mut probs: Vec<(usize, f64)> = scored.iter().map(|&(i, s)| (i, (s - mx).exp())).collect();
    let sum_p: f64 = probs.iter().map(|(_, p)| *p).sum();
    for (_, p) in &mut probs {
        *p /= sum_p;
    }

    if top_p > 0.0 && top_p < 1.0 {
        let mut cum = 0.0f64;
        let mut keep = 0usize;
        for &(_, p) in &probs {
            cum += p;
            keep += 1;
            if cum >= top_p as f64 {
                break;
            }
        }
        probs.truncate(keep.max(1));
        let renorm: f64 = probs.iter().map(|(_, p)| *p).sum();
        for (_, p) in &mut probs {
            *p /= renorm;
        }
    }

    let u: f64 = rng.r#gen::<f64>();
    let mut acc = 0.0f64;
    let mut chosen = probs[0].0;
    for &(idx, p) in &probs {
        acc += p;
        if u <= acc {
            chosen = idx;
            break;
        }
    }
    let lp = (raw[chosen] as f64 - log_z_raw) as f32;
    (chosen as i32, lp, entropy as f32)
}

impl LoopedTransformer {
    /// Core BF16 KV-cached chunk forward (`t_new >= 1`) writing `[b, V]` last-token logits into `logits_out`.
    #[allow(clippy::too_many_arguments)]
    fn forward_kv_step_into_bf16(
        &self,
        env: &CudaEnv,
        kb: &KernelBank,
        cache: &mut LoopedKvCache,
        tokens: &[i32],
        b: usize,
        t_new: usize,
        k_passes: usize,
        engram_residual: Option<&CudaSlice<bf16>>,
        logits_out: &mut CudaSlice<bf16>,
    ) -> Result<()> {
        if b == 0 || t_new == 0 {
            return Err(anyhow!(
                "forward_kv_step_into_bf16 requires b > 0 and t_new > 0"
            ));
        }
        if b > cache.max_b {
            return Err(anyhow!("batch {b} exceeds cache.max_b {}", cache.max_b));
        }
        if k_passes == 0 || k_passes > cache.k_max {
            return Err(anyhow!(
                "k_passes {k_passes} out of range 1..={}",
                cache.k_max
            ));
        }
        if cache.seq_len + t_new > cache.max_t {
            return Err(anyhow!(
                "KV cache overflow: seq_len({}) + t_new({}) > max_t({})",
                cache.seq_len,
                t_new,
                cache.max_t
            ));
        }
        let n = b * t_new;
        if tokens.len() != n {
            return Err(anyhow!("tokens len {} != b*t_new ({n})", tokens.len()));
        }

        let pos_offset = cache.seq_len;
        let max_t = cache.max_t;
        let d = self.cfg.d_model;
        let v = self.cfg.vocab_size;
        let nd = n * d;
        let loop_res_scale = self.loop_res_scale();
        let b2_idx = self.b2_idx();

        let mut scratch = cache.take_or_alloc_scratch(env, &self.cfg, b, t_new)?;

        // 1. Embedding (+ optional host-RAM Engram conditional-memory residual)
        let tok_d = env.stream.clone_htod(tokens)?;
        {
            let mut h_v = scratch.h.slice_mut(0..nd);
            kb.embedding_fwd_bf16(env, self.embed.bf16_ref()?, &tok_d, &mut h_v, n, d, v)?;
        }
        if let Some(eng) = engram_residual {
            if eng.len() < nd {
                return Err(anyhow!(
                    "engram_residual len {} < b*t_new*d ({nd})",
                    eng.len()
                ));
            }
            {
                let h_ro = scratch.h.slice(0..nd);
                let e_ro = eng.slice(0..nd);
                let mut hn_mut = scratch.h_next.slice_mut(0..nd);
                kb.add_bf16(env, &h_ro, &e_ro, &mut hn_mut, nd)?;
            }
            std::mem::swap(&mut scratch.h, &mut scratch.h_next);
        }

        // 2. Prelude layers (appending to prelude KV cache at pos_offset)
        for (li, layer) in self.prelude.iter().enumerate() {
            {
                let x_ro = scratch.h.slice(0..nd);
                let mut y_mut = scratch.h_next.slice_mut(0..nd);
                layer_forward_kv_bf16(
                    layer,
                    env,
                    kb,
                    &self.cfg,
                    &x_ro,
                    &mut y_mut,
                    &mut scratch.layer,
                    &mut cache.k_prelude[li],
                    &mut cache.v_prelude[li],
                    None,
                    None,
                    b,
                    t_new,
                    max_t,
                    pos_offset,
                    1.0,
                    None,
                )?;
            }
            std::mem::swap(&mut scratch.h, &mut scratch.h_next);
        }

        // Save h_prelude for this chunk and last-token h_prelude into cache.h_prelude_last
        {
            let h_ro = scratch.h.slice(0..nd);
            let mut hp_mut = scratch.h_prelude.slice_mut(0..nd);
            env.stream.memcpy_dtod(&h_ro, &mut hp_mut)?;
            let mut hpl_mut = cache.h_prelude_last.slice_mut(0..b * d);
            kb.slice_last_token_bf16(env, &h_ro, &mut hpl_mut, b, t_new, d)?;
        }

        // Init ma_curr (for Both mode) and zero mb_curr
        if self.cfg.loop_mode == LoopMode::Both
            && let Some(na) = &self.msg_norm_a
        {
            let hp_ro = scratch.h_prelude.slice(0..nd);
            let mut ma_mut = scratch.ma_curr.slice_mut(0..nd);
            let mut inv_r = scratch.layer.inv_r.slice_mut(0..n);
            kb.rmsnorm_fwd_bf16(
                env,
                &hp_ro,
                &na.data,
                &mut ma_mut,
                &mut inv_r,
                n,
                d,
                self.cfg.rms_eps,
            )?;
        }

        // 3. Loop passes 0..k_passes
        let n_loop = self.loop_layers.len();
        for k in 0..k_passes {
            {
                let mut cur_mut = scratch.cur.slice_mut(0..nd);
                match self.cfg.loop_mode {
                    LoopMode::MessageOnly => {
                        let hp_ro = scratch.h_prelude.slice(0..nd);
                        env.stream.memcpy_dtod(&hp_ro, &mut cur_mut)?;
                    }
                    LoopMode::ChainOnly | LoopMode::Both => {
                        let h_ro = scratch.h.slice(0..nd);
                        env.stream.memcpy_dtod(&h_ro, &mut cur_mut)?;
                    }
                }
            }
            let use_msg = k > 0 && self.cfg.loop_mode != LoopMode::ChainOnly;

            for (li, layer) in self.loop_layers.iter().enumerate() {
                let slot = k * n_loop + li;
                {
                    let x_ro = scratch.cur.slice(0..nd);
                    let mut y_mut = scratch.cur_next.slice_mut(0..nd);
                    let ma_v = scratch.ma_curr.slice(0..nd);
                    let mb_v = scratch.mb_curr.slice(0..nd);
                    let msg = if use_msg { Some((&ma_v, &mb_v)) } else { None };
                    layer_forward_kv_bf16(
                        layer,
                        env,
                        kb,
                        &self.cfg,
                        &x_ro,
                        &mut y_mut,
                        &mut scratch.layer,
                        &mut cache.k_loop[slot],
                        &mut cache.v_loop[slot],
                        msg,
                        Some(k),
                        b,
                        t_new,
                        max_t,
                        pos_offset,
                        loop_res_scale,
                        None,
                    )?;
                }
                std::mem::swap(&mut scratch.cur, &mut scratch.cur_next);
                if li == b2_idx && self.cfg.loop_mode == LoopMode::MessageOnly {
                    let c_ro = scratch.cur.slice(0..nd);
                    let mut hb2_mut = scratch.h_b2.slice_mut(0..nd);
                    env.stream.memcpy_dtod(&c_ro, &mut hb2_mut)?;
                }
            }

            if k + 1 < k_passes
                && let (Some(na), Some(nb)) = (&self.msg_norm_a, &self.msg_norm_b)
            {
                let mut inv_r = scratch.layer.inv_r.slice_mut(0..n);
                if self.cfg.loop_mode == LoopMode::MessageOnly {
                    let hb2_ro = scratch.h_b2.slice(0..nd);
                    let mut ma_mut = scratch.ma_curr.slice_mut(0..nd);
                    kb.rmsnorm_fwd_bf16(
                        env,
                        &hb2_ro,
                        &na.data,
                        &mut ma_mut,
                        &mut inv_r,
                        n,
                        d,
                        self.cfg.rms_eps,
                    )?;
                }
                let cur_ro = scratch.cur.slice(0..nd);
                let mut mb_mut = scratch.mb_curr.slice_mut(0..nd);
                kb.rmsnorm_fwd_bf16(
                    env,
                    &cur_ro,
                    &nb.data,
                    &mut mb_mut,
                    &mut inv_r,
                    n,
                    d,
                    self.cfg.rms_eps,
                )?;
            }

            if let Some(wg) = &self.write_gate {
                let cur_ro = scratch.cur.slice(0..nd);
                let mut h_norm = scratch.wg_h_norm.as_mut().unwrap().slice_mut(0..nd);
                let mut inv_r = scratch.layer.inv_r.slice_mut(0..n);
                let mut z = scratch.wg_z.as_mut().unwrap().slice_mut(0..n);
                kb.rmsnorm_fwd_bf16(
                    env,
                    &cur_ro,
                    &wg.norm_w.data,
                    &mut h_norm,
                    &mut inv_r,
                    n,
                    d,
                    self.cfg.rms_eps,
                )?;
                let h_norm_ro = scratch.wg_h_norm.as_ref().unwrap().slice(0..nd);
                env.gemm_bf16(
                    false,
                    false,
                    n,
                    1,
                    d,
                    1.0,
                    &h_norm_ro,
                    wg.proj_w.bf16_ref()?,
                    0.0,
                    &mut z,
                )?;
                kb.add_scalar_bias_bf16(env, &mut z, &wg.proj_b.data, n)?;
                let z_ro = scratch.wg_z.as_ref().unwrap().slice(0..n);
                let h_ro = scratch.h.slice(0..nd);
                let mut hn_mut = scratch.h_next.slice_mut(0..nd);
                kb.write_gate_fwd_bf16(env, &h_ro, &cur_ro, &z_ro, &mut hn_mut, n, d, 1)?;
                std::mem::swap(&mut scratch.h, &mut scratch.h_next);
            } else {
                std::mem::swap(&mut scratch.h, &mut scratch.cur);
            }
        }

        // If prefill ran with k_passes < cache.k_max, mirror last pass KV into remaining passes
        // so subsequent adaptive decoding can safely expand deeper than prefill!
        if pos_offset == 0 && k_passes < cache.k_max {
            let copy_elems = b * cache.h_kv * cache.max_t * cache.dh;
            for kk in k_passes..cache.k_max {
                for li in 0..n_loop {
                    let src_slot = (k_passes - 1) * n_loop + li;
                    let dst_slot = kk * n_loop + li;
                    let (src_k, dst_k) = {
                        let (left, right) = cache.k_loop.split_at_mut(dst_slot);
                        (&left[src_slot], &mut right[0])
                    };
                    let mut dk_v = dst_k.slice_mut(0..copy_elems);
                    env.stream
                        .memcpy_dtod(&src_k.slice(0..copy_elems), &mut dk_v)?;

                    let (src_v, dst_v) = {
                        let (left, right) = cache.v_loop.split_at_mut(dst_slot);
                        (&left[src_slot], &mut right[0])
                    };
                    let mut dv_v = dst_v.slice_mut(0..copy_elems);
                    env.stream
                        .memcpy_dtod(&src_v.slice(0..copy_elems), &mut dv_v)?;
                }
            }
        }

        // 4. Coda layers
        for (li, layer) in self.coda.iter().enumerate() {
            {
                let x_ro = scratch.h.slice(0..nd);
                let mut y_mut = scratch.h_next.slice_mut(0..nd);
                layer_forward_kv_bf16(
                    layer,
                    env,
                    kb,
                    &self.cfg,
                    &x_ro,
                    &mut y_mut,
                    &mut scratch.layer,
                    &mut cache.k_coda[li],
                    &mut cache.v_coda[li],
                    None,
                    None,
                    b,
                    t_new,
                    max_t,
                    pos_offset,
                    1.0,
                    None,
                )?;
            }
            std::mem::swap(&mut scratch.h, &mut scratch.h_next);
        }

        // 5. Final RMSNorm -> slice last token [B, D] -> tied LM head [B, V]
        {
            let h_ro = scratch.h.slice(0..nd);
            let mut yf_mut = scratch.y_final.slice_mut(0..nd);
            let mut inv_r = scratch.layer.inv_r.slice_mut(0..n);
            kb.rmsnorm_fwd_bf16(
                env,
                &h_ro,
                &self.final_norm.data,
                &mut yf_mut,
                &mut inv_r,
                n,
                d,
                self.cfg.rms_eps,
            )?;
        }
        {
            let yf_ro = scratch.y_final.slice(0..nd);
            let mut last_y = cache.last_y_final.slice_mut(0..b * d);
            kb.slice_last_token_bf16(env, &yf_ro, &mut last_y, b, t_new, d)?;
        }
        {
            let last_y_ro = cache.last_y_final.slice(0..b * d);
            let mut l_mut = logits_out.slice_mut(0..b * v);
            env.gemm_bf16(
                false,
                true,
                b,
                v,
                d,
                1.0,
                &last_y_ro,
                self.embed.bf16_ref()?,
                0.0,
                &mut l_mut,
            )?;
        }

        cache.seq_len += t_new;
        cache.cur_b = b;
        cache.scratch = Some(scratch);
        Ok(())
    }

    /// Prefill prompt tokens `[B, T]` into a fresh [`LoopedKvCache`] and return last-token BF16 logits `[B, V]`
    /// (zero full-sequence D2H!).
    #[allow(clippy::too_many_arguments)]
    pub fn prefill_bf16(
        &mut self,
        env: &CudaEnv,
        kb: &KernelBank,
        cache: &mut LoopedKvCache,
        tokens: &[i32],
        b: usize,
        t: usize,
        k_passes: usize,
    ) -> Result<CudaSlice<bf16>> {
        self.prefill_bf16_with_engram(env, kb, cache, tokens, b, t, k_passes, None)
    }

    /// Prefill variant injecting an optional `[B*T, D]` BF16 `HostEngramTable` residual.
    #[allow(clippy::too_many_arguments)]
    pub fn prefill_bf16_with_engram(
        &mut self,
        env: &CudaEnv,
        kb: &KernelBank,
        cache: &mut LoopedKvCache,
        tokens: &[i32],
        b: usize,
        t: usize,
        k_passes: usize,
        engram_residual: Option<&CudaSlice<bf16>>,
    ) -> Result<CudaSlice<bf16>> {
        cache.reset();
        let mut logits = env.alloc_bf16_uninit(b * self.cfg.vocab_size)?;
        self.forward_kv_step_into_bf16(
            env,
            kb,
            cache,
            tokens,
            b,
            t,
            k_passes,
            engram_residual,
            &mut logits,
        )?;
        Ok(logits)
    }

    /// Single-token autoregressive decode step (`t_new = 1`) using offset RoPE + KV cache append + Flash-Decoding.
    /// Returns BF16 logits `[B, V]` mathematically identical to full prefill!
    pub fn decode_step_bf16(
        &mut self,
        env: &CudaEnv,
        kb: &KernelBank,
        cache: &mut LoopedKvCache,
        next_tokens: &[i32],
        b: usize,
        k_passes: usize,
    ) -> Result<CudaSlice<bf16>> {
        let mut logits = env.alloc_bf16_uninit(b * self.cfg.vocab_size)?;
        self.forward_kv_step_into_bf16(
            env,
            kb,
            cache,
            next_tokens,
            b,
            1,
            k_passes,
            None,
            &mut logits,
        )?;
        Ok(logits)
    }

    /// Zero-allocation variant of [`Self::decode_step_bf16`] writing directly into a pre-allocated `[B, V]` buffer.
    #[allow(clippy::too_many_arguments)]
    pub fn decode_step_bf16_into(
        &mut self,
        env: &CudaEnv,
        kb: &KernelBank,
        cache: &mut LoopedKvCache,
        next_tokens: &[i32],
        b: usize,
        k_passes: usize,
        logits_out: &mut CudaSlice<bf16>,
    ) -> Result<()> {
        self.forward_kv_step_into_bf16(
            env,
            kb,
            cache,
            next_tokens,
            b,
            1,
            k_passes,
            None,
            logits_out,
        )
    }

    /// Zero-allocation single-token decode injecting an optional `[B, D]` `HostEngramTable` residual.
    #[allow(clippy::too_many_arguments)]
    pub fn decode_step_bf16_into_with_engram(
        &mut self,
        env: &CudaEnv,
        kb: &KernelBank,
        cache: &mut LoopedKvCache,
        next_tokens: &[i32],
        b: usize,
        k_passes: usize,
        engram_residual: Option<&CudaSlice<bf16>>,
        logits_out: &mut CudaSlice<bf16>,
    ) -> Result<()> {
        self.forward_kv_step_into_bf16(
            env,
            kb,
            cache,
            next_tokens,
            b,
            1,
            k_passes,
            engram_residual,
            logits_out,
        )
    }

    /// Single-token adaptive-depth decode step with live `kl_div_rows_bf16` convergence check,
    /// `PonderTrace` recording, and optional Loop 4 [`PassContinuePolicy`] callback!
    #[allow(clippy::too_many_arguments)]
    pub fn decode_step_adaptive_bf16<P: PassContinuePolicy>(
        &mut self,
        env: &CudaEnv,
        kb: &KernelBank,
        cache: &mut LoopedKvCache,
        next_tokens: &[i32],
        b: usize,
        k_min: usize,
        k_max: usize,
        kl_exit_threshold: f32,
        policy: Option<&mut P>,
    ) -> Result<(CudaSlice<bf16>, PonderTrace)> {
        self.decode_step_adaptive_bf16_with_engram(
            env,
            kb,
            cache,
            next_tokens,
            b,
            k_min,
            k_max,
            kl_exit_threshold,
            policy,
            None,
        )
    }

    /// Adaptive-depth decode step injecting an optional `[B, D]` `HostEngramTable` residual.
    #[allow(clippy::too_many_arguments)]
    pub fn decode_step_adaptive_bf16_with_engram<P: PassContinuePolicy>(
        &mut self,
        env: &CudaEnv,
        kb: &KernelBank,
        cache: &mut LoopedKvCache,
        next_tokens: &[i32],
        b: usize,
        k_min: usize,
        k_max: usize,
        kl_exit_threshold: f32,
        policy: Option<&mut P>,
        engram_residual: Option<&CudaSlice<bf16>>,
    ) -> Result<(CudaSlice<bf16>, PonderTrace)> {
        let (logits, trace, _) = self.decode_step_adaptive_bf16_inner(
            env,
            kb,
            cache,
            next_tokens,
            b,
            k_min,
            k_max,
            kl_exit_threshold,
            policy,
            None,
            engram_residual,
        )?;
        Ok((logits, trace))
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_step_adaptive_bf16_inner<P: PassContinuePolicy>(
        &mut self,
        env: &CudaEnv,
        kb: &KernelBank,
        cache: &mut LoopedKvCache,
        next_tokens: &[i32],
        b: usize,
        k_min: usize,
        k_max: usize,
        kl_exit_threshold: f32,
        mut policy: Option<&mut P>,
        capture_early_pass_1based: Option<usize>,
        engram_residual: Option<&CudaSlice<bf16>>,
    ) -> Result<(CudaSlice<bf16>, PonderTrace, Option<Vec<bf16>>)> {
        if b == 0 || b > cache.max_b {
            return Err(anyhow!(
                "invalid batch size {b} for cache.max_b {}",
                cache.max_b
            ));
        }
        if k_max == 0 || k_max > cache.k_max {
            return Err(anyhow!("k_max {k_max} out of range 1..={}", cache.k_max));
        }
        if cache.seq_len + 1 > cache.max_t {
            return Err(anyhow!(
                "KV cache overflow in adaptive decode: seq_len({}) + 1 > max_t({})",
                cache.seq_len,
                cache.max_t
            ));
        }
        if next_tokens.len() != b {
            return Err(anyhow!("next_tokens len {} != b ({b})", next_tokens.len()));
        }

        let k_min = k_min.clamp(1, k_max);
        let pos_offset = cache.seq_len;
        let max_t = cache.max_t;
        let d = self.cfg.d_model;
        let v = self.cfg.vocab_size;
        let nd = b * d;
        let loop_res_scale = self.loop_res_scale();
        let b2_idx = self.b2_idx();
        let n_loop = self.loop_layers.len();

        let mut scratch = cache.take_or_alloc_scratch(env, &self.cfg, b, 1)?;

        // 1. Embedding + Prelude at pos_offset (+ optional host-RAM Engram residual)
        let tok_d = env.stream.clone_htod(next_tokens)?;
        {
            let mut h_v = scratch.h.slice_mut(0..nd);
            kb.embedding_fwd_bf16(env, self.embed.bf16_ref()?, &tok_d, &mut h_v, b, d, v)?;
        }
        if let Some(eng) = engram_residual {
            if eng.len() < nd {
                return Err(anyhow!("engram_residual len {} < b*d ({nd})", eng.len()));
            }
            {
                let h_ro = scratch.h.slice(0..nd);
                let e_ro = eng.slice(0..nd);
                let mut hn_mut = scratch.h_next.slice_mut(0..nd);
                kb.add_bf16(env, &h_ro, &e_ro, &mut hn_mut, nd)?;
            }
            std::mem::swap(&mut scratch.h, &mut scratch.h_next);
        }
        for (li, layer) in self.prelude.iter().enumerate() {
            {
                let x_ro = scratch.h.slice(0..nd);
                let mut y_mut = scratch.h_next.slice_mut(0..nd);
                layer_forward_kv_bf16(
                    layer,
                    env,
                    kb,
                    &self.cfg,
                    &x_ro,
                    &mut y_mut,
                    &mut scratch.layer,
                    &mut cache.k_prelude[li],
                    &mut cache.v_prelude[li],
                    None,
                    None,
                    b,
                    1,
                    max_t,
                    pos_offset,
                    1.0,
                    None,
                )?;
            }
            std::mem::swap(&mut scratch.h, &mut scratch.h_next);
        }
        {
            let h_ro = scratch.h.slice(0..nd);
            let mut hp_mut = scratch.h_prelude.slice_mut(0..nd);
            let mut hpl_mut = cache.h_prelude_last.slice_mut(0..nd);
            env.stream.memcpy_dtod(&h_ro, &mut hp_mut)?;
            env.stream.memcpy_dtod(&h_ro, &mut hpl_mut)?;
        }
        if self.cfg.loop_mode == LoopMode::Both
            && let Some(na) = &self.msg_norm_a
        {
            let hp_ro = scratch.h_prelude.slice(0..nd);
            let mut ma_mut = scratch.ma_curr.slice_mut(0..nd);
            let mut inv_r = scratch.layer.inv_r.slice_mut(0..b);
            kb.rmsnorm_fwd_bf16(
                env,
                &hp_ro,
                &na.data,
                &mut ma_mut,
                &mut inv_r,
                b,
                d,
                self.cfg.rms_eps,
            )?;
        }

        let mut trace = PonderTrace::new();
        let mut have_prev_logits = false;
        let mut cur_logits_in_a = true;
        let mut exited_k_0based = k_max - 1;
        let eval_start_1based = k_min.saturating_sub(1).max(1);
        let mut captured_early_logits: Option<Vec<bf16>> = None;

        // 2. Adaptive loop passes
        for k in 0..k_max {
            let pass_k_1based = k + 1;
            {
                let mut cur_mut = scratch.cur.slice_mut(0..nd);
                match self.cfg.loop_mode {
                    LoopMode::MessageOnly => env
                        .stream
                        .memcpy_dtod(&scratch.h_prelude.slice(0..nd), &mut cur_mut)?,
                    LoopMode::ChainOnly | LoopMode::Both => env
                        .stream
                        .memcpy_dtod(&scratch.h.slice(0..nd), &mut cur_mut)?,
                }
            }
            let use_msg = k > 0 && self.cfg.loop_mode != LoopMode::ChainOnly;

            for (li, layer) in self.loop_layers.iter().enumerate() {
                let slot = k * n_loop + li;
                {
                    let x_ro = scratch.cur.slice(0..nd);
                    let mut y_mut = scratch.cur_next.slice_mut(0..nd);
                    let ma_v = scratch.ma_curr.slice(0..nd);
                    let mb_v = scratch.mb_curr.slice(0..nd);
                    let msg = if use_msg { Some((&ma_v, &mb_v)) } else { None };
                    layer_forward_kv_bf16(
                        layer,
                        env,
                        kb,
                        &self.cfg,
                        &x_ro,
                        &mut y_mut,
                        &mut scratch.layer,
                        &mut cache.k_loop[slot],
                        &mut cache.v_loop[slot],
                        msg,
                        Some(k),
                        b,
                        1,
                        max_t,
                        pos_offset,
                        loop_res_scale,
                        Some(li),
                    )?;
                }
                std::mem::swap(&mut scratch.cur, &mut scratch.cur_next);
                if li == b2_idx && self.cfg.loop_mode == LoopMode::MessageOnly {
                    let c_ro = scratch.cur.slice(0..nd);
                    let mut hb2_mut = scratch.h_b2.slice_mut(0..nd);
                    env.stream.memcpy_dtod(&c_ro, &mut hb2_mut)?;
                }
            }

            if k + 1 < k_max
                && let (Some(na), Some(nb)) = (&self.msg_norm_a, &self.msg_norm_b)
            {
                let mut inv_r = scratch.layer.inv_r.slice_mut(0..b);
                if self.cfg.loop_mode == LoopMode::MessageOnly {
                    let hb2_ro = scratch.h_b2.slice(0..nd);
                    let mut ma_mut = scratch.ma_curr.slice_mut(0..nd);
                    kb.rmsnorm_fwd_bf16(
                        env,
                        &hb2_ro,
                        &na.data,
                        &mut ma_mut,
                        &mut inv_r,
                        b,
                        d,
                        self.cfg.rms_eps,
                    )?;
                }
                let cur_ro = scratch.cur.slice(0..nd);
                let mut mb_mut = scratch.mb_curr.slice_mut(0..nd);
                kb.rmsnorm_fwd_bf16(
                    env,
                    &cur_ro,
                    &nb.data,
                    &mut mb_mut,
                    &mut inv_r,
                    b,
                    d,
                    self.cfg.rms_eps,
                )?;
            }

            if let Some(wg) = &self.write_gate {
                let cur_ro = scratch.cur.slice(0..nd);
                let mut h_norm = scratch.wg_h_norm.as_mut().unwrap().slice_mut(0..nd);
                let mut inv_r = scratch.layer.inv_r.slice_mut(0..b);
                let mut z = scratch.wg_z.as_mut().unwrap().slice_mut(0..b);
                kb.rmsnorm_fwd_bf16(
                    env,
                    &cur_ro,
                    &wg.norm_w.data,
                    &mut h_norm,
                    &mut inv_r,
                    b,
                    d,
                    self.cfg.rms_eps,
                )?;
                let h_norm_ro = scratch.wg_h_norm.as_ref().unwrap().slice(0..nd);
                env.gemm_bf16(
                    false,
                    false,
                    b,
                    1,
                    d,
                    1.0,
                    &h_norm_ro,
                    wg.proj_w.bf16_ref()?,
                    0.0,
                    &mut z,
                )?;
                kb.add_scalar_bias_bf16(env, &mut z, &wg.proj_b.data, b)?;
                let z_ro = scratch.wg_z.as_ref().unwrap().slice(0..b);
                let h_ro = scratch.h.slice(0..nd);
                let mut hn_mut = scratch.h_next.slice_mut(0..nd);
                kb.write_gate_fwd_bf16(env, &h_ro, &cur_ro, &z_ro, &mut hn_mut, b, d, 1)?;
                std::mem::swap(&mut scratch.h, &mut scratch.h_next);
            } else {
                std::mem::swap(&mut scratch.h, &mut scratch.cur);
            }

            // Evaluate tentative coda + LM head logits once we reach eval_start_1based, k_max,
            // or the requested LoopCD early-pass capture point.
            let is_loopcd_capture = capture_early_pass_1based == Some(pass_k_1based);
            let need_eval = if capture_early_pass_1based.is_some() && k_min == k_max {
                is_loopcd_capture || pass_k_1based == k_max
            } else {
                pass_k_1based >= eval_start_1based || pass_k_1based == k_max || is_loopcd_capture
            };
            if !need_eval {
                continue;
            }

            // Copy scratch.h -> scratch.coda_h and run coda at pos_offset (overwrites tentative coda KV slot cleanly)
            {
                let h_ro = scratch.h.slice(0..nd);
                let mut ch_mut = scratch.coda_h.slice_mut(0..nd);
                env.stream.memcpy_dtod(&h_ro, &mut ch_mut)?;
            }
            for (li, layer) in self.coda.iter().enumerate() {
                {
                    let x_ro = scratch.coda_h.slice(0..nd);
                    let mut y_mut = scratch.coda_next.slice_mut(0..nd);
                    layer_forward_kv_bf16(
                        layer,
                        env,
                        kb,
                        &self.cfg,
                        &x_ro,
                        &mut y_mut,
                        &mut scratch.layer,
                        &mut cache.k_coda[li],
                        &mut cache.v_coda[li],
                        None,
                        None,
                        b,
                        1,
                        max_t,
                        pos_offset,
                        1.0,
                        None,
                    )?;
                }
                std::mem::swap(&mut scratch.coda_h, &mut scratch.coda_next);
            }
            {
                let ch_ro = scratch.coda_h.slice(0..nd);
                let mut yf_mut = scratch.y_final.slice_mut(0..nd);
                let mut inv_r = scratch.layer.inv_r.slice_mut(0..b);
                kb.rmsnorm_fwd_bf16(
                    env,
                    &ch_ro,
                    &self.final_norm.data,
                    &mut yf_mut,
                    &mut inv_r,
                    b,
                    d,
                    self.cfg.rms_eps,
                )?;
            }
            {
                let yf_ro = scratch.y_final.slice(0..nd);
                let mut target_logits = if cur_logits_in_a {
                    scratch.logits_a.slice_mut(0..b * v)
                } else {
                    scratch.logits_b.slice_mut(0..b * v)
                };
                env.gemm_bf16(
                    false,
                    true,
                    b,
                    v,
                    d,
                    1.0,
                    &yf_ro,
                    self.embed.bf16_ref()?,
                    0.0,
                    &mut target_logits,
                )?;
            }

            if is_loopcd_capture {
                let cap_l = if cur_logits_in_a {
                    scratch.logits_a.slice(0..b * v)
                } else {
                    scratch.logits_b.slice(0..b * v)
                };
                captured_early_logits = Some(env.stream.clone_dtoh(&cap_l)?);
            }

            if have_prev_logits {
                let (cur_l, prev_l) = if cur_logits_in_a {
                    (
                        scratch.logits_a.slice(0..b * v),
                        scratch.logits_b.slice(0..b * v),
                    )
                } else {
                    (
                        scratch.logits_b.slice(0..b * v),
                        scratch.logits_a.slice(0..b * v),
                    )
                };
                let mut kl_v = scratch.kl_buf.slice_mut(0..b);
                kb.kl_div_rows_bf16(env, &cur_l, &prev_l, &mut kl_v, b, v)?;
                let kl_host = env.stream.clone_dtoh(&scratch.kl_buf.slice(0..b))?;
                let mean_kl = (kl_host.iter().map(|&x| x as f64).sum::<f64>() / (b as f64)) as f32;

                let logits_host = env.stream.clone_dtoh(&cur_l)?;
                let mean_ent = compute_mean_entropy_from_bf16(&logits_host, b, v);

                trace.pass_kls.push(mean_kl);
                trace.pass_entropies.push(mean_ent);

                if pass_k_1based == k_max {
                    exited_k_0based = k;
                    trace.exited_at = k_max;
                    trace.hit_k_max_without_change = mean_kl < kl_exit_threshold;
                    break;
                }

                if pass_k_1based >= k_min {
                    let should_continue = if let Some(pol) = policy.as_deref_mut() {
                        let kl_milli = (mean_kl.clamp(0.0, 1e6) * 1000.0).round() as u32;
                        let ent_milli = (mean_ent.clamp(0.0, 1e6) * 1000.0).round() as u32;
                        pol.should_continue_pass(pass_k_1based, kl_milli, ent_milli, k_max)
                    } else {
                        mean_kl >= kl_exit_threshold
                    };
                    if !should_continue {
                        exited_k_0based = k;
                        trace.exited_at = pass_k_1based;
                        trace.hit_k_max_without_change = false;
                        break;
                    }
                }
            } else if pass_k_1based == k_max {
                exited_k_0based = k;
                trace.exited_at = k_max;
                trace.hit_k_max_without_change = false;
                break;
            }

            have_prev_logits = true;
            cur_logits_in_a = !cur_logits_in_a;
        }

        // Carry converged pass KV into any skipped higher passes (exited_k_0based + 1 .. k_max)
        // at `pos_offset` so future tokens thinking deeper never attend to uninitialized zeros!
        let kv_d = self.cfg.kv_dim();
        let hkv = self.cfg.n_kv_heads;
        let dh = self.cfg.head_dim();
        if exited_k_0based + 1 < k_max {
            for kk in (exited_k_0based + 1)..k_max {
                for li in 0..n_loop {
                    let slot = kk * n_loop + li;
                    let k_src = scratch.layer.last_k_rot[li].slice(0..b * kv_d);
                    let v_src = scratch.layer.last_v[li].slice(0..b * kv_d);
                    kb.kv_cache_append_bf16(
                        env,
                        &k_src,
                        &mut cache.k_loop[slot],
                        b,
                        1,
                        hkv,
                        max_t,
                        dh,
                        pos_offset,
                    )?;
                    kb.kv_cache_append_bf16(
                        env,
                        &v_src,
                        &mut cache.v_loop[slot],
                        b,
                        1,
                        hkv,
                        max_t,
                        dh,
                        pos_offset,
                    )?;
                }
            }
        }

        // Copy final last_y_final and return final logits [B, V]
        {
            let yf_ro = scratch.y_final.slice(0..nd);
            let mut last_y = cache.last_y_final.slice_mut(0..nd);
            env.stream.memcpy_dtod(&yf_ro, &mut last_y)?;
        }
        let mut out_logits = env.alloc_bf16_uninit(b * v)?;
        {
            // Note: on break, `cur_logits_in_a` points to the buffer we JUST wrote!
            let final_l = if cur_logits_in_a {
                scratch.logits_a.slice(0..b * v)
            } else {
                scratch.logits_b.slice(0..b * v)
            };
            env.stream.memcpy_dtod(&final_l, &mut out_logits)?;
        }

        cache.seq_len += 1;
        cache.cur_b = b;
        cache.scratch = Some(scratch);
        Ok((out_logits, trace, captured_early_logits))
    }
}

/// Configuration for **LoopCD** (Loop-wise Contrastive Decoding, Apple/UIUC `arXiv:2610.02185`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LoopCdConfig {
    /// Contrastive logit guidance weight `alpha` (`0.0` disables LoopCD-Logits; typical `0.25..0.6`).
    pub alpha: f32,
    /// 1-based earlier loop pass used as the weak predictor (`1..k_final`, `0` = `k_final / 2`).
    pub early_pass: usize,
    /// Adaptive plausibility cutoff `beta` (`p_final >= beta * max p_final`, typical `0.1`).
    pub beta_plausibility: f32,
}

impl Default for LoopCdConfig {
    fn default() -> Self {
        Self {
            alpha: 0.0,
            early_pass: 0,
            beta_plausibility: 0.1,
        }
    }
}

impl LoopCdConfig {
    #[inline]
    pub fn is_enabled(&self) -> bool {
        self.alpha > 0.0
    }

    #[inline]
    pub fn resolved_early_pass(&self, k_final: usize) -> usize {
        if k_final <= 1 {
            return 1;
        }
        let target = if self.early_pass == 0 {
            (k_final / 2).max(1)
        } else {
            self.early_pass
        };
        target.clamp(1, k_final - 1)
    }
}

impl LoopedTransformer {
    /// Single-token **LoopCD-Logits** decode step (`arXiv:2610.02185`): evaluates the shared coda
    /// and tied LM head at `early_pass` (weak predictor) and `k_final` (strong predictor), then
    /// contrasts them with adaptive plausibility truncation `beta_plausibility`.
    /// Returns host BF16 guided logits `[b * V]`.
    #[allow(clippy::too_many_arguments)]
    pub fn decode_step_loopcd_bf16(
        &mut self,
        env: &CudaEnv,
        kb: &KernelBank,
        cache: &mut LoopedKvCache,
        next_tokens: &[i32],
        b: usize,
        k_final: usize,
        cd: LoopCdConfig,
    ) -> Result<Vec<bf16>> {
        self.decode_step_loopcd_bf16_with_engram(env, kb, cache, next_tokens, b, k_final, cd, None)
    }

    /// LoopCD-Logits decode step injecting an optional `[B, D]` `HostEngramTable` residual.
    #[allow(clippy::too_many_arguments)]
    pub fn decode_step_loopcd_bf16_with_engram(
        &mut self,
        env: &CudaEnv,
        kb: &KernelBank,
        cache: &mut LoopedKvCache,
        next_tokens: &[i32],
        b: usize,
        k_final: usize,
        cd: LoopCdConfig,
        engram_residual: Option<&CudaSlice<bf16>>,
    ) -> Result<Vec<bf16>> {
        let v = self.cfg.vocab_size;
        if !cd.is_enabled() || k_final <= 1 {
            let mut out = env.alloc_bf16_uninit(b * v)?;
            self.decode_step_bf16_into_with_engram(
                env,
                kb,
                cache,
                next_tokens,
                b,
                k_final,
                engram_residual,
                &mut out,
            )?;
            return Ok(env.stream.clone_dtoh(&out)?);
        }
        let early_1based = cd.resolved_early_pass(k_final);
        let (final_dev, _trace, early_opt) = self
            .decode_step_adaptive_bf16_inner::<marrow_loop::KlExitPolicy>(
                env,
                kb,
                cache,
                next_tokens,
                b,
                k_final,
                k_final,
                0.0,
                None,
                Some(early_1based),
                engram_residual,
            )?;
        let final_host = env.stream.clone_dtoh(&final_dev)?;
        let Some(early_host) = early_opt else {
            return Ok(final_host);
        };
        let mut guided = Vec::with_capacity(b * v);
        for bi in 0..b {
            let f_row = &final_host[bi * v..(bi + 1) * v];
            let e_row = &early_host[bi * v..(bi + 1) * v];
            guided.extend_from_slice(&crate::sampling::apply_loopcd_logits(
                f_row,
                e_row,
                cd.alpha,
                cd.beta_plausibility,
            ));
        }
        Ok(guided)
    }

    /// High-level batched autoregressive generator using exact `LoopedKvCache` and optional adaptive KL-exit.
    pub fn generate_batch_bf16(
        &mut self,
        env: &CudaEnv,
        kb: &KernelBank,
        prompts: &[Vec<i32>],
        gen_cfg: &GenerationConfig,
    ) -> Result<Vec<GeneratedRollout>> {
        let mut no_policy: Option<fn(usize, u32, u32, usize) -> bool> = None;
        self.generate_batch_bf16_with_policy(env, kb, prompts, gen_cfg, no_policy.as_mut())
    }

    /// Batched autoregressive generator with optional pluggable Loop 4 [`PassContinuePolicy`] callback.
    pub fn generate_batch_bf16_with_policy<P: PassContinuePolicy>(
        &mut self,
        env: &CudaEnv,
        kb: &KernelBank,
        prompts: &[Vec<i32>],
        gen_cfg: &GenerationConfig,
        mut policy: Option<&mut P>,
    ) -> Result<Vec<GeneratedRollout>> {
        if prompts.is_empty() {
            return Ok(Vec::new());
        }
        let all_equal_len = prompts.iter().all(|p| p.len() == prompts[0].len());
        if !all_equal_len {
            // Preserve exact RoPE positions for ragged prompts by generating per-prompt with distinct derived seeds
            let mut results = Vec::with_capacity(prompts.len());
            for (idx, p) in prompts.iter().enumerate() {
                let mut sub_cfg = gen_cfg.clone();
                sub_cfg.seed = gen_cfg
                    .seed
                    .wrapping_add((idx as u64).wrapping_mul(0x9E3779B97F4A7C15));
                let mut one = self.generate_batch_bf16_with_policy(
                    env,
                    kb,
                    std::slice::from_ref(p),
                    &sub_cfg,
                    policy.as_deref_mut(),
                )?;
                results.push(one.remove(0));
            }
            return Ok(results);
        }

        let b = prompts.len();
        let prompt_len = prompts[0].len();
        if prompt_len == 0 {
            return Err(anyhow!("generate_batch_bf16 requires non-empty prompts"));
        }
        let k_max = gen_cfg.k_passes.max(1);
        let max_t = prompt_len + gen_cfg.max_new_tokens + 1;
        let d = self.cfg.d_model;
        let v = self.cfg.vocab_size;

        let mut cache = LoopedKvCache::new(env, &self.cfg, b, max_t, k_max)?;
        let mut flat_prompt = Vec::with_capacity(b * prompt_len);
        for p in prompts {
            flat_prompt.extend_from_slice(p);
        }

        let mut rng = Xoshiro256PlusPlus::seed_from_u64(gen_cfg.seed);
        let mut rollouts: Vec<GeneratedRollout> = (0..b)
            .map(|_| GeneratedRollout {
                tokens: Vec::with_capacity(gen_cfg.max_new_tokens),
                logprobs: Vec::with_capacity(gen_cfg.max_new_tokens),
                entropies: Vec::with_capacity(gen_cfg.max_new_tokens),
                k_used_per_token: Vec::with_capacity(gen_cfg.max_new_tokens),
                last_hidden_state: vec![0.0f32; d],
            })
            .collect();
        let mut finished = vec![false; b];

        // Prefill prompt -> logits for first generated token
        let first_logits_dev =
            self.prefill_bf16(env, kb, &mut cache, &flat_prompt, b, prompt_len, k_max)?;
        let mut logits_host = env.stream.clone_dtoh(&first_logits_dev)?;
        let mut last_y_host = env.stream.clone_dtoh(&cache.last_y_final.slice(0..b * d))?;
        for bi in 0..b {
            rollouts[bi].last_hidden_state = last_y_host[bi * d..(bi + 1) * d]
                .iter()
                .map(|x| x.to_f32())
                .collect();
        }

        let mut next_tokens = vec![0i32; b];
        let mut last_k_used = k_max;
        let mut reusable_logits = env.alloc_bf16_uninit(b * v)?;

        for step_idx in 0..gen_cfg.max_new_tokens {
            let mut all_done = true;
            for bi in 0..b {
                if finished[bi] {
                    continue;
                }
                let row = &logits_host[bi * v..(bi + 1) * v];
                let (tok, lp, ent) = sample_from_logits_row(
                    row,
                    gen_cfg.temperature,
                    gen_cfg.top_k,
                    gen_cfg.top_p,
                    &mut rng,
                );
                rollouts[bi].tokens.push(tok);
                rollouts[bi].logprobs.push(lp);
                rollouts[bi].entropies.push(ent);
                rollouts[bi].k_used_per_token.push(last_k_used);
                rollouts[bi].last_hidden_state = last_y_host[bi * d..(bi + 1) * d]
                    .iter()
                    .map(|x| x.to_f32())
                    .collect();
                next_tokens[bi] = tok;
                if gen_cfg.stop_tokens.contains(&tok) {
                    finished[bi] = true;
                } else {
                    all_done = false;
                }
            }
            if all_done || step_idx + 1 == gen_cfg.max_new_tokens {
                break;
            }

            if let Some(k_min) = gen_cfg.k_min_adaptive {
                let (l_dev, trace) = self.decode_step_adaptive_bf16(
                    env,
                    kb,
                    &mut cache,
                    &next_tokens,
                    b,
                    k_min,
                    k_max,
                    gen_cfg.kl_exit_threshold,
                    policy.as_deref_mut(),
                )?;
                last_k_used = trace.exited_at.max(1);
                logits_host = env.stream.clone_dtoh(&l_dev)?;
            } else {
                self.decode_step_bf16_into(
                    env,
                    kb,
                    &mut cache,
                    &next_tokens,
                    b,
                    k_max,
                    &mut reusable_logits,
                )?;
                last_k_used = k_max;
                logits_host = env.stream.clone_dtoh(&reusable_logits)?;
            }
            last_y_host = env.stream.clone_dtoh(&cache.last_y_final.slice(0..b * d))?;
        }

        // Capture final hidden state for any unfinished rollouts after their last generated token
        for bi in 0..b {
            if !finished[bi] && !rollouts[bi].tokens.is_empty() {
                rollouts[bi].last_hidden_state = last_y_host[bi * d..(bi + 1) * d]
                    .iter()
                    .map(|x| x.to_f32())
                    .collect();
            }
        }

        Ok(rollouts)
    }
}
