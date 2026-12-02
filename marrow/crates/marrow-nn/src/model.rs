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

pub struct ReadGateParams {
    pub gate: Param, // [D], init 0.0 (strictly closed at init!)
    pub wa: Param,   // [D], init 0.5
    pub wb: Param,   // [D], init 0.5
}

impl ReadGateParams {
    fn new(env: &CudaEnv, prefix: &str, d: usize) -> Result<Self> {
        Ok(Self {
            gate: Param::zeros(env, format!("{prefix}.gate"), vec![d], false, 1.0)?,
            wa: Param::constant(env, format!("{prefix}.wa"), vec![d], 0.5, false, 1.0)?,
            wb: Param::constant(env, format!("{prefix}.wb"), vec![d], 0.5, false, 1.0)?,
        })
    }

    fn params<'a>(&'a self, out: &mut Vec<&'a Param>) {
        out.push(&self.gate);
        out.push(&self.wa);
        out.push(&self.wb);
    }

    fn params_mut<'a>(&'a mut self, out: &mut Vec<&'a mut Param>) {
        out.push(&mut self.gate);
        out.push(&mut self.wa);
        out.push(&mut self.wb);
    }
}

pub struct LoraPair {
    pub a: Param, // [d_in, r]
    pub b: Param, // [r, d_out], init 0.0 so LoRA starts as exact identity
}

impl LoraPair {
    fn new(
        env: &CudaEnv,
        rng: &mut Xoshiro256PlusPlus,
        prefix: &str,
        d_in: usize,
        r: usize,
        d_out: usize,
        with_bf16: bool,
    ) -> Result<Self> {
        let std = (1.0 / (d_in as f64)).sqrt();
        Ok(Self {
            a: Param::trunc_normal_opt(
                env,
                rng,
                format!("{prefix}.a"),
                vec![d_in, r],
                std,
                true,
                2.0,
                with_bf16,
                true,
            )?,
            b: Param::zeros_opt(
                env,
                format!("{prefix}.b"),
                vec![r, d_out],
                true,
                2.0,
                with_bf16,
                true,
            )?,
        })
    }

    fn params<'a>(&'a self, out: &mut Vec<&'a Param>) {
        out.push(&self.a);
        out.push(&self.b);
    }

    fn params_mut<'a>(&'a mut self, out: &mut Vec<&'a mut Param>) {
        out.push(&mut self.a);
        out.push(&mut self.b);
    }
}

pub struct LayerLora {
    pub q: LoraPair,
    pub k: LoraPair,
    pub v: LoraPair,
    pub o: LoraPair,
    pub gate: LoraPair,
    pub up: LoraPair,
    pub down: LoraPair,
}

impl LayerLora {
    fn new(
        env: &CudaEnv,
        rng: &mut Xoshiro256PlusPlus,
        prefix: &str,
        d: usize,
        kv_d: usize,
        d_ff: usize,
        r: usize,
        with_bf16: bool,
    ) -> Result<Self> {
        Ok(Self {
            q: LoraPair::new(env, rng, &format!("{prefix}.q"), d, r, d, with_bf16)?,
            k: LoraPair::new(env, rng, &format!("{prefix}.k"), d, r, kv_d, with_bf16)?,
            v: LoraPair::new(env, rng, &format!("{prefix}.v"), d, r, kv_d, with_bf16)?,
            o: LoraPair::new(env, rng, &format!("{prefix}.o"), d, r, d, with_bf16)?,
            gate: LoraPair::new(env, rng, &format!("{prefix}.gate"), d, r, d_ff, with_bf16)?,
            up: LoraPair::new(env, rng, &format!("{prefix}.up"), d, r, d_ff, with_bf16)?,
            down: LoraPair::new(env, rng, &format!("{prefix}.down"), d_ff, r, d, with_bf16)?,
        })
    }

    fn params<'a>(&'a self, out: &mut Vec<&'a Param>) {
        self.q.params(out);
        self.k.params(out);
        self.v.params(out);
        self.o.params(out);
        self.gate.params(out);
        self.up.params(out);
        self.down.params(out);
    }

    fn params_mut<'a>(&'a mut self, out: &mut Vec<&'a mut Param>) {
        self.q.params_mut(out);
        self.k.params_mut(out);
        self.v.params_mut(out);
        self.o.params_mut(out);
        self.gate.params_mut(out);
        self.up.params_mut(out);
        self.down.params_mut(out);
    }
}

pub struct TransformerLayer {
    pub n1: Param,
    pub n2: Param,
    pub n3: Param,
    pub n4: Param,
    pub w_q: Param,
    pub w_k: Param,
    pub w_v: Param,
    pub w_o: Param,
    pub w_gate: Param,
    pub w_up: Param,
    pub w_down: Param,
    pub read_gates: Option<[ReadGateParams; 4]>, // [Q, K, V, FFN-in]
    pub pass_loras: Vec<LayerLora>,
    pub task_lora: Option<LayerLora>,
}

struct LayerCache {
    x_in: CudaSlice<f32>,
    inv_r1: CudaSlice<f32>,
    x_n1: CudaSlice<f32>,
    x_q_in: Option<CudaSlice<f32>>,
    x_k_in: Option<CudaSlice<f32>>,
    x_v_in: Option<CudaSlice<f32>>,
    q_rot: CudaSlice<f32>,
    k_rot: CudaSlice<f32>,
    v: CudaSlice<f32>,
    attn_raw: CudaSlice<f32>,
    z1: CudaSlice<f32>,
    inv_r2: CudaSlice<f32>,
    x_mid: CudaSlice<f32>,
    inv_r3: CudaSlice<f32>,
    x_n3: CudaSlice<f32>,
    x_ffn_in: Option<CudaSlice<f32>>,
    u: CudaSlice<f32>,
    v_ff: CudaSlice<f32>,
    swig: CudaSlice<f32>,
    z2: CudaSlice<f32>,
    inv_r4: CudaSlice<f32>,
    lora_tmps: Option<[CudaSlice<f32>; 7]>,
    task_lora_tmps: Option<[CudaSlice<f32>; 7]>,
    prefix_attn_mean: f32,
}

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

/// Helper: BF16 linear backward respecting `Param::is_trainable()` (skips dW GEMM when frozen!).
#[allow(clippy::too_many_arguments)]
fn linear_bwd_bf16<X: DevicePtr<bf16>, DY: DevicePtr<bf16>, DX: DevicePtrMut<bf16>>(
    env: &CudaEnv,
    x: &X,
    dy: &DY,
    w: &mut Param,
    dx: &mut DX,
    n: usize,
    d_in: usize,
    d_out: usize,
    beta_dx: f32,
) -> Result<()> {
    if w.is_trainable() {
        if let Some(ref mut dw) = w.grad {
            env.gemm_bf16_to_f32(true, false, d_in, d_out, n, 1.0, x, dy, 1.0, dw)?;
        }
    }
    let w_bf16 = w.bf16_ref()?;
    env.gemm_bf16(false, true, n, d_in, d_out, 1.0, dy, w_bf16, beta_dx, dx)
}

/// Helper: BF16 LoRA backward respecting `Param::is_trainable()` on both `a` and `b`.
#[allow(clippy::too_many_arguments)]
fn lora_bwd_bf16_param<
    DY: DevicePtr<bf16>,
    X: DevicePtr<bf16>,
    TR: DevicePtr<bf16>,
    DTR: DevicePtrMut<bf16> + DevicePtr<bf16>,
    DX: DevicePtrMut<bf16>,
>(
    env: &CudaEnv,
    bank: &KernelBank,
    dy: &DY,
    x: &X,
    pair: &mut LoraPair,
    tmp_r: &TR,
    dtmp_r: &mut DTR,
    dx: &mut DX,
    n: usize,
    d_in: usize,
    r: usize,
    d_out: usize,
    scale: f32,
) -> Result<()> {
    let a_train = pair.a.is_trainable() && pair.a.grad.is_some();
    let b_train = pair.b.is_trainable() && pair.b.grad.is_some();
    if a_train && b_train {
        let a_bf = pair
            .a
            .data_bf16
            .as_ref()
            .ok_or_else(|| anyhow!("missing a bf16"))?;
        let b_bf = pair
            .b
            .data_bf16
            .as_ref()
            .ok_or_else(|| anyhow!("missing b bf16"))?;
        let da = pair.a.grad.as_mut().unwrap();
        let db = pair.b.grad.as_mut().unwrap();
        bank.lora_bwd_bf16(
            env, dy, x, a_bf, b_bf, tmp_r, dtmp_r, dx, da, db, n, d_in, r, d_out, scale,
        )
    } else {
        if b_train {
            let db = pair.b.grad.as_mut().unwrap();
            env.gemm_bf16_to_f32(true, false, r, d_out, n, scale, tmp_r, dy, 1.0, db)?;
        }
        let b_bf = pair.b.bf16_ref()?;
        env.gemm_bf16(false, true, n, r, d_out, scale, dy, b_bf, 0.0, dtmp_r)?;
        if a_train {
            let da = pair.a.grad.as_mut().unwrap();
            env.gemm_bf16_to_f32(true, false, d_in, r, n, 1.0, x, dtmp_r, 1.0, da)?;
        }
        let a_bf = pair.a.bf16_ref()?;
        env.gemm_bf16(false, true, n, d_in, r, 1.0, dtmp_r, a_bf, 1.0, dx)
    }
}

/// Helper: FP32 linear backward respecting `Param::is_trainable()`.
#[allow(clippy::too_many_arguments)]
fn linear_bwd_f32(
    env: &CudaEnv,
    strict: bool,
    x: &CudaSlice<f32>,
    dy: &CudaSlice<f32>,
    w: &mut Param,
    dx: &mut CudaSlice<f32>,
    n: usize,
    d_in: usize,
    d_out: usize,
    beta_dx: f32,
) -> Result<()> {
    if w.is_trainable() {
        if let Some(ref mut dw) = w.grad {
            TransformerLayer::gemm(
                env, strict, true, false, d_in, d_out, n, 1.0, x, dy, 1.0, dw,
            )?;
        }
    }
    TransformerLayer::gemm(
        env, strict, false, true, n, d_in, d_out, 1.0, dy, &w.data, beta_dx, dx,
    )
}

/// Helper: FP32 LoRA backward respecting `Param::is_trainable()`.
#[allow(clippy::too_many_arguments)]
fn lora_bwd_f32_param(
    env: &CudaEnv,
    bank: &KernelBank,
    strict: bool,
    dy: &CudaSlice<f32>,
    x: &CudaSlice<f32>,
    pair: &mut LoraPair,
    tmp_r: &CudaSlice<f32>,
    dtmp_r: &mut CudaSlice<f32>,
    dx: &mut CudaSlice<f32>,
    n: usize,
    d_in: usize,
    r: usize,
    d_out: usize,
    scale: f32,
) -> Result<()> {
    let a_train = pair.a.is_trainable() && pair.a.grad.is_some();
    let b_train = pair.b.is_trainable() && pair.b.grad.is_some();
    if a_train && b_train {
        let da = pair.a.grad.as_mut().unwrap();
        let db = pair.b.grad.as_mut().unwrap();
        bank.lora_bwd_f32(
            env,
            dy,
            x,
            &pair.a.data,
            &pair.b.data,
            tmp_r,
            dtmp_r,
            dx,
            da,
            db,
            n,
            d_in,
            r,
            d_out,
            scale,
            strict,
        )
    } else {
        if b_train {
            let db = pair.b.grad.as_mut().unwrap();
            TransformerLayer::gemm(
                env, strict, true, false, r, d_out, n, scale, tmp_r, dy, 1.0, db,
            )?;
        }
        TransformerLayer::gemm(
            env,
            strict,
            false,
            true,
            n,
            r,
            d_out,
            scale,
            dy,
            &pair.b.data,
            0.0,
            dtmp_r,
        )?;
        if a_train {
            let da = pair.a.grad.as_mut().unwrap();
            TransformerLayer::gemm(
                env, strict, true, false, d_in, r, n, 1.0, x, dtmp_r, 1.0, da,
            )?;
        }
        TransformerLayer::gemm(
            env,
            strict,
            false,
            true,
            n,
            d_in,
            r,
            1.0,
            dtmp_r,
            &pair.a.data,
            1.0,
            dx,
        )
    }
}

impl TransformerLayer {
    fn new(
        env: &CudaEnv,
        rng: &mut Xoshiro256PlusPlus,
        prefix: &str,
        cfg: &ModelConfig,
        is_loop: bool,
        l_eff: usize,
    ) -> Result<Self> {
        let d = cfg.d_model;
        let kv_d = cfg.kv_dim();
        let d_ff = cfg.d_ff;
        let bf = cfg.use_bf16;
        // Geiping 2025 init: sigma^2 = 2/(5*d), out-proj sigma^2 = 1/(5*d*l_eff)
        let std_in = (2.0 / (5.0 * d as f64)).sqrt();
        let std_out = (1.0 / (5.0 * d as f64 * (l_eff.max(1) as f64))).sqrt();

        let read_gates = if is_loop && cfg.loop_mode != LoopMode::ChainOnly {
            Some([
                ReadGateParams::new(env, &format!("{prefix}.rg_q"), d)?,
                ReadGateParams::new(env, &format!("{prefix}.rg_k"), d)?,
                ReadGateParams::new(env, &format!("{prefix}.rg_v"), d)?,
                ReadGateParams::new(env, &format!("{prefix}.rg_ffn"), d)?,
            ])
        } else {
            None
        };

        let mut pass_loras = Vec::new();
        if is_loop && cfg.lora_rank > 0 {
            for p in 0..cfg.max_lora_passes {
                pass_loras.push(LayerLora::new(
                    env,
                    rng,
                    &format!("{prefix}.lora_p{p}"),
                    d,
                    kv_d,
                    d_ff,
                    cfg.lora_rank,
                    bf,
                )?);
            }
        }

        let task_lora = if cfg.task_lora_rank > 0 {
            Some(LayerLora::new(
                env,
                rng,
                &format!("{prefix}.task_lora"),
                d,
                kv_d,
                d_ff,
                cfg.task_lora_rank,
                bf,
            )?)
        } else {
            None
        };

        Ok(Self {
            n1: Param::constant(env, format!("{prefix}.n1"), vec![d], 1.0, false, 1.0)?,
            n2: Param::constant(env, format!("{prefix}.n2"), vec![d], 1.0, false, 1.0)?,
            n3: Param::constant(env, format!("{prefix}.n3"), vec![d], 1.0, false, 1.0)?,
            n4: Param::constant(env, format!("{prefix}.n4"), vec![d], 1.0, false, 1.0)?,
            w_q: Param::trunc_normal_opt(
                env,
                rng,
                format!("{prefix}.w_q"),
                vec![d, d],
                std_in,
                true,
                1.0,
                bf,
                true,
            )?,
            w_k: Param::trunc_normal_opt(
                env,
                rng,
                format!("{prefix}.w_k"),
                vec![d, kv_d],
                std_in,
                true,
                1.0,
                bf,
                true,
            )?,
            w_v: Param::trunc_normal_opt(
                env,
                rng,
                format!("{prefix}.w_v"),
                vec![d, kv_d],
                std_in,
                true,
                1.0,
                bf,
                true,
            )?,
            w_o: Param::trunc_normal_opt(
                env,
                rng,
                format!("{prefix}.w_o"),
                vec![d, d],
                std_out,
                true,
                1.0,
                bf,
                true,
            )?,
            w_gate: Param::trunc_normal_opt(
                env,
                rng,
                format!("{prefix}.w_gate"),
                vec![d, d_ff],
                std_in,
                true,
                1.0,
                bf,
                true,
            )?,
            w_up: Param::trunc_normal_opt(
                env,
                rng,
                format!("{prefix}.w_up"),
                vec![d, d_ff],
                std_in,
                true,
                1.0,
                bf,
                true,
            )?,
            w_down: Param::trunc_normal_opt(
                env,
                rng,
                format!("{prefix}.w_down"),
                vec![d_ff, d],
                std_out,
                true,
                1.0,
                bf,
                true,
            )?,
            read_gates,
            pass_loras,
            task_lora,
        })
    }

    fn params<'a>(&'a self, out: &mut Vec<&'a Param>) {
        out.extend([
            &self.n1,
            &self.n2,
            &self.n3,
            &self.n4,
            &self.w_q,
            &self.w_k,
            &self.w_v,
            &self.w_o,
            &self.w_gate,
            &self.w_up,
            &self.w_down,
        ]);
        if let Some(rgs) = &self.read_gates {
            for rg in rgs {
                rg.params(out);
            }
        }
        for l in &self.pass_loras {
            l.params(out);
        }
        if let Some(tl) = &self.task_lora {
            tl.params(out);
        }
    }

    fn params_mut<'a>(&'a mut self, out: &mut Vec<&'a mut Param>) {
        out.push(&mut self.n1);
        out.push(&mut self.n2);
        out.push(&mut self.n3);
        out.push(&mut self.n4);
        out.push(&mut self.w_q);
        out.push(&mut self.w_k);
        out.push(&mut self.w_v);
        out.push(&mut self.w_o);
        out.push(&mut self.w_gate);
        out.push(&mut self.w_up);
        out.push(&mut self.w_down);
        if let Some(rgs) = &mut self.read_gates {
            for rg in rgs {
                rg.params_mut(out);
            }
        }
        for l in &mut self.pass_loras {
            l.params_mut(out);
        }
        if let Some(tl) = &mut self.task_lora {
            tl.params_mut(out);
        }
    }

    fn adapter_params<'a>(&'a self, out: &mut Vec<&'a Param>) {
        out.extend([&self.n1, &self.n2, &self.n3, &self.n4]);
        if let Some(rgs) = &self.read_gates {
            for rg in rgs {
                rg.params(out);
            }
        }
        for l in &self.pass_loras {
            l.params(out);
        }
        if let Some(tl) = &self.task_lora {
            tl.params(out);
        }
    }

    fn adapter_params_mut<'a>(&'a mut self, out: &mut Vec<&'a mut Param>) {
        out.push(&mut self.n1);
        out.push(&mut self.n2);
        out.push(&mut self.n3);
        out.push(&mut self.n4);
        if let Some(rgs) = &mut self.read_gates {
            for rg in rgs {
                rg.params_mut(out);
            }
        }
        for l in &mut self.pass_loras {
            l.params_mut(out);
        }
        if let Some(tl) = &mut self.task_lora {
            tl.params_mut(out);
        }
    }

    fn freeze_base(&mut self, env: &CudaEnv) -> Result<()> {
        for p in [
            &mut self.w_q,
            &mut self.w_k,
            &mut self.w_v,
            &mut self.w_o,
            &mut self.w_gate,
            &mut self.w_up,
            &mut self.w_down,
        ] {
            p.set_trainable(env, false)?;
        }
        let mut adapters = Vec::new();
        self.adapter_params_mut(&mut adapters);
        for p in adapters {
            p.set_trainable(env, true)?;
        }
        Ok(())
    }

    fn sync_bf16(&mut self, env: &CudaEnv, kb: &KernelBank) -> Result<()> {
        for p in [
            &mut self.w_q,
            &mut self.w_k,
            &mut self.w_v,
            &mut self.w_o,
            &mut self.w_gate,
            &mut self.w_up,
            &mut self.w_down,
        ] {
            p.sync_bf16(env, kb)?;
        }
        for l in &mut self.pass_loras {
            let mut lp = Vec::new();
            l.params_mut(&mut lp);
            for p in lp {
                p.sync_bf16(env, kb)?;
            }
        }
        if let Some(tl) = &mut self.task_lora {
            let mut lp = Vec::new();
            tl.params_mut(&mut lp);
            for p in lp {
                p.sync_bf16(env, kb)?;
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn gemm<A: DevicePtr<f32>, B: DevicePtr<f32>, C: DevicePtrMut<f32>>(
        env: &CudaEnv,
        strict: bool,
        ta: bool,
        tb: bool,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        a: &A,
        b: &B,
        beta: f32,
        c: &mut C,
    ) -> Result<()> {
        if strict {
            env.gemm_f32_strict(ta, tb, m, n, k, alpha, a, b, beta, c)
        } else {
            env.gemm_f32_tf32(ta, tb, m, n, k, alpha, a, b, beta, c)
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn forward(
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
    fn backward(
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

    pub fn num_params(&self) -> usize {
        self.all_params().iter().map(|p| p.numel()).sum()
    }

    pub fn total_param_count(&self) -> usize {
        self.num_params()
    }

    pub fn trainable_param_count(&self) -> usize {
        self.all_params()
            .iter()
            .filter(|p| p.is_trainable())
            .map(|p| p.numel())
            .sum()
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
        let grad_scale = if grad_clip > 0.0 && grad_norm > grad_clip as f64 {
            (grad_clip as f64 / grad_norm) as f32
        } else {
            1.0f32
        };

        self.step += 1;
        let step = self.step;
        for p in self.all_params_mut() {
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

    /// Forward-only BF16 pass through embed -> prelude -> loop x K -> coda -> final_norm.
    /// Returns `(y_final: [B*T, D] BF16, pass2_plus_prefix_attn)`.
    #[allow(clippy::too_many_arguments)]
    fn forward_hidden_bf16(
        &self,
        env: &CudaEnv,
        bank: &KernelBank,
        tokens: &[i32],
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

    /// Unified BF16 mixed-precision forward + backward engine supporting both Standard/Weighted CE
    /// and fused GRPO / RLOO + Shulman `k3` KL-anchor training.
    #[allow(clippy::too_many_arguments)]
    fn forward_backward_bf16_core(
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
    ) -> Result<(ForwardMetrics, GrpoStepStats)> {
        let n = b * t;
        let d = self.cfg.d_model;
        let v = self.cfg.vocab_size;
        let loop_res_scale = self.loop_res_scale();
        let bptt_start = k_passes.saturating_sub(k_bptt.max(1));
        let pass_level_ckpt = self.cfg.pass_level_checkpoint;
        let need_prelude_bwd = bptt_start == 0
            || self.cfg.loop_mode == LoopMode::MessageOnly
            || self.cfg.loop_mode == LoopMode::Both;

        // Plan compact BF16 saved-activation pool within a strict 2.42 GiB budget:
        // - `pass_level_checkpoint=false`: zero-recompute fast path for all (or most) BPTT layers!
        // - `pass_level_checkpoint=true`: store ONLY pass entry states across passes, and reuse `n_loop`
        //   saved slots during pass `k` backward (cutting 3x-fwd to 2x-fwd while preserving low VRAM!).
        const SAVED_POOL_BUDGET_BYTES: usize = 2_520_000_000;
        let per_layer_bytes = Bf16LayerSaved::estimated_bytes(&self.cfg, b, t).max(1);
        let mut prelude_slots: Vec<Option<usize>> = vec![None; self.prelude.len()];
        let mut loop_slots: Vec<Vec<Option<usize>>> =
            vec![vec![None; self.loop_layers.len()]; k_passes];
        let mut coda_slots: Vec<Option<usize>> = vec![None; self.coda.len()];
        let use_pass_recomp_pool = pass_level_ckpt
            && !self.loop_layers.is_empty()
            && self.loop_layers.len().saturating_mul(per_layer_bytes) <= SAVED_POOL_BUDGET_BYTES;

        let saved_pool_count = if pass_level_ckpt {
            if use_pass_recomp_pool {
                self.loop_layers.len()
            } else {
                0
            }
        } else {
            let max_slots = SAVED_POOL_BUDGET_BYTES / per_layer_bytes;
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
        Ok((metrics, grpo_stats))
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
        let (metrics, _) = self.forward_backward_bf16_core(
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
        )?;
        Ok(metrics)
    }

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
        let (y_final, _) = self.forward_hidden_bf16(env, kb, input_ids, b, t, k_passes, 0)?;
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
        let (_, stats) = self.forward_backward_bf16_core(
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
        )?;
        Ok(stats)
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
