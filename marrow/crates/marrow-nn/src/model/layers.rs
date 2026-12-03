//! Per-layer parameters (`TransformerLayer`, read gates, LoRA adapters), their constructors and
//! parameter iterators, and the shared FP32/BF16 linear + LoRA backward helpers.

use super::*;

pub struct ReadGateParams {
    pub gate: Param, // [D], init 0.0 (strictly closed at init!)
    pub wa: Param,   // [D], init 0.5
    pub wb: Param,   // [D], init 0.5
}

impl ReadGateParams {
    pub(super) fn new(env: &CudaEnv, prefix: &str, d: usize) -> Result<Self> {
        Ok(Self {
            gate: Param::zeros(env, format!("{prefix}.gate"), vec![d], false, 1.0)?,
            wa: Param::constant(env, format!("{prefix}.wa"), vec![d], 0.5, false, 1.0)?,
            wb: Param::constant(env, format!("{prefix}.wb"), vec![d], 0.5, false, 1.0)?,
        })
    }

    pub(super) fn params<'a>(&'a self, out: &mut Vec<&'a Param>) {
        out.push(&self.gate);
        out.push(&self.wa);
        out.push(&self.wb);
    }

    pub(super) fn params_mut<'a>(&'a mut self, out: &mut Vec<&'a mut Param>) {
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
    pub(super) fn new(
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

    pub(super) fn params<'a>(&'a self, out: &mut Vec<&'a Param>) {
        out.push(&self.a);
        out.push(&self.b);
    }

    pub(super) fn params_mut<'a>(&'a mut self, out: &mut Vec<&'a mut Param>) {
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
    pub(super) fn new(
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

    pub(super) fn params<'a>(&'a self, out: &mut Vec<&'a Param>) {
        self.q.params(out);
        self.k.params(out);
        self.v.params(out);
        self.o.params(out);
        self.gate.params(out);
        self.up.params(out);
        self.down.params(out);
    }

    pub(super) fn params_mut<'a>(&'a mut self, out: &mut Vec<&'a mut Param>) {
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

pub(super) struct LayerCache {
    pub(super) x_in: CudaSlice<f32>,
    pub(super) inv_r1: CudaSlice<f32>,
    pub(super) x_n1: CudaSlice<f32>,
    pub(super) x_q_in: Option<CudaSlice<f32>>,
    pub(super) x_k_in: Option<CudaSlice<f32>>,
    pub(super) x_v_in: Option<CudaSlice<f32>>,
    pub(super) q_rot: CudaSlice<f32>,
    pub(super) k_rot: CudaSlice<f32>,
    pub(super) v: CudaSlice<f32>,
    pub(super) attn_raw: CudaSlice<f32>,
    pub(super) z1: CudaSlice<f32>,
    pub(super) inv_r2: CudaSlice<f32>,
    pub(super) x_mid: CudaSlice<f32>,
    pub(super) inv_r3: CudaSlice<f32>,
    pub(super) x_n3: CudaSlice<f32>,
    pub(super) x_ffn_in: Option<CudaSlice<f32>>,
    pub(super) u: CudaSlice<f32>,
    pub(super) v_ff: CudaSlice<f32>,
    pub(super) swig: CudaSlice<f32>,
    pub(super) z2: CudaSlice<f32>,
    pub(super) inv_r4: CudaSlice<f32>,
    pub(super) lora_tmps: Option<[CudaSlice<f32>; 7]>,
    pub(super) task_lora_tmps: Option<[CudaSlice<f32>; 7]>,
    pub(super) prefix_attn_mean: f32,
}

/// Helper: BF16 linear backward respecting `Param::is_trainable()` (skips dW GEMM when frozen!).
#[allow(clippy::too_many_arguments)]
pub(super) fn linear_bwd_bf16<X: DevicePtr<bf16>, DY: DevicePtr<bf16>, DX: DevicePtrMut<bf16>>(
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
pub(super) fn lora_bwd_bf16_param<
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
pub(super) fn linear_bwd_f32(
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
pub(super) fn lora_bwd_f32_param(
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
    pub(super) fn new(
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

    pub(super) fn params<'a>(&'a self, out: &mut Vec<&'a Param>) {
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

    pub(super) fn params_mut<'a>(&'a mut self, out: &mut Vec<&'a mut Param>) {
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

    pub(super) fn adapter_params<'a>(&'a self, out: &mut Vec<&'a Param>) {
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

    pub(super) fn adapter_params_mut<'a>(&'a mut self, out: &mut Vec<&'a mut Param>) {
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

    pub(super) fn freeze_base(&mut self, env: &CudaEnv) -> Result<()> {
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

    pub(super) fn sync_bf16(&mut self, env: &CudaEnv, kb: &KernelBank) -> Result<()> {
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
    pub(super) fn gemm<A: DevicePtr<f32>, B: DevicePtr<f32>, C: DevicePtrMut<f32>>(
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
}
