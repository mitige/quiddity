use anyhow::{Result, anyhow};
use cudarc::driver::CudaSlice;
use half::bf16;
use marrow_cuda::CudaEnv;
use marrow_kernels::KernelBank;
use rand::Rng;
use rand_xoshiro::Xoshiro256PlusPlus;

pub struct Param {
    pub name: String,
    pub shape: Vec<usize>,
    pub data: CudaSlice<f32>,
    pub data_bf16: Option<CudaSlice<bf16>>,
    pub grad: Option<CudaSlice<f32>>,
    pub m: Option<CudaSlice<f32>>,
    pub v: Option<CudaSlice<f32>>,
    pub trainable: bool,
    pub decay: bool,
    pub lr_mult: f32,
}

impl Param {
    /// Create a zero-initialized trainable FP32 parameter (v1 default).
    pub fn new(
        env: &CudaEnv,
        name: impl Into<String>,
        shape: Vec<usize>,
        decay: bool,
        lr_mult: f32,
    ) -> Result<Self> {
        Self::zeros(env, name, shape, decay, lr_mult)
    }

    pub fn from_host(
        env: &CudaEnv,
        name: impl Into<String>,
        shape: Vec<usize>,
        host: &[f32],
        decay: bool,
        lr_mult: f32,
    ) -> Result<Self> {
        Self::from_host_opt(env, name, shape, host, decay, lr_mult, false, true)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn from_host_opt(
        env: &CudaEnv,
        name: impl Into<String>,
        shape: Vec<usize>,
        host: &[f32],
        decay: bool,
        lr_mult: f32,
        with_bf16: bool,
        trainable: bool,
    ) -> Result<Self> {
        let len: usize = shape.iter().product();
        assert_eq!(len, host.len(), "Param shape/len mismatch");
        let data = env.stream.clone_htod(host)?;
        let data_bf16 = if with_bf16 {
            let bf: Vec<bf16> = host.iter().map(|&v| bf16::from_f32(v)).collect();
            Some(env.stream.clone_htod(&bf)?)
        } else {
            None
        };
        let (grad, m, v) = if trainable {
            (
                Some(env.alloc_f32(len)?),
                Some(env.alloc_f32(len)?),
                Some(env.alloc_f32(len)?),
            )
        } else {
            (None, None, None)
        };
        Ok(Self {
            name: name.into(),
            shape,
            data,
            data_bf16,
            grad,
            m,
            v,
            trainable,
            decay,
            lr_mult,
        })
    }

    pub fn zeros(
        env: &CudaEnv,
        name: impl Into<String>,
        shape: Vec<usize>,
        decay: bool,
        lr_mult: f32,
    ) -> Result<Self> {
        Self::zeros_opt(env, name, shape, decay, lr_mult, false, true)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn zeros_opt(
        env: &CudaEnv,
        name: impl Into<String>,
        shape: Vec<usize>,
        decay: bool,
        lr_mult: f32,
        with_bf16: bool,
        trainable: bool,
    ) -> Result<Self> {
        let len: usize = shape.iter().product();
        let data_bf16 = if with_bf16 {
            Some(env.alloc_bf16(len)?)
        } else {
            None
        };
        let (grad, m, v) = if trainable {
            (
                Some(env.alloc_f32(len)?),
                Some(env.alloc_f32(len)?),
                Some(env.alloc_f32(len)?),
            )
        } else {
            (None, None, None)
        };
        Ok(Self {
            name: name.into(),
            shape,
            data: env.alloc_f32(len)?,
            data_bf16,
            grad,
            m,
            v,
            trainable,
            decay,
            lr_mult,
        })
    }

    pub fn constant(
        env: &CudaEnv,
        name: impl Into<String>,
        shape: Vec<usize>,
        val: f32,
        decay: bool,
        lr_mult: f32,
    ) -> Result<Self> {
        Self::constant_opt(env, name, shape, val, decay, lr_mult, false, true)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn constant_opt(
        env: &CudaEnv,
        name: impl Into<String>,
        shape: Vec<usize>,
        val: f32,
        decay: bool,
        lr_mult: f32,
        with_bf16: bool,
        trainable: bool,
    ) -> Result<Self> {
        let len: usize = shape.iter().product();
        let host = vec![val; len];
        Self::from_host_opt(
            env, name, shape, &host, decay, lr_mult, with_bf16, trainable,
        )
    }

    pub fn trunc_normal(
        env: &CudaEnv,
        rng: &mut Xoshiro256PlusPlus,
        name: impl Into<String>,
        shape: Vec<usize>,
        std: f64,
        decay: bool,
        lr_mult: f32,
    ) -> Result<Self> {
        Self::trunc_normal_opt(env, rng, name, shape, std, decay, lr_mult, false, true)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn trunc_normal_opt(
        env: &CudaEnv,
        rng: &mut Xoshiro256PlusPlus,
        name: impl Into<String>,
        shape: Vec<usize>,
        std: f64,
        decay: bool,
        lr_mult: f32,
        with_bf16: bool,
        trainable: bool,
    ) -> Result<Self> {
        let len: usize = shape.iter().product();
        let mut host = Vec::with_capacity(len);
        while host.len() < len {
            let u1 = rng.r#gen::<f64>().clamp(1e-12, 1.0 - 1e-12);
            let u2 = rng.r#gen::<f64>();
            let r = (-2.0 * u1.ln()).sqrt();
            let theta = 2.0 * std::f64::consts::PI * u2;
            let z0 = (r * theta.cos()).clamp(-2.0, 2.0) * std;
            host.push(z0 as f32);
            if host.len() < len {
                let z1 = (r * theta.sin()).clamp(-2.0, 2.0) * std;
                host.push(z1 as f32);
            }
        }
        Self::from_host_opt(
            env, name, shape, &host, decay, lr_mult, with_bf16, trainable,
        )
    }

    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }

    pub fn is_trainable(&self) -> bool {
        self.trainable
    }

    /// Toggle trainability. When `trainable == false`, immediately drops `grad`, `m`, and `v`
    /// freeing 12 bytes/param of GPU VRAM. When `trainable == true`, allocates zeroed `grad/m/v` if absent.
    pub fn set_trainable(&mut self, env: &CudaEnv, trainable: bool) -> Result<()> {
        self.trainable = trainable;
        if trainable {
            let len = self.numel();
            if self.grad.is_none() {
                self.grad = Some(env.alloc_f32(len)?);
            }
            if self.m.is_none() {
                self.m = Some(env.alloc_f32(len)?);
            }
            if self.v.is_none() {
                self.v = Some(env.alloc_f32(len)?);
            }
        } else {
            self.grad = None;
            self.m = None;
            self.v = None;
        }
        Ok(())
    }

    /// Allocate (if absent) and synchronize the BF16 shadow buffer directly from FP32 master `data` on GPU.
    pub fn sync_bf16(&mut self, env: &CudaEnv, kb: &KernelBank) -> Result<()> {
        let len = self.numel();
        if self.data_bf16.is_none() {
            self.data_bf16 = Some(env.alloc_bf16_uninit(len)?);
        }
        let dst = self.data_bf16.as_mut().unwrap();
        kb.f32_to_bf16_buf(env, &self.data, dst, len)
    }

    pub fn bf16_ref(&self) -> Result<&CudaSlice<bf16>> {
        self.data_bf16.as_ref().ok_or_else(|| {
            anyhow!(
                "Param '{}' has no BF16 shadow buffer allocated; call sync_bf16 or set use_bf16=true",
                self.name
            )
        })
    }

    pub fn grad_ref(&self) -> Option<&CudaSlice<f32>> {
        self.grad.as_ref()
    }

    pub fn grad_mut(&mut self) -> Option<&mut CudaSlice<f32>> {
        self.grad.as_mut()
    }

    pub fn zero_grad(&mut self, env: &CudaEnv) -> Result<()> {
        if let Some(ref mut g) = self.grad {
            env.stream.memset_zeros(g)?;
        }
        Ok(())
    }

    pub fn reset_optimizer_state(&mut self, env: &CudaEnv) -> Result<()> {
        if let Some(ref mut m) = self.m {
            env.stream.memset_zeros(m)?;
        }
        if let Some(ref mut v) = self.v {
            env.stream.memset_zeros(v)?;
        }
        Ok(())
    }

    pub fn grad_norm_sq(&self, env: &CudaEnv, bank: &KernelBank) -> Result<f64> {
        match &self.grad {
            Some(g) if self.trainable => bank.sum_sq_f32(env, g, self.numel()),
            _ => Ok(0.0),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn adamw_step(
        &mut self,
        env: &CudaEnv,
        bank: &KernelBank,
        base_lr: f32,
        beta1: f32,
        beta2: f32,
        eps: f32,
        weight_decay: f32,
        step: usize,
        grad_scale: f32,
    ) -> Result<()> {
        if !self.trainable {
            return Ok(());
        }
        let n = self.numel();
        let lr = base_lr * self.lr_mult;
        let wd = if self.decay { weight_decay } else { 0.0 };
        let (Some(grad), Some(m), Some(v)) = (&self.grad, &mut self.m, &mut self.v) else {
            return Ok(());
        };
        if let Some(ref mut bf16_buf) = self.data_bf16 {
            bank.adamw_fused_bf16_shadow(
                env,
                &mut self.data,
                bf16_buf,
                grad,
                m,
                v,
                n,
                lr,
                beta1,
                beta2,
                eps,
                wd,
                step,
                grad_scale,
            )
        } else {
            bank.adamw_step(
                env,
                &mut self.data,
                grad,
                m,
                v,
                n,
                lr,
                beta1,
                beta2,
                eps,
                wd,
                step,
                grad_scale,
            )
        }
    }
}
