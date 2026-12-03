//! AdamW and gradient-norm / scaling launchers.

use super::*;

impl KernelBank {
    #[allow(clippy::too_many_arguments)]
    pub fn adamw_step(
        &self,
        env: &CudaEnv,
        param: &mut CudaSlice<f32>,
        grad: &CudaSlice<f32>,
        m: &mut CudaSlice<f32>,
        v: &mut CudaSlice<f32>,
        n: usize,
        lr: f32,
        beta1: f32,
        beta2: f32,
        eps: f32,
        weight_decay: f32,
        step: usize,
        grad_scale: f32,
    ) -> Result<()> {
        let inv_bc1 = 1.0f32 / (1.0f32 - beta1.powi(step as i32));
        let inv_bc2 = 1.0f32 / (1.0f32 - beta2.powi(step as i32));
        let cfg = LaunchConfig::for_num_elems(n as u32);
        let ni = n as i32;
        unsafe {
            env.stream
                .launch_builder(&self.adamw_fused)
                .arg(param)
                .arg(grad)
                .arg(m)
                .arg(v)
                .arg(&ni)
                .arg(&lr)
                .arg(&beta1)
                .arg(&beta2)
                .arg(&eps)
                .arg(&weight_decay)
                .arg(&inv_bc1)
                .arg(&inv_bc2)
                .arg(&grad_scale)
                .launch(cfg)?;
        }
        Ok(())
    }

    pub fn sum_sq_launch(
        &self,
        env: &CudaEnv,
        x: &CudaSlice<f32>,
        n: usize,
    ) -> Result<CudaSlice<f32>> {
        let block = 256u32;
        let blocks = (n as u32).div_ceil(block);
        let mut partials = env.alloc_f32(blocks as usize)?;
        let cfg = LaunchConfig {
            grid_dim: (blocks, 1, 1),
            block_dim: (block, 1, 1),
            shared_mem_bytes: block * 4,
        };
        let ni = n as i32;
        unsafe {
            env.stream
                .launch_builder(&self.sum_sq_partial)
                .arg(x)
                .arg(&mut partials)
                .arg(&ni)
                .launch(cfg)?;
        }
        Ok(partials)
    }

    pub fn sum_sq_f32(&self, env: &CudaEnv, x: &CudaSlice<f32>, n: usize) -> Result<f64> {
        let partials = self.sum_sq_launch(env, x, n)?;
        let host = env.stream.clone_dtoh(&partials)?;
        Ok(host.iter().map(|&v| v as f64).sum())
    }

    pub fn scale_inplace(
        &self,
        env: &CudaEnv,
        x: &mut CudaSlice<f32>,
        s: f32,
        n: usize,
    ) -> Result<()> {
        let cfg = LaunchConfig::for_num_elems(n as u32);
        let ni = n as i32;
        unsafe {
            env.stream
                .launch_builder(&self.scale_inplace)
                .arg(x)
                .arg(&s)
                .arg(&ni)
                .launch(cfg)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn adamw_fused_bf16_shadow(
        &self,
        env: &CudaEnv,
        param: &mut CudaSlice<f32>,
        param_bf16: &mut CudaSlice<bf16>,
        grad: &CudaSlice<f32>,
        m: &mut CudaSlice<f32>,
        v: &mut CudaSlice<f32>,
        n: usize,
        lr: f32,
        beta1: f32,
        beta2: f32,
        eps: f32,
        weight_decay: f32,
        step: usize,
        grad_scale: f32,
    ) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        let inv_bc1 = 1.0f32 / (1.0f32 - beta1.powi(step as i32));
        let inv_bc2 = 1.0f32 / (1.0f32 - beta2.powi(step as i32));
        let cfg = LaunchConfig::for_num_elems(n as u32);
        let ni = n as i32;
        let (pp, _gp) = param.device_ptr_mut(&env.stream);
        let (pbfp, _gpbf) = param_bf16.device_ptr_mut(&env.stream);
        let (gp, _gg) = grad.device_ptr(&env.stream);
        let (mp, _gm) = m.device_ptr_mut(&env.stream);
        let (vp, _gv) = v.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.adamw_fused_bf16_shadow)
                .arg(&pp)
                .arg(&pbfp)
                .arg(&gp)
                .arg(&mp)
                .arg(&vp)
                .arg(&ni)
                .arg(&lr)
                .arg(&beta1)
                .arg(&beta2)
                .arg(&eps)
                .arg(&weight_decay)
                .arg(&inv_bc1)
                .arg(&inv_bc2)
                .arg(&grad_scale)
                .launch(cfg)?;
        }
        Ok(())
    }
}
