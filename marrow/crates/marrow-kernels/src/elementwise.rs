//! Elementwise utility launchers: axpby, scalar bias, dtype conversion, token slicing.

use super::*;

impl KernelBank {
    pub fn axpby<X: DevicePtr<f32>, Y: DevicePtr<f32>, O: DevicePtrMut<f32>>(
        &self,
        env: &CudaEnv,
        x: &X,
        y: &Y,
        out: &mut O,
        a: f32,
        b: f32,
        n: usize,
    ) -> Result<()> {
        let cfg = LaunchConfig::for_num_elems(n as u32);
        let ni = n as i32;
        let (xp, _gx) = x.device_ptr(&env.stream);
        let (yp, _gy) = y.device_ptr(&env.stream);
        let (op, _go) = out.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.axpby)
                .arg(&xp)
                .arg(&yp)
                .arg(&op)
                .arg(&a)
                .arg(&b)
                .arg(&ni)
                .launch(cfg)?;
        }
        Ok(())
    }

    pub fn add_scalar_bias(
        &self,
        env: &CudaEnv,
        x: &mut CudaSlice<f32>,
        bias: &CudaSlice<f32>,
        n: usize,
    ) -> Result<()> {
        let cfg = LaunchConfig::for_num_elems(n as u32);
        let ni = n as i32;
        unsafe {
            env.stream
                .launch_builder(&self.add_scalar_bias)
                .arg(x)
                .arg(bias)
                .arg(&ni)
                .launch(cfg)?;
        }
        Ok(())
    }

    pub fn sum_add_scalar(
        &self,
        env: &CudaEnv,
        x: &CudaSlice<f32>,
        out_scalar: &mut CudaSlice<f32>,
        n: usize,
    ) -> Result<()> {
        let block = 256u32;
        let blocks = (n as u32).div_ceil(block);
        let mut partials = env.alloc_uninit_f32(blocks as usize)?;
        let cfg1 = LaunchConfig {
            grid_dim: (blocks, 1, 1),
            block_dim: (block, 1, 1),
            shared_mem_bytes: block * 4,
        };
        let ni = n as i32;
        unsafe {
            env.stream
                .launch_builder(&self.sum_partial)
                .arg(x)
                .arg(&mut partials)
                .arg(&ni)
                .launch(cfg1)?;
        }
        let cfg2 = LaunchConfig {
            grid_dim: (1, 1, 1),
            block_dim: (block, 1, 1),
            shared_mem_bytes: block * 4,
        };
        let mi = blocks as i32;
        unsafe {
            env.stream
                .launch_builder(&self.reduce_add_scalar)
                .arg(&partials)
                .arg(out_scalar)
                .arg(&mi)
                .launch(cfg2)?;
        }
        Ok(())
    }

    pub fn f32_to_bf16(
        &self,
        env: &CudaEnv,
        src: &CudaSlice<f32>,
        dst: &mut CudaSlice<u16>,
        n: usize,
    ) -> Result<()> {
        let cfg = LaunchConfig::for_num_elems(n as u32);
        let ni = n as i32;
        unsafe {
            env.stream
                .launch_builder(&self.f32_to_bf16)
                .arg(src)
                .arg(dst)
                .arg(&ni)
                .launch(cfg)?;
        }
        Ok(())
    }

    pub fn bf16_to_f32(
        &self,
        env: &CudaEnv,
        src: &CudaSlice<u16>,
        dst: &mut CudaSlice<f32>,
        n: usize,
    ) -> Result<()> {
        let cfg = LaunchConfig::for_num_elems(n as u32);
        let ni = n as i32;
        unsafe {
            env.stream
                .launch_builder(&self.bf16_to_f32)
                .arg(src)
                .arg(dst)
                .arg(&ni)
                .launch(cfg)?;
        }
        Ok(())
    }

    // =========================================================================
    // BF16 Mixed-Precision Kernels & KV-Cache / Offset RoPE / FlashAttention-2
    // =========================================================================

    pub fn slice_last_token_f32<S: DevicePtr<f32>, D: DevicePtrMut<f32>>(
        &self,
        env: &CudaEnv,
        src: &S,
        dst: &mut D,
        b: usize,
        t: usize,
        d: usize,
    ) -> Result<()> {
        if t == 0 {
            return Err(anyhow!("slice_last_token_f32 requires t > 0"));
        }
        if b == 0 || d == 0 {
            return Ok(());
        }
        let cfg = LaunchConfig::for_num_elems((b * d) as u32);
        let (bi, ti, di) = (b as i32, t as i32, d as i32);
        let (sp, _gs) = src.device_ptr(&env.stream);
        let (dp, _gd) = dst.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.slice_last_token_f32)
                .arg(&sp)
                .arg(&dp)
                .arg(&bi)
                .arg(&ti)
                .arg(&di)
                .launch(cfg)?;
        }
        Ok(())
    }

    pub fn slice_last_token_bf16<S: DevicePtr<bf16>, D: DevicePtrMut<bf16>>(
        &self,
        env: &CudaEnv,
        src: &S,
        dst: &mut D,
        b: usize,
        t: usize,
        d: usize,
    ) -> Result<()> {
        if t == 0 {
            return Err(anyhow!("slice_last_token_bf16 requires t > 0"));
        }
        if b == 0 || d == 0 {
            return Ok(());
        }
        let cfg = LaunchConfig::for_num_elems((b * d) as u32);
        let (bi, ti, di) = (b as i32, t as i32, d as i32);
        let (sp, _gs) = src.device_ptr(&env.stream);
        let (dp, _gd) = dst.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.slice_last_token_bf16)
                .arg(&sp)
                .arg(&dp)
                .arg(&bi)
                .arg(&ti)
                .arg(&di)
                .launch(cfg)?;
        }
        Ok(())
    }

    pub fn axpby_bf16<X: DevicePtr<bf16>, Y: DevicePtr<bf16>, O: DevicePtrMut<bf16>>(
        &self,
        env: &CudaEnv,
        x: &X,
        y: &Y,
        out: &mut O,
        a: f32,
        b: f32,
        n: usize,
    ) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        let cfg = LaunchConfig::for_num_elems(n as u32);
        let ni = n as i32;
        let (xp, _gx) = x.device_ptr(&env.stream);
        let (yp, _gy) = y.device_ptr(&env.stream);
        let (op, _go) = out.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.axpby_bf16)
                .arg(&xp)
                .arg(&yp)
                .arg(&op)
                .arg(&a)
                .arg(&b)
                .arg(&ni)
                .launch(cfg)?;
        }
        Ok(())
    }

    pub fn add_bf16<X: DevicePtr<bf16>, Y: DevicePtr<bf16>, O: DevicePtrMut<bf16>>(
        &self,
        env: &CudaEnv,
        x: &X,
        y: &Y,
        out: &mut O,
        n: usize,
    ) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        let cfg = LaunchConfig::for_num_elems(n as u32);
        let ni = n as i32;
        let (xp, _gx) = x.device_ptr(&env.stream);
        let (yp, _gy) = y.device_ptr(&env.stream);
        let (op, _go) = out.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.add_bf16)
                .arg(&xp)
                .arg(&yp)
                .arg(&op)
                .arg(&ni)
                .launch(cfg)?;
        }
        Ok(())
    }

    pub fn f32_to_bf16_buf<S: DevicePtr<f32>, D: DevicePtrMut<bf16>>(
        &self,
        env: &CudaEnv,
        src: &S,
        dst: &mut D,
        n: usize,
    ) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        let cfg = LaunchConfig::for_num_elems(n as u32);
        let ni = n as i32;
        let (sp, _gs) = src.device_ptr(&env.stream);
        let (dp, _gd) = dst.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.f32_to_bf16)
                .arg(&sp)
                .arg(&dp)
                .arg(&ni)
                .launch(cfg)?;
        }
        Ok(())
    }

    pub fn bf16_to_f32_buf<S: DevicePtr<bf16>, D: DevicePtrMut<f32>>(
        &self,
        env: &CudaEnv,
        src: &S,
        dst: &mut D,
        n: usize,
    ) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        let cfg = LaunchConfig::for_num_elems(n as u32);
        let ni = n as i32;
        let (sp, _gs) = src.device_ptr(&env.stream);
        let (dp, _gd) = dst.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.bf16_to_f32)
                .arg(&sp)
                .arg(&dp)
                .arg(&ni)
                .launch(cfg)?;
        }
        Ok(())
    }

    /// Accumulate BF16 buffer into FP32 buffer in-place: `dst_f32[i] += bf16_to_f32(src_bf16[i])`.
    pub fn bf16_to_f32_accum<S: DevicePtr<bf16>, D: DevicePtrMut<f32>>(
        &self,
        env: &CudaEnv,
        src: &S,
        dst: &mut D,
        n: usize,
    ) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        let cfg = LaunchConfig::for_num_elems(n as u32);
        let ni = n as i32;
        let (sp, _gs) = src.device_ptr(&env.stream);
        let (dp, _gd) = dst.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.bf16_to_f32_accum)
                .arg(&sp)
                .arg(&dp)
                .arg(&ni)
                .launch(cfg)?;
        }
        Ok(())
    }

    pub fn copy_f32_to_bf16_row<S: DevicePtr<f32>, D: DevicePtrMut<bf16>>(
        &self,
        env: &CudaEnv,
        src: &S,
        dst: &mut D,
        src_row: usize,
        dst_row: usize,
        row_len: usize,
    ) -> Result<()> {
        if row_len == 0 {
            return Ok(());
        }
        let cfg = LaunchConfig::for_num_elems(row_len as u32);
        let (sri, dri, rli) = (src_row as i32, dst_row as i32, row_len as i32);
        let (sp, _gs) = src.device_ptr(&env.stream);
        let (dp, _gd) = dst.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.copy_f32_to_bf16_row)
                .arg(&sp)
                .arg(&dp)
                .arg(&sri)
                .arg(&dri)
                .arg(&rli)
                .launch(cfg)?;
        }
        Ok(())
    }

    pub fn add_scalar_bias_bf16<X: DevicePtrMut<bf16>, B: DevicePtr<f32>>(
        &self,
        env: &CudaEnv,
        x: &mut X,
        bias: &B,
        n: usize,
    ) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        let cfg = LaunchConfig::for_num_elems(n as u32);
        let ni = n as i32;
        let (xp, _gx) = x.device_ptr_mut(&env.stream);
        let (bp, _gb) = bias.device_ptr(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.add_scalar_bias_bf16)
                .arg(&xp)
                .arg(&bp)
                .arg(&ni)
                .launch(cfg)?;
        }
        Ok(())
    }

    pub fn sum_add_scalar_bf16<X: DevicePtr<bf16>, O: DevicePtrMut<f32>>(
        &self,
        env: &CudaEnv,
        x: &X,
        out_scalar: &mut O,
        n: usize,
    ) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        let block = 256u32;
        let blocks = (n as u32).div_ceil(block);
        let mut partials = env.alloc_uninit_f32(blocks as usize)?;
        let cfg1 = LaunchConfig {
            grid_dim: (blocks, 1, 1),
            block_dim: (block, 1, 1),
            shared_mem_bytes: block * 4,
        };
        let ni = n as i32;
        let (xp, _gx) = x.device_ptr(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.sum_partial_bf16)
                .arg(&xp)
                .arg(&mut partials)
                .arg(&ni)
                .launch(cfg1)?;
        }
        let cfg2 = LaunchConfig {
            grid_dim: (1, 1, 1),
            block_dim: (block, 1, 1),
            shared_mem_bytes: block * 4,
        };
        let mi = blocks as i32;
        let (op, _go) = out_scalar.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.reduce_add_scalar)
                .arg(&partials)
                .arg(&op)
                .arg(&mi)
                .launch(cfg2)?;
        }
        Ok(())
    }
}
