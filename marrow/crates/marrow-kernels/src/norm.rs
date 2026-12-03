//! RMSNorm and fused residual + RMSNorm launchers (FP32 and BF16).

use super::*;

impl KernelBank {
    #[allow(clippy::too_many_arguments)]
    pub fn rmsnorm_fwd<
        X: DevicePtr<f32>,
        W: DevicePtr<f32>,
        Y: DevicePtrMut<f32>,
        R: DevicePtrMut<f32>,
    >(
        &self,
        env: &CudaEnv,
        x: &X,
        w: &W,
        y: &mut Y,
        inv_rms: &mut R,
        n: usize,
        d: usize,
        eps: f32,
    ) -> Result<()> {
        let block = next_pow2_capped(d, 512);
        let cfg = LaunchConfig {
            grid_dim: (n as u32, 1, 1),
            block_dim: (block, 1, 1),
            shared_mem_bytes: block * 4,
        };
        let (ni, di) = (n as i32, d as i32);
        let (xp, _gx) = x.device_ptr(&env.stream);
        let (wp, _gw) = w.device_ptr(&env.stream);
        let (yp, _gy) = y.device_ptr_mut(&env.stream);
        let (rp, _gr) = inv_rms.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.rmsnorm_fwd)
                .arg(&xp)
                .arg(&wp)
                .arg(&yp)
                .arg(&rp)
                .arg(&ni)
                .arg(&di)
                .arg(&eps)
                .launch(cfg)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn rmsnorm_bwd<
        DY: DevicePtr<f32>,
        X: DevicePtr<f32>,
        W: DevicePtr<f32>,
        R: DevicePtr<f32>,
        DX: DevicePtrMut<f32>,
        DW: DevicePtrMut<f32>,
    >(
        &self,
        env: &CudaEnv,
        dy: &DY,
        x: &X,
        w: &W,
        inv_rms: &R,
        dx: &mut DX,
        dw: &mut DW,
        n: usize,
        d: usize,
    ) -> Result<()> {
        let (ni, di) = (n as i32, d as i32);
        let (dyp, _gdy) = dy.device_ptr(&env.stream);
        let (xp, _gx) = x.device_ptr(&env.stream);
        let (wp, _gw) = w.device_ptr(&env.stream);
        let (rp, _gr) = inv_rms.device_ptr(&env.stream);
        let (dxp, _gdx) = dx.device_ptr_mut(&env.stream);
        let (dwp, _gdw) = dw.device_ptr_mut(&env.stream);

        let block_dx = next_pow2_capped(d, 512);
        let cfg_dx = LaunchConfig {
            grid_dim: (n as u32, 1, 1),
            block_dim: (block_dx, 1, 1),
            shared_mem_bytes: block_dx * 4,
        };
        unsafe {
            env.stream
                .launch_builder(&self.rmsnorm_bwd_dx)
                .arg(&dyp)
                .arg(&xp)
                .arg(&wp)
                .arg(&rp)
                .arg(&dxp)
                .arg(&ni)
                .arg(&di)
                .launch(cfg_dx)?;
        }

        let block_dw = next_pow2_capped(n, 512);
        let cfg_dw = LaunchConfig {
            grid_dim: (d as u32, 1, 1),
            block_dim: (block_dw, 1, 1),
            shared_mem_bytes: block_dw * 4,
        };
        unsafe {
            env.stream
                .launch_builder(&self.rmsnorm_bwd_dw)
                .arg(&dyp)
                .arg(&xp)
                .arg(&rp)
                .arg(&dwp)
                .arg(&ni)
                .arg(&di)
                .launch(cfg_dw)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn sandwich_res_rmsnorm_fwd<
        A: DevicePtr<f32>,
        B: DevicePtr<f32>,
        W: DevicePtr<f32>,
        Z: DevicePtrMut<f32>,
        Y: DevicePtrMut<f32>,
        R: DevicePtrMut<f32>,
    >(
        &self,
        env: &CudaEnv,
        residual: &A,
        branch: &B,
        w: &W,
        z_out: &mut Z,
        y_out: &mut Y,
        inv_rms: &mut R,
        n: usize,
        d: usize,
        scale: f32,
        eps: f32,
    ) -> Result<()> {
        let block = next_pow2_capped(d, 512);
        let cfg = LaunchConfig {
            grid_dim: (n as u32, 1, 1),
            block_dim: (block, 1, 1),
            shared_mem_bytes: block * 4,
        };
        let (ni, di) = (n as i32, d as i32);
        let (ap, _ga) = residual.device_ptr(&env.stream);
        let (bp, _gb) = branch.device_ptr(&env.stream);
        let (wp, _gw) = w.device_ptr(&env.stream);
        let (zp, _gz) = z_out.device_ptr_mut(&env.stream);
        let (yp, _gy) = y_out.device_ptr_mut(&env.stream);
        let (rp, _gr) = inv_rms.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.sandwich_res_rmsnorm_fwd)
                .arg(&ap)
                .arg(&bp)
                .arg(&wp)
                .arg(&zp)
                .arg(&yp)
                .arg(&rp)
                .arg(&ni)
                .arg(&di)
                .arg(&scale)
                .arg(&eps)
                .launch(cfg)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn rmsnorm_fwd_bf16<
        X: DevicePtr<bf16>,
        W: DevicePtr<f32>,
        Y: DevicePtrMut<bf16>,
        R: DevicePtrMut<f32>,
    >(
        &self,
        env: &CudaEnv,
        x: &X,
        w: &W,
        y: &mut Y,
        inv_rms: &mut R,
        n: usize,
        d: usize,
        eps: f32,
    ) -> Result<()> {
        if n == 0 || d == 0 {
            return Ok(());
        }
        let block = next_pow2_capped(d, 512);
        let cfg = LaunchConfig {
            grid_dim: (n as u32, 1, 1),
            block_dim: (block, 1, 1),
            shared_mem_bytes: block * 4,
        };
        let (ni, di) = (n as i32, d as i32);
        let (xp, _gx) = x.device_ptr(&env.stream);
        let (wp, _gw) = w.device_ptr(&env.stream);
        let (yp, _gy) = y.device_ptr_mut(&env.stream);
        let (rp, _gr) = inv_rms.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.rmsnorm_fwd_bf16)
                .arg(&xp)
                .arg(&wp)
                .arg(&yp)
                .arg(&rp)
                .arg(&ni)
                .arg(&di)
                .arg(&eps)
                .launch(cfg)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn rmsnorm_bwd_bf16<
        DY: DevicePtr<bf16>,
        X: DevicePtr<bf16>,
        W: DevicePtr<f32>,
        R: DevicePtr<f32>,
        DX: DevicePtrMut<bf16>,
        DW: DevicePtrMut<f32>,
    >(
        &self,
        env: &CudaEnv,
        dy: &DY,
        x: &X,
        w: &W,
        inv_rms: &R,
        dx: &mut DX,
        dw: &mut DW,
        n: usize,
        d: usize,
    ) -> Result<()> {
        if n == 0 || d == 0 {
            return Ok(());
        }
        let (ni, di) = (n as i32, d as i32);
        let (dyp, _gdy) = dy.device_ptr(&env.stream);
        let (xp, _gx) = x.device_ptr(&env.stream);
        let (wp, _gw) = w.device_ptr(&env.stream);
        let (rp, _gr) = inv_rms.device_ptr(&env.stream);
        let (dxp, _gdx) = dx.device_ptr_mut(&env.stream);
        let (dwp, _gdw) = dw.device_ptr_mut(&env.stream);

        let block_dx = next_pow2_capped(d, 512);
        let cfg_dx = LaunchConfig {
            grid_dim: (n as u32, 1, 1),
            block_dim: (block_dx, 1, 1),
            shared_mem_bytes: block_dx * 4,
        };
        unsafe {
            env.stream
                .launch_builder(&self.rmsnorm_bwd_dx_bf16)
                .arg(&dyp)
                .arg(&xp)
                .arg(&wp)
                .arg(&rp)
                .arg(&dxp)
                .arg(&ni)
                .arg(&di)
                .launch(cfg_dx)?;
        }

        let block_dw = next_pow2_capped(n, 512);
        let cfg_dw = LaunchConfig {
            grid_dim: (d as u32, 1, 1),
            block_dim: (block_dw, 1, 1),
            shared_mem_bytes: block_dw * 4,
        };
        unsafe {
            env.stream
                .launch_builder(&self.rmsnorm_bwd_dw_bf16)
                .arg(&dyp)
                .arg(&xp)
                .arg(&rp)
                .arg(&dwp)
                .arg(&ni)
                .arg(&di)
                .launch(cfg_dw)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn sandwich_res_rmsnorm_fwd_bf16<
        A: DevicePtr<bf16>,
        B: DevicePtr<bf16>,
        W: DevicePtr<f32>,
        Z: DevicePtrMut<bf16>,
        Y: DevicePtrMut<bf16>,
        R: DevicePtrMut<f32>,
    >(
        &self,
        env: &CudaEnv,
        residual: &A,
        branch: &B,
        w: &W,
        z_out: &mut Z,
        y_out: &mut Y,
        inv_rms: &mut R,
        n: usize,
        d: usize,
        scale: f32,
        eps: f32,
    ) -> Result<()> {
        if n == 0 || d == 0 {
            return Ok(());
        }
        let block = next_pow2_capped(d, 512);
        let cfg = LaunchConfig {
            grid_dim: (n as u32, 1, 1),
            block_dim: (block, 1, 1),
            shared_mem_bytes: block * 4,
        };
        let (ni, di) = (n as i32, d as i32);
        let (ap, _ga) = residual.device_ptr(&env.stream);
        let (bp, _gb) = branch.device_ptr(&env.stream);
        let (wp, _gw) = w.device_ptr(&env.stream);
        let (zp, _gz) = z_out.device_ptr_mut(&env.stream);
        let (yp, _gy) = y_out.device_ptr_mut(&env.stream);
        let (rp, _gr) = inv_rms.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.sandwich_res_rmsnorm_fwd_bf16)
                .arg(&ap)
                .arg(&bp)
                .arg(&wp)
                .arg(&zp)
                .arg(&yp)
                .arg(&rp)
                .arg(&ni)
                .arg(&di)
                .arg(&scale)
                .arg(&eps)
                .launch(cfg)?;
        }
        Ok(())
    }

    /// Fused Sandwich Residual + RMSNorm BF16 backward:
    /// computes `d_residual = dz` (BF16), `d_branch = scale * dz` (BF16), and accumulates `dw` (FP32, deterministic).
    #[allow(clippy::too_many_arguments)]
    pub fn sandwich_res_rmsnorm_bwd_bf16<
        DY: DevicePtr<bf16>,
        Z: DevicePtr<bf16>,
        W: DevicePtr<f32>,
        R: DevicePtr<f32>,
        DR: DevicePtrMut<bf16>,
        DB: DevicePtrMut<bf16>,
        DW: DevicePtrMut<f32>,
    >(
        &self,
        env: &CudaEnv,
        dy: &DY,
        z: &Z,
        w: &W,
        inv_rms: &R,
        d_residual: &mut DR,
        d_branch: &mut DB,
        dw: &mut DW,
        n: usize,
        d: usize,
        scale: f32,
    ) -> Result<()> {
        if n == 0 || d == 0 {
            return Ok(());
        }
        let (ni, di) = (n as i32, d as i32);
        let (dyp, _gdy) = dy.device_ptr(&env.stream);
        let (zp, _gz) = z.device_ptr(&env.stream);
        let (wp, _gw) = w.device_ptr(&env.stream);
        let (rp, _gr) = inv_rms.device_ptr(&env.stream);
        let (drp, _gdr) = d_residual.device_ptr_mut(&env.stream);
        let (dbp, _gdb) = d_branch.device_ptr_mut(&env.stream);
        let (dwp, _gdw) = dw.device_ptr_mut(&env.stream);

        let block_dx = next_pow2_capped(d, 512);
        let cfg_dx = LaunchConfig {
            grid_dim: (n as u32, 1, 1),
            block_dim: (block_dx, 1, 1),
            shared_mem_bytes: block_dx * 4,
        };
        unsafe {
            env.stream
                .launch_builder(&self.sandwich_res_rmsnorm_bwd_dx_bf16)
                .arg(&dyp)
                .arg(&zp)
                .arg(&wp)
                .arg(&rp)
                .arg(&drp)
                .arg(&dbp)
                .arg(&ni)
                .arg(&di)
                .arg(&scale)
                .launch(cfg_dx)?;
        }

        let block_dw = next_pow2_capped(n, 512);
        let cfg_dw = LaunchConfig {
            grid_dim: (d as u32, 1, 1),
            block_dim: (block_dw, 1, 1),
            shared_mem_bytes: block_dw * 4,
        };
        unsafe {
            env.stream
                .launch_builder(&self.rmsnorm_bwd_dw_bf16)
                .arg(&dyp)
                .arg(&zp)
                .arg(&rp)
                .arg(&dwp)
                .arg(&ni)
                .arg(&di)
                .launch(cfg_dw)?;
        }
        Ok(())
    }
}
