//! Write-gate and read-gate blend launchers (FP32 and BF16).

use super::*;

impl KernelBank {
    #[allow(clippy::too_many_arguments)]
    pub fn write_gate_fwd<
        X0: DevicePtr<f32>,
        H1: DevicePtr<f32>,
        Z: DevicePtr<f32>,
        X1: DevicePtrMut<f32>,
    >(
        &self,
        env: &CudaEnv,
        x0: &X0,
        h1: &H1,
        z: &Z,
        x1: &mut X1,
        n: usize,
        d: usize,
        beta_dim: usize,
    ) -> Result<()> {
        let cfg = LaunchConfig::for_num_elems((n * d) as u32);
        let (ni, di, bd) = (n as i32, d as i32, beta_dim as i32);
        let (x0p, _gx0) = x0.device_ptr(&env.stream);
        let (h1p, _gh1) = h1.device_ptr(&env.stream);
        let (zp, _gz) = z.device_ptr(&env.stream);
        let (x1p, _gx1) = x1.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.write_gate_fwd)
                .arg(&x0p)
                .arg(&h1p)
                .arg(&zp)
                .arg(&x1p)
                .arg(&ni)
                .arg(&di)
                .arg(&bd)
                .launch(cfg)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn write_gate_bwd<
        DY: DevicePtr<f32>,
        X0: DevicePtr<f32>,
        H1: DevicePtr<f32>,
        Z: DevicePtr<f32>,
        DX0: DevicePtrMut<f32>,
        DH1: DevicePtrMut<f32>,
        DZ: DevicePtrMut<f32>,
    >(
        &self,
        env: &CudaEnv,
        dy: &DY,
        x0: &X0,
        h1: &H1,
        z: &Z,
        dx0: &mut DX0,
        dh1: &mut DH1,
        dz: &mut DZ,
        n: usize,
        d: usize,
        beta_dim: usize,
    ) -> Result<()> {
        let block = next_pow2_capped(d, 512);
        let cfg = LaunchConfig {
            grid_dim: (n as u32, 1, 1),
            block_dim: (block, 1, 1),
            shared_mem_bytes: block * 4,
        };
        let (ni, di, bd) = (n as i32, d as i32, beta_dim as i32);
        let (dyp, _gdy) = dy.device_ptr(&env.stream);
        let (x0p, _gx0) = x0.device_ptr(&env.stream);
        let (h1p, _gh1) = h1.device_ptr(&env.stream);
        let (zp, _gz) = z.device_ptr(&env.stream);
        let (dx0p, _gdx0) = dx0.device_ptr_mut(&env.stream);
        let (dh1p, _gdh1) = dh1.device_ptr_mut(&env.stream);
        let (dzp, _gdz) = dz.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.write_gate_bwd)
                .arg(&dyp)
                .arg(&x0p)
                .arg(&h1p)
                .arg(&zp)
                .arg(&dx0p)
                .arg(&dh1p)
                .arg(&dzp)
                .arg(&ni)
                .arg(&di)
                .arg(&bd)
                .launch(cfg)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn read_gate_blend_fwd<
        X: DevicePtr<f32>,
        MA: DevicePtr<f32>,
        MB: DevicePtr<f32>,
        G: DevicePtr<f32>,
        WA: DevicePtr<f32>,
        WB: DevicePtr<f32>,
        Y: DevicePtrMut<f32>,
    >(
        &self,
        env: &CudaEnv,
        x: &X,
        ma: &MA,
        mb: &MB,
        gate: &G,
        wa: &WA,
        wb: &WB,
        y: &mut Y,
        n: usize,
        d: usize,
    ) -> Result<()> {
        let cfg = LaunchConfig::for_num_elems((n * d) as u32);
        let (ni, di) = (n as i32, d as i32);
        let (xp, _gx) = x.device_ptr(&env.stream);
        let (map, _gma) = ma.device_ptr(&env.stream);
        let (mbp, _gmb) = mb.device_ptr(&env.stream);
        let (gp, _gg) = gate.device_ptr(&env.stream);
        let (wap, _gwa) = wa.device_ptr(&env.stream);
        let (wbp, _gwb) = wb.device_ptr(&env.stream);
        let (yp, _gy) = y.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.read_gate_blend_fwd)
                .arg(&xp)
                .arg(&map)
                .arg(&mbp)
                .arg(&gp)
                .arg(&wap)
                .arg(&wbp)
                .arg(&yp)
                .arg(&ni)
                .arg(&di)
                .launch(cfg)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn read_gate_blend_bwd<
        DY: DevicePtr<f32>,
        MA: DevicePtr<f32>,
        MB: DevicePtr<f32>,
        G: DevicePtr<f32>,
        WA: DevicePtr<f32>,
        WB: DevicePtr<f32>,
        DX: DevicePtrMut<f32>,
        DMA: DevicePtrMut<f32>,
        DMB: DevicePtrMut<f32>,
        DG: DevicePtrMut<f32>,
        DWA: DevicePtrMut<f32>,
        DWB: DevicePtrMut<f32>,
    >(
        &self,
        env: &CudaEnv,
        dy: &DY,
        ma: &MA,
        mb: &MB,
        gate: &G,
        wa: &WA,
        wb: &WB,
        dx: &mut DX,
        dma: &mut DMA,
        dmb: &mut DMB,
        dgate: &mut DG,
        dwa: &mut DWA,
        dwb: &mut DWB,
        n: usize,
        d: usize,
    ) -> Result<()> {
        let (ni, di) = (n as i32, d as i32);
        let (dyp, _gdy) = dy.device_ptr(&env.stream);
        let (map, _gma) = ma.device_ptr(&env.stream);
        let (mbp, _gmb) = mb.device_ptr(&env.stream);
        let (gp, _gg) = gate.device_ptr(&env.stream);
        let (wap, _gwa) = wa.device_ptr(&env.stream);
        let (wbp, _gwb) = wb.device_ptr(&env.stream);
        let (dxp, _gdx) = dx.device_ptr_mut(&env.stream);
        let (dmap, _gdma) = dma.device_ptr_mut(&env.stream);
        let (dmbp, _gdmb) = dmb.device_ptr_mut(&env.stream);
        let (dgp, _gdg) = dgate.device_ptr_mut(&env.stream);
        let (dwap, _gdwa) = dwa.device_ptr_mut(&env.stream);
        let (dwbp, _gdwb) = dwb.device_ptr_mut(&env.stream);

        let cfg_in = LaunchConfig::for_num_elems((n * d) as u32);
        unsafe {
            env.stream
                .launch_builder(&self.read_gate_blend_bwd_in)
                .arg(&dyp)
                .arg(&gp)
                .arg(&wap)
                .arg(&wbp)
                .arg(&dxp)
                .arg(&dmap)
                .arg(&dmbp)
                .arg(&ni)
                .arg(&di)
                .launch(cfg_in)?;
        }
        let block = next_pow2_capped(n, 512);
        let cfg_p = LaunchConfig {
            grid_dim: (d as u32, 1, 1),
            block_dim: (block, 1, 1),
            shared_mem_bytes: block * 4,
        };
        unsafe {
            env.stream
                .launch_builder(&self.read_gate_blend_bwd_param)
                .arg(&dyp)
                .arg(&map)
                .arg(&mbp)
                .arg(&gp)
                .arg(&wap)
                .arg(&wbp)
                .arg(&dgp)
                .arg(&dwap)
                .arg(&dwbp)
                .arg(&ni)
                .arg(&di)
                .launch(cfg_p)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn write_gate_fwd_bf16<
        X0: DevicePtr<bf16>,
        H1: DevicePtr<bf16>,
        Z: DevicePtr<bf16>,
        X1: DevicePtrMut<bf16>,
    >(
        &self,
        env: &CudaEnv,
        x0: &X0,
        h1: &H1,
        z: &Z,
        x1: &mut X1,
        n: usize,
        d: usize,
        beta_dim: usize,
    ) -> Result<()> {
        if n == 0 || d == 0 {
            return Ok(());
        }
        let cfg = LaunchConfig::for_num_elems((n * d) as u32);
        let (ni, di, bd) = (n as i32, d as i32, beta_dim as i32);
        let (x0p, _gx0) = x0.device_ptr(&env.stream);
        let (h1p, _gh1) = h1.device_ptr(&env.stream);
        let (zp, _gz) = z.device_ptr(&env.stream);
        let (x1p, _gx1) = x1.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.write_gate_fwd_bf16)
                .arg(&x0p)
                .arg(&h1p)
                .arg(&zp)
                .arg(&x1p)
                .arg(&ni)
                .arg(&di)
                .arg(&bd)
                .launch(cfg)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn write_gate_bwd_bf16<
        DY: DevicePtr<bf16>,
        X0: DevicePtr<bf16>,
        H1: DevicePtr<bf16>,
        Z: DevicePtr<bf16>,
        DX0: DevicePtrMut<bf16>,
        DH1: DevicePtrMut<bf16>,
        DZ: DevicePtrMut<bf16>,
    >(
        &self,
        env: &CudaEnv,
        dy: &DY,
        x0: &X0,
        h1: &H1,
        z: &Z,
        dx0: &mut DX0,
        dh1: &mut DH1,
        dz: &mut DZ,
        n: usize,
        d: usize,
        beta_dim: usize,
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
        let (ni, di, bd) = (n as i32, d as i32, beta_dim as i32);
        let (dyp, _gdy) = dy.device_ptr(&env.stream);
        let (x0p, _gx0) = x0.device_ptr(&env.stream);
        let (h1p, _gh1) = h1.device_ptr(&env.stream);
        let (zp, _gz) = z.device_ptr(&env.stream);
        let (dx0p, _gdx0) = dx0.device_ptr_mut(&env.stream);
        let (dh1p, _gdh1) = dh1.device_ptr_mut(&env.stream);
        let (dzp, _gdz) = dz.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.write_gate_bwd_bf16)
                .arg(&dyp)
                .arg(&x0p)
                .arg(&h1p)
                .arg(&zp)
                .arg(&dx0p)
                .arg(&dh1p)
                .arg(&dzp)
                .arg(&ni)
                .arg(&di)
                .arg(&bd)
                .launch(cfg)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn read_gate_blend_fwd_bf16<
        X: DevicePtr<bf16>,
        MA: DevicePtr<bf16>,
        MB: DevicePtr<bf16>,
        G: DevicePtr<f32>,
        WA: DevicePtr<f32>,
        WB: DevicePtr<f32>,
        Y: DevicePtrMut<bf16>,
    >(
        &self,
        env: &CudaEnv,
        x: &X,
        ma: &MA,
        mb: &MB,
        gate: &G,
        wa: &WA,
        wb: &WB,
        y: &mut Y,
        n: usize,
        d: usize,
    ) -> Result<()> {
        if n == 0 || d == 0 {
            return Ok(());
        }
        let cfg = LaunchConfig::for_num_elems((n * d) as u32);
        let (ni, di) = (n as i32, d as i32);
        let (xp, _gx) = x.device_ptr(&env.stream);
        let (map, _gma) = ma.device_ptr(&env.stream);
        let (mbp, _gmb) = mb.device_ptr(&env.stream);
        let (gp, _gg) = gate.device_ptr(&env.stream);
        let (wap, _gwa) = wa.device_ptr(&env.stream);
        let (wbp, _gwb) = wb.device_ptr(&env.stream);
        let (yp, _gy) = y.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.read_gate_blend_fwd_bf16)
                .arg(&xp)
                .arg(&map)
                .arg(&mbp)
                .arg(&gp)
                .arg(&wap)
                .arg(&wbp)
                .arg(&yp)
                .arg(&ni)
                .arg(&di)
                .launch(cfg)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn read_gate_blend_bwd_bf16<
        DY: DevicePtr<bf16>,
        MA: DevicePtr<bf16>,
        MB: DevicePtr<bf16>,
        G: DevicePtr<f32>,
        WA: DevicePtr<f32>,
        WB: DevicePtr<f32>,
        DX: DevicePtrMut<bf16>,
        DMA: DevicePtrMut<bf16>,
        DMB: DevicePtrMut<bf16>,
        DG: DevicePtrMut<f32>,
        DWA: DevicePtrMut<f32>,
        DWB: DevicePtrMut<f32>,
    >(
        &self,
        env: &CudaEnv,
        dy: &DY,
        ma: &MA,
        mb: &MB,
        gate: &G,
        wa: &WA,
        wb: &WB,
        dx: &mut DX,
        dma: &mut DMA,
        dmb: &mut DMB,
        dgate: &mut DG,
        dwa: &mut DWA,
        dwb: &mut DWB,
        n: usize,
        d: usize,
    ) -> Result<()> {
        if n == 0 || d == 0 {
            return Ok(());
        }
        let (ni, di) = (n as i32, d as i32);
        let (dyp, _gdy) = dy.device_ptr(&env.stream);
        let (map, _gma) = ma.device_ptr(&env.stream);
        let (mbp, _gmb) = mb.device_ptr(&env.stream);
        let (gp, _gg) = gate.device_ptr(&env.stream);
        let (wap, _gwa) = wa.device_ptr(&env.stream);
        let (wbp, _gwb) = wb.device_ptr(&env.stream);
        let (dxp, _gdx) = dx.device_ptr_mut(&env.stream);
        let (dmap, _gdma) = dma.device_ptr_mut(&env.stream);
        let (dmbp, _gdmb) = dmb.device_ptr_mut(&env.stream);
        let (dgp, _gdg) = dgate.device_ptr_mut(&env.stream);
        let (dwap, _gdwa) = dwa.device_ptr_mut(&env.stream);
        let (dwbp, _gdwb) = dwb.device_ptr_mut(&env.stream);

        let cfg_in = LaunchConfig::for_num_elems((n * d) as u32);
        unsafe {
            env.stream
                .launch_builder(&self.read_gate_blend_bwd_in_bf16)
                .arg(&dyp)
                .arg(&gp)
                .arg(&wap)
                .arg(&wbp)
                .arg(&dxp)
                .arg(&dmap)
                .arg(&dmbp)
                .arg(&ni)
                .arg(&di)
                .launch(cfg_in)?;
        }
        let block = next_pow2_capped(n, 512);
        let cfg_p = LaunchConfig {
            grid_dim: (d as u32, 1, 1),
            block_dim: (block, 1, 1),
            shared_mem_bytes: block * 4,
        };
        unsafe {
            env.stream
                .launch_builder(&self.read_gate_blend_bwd_param_bf16)
                .arg(&dyp)
                .arg(&map)
                .arg(&mbp)
                .arg(&gp)
                .arg(&wap)
                .arg(&wbp)
                .arg(&dgp)
                .arg(&dwap)
                .arg(&dwbp)
                .arg(&ni)
                .arg(&di)
                .launch(cfg_p)?;
        }
        Ok(())
    }
}
