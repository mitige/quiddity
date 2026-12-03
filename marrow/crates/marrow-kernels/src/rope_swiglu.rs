//! RoPE and SwiGLU launchers (FP32 and BF16, with KV-cache position offsets).

use super::*;

impl KernelBank {
    #[allow(clippy::too_many_arguments)]
    pub fn rope<X: DevicePtr<f32>, Y: DevicePtrMut<f32>>(
        &self,
        env: &CudaEnv,
        x: &X,
        y: &mut Y,
        b: usize,
        t: usize,
        h: usize,
        dh: usize,
        base_theta: f32,
        is_backward: bool,
    ) -> Result<()> {
        if dh % 2 != 0 {
            return Err(anyhow!("RoPE requires even Dh, got {dh}"));
        }
        let total_pairs = b * t * h * (dh / 2);
        let cfg = LaunchConfig::for_num_elems(total_pairs as u32);
        let (bi, ti, hi, dhi, bw) = (
            b as i32,
            t as i32,
            h as i32,
            dh as i32,
            if is_backward { 1i32 } else { 0i32 },
        );
        let (xp, _gx) = x.device_ptr(&env.stream);
        let (yp, _gy) = y.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.rope)
                .arg(&xp)
                .arg(&yp)
                .arg(&bi)
                .arg(&ti)
                .arg(&hi)
                .arg(&dhi)
                .arg(&base_theta)
                .arg(&bw)
                .launch(cfg)?;
        }
        Ok(())
    }

    pub fn swiglu_fwd<U: DevicePtr<f32>, V: DevicePtr<f32>, Y: DevicePtrMut<f32>>(
        &self,
        env: &CudaEnv,
        u: &U,
        v: &V,
        y: &mut Y,
        total: usize,
    ) -> Result<()> {
        let cfg = LaunchConfig::for_num_elems(total as u32);
        let tot = total as i32;
        let (up, _gu) = u.device_ptr(&env.stream);
        let (vp, _gv) = v.device_ptr(&env.stream);
        let (yp, _gy) = y.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.swiglu_fwd)
                .arg(&up)
                .arg(&vp)
                .arg(&yp)
                .arg(&tot)
                .launch(cfg)?;
        }
        Ok(())
    }

    pub fn swiglu_bwd<
        DY: DevicePtr<f32>,
        U: DevicePtr<f32>,
        V: DevicePtr<f32>,
        DU: DevicePtrMut<f32>,
        DV: DevicePtrMut<f32>,
    >(
        &self,
        env: &CudaEnv,
        dy: &DY,
        u: &U,
        v: &V,
        du: &mut DU,
        dv: &mut DV,
        total: usize,
    ) -> Result<()> {
        let cfg = LaunchConfig::for_num_elems(total as u32);
        let tot = total as i32;
        let (dyp, _gdy) = dy.device_ptr(&env.stream);
        let (up, _gu) = u.device_ptr(&env.stream);
        let (vp, _gv) = v.device_ptr(&env.stream);
        let (dup, _gdu) = du.device_ptr_mut(&env.stream);
        let (dvp, _gdv) = dv.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.swiglu_bwd)
                .arg(&dyp)
                .arg(&up)
                .arg(&vp)
                .arg(&dup)
                .arg(&dvp)
                .arg(&tot)
                .launch(cfg)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn rope_f32_offset<X: DevicePtr<f32>, Y: DevicePtrMut<f32>>(
        &self,
        env: &CudaEnv,
        x: &X,
        y: &mut Y,
        b: usize,
        t: usize,
        h: usize,
        dh: usize,
        base_theta: f32,
        pos_offset: usize,
        is_backward: bool,
    ) -> Result<()> {
        if dh % 2 != 0 {
            return Err(anyhow!("RoPE requires even Dh, got {dh}"));
        }
        let total_pairs = b * t * h * (dh / 2);
        if total_pairs == 0 {
            return Ok(());
        }
        let cfg = LaunchConfig::for_num_elems(total_pairs as u32);
        let (bi, ti, hi, dhi, posi, bw) = (
            b as i32,
            t as i32,
            h as i32,
            dh as i32,
            pos_offset as i32,
            if is_backward { 1i32 } else { 0i32 },
        );
        let (xp, _gx) = x.device_ptr(&env.stream);
        let (yp, _gy) = y.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.rope_f32_offset)
                .arg(&xp)
                .arg(&yp)
                .arg(&bi)
                .arg(&ti)
                .arg(&hi)
                .arg(&dhi)
                .arg(&base_theta)
                .arg(&posi)
                .arg(&bw)
                .launch(cfg)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn rope_bf16_offset<X: DevicePtr<bf16>, Y: DevicePtrMut<bf16>>(
        &self,
        env: &CudaEnv,
        x: &X,
        y: &mut Y,
        b: usize,
        t: usize,
        h: usize,
        dh: usize,
        base_theta: f32,
        pos_offset: usize,
        is_backward: bool,
    ) -> Result<()> {
        if dh % 2 != 0 {
            return Err(anyhow!("RoPE requires even Dh, got {dh}"));
        }
        let total_pairs = b * t * h * (dh / 2);
        if total_pairs == 0 {
            return Ok(());
        }
        let cfg = LaunchConfig::for_num_elems(total_pairs as u32);
        let (bi, ti, hi, dhi, posi, bw) = (
            b as i32,
            t as i32,
            h as i32,
            dh as i32,
            pos_offset as i32,
            if is_backward { 1i32 } else { 0i32 },
        );
        let (xp, _gx) = x.device_ptr(&env.stream);
        let (yp, _gy) = y.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.rope_bf16_offset)
                .arg(&xp)
                .arg(&yp)
                .arg(&bi)
                .arg(&ti)
                .arg(&hi)
                .arg(&dhi)
                .arg(&base_theta)
                .arg(&posi)
                .arg(&bw)
                .launch(cfg)?;
        }
        Ok(())
    }

    pub fn swiglu_fwd_bf16<U: DevicePtr<bf16>, V: DevicePtr<bf16>, Y: DevicePtrMut<bf16>>(
        &self,
        env: &CudaEnv,
        u: &U,
        v: &V,
        y: &mut Y,
        total: usize,
    ) -> Result<()> {
        if total == 0 {
            return Ok(());
        }
        let cfg = LaunchConfig::for_num_elems(total as u32);
        let tot = total as i32;
        let (up, _gu) = u.device_ptr(&env.stream);
        let (vp, _gv) = v.device_ptr(&env.stream);
        let (yp, _gy) = y.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.swiglu_fwd_bf16)
                .arg(&up)
                .arg(&vp)
                .arg(&yp)
                .arg(&tot)
                .launch(cfg)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn swiglu_bwd_bf16<
        DY: DevicePtr<bf16>,
        U: DevicePtr<bf16>,
        V: DevicePtr<bf16>,
        DU: DevicePtrMut<bf16>,
        DV: DevicePtrMut<bf16>,
    >(
        &self,
        env: &CudaEnv,
        dy: &DY,
        u: &U,
        v: &V,
        du: &mut DU,
        dv: &mut DV,
        total: usize,
    ) -> Result<()> {
        if total == 0 {
            return Ok(());
        }
        let cfg = LaunchConfig::for_num_elems(total as u32);
        let tot = total as i32;
        let (dyp, _gdy) = dy.device_ptr(&env.stream);
        let (up, _gu) = u.device_ptr(&env.stream);
        let (vp, _gv) = v.device_ptr(&env.stream);
        let (dup, _gdu) = du.device_ptr_mut(&env.stream);
        let (dvp, _gdv) = dv.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.swiglu_bwd_bf16)
                .arg(&dyp)
                .arg(&up)
                .arg(&vp)
                .arg(&dup)
                .arg(&dvp)
                .arg(&tot)
                .launch(cfg)?;
        }
        Ok(())
    }
}
