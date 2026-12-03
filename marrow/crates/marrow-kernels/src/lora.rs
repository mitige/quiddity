//! LoRA adapter forward/backward launchers (FP32 and BF16).

use super::*;

impl KernelBank {
    /// Per-pass LoRA forward: y += scale * (x @ A) @ B (accumulates into y if add_to_y else overwrites).
    #[allow(clippy::too_many_arguments)]
    pub fn lora_fwd_f32(
        &self,
        env: &CudaEnv,
        x: &CudaSlice<f32>,
        a: &CudaSlice<f32>,
        b: &CudaSlice<f32>,
        tmp_r: &mut CudaSlice<f32>,
        y: &mut CudaSlice<f32>,
        n: usize,
        d_in: usize,
        r: usize,
        d_out: usize,
        scale: f32,
        add_to_y: bool,
        strict_fp32: bool,
    ) -> Result<()> {
        let beta_y = if add_to_y { 1.0f32 } else { 0.0f32 };
        if strict_fp32 {
            env.gemm_f32_strict(false, false, n, r, d_in, 1.0, x, a, 0.0, tmp_r)?;
            env.gemm_f32_strict(false, false, n, d_out, r, scale, tmp_r, b, beta_y, y)?;
        } else {
            env.gemm_f32_tf32(false, false, n, r, d_in, 1.0, x, a, 0.0, tmp_r)?;
            env.gemm_f32_tf32(false, false, n, d_out, r, scale, tmp_r, b, beta_y, y)?;
        }
        Ok(())
    }

    /// Per-pass LoRA backward: accumulates into dx, da, db.
    #[allow(clippy::too_many_arguments)]
    pub fn lora_bwd_f32(
        &self,
        env: &CudaEnv,
        dy: &CudaSlice<f32>,
        x: &CudaSlice<f32>,
        a: &CudaSlice<f32>,
        b: &CudaSlice<f32>,
        tmp_r: &CudaSlice<f32>,
        dtmp_r: &mut CudaSlice<f32>,
        dx: &mut CudaSlice<f32>,
        da: &mut CudaSlice<f32>,
        db: &mut CudaSlice<f32>,
        n: usize,
        d_in: usize,
        r: usize,
        d_out: usize,
        scale: f32,
        strict_fp32: bool,
    ) -> Result<()> {
        if strict_fp32 {
            env.gemm_f32_strict(true, false, r, d_out, n, scale, tmp_r, dy, 1.0, db)?;
            env.gemm_f32_strict(false, true, n, r, d_out, scale, dy, b, 0.0, dtmp_r)?;
            env.gemm_f32_strict(true, false, d_in, r, n, 1.0, x, dtmp_r, 1.0, da)?;
            env.gemm_f32_strict(false, true, n, d_in, r, 1.0, dtmp_r, a, 1.0, dx)?;
        } else {
            env.gemm_f32_tf32(true, false, r, d_out, n, scale, tmp_r, dy, 1.0, db)?;
            env.gemm_f32_tf32(false, true, n, r, d_out, scale, dy, b, 0.0, dtmp_r)?;
            env.gemm_f32_tf32(true, false, d_in, r, n, 1.0, x, dtmp_r, 1.0, da)?;
            env.gemm_f32_tf32(false, true, n, d_in, r, 1.0, dtmp_r, a, 1.0, dx)?;
        }
        Ok(())
    }

    /// Per-pass BF16 LoRA forward: `y += scale * (x @ A) @ B` (or overwrite when `!add_to_y`).
    #[allow(clippy::too_many_arguments)]
    pub fn lora_fwd_bf16<
        X: DevicePtr<bf16>,
        A: DevicePtr<bf16>,
        B: DevicePtr<bf16>,
        T: DevicePtrMut<bf16> + DevicePtr<bf16>,
        Y: DevicePtrMut<bf16>,
    >(
        &self,
        env: &CudaEnv,
        x: &X,
        a: &A,
        b: &B,
        tmp_r: &mut T,
        y: &mut Y,
        n: usize,
        d_in: usize,
        r: usize,
        d_out: usize,
        scale: f32,
        add_to_y: bool,
    ) -> Result<()> {
        let beta_y = if add_to_y { 1.0f32 } else { 0.0f32 };
        env.gemm_bf16(false, false, n, r, d_in, 1.0, x, a, 0.0, tmp_r)?;
        env.gemm_bf16(false, false, n, d_out, r, scale, tmp_r, b, beta_y, y)?;
        Ok(())
    }

    /// Per-pass BF16 LoRA backward: accumulates `da` and `db` directly in FP32, and accumulates `dx` in BF16.
    #[allow(clippy::too_many_arguments)]
    pub fn lora_bwd_bf16<
        DY: DevicePtr<bf16>,
        X: DevicePtr<bf16>,
        A: DevicePtr<bf16>,
        B: DevicePtr<bf16>,
        TR: DevicePtr<bf16>,
        DTR: DevicePtrMut<bf16> + DevicePtr<bf16>,
        DX: DevicePtrMut<bf16>,
        DA: DevicePtrMut<f32>,
        DB: DevicePtrMut<f32>,
    >(
        &self,
        env: &CudaEnv,
        dy: &DY,
        x: &X,
        a: &A,
        b: &B,
        tmp_r: &TR,
        dtmp_r: &mut DTR,
        dx: &mut DX,
        da: &mut DA,
        db: &mut DB,
        n: usize,
        d_in: usize,
        r: usize,
        d_out: usize,
        scale: f32,
    ) -> Result<()> {
        env.gemm_bf16_to_f32(true, false, r, d_out, n, scale, tmp_r, dy, 1.0, db)?;
        env.gemm_bf16(false, true, n, r, d_out, scale, dy, b, 0.0, dtmp_r)?;
        env.gemm_bf16_to_f32(true, false, d_in, r, n, 1.0, x, dtmp_r, 1.0, da)?;
        env.gemm_bf16(false, true, n, d_in, r, 1.0, dtmp_r, a, 1.0, dx)?;
        Ok(())
    }
}
