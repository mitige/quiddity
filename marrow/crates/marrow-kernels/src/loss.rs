//! Chunked cross-entropy and per-row KL-divergence launchers.

use super::*;

impl KernelBank {
    #[allow(clippy::too_many_arguments)]
    pub fn ce_chunk_fwd_bwd<
        L: DevicePtr<f32>,
        T: DevicePtr<i32>,
        LO: DevicePtrMut<f32>,
        DL: DevicePtrMut<f32>,
    >(
        &self,
        env: &CudaEnv,
        logits: &L,
        targets: &T,
        losses: &mut LO,
        dlogits: &mut DL,
        c: usize,
        v: usize,
        grad_scale: f32,
    ) -> Result<()> {
        let block = next_pow2_capped(v, 512);
        let cfg = LaunchConfig {
            grid_dim: (c as u32, 1, 1),
            block_dim: (block, 1, 1),
            shared_mem_bytes: block * 4,
        };
        let (ci, vi) = (c as i32, v as i32);
        let (lp, _gl) = logits.device_ptr(&env.stream);
        let (tp, _gt) = targets.device_ptr(&env.stream);
        let (lop, _glo) = losses.device_ptr_mut(&env.stream);
        let (dlp, _gdl) = dlogits.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.ce_chunk_fwd_bwd)
                .arg(&lp)
                .arg(&tp)
                .arg(&lop)
                .arg(&dlp)
                .arg(&ci)
                .arg(&vi)
                .arg(&grad_scale)
                .launch(cfg)?;
        }
        Ok(())
    }

    pub fn kl_div_rows(
        &self,
        env: &CudaEnv,
        logits_p: &CudaSlice<f32>,
        logits_q: &CudaSlice<f32>,
        kl_out: &mut CudaSlice<f32>,
        n: usize,
        v: usize,
    ) -> Result<()> {
        let block = next_pow2_capped(v, 512);
        let cfg = LaunchConfig {
            grid_dim: (n as u32, 1, 1),
            block_dim: (block, 1, 1),
            shared_mem_bytes: block * 4,
        };
        let (ni, vi) = (n as i32, v as i32);
        unsafe {
            env.stream
                .launch_builder(&self.kl_div_rows)
                .arg(logits_p)
                .arg(logits_q)
                .arg(kl_out)
                .arg(&ni)
                .arg(&vi)
                .launch(cfg)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn ce_chunk_fwd_bwd_bf16<
        L: DevicePtr<bf16>,
        T: DevicePtr<i32>,
        LO: DevicePtrMut<f32>,
        DL: DevicePtrMut<bf16>,
    >(
        &self,
        env: &CudaEnv,
        logits: &L,
        targets: &T,
        losses: &mut LO,
        target_logprobs: Option<&mut CudaSlice<f32>>,
        dlogits: &mut DL,
        c: usize,
        v: usize,
        grad_scale: f32,
    ) -> Result<()> {
        if c == 0 || v == 0 {
            return Ok(());
        }
        let block = next_pow2_capped(v, 512);
        let cfg = LaunchConfig {
            grid_dim: (c as u32, 1, 1),
            block_dim: (block, 1, 1),
            shared_mem_bytes: block * 4,
        };
        let (ci, vi) = (c as i32, v as i32);
        let (lp, _gl) = logits.device_ptr(&env.stream);
        let (tp, _gt) = targets.device_ptr(&env.stream);
        let (lop, _glo) = losses.device_ptr_mut(&env.stream);
        let tl_guard = target_logprobs.map(|tl| tl.device_ptr_mut(&env.stream));
        let tlp: u64 = tl_guard.as_ref().map(|(p, _)| *p).unwrap_or(0);
        let (dlp, _gdl) = dlogits.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.ce_chunk_fwd_bwd_bf16)
                .arg(&lp)
                .arg(&tp)
                .arg(&lop)
                .arg(&tlp)
                .arg(&dlp)
                .arg(&ci)
                .arg(&vi)
                .arg(&grad_scale)
                .launch(cfg)?;
        }
        Ok(())
    }

    pub fn kl_div_rows_bf16<P: DevicePtr<bf16>, Q: DevicePtr<bf16>, K: DevicePtrMut<f32>>(
        &self,
        env: &CudaEnv,
        logits_p: &P,
        logits_q: &Q,
        kl_out: &mut K,
        n: usize,
        v: usize,
    ) -> Result<()> {
        if n == 0 || v == 0 {
            return Ok(());
        }
        let block = next_pow2_capped(v, 512);
        let cfg = LaunchConfig {
            grid_dim: (n as u32, 1, 1),
            block_dim: (block, 1, 1),
            shared_mem_bytes: block * 4,
        };
        let (ni, vi) = (n as i32, v as i32);
        let (pp, _gp) = logits_p.device_ptr(&env.stream);
        let (qp, _gq) = logits_q.device_ptr(&env.stream);
        let (kp, _gk) = kl_out.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.kl_div_rows_bf16)
                .arg(&pp)
                .arg(&qp)
                .arg(&kp)
                .arg(&ni)
                .arg(&vi)
                .launch(cfg)?;
        }
        Ok(())
    }
}
