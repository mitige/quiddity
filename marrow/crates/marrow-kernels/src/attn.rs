//! Attention launchers: flash attention (FP32 and BF16), tensor-core attention, KV-cached decode.

use super::*;

impl KernelBank {
    #[allow(clippy::too_many_arguments)]
    pub fn flash_attn_fwd<
        Q: DevicePtr<f32>,
        K: DevicePtr<f32>,
        V: DevicePtr<f32>,
        O: DevicePtrMut<f32>,
        L: DevicePtrMut<f32>,
    >(
        &self,
        env: &CudaEnv,
        q: &Q,
        k: &K,
        v: &V,
        o: &mut O,
        lse: &mut L,
        prefix_attn_mass: Option<&mut CudaSlice<f32>>,
        b: usize,
        t: usize,
        hq: usize,
        hkv: usize,
        dh: usize,
        scale: f32,
        causal: bool,
        prefix_len: usize,
    ) -> Result<()> {
        if dh > 128 {
            return Err(anyhow!("flash_attn_fwd supports Dh <= 128, got {dh}"));
        }
        const TILE_N: u32 = 32;
        const SUBWARP: u32 = 8;
        let q_tiles = (t as u32).div_ceil(TILE_N);
        let cfg = LaunchConfig {
            grid_dim: (q_tiles, (b * hq) as u32, 1),
            block_dim: (TILE_N * SUBWARP, 1, 1),
            shared_mem_bytes: 2 * TILE_N * (dh as u32) * 4,
        };
        let (bi, ti, hqi, hkvi, dhi, ci, pi) = (
            b as i32,
            t as i32,
            hq as i32,
            hkv as i32,
            dh as i32,
            if causal { 1i32 } else { 0i32 },
            prefix_len as i32,
        );
        let (qp, _gq) = q.device_ptr(&env.stream);
        let (kp, _gk) = k.device_ptr(&env.stream);
        let (vp, _gv) = v.device_ptr(&env.stream);
        let (op, _go) = o.device_ptr_mut(&env.stream);
        let (lp, _gl) = lse.device_ptr_mut(&env.stream);
        let pm_guard = prefix_attn_mass.map(|pm| pm.device_ptr_mut(&env.stream));
        let pm_ptr: u64 = pm_guard.as_ref().map(|(p, _)| *p).unwrap_or(0);

        unsafe {
            env.stream
                .launch_builder(&self.flash_attn_fwd)
                .arg(&qp)
                .arg(&kp)
                .arg(&vp)
                .arg(&op)
                .arg(&lp)
                .arg(&pm_ptr)
                .arg(&bi)
                .arg(&ti)
                .arg(&hqi)
                .arg(&hkvi)
                .arg(&dhi)
                .arg(&scale)
                .arg(&ci)
                .arg(&pi)
                .launch(cfg)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn flash_attn_bwd<
        Q: DevicePtr<f32>,
        K: DevicePtr<f32>,
        V: DevicePtr<f32>,
        O: DevicePtr<f32>,
        DO: DevicePtr<f32>,
        L: DevicePtr<f32>,
        DQ: DevicePtrMut<f32>,
        DK: DevicePtrMut<f32>,
        DV: DevicePtrMut<f32>,
    >(
        &self,
        env: &CudaEnv,
        q: &Q,
        k: &K,
        v: &V,
        o: &O,
        do_: &DO,
        lse: &L,
        d_scratch: &mut CudaSlice<f32>,
        dq: &mut DQ,
        dk: &mut DK,
        dv: &mut DV,
        b: usize,
        t: usize,
        hq: usize,
        hkv: usize,
        dh: usize,
        scale: f32,
        causal: bool,
    ) -> Result<()> {
        const TILE_N: u32 = 32;
        const SUBWARP: u32 = 8;
        let (bi, ti, hqi, hkvi, dhi, ci) = (
            b as i32,
            t as i32,
            hq as i32,
            hkv as i32,
            dh as i32,
            if causal { 1i32 } else { 0i32 },
        );

        let (qp, _gq) = q.device_ptr(&env.stream);
        let (kp, _gk) = k.device_ptr(&env.stream);
        let (vp, _gv) = v.device_ptr(&env.stream);
        let (op, _go) = o.device_ptr(&env.stream);
        let (dop, _gdo) = do_.device_ptr(&env.stream);
        let (lp, _gl) = lse.device_ptr(&env.stream);
        let (dp, _gd) = d_scratch.device_ptr_mut(&env.stream);
        let (dqp, _gdq) = dq.device_ptr_mut(&env.stream);
        let (dkp, _gdk) = dk.device_ptr_mut(&env.stream);
        let (dvp, _gdv) = dv.device_ptr_mut(&env.stream);

        let cfg_pre = LaunchConfig::for_num_elems((b * hq * t) as u32);
        unsafe {
            env.stream
                .launch_builder(&self.flash_attn_bwd_preprocess)
                .arg(&op)
                .arg(&dop)
                .arg(&dp)
                .arg(&bi)
                .arg(&ti)
                .arg(&hqi)
                .arg(&dhi)
                .launch(cfg_pre)?;
        }

        let tiles = (t as u32).div_ceil(TILE_N);
        let cfg_dq = LaunchConfig {
            grid_dim: (tiles, (b * hq) as u32, 1),
            block_dim: (TILE_N * SUBWARP, 1, 1),
            shared_mem_bytes: 2 * TILE_N * (dh as u32) * 4,
        };
        unsafe {
            env.stream
                .launch_builder(&self.flash_attn_bwd_dq)
                .arg(&qp)
                .arg(&kp)
                .arg(&vp)
                .arg(&dop)
                .arg(&lp)
                .arg(&dp)
                .arg(&dqp)
                .arg(&bi)
                .arg(&ti)
                .arg(&hqi)
                .arg(&hkvi)
                .arg(&dhi)
                .arg(&scale)
                .arg(&ci)
                .launch(cfg_dq)?;
        }

        let cfg_dkv = LaunchConfig {
            grid_dim: (tiles, (b * hkv) as u32, 1),
            block_dim: (TILE_N * SUBWARP, 1, 1),
            shared_mem_bytes: (2 * TILE_N * (dh as u32) + 2 * TILE_N) * 4,
        };
        unsafe {
            env.stream
                .launch_builder(&self.flash_attn_bwd_dkv)
                .arg(&qp)
                .arg(&kp)
                .arg(&vp)
                .arg(&dop)
                .arg(&lp)
                .arg(&dp)
                .arg(&dkp)
                .arg(&dvp)
                .arg(&bi)
                .arg(&ti)
                .arg(&hqi)
                .arg(&hkvi)
                .arg(&dhi)
                .arg(&scale)
                .arg(&ci)
                .launch(cfg_dkv)?;
        }
        Ok(())
    }

    /// Tensor-Core chunked-batch Causal GQA Attention forward (uses cuBLAS TF32/FP32 strided batched GEMM).
    /// Caps transient attention score VRAM to <= 256 MiB regardless of B and T (zero O(T^2) persistence across layers).
    #[allow(clippy::too_many_arguments)]
    pub fn tc_attn_fwd(
        &self,
        env: &CudaEnv,
        q: &CudaSlice<f32>,
        k: &CudaSlice<f32>,
        v: &CudaSlice<f32>,
        o: &mut CudaSlice<f32>,
        prefix_attn_mass: Option<&mut CudaSlice<f32>>,
        b: usize,
        t: usize,
        hq: usize,
        hkv: usize,
        dh: usize,
        scale: f32,
        causal: bool,
        prefix_len: usize,
        strict_fp32: bool,
    ) -> Result<()> {
        // Cap transient score tensor [b_chunk * hq, t, t] <= 256 MiB
        let bytes_per_b = (hq * t * t * 4).max(1);
        let b_chunk = (256 * 1024 * 1024 / bytes_per_b).clamp(1, b);

        let mut q_t = env.alloc_uninit_f32(b_chunk * hq * t * dh)?;
        let mut k_t = env.alloc_uninit_f32(b_chunk * hq * t * dh)?;
        let mut v_t = env.alloc_uninit_f32(b_chunk * hq * t * dh)?;
        let mut o_t = env.alloc_uninit_f32(b_chunk * hq * t * dh)?;
        let mut scores = env.alloc_uninit_f32(b_chunk * hq * t * t)?;
        let mut pm_opt = prefix_attn_mass;

        let mut b0 = 0usize;
        while b0 < b {
            let bc = (b - b0).min(b_chunk);
            let bh = bc * hq;
            let q_in = q.slice(b0 * t * hq * dh..(b0 + bc) * t * hq * dh);
            let k_in = k.slice(b0 * t * hkv * dh..(b0 + bc) * t * hkv * dh);
            let v_in = v.slice(b0 * t * hkv * dh..(b0 + bc) * t * hkv * dh);

            let mut qt_v = q_t.slice_mut(0..bh * t * dh);
            let mut kt_v = k_t.slice_mut(0..bh * t * dh);
            let mut vt_v = v_t.slice_mut(0..bh * t * dh);
            let mut ot_v = o_t.slice_mut(0..bh * t * dh);
            let mut sc_v = scores.slice_mut(0..bh * t * t);

            let (bci, ti, hqi, hkvi, dhi) = (bc as i32, t as i32, hq as i32, hkv as i32, dh as i32);
            let cfg_q = LaunchConfig::for_num_elems((bh * t * dh) as u32);
            {
                let (qp, _gq) = q_in.device_ptr(&env.stream);
                let (qtp, _gqt) = qt_v.device_ptr_mut(&env.stream);
                unsafe {
                    env.stream
                        .launch_builder(&self.bthd_to_bhtd_gqa)
                        .arg(&qp)
                        .arg(&qtp)
                        .arg(&bci)
                        .arg(&ti)
                        .arg(&hqi)
                        .arg(&hqi)
                        .arg(&dhi)
                        .launch(cfg_q)?;
                }
            }
            {
                let (kp, _gk) = k_in.device_ptr(&env.stream);
                let (ktp, _gkt) = kt_v.device_ptr_mut(&env.stream);
                unsafe {
                    env.stream
                        .launch_builder(&self.bthd_to_bhtd_gqa)
                        .arg(&kp)
                        .arg(&ktp)
                        .arg(&bci)
                        .arg(&ti)
                        .arg(&hkvi)
                        .arg(&hqi)
                        .arg(&dhi)
                        .launch(cfg_q)?;
                }
            }
            {
                let (vp, _gv) = v_in.device_ptr(&env.stream);
                let (vtp, _gvt) = vt_v.device_ptr_mut(&env.stream);
                unsafe {
                    env.stream
                        .launch_builder(&self.bthd_to_bhtd_gqa)
                        .arg(&vp)
                        .arg(&vtp)
                        .arg(&bci)
                        .arg(&ti)
                        .arg(&hkvi)
                        .arg(&hqi)
                        .arg(&dhi)
                        .launch(cfg_q)?;
                }
            }

            let qt_ro = q_t.slice(0..bh * t * dh);
            let kt_ro = k_t.slice(0..bh * t * dh);
            let vt_ro = v_t.slice(0..bh * t * dh);
            // S[bh, T, T] = Q[bh, T, Dh] @ K^T[bh, Dh, T]
            if strict_fp32 {
                env.gemm_strided_batched_f32_strict(
                    bh,
                    false,
                    true,
                    t,
                    t,
                    dh,
                    1.0,
                    &qt_ro,
                    t * dh,
                    &kt_ro,
                    t * dh,
                    0.0,
                    &mut sc_v,
                    t * t,
                )?;
            } else {
                env.gemm_strided_batched_f32_tf32(
                    bh,
                    false,
                    true,
                    t,
                    t,
                    dh,
                    1.0,
                    &qt_ro,
                    t * dh,
                    &kt_ro,
                    t * dh,
                    0.0,
                    &mut sc_v,
                    t * t,
                )?;
            }

            // In-place scaled causal softmax
            let sm_block = next_pow2_capped(t, 256);
            let cfg_sm = LaunchConfig {
                grid_dim: ((bh * t) as u32, 1, 1),
                block_dim: (sm_block, 1, 1),
                shared_mem_bytes: sm_block * 4,
            };
            let (bhi, ci, pi) = (
                bh as i32,
                if causal { 1i32 } else { 0i32 },
                prefix_len as i32,
            );
            {
                let (scp, _gsc) = sc_v.device_ptr_mut(&env.stream);
                let mut pm_slice = pm_opt
                    .as_mut()
                    .map(|pm| pm.slice_mut(b0 * hq * t..(b0 + bc) * hq * t));
                let pm_guard = pm_slice.as_mut().map(|s| s.device_ptr_mut(&env.stream));
                let pm_ptr: u64 = pm_guard.as_ref().map(|(p, _)| *p).unwrap_or(0);
                unsafe {
                    env.stream
                        .launch_builder(&self.causal_softmax_fwd)
                        .arg(&scp)
                        .arg(&pm_ptr)
                        .arg(&bhi)
                        .arg(&ti)
                        .arg(&scale)
                        .arg(&ci)
                        .arg(&pi)
                        .launch(cfg_sm)?;
                }
            }

            let sc_ro = scores.slice(0..bh * t * t);
            // O_t[bh, T, Dh] = P[bh, T, T] @ V[bh, T, Dh]
            if strict_fp32 {
                env.gemm_strided_batched_f32_strict(
                    bh,
                    false,
                    false,
                    t,
                    dh,
                    t,
                    1.0,
                    &sc_ro,
                    t * t,
                    &vt_ro,
                    t * dh,
                    0.0,
                    &mut ot_v,
                    t * dh,
                )?;
            } else {
                env.gemm_strided_batched_f32_tf32(
                    bh,
                    false,
                    false,
                    t,
                    dh,
                    t,
                    1.0,
                    &sc_ro,
                    t * t,
                    &vt_ro,
                    t * dh,
                    0.0,
                    &mut ot_v,
                    t * dh,
                )?;
            }

            // Transpose O_t -> O[b0..b0+bc, T, Hq, Dh]
            let ot_ro = o_t.slice(0..bh * t * dh);
            let mut o_out = o.slice_mut(b0 * t * hq * dh..(b0 + bc) * t * hq * dh);
            {
                let (otp, _got) = ot_ro.device_ptr(&env.stream);
                let (op, _go) = o_out.device_ptr_mut(&env.stream);
                unsafe {
                    env.stream
                        .launch_builder(&self.bhtd_to_bthd)
                        .arg(&otp)
                        .arg(&op)
                        .arg(&bci)
                        .arg(&ti)
                        .arg(&hqi)
                        .arg(&dhi)
                        .launch(cfg_q)?;
                }
            }
            b0 += bc;
        }
        Ok(())
    }

    /// Tensor-Core chunked-batch Causal GQA Attention backward (zero atomics, <= 256 MiB transient scores).
    #[allow(clippy::too_many_arguments)]
    pub fn tc_attn_bwd(
        &self,
        env: &CudaEnv,
        q: &CudaSlice<f32>,
        k: &CudaSlice<f32>,
        v: &CudaSlice<f32>,
        do_: &CudaSlice<f32>,
        dq: &mut CudaSlice<f32>,
        dk: &mut CudaSlice<f32>,
        dv: &mut CudaSlice<f32>,
        b: usize,
        t: usize,
        hq: usize,
        hkv: usize,
        dh: usize,
        scale: f32,
        causal: bool,
        strict_fp32: bool,
    ) -> Result<()> {
        // Two score-sized buffers (P and dP->dS): keep combined <= 256 MiB
        let bytes_per_b = (2 * hq * t * t * 4).max(1);
        let b_chunk = (256 * 1024 * 1024 / bytes_per_b).clamp(1, b);

        let mut q_t = env.alloc_uninit_f32(b_chunk * hq * t * dh)?;
        let mut k_t = env.alloc_uninit_f32(b_chunk * hq * t * dh)?;
        let mut v_t = env.alloc_uninit_f32(b_chunk * hq * t * dh)?;
        let mut do_t = env.alloc_uninit_f32(b_chunk * hq * t * dh)?;
        let mut dq_t = env.alloc_uninit_f32(b_chunk * hq * t * dh)?;
        let mut dk_t = env.alloc_uninit_f32(b_chunk * hq * t * dh)?;
        let mut dv_t = env.alloc_uninit_f32(b_chunk * hq * t * dh)?;
        let mut probs = env.alloc_uninit_f32(b_chunk * hq * t * t)?;
        let mut dp_ds = env.alloc_uninit_f32(b_chunk * hq * t * t)?;

        let mut b0 = 0usize;
        while b0 < b {
            let bc = (b - b0).min(b_chunk);
            let bh = bc * hq;
            let (bci, ti, hqi, hkvi, dhi) = (bc as i32, t as i32, hq as i32, hkv as i32, dh as i32);
            let cfg_q = LaunchConfig::for_num_elems((bh * t * dh) as u32);
            let cfg_kv = LaunchConfig::for_num_elems((bc * t * hkv * dh) as u32);

            let q_in = q.slice(b0 * t * hq * dh..(b0 + bc) * t * hq * dh);
            let do_in = do_.slice(b0 * t * hq * dh..(b0 + bc) * t * hq * dh);
            let k_in = k.slice(b0 * t * hkv * dh..(b0 + bc) * t * hkv * dh);
            let v_in = v.slice(b0 * t * hkv * dh..(b0 + bc) * t * hkv * dh);

            // Transpose Q, dO, K(GQA->Hq), V(GQA->Hq) into [bc, Hq, T, Dh]
            for (src_ptr, dst_buf, h_in_i) in [
                (q_in.device_ptr(&env.stream), &mut q_t, hqi),
                (do_in.device_ptr(&env.stream), &mut do_t, hqi),
                (k_in.device_ptr(&env.stream), &mut k_t, hkvi),
                (v_in.device_ptr(&env.stream), &mut v_t, hkvi),
            ] {
                let mut dst_v = dst_buf.slice_mut(0..bh * t * dh);
                let (dp, _gd) = dst_v.device_ptr_mut(&env.stream);
                unsafe {
                    env.stream
                        .launch_builder(&self.bthd_to_bhtd_gqa)
                        .arg(&src_ptr.0)
                        .arg(&dp)
                        .arg(&bci)
                        .arg(&ti)
                        .arg(&h_in_i)
                        .arg(&hqi)
                        .arg(&dhi)
                        .launch(cfg_q)?;
                }
            }

            let qt_ro = q_t.slice(0..bh * t * dh);
            let kt_ro = k_t.slice(0..bh * t * dh);
            let vt_ro = v_t.slice(0..bh * t * dh);
            let dot_ro = do_t.slice(0..bh * t * dh);

            // Recompute P = softmax(Q @ K^T * scale)
            {
                let mut pr_v = probs.slice_mut(0..bh * t * t);
                if strict_fp32 {
                    env.gemm_strided_batched_f32_strict(
                        bh,
                        false,
                        true,
                        t,
                        t,
                        dh,
                        1.0,
                        &qt_ro,
                        t * dh,
                        &kt_ro,
                        t * dh,
                        0.0,
                        &mut pr_v,
                        t * t,
                    )?;
                } else {
                    env.gemm_strided_batched_f32_tf32(
                        bh,
                        false,
                        true,
                        t,
                        t,
                        dh,
                        1.0,
                        &qt_ro,
                        t * dh,
                        &kt_ro,
                        t * dh,
                        0.0,
                        &mut pr_v,
                        t * t,
                    )?;
                }
                let sm_block = next_pow2_capped(t, 256);
                let cfg_sm = LaunchConfig {
                    grid_dim: ((bh * t) as u32, 1, 1),
                    block_dim: (sm_block, 1, 1),
                    shared_mem_bytes: sm_block * 4,
                };
                let (bhi, ci, pi) = (bh as i32, if causal { 1i32 } else { 0i32 }, 0i32);
                let null_ptr: u64 = 0;
                let (prp, _gpr) = pr_v.device_ptr_mut(&env.stream);
                unsafe {
                    env.stream
                        .launch_builder(&self.causal_softmax_fwd)
                        .arg(&prp)
                        .arg(&null_ptr)
                        .arg(&bhi)
                        .arg(&ti)
                        .arg(&scale)
                        .arg(&ci)
                        .arg(&pi)
                        .launch(cfg_sm)?;
                }
            }

            let pr_ro = probs.slice(0..bh * t * t);
            // dV_t[bh, T, Dh] = P^T[bh, T, T] @ dO_t[bh, T, Dh]
            {
                let mut dvt_v = dv_t.slice_mut(0..bh * t * dh);
                if strict_fp32 {
                    env.gemm_strided_batched_f32_strict(
                        bh,
                        true,
                        false,
                        t,
                        dh,
                        t,
                        1.0,
                        &pr_ro,
                        t * t,
                        &dot_ro,
                        t * dh,
                        0.0,
                        &mut dvt_v,
                        t * dh,
                    )?;
                } else {
                    env.gemm_strided_batched_f32_tf32(
                        bh,
                        true,
                        false,
                        t,
                        dh,
                        t,
                        1.0,
                        &pr_ro,
                        t * t,
                        &dot_ro,
                        t * dh,
                        0.0,
                        &mut dvt_v,
                        t * dh,
                    )?;
                }
            }

            // dP[bh, T, T] = dO_t[bh, T, Dh] @ V_t^T[bh, Dh, T] -> in-place dS
            {
                let mut ds_v = dp_ds.slice_mut(0..bh * t * t);
                if strict_fp32 {
                    env.gemm_strided_batched_f32_strict(
                        bh,
                        false,
                        true,
                        t,
                        t,
                        dh,
                        1.0,
                        &dot_ro,
                        t * dh,
                        &vt_ro,
                        t * dh,
                        0.0,
                        &mut ds_v,
                        t * t,
                    )?;
                } else {
                    env.gemm_strided_batched_f32_tf32(
                        bh,
                        false,
                        true,
                        t,
                        t,
                        dh,
                        1.0,
                        &dot_ro,
                        t * dh,
                        &vt_ro,
                        t * dh,
                        0.0,
                        &mut ds_v,
                        t * t,
                    )?;
                }
                let sm_block = next_pow2_capped(t, 256);
                let cfg_sm = LaunchConfig {
                    grid_dim: ((bh * t) as u32, 1, 1),
                    block_dim: (sm_block, 1, 1),
                    shared_mem_bytes: sm_block * 4,
                };
                let (bhi, ci) = (bh as i32, if causal { 1i32 } else { 0i32 });
                let (prp, _gpr) = pr_ro.device_ptr(&env.stream);
                let (dsp, _gds) = ds_v.device_ptr_mut(&env.stream);
                unsafe {
                    env.stream
                        .launch_builder(&self.causal_softmax_bwd)
                        .arg(&prp)
                        .arg(&dsp)
                        .arg(&bhi)
                        .arg(&ti)
                        .arg(&scale)
                        .arg(&ci)
                        .launch(cfg_sm)?;
                }
            }

            let ds_ro = dp_ds.slice(0..bh * t * t);
            // dQ_t[bh, T, Dh] = dS[bh, T, T] @ K_t[bh, T, Dh]
            {
                let mut dqt_v = dq_t.slice_mut(0..bh * t * dh);
                if strict_fp32 {
                    env.gemm_strided_batched_f32_strict(
                        bh,
                        false,
                        false,
                        t,
                        dh,
                        t,
                        1.0,
                        &ds_ro,
                        t * t,
                        &kt_ro,
                        t * dh,
                        0.0,
                        &mut dqt_v,
                        t * dh,
                    )?;
                } else {
                    env.gemm_strided_batched_f32_tf32(
                        bh,
                        false,
                        false,
                        t,
                        dh,
                        t,
                        1.0,
                        &ds_ro,
                        t * t,
                        &kt_ro,
                        t * dh,
                        0.0,
                        &mut dqt_v,
                        t * dh,
                    )?;
                }
            }
            // dK_t[bh, T, Dh] = dS^T[bh, T, T] @ Q_t[bh, T, Dh]
            {
                let mut dkt_v = dk_t.slice_mut(0..bh * t * dh);
                if strict_fp32 {
                    env.gemm_strided_batched_f32_strict(
                        bh,
                        true,
                        false,
                        t,
                        dh,
                        t,
                        1.0,
                        &ds_ro,
                        t * t,
                        &qt_ro,
                        t * dh,
                        0.0,
                        &mut dkt_v,
                        t * dh,
                    )?;
                } else {
                    env.gemm_strided_batched_f32_tf32(
                        bh,
                        true,
                        false,
                        t,
                        dh,
                        t,
                        1.0,
                        &ds_ro,
                        t * t,
                        &qt_ro,
                        t * dh,
                        0.0,
                        &mut dkt_v,
                        t * dh,
                    )?;
                }
            }

            // Transpose dQ_t -> dQ, and GQA-reduce dK_t -> dK, dV_t -> dV (zero atomics!)
            let dqt_ro = dq_t.slice(0..bh * t * dh);
            let mut dq_out = dq.slice_mut(b0 * t * hq * dh..(b0 + bc) * t * hq * dh);
            {
                let (sp, _gs) = dqt_ro.device_ptr(&env.stream);
                let (dp, _gd) = dq_out.device_ptr_mut(&env.stream);
                unsafe {
                    env.stream
                        .launch_builder(&self.bhtd_to_bthd)
                        .arg(&sp)
                        .arg(&dp)
                        .arg(&bci)
                        .arg(&ti)
                        .arg(&hqi)
                        .arg(&dhi)
                        .launch(cfg_q)?;
                }
            }
            let dkt_ro = dk_t.slice(0..bh * t * dh);
            let mut dk_out = dk.slice_mut(b0 * t * hkv * dh..(b0 + bc) * t * hkv * dh);
            {
                let (sp, _gs) = dkt_ro.device_ptr(&env.stream);
                let (dp, _gd) = dk_out.device_ptr_mut(&env.stream);
                unsafe {
                    env.stream
                        .launch_builder(&self.bhtd_gqa_reduce_to_bthd)
                        .arg(&sp)
                        .arg(&dp)
                        .arg(&bci)
                        .arg(&ti)
                        .arg(&hqi)
                        .arg(&hkvi)
                        .arg(&dhi)
                        .launch(cfg_kv)?;
                }
            }
            let dvt_ro = dv_t.slice(0..bh * t * dh);
            let mut dv_out = dv.slice_mut(b0 * t * hkv * dh..(b0 + bc) * t * hkv * dh);
            {
                let (sp, _gs) = dvt_ro.device_ptr(&env.stream);
                let (dp, _gd) = dv_out.device_ptr_mut(&env.stream);
                unsafe {
                    env.stream
                        .launch_builder(&self.bhtd_gqa_reduce_to_bthd)
                        .arg(&sp)
                        .arg(&dp)
                        .arg(&bci)
                        .arg(&ti)
                        .arg(&hqi)
                        .arg(&hkvi)
                        .arg(&dhi)
                        .launch(cfg_kv)?;
                }
            }

            b0 += bc;
        }
        Ok(())
    }

    /// Append `[B, T_new, H_kv, Dh]` BF16 tensor into contiguous `[B, H_kv, max_T, Dh]` KV cache at `pos_offset`.
    #[allow(clippy::too_many_arguments)]
    pub fn kv_cache_append_bf16<S: DevicePtr<bf16>, C: DevicePtrMut<bf16>>(
        &self,
        env: &CudaEnv,
        src: &S,
        cache: &mut C,
        b: usize,
        t_new: usize,
        h_kv: usize,
        max_t: usize,
        dh: usize,
        pos_offset: usize,
    ) -> Result<()> {
        if pos_offset + t_new > max_t {
            return Err(anyhow!(
                "kv_cache_append_bf16 overflow: pos_offset({pos_offset}) + t_new({t_new}) > max_t({max_t})"
            ));
        }
        let total = b * t_new * h_kv * dh;
        if total == 0 {
            return Ok(());
        }
        let cfg = LaunchConfig::for_num_elems(total as u32);
        let (bi, ti, hi, mti, dhi, posi) = (
            b as i32,
            t_new as i32,
            h_kv as i32,
            max_t as i32,
            dh as i32,
            pos_offset as i32,
        );
        let (sp, _gs) = src.device_ptr(&env.stream);
        let (cp, _gc) = cache.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.kv_cache_append_bf16)
                .arg(&sp)
                .arg(&cp)
                .arg(&bi)
                .arg(&ti)
                .arg(&hi)
                .arg(&mti)
                .arg(&dhi)
                .arg(&posi)
                .launch(cfg)?;
        }
        Ok(())
    }

    /// SM 8.6 BF16 Tensor-Core FlashAttention-2 forward (`Dh = 64` native MMA fast path;
    /// deterministic generic fallback for any `Dh <= 128`).
    /// Layouts: `Q, O: [B, T, H_q, Dh]` (BF16), `K, V: [B, T, H_kv, Dh]` (BF16), `LSE: [B, H_q, T]` (FP32).
    #[allow(clippy::too_many_arguments)]
    pub fn flash_attn_bf16_fwd<
        Q: DevicePtr<bf16>,
        K: DevicePtr<bf16>,
        V: DevicePtr<bf16>,
        O: DevicePtrMut<bf16>,
        L: DevicePtrMut<f32>,
    >(
        &self,
        env: &CudaEnv,
        q: &Q,
        k: &K,
        v: &V,
        o: &mut O,
        lse: &mut L,
        prefix_attn_mass: Option<&mut CudaSlice<f32>>,
        b: usize,
        t: usize,
        hq: usize,
        hkv: usize,
        dh: usize,
        scale: f32,
        causal: bool,
        pos_offset: usize,
        prefix_len: usize,
    ) -> Result<()> {
        if dh == 0 || dh > 128 {
            return Err(anyhow!(
                "flash_attn_bf16_fwd supports 1 <= Dh <= 128, got {dh}"
            ));
        }
        if hkv == 0 || hq % hkv != 0 {
            return Err(anyhow!(
                "flash_attn_bf16_fwd requires H_q % H_kv == 0, got H_q={hq}, H_kv={hkv}"
            ));
        }
        if b == 0 || t == 0 {
            return Ok(());
        }
        let (bi, ti, hqi, hkvi, ci, posi, pi) = (
            b as i32,
            t as i32,
            hq as i32,
            hkv as i32,
            if causal { 1i32 } else { 0i32 },
            pos_offset as i32,
            prefix_len as i32,
        );
        let (qp, _gq) = q.device_ptr(&env.stream);
        let (kp, _gk) = k.device_ptr(&env.stream);
        let (vp, _gv) = v.device_ptr(&env.stream);
        let (op, _go) = o.device_ptr_mut(&env.stream);
        let (lp, _gl) = lse.device_ptr_mut(&env.stream);
        let pm_guard = prefix_attn_mass.map(|pm| pm.device_ptr_mut(&env.stream));
        let pm_ptr: u64 = pm_guard.as_ref().map(|(p, _)| *p).unwrap_or(0);

        if dh == 64 {
            let q_tiles = (t as u32).div_ceil(64);
            let cfg = LaunchConfig {
                grid_dim: (q_tiles, (b * hq) as u32, 1),
                block_dim: (128, 1, 1),
                shared_mem_bytes: 2 * 64 * 72 * 2,
            };
            unsafe {
                env.stream
                    .launch_builder(&self.flash_attn_bf16_fwd_dh64)
                    .arg(&qp)
                    .arg(&kp)
                    .arg(&vp)
                    .arg(&op)
                    .arg(&lp)
                    .arg(&pm_ptr)
                    .arg(&bi)
                    .arg(&ti)
                    .arg(&hqi)
                    .arg(&hkvi)
                    .arg(&scale)
                    .arg(&ci)
                    .arg(&posi)
                    .arg(&pi)
                    .launch(cfg)?;
            }
        } else {
            let dhi = dh as i32;
            let q_tiles = (t as u32).div_ceil(32);
            let cfg = LaunchConfig {
                grid_dim: (q_tiles, (b * hq) as u32, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 2 * 32 * (dh as u32) * 2,
            };
            unsafe {
                env.stream
                    .launch_builder(&self.flash_attn_bf16_fwd_generic)
                    .arg(&qp)
                    .arg(&kp)
                    .arg(&vp)
                    .arg(&op)
                    .arg(&lp)
                    .arg(&pm_ptr)
                    .arg(&bi)
                    .arg(&ti)
                    .arg(&hqi)
                    .arg(&hkvi)
                    .arg(&dhi)
                    .arg(&scale)
                    .arg(&ci)
                    .arg(&posi)
                    .arg(&pi)
                    .launch(cfg)?;
            }
        }
        Ok(())
    }

    /// SM 8.6 BF16 Tensor-Core FlashAttention-2 backward (`Dh = 64` native MMA fast path;
    /// deterministic zero-atomic generic fallback for any `Dh <= 128`).
    /// `d_scratch` must have length >= `b * hq * t` (FP32).
    #[allow(clippy::too_many_arguments)]
    pub fn flash_attn_bf16_bwd<
        Q: DevicePtr<bf16>,
        K: DevicePtr<bf16>,
        V: DevicePtr<bf16>,
        O: DevicePtr<bf16>,
        DO: DevicePtr<bf16>,
        L: DevicePtr<f32>,
        DQ: DevicePtrMut<bf16>,
        DK: DevicePtrMut<bf16>,
        DV: DevicePtrMut<bf16>,
    >(
        &self,
        env: &CudaEnv,
        q: &Q,
        k: &K,
        v: &V,
        o: &O,
        do_: &DO,
        lse: &L,
        d_scratch: &mut CudaSlice<f32>,
        dq: &mut DQ,
        dk: &mut DK,
        dv: &mut DV,
        b: usize,
        t: usize,
        hq: usize,
        hkv: usize,
        dh: usize,
        scale: f32,
        causal: bool,
        pos_offset: usize,
    ) -> Result<()> {
        if dh == 0 || dh > 128 {
            return Err(anyhow!(
                "flash_attn_bf16_bwd supports 1 <= Dh <= 128, got {dh}"
            ));
        }
        if hkv == 0 || hq % hkv != 0 {
            return Err(anyhow!(
                "flash_attn_bf16_bwd requires H_q % H_kv == 0, got H_q={hq}, H_kv={hkv}"
            ));
        }
        if b == 0 || t == 0 {
            return Ok(());
        }
        let (bi, ti, hqi, hkvi, dhi, ci, posi) = (
            b as i32,
            t as i32,
            hq as i32,
            hkv as i32,
            dh as i32,
            if causal { 1i32 } else { 0i32 },
            pos_offset as i32,
        );

        let (qp, _gq) = q.device_ptr(&env.stream);
        let (kp, _gk) = k.device_ptr(&env.stream);
        let (vp, _gv) = v.device_ptr(&env.stream);
        let (op, _go) = o.device_ptr(&env.stream);
        let (dop, _gdo) = do_.device_ptr(&env.stream);
        let (lp, _gl) = lse.device_ptr(&env.stream);
        let (dp, _gd) = d_scratch.device_ptr_mut(&env.stream);
        let (dqp, _gdq) = dq.device_ptr_mut(&env.stream);
        let (dkp, _gdk) = dk.device_ptr_mut(&env.stream);
        let (dvp, _gdv) = dv.device_ptr_mut(&env.stream);

        let pre_blocks = ((b * hq * t) as u32).div_ceil(32);
        let cfg_pre = LaunchConfig {
            grid_dim: (pre_blocks, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            env.stream
                .launch_builder(&self.flash_attn_bwd_preprocess_bf16)
                .arg(&op)
                .arg(&dop)
                .arg(&dp)
                .arg(&bi)
                .arg(&ti)
                .arg(&hqi)
                .arg(&dhi)
                .launch(cfg_pre)?;
        }

        if dh == 64 {
            let tiles = (t as u32).div_ceil(64);
            let cfg_dq = LaunchConfig {
                grid_dim: (tiles, (b * hq) as u32, 1),
                block_dim: (128, 1, 1),
                shared_mem_bytes: 2 * 32 * 72 * 2,
            };
            unsafe {
                env.stream
                    .launch_builder(&self.flash_attn_bf16_bwd_dq_dh64)
                    .arg(&qp)
                    .arg(&kp)
                    .arg(&vp)
                    .arg(&dop)
                    .arg(&lp)
                    .arg(&dp)
                    .arg(&dqp)
                    .arg(&bi)
                    .arg(&ti)
                    .arg(&hqi)
                    .arg(&hkvi)
                    .arg(&scale)
                    .arg(&ci)
                    .arg(&posi)
                    .launch(cfg_dq)?;
            }

            let cfg_dkv = LaunchConfig {
                grid_dim: (tiles, (b * hkv) as u32, 1),
                block_dim: (128, 1, 1),
                shared_mem_bytes: 2 * 32 * 72 * 2 + 2 * 32 * 4,
            };
            unsafe {
                env.stream
                    .launch_builder(&self.flash_attn_bf16_bwd_dkv_dh64)
                    .arg(&qp)
                    .arg(&kp)
                    .arg(&vp)
                    .arg(&dop)
                    .arg(&lp)
                    .arg(&dp)
                    .arg(&dkp)
                    .arg(&dvp)
                    .arg(&bi)
                    .arg(&ti)
                    .arg(&hqi)
                    .arg(&hkvi)
                    .arg(&scale)
                    .arg(&ci)
                    .arg(&posi)
                    .launch(cfg_dkv)?;
            }
        } else {
            let tiles = (t as u32).div_ceil(32);
            let cfg_dq = LaunchConfig {
                grid_dim: (tiles, (b * hq) as u32, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 2 * 32 * (dh as u32) * 2,
            };
            unsafe {
                env.stream
                    .launch_builder(&self.flash_attn_bf16_bwd_dq_generic)
                    .arg(&qp)
                    .arg(&kp)
                    .arg(&vp)
                    .arg(&dop)
                    .arg(&lp)
                    .arg(&dp)
                    .arg(&dqp)
                    .arg(&bi)
                    .arg(&ti)
                    .arg(&hqi)
                    .arg(&hkvi)
                    .arg(&dhi)
                    .arg(&scale)
                    .arg(&ci)
                    .arg(&posi)
                    .launch(cfg_dq)?;
            }

            let cfg_dkv = LaunchConfig {
                grid_dim: (tiles, (b * hkv) as u32, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 2 * 32 * 4 + 2 * 32 * (dh as u32) * 2,
            };
            unsafe {
                env.stream
                    .launch_builder(&self.flash_attn_bf16_bwd_dkv_generic)
                    .arg(&qp)
                    .arg(&kp)
                    .arg(&vp)
                    .arg(&dop)
                    .arg(&lp)
                    .arg(&dp)
                    .arg(&dkp)
                    .arg(&dvp)
                    .arg(&bi)
                    .arg(&ti)
                    .arg(&hqi)
                    .arg(&hkvi)
                    .arg(&dhi)
                    .arg(&scale)
                    .arg(&ci)
                    .arg(&posi)
                    .launch(cfg_dkv)?;
            }
        }
        Ok(())
    }

    /// KV-Cached FlashAttention-2 forward supporting BOTH single-token decode (`T_q == 1`)
    /// AND chunked prefill (`T_q > 1`) with contiguous KV cache `[B, H_kv, max_T, Dh]`.
    /// Uses `kv_len = pos_offset + t_q` and causal mask `k_pos <= pos_offset + q_pos`.
    /// Dispatches to SM 8.6 Tensor-Core prefill for `dh == 64 && t_q > 4`, and 8-warp split-KV
    /// Flash-Decoding for `t_q <= 4` or general `dh <= 128`.
    #[allow(clippy::too_many_arguments)]
    pub fn flash_decode_bf16_fwd<
        Q: DevicePtr<bf16>,
        KC: DevicePtr<bf16>,
        VC: DevicePtr<bf16>,
        O: DevicePtrMut<bf16>,
    >(
        &self,
        env: &CudaEnv,
        q: &Q,
        k_cache: &KC,
        v_cache: &VC,
        o: &mut O,
        b: usize,
        t_q: usize,
        hq: usize,
        hkv: usize,
        max_t: usize,
        dh: usize,
        pos_offset: usize,
        scale: f32,
        causal: bool,
    ) -> Result<()> {
        if dh == 0 || dh > 128 {
            return Err(anyhow!(
                "flash_decode_bf16_fwd supports 1 <= Dh <= 128, got {dh}"
            ));
        }
        if hkv == 0 || hq % hkv != 0 {
            return Err(anyhow!(
                "flash_decode_bf16_fwd requires H_q % H_kv == 0, got H_q={hq}, H_kv={hkv}"
            ));
        }
        let kv_len = pos_offset + t_q;
        if kv_len > max_t {
            return Err(anyhow!(
                "flash_decode_bf16_fwd overflow: pos_offset({pos_offset}) + t_q({t_q}) > max_t({max_t})"
            ));
        }
        if b == 0 || t_q == 0 {
            return Ok(());
        }

        let (bi, tqi, hqi, hkvi, mti, dhi, posi, kvli, ci) = (
            b as i32,
            t_q as i32,
            hq as i32,
            hkv as i32,
            max_t as i32,
            dh as i32,
            pos_offset as i32,
            kv_len as i32,
            if causal { 1i32 } else { 0i32 },
        );
        let (qp, _gq) = q.device_ptr(&env.stream);
        let (kcp, _gkc) = k_cache.device_ptr(&env.stream);
        let (vcp, _gvc) = v_cache.device_ptr(&env.stream);
        let (op, _go) = o.device_ptr_mut(&env.stream);

        if dh == 64 && t_q > 4 {
            let q_tiles = (t_q as u32).div_ceil(64);
            let cfg = LaunchConfig {
                grid_dim: (q_tiles, (b * hq) as u32, 1),
                block_dim: (128, 1, 1),
                shared_mem_bytes: 2 * 64 * 72 * 2,
            };
            unsafe {
                env.stream
                    .launch_builder(&self.flash_decode_bf16_prefill_dh64)
                    .arg(&qp)
                    .arg(&kcp)
                    .arg(&vcp)
                    .arg(&op)
                    .arg(&bi)
                    .arg(&tqi)
                    .arg(&hqi)
                    .arg(&hkvi)
                    .arg(&mti)
                    .arg(&posi)
                    .arg(&kvli)
                    .arg(&scale)
                    .arg(&ci)
                    .launch(cfg)?;
            }
        } else if dh == 64 {
            let cfg = LaunchConfig {
                grid_dim: (t_q as u32, (b * hq) as u32, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: (16 + 8 * 64) * 4,
            };
            unsafe {
                env.stream
                    .launch_builder(&self.flash_decode_bf16_splitw_dh64)
                    .arg(&qp)
                    .arg(&kcp)
                    .arg(&vcp)
                    .arg(&op)
                    .arg(&bi)
                    .arg(&tqi)
                    .arg(&hqi)
                    .arg(&hkvi)
                    .arg(&mti)
                    .arg(&posi)
                    .arg(&kvli)
                    .arg(&scale)
                    .arg(&ci)
                    .launch(cfg)?;
            }
        } else {
            let cfg = LaunchConfig {
                grid_dim: (t_q as u32, (b * hq) as u32, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: (16 + 8 * dh as u32) * 4,
            };
            unsafe {
                env.stream
                    .launch_builder(&self.flash_decode_bf16_splitw)
                    .arg(&qp)
                    .arg(&kcp)
                    .arg(&vcp)
                    .arg(&op)
                    .arg(&bi)
                    .arg(&tqi)
                    .arg(&hqi)
                    .arg(&hkvi)
                    .arg(&mti)
                    .arg(&dhi)
                    .arg(&posi)
                    .arg(&kvli)
                    .arg(&scale)
                    .arg(&ci)
                    .launch(cfg)?;
            }
        }
        Ok(())
    }
}
