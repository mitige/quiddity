pub mod cpu_ref;
pub mod cuda_src;
pub mod gradcheck;

use anyhow::{Result, anyhow};
use cudarc::driver::{
    CudaFunction, CudaSlice, DevicePtr, DevicePtrMut, LaunchConfig, PushKernelArg,
};
use half::bf16;
use marrow_cuda::CudaEnv;
use std::collections::BTreeMap;

/// Pre-compiled NVRTC kernel suite for marrow.
pub struct KernelBank {
    rmsnorm_fwd: CudaFunction,
    rmsnorm_bwd_dx: CudaFunction,
    rmsnorm_bwd_dw: CudaFunction,
    sandwich_res_rmsnorm_fwd: CudaFunction,
    rope: CudaFunction,
    rope_f32_offset: CudaFunction,
    swiglu_fwd: CudaFunction,
    swiglu_bwd: CudaFunction,
    write_gate_fwd: CudaFunction,
    write_gate_bwd: CudaFunction,
    read_gate_blend_fwd: CudaFunction,
    read_gate_blend_bwd_in: CudaFunction,
    read_gate_blend_bwd_param: CudaFunction,
    ce_chunk_fwd_bwd: CudaFunction,
    adamw_fused: CudaFunction,
    axpby: CudaFunction,
    sum_sq_partial: CudaFunction,
    scale_inplace: CudaFunction,
    add_scalar_bias: CudaFunction,
    sum_partial: CudaFunction,
    reduce_add_scalar: CudaFunction,
    embedding_fwd: CudaFunction,
    embedding_bwd_csr: CudaFunction,
    f32_to_bf16: CudaFunction,
    bf16_to_f32: CudaFunction,
    kl_div_rows: CudaFunction,
    slice_last_token_f32: CudaFunction,
    flash_attn_fwd: CudaFunction,
    flash_attn_bwd_preprocess: CudaFunction,
    flash_attn_bwd_dq: CudaFunction,
    flash_attn_bwd_dkv: CudaFunction,
    bthd_to_bhtd_gqa: CudaFunction,
    bhtd_to_bthd: CudaFunction,
    bhtd_gqa_reduce_to_bthd: CudaFunction,
    causal_softmax_fwd: CudaFunction,
    causal_softmax_bwd: CudaFunction,
    // BF16 mixed-precision kernels
    rmsnorm_fwd_bf16: CudaFunction,
    rmsnorm_bwd_dx_bf16: CudaFunction,
    rmsnorm_bwd_dw_bf16: CudaFunction,
    sandwich_res_rmsnorm_fwd_bf16: CudaFunction,
    sandwich_res_rmsnorm_bwd_dx_bf16: CudaFunction,
    rope_bf16_offset: CudaFunction,
    swiglu_fwd_bf16: CudaFunction,
    swiglu_bwd_bf16: CudaFunction,
    write_gate_fwd_bf16: CudaFunction,
    write_gate_bwd_bf16: CudaFunction,
    read_gate_blend_fwd_bf16: CudaFunction,
    read_gate_blend_bwd_in_bf16: CudaFunction,
    read_gate_blend_bwd_param_bf16: CudaFunction,
    embedding_fwd_bf16: CudaFunction,
    embedding_bwd_csr_bf16_to_f32: CudaFunction,
    ce_chunk_fwd_bwd_bf16: CudaFunction,
    adamw_fused_bf16_shadow: CudaFunction,
    slice_last_token_bf16: CudaFunction,
    kv_cache_append_bf16: CudaFunction,
    axpby_bf16: CudaFunction,
    add_bf16: CudaFunction,
    bf16_to_f32_accum: CudaFunction,
    copy_f32_to_bf16_row: CudaFunction,
    add_scalar_bias_bf16: CudaFunction,
    sum_partial_bf16: CudaFunction,
    kl_div_rows_bf16: CudaFunction,
    // SM 8.6 BF16 Tensor-Core FlashAttention-2 & Flash-Decoding
    flash_attn_bf16_fwd_dh64: CudaFunction,
    flash_attn_bwd_preprocess_bf16: CudaFunction,
    flash_attn_bf16_bwd_dq_dh64: CudaFunction,
    flash_attn_bf16_bwd_dkv_dh64: CudaFunction,
    flash_decode_bf16_splitw_dh64: CudaFunction,
    flash_decode_bf16_splitw: CudaFunction,
    flash_decode_bf16_prefill_dh64: CudaFunction,
    flash_attn_bf16_fwd_generic: CudaFunction,
    flash_attn_bf16_bwd_dq_generic: CudaFunction,
    flash_attn_bf16_bwd_dkv_generic: CudaFunction,
}

fn next_pow2_capped(v: usize, max_threads: u32) -> u32 {
    let mut p = 32u32;
    while (p as usize) < v && p < max_threads {
        p <<= 1;
    }
    p.min(max_threads)
}

pub struct EmbeddingCsr {
    pub unique_ids: CudaSlice<i32>,
    pub offsets: CudaSlice<i32>,
    pub positions: CudaSlice<i32>,
    pub num_unique: usize,
}

impl EmbeddingCsr {
    pub fn build(env: &CudaEnv, tokens: &[i32], vocab_size: usize) -> Result<Self> {
        let mut buckets: BTreeMap<i32, Vec<i32>> = BTreeMap::new();
        for (pos, &tok) in tokens.iter().enumerate() {
            if tok >= 0 && (tok as usize) < vocab_size {
                buckets.entry(tok).or_default().push(pos as i32);
            }
        }
        let mut unique_ids = Vec::with_capacity(buckets.len());
        let mut offsets = Vec::with_capacity(buckets.len() + 1);
        let mut positions = Vec::with_capacity(tokens.len());
        offsets.push(0i32);
        for (tok, pos_list) in buckets {
            unique_ids.push(tok);
            positions.extend_from_slice(&pos_list);
            offsets.push(positions.len() as i32);
        }
        let num_unique = unique_ids.len();
        if num_unique == 0 {
            unique_ids.push(0);
            offsets.push(0);
            positions.push(0);
        }
        Ok(Self {
            unique_ids: env.stream.clone_htod(&unique_ids)?,
            offsets: env.stream.clone_htod(&offsets)?,
            positions: env.stream.clone_htod(&positions)?,
            num_unique,
        })
    }
}

impl KernelBank {
    pub fn new(env: &CudaEnv) -> Result<Self> {
        let m_elem = env.compile_and_load("marrow_elem_norm", cuda_src::ELEMENTWISE_AND_NORM_CU)?;
        let m_bf16 = env.compile_and_load("marrow_bf16_kernels", cuda_src::BF16_KERNELS_CU)?;
        let m_attn = env.compile_and_load("marrow_flash_attn", cuda_src::FLASH_ATTN_CU)?;
        let m_attn_bf16 =
            env.compile_and_load("marrow_flash_attn_bf16", cuda_src::FLASH_ATTN_BF16_CU)?;

        Ok(Self {
            rmsnorm_fwd: m_elem.load_function("rmsnorm_fwd_f32")?,
            rmsnorm_bwd_dx: m_elem.load_function("rmsnorm_bwd_dx_f32")?,
            rmsnorm_bwd_dw: m_elem.load_function("rmsnorm_bwd_dw_f32")?,
            sandwich_res_rmsnorm_fwd: m_elem.load_function("sandwich_res_rmsnorm_fwd_f32")?,
            rope: m_elem.load_function("rope_f32")?,
            rope_f32_offset: m_elem.load_function("rope_f32_offset")?,
            swiglu_fwd: m_elem.load_function("swiglu_fwd_f32")?,
            swiglu_bwd: m_elem.load_function("swiglu_bwd_f32")?,
            write_gate_fwd: m_elem.load_function("write_gate_fwd_f32")?,
            write_gate_bwd: m_elem.load_function("write_gate_bwd_f32")?,
            read_gate_blend_fwd: m_elem.load_function("read_gate_blend_fwd_f32")?,
            read_gate_blend_bwd_in: m_elem.load_function("read_gate_blend_bwd_in_f32")?,
            read_gate_blend_bwd_param: m_elem.load_function("read_gate_blend_bwd_param_f32")?,
            ce_chunk_fwd_bwd: m_elem.load_function("ce_chunk_fwd_bwd_f32")?,
            adamw_fused: m_elem.load_function("adamw_fused_f32")?,
            axpby: m_elem.load_function("axpby_f32")?,
            sum_sq_partial: m_elem.load_function("sum_sq_partial_f32")?,
            scale_inplace: m_elem.load_function("scale_inplace_f32")?,
            add_scalar_bias: m_elem.load_function("add_scalar_bias_f32")?,
            sum_partial: m_elem.load_function("sum_partial_f32")?,
            reduce_add_scalar: m_elem.load_function("reduce_add_scalar_f32")?,
            embedding_fwd: m_elem.load_function("embedding_fwd_f32")?,
            embedding_bwd_csr: m_elem.load_function("embedding_bwd_csr_f32")?,
            f32_to_bf16: m_elem.load_function("f32_to_bf16")?,
            bf16_to_f32: m_elem.load_function("bf16_to_f32")?,
            kl_div_rows: m_elem.load_function("kl_div_rows_f32")?,
            slice_last_token_f32: m_elem.load_function("slice_last_token_f32")?,
            flash_attn_fwd: m_attn.load_function("flash_attn_fwd_f32")?,
            flash_attn_bwd_preprocess: m_attn.load_function("flash_attn_bwd_preprocess_f32")?,
            flash_attn_bwd_dq: m_attn.load_function("flash_attn_bwd_dq_f32")?,
            flash_attn_bwd_dkv: m_attn.load_function("flash_attn_bwd_dkv_f32")?,
            bthd_to_bhtd_gqa: m_elem.load_function("bthd_to_bhtd_gqa_f32")?,
            bhtd_to_bthd: m_elem.load_function("bhtd_to_bthd_f32")?,
            bhtd_gqa_reduce_to_bthd: m_elem.load_function("bhtd_gqa_reduce_to_bthd_f32")?,
            causal_softmax_fwd: m_elem.load_function("causal_softmax_fwd_f32")?,
            causal_softmax_bwd: m_elem.load_function("causal_softmax_bwd_f32")?,
            rmsnorm_fwd_bf16: m_bf16.load_function("rmsnorm_fwd_bf16")?,
            rmsnorm_bwd_dx_bf16: m_bf16.load_function("rmsnorm_bwd_dx_bf16")?,
            rmsnorm_bwd_dw_bf16: m_bf16.load_function("rmsnorm_bwd_dw_bf16")?,
            sandwich_res_rmsnorm_fwd_bf16: m_bf16.load_function("sandwich_res_rmsnorm_fwd_bf16")?,
            sandwich_res_rmsnorm_bwd_dx_bf16: m_bf16
                .load_function("sandwich_res_rmsnorm_bwd_dx_bf16")?,
            rope_bf16_offset: m_bf16.load_function("rope_bf16_offset")?,
            swiglu_fwd_bf16: m_bf16.load_function("swiglu_fwd_bf16")?,
            swiglu_bwd_bf16: m_bf16.load_function("swiglu_bwd_bf16")?,
            write_gate_fwd_bf16: m_bf16.load_function("write_gate_fwd_bf16")?,
            write_gate_bwd_bf16: m_bf16.load_function("write_gate_bwd_bf16")?,
            read_gate_blend_fwd_bf16: m_bf16.load_function("read_gate_blend_fwd_bf16")?,
            read_gate_blend_bwd_in_bf16: m_bf16.load_function("read_gate_blend_bwd_in_bf16")?,
            read_gate_blend_bwd_param_bf16: m_bf16
                .load_function("read_gate_blend_bwd_param_bf16")?,
            embedding_fwd_bf16: m_bf16.load_function("embedding_fwd_bf16")?,
            embedding_bwd_csr_bf16_to_f32: m_bf16.load_function("embedding_bwd_csr_bf16_to_f32")?,
            ce_chunk_fwd_bwd_bf16: m_bf16.load_function("ce_chunk_fwd_bwd_bf16")?,
            adamw_fused_bf16_shadow: m_bf16.load_function("adamw_fused_bf16_shadow")?,
            slice_last_token_bf16: m_bf16.load_function("slice_last_token_bf16")?,
            kv_cache_append_bf16: m_bf16.load_function("kv_cache_append_bf16")?,
            axpby_bf16: m_bf16.load_function("axpby_bf16")?,
            add_bf16: m_bf16.load_function("add_bf16")?,
            bf16_to_f32_accum: m_bf16.load_function("bf16_to_f32_accum")?,
            copy_f32_to_bf16_row: m_bf16.load_function("copy_f32_to_bf16_row")?,
            add_scalar_bias_bf16: m_bf16.load_function("add_scalar_bias_bf16")?,
            sum_partial_bf16: m_bf16.load_function("sum_partial_bf16")?,
            kl_div_rows_bf16: m_bf16.load_function("kl_div_rows_bf16")?,
            flash_attn_bf16_fwd_dh64: m_attn_bf16.load_function("flash_attn_bf16_fwd_dh64")?,
            flash_attn_bwd_preprocess_bf16: m_attn_bf16
                .load_function("flash_attn_bwd_preprocess_bf16")?,
            flash_attn_bf16_bwd_dq_dh64: m_attn_bf16
                .load_function("flash_attn_bf16_bwd_dq_dh64")?,
            flash_attn_bf16_bwd_dkv_dh64: m_attn_bf16
                .load_function("flash_attn_bf16_bwd_dkv_dh64")?,
            flash_decode_bf16_splitw_dh64: m_attn_bf16
                .load_function("flash_decode_bf16_splitw_dh64")?,
            flash_decode_bf16_splitw: m_attn_bf16.load_function("flash_decode_bf16_splitw")?,
            flash_decode_bf16_prefill_dh64: m_attn_bf16
                .load_function("flash_decode_bf16_prefill_dh64")?,
            flash_attn_bf16_fwd_generic: m_attn_bf16
                .load_function("flash_attn_bf16_fwd_generic")?,
            flash_attn_bf16_bwd_dq_generic: m_attn_bf16
                .load_function("flash_attn_bf16_bwd_dq_generic")?,
            flash_attn_bf16_bwd_dkv_generic: m_attn_bf16
                .load_function("flash_attn_bf16_bwd_dkv_generic")?,
        })
    }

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

    pub fn embedding_fwd(
        &self,
        env: &CudaEnv,
        table: &CudaSlice<f32>,
        tokens: &CudaSlice<i32>,
        out: &mut CudaSlice<f32>,
        n: usize,
        d: usize,
        v: usize,
    ) -> Result<()> {
        let cfg = LaunchConfig::for_num_elems((n * d) as u32);
        let (ni, di, vi) = (n as i32, d as i32, v as i32);
        unsafe {
            env.stream
                .launch_builder(&self.embedding_fwd)
                .arg(table)
                .arg(tokens)
                .arg(out)
                .arg(&ni)
                .arg(&di)
                .arg(&vi)
                .launch(cfg)?;
        }
        Ok(())
    }

    pub fn embedding_bwd_csr(
        &self,
        env: &CudaEnv,
        dout: &CudaSlice<f32>,
        csr: &EmbeddingCsr,
        dtable: &mut CudaSlice<f32>,
        d: usize,
    ) -> Result<()> {
        if csr.num_unique == 0 {
            return Ok(());
        }
        let block = next_pow2_capped(d, 256);
        let cfg = LaunchConfig {
            grid_dim: (csr.num_unique as u32, 1, 1),
            block_dim: (block, 1, 1),
            shared_mem_bytes: 0,
        };
        let (ui, di) = (csr.num_unique as i32, d as i32);
        unsafe {
            env.stream
                .launch_builder(&self.embedding_bwd_csr)
                .arg(dout)
                .arg(&csr.unique_ids)
                .arg(&csr.offsets)
                .arg(&csr.positions)
                .arg(dtable)
                .arg(&ui)
                .arg(&di)
                .launch(cfg)?;
        }
        Ok(())
    }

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

    #[allow(clippy::too_many_arguments)]
    pub fn embedding_fwd_bf16<T: DevicePtr<bf16>, Tok: DevicePtr<i32>, O: DevicePtrMut<bf16>>(
        &self,
        env: &CudaEnv,
        table: &T,
        tokens: &Tok,
        out: &mut O,
        n: usize,
        d: usize,
        v: usize,
    ) -> Result<()> {
        if n == 0 || d == 0 {
            return Ok(());
        }
        let cfg = LaunchConfig::for_num_elems((n * d) as u32);
        let (ni, di, vi) = (n as i32, d as i32, v as i32);
        let (tp, _gt) = table.device_ptr(&env.stream);
        let (tokp, _gtok) = tokens.device_ptr(&env.stream);
        let (op, _go) = out.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.embedding_fwd_bf16)
                .arg(&tp)
                .arg(&tokp)
                .arg(&op)
                .arg(&ni)
                .arg(&di)
                .arg(&vi)
                .launch(cfg)?;
        }
        Ok(())
    }

    pub fn embedding_bwd_bf16_to_f32<DOut: DevicePtr<bf16>, DT: DevicePtrMut<f32>>(
        &self,
        env: &CudaEnv,
        dout: &DOut,
        csr: &EmbeddingCsr,
        dtable: &mut DT,
        d: usize,
    ) -> Result<()> {
        if csr.num_unique == 0 || d == 0 {
            return Ok(());
        }
        let block = next_pow2_capped(d, 256);
        let cfg = LaunchConfig {
            grid_dim: (csr.num_unique as u32, 1, 1),
            block_dim: (block, 1, 1),
            shared_mem_bytes: 0,
        };
        let (ui, di) = (csr.num_unique as i32, d as i32);
        let (dp, _gd) = dout.device_ptr(&env.stream);
        let (dtp, _gdt) = dtable.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.embedding_bwd_csr_bf16_to_f32)
                .arg(&dp)
                .arg(&csr.unique_ids)
                .arg(&csr.offsets)
                .arg(&csr.positions)
                .arg(&dtp)
                .arg(&ui)
                .arg(&di)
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
