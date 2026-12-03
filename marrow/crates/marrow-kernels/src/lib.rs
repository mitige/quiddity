pub mod cpu_ref;
pub mod cuda_src;
pub mod gradcheck;

mod attn;
mod elementwise;
mod embedding;
mod gates;
mod lora;
mod loss;
mod norm;
mod optim;
mod rope_swiglu;

pub use embedding::EmbeddingCsr;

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
}
