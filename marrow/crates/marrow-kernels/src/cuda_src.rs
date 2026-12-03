/// Inline CUDA-C kernels compiled at runtime via NVRTC for the device's own SM (>= 8.0, see
/// `marrow_cuda::nvrtc_arch`; override with `MARROW_CUDA_ARCH`), use_fast_math=false.
/// Determinism first: fixed-order tree reductions, zero non-deterministic float atomics.

pub const ELEMENTWISE_AND_NORM_CU: &str = include_str!("../kernels/elementwise_norm.cu");

/// Header-free NVRTC BF16 mixed-precision kernels (BF16 I/O, FP32 internal math & deterministic reductions).
/// Zero floating-point atomics; 100% deterministic across runs.
pub const BF16_KERNELS_CU: &str = include_str!("../kernels/bf16_kernels.cu");

/// Flash-style tiled online-softmax Causal GQA Attention (forward + deterministic zero-atomic backward).
/// Warp-cooperative subwarp-8 design:
///   blockDim.x = 256 = 32 rows x 8 lanes/row (8 warps/block -> high SM 8.6 occupancy).
///   Each lane holds only Dh/8 floats in registers (<= 16 regs for Dh<=128 -> ZERO local-memory spill!).
///   8-lane dot products use register-only __shfl_xor_sync.
///   100% deterministic, zero float atomics, zero O(T^2) VRAM.
pub const FLASH_ATTN_CU: &str = include_str!("../kernels/flash_attn.cu");

/// SM 8.6 BF16 Tensor-Core FlashAttention-2 (`Dh=64` fast path using `mma.sync.aligned.m16n8k16` + `ldmatrix`,
/// plus deterministic generic `Dh<=128` fallback, plus KV-cached `flash_decode_bf16_fwd` for decode & chunked prefill).
/// Zero O(T^2) VRAM, zero float atomics, 100% deterministic.
pub const FLASH_ATTN_BF16_CU: &str = include_str!("../kernels/flash_attn_bf16.cu");
