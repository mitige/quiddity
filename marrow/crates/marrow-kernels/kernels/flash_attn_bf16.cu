
#define FA_LD 72
#define FA_MAX_ELEMS 16
#define FA_TILE_GEN 32
#define FA_SUBWARP 8

__device__ __forceinline__ unsigned short f32_to_bf16_rn(float f) {
    unsigned short res;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(res) : "f"(f));
    return res;
}

__device__ __forceinline__ unsigned int pack_bf16x2_rn(float lo, float hi) {
    unsigned int res;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(res) : "f"(lo), "f"(hi));
    return res;
}

__device__ __forceinline__ float bf16_to_f32_rn(unsigned short b) {
    return __uint_as_float(((unsigned int)b) << 16);
}

__device__ __forceinline__ unsigned int smem_u32addr(const void* smem_ptr) {
    unsigned int addr;
    asm volatile(
        "{ .reg .u64 u64addr; cvta.to.shared.u64 u64addr, %1; cvt.u32.u64 %0, u64addr; }"
        : "=r"(addr) : "l"(smem_ptr)
    );
    return addr;
}

__device__ __forceinline__ void ldmatrix_x2(unsigned int& r0, unsigned int& r1, unsigned int addr) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];"
        : "=r"(r0), "=r"(r1) : "r"(addr)
    );
}

__device__ __forceinline__ void ldmatrix_x2_trans(unsigned int& r0, unsigned int& r1, unsigned int addr) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];"
        : "=r"(r0), "=r"(r1) : "r"(addr)
    );
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    unsigned int a0, unsigned int a1, unsigned int a2, unsigned int a3,
    unsigned int b0, unsigned int b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

__device__ __forceinline__ float subwarp8_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}

__device__ __forceinline__ float warp32_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}

__device__ __forceinline__ float fa_calc_ds(
    float s_val, float dp_val, int q_r, int j_c, int T, int causal, int pos_offset,
    float scale, float lse_r, float d_r
) {
    if (q_r < T && j_c < T && (!causal || j_c <= q_r + pos_offset)) {
        float p = expf(s_val * scale - lse_r);
        return p * (dp_val - d_r) * scale;
    }
    return 0.0f;
}

__device__ __forceinline__ void fa_calc_p_ds(
    float st_v, float dpt_v, int j_r, int i_c, int T, int causal, int pos_offset,
    float scale, float lse_c, float d_c, float& p_out, float& ds_out
) {
    if (j_r < T && i_c < T && (!causal || j_r <= i_c + pos_offset)) {
        float p = expf(st_v * scale - lse_c);
        p_out = p;
        ds_out = p * (dpt_v - d_c) * scale;
    } else {
        p_out = 0.0f;
        ds_out = 0.0f;
    }
}

// =========================================================================
// 1. SM 8.6 Tensor-Core FlashAttention-2 Forward (Dh = 64, Br = 64, Bc = 64)
//    blockDim.x = 128 (4 warps, 16 Q rows/warp), smem = 18,432 bytes
// =========================================================================
extern "C" __global__ void flash_attn_bf16_fwd_dh64(
    const unsigned short* __restrict__ Q,
    const unsigned short* __restrict__ K,
    const unsigned short* __restrict__ V,
    unsigned short* __restrict__ O,
    float* __restrict__ LSE,
    float* __restrict__ prefix_attn_mass,
    int B,
    int T,
    int H_q,
    int H_kv,
    float scale,
    int causal,
    int pos_offset,
    int prefix_len
) {
    extern __shared__ unsigned short smem[];
    unsigned short* sK = smem;               // [64, 72]
    unsigned short* sV = smem + 64 * FA_LD;  // [64, 72]

    const int q_tile = blockIdx.x;
    const int bh = blockIdx.y;
    const int b = bh / H_q;
    const int hq = bh % H_q;
    const int hkv = hq / (H_q / H_kv);

    const int tid = threadIdx.x;
    const int warp = tid >> 5;   // 0..3
    const int lane = tid & 31;   // 0..31
    const int groupID = lane >> 2; // 0..7
    const int t = lane & 3;        // 0..3

    const int q_warp_base = q_tile * 64 + warp * 16;
    const int q_row0 = q_warp_base + groupID;
    const int q_row1 = q_warp_base + groupID + 8;

    // Load Q[16, 64] into register fragments for entire block lifetime
    unsigned int q_frag[4][4];
    const size_t q_base0 = (q_row0 < T) ? ((((size_t)b * T + q_row0) * H_q + hq) * 64) : 0;
    const size_t q_base1 = (q_row1 < T) ? ((((size_t)b * T + q_row1) * H_q + hq) * 64) : 0;
    #pragma unroll
    for (int kt = 0; kt < 4; ++kt) {
        int d0 = kt * 16 + 2 * t;
        int d1 = d0 + 8;
        if (q_row0 < T) {
            q_frag[kt][0] = *(const unsigned int*)(Q + q_base0 + d0);
            q_frag[kt][2] = *(const unsigned int*)(Q + q_base0 + d1);
        } else {
            q_frag[kt][0] = 0u;
            q_frag[kt][2] = 0u;
        }
        if (q_row1 < T) {
            q_frag[kt][1] = *(const unsigned int*)(Q + q_base1 + d0);
            q_frag[kt][3] = *(const unsigned int*)(Q + q_base1 + d1);
        } else {
            q_frag[kt][1] = 0u;
            q_frag[kt][3] = 0u;
        }
    }

    float O_acc[8][4];
    #pragma unroll
    for (int dt = 0; dt < 8; ++dt) {
        O_acc[dt][0] = 0.0f; O_acc[dt][1] = 0.0f;
        O_acc[dt][2] = 0.0f; O_acc[dt][3] = 0.0f;
    }
    float m0 = -1e30f, m1 = -1e30f;
    float l0 = 0.0f, l1 = 0.0f;
    float pref0 = 0.0f, pref1 = 0.0f;
    const float NEG_INF = __int_as_float(0xff800000);

    int q_max = min(T - 1, q_tile * 64 + 63);
    int max_j = causal ? (int)min((long long)T, (long long)q_max + (long long)pos_offset + 1LL) : T;

    const int ld_r = lane & 7;
    const int ld_c = ((lane >> 3) & 1) * 8;
    const int ld_tr = lane & 15;

    for (int j_start = 0; j_start < max_j; j_start += 64) {
        // Vectorized uint4 cooperative load of sK[64, 64] and sV[64, 64]
        #pragma unroll
        for (int idx = tid; idx < 512; idx += 128) {
            int r = idx >> 3;
            int c8 = (idx & 7) * 8;
            int j = j_start + r;
            if (j < T) {
                size_t kv_base = (((size_t)b * T + j) * H_kv + hkv) * 64 + c8;
                *(uint4*)(sK + r * FA_LD + c8) = *(const uint4*)(K + kv_base);
                *(uint4*)(sV + r * FA_LD + c8) = *(const uint4*)(V + kv_base);
            } else {
                uint4 z = make_uint4(0u, 0u, 0u, 0u);
                *(uint4*)(sK + r * FA_LD + c8) = z;
                *(uint4*)(sV + r * FA_LD + c8) = z;
            }
        }
        __syncthreads();

        // Step 1: S[16, 64] = Q[16, 64] @ sK[64, 64]^T
        float S[8][4];
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            S[nt][0] = 0.0f; S[nt][1] = 0.0f;
            S[nt][2] = 0.0f; S[nt][3] = 0.0f;
        }
        #pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                unsigned int b0, b1;
                unsigned int addr = smem_u32addr(sK + (nt * 8 + ld_r) * FA_LD + kt * 16 + ld_c);
                ldmatrix_x2(b0, b1, addr);
                mma_m16n8k16_bf16(
                    S[nt][0], S[nt][1], S[nt][2], S[nt][3],
                    q_frag[kt][0], q_frag[kt][1], q_frag[kt][2], q_frag[kt][3],
                    b0, b1
                );
            }
        }

        // Step 2: Scale, mask, and register-only quad-shuffle online softmax
        float row_max0 = NEG_INF;
        float row_max1 = NEG_INF;
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            int j0 = j_start + nt * 8 + 2 * t;
            int j1 = j0 + 1;
            bool v00 = (j0 < T) && (!causal || j0 <= q_row0 + pos_offset);
            bool v01 = (j1 < T) && (!causal || j1 <= q_row0 + pos_offset);
            bool v10 = (j0 < T) && (!causal || j0 <= q_row1 + pos_offset);
            bool v11 = (j1 < T) && (!causal || j1 <= q_row1 + pos_offset);
            S[nt][0] = v00 ? (S[nt][0] * scale) : NEG_INF;
            S[nt][1] = v01 ? (S[nt][1] * scale) : NEG_INF;
            S[nt][2] = v10 ? (S[nt][2] * scale) : NEG_INF;
            S[nt][3] = v11 ? (S[nt][3] * scale) : NEG_INF;
            row_max0 = fmaxf(row_max0, fmaxf(S[nt][0], S[nt][1]));
            row_max1 = fmaxf(row_max1, fmaxf(S[nt][2], S[nt][3]));
        }
        row_max0 = fmaxf(row_max0, __shfl_xor_sync(0xffffffffu, row_max0, 1));
        row_max0 = fmaxf(row_max0, __shfl_xor_sync(0xffffffffu, row_max0, 2));
        row_max1 = fmaxf(row_max1, __shfl_xor_sync(0xffffffffu, row_max1, 1));
        row_max1 = fmaxf(row_max1, __shfl_xor_sync(0xffffffffu, row_max1, 2));

        float m_new0 = fmaxf(m0, row_max0);
        float m_new1 = fmaxf(m1, row_max1);
        float alpha0 = expf(m0 - m_new0);
        float alpha1 = expf(m1 - m_new1);
        l0 *= alpha0;
        l1 *= alpha1;
        if (prefix_attn_mass != nullptr) {
            pref0 *= alpha0;
            pref1 *= alpha1;
        }
        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            O_acc[dt][0] *= alpha0;
            O_acc[dt][1] *= alpha0;
            O_acc[dt][2] *= alpha1;
            O_acc[dt][3] *= alpha1;
        }

        float psum0 = 0.0f, psum1 = 0.0f;
        float ppref0 = 0.0f, ppref1 = 0.0f;
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            float p00 = expf(S[nt][0] - m_new0);
            float p01 = expf(S[nt][1] - m_new0);
            float p10 = expf(S[nt][2] - m_new1);
            float p11 = expf(S[nt][3] - m_new1);
            S[nt][0] = p00; S[nt][1] = p01;
            S[nt][2] = p10; S[nt][3] = p11;
            psum0 += p00 + p01;
            psum1 += p10 + p11;
            if (prefix_attn_mass != nullptr) {
                int j0 = j_start + nt * 8 + 2 * t;
                int j1 = j0 + 1;
                if (j0 < prefix_len) { ppref0 += p00; ppref1 += p10; }
                if (j1 < prefix_len) { ppref0 += p01; ppref1 += p11; }
            }
        }
        psum0 += __shfl_xor_sync(0xffffffffu, psum0, 1);
        psum0 += __shfl_xor_sync(0xffffffffu, psum0, 2);
        psum1 += __shfl_xor_sync(0xffffffffu, psum1, 1);
        psum1 += __shfl_xor_sync(0xffffffffu, psum1, 2);
        l0 += psum0;
        l1 += psum1;
        if (prefix_attn_mass != nullptr) {
            ppref0 += __shfl_xor_sync(0xffffffffu, ppref0, 1);
            ppref0 += __shfl_xor_sync(0xffffffffu, ppref0, 2);
            ppref1 += __shfl_xor_sync(0xffffffffu, ppref1, 1);
            ppref1 += __shfl_xor_sync(0xffffffffu, ppref1, 2);
            pref0 += ppref0;
            pref1 += ppref1;
        }
        m0 = m_new0;
        m1 = m_new1;

        // Step 3: O_acc[16, 64] += P_bf16[16, 64] @ sV[64, 64]
        #pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            unsigned int a0 = pack_bf16x2_rn(S[2 * kt][0],     S[2 * kt][1]);
            unsigned int a1 = pack_bf16x2_rn(S[2 * kt][2],     S[2 * kt][3]);
            unsigned int a2 = pack_bf16x2_rn(S[2 * kt + 1][0], S[2 * kt + 1][1]);
            unsigned int a3 = pack_bf16x2_rn(S[2 * kt + 1][2], S[2 * kt + 1][3]);
            #pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                unsigned int b0, b1;
                unsigned int addr = smem_u32addr(sV + (kt * 16 + ld_tr) * FA_LD + dt * 8);
                ldmatrix_x2_trans(b0, b1, addr);
                mma_m16n8k16_bf16(
                    O_acc[dt][0], O_acc[dt][1], O_acc[dt][2], O_acc[dt][3],
                    a0, a1, a2, a3, b0, b1
                );
            }
        }
        __syncthreads();
    }

    // Epilogue: normalize and store O (BF16) + LSE (FP32)
    float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    if (q_row0 < T) {
        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            *(unsigned int*)(O + q_base0 + dt * 8 + 2 * t) =
                pack_bf16x2_rn(O_acc[dt][0] * inv_l0, O_acc[dt][1] * inv_l0);
        }
        if (t == 0) {
            size_t lse_off = ((size_t)b * H_q + hq) * T + q_row0;
            LSE[lse_off] = (l0 > 0.0f) ? (m0 + logf(l0)) : 0.0f;
            if (prefix_attn_mass != nullptr) {
                prefix_attn_mass[lse_off] = pref0 * inv_l0;
            }
        }
    }
    if (q_row1 < T) {
        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            *(unsigned int*)(O + q_base1 + dt * 8 + 2 * t) =
                pack_bf16x2_rn(O_acc[dt][2] * inv_l1, O_acc[dt][3] * inv_l1);
        }
        if (t == 0) {
            size_t lse_off = ((size_t)b * H_q + hq) * T + q_row1;
            LSE[lse_off] = (l1 > 0.0f) ? (m1 + logf(l1)) : 0.0f;
            if (prefix_attn_mass != nullptr) {
                prefix_attn_mass[lse_off] = pref1 * inv_l1;
            }
        }
    }
}

// =========================================================================
// 2. FlashAttention-2 BF16 Backward Preprocess: D[b, hq, i] = dot(dO, O)
//    Subwarp-8 cooperative (256 threads = 32 rows x 8 lanes)
// =========================================================================
extern "C" __global__ void flash_attn_bwd_preprocess_bf16(
    const unsigned short* __restrict__ O,
    const unsigned short* __restrict__ dO,
    float* __restrict__ D_out,
    int B,
    int T,
    int H_q,
    int Dh
) {
    int row_idx = blockIdx.x * 32 + (threadIdx.x >> 3);
    int lane = threadIdx.x & 7;
    int total = B * H_q * T;
    if (row_idx >= total) return;

    int i = row_idx % T;
    int rem = row_idx / T;
    int hq = rem % H_q;
    int b = rem / H_q;

    size_t base = (((size_t)b * T + i) * H_q + hq) * Dh;
    float acc = 0.0f;
    for (int d = lane; d < Dh; d += 8) {
        acc += bf16_to_f32_rn(dO[base + d]) * bf16_to_f32_rn(O[base + d]);
    }
    acc = subwarp8_sum(acc);
    if (lane == 0) {
        D_out[row_idx] = acc;
    }
}

// =========================================================================
// 3. SM 8.6 Tensor-Core FlashAttention-2 Backward dQ (Dh = 64, Br = 64, Bc = 32)
//    Zero atomics, 100% deterministic, smem = 9,216 bytes
// =========================================================================
extern "C" __global__ void flash_attn_bf16_bwd_dq_dh64(
    const unsigned short* __restrict__ Q,
    const unsigned short* __restrict__ K,
    const unsigned short* __restrict__ V,
    const unsigned short* __restrict__ dO,
    const float* __restrict__ LSE,
    const float* __restrict__ D_vec,
    unsigned short* __restrict__ dQ,
    int B,
    int T,
    int H_q,
    int H_kv,
    float scale,
    int causal,
    int pos_offset
) {
    extern __shared__ unsigned short smem[];
    unsigned short* sK = smem;              // [32, 72]
    unsigned short* sV = smem + 32 * FA_LD; // [32, 72]

    const int q_tile = blockIdx.x;
    const int bh = blockIdx.y;
    const int b = bh / H_q;
    const int hq = bh % H_q;
    const int hkv = hq / (H_q / H_kv);

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int groupID = lane >> 2;
    const int t = lane & 3;

    const int q_warp_base = q_tile * 64 + warp * 16;
    const int q_row0 = q_warp_base + groupID;
    const int q_row1 = q_warp_base + groupID + 8;

    const size_t q_base0 = (q_row0 < T) ? ((((size_t)b * T + q_row0) * H_q + hq) * 64) : 0;
    const size_t q_base1 = (q_row1 < T) ? ((((size_t)b * T + q_row1) * H_q + hq) * 64) : 0;
    float lse0 = 0.0f, d0_val = 0.0f;
    float lse1 = 0.0f, d1_val = 0.0f;
    if (q_row0 < T) {
        size_t off = ((size_t)b * H_q + hq) * T + q_row0;
        lse0 = LSE[off];
        d0_val = D_vec[off];
    }
    if (q_row1 < T) {
        size_t off = ((size_t)b * H_q + hq) * T + q_row1;
        lse1 = LSE[off];
        d1_val = D_vec[off];
    }

    unsigned int q_frag[4][4];
    unsigned int do_frag[4][4];
    #pragma unroll
    for (int kt = 0; kt < 4; ++kt) {
        int col0 = kt * 16 + 2 * t;
        int col1 = col0 + 8;
        if (q_row0 < T) {
            q_frag[kt][0]  = *(const unsigned int*)(Q  + q_base0 + col0);
            q_frag[kt][2]  = *(const unsigned int*)(Q  + q_base0 + col1);
            do_frag[kt][0] = *(const unsigned int*)(dO + q_base0 + col0);
            do_frag[kt][2] = *(const unsigned int*)(dO + q_base0 + col1);
        } else {
            q_frag[kt][0] = 0u; q_frag[kt][2] = 0u;
            do_frag[kt][0] = 0u; do_frag[kt][2] = 0u;
        }
        if (q_row1 < T) {
            q_frag[kt][1]  = *(const unsigned int*)(Q  + q_base1 + col0);
            q_frag[kt][3]  = *(const unsigned int*)(Q  + q_base1 + col1);
            do_frag[kt][1] = *(const unsigned int*)(dO + q_base1 + col0);
            do_frag[kt][3] = *(const unsigned int*)(dO + q_base1 + col1);
        } else {
            q_frag[kt][1] = 0u; q_frag[kt][3] = 0u;
            do_frag[kt][1] = 0u; do_frag[kt][3] = 0u;
        }
    }

    float dq_acc[8][4];
    #pragma unroll
    for (int dt = 0; dt < 8; ++dt) {
        dq_acc[dt][0] = 0.0f; dq_acc[dt][1] = 0.0f;
        dq_acc[dt][2] = 0.0f; dq_acc[dt][3] = 0.0f;
    }

    int q_max = min(T - 1, q_tile * 64 + 63);
    int max_j = causal ? (int)min((long long)T, (long long)q_max + (long long)pos_offset + 1LL) : T;

    const int ld_r = lane & 7;
    const int ld_c = ((lane >> 3) & 1) * 8;
    const int ld_tr = lane & 15;

    for (int j_start = 0; j_start < max_j; j_start += 32) {
        // Load 32 rows x 64 bf16 = 256 uint4s (2 per thread)
        #pragma unroll
        for (int idx = tid; idx < 256; idx += 128) {
            int r = idx >> 3;
            int c8 = (idx & 7) * 8;
            int j = j_start + r;
            if (j < T) {
                size_t kv_base = (((size_t)b * T + j) * H_kv + hkv) * 64 + c8;
                *(uint4*)(sK + r * FA_LD + c8) = *(const uint4*)(K + kv_base);
                *(uint4*)(sV + r * FA_LD + c8) = *(const uint4*)(V + kv_base);
            } else {
                uint4 z = make_uint4(0u, 0u, 0u, 0u);
                *(uint4*)(sK + r * FA_LD + c8) = z;
                *(uint4*)(sV + r * FA_LD + c8) = z;
            }
        }
        __syncthreads();

        // S[16, 32] = Q @ sK^T, dP[16, 32] = dO @ sV^T
        float S[4][4];
        float dP[4][4];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            S[nt][0] = 0.0f;  S[nt][1] = 0.0f;  S[nt][2] = 0.0f;  S[nt][3] = 0.0f;
            dP[nt][0] = 0.0f; dP[nt][1] = 0.0f; dP[nt][2] = 0.0f; dP[nt][3] = 0.0f;
        }
        #pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                unsigned int bk0, bk1, bv0, bv1;
                ldmatrix_x2(bk0, bk1, smem_u32addr(sK + (nt * 8 + ld_r) * FA_LD + kt * 16 + ld_c));
                mma_m16n8k16_bf16(
                    S[nt][0], S[nt][1], S[nt][2], S[nt][3],
                    q_frag[kt][0], q_frag[kt][1], q_frag[kt][2], q_frag[kt][3],
                    bk0, bk1
                );
                ldmatrix_x2(bv0, bv1, smem_u32addr(sV + (nt * 8 + ld_r) * FA_LD + kt * 16 + ld_c));
                mma_m16n8k16_bf16(
                    dP[nt][0], dP[nt][1], dP[nt][2], dP[nt][3],
                    do_frag[kt][0], do_frag[kt][1], do_frag[kt][2], do_frag[kt][3],
                    bv0, bv1
                );
            }
        }

        // Compute dS[16, 32] in registers and immediately pack to BF16
        unsigned int ds_frag[2][4];
        #pragma unroll
        for (int kt = 0; kt < 2; ++kt) {
            int nt0 = 2 * kt;
            int nt1 = nt0 + 1;
            int j0a = j_start + nt0 * 8 + 2 * t;
            int j0b = j0a + 1;
            int j1a = j_start + nt1 * 8 + 2 * t;
            int j1b = j1a + 1;

            float ds00 = fa_calc_ds(S[nt0][0], dP[nt0][0], q_row0, j0a, T, causal, pos_offset, scale, lse0, d0_val);
            float ds01 = fa_calc_ds(S[nt0][1], dP[nt0][1], q_row0, j0b, T, causal, pos_offset, scale, lse0, d0_val);
            float ds10 = fa_calc_ds(S[nt0][2], dP[nt0][2], q_row1, j0a, T, causal, pos_offset, scale, lse1, d1_val);
            float ds11 = fa_calc_ds(S[nt0][3], dP[nt0][3], q_row1, j0b, T, causal, pos_offset, scale, lse1, d1_val);
            float ds20 = fa_calc_ds(S[nt1][0], dP[nt1][0], q_row0, j1a, T, causal, pos_offset, scale, lse0, d0_val);
            float ds21 = fa_calc_ds(S[nt1][1], dP[nt1][1], q_row0, j1b, T, causal, pos_offset, scale, lse0, d0_val);
            float ds30 = fa_calc_ds(S[nt1][2], dP[nt1][2], q_row1, j1a, T, causal, pos_offset, scale, lse1, d1_val);
            float ds31 = fa_calc_ds(S[nt1][3], dP[nt1][3], q_row1, j1b, T, causal, pos_offset, scale, lse1, d1_val);

            ds_frag[kt][0] = pack_bf16x2_rn(ds00, ds01);
            ds_frag[kt][1] = pack_bf16x2_rn(ds10, ds11);
            ds_frag[kt][2] = pack_bf16x2_rn(ds20, ds21);
            ds_frag[kt][3] = pack_bf16x2_rn(ds30, ds31);
        }

        // dQ_acc[16, 64] += dS_bf16[16, 32] @ sK[32, 64]
        #pragma unroll
        for (int kt = 0; kt < 2; ++kt) {
            #pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                unsigned int b0, b1;
                ldmatrix_x2_trans(b0, b1, smem_u32addr(sK + (kt * 16 + ld_tr) * FA_LD + dt * 8));
                mma_m16n8k16_bf16(
                    dq_acc[dt][0], dq_acc[dt][1], dq_acc[dt][2], dq_acc[dt][3],
                    ds_frag[kt][0], ds_frag[kt][1], ds_frag[kt][2], ds_frag[kt][3],
                    b0, b1
                );
            }
        }
        __syncthreads();
    }

    if (q_row0 < T) {
        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            *(unsigned int*)(dQ + q_base0 + dt * 8 + 2 * t) =
                pack_bf16x2_rn(dq_acc[dt][0], dq_acc[dt][1]);
        }
    }
    if (q_row1 < T) {
        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            *(unsigned int*)(dQ + q_base1 + dt * 8 + 2 * t) =
                pack_bf16x2_rn(dq_acc[dt][2], dq_acc[dt][3]);
        }
    }
}

// =========================================================================
// 4. SM 8.6 Tensor-Core FlashAttention-2 Backward dK/dV (Dh = 64, Bc_kv = 64, Br_tile = 32)
//    Native GQA loop, zero atomics, 100% deterministic, smem = 9,472 bytes
// =========================================================================
extern "C" __global__ void flash_attn_bf16_bwd_dkv_dh64(
    const unsigned short* __restrict__ Q,
    const unsigned short* __restrict__ K,
    const unsigned short* __restrict__ V,
    const unsigned short* __restrict__ dO,
    const float* __restrict__ LSE,
    const float* __restrict__ D_vec,
    unsigned short* __restrict__ dK,
    unsigned short* __restrict__ dV,
    int B,
    int T,
    int H_q,
    int H_kv,
    float scale,
    int causal,
    int pos_offset
) {
    extern __shared__ unsigned short smem[];
    unsigned short* sQ   = smem;                                 // [32, 72] = 4608 B
    unsigned short* sdO  = smem + 32 * FA_LD;                    // [32, 72] = 4608 B
    float* sLSE          = (float*)(smem + 64 * FA_LD);          // [32] = 128 B
    float* sD            = sLSE + 32;                            // [32] = 128 B

    const int kv_tile = blockIdx.x;
    const int bhkv = blockIdx.y;
    const int b = bhkv / H_kv;
    const int hkv = bhkv % H_kv;
    const int group = H_q / H_kv;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int groupID = lane >> 2;
    const int t = lane & 3;

    const int kv_warp_base = kv_tile * 64 + warp * 16;
    const int j_row0 = kv_warp_base + groupID;
    const int j_row1 = kv_warp_base + groupID + 8;

    const size_t kv_base0 = (j_row0 < T) ? ((((size_t)b * T + j_row0) * H_kv + hkv) * 64) : 0;
    const size_t kv_base1 = (j_row1 < T) ? ((((size_t)b * T + j_row1) * H_kv + hkv) * 64) : 0;

    unsigned int k_frag[4][4];
    unsigned int v_frag[4][4];
    #pragma unroll
    for (int kt = 0; kt < 4; ++kt) {
        int col0 = kt * 16 + 2 * t;
        int col1 = col0 + 8;
        if (j_row0 < T) {
            k_frag[kt][0] = *(const unsigned int*)(K + kv_base0 + col0);
            k_frag[kt][2] = *(const unsigned int*)(K + kv_base0 + col1);
            v_frag[kt][0] = *(const unsigned int*)(V + kv_base0 + col0);
            v_frag[kt][2] = *(const unsigned int*)(V + kv_base0 + col1);
        } else {
            k_frag[kt][0] = 0u; k_frag[kt][2] = 0u;
            v_frag[kt][0] = 0u; v_frag[kt][2] = 0u;
        }
        if (j_row1 < T) {
            k_frag[kt][1] = *(const unsigned int*)(K + kv_base1 + col0);
            k_frag[kt][3] = *(const unsigned int*)(K + kv_base1 + col1);
            v_frag[kt][1] = *(const unsigned int*)(V + kv_base1 + col0);
            v_frag[kt][3] = *(const unsigned int*)(V + kv_base1 + col1);
        } else {
            k_frag[kt][1] = 0u; k_frag[kt][3] = 0u;
            v_frag[kt][1] = 0u; v_frag[kt][3] = 0u;
        }
    }

    float dk_acc[8][4];
    float dv_acc[8][4];
    #pragma unroll
    for (int dt = 0; dt < 8; ++dt) {
        dk_acc[dt][0] = 0.0f; dk_acc[dt][1] = 0.0f; dk_acc[dt][2] = 0.0f; dk_acc[dt][3] = 0.0f;
        dv_acc[dt][0] = 0.0f; dv_acc[dt][1] = 0.0f; dv_acc[dt][2] = 0.0f; dv_acc[dt][3] = 0.0f;
    }

    int i_min = causal ? max(0, kv_tile * 64 - pos_offset) : 0;
    const int ld_r = lane & 7;
    const int ld_c = ((lane >> 3) & 1) * 8;
    const int ld_tr = lane & 15;

    for (int g = 0; g < group; ++g) {
        int hq = hkv * group + g;
        for (int i_start = i_min; i_start < T; i_start += 32) {
            // Load sQ[32, 64] and sdO[32, 64]
            #pragma unroll
            for (int idx = tid; idx < 256; idx += 128) {
                int r = idx >> 3;
                int c8 = (idx & 7) * 8;
                int i = i_start + r;
                if (i < T) {
                    size_t q_base = (((size_t)b * T + i) * H_q + hq) * 64 + c8;
                    *(uint4*)(sQ  + r * FA_LD + c8) = *(const uint4*)(Q  + q_base);
                    *(uint4*)(sdO + r * FA_LD + c8) = *(const uint4*)(dO + q_base);
                } else {
                    uint4 z = make_uint4(0u, 0u, 0u, 0u);
                    *(uint4*)(sQ  + r * FA_LD + c8) = z;
                    *(uint4*)(sdO + r * FA_LD + c8) = z;
                }
            }
            if (tid < 32) {
                int i = i_start + tid;
                if (i < T) {
                    size_t off = ((size_t)b * H_q + hq) * T + i;
                    sLSE[tid] = LSE[off];
                    sD[tid]   = D_vec[off];
                } else {
                    sLSE[tid] = 0.0f;
                    sD[tid]   = 0.0f;
                }
            }
            __syncthreads();

            // S_T[16, 32] = K @ sQ^T, dP_T[16, 32] = V @ sdO^T
            float S_T[4][4];
            float dP_T[4][4];
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                S_T[nt][0] = 0.0f;  S_T[nt][1] = 0.0f;  S_T[nt][2] = 0.0f;  S_T[nt][3] = 0.0f;
                dP_T[nt][0] = 0.0f; dP_T[nt][1] = 0.0f; dP_T[nt][2] = 0.0f; dP_T[nt][3] = 0.0f;
            }
            #pragma unroll
            for (int kt = 0; kt < 4; ++kt) {
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    unsigned int bq0, bq1, bo0, bo1;
                    ldmatrix_x2(bq0, bq1, smem_u32addr(sQ + (nt * 8 + ld_r) * FA_LD + kt * 16 + ld_c));
                    mma_m16n8k16_bf16(
                        S_T[nt][0], S_T[nt][1], S_T[nt][2], S_T[nt][3],
                        k_frag[kt][0], k_frag[kt][1], k_frag[kt][2], k_frag[kt][3],
                        bq0, bq1
                    );
                    ldmatrix_x2(bo0, bo1, smem_u32addr(sdO + (nt * 8 + ld_r) * FA_LD + kt * 16 + ld_c));
                    mma_m16n8k16_bf16(
                        dP_T[nt][0], dP_T[nt][1], dP_T[nt][2], dP_T[nt][3],
                        v_frag[kt][0], v_frag[kt][1], v_frag[kt][2], v_frag[kt][3],
                        bo0, bo1
                    );
                }
            }

            // Pack P_T and dS_T directly to BF16 registers
            unsigned int p_frag[2][4];
            unsigned int ds_frag[2][4];
            #pragma unroll
            for (int kt = 0; kt < 2; ++kt) {
                int nt0 = 2 * kt;
                int nt1 = nt0 + 1;
                int c0a = nt0 * 8 + 2 * t;
                int c0b = c0a + 1;
                int c1a = nt1 * 8 + 2 * t;
                int c1b = c1a + 1;

                float l0a = sLSE[c0a], d0a = sD[c0a];
                float l0b = sLSE[c0b], d0b = sD[c0b];
                float l1a = sLSE[c1a], d1a = sD[c1a];
                float l1b = sLSE[c1b], d1b = sD[c1b];

                int i0a = i_start + c0a, i0b = i_start + c0b;
                int i1a = i_start + c1a, i1b = i_start + c1b;

                float p00, p01, p10, p11, p20, p21, p30, p31;
                float ds00, ds01, ds10, ds11, ds20, ds21, ds30, ds31;
                fa_calc_p_ds(S_T[nt0][0], dP_T[nt0][0], j_row0, i0a, T, causal, pos_offset, scale, l0a, d0a, p00, ds00);
                fa_calc_p_ds(S_T[nt0][1], dP_T[nt0][1], j_row0, i0b, T, causal, pos_offset, scale, l0b, d0b, p01, ds01);
                fa_calc_p_ds(S_T[nt0][2], dP_T[nt0][2], j_row1, i0a, T, causal, pos_offset, scale, l0a, d0a, p10, ds10);
                fa_calc_p_ds(S_T[nt0][3], dP_T[nt0][3], j_row1, i0b, T, causal, pos_offset, scale, l0b, d0b, p11, ds11);
                fa_calc_p_ds(S_T[nt1][0], dP_T[nt1][0], j_row0, i1a, T, causal, pos_offset, scale, l1a, d1a, p20, ds20);
                fa_calc_p_ds(S_T[nt1][1], dP_T[nt1][1], j_row0, i1b, T, causal, pos_offset, scale, l1b, d1b, p21, ds21);
                fa_calc_p_ds(S_T[nt1][2], dP_T[nt1][2], j_row1, i1a, T, causal, pos_offset, scale, l1a, d1a, p30, ds30);
                fa_calc_p_ds(S_T[nt1][3], dP_T[nt1][3], j_row1, i1b, T, causal, pos_offset, scale, l1b, d1b, p31, ds31);

                p_frag[kt][0]  = pack_bf16x2_rn(p00, p01);
                p_frag[kt][1]  = pack_bf16x2_rn(p10, p11);
                p_frag[kt][2]  = pack_bf16x2_rn(p20, p21);
                p_frag[kt][3]  = pack_bf16x2_rn(p30, p31);
                ds_frag[kt][0] = pack_bf16x2_rn(ds00, ds01);
                ds_frag[kt][1] = pack_bf16x2_rn(ds10, ds11);
                ds_frag[kt][2] = pack_bf16x2_rn(ds20, ds21);
                ds_frag[kt][3] = pack_bf16x2_rn(ds30, ds31);
            }

            // dV += P_T @ sdO, dK += dS_T @ sQ
            #pragma unroll
            for (int kt = 0; kt < 2; ++kt) {
                #pragma unroll
                for (int dt = 0; dt < 8; ++dt) {
                    unsigned int bo0, bo1, bq0, bq1;
                    ldmatrix_x2_trans(bo0, bo1, smem_u32addr(sdO + (kt * 16 + ld_tr) * FA_LD + dt * 8));
                    mma_m16n8k16_bf16(
                        dv_acc[dt][0], dv_acc[dt][1], dv_acc[dt][2], dv_acc[dt][3],
                        p_frag[kt][0], p_frag[kt][1], p_frag[kt][2], p_frag[kt][3],
                        bo0, bo1
                    );
                    ldmatrix_x2_trans(bq0, bq1, smem_u32addr(sQ + (kt * 16 + ld_tr) * FA_LD + dt * 8));
                    mma_m16n8k16_bf16(
                        dk_acc[dt][0], dk_acc[dt][1], dk_acc[dt][2], dk_acc[dt][3],
                        ds_frag[kt][0], ds_frag[kt][1], ds_frag[kt][2], ds_frag[kt][3],
                        bq0, bq1
                    );
                }
            }
            __syncthreads();
        }
    }

    if (j_row0 < T) {
        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            *(unsigned int*)(dK + kv_base0 + dt * 8 + 2 * t) = pack_bf16x2_rn(dk_acc[dt][0], dk_acc[dt][1]);
            *(unsigned int*)(dV + kv_base0 + dt * 8 + 2 * t) = pack_bf16x2_rn(dv_acc[dt][0], dv_acc[dt][1]);
        }
    }
    if (j_row1 < T) {
        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            *(unsigned int*)(dK + kv_base1 + dt * 8 + 2 * t) = pack_bf16x2_rn(dk_acc[dt][2], dk_acc[dt][3]);
            *(unsigned int*)(dV + kv_base1 + dt * 8 + 2 * t) = pack_bf16x2_rn(dv_acc[dt][2], dv_acc[dt][3]);
        }
    }
}

// =========================================================================
// 5a. Ultra-fast KV-Cached Flash-Decoding for Dh = 64 (T_q <= 4)
//     Zero local-memory spill, 128-byte coalesced bf16x2 loads, 4-way j-unroll,
//     8 warps stream across kv_len in lockstep then merge deterministically.
// =========================================================================
extern "C" __global__ void flash_decode_bf16_splitw_dh64(
    const unsigned short* __restrict__ Q,
    const unsigned short* __restrict__ K_cache,
    const unsigned short* __restrict__ V_cache,
    unsigned short* __restrict__ O,
    int B,
    int T_q,
    int H_q,
    int H_kv,
    int max_T,
    int pos_offset,
    int kv_len,
    float scale,
    int causal
) {
    extern __shared__ float smem_f32[];
    float* s_m   = smem_f32;       // [8]
    float* s_l   = smem_f32 + 8;   // [8]
    float* s_acc = smem_f32 + 16;  // [8 * 64]

    const int q_pos = blockIdx.x;
    const int bh = blockIdx.y;
    const int b = bh / H_q;
    const int hq = bh % H_q;
    const int hkv = hq / (H_q / H_kv);

    const int warp = threadIdx.x >> 5; // 0..7
    const int lane = threadIdx.x & 31; // 0..31 -> handles cols (2*lane, 2*lane+1)

    const size_t q_base = (((size_t)b * T_q + q_pos) * H_q + hq) * 64;
    const unsigned int q_pack = *(const unsigned int*)(Q + q_base + 2 * lane);
    const float q0 = __uint_as_float(q_pack << 16);
    const float q1 = __uint_as_float(q_pack & 0xFFFF0000u);

    const int kv_end = causal ? min(kv_len, pos_offset + q_pos + 1) : kv_len;
    const size_t kv_head_base = ((size_t)b * H_kv + hkv) * max_T * 64;

    float m_w = -1e30f;
    float l_w = 0.0f;
    float acc0 = 0.0f;
    float acc1 = 0.0f;

    int j = warp;
    // 4-way unrolled main loop: 4 in-flight 128-byte K/V cache lines per warp, 1 alpha expf per 4 keys
    for (; j + 24 < kv_end; j += 32) {
        const unsigned int pk0 = *(const unsigned int*)(K_cache + kv_head_base + (size_t)(j)      * 64 + 2 * lane);
        const unsigned int pk1 = *(const unsigned int*)(K_cache + kv_head_base + (size_t)(j + 8)  * 64 + 2 * lane);
        const unsigned int pk2 = *(const unsigned int*)(K_cache + kv_head_base + (size_t)(j + 16) * 64 + 2 * lane);
        const unsigned int pk3 = *(const unsigned int*)(K_cache + kv_head_base + (size_t)(j + 24) * 64 + 2 * lane);

        float d0 = q0 * __uint_as_float(pk0 << 16) + q1 * __uint_as_float(pk0 & 0xFFFF0000u);
        float d1 = q0 * __uint_as_float(pk1 << 16) + q1 * __uint_as_float(pk1 & 0xFFFF0000u);
        float d2 = q0 * __uint_as_float(pk2 << 16) + q1 * __uint_as_float(pk2 & 0xFFFF0000u);
        float d3 = q0 * __uint_as_float(pk3 << 16) + q1 * __uint_as_float(pk3 & 0xFFFF0000u);

        const unsigned int pv0 = *(const unsigned int*)(V_cache + kv_head_base + (size_t)(j)      * 64 + 2 * lane);
        const unsigned int pv1 = *(const unsigned int*)(V_cache + kv_head_base + (size_t)(j + 8)  * 64 + 2 * lane);
        const unsigned int pv2 = *(const unsigned int*)(V_cache + kv_head_base + (size_t)(j + 16) * 64 + 2 * lane);
        const unsigned int pv3 = *(const unsigned int*)(V_cache + kv_head_base + (size_t)(j + 24) * 64 + 2 * lane);

        float s0 = warp32_sum(d0) * scale;
        float s1 = warp32_sum(d1) * scale;
        float s2 = warp32_sum(d2) * scale;
        float s3 = warp32_sum(d3) * scale;

        float m_new = fmaxf(m_w, fmaxf(fmaxf(s0, s1), fmaxf(s2, s3)));
        float alpha = expf(m_w - m_new);
        float p0 = expf(s0 - m_new);
        float p1 = expf(s1 - m_new);
        float p2 = expf(s2 - m_new);
        float p3 = expf(s3 - m_new);

        l_w  = l_w * alpha + (p0 + p1 + p2 + p3);
        acc0 = acc0 * alpha
             + p0 * __uint_as_float(pv0 << 16)
             + p1 * __uint_as_float(pv1 << 16)
             + p2 * __uint_as_float(pv2 << 16)
             + p3 * __uint_as_float(pv3 << 16);
        acc1 = acc1 * alpha
             + p0 * __uint_as_float(pv0 & 0xFFFF0000u)
             + p1 * __uint_as_float(pv1 & 0xFFFF0000u)
             + p2 * __uint_as_float(pv2 & 0xFFFF0000u)
             + p3 * __uint_as_float(pv3 & 0xFFFF0000u);
        m_w = m_new;
    }
    for (; j < kv_end; j += 8) {
        const unsigned int pk = *(const unsigned int*)(K_cache + kv_head_base + (size_t)j * 64 + 2 * lane);
        const unsigned int pv = *(const unsigned int*)(V_cache + kv_head_base + (size_t)j * 64 + 2 * lane);
        float dot = q0 * __uint_as_float(pk << 16) + q1 * __uint_as_float(pk & 0xFFFF0000u);
        float s = warp32_sum(dot) * scale;
        float m_new = fmaxf(m_w, s);
        float alpha = expf(m_w - m_new);
        float p = expf(s - m_new);
        l_w  = l_w * alpha + p;
        acc0 = acc0 * alpha + p * __uint_as_float(pv << 16);
        acc1 = acc1 * alpha + p * __uint_as_float(pv & 0xFFFF0000u);
        m_w  = m_new;
    }

    if (lane == 0) {
        s_m[warp] = m_w;
        s_l[warp] = l_w;
    }
    s_acc[warp * 64 + 2 * lane]     = acc0;
    s_acc[warp * 64 + 2 * lane + 1] = acc1;
    __syncthreads();

    if (warp == 0) {
        float m_all = -1e30f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (s_l[w] > 0.0f) m_all = fmaxf(m_all, s_m[w]);
        }
        float l_all = 0.0f;
        float w_scale[8];
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            float ws = (s_l[w] > 0.0f) ? expf(s_m[w] - m_all) : 0.0f;
            w_scale[w] = ws;
            l_all += s_l[w] * ws;
        }
        float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
        float out0 = 0.0f, out1 = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            out0 += s_acc[w * 64 + 2 * lane]     * w_scale[w];
            out1 += s_acc[w * 64 + 2 * lane + 1] * w_scale[w];
        }
        *(unsigned int*)(O + q_base + 2 * lane) = pack_bf16x2_rn(out0 * inv_l, out1 * inv_l);
    }
}

// =========================================================================
// 5b. Generic KV-Cached Flash-Decoding (Split-Warp across kv_len) for Dh <= 128
// =========================================================================
extern "C" __global__ void flash_decode_bf16_splitw(
    const unsigned short* __restrict__ Q,
    const unsigned short* __restrict__ K_cache,
    const unsigned short* __restrict__ V_cache,
    unsigned short* __restrict__ O,
    int B,
    int T_q,
    int H_q,
    int H_kv,
    int max_T,
    int Dh,
    int pos_offset,
    int kv_len,
    float scale,
    int causal
) {
    extern __shared__ float smem_f32[];
    float* s_m   = smem_f32;           // [8]
    float* s_l   = smem_f32 + 8;       // [8]
    float* s_acc = smem_f32 + 16;      // [8 * Dh]

    const int q_pos = blockIdx.x;
    const int bh = blockIdx.y;
    const int b = bh / H_q;
    const int hq = bh % H_q;
    const int hkv = hq / (H_q / H_kv);

    const int warp = threadIdx.x >> 5; // 0..7
    const int lane = threadIdx.x & 31; // 0..31

    const size_t q_base = (((size_t)b * T_q + q_pos) * H_q + hq) * Dh;
    float q_reg[4];
    float acc[4];
    #pragma unroll
    for (int e = 0; e < 4; ++e) {
        int d = e * 32 + lane;
        q_reg[e] = (d < Dh) ? bf16_to_f32_rn(Q[q_base + d]) : 0.0f;
        acc[e] = 0.0f;
    }

    int kv_end = causal ? min(kv_len, pos_offset + q_pos + 1) : kv_len;
    const size_t kv_head_base = ((size_t)b * H_kv + hkv) * max_T * Dh;

    float m_w = -1e30f;
    float l_w = 0.0f;
    for (int j = warp; j < kv_end; j += 8) {
        const unsigned short* k_ptr = K_cache + kv_head_base + (size_t)j * Dh;
        const unsigned short* v_ptr = V_cache + kv_head_base + (size_t)j * Dh;
        float dot_part = 0.0f;
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            int d = e * 32 + lane;
            if (d < Dh) dot_part += q_reg[e] * bf16_to_f32_rn(k_ptr[d]);
        }
        float s = warp32_sum(dot_part) * scale;
        float m_new = fmaxf(m_w, s);
        float alpha = expf(m_w - m_new);
        float p = expf(s - m_new);
        l_w = l_w * alpha + p;
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            int d = e * 32 + lane;
            if (d < Dh) acc[e] = acc[e] * alpha + p * bf16_to_f32_rn(v_ptr[d]);
        }
        m_w = m_new;
    }

    if (lane == 0) {
        s_m[warp] = m_w;
        s_l[warp] = l_w;
    }
    #pragma unroll
    for (int e = 0; e < 4; ++e) {
        int d = e * 32 + lane;
        if (d < Dh) s_acc[warp * Dh + d] = acc[e];
    }
    __syncthreads();

    if (warp == 0) {
        float m_all = -1e30f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (s_l[w] > 0.0f) m_all = fmaxf(m_all, s_m[w]);
        }
        float l_all = 0.0f;
        float w_scale[8];
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            float ws = (s_l[w] > 0.0f) ? expf(s_m[w] - m_all) : 0.0f;
            w_scale[w] = ws;
            l_all += s_l[w] * ws;
        }
        float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            int d = e * 32 + lane;
            if (d < Dh) {
                float out_v = 0.0f;
                #pragma unroll
                for (int w = 0; w < 8; ++w) {
                    out_v += s_acc[w * Dh + d] * w_scale[w];
                }
                O[q_base + d] = f32_to_bf16_rn(out_v * inv_l);
            }
        }
    }
}

// =========================================================================
// 6. SM 8.6 Tensor-Core KV-Cached Chunked Prefill (Dh = 64, T_q > 4)
//    Q: [B, T_q, H_q, 64], K_cache/V_cache: [B, H_kv, max_T, 64], O: [B, T_q, H_q, 64]
// =========================================================================
extern "C" __global__ void flash_decode_bf16_prefill_dh64(
    const unsigned short* __restrict__ Q,
    const unsigned short* __restrict__ K_cache,
    const unsigned short* __restrict__ V_cache,
    unsigned short* __restrict__ O,
    int B,
    int T_q,
    int H_q,
    int H_kv,
    int max_T,
    int pos_offset,
    int kv_len,
    float scale,
    int causal
) {
    extern __shared__ unsigned short smem[];
    unsigned short* sK = smem;
    unsigned short* sV = smem + 64 * FA_LD;

    const int q_tile = blockIdx.x;
    const int bh = blockIdx.y;
    const int b = bh / H_q;
    const int hq = bh % H_q;
    const int hkv = hq / (H_q / H_kv);

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int groupID = lane >> 2;
    const int t = lane & 3;

    const int q_warp_base = q_tile * 64 + warp * 16;
    const int q_row0 = q_warp_base + groupID;
    const int q_row1 = q_warp_base + groupID + 8;

    unsigned int q_frag[4][4];
    const size_t q_base0 = (q_row0 < T_q) ? ((((size_t)b * T_q + q_row0) * H_q + hq) * 64) : 0;
    const size_t q_base1 = (q_row1 < T_q) ? ((((size_t)b * T_q + q_row1) * H_q + hq) * 64) : 0;
    #pragma unroll
    for (int kt = 0; kt < 4; ++kt) {
        int d0 = kt * 16 + 2 * t;
        int d1 = d0 + 8;
        if (q_row0 < T_q) {
            q_frag[kt][0] = *(const unsigned int*)(Q + q_base0 + d0);
            q_frag[kt][2] = *(const unsigned int*)(Q + q_base0 + d1);
        } else {
            q_frag[kt][0] = 0u; q_frag[kt][2] = 0u;
        }
        if (q_row1 < T_q) {
            q_frag[kt][1] = *(const unsigned int*)(Q + q_base1 + d0);
            q_frag[kt][3] = *(const unsigned int*)(Q + q_base1 + d1);
        } else {
            q_frag[kt][1] = 0u; q_frag[kt][3] = 0u;
        }
    }

    float O_acc[8][4];
    #pragma unroll
    for (int dt = 0; dt < 8; ++dt) {
        O_acc[dt][0] = 0.0f; O_acc[dt][1] = 0.0f;
        O_acc[dt][2] = 0.0f; O_acc[dt][3] = 0.0f;
    }
    float m0 = -1e30f, m1 = -1e30f;
    float l0 = 0.0f, l1 = 0.0f;
    const float NEG_INF = __int_as_float(0xff800000);

    const size_t kv_head_base = ((size_t)b * H_kv + hkv) * max_T * 64;
    int q_max = min(T_q - 1, q_tile * 64 + 63);
    int max_j = causal ? min(kv_len, pos_offset + q_max + 1) : kv_len;

    const int ld_r = lane & 7;
    const int ld_c = ((lane >> 3) & 1) * 8;
    const int ld_tr = lane & 15;

    for (int j_start = 0; j_start < max_j; j_start += 64) {
        #pragma unroll
        for (int idx = tid; idx < 512; idx += 128) {
            int r = idx >> 3;
            int c8 = (idx & 7) * 8;
            int j = j_start + r;
            if (j < kv_len) {
                size_t kv_off = kv_head_base + (size_t)j * 64 + c8;
                *(uint4*)(sK + r * FA_LD + c8) = *(const uint4*)(K_cache + kv_off);
                *(uint4*)(sV + r * FA_LD + c8) = *(const uint4*)(V_cache + kv_off);
            } else {
                uint4 z = make_uint4(0u, 0u, 0u, 0u);
                *(uint4*)(sK + r * FA_LD + c8) = z;
                *(uint4*)(sV + r * FA_LD + c8) = z;
            }
        }
        __syncthreads();

        float S[8][4];
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            S[nt][0] = 0.0f; S[nt][1] = 0.0f; S[nt][2] = 0.0f; S[nt][3] = 0.0f;
        }
        #pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                unsigned int b0, b1;
                ldmatrix_x2(b0, b1, smem_u32addr(sK + (nt * 8 + ld_r) * FA_LD + kt * 16 + ld_c));
                mma_m16n8k16_bf16(
                    S[nt][0], S[nt][1], S[nt][2], S[nt][3],
                    q_frag[kt][0], q_frag[kt][1], q_frag[kt][2], q_frag[kt][3],
                    b0, b1
                );
            }
        }

        float row_max0 = NEG_INF, row_max1 = NEG_INF;
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            int j0 = j_start + nt * 8 + 2 * t;
            int j1 = j0 + 1;
            bool v00 = (j0 < kv_len) && (!causal || j0 <= pos_offset + q_row0);
            bool v01 = (j1 < kv_len) && (!causal || j1 <= pos_offset + q_row0);
            bool v10 = (j0 < kv_len) && (!causal || j0 <= pos_offset + q_row1);
            bool v11 = (j1 < kv_len) && (!causal || j1 <= pos_offset + q_row1);
            S[nt][0] = v00 ? (S[nt][0] * scale) : NEG_INF;
            S[nt][1] = v01 ? (S[nt][1] * scale) : NEG_INF;
            S[nt][2] = v10 ? (S[nt][2] * scale) : NEG_INF;
            S[nt][3] = v11 ? (S[nt][3] * scale) : NEG_INF;
            row_max0 = fmaxf(row_max0, fmaxf(S[nt][0], S[nt][1]));
            row_max1 = fmaxf(row_max1, fmaxf(S[nt][2], S[nt][3]));
        }
        row_max0 = fmaxf(row_max0, __shfl_xor_sync(0xffffffffu, row_max0, 1));
        row_max0 = fmaxf(row_max0, __shfl_xor_sync(0xffffffffu, row_max0, 2));
        row_max1 = fmaxf(row_max1, __shfl_xor_sync(0xffffffffu, row_max1, 1));
        row_max1 = fmaxf(row_max1, __shfl_xor_sync(0xffffffffu, row_max1, 2));

        float m_new0 = fmaxf(m0, row_max0);
        float m_new1 = fmaxf(m1, row_max1);
        float alpha0 = expf(m0 - m_new0);
        float alpha1 = expf(m1 - m_new1);
        l0 *= alpha0;
        l1 *= alpha1;
        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            O_acc[dt][0] *= alpha0; O_acc[dt][1] *= alpha0;
            O_acc[dt][2] *= alpha1; O_acc[dt][3] *= alpha1;
        }
        float psum0 = 0.0f, psum1 = 0.0f;
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            float p00 = expf(S[nt][0] - m_new0);
            float p01 = expf(S[nt][1] - m_new0);
            float p10 = expf(S[nt][2] - m_new1);
            float p11 = expf(S[nt][3] - m_new1);
            S[nt][0] = p00; S[nt][1] = p01; S[nt][2] = p10; S[nt][3] = p11;
            psum0 += p00 + p01;
            psum1 += p10 + p11;
        }
        psum0 += __shfl_xor_sync(0xffffffffu, psum0, 1);
        psum0 += __shfl_xor_sync(0xffffffffu, psum0, 2);
        psum1 += __shfl_xor_sync(0xffffffffu, psum1, 1);
        psum1 += __shfl_xor_sync(0xffffffffu, psum1, 2);
        l0 += psum0;
        l1 += psum1;
        m0 = m_new0;
        m1 = m_new1;

        #pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            unsigned int a0 = pack_bf16x2_rn(S[2 * kt][0],     S[2 * kt][1]);
            unsigned int a1 = pack_bf16x2_rn(S[2 * kt][2],     S[2 * kt][3]);
            unsigned int a2 = pack_bf16x2_rn(S[2 * kt + 1][0], S[2 * kt + 1][1]);
            unsigned int a3 = pack_bf16x2_rn(S[2 * kt + 1][2], S[2 * kt + 1][3]);
            #pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                unsigned int b0, b1;
                ldmatrix_x2_trans(b0, b1, smem_u32addr(sV + (kt * 16 + ld_tr) * FA_LD + dt * 8));
                mma_m16n8k16_bf16(
                    O_acc[dt][0], O_acc[dt][1], O_acc[dt][2], O_acc[dt][3],
                    a0, a1, a2, a3, b0, b1
                );
            }
        }
        __syncthreads();
    }

    float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    if (q_row0 < T_q) {
        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            *(unsigned int*)(O + q_base0 + dt * 8 + 2 * t) =
                pack_bf16x2_rn(O_acc[dt][0] * inv_l0, O_acc[dt][1] * inv_l0);
        }
    }
    if (q_row1 < T_q) {
        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            *(unsigned int*)(O + q_base1 + dt * 8 + 2 * t) =
                pack_bf16x2_rn(O_acc[dt][2] * inv_l1, O_acc[dt][3] * inv_l1);
        }
    }
}

// =========================================================================
// 7. Generic Fallback BF16 FlashAttention-2 (any Dh <= 128, Dh != 64)
//    Deterministic subwarp-8, zero atomics, zero O(T^2) VRAM
// =========================================================================
extern "C" __global__ void flash_attn_bf16_fwd_generic(
    const unsigned short* __restrict__ Q,
    const unsigned short* __restrict__ K,
    const unsigned short* __restrict__ V,
    unsigned short* __restrict__ O,
    float* __restrict__ LSE,
    float* __restrict__ prefix_attn_mass,
    int B,
    int T,
    int H_q,
    int H_kv,
    int Dh,
    float scale,
    int causal,
    int pos_offset,
    int prefix_len
) {
    extern __shared__ unsigned short smem[];
    unsigned short* sK = smem;
    unsigned short* sV = smem + FA_TILE_GEN * Dh;

    int q_tile = blockIdx.x;
    int bh = blockIdx.y;
    int b = bh / H_q;
    int hq = bh % H_q;
    int hkv = hq / (H_q / H_kv);

    int row = threadIdx.x >> 3;
    int lane = threadIdx.x & 7;
    int q_idx = q_tile * FA_TILE_GEN + row;
    bool q_valid = (q_idx < T);
    int n_elems = (Dh + FA_SUBWARP - 1) / FA_SUBWARP;

    float q_reg[FA_MAX_ELEMS];
    float acc[FA_MAX_ELEMS];
    size_t q_base = q_valid ? ((((size_t)b * T + q_idx) * H_q + hq) * Dh) : 0;
    for (int e = 0; e < n_elems; ++e) {
        int d = e * FA_SUBWARP + lane;
        acc[e] = 0.0f;
        q_reg[e] = (q_valid && d < Dh) ? bf16_to_f32_rn(Q[q_base + d]) : 0.0f;
    }

    float m_i = -1e30f;
    float l_i = 0.0f;
    float prefix_num = 0.0f;

    int q_max = min(T - 1, q_tile * FA_TILE_GEN + FA_TILE_GEN - 1);
    int max_j = causal ? (int)min((long long)T, (long long)q_max + (long long)pos_offset + 1LL) : T;

    for (int j_start = 0; j_start < max_j; j_start += FA_TILE_GEN) {
        int j_load = j_start + row;
        if (j_load < T) {
            size_t kv_base = (((size_t)b * T + j_load) * H_kv + hkv) * Dh;
            for (int e = 0; e < n_elems; ++e) {
                int d = e * FA_SUBWARP + lane;
                if (d < Dh) {
                    sK[row * Dh + d] = K[kv_base + d];
                    sV[row * Dh + d] = V[kv_base + d];
                }
            }
        } else {
            for (int e = 0; e < n_elems; ++e) {
                int d = e * FA_SUBWARP + lane;
                if (d < Dh) {
                    sK[row * Dh + d] = 0u;
                    sV[row * Dh + d] = 0u;
                }
            }
        }
        __syncthreads();

        int tile_end = min(FA_TILE_GEN, T - j_start);
        for (int jj = 0; jj < tile_end; ++jj) {
            int j_abs = j_start + jj;
            const unsigned short* k_ptr = sK + jj * Dh;
            float dot_part = 0.0f;
            for (int e = 0; e < n_elems; ++e) {
                int d = e * FA_SUBWARP + lane;
                if (d < Dh) dot_part += q_reg[e] * bf16_to_f32_rn(k_ptr[d]);
            }
            float dot = subwarp8_sum(dot_part);
            if (q_valid && (!causal || j_abs <= q_idx + pos_offset)) {
                float s = dot * scale;
                float m_new = fmaxf(m_i, s);
                float alpha = expf(m_i - m_new);
                float p = expf(s - m_new);
                l_i = l_i * alpha + p;
                prefix_num = prefix_num * alpha + ((j_abs < prefix_len) ? p : 0.0f);
                const unsigned short* v_ptr = sV + jj * Dh;
                for (int e = 0; e < n_elems; ++e) {
                    int d = e * FA_SUBWARP + lane;
                    if (d < Dh) acc[e] = acc[e] * alpha + p * bf16_to_f32_rn(v_ptr[d]);
                }
                m_i = m_new;
            }
        }
        __syncthreads();
    }

    if (q_valid) {
        float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        for (int e = 0; e < n_elems; ++e) {
            int d = e * FA_SUBWARP + lane;
            if (d < Dh) O[q_base + d] = f32_to_bf16_rn(acc[e] * inv_l);
        }
        if (lane == 0) {
            size_t lse_off = ((size_t)b * H_q + hq) * T + q_idx;
            LSE[lse_off] = (l_i > 0.0f) ? (m_i + logf(l_i)) : 0.0f;
            if (prefix_attn_mass != nullptr) {
                prefix_attn_mass[lse_off] = prefix_num * inv_l;
            }
        }
    }
}

extern "C" __global__ void flash_attn_bf16_bwd_dq_generic(
    const unsigned short* __restrict__ Q,
    const unsigned short* __restrict__ K,
    const unsigned short* __restrict__ V,
    const unsigned short* __restrict__ dO,
    const float* __restrict__ LSE,
    const float* __restrict__ D_vec,
    unsigned short* __restrict__ dQ,
    int B,
    int T,
    int H_q,
    int H_kv,
    int Dh,
    float scale,
    int causal,
    int pos_offset
) {
    extern __shared__ unsigned short smem[];
    unsigned short* sK = smem;
    unsigned short* sV = smem + FA_TILE_GEN * Dh;

    int q_tile = blockIdx.x;
    int bh = blockIdx.y;
    int b = bh / H_q;
    int hq = bh % H_q;
    int hkv = hq / (H_q / H_kv);

    int row = threadIdx.x >> 3;
    int lane = threadIdx.x & 7;
    int q_idx = q_tile * FA_TILE_GEN + row;
    bool q_valid = (q_idx < T);
    int n_elems = (Dh + FA_SUBWARP - 1) / FA_SUBWARP;

    float q_reg[FA_MAX_ELEMS];
    float do_reg[FA_MAX_ELEMS];
    float dq_acc[FA_MAX_ELEMS];
    float lse_i = 0.0f, d_i = 0.0f;
    size_t q_base = q_valid ? ((((size_t)b * T + q_idx) * H_q + hq) * Dh) : 0;
    if (q_valid) {
        size_t off = ((size_t)b * H_q + hq) * T + q_idx;
        lse_i = LSE[off];
        d_i = D_vec[off];
    }
    for (int e = 0; e < n_elems; ++e) {
        int d = e * FA_SUBWARP + lane;
        q_reg[e]  = (q_valid && d < Dh) ? bf16_to_f32_rn(Q[q_base + d])  : 0.0f;
        do_reg[e] = (q_valid && d < Dh) ? bf16_to_f32_rn(dO[q_base + d]) : 0.0f;
        dq_acc[e] = 0.0f;
    }

    int q_max = min(T - 1, q_tile * FA_TILE_GEN + FA_TILE_GEN - 1);
    int max_j = causal ? (int)min((long long)T, (long long)q_max + (long long)pos_offset + 1LL) : T;

    for (int j_start = 0; j_start < max_j; j_start += FA_TILE_GEN) {
        int j_load = j_start + row;
        if (j_load < T) {
            size_t kv_base = (((size_t)b * T + j_load) * H_kv + hkv) * Dh;
            for (int e = 0; e < n_elems; ++e) {
                int d = e * FA_SUBWARP + lane;
                if (d < Dh) {
                    sK[row * Dh + d] = K[kv_base + d];
                    sV[row * Dh + d] = V[kv_base + d];
                }
            }
        } else {
            for (int e = 0; e < n_elems; ++e) {
                int d = e * FA_SUBWARP + lane;
                if (d < Dh) {
                    sK[row * Dh + d] = 0u;
                    sV[row * Dh + d] = 0u;
                }
            }
        }
        __syncthreads();

        int tile_end = min(FA_TILE_GEN, T - j_start);
        for (int jj = 0; jj < tile_end; ++jj) {
            int j_abs = j_start + jj;
            const unsigned short* k_ptr = sK + jj * Dh;
            const unsigned short* v_ptr = sV + jj * Dh;
            float qk_part = 0.0f, dp_part = 0.0f;
            for (int e = 0; e < n_elems; ++e) {
                int d = e * FA_SUBWARP + lane;
                if (d < Dh) {
                    qk_part += q_reg[e] * bf16_to_f32_rn(k_ptr[d]);
                    dp_part += do_reg[e] * bf16_to_f32_rn(v_ptr[d]);
                }
            }
            float qk = subwarp8_sum(qk_part);
            float dp = subwarp8_sum(dp_part);
            if (q_valid && (!causal || j_abs <= q_idx + pos_offset)) {
                float p = expf(qk * scale - lse_i);
                float ds = p * (dp - d_i) * scale;
                for (int e = 0; e < n_elems; ++e) {
                    int d = e * FA_SUBWARP + lane;
                    if (d < Dh) dq_acc[e] += ds * bf16_to_f32_rn(k_ptr[d]);
                }
            }
        }
        __syncthreads();
    }

    if (q_valid) {
        for (int e = 0; e < n_elems; ++e) {
            int d = e * FA_SUBWARP + lane;
            if (d < Dh) dQ[q_base + d] = f32_to_bf16_rn(dq_acc[e]);
        }
    }
}

extern "C" __global__ void flash_attn_bf16_bwd_dkv_generic(
    const unsigned short* __restrict__ Q,
    const unsigned short* __restrict__ K,
    const unsigned short* __restrict__ V,
    const unsigned short* __restrict__ dO,
    const float* __restrict__ LSE,
    const float* __restrict__ D_vec,
    unsigned short* __restrict__ dK,
    unsigned short* __restrict__ dV,
    int B,
    int T,
    int H_q,
    int H_kv,
    int Dh,
    float scale,
    int causal,
    int pos_offset
) {
    extern __shared__ float smem_f32[];
    float* sLSE = smem_f32;
    float* sD   = smem_f32 + FA_TILE_GEN;
    unsigned short* sQ  = (unsigned short*)(smem_f32 + 2 * FA_TILE_GEN);
    unsigned short* sdO = sQ + FA_TILE_GEN * Dh;

    int kv_tile = blockIdx.x;
    int bhkv = blockIdx.y;
    int b = bhkv / H_kv;
    int hkv = bhkv % H_kv;
    int group = H_q / H_kv;

    int row = threadIdx.x >> 3;
    int lane = threadIdx.x & 7;
    int j_idx = kv_tile * FA_TILE_GEN + row;
    bool j_valid = (j_idx < T);
    int n_elems = (Dh + FA_SUBWARP - 1) / FA_SUBWARP;

    float k_reg[FA_MAX_ELEMS];
    float v_reg[FA_MAX_ELEMS];
    float dk_acc[FA_MAX_ELEMS];
    float dv_acc[FA_MAX_ELEMS];
    size_t kv_base = j_valid ? ((((size_t)b * T + j_idx) * H_kv + hkv) * Dh) : 0;
    for (int e = 0; e < n_elems; ++e) {
        int d = e * FA_SUBWARP + lane;
        k_reg[e] = (j_valid && d < Dh) ? bf16_to_f32_rn(K[kv_base + d]) : 0.0f;
        v_reg[e] = (j_valid && d < Dh) ? bf16_to_f32_rn(V[kv_base + d]) : 0.0f;
        dk_acc[e] = 0.0f;
        dv_acc[e] = 0.0f;
    }

    int i_min = causal ? max(0, kv_tile * FA_TILE_GEN - pos_offset) : 0;
    for (int g = 0; g < group; ++g) {
        int hq = hkv * group + g;
        for (int i_start = i_min; i_start < T; i_start += FA_TILE_GEN) {
            int i_load = i_start + row;
            if (i_load < T) {
                size_t q_base = (((size_t)b * T + i_load) * H_q + hq) * Dh;
                if (lane == 0) {
                    size_t off = ((size_t)b * H_q + hq) * T + i_load;
                    sLSE[row] = LSE[off];
                    sD[row] = D_vec[off];
                }
                for (int e = 0; e < n_elems; ++e) {
                    int d = e * FA_SUBWARP + lane;
                    if (d < Dh) {
                        sQ[row * Dh + d]  = Q[q_base + d];
                        sdO[row * Dh + d] = dO[q_base + d];
                    }
                }
            } else {
                if (lane == 0) { sLSE[row] = 0.0f; sD[row] = 0.0f; }
                for (int e = 0; e < n_elems; ++e) {
                    int d = e * FA_SUBWARP + lane;
                    if (d < Dh) {
                        sQ[row * Dh + d]  = 0u;
                        sdO[row * Dh + d] = 0u;
                    }
                }
            }
            __syncthreads();

            int tile_end = min(FA_TILE_GEN, T - i_start);
            for (int ii = 0; ii < tile_end; ++ii) {
                int i_abs = i_start + ii;
                const unsigned short* q_ptr  = sQ + ii * Dh;
                const unsigned short* do_ptr = sdO + ii * Dh;
                float qk_part = 0.0f, dp_part = 0.0f;
                for (int e = 0; e < n_elems; ++e) {
                    int d = e * FA_SUBWARP + lane;
                    if (d < Dh) {
                        qk_part += bf16_to_f32_rn(q_ptr[d]) * k_reg[e];
                        dp_part += bf16_to_f32_rn(do_ptr[d]) * v_reg[e];
                    }
                }
                float qk = subwarp8_sum(qk_part);
                float dp = subwarp8_sum(dp_part);
                if (j_valid && (!causal || j_idx <= i_abs + pos_offset)) {
                    float p = expf(qk * scale - sLSE[ii]);
                    float ds = p * (dp - sD[ii]) * scale;
                    for (int e = 0; e < n_elems; ++e) {
                        int d = e * FA_SUBWARP + lane;
                        if (d < Dh) {
                            dv_acc[e] += p * bf16_to_f32_rn(do_ptr[d]);
                            dk_acc[e] += ds * bf16_to_f32_rn(q_ptr[d]);
                        }
                    }
                }
            }
            __syncthreads();
        }
    }

    if (j_valid) {
        for (int e = 0; e < n_elems; ++e) {
            int d = e * FA_SUBWARP + lane;
            if (d < Dh) {
                dK[kv_base + d] = f32_to_bf16_rn(dk_acc[e]);
                dV[kv_base + d] = f32_to_bf16_rn(dv_acc[e]);
            }
        }
    }
}
