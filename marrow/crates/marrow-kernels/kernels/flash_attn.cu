
#define MAX_ELEMS_PER_LANE 16
#define TILE_N 32
#define SUBWARP 8

__device__ __forceinline__ float subwarp8_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}

extern "C" __global__ void flash_attn_fwd_f32(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    float* __restrict__ O,
    float* __restrict__ LSE,
    float* __restrict__ prefix_attn_mass,
    int B,
    int T,
    int H_q,
    int H_kv,
    int Dh,
    float scale,
    int causal,
    int prefix_len
) {
    extern __shared__ float smem[];
    float* sK = smem;
    float* sV = smem + TILE_N * Dh;

    int q_tile = blockIdx.x;
    int bh = blockIdx.y;
    int b = bh / H_q;
    int hq = bh % H_q;
    int group = H_q / H_kv;
    int hkv = hq / group;

    int row = threadIdx.x >> 3;  // 0..31
    int lane = threadIdx.x & 7;  // 0..7
    int q_idx = q_tile * TILE_N + row;
    bool q_valid = (q_idx < T);
    int n_elems = (Dh + SUBWARP - 1) / SUBWARP;

    float q_reg[MAX_ELEMS_PER_LANE];
    float acc[MAX_ELEMS_PER_LANE];
    size_t q_base = q_valid ? ((((size_t)b * T + q_idx) * H_q + hq) * Dh) : 0;
    for (int e = 0; e < n_elems; ++e) {
        int d = e * SUBWARP + lane;
        acc[e] = 0.0f;
        q_reg[e] = (q_valid && d < Dh) ? Q[q_base + d] : 0.0f;
    }

    float m_i = -1e38f;
    float l_i = 0.0f;
    float prefix_num = 0.0f;

    int max_j = causal ? min(T, (q_tile + 1) * TILE_N) : T;
    for (int j_start = 0; j_start < max_j; j_start += TILE_N) {
        int j_load = j_start + row;
        if (j_load < T) {
            size_t kv_base = (((size_t)b * T + j_load) * H_kv + hkv) * Dh;
            for (int e = 0; e < n_elems; ++e) {
                int d = e * SUBWARP + lane;
                if (d < Dh) {
                    sK[row * Dh + d] = K[kv_base + d];
                    sV[row * Dh + d] = V[kv_base + d];
                }
            }
        } else {
            for (int e = 0; e < n_elems; ++e) {
                int d = e * SUBWARP + lane;
                if (d < Dh) {
                    sK[row * Dh + d] = 0.0f;
                    sV[row * Dh + d] = 0.0f;
                }
            }
        }
        __syncthreads();

        int tile_end = min(TILE_N, T - j_start);
        for (int jj = 0; jj < tile_end; ++jj) {
            int j_abs = j_start + jj;
            float dot_part = 0.0f;
            const float* k_ptr = sK + jj * Dh;
            for (int e = 0; e < n_elems; ++e) {
                int d = e * SUBWARP + lane;
                if (d < Dh) dot_part += q_reg[e] * k_ptr[d];
            }
            float dot = subwarp8_sum(dot_part);
            if (q_valid && (!causal || j_abs <= q_idx)) {
                float s = dot * scale;
                float m_new = fmaxf(m_i, s);
                float alpha = expf(m_i - m_new);
                float p = expf(s - m_new);
                l_i = l_i * alpha + p;
                prefix_num = prefix_num * alpha + ((j_abs < prefix_len) ? p : 0.0f);
                const float* v_ptr = sV + jj * Dh;
                for (int e = 0; e < n_elems; ++e) {
                    int d = e * SUBWARP + lane;
                    if (d < Dh) acc[e] = acc[e] * alpha + p * v_ptr[d];
                }
                m_i = m_new;
            }
        }
        __syncthreads();
    }

    if (q_valid) {
        float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        for (int e = 0; e < n_elems; ++e) {
            int d = e * SUBWARP + lane;
            if (d < Dh) O[q_base + d] = acc[e] * inv_l;
        }
        if (lane == 0) {
            size_t lse_off = ((size_t)b * H_q + hq) * T + q_idx;
            LSE[lse_off] = m_i + logf(l_i);
            if (prefix_attn_mass != nullptr) {
                prefix_attn_mass[lse_off] = prefix_num * inv_l;
            }
        }
    }
}

extern "C" __global__ void flash_attn_bwd_preprocess_f32(
    const float* __restrict__ O,
    const float* __restrict__ dO,
    float* __restrict__ D_out,
    int B,
    int T,
    int H_q,
    int Dh
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)B * H_q * T;
    if (idx >= total) return;
    int i = (int)(idx % T);
    size_t rem = idx / T;
    int hq = (int)(rem % H_q);
    int b = (int)(rem / H_q);

    size_t base = (((size_t)b * T + i) * H_q + hq) * Dh;
    float acc = 0.0f;
    for (int d = 0; d < Dh; ++d) {
        acc += dO[base + d] * O[base + d];
    }
    D_out[idx] = acc;
}

extern "C" __global__ void flash_attn_bwd_dq_f32(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    const float* __restrict__ dO,
    const float* __restrict__ LSE,
    const float* __restrict__ D_vec,
    float* __restrict__ dQ,
    int B,
    int T,
    int H_q,
    int H_kv,
    int Dh,
    float scale,
    int causal
) {
    extern __shared__ float smem[];
    float* sK = smem;
    float* sV = smem + TILE_N * Dh;

    int q_tile = blockIdx.x;
    int bh = blockIdx.y;
    int b = bh / H_q;
    int hq = bh % H_q;
    int group = H_q / H_kv;
    int hkv = hq / group;

    int row = threadIdx.x >> 3;
    int lane = threadIdx.x & 7;
    int q_idx = q_tile * TILE_N + row;
    bool q_valid = (q_idx < T);
    int n_elems = (Dh + SUBWARP - 1) / SUBWARP;

    float q_reg[MAX_ELEMS_PER_LANE];
    float do_reg[MAX_ELEMS_PER_LANE];
    float dq_acc[MAX_ELEMS_PER_LANE];
    float lse_i = 0.0f;
    float d_i = 0.0f;
    size_t q_base = q_valid ? ((((size_t)b * T + q_idx) * H_q + hq) * Dh) : 0;
    if (q_valid) {
        size_t lse_off = ((size_t)b * H_q + hq) * T + q_idx;
        lse_i = LSE[lse_off];
        d_i = D_vec[lse_off];
    }
    for (int e = 0; e < n_elems; ++e) {
        int d = e * SUBWARP + lane;
        q_reg[e] = (q_valid && d < Dh) ? Q[q_base + d] : 0.0f;
        do_reg[e] = (q_valid && d < Dh) ? dO[q_base + d] : 0.0f;
        dq_acc[e] = 0.0f;
    }

    int max_j = causal ? min(T, (q_tile + 1) * TILE_N) : T;
    for (int j_start = 0; j_start < max_j; j_start += TILE_N) {
        int j_load = j_start + row;
        if (j_load < T) {
            size_t kv_base = (((size_t)b * T + j_load) * H_kv + hkv) * Dh;
            for (int e = 0; e < n_elems; ++e) {
                int d = e * SUBWARP + lane;
                if (d < Dh) {
                    sK[row * Dh + d] = K[kv_base + d];
                    sV[row * Dh + d] = V[kv_base + d];
                }
            }
        } else {
            for (int e = 0; e < n_elems; ++e) {
                int d = e * SUBWARP + lane;
                if (d < Dh) {
                    sK[row * Dh + d] = 0.0f;
                    sV[row * Dh + d] = 0.0f;
                }
            }
        }
        __syncthreads();

        int tile_end = min(TILE_N, T - j_start);
        for (int jj = 0; jj < tile_end; ++jj) {
            int j_abs = j_start + jj;
            const float* k_ptr = sK + jj * Dh;
            const float* v_ptr = sV + jj * Dh;
            float qk_part = 0.0f;
            float dp_part = 0.0f;
            for (int e = 0; e < n_elems; ++e) {
                int d = e * SUBWARP + lane;
                if (d < Dh) {
                    qk_part += q_reg[e] * k_ptr[d];
                    dp_part += do_reg[e] * v_ptr[d];
                }
            }
            float qk = subwarp8_sum(qk_part);
            float dp = subwarp8_sum(dp_part);
            if (q_valid && (!causal || j_abs <= q_idx)) {
                float p = expf(qk * scale - lse_i);
                float ds = p * (dp - d_i) * scale;
                for (int e = 0; e < n_elems; ++e) {
                    int d = e * SUBWARP + lane;
                    if (d < Dh) dq_acc[e] += ds * k_ptr[d];
                }
            }
        }
        __syncthreads();
    }

    if (q_valid) {
        for (int e = 0; e < n_elems; ++e) {
            int d = e * SUBWARP + lane;
            if (d < Dh) dQ[q_base + d] = dq_acc[e];
        }
    }
}

extern "C" __global__ void flash_attn_bwd_dkv_f32(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    const float* __restrict__ dO,
    const float* __restrict__ LSE,
    const float* __restrict__ D_vec,
    float* __restrict__ dK,
    float* __restrict__ dV,
    int B,
    int T,
    int H_q,
    int H_kv,
    int Dh,
    float scale,
    int causal
) {
    extern __shared__ float smem[];
    float* sQ   = smem;
    float* sdO  = smem + TILE_N * Dh;
    float* sLSE = smem + 2 * TILE_N * Dh;
    float* sD   = smem + 2 * TILE_N * Dh + TILE_N;

    int kv_tile = blockIdx.x;
    int bhkv = blockIdx.y;
    int b = bhkv / H_kv;
    int hkv = bhkv % H_kv;
    int group = H_q / H_kv;

    int row = threadIdx.x >> 3;
    int lane = threadIdx.x & 7;
    int j_idx = kv_tile * TILE_N + row;
    bool j_valid = (j_idx < T);
    int n_elems = (Dh + SUBWARP - 1) / SUBWARP;

    float k_reg[MAX_ELEMS_PER_LANE];
    float v_reg[MAX_ELEMS_PER_LANE];
    float dk_acc[MAX_ELEMS_PER_LANE];
    float dv_acc[MAX_ELEMS_PER_LANE];
    size_t kv_base = j_valid ? ((((size_t)b * T + j_idx) * H_kv + hkv) * Dh) : 0;
    for (int e = 0; e < n_elems; ++e) {
        int d = e * SUBWARP + lane;
        k_reg[e] = (j_valid && d < Dh) ? K[kv_base + d] : 0.0f;
        v_reg[e] = (j_valid && d < Dh) ? V[kv_base + d] : 0.0f;
        dk_acc[e] = 0.0f;
        dv_acc[e] = 0.0f;
    }

    int i_tile_start = causal ? (kv_tile * TILE_N) : 0;
    for (int g = 0; g < group; ++g) {
        int hq = hkv * group + g;
        for (int i_start = i_tile_start; i_start < T; i_start += TILE_N) {
            int i_load = i_start + row;
            if (i_load < T) {
                size_t q_base = (((size_t)b * T + i_load) * H_q + hq) * Dh;
                if (lane == 0) {
                    size_t lse_off = ((size_t)b * H_q + hq) * T + i_load;
                    sLSE[row] = LSE[lse_off];
                    sD[row] = D_vec[lse_off];
                }
                for (int e = 0; e < n_elems; ++e) {
                    int d = e * SUBWARP + lane;
                    if (d < Dh) {
                        sQ[row * Dh + d] = Q[q_base + d];
                        sdO[row * Dh + d] = dO[q_base + d];
                    }
                }
            } else {
                if (lane == 0) {
                    sLSE[row] = 0.0f;
                    sD[row] = 0.0f;
                }
                for (int e = 0; e < n_elems; ++e) {
                    int d = e * SUBWARP + lane;
                    if (d < Dh) {
                        sQ[row * Dh + d] = 0.0f;
                        sdO[row * Dh + d] = 0.0f;
                    }
                }
            }
            __syncthreads();

            int tile_end = min(TILE_N, T - i_start);
            for (int ii = 0; ii < tile_end; ++ii) {
                int i_abs = i_start + ii;
                const float* q_ptr = sQ + ii * Dh;
                const float* do_ptr = sdO + ii * Dh;
                float qk_part = 0.0f;
                float dp_part = 0.0f;
                for (int e = 0; e < n_elems; ++e) {
                    int d = e * SUBWARP + lane;
                    if (d < Dh) {
                        qk_part += q_ptr[d] * k_reg[e];
                        dp_part += do_ptr[d] * v_reg[e];
                    }
                }
                float qk = subwarp8_sum(qk_part);
                float dp = subwarp8_sum(dp_part);
                if (j_valid && (!causal || j_idx <= i_abs)) {
                    float p = expf(qk * scale - sLSE[ii]);
                    float ds = p * (dp - sD[ii]) * scale;
                    for (int e = 0; e < n_elems; ++e) {
                        int d = e * SUBWARP + lane;
                        if (d < Dh) {
                            dv_acc[e] += p * do_ptr[d];
                            dk_acc[e] += ds * q_ptr[d];
                        }
                    }
                }
            }
            __syncthreads();
        }
    }

    if (j_valid) {
        for (int e = 0; e < n_elems; ++e) {
            int d = e * SUBWARP + lane;
            if (d < Dh) {
                dK[kv_base + d] = dk_acc[e];
                dV[kv_base + d] = dv_acc[e];
            }
        }
    }
}
