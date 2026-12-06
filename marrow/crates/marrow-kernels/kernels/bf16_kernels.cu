
__device__ __forceinline__ unsigned short f32_to_bf16_rn(float f) {
    unsigned short res;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(res) : "f"(f));
    return res;
}
__device__ __forceinline__ float bf16_to_f32_rn(unsigned short b) {
    return __uint_as_float(((unsigned int)b) << 16);
}

__device__ __forceinline__ float block_reduce_sum(float val, float* smem) {
    int tid = threadIdx.x;
    smem[tid] = val;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) {
            smem[tid] += smem[tid + stride];
        }
        __syncthreads();
    }
    float out = smem[0];
    __syncthreads();
    return out;
}

__device__ __forceinline__ float block_reduce_max(float val, float* smem) {
    int tid = threadIdx.x;
    smem[tid] = val;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (tid < stride && smem[tid + stride] > smem[tid]) {
            smem[tid] = smem[tid + stride];
        }
        __syncthreads();
    }
    float out = smem[0];
    __syncthreads();
    return out;
}

// 1. RMSNorm BF16 forward (x/y BF16, w/inv_rms FP32)
extern "C" __global__ void rmsnorm_fwd_bf16(
    const unsigned short* __restrict__ x,
    const float* __restrict__ w,
    unsigned short* __restrict__ y,
    float* __restrict__ inv_rms_out,
    int N,
    int D,
    float eps
) {
    extern __shared__ float smem[];
    int row = blockIdx.x;
    if (row >= N) return;
    int tid = threadIdx.x;
    const unsigned short* x_row = x + (size_t)row * D;
    unsigned short* y_row = y + (size_t)row * D;

    float sum_sq = 0.0f;
    for (int d = tid; d < D; d += blockDim.x) {
        float v = bf16_to_f32_rn(x_row[d]);
        sum_sq += v * v;
    }
    float total_sq = block_reduce_sum(sum_sq, smem);
    float inv_rms = rsqrtf(total_sq / (float)D + eps);
    if (tid == 0) {
        inv_rms_out[row] = inv_rms;
    }
    for (int d = tid; d < D; d += blockDim.x) {
        float v = bf16_to_f32_rn(x_row[d]);
        y_row[d] = f32_to_bf16_rn(v * inv_rms * w[d]);
    }
}

// 1b. RMSNorm BF16 backward dx (dy/x/dx BF16, w/inv_rms FP32)
extern "C" __global__ void rmsnorm_bwd_dx_bf16(
    const unsigned short* __restrict__ dy,
    const unsigned short* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ inv_rms,
    unsigned short* __restrict__ dx,
    int N,
    int D
) {
    extern __shared__ float smem[];
    int row = blockIdx.x;
    if (row >= N) return;
    int tid = threadIdx.x;
    const unsigned short* dy_row = dy + (size_t)row * D;
    const unsigned short* x_row = x + (size_t)row * D;
    unsigned short* dx_row = dx + (size_t)row * D;
    float r = inv_rms[row];

    float dot = 0.0f;
    for (int d = tid; d < D; d += blockDim.x) {
        float xhat = bf16_to_f32_rn(x_row[d]) * r;
        dot += bf16_to_f32_rn(dy_row[d]) * w[d] * xhat;
    }
    float mean_dot = block_reduce_sum(dot, smem) / (float)D;
    for (int d = tid; d < D; d += blockDim.x) {
        float xhat = bf16_to_f32_rn(x_row[d]) * r;
        float val = r * (bf16_to_f32_rn(dy_row[d]) * w[d] - xhat * mean_dot);
        dx_row[d] = f32_to_bf16_rn(val);
    }
}

// 1c. RMSNorm BF16 backward dw (deterministic column-wise FP32 accumulation, zero atomics)
extern "C" __global__ void rmsnorm_bwd_dw_bf16(
    const unsigned short* __restrict__ dy,
    const unsigned short* __restrict__ x,
    const float* __restrict__ inv_rms,
    float* __restrict__ dw,
    int N,
    int D
) {
    extern __shared__ float smem[];
    int d = blockIdx.x;
    if (d >= D) return;
    int tid = threadIdx.x;
    float acc = 0.0f;
    for (int row = tid; row < N; row += blockDim.x) {
        size_t idx = (size_t)row * D + d;
        acc += bf16_to_f32_rn(dy[idx]) * bf16_to_f32_rn(x[idx]) * inv_rms[row];
    }
    float total = block_reduce_sum(acc, smem);
    if (tid == 0) {
        dw[d] += total;
    }
}

// 1d. Sandwich fused residual add + RMSNorm BF16 forward
extern "C" __global__ void sandwich_res_rmsnorm_fwd_bf16(
    const unsigned short* __restrict__ residual,
    const unsigned short* __restrict__ branch,
    const float* __restrict__ w,
    unsigned short* __restrict__ z_out,
    unsigned short* __restrict__ y_out,
    float* __restrict__ inv_rms_out,
    int N,
    int D,
    float scale,
    float eps
) {
    extern __shared__ float smem[];
    int row = blockIdx.x;
    if (row >= N) return;
    int tid = threadIdx.x;
    size_t base = (size_t)row * D;

    float sum_sq = 0.0f;
    for (int d = tid; d < D; d += blockDim.x) {
        float zv = bf16_to_f32_rn(residual[base + d]) + scale * bf16_to_f32_rn(branch[base + d]);
        unsigned short zb = f32_to_bf16_rn(zv);
        z_out[base + d] = zb;
        float zq = bf16_to_f32_rn(zb);
        sum_sq += zq * zq;
    }
    float total_sq = block_reduce_sum(sum_sq, smem);
    float inv_rms = rsqrtf(total_sq / (float)D + eps);
    if (tid == 0) {
        inv_rms_out[row] = inv_rms;
    }
    for (int d = tid; d < D; d += blockDim.x) {
        float zq = bf16_to_f32_rn(z_out[base + d]);
        y_out[base + d] = f32_to_bf16_rn(zq * inv_rms * w[d]);
    }
}

// 1e. Sandwich fused RMSNorm + residual split BF16 backward (computes d_residual = dz and d_branch = scale * dz)
extern "C" __global__ void sandwich_res_rmsnorm_bwd_dx_bf16(
    const unsigned short* __restrict__ dy,
    const unsigned short* __restrict__ z,
    const float* __restrict__ w,
    const float* __restrict__ inv_rms,
    unsigned short* __restrict__ d_residual,
    unsigned short* __restrict__ d_branch,
    int N,
    int D,
    float scale
) {
    extern __shared__ float smem[];
    int row = blockIdx.x;
    if (row >= N) return;
    int tid = threadIdx.x;
    size_t base = (size_t)row * D;
    float r = inv_rms[row];

    float dot = 0.0f;
    for (int d = tid; d < D; d += blockDim.x) {
        float zhat = bf16_to_f32_rn(z[base + d]) * r;
        dot += bf16_to_f32_rn(dy[base + d]) * w[d] * zhat;
    }
    float mean_dot = block_reduce_sum(dot, smem) / (float)D;
    for (int d = tid; d < D; d += blockDim.x) {
        float zhat = bf16_to_f32_rn(z[base + d]) * r;
        float dz = r * (bf16_to_f32_rn(dy[base + d]) * w[d] - zhat * mean_dot);
        d_residual[base + d] = f32_to_bf16_rn(dz);
        d_branch[base + d]   = f32_to_bf16_rn(dz * scale);
    }
}

// 2. RoPE BF16 with pos_offset (fwd & bwd, layout [B, T, H, Dh])
extern "C" __global__ void rope_bf16_offset(
    const unsigned short* __restrict__ x,
    unsigned short* __restrict__ y,
    int B,
    int T,
    int H,
    int Dh,
    float base_theta,
    int pos_offset,
    int is_backward
) {
    int half_d = Dh >> 1;
    size_t total_pairs = (size_t)B * T * H * half_d;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_pairs) return;

    int i = (int)(idx % half_d);
    size_t rem = idx / half_d;
    int h = (int)(rem % H);
    rem /= H;
    int t = (int)(rem % T);
    int b = (int)(rem / T);

    float freq = 1.0f / powf(base_theta, (2.0f * (float)i) / (float)Dh);
    float angle = (float)(t + pos_offset) * freq;
    float c = cosf(angle);
    float s = sinf(angle);
    if (is_backward) s = -s;

    size_t base = (((size_t)b * T + t) * H + h) * Dh;
    float x0 = bf16_to_f32_rn(x[base + i]);
    float x1 = bf16_to_f32_rn(x[base + i + half_d]);
    y[base + i]          = f32_to_bf16_rn(x0 * c - x1 * s);
    y[base + i + half_d] = f32_to_bf16_rn(x0 * s + x1 * c);
}

// 3. SwiGLU BF16 forward & backward
extern "C" __global__ void swiglu_fwd_bf16(
    const unsigned short* __restrict__ u,
    const unsigned short* __restrict__ v,
    unsigned short* __restrict__ y,
    int total
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    float uv = bf16_to_f32_rn(u[i]);
    float vv = bf16_to_f32_rn(v[i]);
    float sig = 1.0f / (1.0f + expf(-uv));
    y[i] = f32_to_bf16_rn((uv * sig) * vv);
}

extern "C" __global__ void swiglu_bwd_bf16(
    const unsigned short* __restrict__ dy,
    const unsigned short* __restrict__ u,
    const unsigned short* __restrict__ v,
    unsigned short* __restrict__ du,
    unsigned short* __restrict__ dv,
    int total
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    float g = bf16_to_f32_rn(dy[i]);
    float uv = bf16_to_f32_rn(u[i]);
    float vv = bf16_to_f32_rn(v[i]);
    float sig = 1.0f / (1.0f + expf(-uv));
    float silu = uv * sig;
    float dsilu = sig * (1.0f + uv * (1.0f - sig));
    du[i] = f32_to_bf16_rn(g * vv * dsilu);
    dv[i] = f32_to_bf16_rn(g * silu);
}

// 4. Write gate BF16 forward & backward
extern "C" __global__ void write_gate_fwd_bf16(
    const unsigned short* __restrict__ x0,
    const unsigned short* __restrict__ h1,
    const unsigned short* __restrict__ z,
    unsigned short* __restrict__ x1,
    int N,
    int D,
    int beta_dim
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)N * D;
    if (idx >= total) return;
    int n = (int)(idx / D);
    float zv = bf16_to_f32_rn((beta_dim == 1) ? z[n] : z[idx]);
    float beta = 1.0f / (1.0f + expf(-zv));
    float x0v = bf16_to_f32_rn(x0[idx]);
    float h1v = bf16_to_f32_rn(h1[idx]);
    x1[idx] = f32_to_bf16_rn(x0v + beta * (h1v - x0v));
}

extern "C" __global__ void write_gate_bwd_bf16(
    const unsigned short* __restrict__ dy,
    const unsigned short* __restrict__ x0,
    const unsigned short* __restrict__ h1,
    const unsigned short* __restrict__ z,
    unsigned short* __restrict__ dx0,
    unsigned short* __restrict__ dh1,
    unsigned short* __restrict__ dz,
    int N,
    int D,
    int beta_dim
) {
    extern __shared__ float smem[];
    int row = blockIdx.x;
    if (row >= N) return;
    int tid = threadIdx.x;
    size_t base = (size_t)row * D;

    if (beta_dim == 1) {
        float zv = bf16_to_f32_rn(z[row]);
        float beta = 1.0f / (1.0f + expf(-zv));
        float dsig = beta * (1.0f - beta);
        float acc = 0.0f;
        for (int d = tid; d < D; d += blockDim.x) {
            size_t idx = base + d;
            float g = bf16_to_f32_rn(dy[idx]);
            dx0[idx] = f32_to_bf16_rn(g * (1.0f - beta));
            dh1[idx] = f32_to_bf16_rn(g * beta);
            acc += g * (bf16_to_f32_rn(h1[idx]) - bf16_to_f32_rn(x0[idx])) * dsig;
        }
        float total = block_reduce_sum(acc, smem);
        if (tid == 0) {
            dz[row] = f32_to_bf16_rn(total);
        }
    } else {
        for (int d = tid; d < D; d += blockDim.x) {
            size_t idx = base + d;
            float zv = bf16_to_f32_rn(z[idx]);
            float beta = 1.0f / (1.0f + expf(-zv));
            float dsig = beta * (1.0f - beta);
            float g = bf16_to_f32_rn(dy[idx]);
            dx0[idx] = f32_to_bf16_rn(g * (1.0f - beta));
            dh1[idx] = f32_to_bf16_rn(g * beta);
            dz[idx]  = f32_to_bf16_rn(g * (bf16_to_f32_rn(h1[idx]) - bf16_to_f32_rn(x0[idx])) * dsig);
        }
    }
}

// 5. Read-gate blend BF16 forward & backward (activations BF16, gate/wa/wb & their grads FP32)
extern "C" __global__ void read_gate_blend_fwd_bf16(
    const unsigned short* __restrict__ x,
    const unsigned short* __restrict__ ma,
    const unsigned short* __restrict__ mb,
    const float* __restrict__ gate,
    const float* __restrict__ wa,
    const float* __restrict__ wb,
    unsigned short* __restrict__ y,
    int N,
    int D
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)N * D;
    if (idx >= total) return;
    int d = (int)(idx % D);
    float t = tanhf(gate[d]);
    float s = wa[d] * bf16_to_f32_rn(ma[idx]) + wb[d] * bf16_to_f32_rn(mb[idx]);
    y[idx] = f32_to_bf16_rn(bf16_to_f32_rn(x[idx]) + t * s);
}

extern "C" __global__ void read_gate_blend_bwd_in_bf16(
    const unsigned short* __restrict__ dy,
    const float* __restrict__ gate,
    const float* __restrict__ wa,
    const float* __restrict__ wb,
    unsigned short* __restrict__ dx,
    unsigned short* __restrict__ dma,
    unsigned short* __restrict__ dmb,
    int N,
    int D
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)N * D;
    if (idx >= total) return;
    int d = (int)(idx % D);
    unsigned short g_raw = dy[idx];
    float g = bf16_to_f32_rn(g_raw);
    float t = tanhf(gate[d]);
    dx[idx]  = g_raw;
    dma[idx] = f32_to_bf16_rn(g * t * wa[d]);
    dmb[idx] = f32_to_bf16_rn(g * t * wb[d]);
}

extern "C" __global__ void read_gate_blend_bwd_param_bf16(
    const unsigned short* __restrict__ dy,
    const unsigned short* __restrict__ ma,
    const unsigned short* __restrict__ mb,
    const float* __restrict__ gate,
    const float* __restrict__ wa,
    const float* __restrict__ wb,
    float* __restrict__ dgate,
    float* __restrict__ dwa,
    float* __restrict__ dwb,
    int N,
    int D
) {
    extern __shared__ float smem[];
    int d = blockIdx.x;
    if (d >= D) return;
    int tid = threadIdx.x;
    float t = tanhf(gate[d]);
    float dt = 1.0f - t * t;
    float wad = wa[d];
    float wbd = wb[d];

    float acc_g = 0.0f;
    float acc_a = 0.0f;
    float acc_b = 0.0f;
    for (int row = tid; row < N; row += blockDim.x) {
        size_t idx = (size_t)row * D + d;
        float g = bf16_to_f32_rn(dy[idx]);
        float mav = bf16_to_f32_rn(ma[idx]);
        float mbv = bf16_to_f32_rn(mb[idx]);
        acc_g += g * (wad * mav + wbd * mbv);
        acc_a += g * mav;
        acc_b += g * mbv;
    }
    float tot_g = block_reduce_sum(acc_g, smem);
    float tot_a = block_reduce_sum(acc_a, smem);
    float tot_b = block_reduce_sum(acc_b, smem);
    if (tid == 0) {
        dgate[d] += tot_g * dt;
        dwa[d]   += tot_a * t;
        dwb[d]   += tot_b * t;
    }
}

// 6. Embedding BF16 forward & deterministic CSR BF16 -> FP32 backward
extern "C" __global__ void embedding_fwd_bf16(
    const unsigned short* __restrict__ table,
    const int* __restrict__ tokens,
    unsigned short* __restrict__ out,
    int N,
    int D,
    int V
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)N * D;
    if (idx >= total) return;
    int n = (int)(idx / D);
    int d = (int)(idx % D);
    int tok = tokens[n];
    if (tok >= 0 && tok < V) {
        out[idx] = table[(size_t)tok * D + d];
    } else {
        out[idx] = 0u;
    }
}

extern "C" __global__ void embedding_bwd_csr_bf16_to_f32(
    const unsigned short* __restrict__ dout,
    const int* __restrict__ unique_ids,
    const int* __restrict__ offsets,
    const int* __restrict__ positions,
    float* __restrict__ dtable,
    int U,
    int D
) {
    int u = blockIdx.x;
    if (u >= U) return;
    int tok = unique_ids[u];
    int start = offsets[u];
    int end = offsets[u + 1];
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float acc = 0.0f;
        for (int p = start; p < end; ++p) {
            int row = positions[p];
            acc += bf16_to_f32_rn(dout[(size_t)row * D + d]);
        }
        dtable[(size_t)tok * D + d] += acc;
    }
}

// 7. Chunked cross-entropy BF16 logits -> FP32 loss (+ optional FP32 target_logprobs) + BF16 dlogits
extern "C" __global__ void ce_chunk_fwd_bwd_bf16(
    const unsigned short* __restrict__ logits,
    const int* __restrict__ targets,
    float* __restrict__ losses,
    float* __restrict__ target_logprobs,
    unsigned short* __restrict__ dlogits,
    int C,
    int V,
    float grad_scale
) {
    extern __shared__ float smem[];
    int row = blockIdx.x;
    if (row >= C) return;
    int tid = threadIdx.x;
    int target = targets[row];
    const unsigned short* row_in = logits + (size_t)row * V;
    unsigned short* row_out = dlogits + (size_t)row * V;

    if (target < 0 || target >= V) {
        if (tid == 0) {
            losses[row] = 0.0f;
            if (target_logprobs != nullptr) target_logprobs[row] = 0.0f;
        }
        for (int v = tid; v < V; v += blockDim.x) row_out[v] = 0u;
        return;
    }

    float local_max = -1e38f;
    for (int v = tid; v < V; v += blockDim.x) {
        float x = bf16_to_f32_rn(row_in[v]);
        if (x > local_max) local_max = x;
    }
    float row_max = block_reduce_max(local_max, smem);
    __syncthreads();

    float local_sum = 0.0f;
    for (int v = tid; v < V; v += blockDim.x) {
        local_sum += expf(bf16_to_f32_rn(row_in[v]) - row_max);
    }
    float sum_exp = block_reduce_sum(local_sum, smem);
    float inv_sum = 1.0f / sum_exp;

    if (tid == 0) {
        float log_z = row_max + logf(sum_exp);
        float tgt_logit = bf16_to_f32_rn(row_in[target]);
        float nll = log_z - tgt_logit;
        losses[row] = nll;
        if (target_logprobs != nullptr) target_logprobs[row] = tgt_logit - log_z;
    }

    for (int v = tid; v < V; v += blockDim.x) {
        float p = expf(bf16_to_f32_rn(row_in[v]) - row_max) * inv_sum;
        float g = (v == target) ? (p - 1.0f) : p;
        row_out[v] = f32_to_bf16_rn(g * grad_scale);
    }
}

// 8. Fused AdamW with BF16 shadow weight sync in ONE pass
extern "C" __global__ void adamw_fused_bf16_shadow(
    float* __restrict__ param,
    unsigned short* __restrict__ param_bf16,
    const float* __restrict__ grad,
    float* __restrict__ m,
    float* __restrict__ v,
    int n,
    float lr,
    float beta1,
    float beta2,
    float eps,
    float weight_decay,
    float inv_bc1,
    float inv_bc2,
    float grad_scale
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float p = param[i];
    float g = grad[i] * grad_scale;
    float mi = beta1 * m[i] + (1.0f - beta1) * g;
    float vi = beta2 * v[i] + (1.0f - beta2) * g * g;
    m[i] = mi;
    v[i] = vi;
    float m_hat = mi * inv_bc1;
    float v_hat = vi * inv_bc2;
    p = p * (1.0f - lr * weight_decay) - lr * (m_hat / (sqrtf(v_hat) + eps));
    param[i] = p;
    param_bf16[i] = f32_to_bf16_rn(p);
}

// 9. Slice last token [B, T, D] -> [B, D] in BF16 (zero D2H)
extern "C" __global__ void slice_last_token_bf16(
    const unsigned short* __restrict__ src,
    unsigned short* __restrict__ dst,
    int B,
    int T,
    int D
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)B * D;
    if (idx >= total) return;
    int b = (int)(idx / D);
    int d = (int)(idx % D);
    dst[idx] = src[(((size_t)b * T + (T - 1)) * D) + d];
}

// 10. KV cache append: [B, T_new, H_kv, Dh] -> [B, H_kv, max_T, Dh] at pos_offset
extern "C" __global__ void kv_cache_append_bf16(
    const unsigned short* __restrict__ src,
    unsigned short* __restrict__ cache,
    int B,
    int T_new,
    int H_kv,
    int max_T,
    int Dh,
    int pos_offset
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)B * T_new * H_kv * Dh;
    if (idx >= total) return;
    int d = (int)(idx % Dh);
    size_t rem = idx / Dh;
    int h = (int)(rem % H_kv);
    rem /= H_kv;
    int t = (int)(rem % T_new);
    int b = (int)(rem / T_new);
    size_t dst_idx = ((((size_t)b * H_kv + h) * max_T + (pos_offset + t)) * Dh) + d;
    cache[dst_idx] = src[idx];
}

// 11. BF16 elementwise & conversion utilities
extern "C" __global__ void axpby_bf16(
    const unsigned short* __restrict__ x,
    const unsigned short* __restrict__ y,
    unsigned short* __restrict__ out,
    float a,
    float b,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = f32_to_bf16_rn(a * bf16_to_f32_rn(x[i]) + b * bf16_to_f32_rn(y[i]));
    }
}

extern "C" __global__ void add_bf16(
    const unsigned short* __restrict__ x,
    const unsigned short* __restrict__ y,
    unsigned short* __restrict__ out,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = f32_to_bf16_rn(bf16_to_f32_rn(x[i]) + bf16_to_f32_rn(y[i]));
    }
}

extern "C" __global__ void bf16_to_f32_accum(
    const unsigned short* __restrict__ src,
    float* __restrict__ dst,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        dst[i] += bf16_to_f32_rn(src[i]);
    }
}

extern "C" __global__ void copy_f32_to_bf16_row(
    const float* __restrict__ src,
    unsigned short* __restrict__ dst,
    int src_row,
    int dst_row,
    int row_len
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < row_len) {
        dst[(size_t)dst_row * row_len + i] = f32_to_bf16_rn(src[(size_t)src_row * row_len + i]);
    }
}

extern "C" __global__ void add_scalar_bias_bf16(
    unsigned short* __restrict__ x,
    const float* __restrict__ bias,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        x[i] = f32_to_bf16_rn(bf16_to_f32_rn(x[i]) + bias[0]);
    }
}

extern "C" __global__ void sum_partial_bf16(
    const unsigned short* __restrict__ x,
    float* __restrict__ partials,
    int n
) {
    extern __shared__ float smem[];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + tid;
    float val = (i < n) ? bf16_to_f32_rn(x[i]) : 0.0f;
    float tot = block_reduce_sum(val, smem);
    if (tid == 0) partials[blockIdx.x] = tot;
}

extern "C" __global__ void kl_div_rows_bf16(
    const unsigned short* __restrict__ logits_p,
    const unsigned short* __restrict__ logits_q,
    float* __restrict__ kl_out,
    int N,
    int V
) {
    extern __shared__ float smem[];
    int row = blockIdx.x;
    if (row >= N) return;
    int tid = threadIdx.x;
    const unsigned short* rp = logits_p + (size_t)row * V;
    const unsigned short* rq = logits_q + (size_t)row * V;

    float mp = -1e38f, mq = -1e38f;
    for (int v = tid; v < V; v += blockDim.x) {
        float vp = bf16_to_f32_rn(rp[v]);
        float vq = bf16_to_f32_rn(rq[v]);
        if (vp > mp) mp = vp;
        if (vq > mq) mq = vq;
    }
    mp = block_reduce_max(mp, smem); __syncthreads();
    mq = block_reduce_max(mq, smem); __syncthreads();

    float sp = 0.0f, sq = 0.0f;
    for (int v = tid; v < V; v += blockDim.x) {
        sp += expf(bf16_to_f32_rn(rp[v]) - mp);
        sq += expf(bf16_to_f32_rn(rq[v]) - mq);
    }
    sp = block_reduce_sum(sp, smem);
    sq = block_reduce_sum(sq, smem);
    float log_zp = mp + logf(sp);
    float log_zq = mq + logf(sq);

    float kl = 0.0f;
    for (int v = tid; v < V; v += blockDim.x) {
        float lp = bf16_to_f32_rn(rp[v]) - log_zp;
        float lq = bf16_to_f32_rn(rq[v]) - log_zq;
        float p = expf(lp);
        kl += p * (lp - lq);
    }
    float tot_kl = block_reduce_sum(kl, smem);
    if (tid == 0) kl_out[row] = tot_kl;
}
