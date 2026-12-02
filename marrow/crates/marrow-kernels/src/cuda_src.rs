/// Inline CUDA-C kernels compiled at runtime via NVRTC for the device's own SM (>= 8.0, see
/// `marrow_cuda::nvrtc_arch`; override with `MARROW_CUDA_ARCH`), use_fast_math=false.
/// Determinism first: fixed-order tree reductions, zero non-deterministic float atomics.

pub const ELEMENTWISE_AND_NORM_CU: &str = r#"
// IEEE-754 round-to-nearest-even f32 <-> bf16 (header-free for standalone NVRTC)
__device__ __forceinline__ unsigned short f32_to_bf16_rn(float f) {
    unsigned int u = __float_as_uint(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (unsigned short)((u >> 16) | 0x0040u);
    unsigned int lsb = (u >> 16) & 1u;
    return (unsigned short)((u + 0x7FFFu + lsb) >> 16);
}
__device__ __forceinline__ float bf16_to_f32_rn(unsigned short b) {
    return __uint_as_float(((unsigned int)b) << 16);
}

// Deterministic warp + block reduction for sum of float in shared memory (blockDim.x <= 1024, power of 2).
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
    return smem[0];
}

// 1. RMSNorm forward: y[n, d] = x[n, d] * inv_rms[n] * w[d]
extern "C" __global__ void rmsnorm_fwd_f32(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ y,
    float* __restrict__ inv_rms_out,
    int N,
    int D,
    float eps
) {
    extern __shared__ float smem[];
    int row = blockIdx.x;
    if (row >= N) return;
    int tid = threadIdx.x;
    const float* x_row = x + (size_t)row * D;
    float* y_row = y + (size_t)row * D;

    float sum_sq = 0.0f;
    for (int d = tid; d < D; d += blockDim.x) {
        float v = x_row[d];
        sum_sq += v * v;
    }
    float total_sq = block_reduce_sum(sum_sq, smem);
    float inv_rms = rsqrtf(total_sq / (float)D + eps);
    if (tid == 0) {
        inv_rms_out[row] = inv_rms;
    }
    for (int d = tid; d < D; d += blockDim.x) {
        y_row[d] = x_row[d] * inv_rms * w[d];
    }
}

// 1b. RMSNorm backward dx (one block per row, zero atomics)
extern "C" __global__ void rmsnorm_bwd_dx_f32(
    const float* __restrict__ dy,
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ inv_rms,
    float* __restrict__ dx,
    int N,
    int D
) {
    extern __shared__ float smem[];
    int row = blockIdx.x;
    if (row >= N) return;
    int tid = threadIdx.x;
    const float* dy_row = dy + (size_t)row * D;
    const float* x_row = x + (size_t)row * D;
    float* dx_row = dx + (size_t)row * D;
    float r = inv_rms[row];

    float dot = 0.0f;
    for (int d = tid; d < D; d += blockDim.x) {
        float xhat = x_row[d] * r;
        dot += dy_row[d] * w[d] * xhat;
    }
    float mean_dot = block_reduce_sum(dot, smem) / (float)D;
    for (int d = tid; d < D; d += blockDim.x) {
        float xhat = x_row[d] * r;
        dx_row[d] = r * (dy_row[d] * w[d] - xhat * mean_dot);
    }
}

// 1c. RMSNorm backward dw (deterministic column-wise reduction, zero atomics, accumulates into dw)
extern "C" __global__ void rmsnorm_bwd_dw_f32(
    const float* __restrict__ dy,
    const float* __restrict__ x,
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
        acc += dy[idx] * x[idx] * inv_rms[row];
    }
    float total = block_reduce_sum(acc, smem);
    if (tid == 0) {
        dw[d] += total;
    }
}

// 1d. Sandwich fused residual add + RMSNorm forward:
// z[n, d] = residual[n, d] + scale * branch[n, d]
// y[n, d] = rmsnorm(z, w)
extern "C" __global__ void sandwich_res_rmsnorm_fwd_f32(
    const float* __restrict__ residual,
    const float* __restrict__ branch,
    const float* __restrict__ w,
    float* __restrict__ z_out,
    float* __restrict__ y_out,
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
        float zv = residual[base + d] + scale * branch[base + d];
        z_out[base + d] = zv;
        sum_sq += zv * zv;
    }
    float total_sq = block_reduce_sum(sum_sq, smem);
    float inv_rms = rsqrtf(total_sq / (float)D + eps);
    if (tid == 0) {
        inv_rms_out[row] = inv_rms;
    }
    for (int d = tid; d < D; d += blockDim.x) {
        y_out[base + d] = z_out[base + d] * inv_rms * w[d];
    }
}

// 2. RoPE forward & backward (split-half convention: (i, i + Dh/2), GQA-aware)
// Layout: [B, T, H, Dh]
extern "C" __global__ void rope_f32(
    const float* __restrict__ x,
    float* __restrict__ y,
    int B,
    int T,
    int H,
    int Dh,
    float base_theta,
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
    float angle = (float)t * freq;
    float c = cosf(angle);
    float s = sinf(angle);
    if (is_backward) s = -s;

    size_t base = (((size_t)b * T + t) * H + h) * Dh;
    float x0 = x[base + i];
    float x1 = x[base + i + half_d];
    y[base + i]          = x0 * c - x1 * s;
    y[base + i + half_d] = x0 * s + x1 * c;
}

// 3. SwiGLU forward: y = silu(u) * v
extern "C" __global__ void swiglu_fwd_f32(
    const float* __restrict__ u,
    const float* __restrict__ v,
    float* __restrict__ y,
    int total
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    float uv = u[i];
    float sig = 1.0f / (1.0f + expf(-uv));
    y[i] = (uv * sig) * v[i];
}

// 3b. SwiGLU backward
extern "C" __global__ void swiglu_bwd_f32(
    const float* __restrict__ dy,
    const float* __restrict__ u,
    const float* __restrict__ v,
    float* __restrict__ du,
    float* __restrict__ dv,
    int total
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    float g = dy[i];
    float uv = u[i];
    float vv = v[i];
    float sig = 1.0f / (1.0f + expf(-uv));
    float silu = uv * sig;
    float dsilu = sig * (1.0f + uv * (1.0f - sig));
    du[i] = g * vv * dsilu;
    dv[i] = g * silu;
}

// 4. Write gate forward (GLM-5.4 per-token damp gate):
// x1[n, d] = x0[n, d] + sigmoid(z[n, d_z]) * (h1[n, d] - x0[n, d])
// where d_z = 0 if beta_dim == 1 (scalar per token), else d (vector per token).
extern "C" __global__ void write_gate_fwd_f32(
    const float* __restrict__ x0,
    const float* __restrict__ h1,
    const float* __restrict__ z,
    float* __restrict__ x1,
    int N,
    int D,
    int beta_dim
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)N * D;
    if (idx >= total) return;
    int n = (int)(idx / D);
    int d = (int)(idx % D);
    float zv = (beta_dim == 1) ? z[n] : z[idx];
    float beta = 1.0f / (1.0f + expf(-zv));
    float x0v = x0[idx];
    float h1v = h1[idx];
    x1[idx] = x0v + beta * (h1v - x0v);
}

// 4b. Write gate backward (handles both beta_dim == 1 and beta_dim == D deterministically)
extern "C" __global__ void write_gate_bwd_f32(
    const float* __restrict__ dy,
    const float* __restrict__ x0,
    const float* __restrict__ h1,
    const float* __restrict__ z,
    float* __restrict__ dx0,
    float* __restrict__ dh1,
    float* __restrict__ dz,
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
        float zv = z[row];
        float beta = 1.0f / (1.0f + expf(-zv));
        float dsig = beta * (1.0f - beta);
        float acc = 0.0f;
        for (int d = tid; d < D; d += blockDim.x) {
            size_t idx = base + d;
            float g = dy[idx];
            dx0[idx] = g * (1.0f - beta);
            dh1[idx] = g * beta;
            acc += g * (h1[idx] - x0[idx]) * dsig;
        }
        float total = block_reduce_sum(acc, smem);
        if (tid == 0) {
            dz[row] = total;
        }
    } else {
        for (int d = tid; d < D; d += blockDim.x) {
            size_t idx = base + d;
            float zv = z[idx];
            float beta = 1.0f / (1.0f + expf(-zv));
            float dsig = beta * (1.0f - beta);
            float g = dy[idx];
            dx0[idx] = g * (1.0f - beta);
            dh1[idx] = g * beta;
            dz[idx] = g * (h1[idx] - x0[idx]) * dsig;
        }
    }
}

// 5. Read-gate blend forward (Inkling 2 Mini):
// y[n, d] = x[n, d] + tanh(gate[d]) * (wa[d] * ma[n, d] + wb[d] * mb[n, d])
// Gate initialized to 0 -> strictly closed at init, non-zero gradient on step 1.
extern "C" __global__ void read_gate_blend_fwd_f32(
    const float* __restrict__ x,
    const float* __restrict__ ma,
    const float* __restrict__ mb,
    const float* __restrict__ gate,
    const float* __restrict__ wa,
    const float* __restrict__ wb,
    float* __restrict__ y,
    int N,
    int D
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)N * D;
    if (idx >= total) return;
    int d = (int)(idx % D);
    float t = tanhf(gate[d]);
    float s = wa[d] * ma[idx] + wb[d] * mb[idx];
    y[idx] = x[idx] + t * s;
}

// 5b. Read-gate blend backward (inputs dx, dma, dmb)
extern "C" __global__ void read_gate_blend_bwd_in_f32(
    const float* __restrict__ dy,
    const float* __restrict__ gate,
    const float* __restrict__ wa,
    const float* __restrict__ wb,
    float* __restrict__ dx,
    float* __restrict__ dma,
    float* __restrict__ dmb,
    int N,
    int D
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)N * D;
    if (idx >= total) return;
    int d = (int)(idx % D);
    float g = dy[idx];
    float t = tanhf(gate[d]);
    dx[idx]  = g;
    dma[idx] = g * t * wa[d];
    dmb[idx] = g * t * wb[d];
}

// 5c. Read-gate blend backward (params dgate, dwa, dwb — deterministic column-wise reduction, accumulates)
extern "C" __global__ void read_gate_blend_bwd_param_f32(
    const float* __restrict__ dy,
    const float* __restrict__ ma,
    const float* __restrict__ mb,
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
        float g = dy[idx];
        float mav = ma[idx];
        float mbv = mb[idx];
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

// 6. Chunked cross-entropy forward + backward (one block per row in chunk [C, V])
// Writes per-row loss[c] and dlogits[c, v] = (softmax(logits[c,v]) - 1_{v==target}) * grad_scale.
// If targets[c] < 0, row is masked: loss[c] = 0, dlogits[c, :] = 0.
extern "C" __global__ void ce_chunk_fwd_bwd_f32(
    const float* __restrict__ logits,
    const int* __restrict__ targets,
    float* __restrict__ losses,
    float* __restrict__ dlogits,
    int C,
    int V,
    float grad_scale
) {
    extern __shared__ float smem[];
    int row = blockIdx.x;
    if (row >= C) return;
    int tid = threadIdx.x;
    int target = targets[row];
    const float* row_in = logits + (size_t)row * V;
    float* row_out = dlogits + (size_t)row * V;

    if (target < 0 || target >= V) {
        if (tid == 0) losses[row] = 0.0f;
        for (int v = tid; v < V; v += blockDim.x) row_out[v] = 0.0f;
        return;
    }

    // Pass 1: deterministic max reduction
    float local_max = -1e38f;
    for (int v = tid; v < V; v += blockDim.x) {
        float x = row_in[v];
        if (x > local_max) local_max = x;
    }
    smem[tid] = local_max;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (tid < stride && smem[tid + stride] > smem[tid]) {
            smem[tid] = smem[tid + stride];
        }
        __syncthreads();
    }
    float row_max = smem[0];
    __syncthreads();

    // Pass 2: deterministic sum of exp(x - row_max)
    float local_sum = 0.0f;
    for (int v = tid; v < V; v += blockDim.x) {
        local_sum += expf(row_in[v] - row_max);
    }
    float sum_exp = block_reduce_sum(local_sum, smem);
    float inv_sum = 1.0f / sum_exp;

    if (tid == 0) {
        float log_z = row_max + logf(sum_exp);
        losses[row] = log_z - row_in[target];
    }

    // Pass 3: exact gradient
    for (int v = tid; v < V; v += blockDim.x) {
        float p = expf(row_in[v] - row_max) * inv_sum;
        float g = (v == target) ? (p - 1.0f) : p;
        row_out[v] = g * grad_scale;
    }
}

// 7. Fused AdamW (decoupled weight decay, global grad scale for clipping, optional bf16 copy)
extern "C" __global__ void adamw_fused_f32(
    float* __restrict__ param,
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
}

// 8. Utility kernels: axpby, add_inplace, zero, sum_sq_partial, scale_inplace, f32<->bf16, embedding fwd/bwd
extern "C" __global__ void axpby_f32(
    const float* __restrict__ x,
    const float* __restrict__ y,
    float* __restrict__ out,
    float a,
    float b,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = a * x[i] + b * y[i];
}

extern "C" __global__ void sum_sq_partial_f32(
    const float* __restrict__ x,
    float* __restrict__ partials,
    int n
) {
    extern __shared__ float smem[];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + tid;
    float val = 0.0f;
    if (i < n) {
        float v = x[i];
        val = v * v;
    }
    float tot = block_reduce_sum(val, smem);
    if (tid == 0) partials[blockIdx.x] = tot;
}

extern "C" __global__ void scale_inplace_f32(float* __restrict__ x, float s, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] *= s;
}

// Add scalar bias[0] to every element of x[0..n] in-place
extern "C" __global__ void add_scalar_bias_f32(float* __restrict__ x, const float* __restrict__ bias, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] += bias[0];
}

// Deterministic partial sums of x[0..n] (for scalar bias backward)
extern "C" __global__ void sum_partial_f32(const float* __restrict__ x, float* __restrict__ partials, int n) {
    extern __shared__ float smem[];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + tid;
    float val = (i < n) ? x[i] : 0.0f;
    float tot = block_reduce_sum(val, smem);
    if (tid == 0) partials[blockIdx.x] = tot;
}

// Deterministic final reduce of partials[0..m] into out[0] += sum(partials)
extern "C" __global__ void reduce_add_scalar_f32(const float* __restrict__ partials, float* __restrict__ out, int m) {
    extern __shared__ float smem[];
    int tid = threadIdx.x;
    float acc = 0.0f;
    for (int i = tid; i < m; i += blockDim.x) acc += partials[i];
    float tot = block_reduce_sum(acc, smem);
    if (tid == 0) out[0] += tot;
}

extern "C" __global__ void embedding_fwd_f32(
    const float* __restrict__ table,
    const int* __restrict__ tokens,
    float* __restrict__ out,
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
        out[idx] = 0.0f;
    }
}

// Deterministic CSR-bucketed embedding backward (zero float atomics!)
// unique_ids[U], offsets[U+1], positions[N]
extern "C" __global__ void embedding_bwd_csr_f32(
    const float* __restrict__ dout,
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
            acc += dout[(size_t)row * D + d];
        }
        dtable[(size_t)tok * D + d] += acc;
    }
}

extern "C" __global__ void f32_to_bf16(const float* __restrict__ src, unsigned short* __restrict__ dst, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = f32_to_bf16_rn(src[i]);
}

extern "C" __global__ void bf16_to_f32(const unsigned short* __restrict__ src, float* __restrict__ dst, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = bf16_to_f32_rn(src[i]);
}

// KL divergence exit metric per token: KL(p_prev || p_curr) from logits [N, V]
extern "C" __global__ void kl_div_rows_f32(
    const float* __restrict__ logits_p,
    const float* __restrict__ logits_q,
    float* __restrict__ kl_out,
    int N,
    int V
) {
    extern __shared__ float smem[];
    int row = blockIdx.x;
    if (row >= N) return;
    int tid = threadIdx.x;
    const float* rp = logits_p + (size_t)row * V;
    const float* rq = logits_q + (size_t)row * V;

    float mp = -1e38f, mq = -1e38f;
    for (int v = tid; v < V; v += blockDim.x) {
        if (rp[v] > mp) mp = rp[v];
        if (rq[v] > mq) mq = rq[v];
    }
    smem[tid] = mp; __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) { if (tid < s && smem[tid+s] > smem[tid]) smem[tid] = smem[tid+s]; __syncthreads(); }
    mp = smem[0]; __syncthreads();

    smem[tid] = mq; __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) { if (tid < s && smem[tid+s] > smem[tid]) smem[tid] = smem[tid+s]; __syncthreads(); }
    mq = smem[0]; __syncthreads();

    float sp = 0.0f, sq = 0.0f;
    for (int v = tid; v < V; v += blockDim.x) {
        sp += expf(rp[v] - mp);
        sq += expf(rq[v] - mq);
    }
    sp = block_reduce_sum(sp, smem);
    sq = block_reduce_sum(sq, smem);
    float log_zp = mp + logf(sp);
    float log_zq = mq + logf(sq);

    float kl = 0.0f;
    for (int v = tid; v < V; v += blockDim.x) {
        float lp = rp[v] - log_zp;
        float lq = rq[v] - log_zq;
        float p = expf(lp);
        kl += p * (lp - lq);
    }
    float tot_kl = block_reduce_sum(kl, smem);
    if (tid == 0) kl_out[row] = tot_kl;
}

// 9. Tensor-Core Attention Layout & Causal Softmax kernels (zero atomics, deterministic!)
// Transpose [B, T, H_in, Dh] -> [B, H_out, T, Dh] (with GQA repeat when H_out > H_in)
extern "C" __global__ void bthd_to_bhtd_gqa_f32(
    const float* __restrict__ src,
    float* __restrict__ dst,
    int B,
    int T,
    int H_in,
    int H_out,
    int Dh
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)B * H_out * T * Dh;
    if (idx >= total) return;
    int d = (int)(idx % Dh);
    size_t rem = idx / Dh;
    int t = (int)(rem % T);
    rem /= T;
    int ho = (int)(rem % H_out);
    int b = (int)(rem / H_out);
    int group = H_out / H_in;
    int hi = ho / group;
    size_t src_idx = (((size_t)b * T + t) * H_in + hi) * Dh + d;
    dst[idx] = src[src_idx];
}

// Transpose [B, H, T, Dh] -> [B, T, H, Dh]
extern "C" __global__ void bhtd_to_bthd_f32(
    const float* __restrict__ src,
    float* __restrict__ dst,
    int B,
    int T,
    int H,
    int Dh
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)B * T * H * Dh;
    if (idx >= total) return;
    int d = (int)(idx % Dh);
    size_t rem = idx / Dh;
    int h = (int)(rem % H);
    rem /= H;
    int t = (int)(rem % T);
    int b = (int)(rem / T);
    size_t src_idx = (((size_t)b * H + h) * T + t) * Dh + d;
    dst[idx] = src[src_idx];
}

// Deterministic GQA reduce-sum [B, H_q, T, Dh] -> [B, T, H_kv, Dh] (zero atomics!)
extern "C" __global__ void bhtd_gqa_reduce_to_bthd_f32(
    const float* __restrict__ src,
    float* __restrict__ dst,
    int B,
    int T,
    int H_q,
    int H_kv,
    int Dh
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)B * T * H_kv * Dh;
    if (idx >= total) return;
    int d = (int)(idx % Dh);
    size_t rem = idx / Dh;
    int hkv = (int)(rem % H_kv);
    rem /= H_kv;
    int t = (int)(rem % T);
    int b = (int)(rem / T);
    int group = H_q / H_kv;
    float acc = 0.0f;
    for (int g = 0; g < group; ++g) {
        int hq = hkv * group + g;
        size_t src_idx = (((size_t)b * H_q + hq) * T + t) * Dh + d;
        acc += src[src_idx];
    }
    dst[idx] = acc;
}

// In-place scaled causal softmax over scores [BH, T, T]; outputs probs in-place + optional prefix_attn_mass[BH, T]
extern "C" __global__ void causal_softmax_fwd_f32(
    float* __restrict__ scores,
    float* __restrict__ prefix_attn_mass,
    int BH,
    int T,
    float scale,
    int causal,
    int prefix_len
) {
    extern __shared__ float smem[];
    int row_global = blockIdx.x;
    if (row_global >= BH * T) return;
    int i = row_global % T;
    int j_end = causal ? (i + 1) : T;
    int tid = threadIdx.x;
    float* row = scores + (size_t)row_global * T;

    float lmax = -1e38f;
    for (int j = tid; j < j_end; j += blockDim.x) {
        float v = row[j] * scale;
        if (v > lmax) lmax = v;
    }
    smem[tid] = lmax;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tid < s && smem[tid + s] > smem[tid]) smem[tid] = smem[tid + s];
        __syncthreads();
    }
    float rmax = smem[0];
    __syncthreads();

    float lsum = 0.0f;
    float psum = 0.0f;
    for (int j = tid; j < T; j += blockDim.x) {
        if (j < j_end) {
            float e = expf(row[j] * scale - rmax);
            row[j] = e;
            lsum += e;
            if (j < prefix_len) psum += e;
        } else {
            row[j] = 0.0f;
        }
    }
    float rsum = block_reduce_sum(lsum, smem);
    float inv_sum = 1.0f / rsum;
    for (int j = tid; j < j_end; j += blockDim.x) {
        row[j] *= inv_sum;
    }
    if (prefix_attn_mass != nullptr) {
        float ptot = block_reduce_sum(psum, smem);
        if (tid == 0) prefix_attn_mass[row_global] = ptot * inv_sum;
    }
}

// Softmax backward: given probs P[BH, T, T] and dP[BH, T, T], writes dS[BH, T, T] in-place into dP
extern "C" __global__ void causal_softmax_bwd_f32(
    const float* __restrict__ P,
    float* __restrict__ dP_to_dS,
    int BH,
    int T,
    float scale,
    int causal
) {
    extern __shared__ float smem[];
    int row_global = blockIdx.x;
    if (row_global >= BH * T) return;
    int i = row_global % T;
    int j_end = causal ? (i + 1) : T;
    int tid = threadIdx.x;
    const float* p_row = P + (size_t)row_global * T;
    float* dp_row = dP_to_dS + (size_t)row_global * T;

    float ldot = 0.0f;
    for (int j = tid; j < j_end; j += blockDim.x) {
        ldot += p_row[j] * dp_row[j];
    }
    float rdot = block_reduce_sum(ldot, smem);
    for (int j = tid; j < T; j += blockDim.x) {
        if (j < j_end) {
            dp_row[j] = p_row[j] * (dp_row[j] - rdot) * scale;
        } else {
            dp_row[j] = 0.0f;
        }
    }
}

// 10. RoPE with arbitrary position offset (FP32, for KV-cached prefill/decode)
extern "C" __global__ void rope_f32_offset(
    const float* __restrict__ x,
    float* __restrict__ y,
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
    float x0 = x[base + i];
    float x1 = x[base + i + half_d];
    y[base + i]          = x0 * c - x1 * s;
    y[base + i + half_d] = x0 * s + x1 * c;
}

// 11. Slice last token [B, T, D] -> [B, D] on GPU (FP32, zero D2H)
extern "C" __global__ void slice_last_token_f32(
    const float* __restrict__ src,
    float* __restrict__ dst,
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
"#;

/// Header-free NVRTC BF16 mixed-precision kernels (BF16 I/O, FP32 internal math & deterministic reductions).
/// Zero floating-point atomics; 100% deterministic across runs.
pub const BF16_KERNELS_CU: &str = r#"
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
    return smem[0];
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
    return smem[0];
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
"#;

/// Flash-style tiled online-softmax Causal GQA Attention (forward + deterministic zero-atomic backward).
/// Warp-cooperative subwarp-8 design:
///   blockDim.x = 256 = 32 rows x 8 lanes/row (8 warps/block -> high SM 8.6 occupancy).
///   Each lane holds only Dh/8 floats in registers (<= 16 regs for Dh<=128 -> ZERO local-memory spill!).
///   8-lane dot products use register-only __shfl_xor_sync.
///   100% deterministic, zero float atomics, zero O(T^2) VRAM.
pub const FLASH_ATTN_CU: &str = r#"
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
"#;

/// SM 8.6 BF16 Tensor-Core FlashAttention-2 (`Dh=64` fast path using `mma.sync.aligned.m16n8k16` + `ldmatrix`,
/// plus deterministic generic `Dh<=128` fallback, plus KV-cached `flash_decode_bf16_fwd` for decode & chunked prefill).
/// Zero O(T^2) VRAM, zero float atomics, 100% deterministic.
pub const FLASH_ATTN_BF16_CU: &str = r#"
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
"#;
