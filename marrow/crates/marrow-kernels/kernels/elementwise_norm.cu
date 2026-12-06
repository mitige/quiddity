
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
    float out = smem[0];
    __syncthreads();
    return out;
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
