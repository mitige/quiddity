/// Independent double-precision CPU reference implementations for every marrow kernel.
/// Used to verify forward outputs and finite-difference gradients (R01 gate: rel. err < 1e-2).

pub fn rmsnorm_fwd_cpu(x: &[f64], w: &[f64], n: usize, d: usize, eps: f64) -> Vec<f64> {
    let mut y = vec![0.0; n * d];
    for r in 0..n {
        let mut s = 0.0;
        for c in 0..d {
            let v = x[r * d + c];
            s += v * v;
        }
        let inv = (s / d as f64 + eps).sqrt().recip();
        for c in 0..d {
            y[r * d + c] = x[r * d + c] * inv * w[c];
        }
    }
    y
}

pub fn sandwich_res_rmsnorm_fwd_cpu(
    residual: &[f64],
    branch: &[f64],
    w: &[f64],
    n: usize,
    d: usize,
    scale: f64,
    eps: f64,
) -> Vec<f64> {
    let z: Vec<f64> = residual
        .iter()
        .zip(branch.iter())
        .map(|(&r, &b)| r + scale * b)
        .collect();
    rmsnorm_fwd_cpu(&z, w, n, d, eps)
}

pub fn rope_fwd_cpu(
    x: &[f64],
    b: usize,
    t: usize,
    h: usize,
    dh: usize,
    base_theta: f64,
) -> Vec<f64> {
    let mut y = vec![0.0; x.len()];
    let half = dh / 2;
    for bi in 0..b {
        for ti in 0..t {
            for hi in 0..h {
                let base = ((bi * t + ti) * h + hi) * dh;
                for i in 0..half {
                    let freq = 1.0 / base_theta.powf((2.0 * i as f64) / dh as f64);
                    let angle = ti as f64 * freq;
                    let c = angle.cos();
                    let s = angle.sin();
                    let x0 = x[base + i];
                    let x1 = x[base + i + half];
                    y[base + i] = x0 * c - x1 * s;
                    y[base + i + half] = x0 * s + x1 * c;
                }
            }
        }
    }
    y
}

pub fn swiglu_fwd_cpu(u: &[f64], v: &[f64]) -> Vec<f64> {
    u.iter()
        .zip(v.iter())
        .map(|(&uv, &vv)| {
            let sig = 1.0 / (1.0 + (-uv).exp());
            (uv * sig) * vv
        })
        .collect()
}

pub fn write_gate_fwd_cpu(
    x0: &[f64],
    h1: &[f64],
    z: &[f64],
    n: usize,
    d: usize,
    beta_dim: usize,
) -> Vec<f64> {
    let mut out = vec![0.0; n * d];
    for r in 0..n {
        for c in 0..d {
            let idx = r * d + c;
            let zv = if beta_dim == 1 { z[r] } else { z[idx] };
            let beta = 1.0 / (1.0 + (-zv).exp());
            out[idx] = x0[idx] + beta * (h1[idx] - x0[idx]);
        }
    }
    out
}

pub fn read_gate_blend_fwd_cpu(
    x: &[f64],
    ma: &[f64],
    mb: &[f64],
    gate: &[f64],
    wa: &[f64],
    wb: &[f64],
    n: usize,
    d: usize,
) -> Vec<f64> {
    let mut out = vec![0.0; n * d];
    for r in 0..n {
        for c in 0..d {
            let idx = r * d + c;
            let t = gate[c].tanh();
            out[idx] = x[idx] + t * (wa[c] * ma[idx] + wb[c] * mb[idx]);
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
pub fn attn_fwd_cpu(
    q: &[f64],
    k: &[f64],
    v: &[f64],
    b: usize,
    t: usize,
    hq: usize,
    hkv: usize,
    dh: usize,
    scale: f64,
    causal: bool,
) -> Vec<f64> {
    let mut o = vec![0.0; b * t * hq * dh];
    let group = hq / hkv;
    for bi in 0..b {
        for h in 0..hq {
            let hk = h / group;
            for i in 0..t {
                let j_end = if causal { i + 1 } else { t };
                let mut scores = vec![0.0; j_end];
                let mut mx = f64::NEG_INFINITY;
                for j in 0..j_end {
                    let mut dot = 0.0;
                    for d in 0..dh {
                        let qv = q[(((bi * t + i) * hq + h) * dh) + d];
                        let kv = k[(((bi * t + j) * hkv + hk) * dh) + d];
                        dot += qv * kv;
                    }
                    scores[j] = dot * scale;
                    if scores[j] > mx {
                        mx = scores[j];
                    }
                }
                let mut sum = 0.0;
                for s in &mut scores {
                    *s = (*s - mx).exp();
                    sum += *s;
                }
                for d in 0..dh {
                    let mut acc = 0.0;
                    for (j, &p) in scores.iter().enumerate() {
                        let vv = v[(((bi * t + j) * hkv + hk) * dh) + d];
                        acc += (p / sum) * vv;
                    }
                    o[(((bi * t + i) * hq + h) * dh) + d] = acc;
                }
            }
        }
    }
    o
}

pub fn ce_loss_cpu(logits: &[f64], targets: &[i32], c: usize, v: usize) -> f64 {
    let mut total = 0.0;
    for r in 0..c {
        let tgt = targets[r];
        if tgt < 0 || tgt as usize >= v {
            continue;
        }
        let row = &logits[r * v..(r + 1) * v];
        let mx = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let sum: f64 = row.iter().map(|&x| (x - mx).exp()).sum();
        let log_z = mx + sum.ln();
        total += log_z - row[tgt as usize];
    }
    total
}

pub fn lora_fwd_cpu(
    x: &[f64],
    a: &[f64],
    b: &[f64],
    n: usize,
    d_in: usize,
    r: usize,
    d_out: usize,
    scale: f64,
) -> Vec<f64> {
    // tmp[N, r] = x[N, d_in] @ a[d_in, r]
    let mut tmp = vec![0.0; n * r];
    for i in 0..n {
        for j in 0..r {
            let mut acc = 0.0;
            for k in 0..d_in {
                acc += x[i * d_in + k] * a[k * r + j];
            }
            tmp[i * r + j] = acc;
        }
    }
    // y[N, d_out] = scale * tmp[N, r] @ b[r, d_out]
    let mut y = vec![0.0; n * d_out];
    for i in 0..n {
        for j in 0..d_out {
            let mut acc = 0.0;
            for k in 0..r {
                acc += tmp[i * r + k] * b[k * d_out + j];
            }
            y[i * d_out + j] = scale * acc;
        }
    }
    y
}

#[allow(clippy::too_many_arguments)]
pub fn adamw_step_cpu(
    param: &mut [f64],
    grad: &[f64],
    m: &mut [f64],
    v: &mut [f64],
    lr: f64,
    beta1: f64,
    beta2: f64,
    eps: f64,
    weight_decay: f64,
    step: usize,
    grad_scale: f64,
) {
    let inv_bc1 = 1.0 / (1.0 - beta1.powi(step as i32));
    let inv_bc2 = 1.0 / (1.0 - beta2.powi(step as i32));
    for i in 0..param.len() {
        let g = grad[i] * grad_scale;
        m[i] = beta1 * m[i] + (1.0 - beta1) * g;
        v[i] = beta2 * v[i] + (1.0 - beta2) * g * g;
        let m_hat = m[i] * inv_bc1;
        let v_hat = v[i] * inv_bc2;
        param[i] = param[i] * (1.0 - lr * weight_decay) - lr * (m_hat / (v_hat.sqrt() + eps));
    }
}

pub fn embedding_fwd_cpu(table: &[f64], tokens: &[i32], d: usize, v: usize) -> Vec<f64> {
    let n = tokens.len();
    let mut out = vec![0.0; n * d];
    for (row, &tok) in tokens.iter().enumerate() {
        if tok >= 0 && (tok as usize) < v {
            let src = &table[tok as usize * d..(tok as usize + 1) * d];
            out[row * d..(row + 1) * d].copy_from_slice(src);
        }
    }
    out
}

pub fn rope_fwd_offset_cpu(
    x: &[f64],
    b: usize,
    t: usize,
    h: usize,
    dh: usize,
    base_theta: f64,
    pos_offset: usize,
) -> Vec<f64> {
    let mut y = vec![0.0; x.len()];
    let half = dh / 2;
    for bi in 0..b {
        for ti in 0..t {
            for hi in 0..h {
                let base = ((bi * t + ti) * h + hi) * dh;
                for i in 0..half {
                    let freq = 1.0 / base_theta.powf((2.0 * i as f64) / dh as f64);
                    let angle = (ti + pos_offset) as f64 * freq;
                    let c = angle.cos();
                    let s = angle.sin();
                    let x0 = x[base + i];
                    let x1 = x[base + i + half];
                    y[base + i] = x0 * c - x1 * s;
                    y[base + i + half] = x0 * s + x1 * c;
                }
            }
        }
    }
    y
}

#[allow(clippy::too_many_arguments)]
pub fn attn_fwd_offset_cpu(
    q: &[f64],
    k: &[f64],
    v: &[f64],
    b: usize,
    t_q: usize,
    t_kv: usize,
    hq: usize,
    hkv: usize,
    dh: usize,
    scale: f64,
    causal: bool,
    pos_offset: usize,
) -> Vec<f64> {
    let mut o = vec![0.0; b * t_q * hq * dh];
    let group = hq / hkv;
    for bi in 0..b {
        for h in 0..hq {
            let hk = h / group;
            for i in 0..t_q {
                let j_end = if causal {
                    (i + pos_offset + 1).min(t_kv)
                } else {
                    t_kv
                };
                let mut scores = vec![0.0; j_end];
                let mut mx = f64::NEG_INFINITY;
                for j in 0..j_end {
                    let mut dot = 0.0;
                    for d in 0..dh {
                        let qv = q[(((bi * t_q + i) * hq + h) * dh) + d];
                        let kv = k[(((bi * t_kv + j) * hkv + hk) * dh) + d];
                        dot += qv * kv;
                    }
                    scores[j] = dot * scale;
                    if scores[j] > mx {
                        mx = scores[j];
                    }
                }
                let mut sum = 0.0;
                for s in &mut scores {
                    *s = (*s - mx).exp();
                    sum += *s;
                }
                for d in 0..dh {
                    let mut acc = 0.0;
                    for (j, &p) in scores.iter().enumerate() {
                        let vv = v[(((bi * t_kv + j) * hkv + hk) * dh) + d];
                        acc += (p / sum) * vv;
                    }
                    o[(((bi * t_q + i) * hq + h) * dh) + d] = acc;
                }
            }
        }
    }
    o
}

/// Exact double-precision CPU attention forward + backward for full-tensor verification.
#[allow(clippy::too_many_arguments)]
pub fn attn_fwd_bwd_exact_cpu(
    q: &[f64],
    k: &[f64],
    v: &[f64],
    do_: &[f64],
    b: usize,
    t: usize,
    hq: usize,
    hkv: usize,
    dh: usize,
    scale: f64,
    causal: bool,
    pos_offset: usize,
) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
    let mut o = vec![0.0; b * t * hq * dh];
    let mut dq = vec![0.0; b * t * hq * dh];
    let mut dk = vec![0.0; b * t * hkv * dh];
    let mut dv = vec![0.0; b * t * hkv * dh];
    let group = hq / hkv;

    for bi in 0..b {
        for h in 0..hq {
            let hk = h / group;
            let mut probs = vec![0.0; t * t];
            for i in 0..t {
                let j_end = if causal {
                    (i + pos_offset + 1).min(t)
                } else {
                    t
                };
                let mut mx = f64::NEG_INFINITY;
                for j in 0..j_end {
                    let mut dot = 0.0;
                    for d in 0..dh {
                        dot += q[(((bi * t + i) * hq + h) * dh) + d]
                            * k[(((bi * t + j) * hkv + hk) * dh) + d];
                    }
                    let s = dot * scale;
                    probs[i * t + j] = s;
                    if s > mx {
                        mx = s;
                    }
                }
                let mut sum = 0.0;
                for j in 0..j_end {
                    let e = (probs[i * t + j] - mx).exp();
                    probs[i * t + j] = e;
                    sum += e;
                }
                for j in 0..j_end {
                    probs[i * t + j] /= sum;
                }
                for d in 0..dh {
                    let mut acc = 0.0;
                    for j in 0..j_end {
                        acc += probs[i * t + j] * v[(((bi * t + j) * hkv + hk) * dh) + d];
                    }
                    o[(((bi * t + i) * hq + h) * dh) + d] = acc;
                }
            }

            // Backward for head h
            for i in 0..t {
                let j_end = if causal {
                    (i + pos_offset + 1).min(t)
                } else {
                    t
                };
                let mut d_i = 0.0;
                for d in 0..dh {
                    d_i += do_[(((bi * t + i) * hq + h) * dh) + d]
                        * o[(((bi * t + i) * hq + h) * dh) + d];
                }
                for j in 0..j_end {
                    let p = probs[i * t + j];
                    let mut dp = 0.0;
                    for d in 0..dh {
                        dp += do_[(((bi * t + i) * hq + h) * dh) + d]
                            * v[(((bi * t + j) * hkv + hk) * dh) + d];
                    }
                    let ds = p * (dp - d_i) * scale;
                    for d in 0..dh {
                        let q_idx = (((bi * t + i) * hq + h) * dh) + d;
                        let kv_idx = (((bi * t + j) * hkv + hk) * dh) + d;
                        dv[kv_idx] += p * do_[q_idx];
                        dq[q_idx] += ds * k[kv_idx];
                        dk[kv_idx] += ds * q[q_idx];
                    }
                }
            }
        }
    }
    (o, dq, dk, dv)
}
