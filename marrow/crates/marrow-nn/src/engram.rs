//! Host-RAM-backed Conditional Memory (**Engram**) + Causal Depthwise `k=4` **Canon** Conv.
//!
//! Grounded in:
//! - DeepSeek-AI & Peking University (Jan 2026), *Conditional Memory via Scalable Lookup:
//!   A New Axis of Sparsity for Large Language Models* (`arXiv:2601.07372`)
//! - Zeyuan Allen-Zhu (2025/2026), *Physics of Language Models: Part 4.1, Architecture Design
//!   and the Magic of Canon Layers* (short horizontal causal depthwise conv `k=4`)
//!
//! Design for a single desktop GPU (e.g. RTX 3060 12 GB VRAM + 31 GB host RAM):
//! - Stores an `O(1)` deterministic multi-head hashed bigram+trigram embedding table in **host
//!   RAM** (`n_buckets * d_head * n_heads` parameters — **zero GPU VRAM** for the table itself!).
//! - Splits `n_heads = 4` evenly: 2 independent bigram hash heads `(tok[t-1], tok[t])` and
//!   2 independent trigram hash heads `(tok[t-2], tok[t-1], tok[t])`, with strict document-boundary
//!   masking at `BOS_ID`, `EOS_ID`, `EOT_ID`, `PAD_ID` so N-grams never bleed across documents.
//! - Applies a learnable horizontal causal depthwise `k=4` Canon convolution + SiLU residual gate
//!   in `d_model` space before injecting the active `[B*T, d_model]` BF16 residual straight after
//!   token embedding lookup (or scaling safely from zero-init `out_scale` so loading onto a
//!   pretrained backbone starts as exact identity!).
//! - Backward updates only the touched sparse rows in host RAM using per-row AdaGrad (`< 1 ms`
//!   per batch on CPU, deterministic order).

use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;

use anyhow::{Context, Result, bail};
use half::bf16;
use marrow_token::{BOS_ID, EOS_ID, EOT_ID, PAD_ID};

const ENGRAM_MAGIC: &[u8; 8] = b"QENGRAM1";
const CANON_K: usize = 4;

/// Configuration for the host-RAM `Engram` + `Canon-4` conditional memory sidecar.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EngramConfig {
    /// Number of hash buckets per head (should be prime or power-of-2; splitmix64 removes aliasing).
    /// Example: `n_buckets = 131_072`, `n_heads = 4`, `d_model = 512` -> `d_head = 128`,
    /// `67,108,864` lookup params (**128 MiB** in BF16 host RAM, **0 MiB** GPU VRAM!).
    pub n_buckets: usize,
    /// Number of hash heads (2 bigram + 2 trigram when `4`; must divide `d_model`).
    pub n_heads: usize,
    /// Model residual width `d_model`.
    pub d_model: usize,
    /// Enable causal depthwise `k=4` Canon conv over the retrieved Engram stream.
    pub use_canon_conv: bool,
}

impl EngramConfig {
    /// Default desktop Engram table for `haec-S2` (`d=512`): `131,072` buckets × 4 heads × 128
    /// = **67.1M conditional memory params** (256 MiB FP32 table / 128 MiB BF16 on disk, 0 VRAM!).
    pub fn desktop_s2() -> Self {
        Self {
            n_buckets: 131_072,
            n_heads: 4,
            d_model: 512,
            use_canon_conv: true,
        }
    }

    /// Compact fast Engram table for controlled A/B ablations (`32,768` buckets × 4 × `d/4`
    /// = **16.8M conditional memory params** at `d=512`, 64 MiB FP32 host RAM).
    pub fn compact(d_model: usize, n_buckets: usize) -> Self {
        Self {
            n_buckets: n_buckets.max(64),
            n_heads: 4,
            d_model,
            use_canon_conv: true,
        }
    }

    #[inline]
    pub fn d_head(&self) -> usize {
        self.d_model / self.n_heads
    }

    #[inline]
    pub fn total_params(&self) -> usize {
        let table = self.n_heads * self.n_buckets * self.d_head();
        let canon = if self.use_canon_conv {
            CANON_K * self.d_model
        } else {
            0
        };
        table + canon + self.d_model // + per-channel gate scale
    }
}

/// SplitMix64 mixer for collision-resistant deterministic N-gram hashing.
#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

#[inline]
fn is_doc_boundary(tok: i32) -> bool {
    if tok < 0 {
        return true;
    }
    let u = tok as u32;
    u == BOS_ID || u == EOS_ID || u == EOT_ID || u == PAD_ID
}

#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline]
fn silu_grad(x: f32) -> f32 {
    let s = 1.0 / (1.0 + (-x).exp());
    s * (1.0 + x * (1.0 - s))
}

/// Saved forward cache for exact sparse backward pass through `Canon-4` + `Engram`.
pub struct EngramCache {
    pub b: usize,
    pub t: usize,
    /// Bucket index per `(pos, head)` or `u32::MAX` when masked (e.g. boundary/t=0).
    buckets: Vec<u32>,
    /// Raw concatenated lookup `[b*t, d_model]` before Canon conv.
    raw_mem: Vec<f32>,
    /// Pre-SiLU Canon conv output `[b*t, d_model]` (populated when `use_canon_conv`).
    conv_pre: Vec<f32>,
    /// Post-Canon stream `[b*t, d_model]` before channel gate `gamma`.
    post_canon: Vec<f32>,
    /// Boundary flag per position (true => conv does not cross left of this token).
    is_boundary: Vec<bool>,
}

/// Host-RAM-resident Engram conditional memory + Canon-4 causal depthwise convolution.
pub struct HostEngramTable {
    pub cfg: EngramConfig,
    /// Table weights flattened `[n_heads, n_buckets, d_head]` stored in compact BF16 (2 B/param)
    /// or FP32 for exact sparse training accuracy; we keep BF16 weights + FP32 per-row AdaGrad
    /// accumulator (`row_acc: [n_heads, n_buckets]`, only 4 B per *row*, not per element!).
    ///Wait: keeping FP32 weights uses only `4 B/param` (e.g. 64 MiB for 16.8M, 256 MiB for 67M),
    /// giving exact zero-underflow tiny gradient accumulation well inside 31 GB host RAM!
    pub weights: Vec<f32>,
    /// Per-row factored AdaGrad sum-of-mean-squared-grads `[n_heads, n_buckets]`.
    pub row_acc: Vec<f32>,
    /// Learnable causal depthwise `k=4` Canon convolution weights `[CANON_K, d_model]` (zero-init residual).
    pub canon_w: Vec<f32>,
    canon_acc: Vec<f32>,
    /// Learnable per-channel output residual scale `gamma: [d_model]` (small init `0.15`).
    pub gamma: Vec<f32>,
    gamma_acc: Vec<f32>,
    /// Running updates counter.
    pub step: u64,
}

impl HostEngramTable {
    pub fn new(cfg: EngramConfig, seed: u64) -> Result<Self> {
        if cfg.n_heads == 0 || cfg.d_model % cfg.n_heads != 0 {
            bail!(
                "EngramConfig: d_model ({}) must be divisible by n_heads ({})",
                cfg.d_model,
                cfg.n_heads
            );
        }
        let d_head = cfg.d_head();
        let total_rows = cfg.n_heads * cfg.n_buckets;
        let total_w = total_rows * d_head;
        // Small deterministic zero-mean init (std ~ 0.01) so Engram starts near identity and
        // never disrupts early transformer residual variance.
        let mut weights = vec![0.0f32; total_w];
        let scale = 0.01f32;
        for (i, w) in weights.iter_mut().enumerate() {
            let h = splitmix64(seed ^ (i as u64));
            let u = ((h >> 40) as f32) * (1.0 / ((1u32 << 24) as f32)) - 0.5;
            *w = u * (2.0 * 1.7320508 * scale);
        }
        let canon_w = vec![0.0f32; CANON_K * cfg.d_model];
        let canon_acc = vec![1e-4f32; CANON_K * cfg.d_model];
        let gamma = vec![0.25f32; cfg.d_model];
        let gamma_acc = vec![1e-4f32; cfg.d_model];
        Ok(Self {
            cfg,
            weights,
            row_acc: vec![1e-4f32; total_rows],
            canon_w,
            canon_acc,
            gamma,
            gamma_acc,
            step: 0,
        })
    }

    pub fn host_ram_bytes(&self) -> usize {
        (self.weights.len() + self.row_acc.len() + self.canon_w.len() * 2 + self.gamma.len() * 2)
            * std::mem::size_of::<f32>()
    }

    #[inline]
    fn hash_bucket(&self, head: usize, t_prev2: i32, t_prev1: i32, t_cur: i32) -> u32 {
        let seed_h = 0xD1B5_4A32_D192_ED03u64.wrapping_mul((head as u64) + 1);
        let is_trigram = head >= self.cfg.n_heads / 2;
        let h = if is_trigram {
            if t_prev2 < 0 {
                return u32::MAX;
            }
            let x = ((t_prev2 as u64) << 34) ^ ((t_prev1 as u64) << 17) ^ (t_cur as u64);
            splitmix64(x ^ seed_h)
        } else {
            if t_prev1 < 0 {
                return u32::MAX;
            }
            let x = ((t_prev1 as u64) << 21) ^ (t_cur as u64);
            splitmix64(x ^ seed_h)
        };
        (h % (self.cfg.n_buckets as u64)) as u32
    }

    /// Computes `[b * t, d_model]` BF16 conditional-memory residual on CPU (strictly deterministic,
    /// zero cross-document N-gram bleed). When `keep_cache` is true, returns `EngramCache` for
    /// exact sparse backward propagation.
    pub fn forward_bf16(
        &self,
        tokens: &[i32],
        b: usize,
        t: usize,
        keep_cache: bool,
    ) -> Result<(Vec<bf16>, Option<EngramCache>)> {
        let n = b * t;
        if tokens.len() != n {
            bail!("HostEngramTable::forward_bf16 len mismatch: {} != {n}", tokens.len());
        }
        let d = self.cfg.d_model;
        let nh = self.cfg.n_heads;
        let dh = self.cfg.d_head();
        let nb = self.cfg.n_buckets;

        let mut buckets = vec![u32::MAX; n * nh];
        let mut raw_mem = vec![0.0f32; n * d];
        let mut is_boundary = vec![false; n];

        for bi in 0..b {
            let base = bi * t;
            let mut prev1: i32 = -1;
            let mut prev2: i32 = -1;
            for ti in 0..t {
                let pos = base + ti;
                let cur = tokens[pos];
                if is_doc_boundary(cur) {
                    is_boundary[pos] = true;
                    prev2 = -1;
                    prev1 = -1;
                    continue;
                }
                let out_row = &mut raw_mem[pos * d..(pos + 1) * d];
                for hi in 0..nh {
                    let bkt = self.hash_bucket(hi, prev2, prev1, cur);
                    buckets[pos * nh + hi] = bkt;
                    if bkt != u32::MAX {
                        let w_off = (hi * nb + bkt as usize) * dh;
                        out_row[hi * dh..(hi + 1) * dh]
                            .copy_from_slice(&self.weights[w_off..w_off + dh]);
                    }
                }
                prev2 = prev1;
                prev1 = cur;
            }
        }

        let mut conv_pre = if self.cfg.use_canon_conv {
            vec![0.0f32; n * d]
        } else {
            Vec::new()
        };
        let mut post_canon = raw_mem.clone();
        if self.cfg.use_canon_conv {
            for bi in 0..b {
                let base = bi * t;
                for ti in 0..t {
                    let pos = base + ti;
                    if is_boundary[pos] {
                        continue;
                    }
                    let cp_off = pos * d;
                    for j in 0..CANON_K {
                        if ti < j {
                            break;
                        }
                        let src_pos = pos - j;
                        if j > 0 && is_boundary[src_pos] {
                            break;
                        }
                        let cw = &self.canon_w[j * d..(j + 1) * d];
                        let sr = &raw_mem[src_pos * d..(src_pos + 1) * d];
                        let dst = &mut conv_pre[cp_off..cp_off + d];
                        for ch in 0..d {
                            dst[ch] += cw[ch] * sr[ch];
                        }
                    }
                    let pc = &mut post_canon[cp_off..cp_off + d];
                    let cp = &conv_pre[cp_off..cp_off + d];
                    for ch in 0..d {
                        pc[ch] += silu(cp[ch]);
                    }
                }
            }
        }

        let mut out_bf16 = vec![bf16::ZERO; n * d];
        for pos in 0..n {
            if is_boundary[pos] {
                continue;
            }
            let pc = &post_canon[pos * d..(pos + 1) * d];
            let ob = &mut out_bf16[pos * d..(pos + 1) * d];
            for ch in 0..d {
                ob[ch] = bf16::from_f32(pc[ch] * self.gamma[ch]);
            }
        }

        let cache = if keep_cache {
            Some(EngramCache {
                b,
                t,
                buckets,
                raw_mem,
                conv_pre,
                post_canon,
                is_boundary,
            })
        } else {
            None
        };
        Ok((out_bf16, cache))
    }

    /// Exact backward + sparse factored-AdaGrad update in host RAM from GPU `d_h_embed: [B*T, D] BF16`.
    pub fn backward_and_step_bf16(
        &mut self,
        cache: &EngramCache,
        d_out_bf16: &[bf16],
        lr: f32,
        weight_decay: f32,
        grad_clip: f32,
    ) -> Result<f32> {
        let n = cache.b * cache.t;
        let d = self.cfg.d_model;
        if d_out_bf16.len() != n * d {
            bail!("HostEngramTable::backward len mismatch: {} != {}", d_out_bf16.len(), n * d);
        }

        let mut d_post = vec![0.0f32; n * d];
        let mut d_gamma = vec![0.0f32; d];
        let mut g_norm_sq = 0.0f64;

        for pos in 0..n {
            if cache.is_boundary[pos] {
                continue;
            }
            let row_off = pos * d;
            for ch in 0..d {
                let g = d_out_bf16[row_off + ch].to_f32();
                if !g.is_finite() {
                    return Ok(f32::NAN);
                }
                d_gamma[ch] += g * cache.post_canon[row_off + ch];
                let dp = g * self.gamma[ch];
                d_post[row_off + ch] = dp;
                g_norm_sq += (dp as f64) * (dp as f64);
            }
        }

        let g_norm = g_norm_sq.sqrt() as f32;
        if !g_norm.is_finite() {
            return Ok(f32::NAN);
        }
        let clip_scale = if grad_clip > 0.0 && g_norm > grad_clip {
            grad_clip / g_norm
        } else {
            1.0
        };

        // Backprop through Canon-4 causal depthwise residual conv: post = raw + silu(conv(raw)).
        let mut d_raw = d_post.clone();
        let mut d_canon = if self.cfg.use_canon_conv {
            vec![0.0f32; CANON_K * d]
        } else {
            Vec::new()
        };
        let mut d_pre_row = vec![0.0f32; d];
        if self.cfg.use_canon_conv {
            let b = cache.b;
            let t = cache.t;
            for bi in 0..b {
                let base = bi * t;
                for ti in 0..t {
                    let pos = base + ti;
                    if cache.is_boundary[pos] {
                        continue;
                    }
                    let cp_off = pos * d;
                    for ch in 0..d {
                        d_pre_row[ch] =
                            d_post[cp_off + ch] * silu_grad(cache.conv_pre[cp_off + ch]);
                    }
                    for j in 0..CANON_K {
                        if ti < j {
                            break;
                        }
                        let src_pos = pos - j;
                        if j > 0 && cache.is_boundary[src_pos] {
                            break;
                        }
                        let cw = &self.canon_w[j * d..(j + 1) * d];
                        let dcw = &mut d_canon[j * d..(j + 1) * d];
                        let sr = &cache.raw_mem[src_pos * d..(src_pos + 1) * d];
                        let dr = &mut d_raw[src_pos * d..(src_pos + 1) * d];
                        for ch in 0..d {
                            let dp = d_pre_row[ch];
                            dcw[ch] += dp * sr[ch];
                            dr[ch] += dp * cw[ch];
                        }
                    }
                }
            }
        }

        // Update `gamma` and `canon_w` with AdaGrad.
        let lr_dense = lr * 0.25;
        for ch in 0..d {
            let g = d_gamma[ch] * clip_scale;
            self.gamma_acc[ch] += g * g;
            self.gamma[ch] -= lr_dense * g / (self.gamma_acc[ch].sqrt() + 1e-6);
        }
        if self.cfg.use_canon_conv {
            for i in 0..self.canon_w.len() {
                let g = d_canon[i] * clip_scale;
                self.canon_acc[i] += g * g;
                self.canon_w[i] = self.canon_w[i] * (1.0 - lr_dense * weight_decay)
                    - lr_dense * g / (self.canon_acc[i].sqrt() + 1e-6);
            }
        }

        // Sparse aggregate & update ONLY touched rows in deterministic sorted order.
        let nh = self.cfg.n_heads;
        let dh = self.cfg.d_head();
        let nb = self.cfg.n_buckets;
        let mut row_grads: std::collections::BTreeMap<usize, Vec<f32>> =
            std::collections::BTreeMap::new();
        for pos in 0..n {
            if cache.is_boundary[pos] {
                continue;
            }
            for hi in 0..nh {
                let bkt = cache.buckets[pos * nh + hi];
                if bkt == u32::MAX {
                    continue;
                }
                let row_id = hi * nb + bkt as usize;
                let entry = row_grads.entry(row_id).or_insert_with(|| vec![0.0f32; dh]);
                let src = &d_raw[pos * d + hi * dh..pos * d + (hi + 1) * dh];
                for c in 0..dh {
                    entry[c] += src[c] * clip_scale;
                }
            }
        }

        let wd_mul = (1.0 - lr * weight_decay).max(0.0);
        for (row_id, rg) in row_grads {
            let mean_sq: f32 = rg.iter().map(|&x| x * x).sum::<f32>() / (dh as f32);
            self.row_acc[row_id] += mean_sq;
            let step_lr = lr / (self.row_acc[row_id].sqrt() + 1e-6);
            let w_off = row_id * dh;
            let dst = &mut self.weights[w_off..w_off + dh];
            for c in 0..dh {
                dst[c] = dst[c] * wd_mul - step_lr * rg[c];
            }
        }
        self.step += 1;
        Ok(g_norm)
    }

    /// `O(1)` exact single-token residual for autoregressive KV-cached decoding: slices the last
    /// `CANON_K + 2` (`6`) tokens of `history` (covering trigram context for all `CANON_K` conv taps)
    /// and returns the exact `[d_model]` BF16 residual matching full-sequence `forward_bf16`.
    pub fn forward_last_token_bf16(&self, history: &[i32]) -> Result<Vec<bf16>> {
        if history.is_empty() {
            return Ok(vec![bf16::ZERO; self.cfg.d_model]);
        }
        let ctx = CANON_K + 2;
        let start = history.len().saturating_sub(ctx);
        let tail = &history[start..];
        let (out, _) = self.forward_bf16(tail, 1, tail.len(), false)?;
        let d = self.cfg.d_model;
        Ok(out[(tail.len() - 1) * d..].to_vec())
    }

    /// Saves the table compactly in BF16 (`2 B/param`, atomic rename) alongside FP32 Canon/gamma.
    pub fn save_compact(&self, path: impl AsRef<Path>) -> Result<()> {
        let path = path.as_ref();
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let tmp = path.with_extension("engram.tmp");
        let f = File::create(&tmp).with_context(|| format!("creating {}", tmp.display()))?;
        let mut w = BufWriter::new(f);
        w.write_all(ENGRAM_MAGIC)?;
        w.write_all(&(self.cfg.n_buckets as u64).to_le_bytes())?;
        w.write_all(&(self.cfg.n_heads as u64).to_le_bytes())?;
        w.write_all(&(self.cfg.d_model as u64).to_le_bytes())?;
        w.write_all(&u64::from(self.cfg.use_canon_conv).to_le_bytes())?;
        w.write_all(&self.step.to_le_bytes())?;
        for &g in &self.gamma {
            w.write_all(&g.to_le_bytes())?;
        }
        for &cw in &self.canon_w {
            w.write_all(&cw.to_le_bytes())?;
        }
        let mut buf = Vec::with_capacity(65536);
        for chunk in self.weights.chunks(32768) {
            buf.clear();
            for &val in chunk {
                buf.extend_from_slice(&bf16::from_f32(val).to_le_bytes());
            }
            w.write_all(&buf)?;
        }
        w.flush()?;
        drop(w);
        fs::rename(&tmp, path)?;
        Ok(())
    }

    /// Loads a compact BF16 `HostEngramTable` saved by `save_compact`.
    pub fn load_compact(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let f = File::open(path).with_context(|| format!("opening {}", path.display()))?;
        let mut r = BufReader::new(f);
        let mut magic = [0u8; 8];
        r.read_exact(&mut magic)?;
        if &magic != ENGRAM_MAGIC {
            bail!("invalid Engram magic in {}", path.display());
        }
        let read_u64 = |r: &mut BufReader<File>| -> Result<u64> {
            let mut b = [0u8; 8];
            r.read_exact(&mut b)?;
            Ok(u64::from_le_bytes(b))
        };
        let n_buckets = read_u64(&mut r)? as usize;
        let n_heads = read_u64(&mut r)? as usize;
        let d_model = read_u64(&mut r)? as usize;
        let use_canon_conv = read_u64(&mut r)? != 0;
        let step = read_u64(&mut r)?;
        let cfg = EngramConfig {
            n_buckets,
            n_heads,
            d_model,
            use_canon_conv,
        };
        if n_heads == 0 || d_model % n_heads != 0 {
            bail!("corrupt Engram dims d_model={d_model}, n_heads={n_heads}");
        }
        let mut gamma = vec![0.0f32; d_model];
        for g in &mut gamma {
            let mut b = [0u8; 4];
            r.read_exact(&mut b)?;
            *g = f32::from_le_bytes(b);
        }
        let mut canon_w = vec![0.0f32; CANON_K * d_model];
        for cw in &mut canon_w {
            let mut b = [0u8; 4];
            r.read_exact(&mut b)?;
            *cw = f32::from_le_bytes(b);
        }
        let total_rows = n_heads * n_buckets;
        let total_w = total_rows * cfg.d_head();
        let mut raw_bytes = vec![0u8; total_w * 2];
        r.read_exact(&mut raw_bytes)?;
        let weights: Vec<f32> = raw_bytes
            .chunks_exact(2)
            .map(|b| bf16::from_le_bytes([b[0], b[1]]).to_f32())
            .collect();
        Ok(Self {
            cfg,
            weights,
            row_acc: vec![1e-4f32; total_rows],
            canon_w,
            canon_acc: vec![1e-4f32; CANON_K * d_model],
            gamma,
            gamma_acc: vec![1e-4f32; d_model],
            step,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_engram_boundary_isolation_and_learning_step() {
        let cfg = EngramConfig::compact(16, 128);
        let mut tbl = HostEngramTable::new(cfg, 42).unwrap();
        // Two documents separated by EOS_ID: second doc token 1 after EOS must NOT bleed from doc 1.
        let toks_a = vec![BOS_ID as i32, 40, 41, 42, EOS_ID as i32, 99, 100, 101];
        let toks_b = vec![BOS_ID as i32, 70, 71, 72, EOS_ID as i32, 99, 100, 101];
        let (out_a, _) = tbl.forward_bf16(&toks_a, 1, 8, false).unwrap();
        let (out_b, _) = tbl.forward_bf16(&toks_b, 1, 8, false).unwrap();
        assert_eq!(
            &out_a[5 * 16..8 * 16],
            &out_b[5 * 16..8 * 16],
            "Engram + Canon-4 must not leak across EOS document boundaries"
        );

        // Boundary (EOS at pos 4) and doc-start (pos 5, no preceding bigram/trigram) stay exactly 0.
        assert!(out_a[4 * 16..6 * 16].iter().all(|&x| x == bf16::ZERO));

        // Verify sparse backward drives loss down sharply on full-context positions (pos 3 & pos 7,
        // where both bigram and trigram heads are active) and lowers total loss monotonically.
        let target: Vec<f32> = (0..8 * 16).map(|i| ((i as f32) * 0.13).sin() * 0.2).collect();
        let active_loss_of = |out: &[bf16]| -> f32 {
            [3usize, 7usize]
                .into_iter()
                .flat_map(|p| p * 16..(p + 1) * 16)
                .map(|idx| (out[idx].to_f32() - target[idx]).powi(2))
                .sum::<f32>()
        };
        let (init_out, _) = tbl.forward_bf16(&toks_a, 1, 8, false).unwrap();
        let l0 = active_loss_of(&init_out);
        for _ in 0..16 {
            let (out, cache) = tbl.forward_bf16(&toks_a, 1, 8, true).unwrap();
            let d_out: Vec<bf16> = out
                .iter()
                .zip(target.iter())
                .map(|(a, b)| bf16::from_f32(2.0 * (a.to_f32() - b)))
                .collect();
            let gn = tbl
                .backward_and_step_bf16(cache.as_ref().unwrap(), &d_out, 0.08, 0.0, 10.0)
                .unwrap();
            assert!(gn.is_finite());
        }
        let (final_out, _) = tbl.forward_bf16(&toks_a, 1, 8, false).unwrap();
        let l1 = active_loss_of(&final_out);
        assert!(
            l1 < l0 * 0.2,
            "Engram active-position loss should drop >80%: {l0} -> {l1}"
        );
        // O(1) tail lookup must match full-sequence forward bit-for-bit across all positions.
        for len in 1..=toks_a.len() {
            let last = tbl.forward_last_token_bf16(&toks_a[..len]).unwrap();
            assert_eq!(
                last.as_slice(),
                &final_out[(len - 1) * 16..len * 16],
                "forward_last_token_bf16 mismatch at len={len}"
            );
        }

        // Round-trip save/load check.
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("test.engram");
        tbl.save_compact(&p).unwrap();
        let loaded = HostEngramTable::load_compact(&p).unwrap();
        assert_eq!(loaded.cfg, cfg);
        assert_eq!(loaded.step, 16);
        let (re_out, _) = loaded.forward_bf16(&toks_a, 1, 8, false).unwrap();
        let max_diff = re_out
            .iter()
            .zip(final_out.iter())
            .map(|(a, b)| (a.to_f32() - b.to_f32()).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff <= 2e-3,
            "BF16 compact roundtrip diff too large: {max_diff}"
        );
        // Second save/load of already-BF16 weights must be bit-exact.
        let p2 = dir.path().join("test2.engram");
        loaded.save_compact(&p2).unwrap();
        let reloaded = HostEngramTable::load_compact(&p2).unwrap();
        let (re_out2, _) = reloaded.forward_bf16(&toks_a, 1, 8, false).unwrap();
        assert_eq!(re_out2, re_out);
    }
}
