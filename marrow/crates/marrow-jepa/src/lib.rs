//! marrow-jepa — 256-d Joint-Embedding Predictive Architecture (JEPA) World Encoder
//! trained strictly on deterministic `nursery` scene transitions (R08 / Gestation).
//!
//! Architecture:
//! - Online Context Encoder `E_theta`: 256 -> 384 (SiLU) -> 256 (L2/RMS-normalized)
//! - EMA Target Encoder `E_bar`: exponential moving average of `E_theta` (tau = 0.985)
//! - Action-Conditioned Predictor `P_phi`: (256 + 16 action one-hot) -> 384 (SiLU) -> 256
//! - Objective: cosine/L2 latent prediction loss `||P_phi(E_theta(s_t), a_t) - sg(E_bar(s_{t+1}))||^2`
//!   + VICReg variance floor (prevents representation collapse without pixel/token reconstruction).

use anyhow::Result;
use nursery::{JepaTransition, SceneGraph, encode_scene_obs};
use rand::{Rng, SeedableRng};
use rand_xoshiro::Xoshiro256PlusPlus;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::path::Path;

pub const OBS_DIM: usize = 256;
pub const HIDDEN_DIM: usize = 384;
pub const LATENT_DIM: usize = 256;
pub const ACTION_DIM: usize = 16;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JepaMetrics {
    pub steps: usize,
    pub train_pred_mse: f64,
    pub val_pred_mse: f64,
    pub val_pred_cosine: f64,
    pub val_retrieval_top1: f64,
    pub val_retrieval_top5: f64,
    pub latent_std_min: f64,
    pub latent_std_mean: f64,
    pub weights_sha256: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorldEncoderJepa {
    // Online encoder: OBS_DIM -> HIDDEN_DIM -> LATENT_DIM
    pub enc_w1: Vec<f32>,
    pub enc_b1: Vec<f32>,
    pub enc_w2: Vec<f32>,
    pub enc_b2: Vec<f32>,
    // EMA target encoder
    pub tgt_w1: Vec<f32>,
    pub tgt_b1: Vec<f32>,
    pub tgt_w2: Vec<f32>,
    pub tgt_b2: Vec<f32>,
    // Predictor: (LATENT_DIM + ACTION_DIM) -> HIDDEN_DIM -> LATENT_DIM
    pub pred_w1: Vec<f32>,
    pub pred_b1: Vec<f32>,
    pub pred_w2: Vec<f32>,
    pub pred_b2: Vec<f32>,
}

impl WorldEncoderJepa {
    pub fn new(seed: u64) -> Self {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
        let enc_w1 = init_mat(
            &mut rng,
            HIDDEN_DIM * OBS_DIM,
            (2.0 / OBS_DIM as f32).sqrt(),
        );
        let enc_b1 = vec![0.0; HIDDEN_DIM];
        let enc_w2 = init_mat(
            &mut rng,
            LATENT_DIM * HIDDEN_DIM,
            (1.0 / HIDDEN_DIM as f32).sqrt(),
        );
        let enc_b2 = vec![0.0; LATENT_DIM];

        let p_in = LATENT_DIM + ACTION_DIM;
        let pred_w1 = init_mat(&mut rng, HIDDEN_DIM * p_in, (2.0 / p_in as f32).sqrt());
        let pred_b1 = vec![0.0; HIDDEN_DIM];
        let pred_w2 = init_mat(
            &mut rng,
            LATENT_DIM * HIDDEN_DIM,
            (1.0 / HIDDEN_DIM as f32).sqrt(),
        );
        let pred_b2 = vec![0.0; LATENT_DIM];

        Self {
            tgt_w1: enc_w1.clone(),
            tgt_b1: enc_b1.clone(),
            tgt_w2: enc_w2.clone(),
            tgt_b2: enc_b2.clone(),
            enc_w1,
            enc_b1,
            enc_w2,
            enc_b2,
            pred_w1,
            pred_b1,
            pred_w2,
            pred_b2,
        }
    }

    pub fn num_params(&self) -> usize {
        self.enc_w1.len()
            + self.enc_b1.len()
            + self.enc_w2.len()
            + self.enc_b2.len()
            + self.pred_w1.len()
            + self.pred_b1.len()
            + self.pred_w2.len()
            + self.pred_b2.len()
    }

    pub fn encode_scene(&self, scene: &SceneGraph) -> [f32; LATENT_DIM] {
        let obs = encode_scene_obs(scene);
        self.encode_obs(&obs)
    }

    pub fn encode_obs(&self, obs: &[f32]) -> [f32; LATENT_DIM] {
        let (_pre, _h, z, _inv_norm) =
            forward_encoder(obs, &self.enc_w1, &self.enc_b1, &self.enc_w2, &self.enc_b2);
        z
    }

    fn encode_target(&self, obs: &[f32]) -> [f32; LATENT_DIM] {
        let (_pre, _h, z, _inv_norm) =
            forward_encoder(obs, &self.tgt_w1, &self.tgt_b1, &self.tgt_w2, &self.tgt_b2);
        z
    }

    pub fn predict_next(&self, z_t: &[f32; LATENT_DIM], action_id: usize) -> [f32; LATENT_DIM] {
        let (_pin, _pre, _h, z_hat, _inv) = forward_predictor(
            z_t,
            action_id,
            &self.pred_w1,
            &self.pred_b1,
            &self.pred_w2,
            &self.pred_b2,
        );
        z_hat
    }

    /// Train the JEPA encoder & predictor on nursery transitions with mini-batch SGD + momentum + EMA target.
    pub fn train(
        &mut self,
        train_data: &[JepaTransition],
        val_data: &[JepaTransition],
        epochs: usize,
        batch_size: usize,
        lr: f32,
        seed: u64,
    ) -> JepaMetrics {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
        let p_in = LATENT_DIM + ACTION_DIM;
        let mut g_ew1 = vec![0.0f32; self.enc_w1.len()];
        let mut g_eb1 = vec![0.0f32; self.enc_b1.len()];
        let mut g_ew2 = vec![0.0f32; self.enc_w2.len()];
        let mut g_eb2 = vec![0.0f32; self.enc_b2.len()];
        let mut g_pw1 = vec![0.0f32; self.pred_w1.len()];
        let mut g_pb1 = vec![0.0f32; self.pred_b1.len()];
        let mut g_pw2 = vec![0.0f32; self.pred_w2.len()];
        let mut g_pb2 = vec![0.0f32; self.pred_b2.len()];

        let mut order: Vec<usize> = (0..train_data.len()).collect();
        let mut total_steps = 0usize;
        let mut last_train_mse = 0.0f64;

        for ep in 0..epochs {
            // Deterministic Fisher-Yates shuffle
            for i in (1..order.len()).rev() {
                let j = rng.gen_range(0..=i);
                order.swap(i, j);
            }
            let cur_lr = lr * (0.15 + 0.85 * (1.0 - ep as f32 / epochs.max(1) as f32));

            for chunk in order.chunks(batch_size.max(1)) {
                g_ew1.fill(0.0);
                g_eb1.fill(0.0);
                g_ew2.fill(0.0);
                g_eb2.fill(0.0);
                g_pw1.fill(0.0);
                g_pb1.fill(0.0);
                g_pw2.fill(0.0);
                g_pb2.fill(0.0);

                let bs = chunk.len() as f32;
                let mut batch_zs: Vec<[f32; LATENT_DIM]> = Vec::with_capacity(chunk.len());
                let mut batch_caches = Vec::with_capacity(chunk.len());
                let mut batch_mse = 0.0f64;

                for &idx in chunk {
                    let tr = &train_data[idx];
                    let (e_pre, e_h, z_t, e_inv) = forward_encoder(
                        &tr.obs_t,
                        &self.enc_w1,
                        &self.enc_b1,
                        &self.enc_w2,
                        &self.enc_b2,
                    );
                    let z_next_tgt = self.encode_target(&tr.obs_t1);
                    let (p_x, p_pre, p_h, z_hat, p_inv) = forward_predictor(
                        &z_t,
                        tr.action_id as usize,
                        &self.pred_w1,
                        &self.pred_b1,
                        &self.pred_w2,
                        &self.pred_b2,
                    );
                    let mut mse = 0.0f64;
                    for d in 0..LATENT_DIM {
                        let diff = z_hat[d] - z_next_tgt[d];
                        mse += (diff * diff) as f64;
                    }
                    batch_mse += mse / LATENT_DIM as f64;
                    batch_zs.push(z_t);
                    batch_caches.push((
                        idx, e_pre, e_h, z_t, e_inv, z_next_tgt, p_x, p_pre, p_h, z_hat, p_inv,
                    ));
                }

                // Compute batch mean & std for VICReg variance hinge (prevents collapse!)
                let mut mean_z = [0.0f32; LATENT_DIM];
                for z in &batch_zs {
                    for d in 0..LATENT_DIM {
                        mean_z[d] += z[d] / bs;
                    }
                }
                let mut std_z = [0.0f32; LATENT_DIM];
                for z in &batch_zs {
                    for d in 0..LATENT_DIM {
                        let diff = z[d] - mean_z[d];
                        std_z[d] += (diff * diff) / bs;
                    }
                }
                for d in 0..LATENT_DIM {
                    std_z[d] = (std_z[d] + 1e-5).sqrt();
                }
                let target_std = (1.0 / (LATENT_DIM as f32).sqrt()) * 0.9;
                let vic_weight = 0.15f32;

                // Backward pass across batch
                for (
                    bi,
                    (idx, e_pre, e_h, z_t, e_inv, z_next_tgt, p_x, p_pre, p_h, z_hat, p_inv),
                ) in batch_caches.into_iter().enumerate()
                {
                    let tr = &train_data[idx];
                    // dL/dz_hat (MSE on unit-norm latents)
                    let mut dz_hat = [0.0f32; LATENT_DIM];
                    let scale = 2.0 / bs;
                    for d in 0..LATENT_DIM {
                        dz_hat[d] = scale * (z_hat[d] - z_next_tgt[d]);
                    }
                    // Backprop through L2 norm of z_hat: z_hat = raw * p_inv
                    let dot_p: f32 = (0..LATENT_DIM).map(|d| dz_hat[d] * z_hat[d]).sum();
                    let mut dp_out = [0.0f32; LATENT_DIM];
                    for d in 0..LATENT_DIM {
                        dp_out[d] = (dz_hat[d] - z_hat[d] * dot_p) * p_inv;
                    }
                    // Predictor layer 2 backward
                    let mut dp_h = [0.0f32; HIDDEN_DIM];
                    for o in 0..LATENT_DIM {
                        let go = dp_out[o];
                        g_pb2[o] += go;
                        let base = o * HIDDEN_DIM;
                        for j in 0..HIDDEN_DIM {
                            g_pw2[base + j] += go * p_h[j];
                            dp_h[j] += go * self.pred_w2[base + j];
                        }
                    }
                    // SiLU backward on p_pre
                    let mut dp_pre = [0.0f32; HIDDEN_DIM];
                    for j in 0..HIDDEN_DIM {
                        dp_pre[j] = dp_h[j] * silu_deriv(p_pre[j]);
                    }
                    // Predictor layer 1 backward -> accumulates into dz_t
                    let mut dz_t = [0.0f32; LATENT_DIM];
                    for j in 0..HIDDEN_DIM {
                        let gj = dp_pre[j];
                        g_pb1[j] += gj;
                        let base = j * p_in;
                        for k in 0..p_in {
                            g_pw1[base + k] += gj * p_x[k];
                        }
                        for k in 0..LATENT_DIM {
                            dz_t[k] += gj * self.pred_w1[base + k];
                        }
                    }

                    // VICReg variance gradient on z_t
                    for d in 0..LATENT_DIM {
                        if std_z[d] < target_std {
                            let d_var =
                                -vic_weight * (batch_zs[bi][d] - mean_z[d]) / (bs * std_z[d]);
                            dz_t[d] += d_var;
                        }
                    }

                    // Backprop through L2 norm of z_t
                    let dot_e: f32 = (0..LATENT_DIM).map(|d| dz_t[d] * z_t[d]).sum();
                    let mut de_out = [0.0f32; LATENT_DIM];
                    for d in 0..LATENT_DIM {
                        de_out[d] = (dz_t[d] - z_t[d] * dot_e) * e_inv;
                    }
                    // Encoder layer 2 backward
                    let mut de_h = [0.0f32; HIDDEN_DIM];
                    for o in 0..LATENT_DIM {
                        let go = de_out[o];
                        g_eb2[o] += go;
                        let base = o * HIDDEN_DIM;
                        for j in 0..HIDDEN_DIM {
                            g_ew2[base + j] += go * e_h[j];
                            de_h[j] += go * self.enc_w2[base + j];
                        }
                    }
                    let mut de_pre = [0.0f32; HIDDEN_DIM];
                    for j in 0..HIDDEN_DIM {
                        de_pre[j] = de_h[j] * silu_deriv(e_pre[j]);
                    }
                    for j in 0..HIDDEN_DIM {
                        let gj = de_pre[j];
                        g_eb1[j] += gj;
                        let base = j * OBS_DIM;
                        for k in 0..OBS_DIM {
                            g_ew1[base + k] += gj * tr.obs_t[k];
                        }
                    }
                }

                // Clipped SGD + weight decay update
                apply_sgd(&mut self.enc_w1, &g_ew1, cur_lr, 1e-4);
                apply_sgd(&mut self.enc_b1, &g_eb1, cur_lr, 0.0);
                apply_sgd(&mut self.enc_w2, &g_ew2, cur_lr, 1e-4);
                apply_sgd(&mut self.enc_b2, &g_eb2, cur_lr, 0.0);
                apply_sgd(&mut self.pred_w1, &g_pw1, cur_lr, 1e-4);
                apply_sgd(&mut self.pred_b1, &g_pb1, cur_lr, 0.0);
                apply_sgd(&mut self.pred_w2, &g_pw2, cur_lr, 1e-4);
                apply_sgd(&mut self.pred_b2, &g_pb2, cur_lr, 0.0);

                // EMA target encoder update (tau = 0.985)
                ema_update(&mut self.tgt_w1, &self.enc_w1, 0.985);
                ema_update(&mut self.tgt_b1, &self.enc_b1, 0.985);
                ema_update(&mut self.tgt_w2, &self.enc_w2, 0.985);
                ema_update(&mut self.tgt_b2, &self.enc_b2, 0.985);

                last_train_mse = batch_mse / bs as f64;
                total_steps += 1;
            }
        }

        self.evaluate(val_data, total_steps, last_train_mse)
    }

    pub fn evaluate(
        &self,
        val_data: &[JepaTransition],
        steps: usize,
        train_mse: f64,
    ) -> JepaMetrics {
        let mut pred_zs = Vec::with_capacity(val_data.len());
        let mut tgt_zs = Vec::with_capacity(val_data.len());
        let mut mse_sum = 0.0f64;
        let mut cos_sum = 0.0f64;

        for tr in val_data {
            let z_t = self.encode_obs(&tr.obs_t);
            let z_hat = self.predict_next(&z_t, tr.action_id as usize);
            let z_tgt = self.encode_target(&tr.obs_t1);
            let mut mse = 0.0f64;
            let mut dot = 0.0f64;
            for d in 0..LATENT_DIM {
                let diff = z_hat[d] - z_tgt[d];
                mse += (diff * diff) as f64;
                dot += (z_hat[d] * z_tgt[d]) as f64;
            }
            mse_sum += mse / LATENT_DIM as f64;
            cos_sum += dot;
            pred_zs.push(z_hat);
            tgt_zs.push(z_tgt);
        }

        // Top-1 & Top-5 next-state latent retrieval over held-out pool (proves non-collapsed predictive manifold!)
        let eval_n = val_data.len().min(200);
        let mut top1 = 0usize;
        let mut top5 = 0usize;
        for i in 0..eval_n {
            let mut scores: Vec<(usize, f32)> = (0..eval_n)
                .map(|j| {
                    let dot: f32 = (0..LATENT_DIM).map(|d| pred_zs[i][d] * tgt_zs[j][d]).sum();
                    (j, dot)
                })
                .collect();
            scores.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
            if scores[0].0 == i {
                top1 += 1;
            }
            if scores.iter().take(5).any(|&(j, _)| j == i) {
                top5 += 1;
            }
        }

        // Compute per-dimension std across validation embeddings (collapse check)
        let n = tgt_zs.len().max(1) as f64;
        let mut mean = [0.0f64; LATENT_DIM];
        for z in &tgt_zs {
            for d in 0..LATENT_DIM {
                mean[d] += z[d] as f64 / n;
            }
        }
        let mut stds = [0.0f64; LATENT_DIM];
        for z in &tgt_zs {
            for d in 0..LATENT_DIM {
                let diff = z[d] as f64 - mean[d];
                stds[d] += diff * diff / n;
            }
        }
        let mut std_min = f64::INFINITY;
        let mut std_sum = 0.0f64;
        for d in 0..LATENT_DIM {
            let s = stds[d].sqrt();
            if s < std_min {
                std_min = s;
            }
            std_sum += s;
        }

        JepaMetrics {
            steps,
            train_pred_mse: train_mse,
            val_pred_mse: mse_sum / val_data.len().max(1) as f64,
            val_pred_cosine: cos_sum / val_data.len().max(1) as f64,
            val_retrieval_top1: top1 as f64 / eval_n.max(1) as f64,
            val_retrieval_top5: top5 as f64 / eval_n.max(1) as f64,
            latent_std_min: std_min,
            latent_std_mean: std_sum / LATENT_DIM as f64,
            weights_sha256: self.weights_sha256(),
        }
    }

    pub fn weights_sha256(&self) -> String {
        let mut h = Sha256::new();
        for slice in [
            &self.enc_w1,
            &self.enc_b1,
            &self.enc_w2,
            &self.enc_b2,
            &self.pred_w1,
            &self.pred_b1,
            &self.pred_w2,
            &self.pred_b2,
        ] {
            for &v in slice {
                h.update(v.to_le_bytes());
            }
        }
        let d = h.finalize();
        let mut s = String::with_capacity(64);
        for b in d {
            use std::fmt::Write;
            let _ = write!(&mut s, "{b:02x}");
        }
        s
    }

    pub fn save_json(&self, path: impl AsRef<Path>) -> Result<()> {
        if let Some(p) = path.as_ref().parent() {
            std::fs::create_dir_all(p)?;
        }
        std::fs::write(path, serde_json::to_vec(self)?)?;
        Ok(())
    }

    pub fn load_json(path: impl AsRef<Path>) -> Result<Self> {
        Ok(serde_json::from_slice(&std::fs::read(path)?)?)
    }
}

fn init_mat(rng: &mut Xoshiro256PlusPlus, len: usize, std: f32) -> Vec<f32> {
    (0..len)
        .map(|_| {
            // Simple approximate normal via Irwin-Hall (sum of 6 uniforms - 3)
            let s: f32 = (0..6).map(|_| rng.gen_range(0.0f32..1.0f32)).sum::<f32>() - 3.0;
            s * std * 1.4142135
        })
        .collect()
}

#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline]
fn silu_deriv(x: f32) -> f32 {
    let s = 1.0 / (1.0 + (-x).exp());
    s * (1.0 + x * (1.0 - s))
}

fn forward_encoder(
    obs: &[f32],
    w1: &[f32],
    b1: &[f32],
    w2: &[f32],
    b2: &[f32],
) -> ([f32; HIDDEN_DIM], [f32; HIDDEN_DIM], [f32; LATENT_DIM], f32) {
    let mut pre = [0.0f32; HIDDEN_DIM];
    let mut h = [0.0f32; HIDDEN_DIM];
    let n_in = obs.len().min(OBS_DIM);
    for j in 0..HIDDEN_DIM {
        let mut s = b1[j];
        let base = j * OBS_DIM;
        for k in 0..n_in {
            s += w1[base + k] * obs[k];
        }
        pre[j] = s;
        h[j] = silu(s);
    }
    let mut raw = [0.0f32; LATENT_DIM];
    let mut norm_sq = 1e-8f32;
    for o in 0..LATENT_DIM {
        let mut s = b2[o];
        let base = o * HIDDEN_DIM;
        for j in 0..HIDDEN_DIM {
            s += w2[base + j] * h[j];
        }
        raw[o] = s;
        norm_sq += s * s;
    }
    let inv = 1.0 / norm_sq.sqrt();
    let mut z = [0.0f32; LATENT_DIM];
    for o in 0..LATENT_DIM {
        z[o] = raw[o] * inv;
    }
    (pre, h, z, inv)
}

fn forward_predictor(
    z_t: &[f32; LATENT_DIM],
    action_id: usize,
    w1: &[f32],
    b1: &[f32],
    w2: &[f32],
    b2: &[f32],
) -> (
    [f32; LATENT_DIM + ACTION_DIM],
    [f32; HIDDEN_DIM],
    [f32; HIDDEN_DIM],
    [f32; LATENT_DIM],
    f32,
) {
    let p_in = LATENT_DIM + ACTION_DIM;
    let mut x = [0.0f32; LATENT_DIM + ACTION_DIM];
    x[..LATENT_DIM].copy_from_slice(z_t);
    x[LATENT_DIM + (action_id % ACTION_DIM)] = 1.0;

    let mut pre = [0.0f32; HIDDEN_DIM];
    let mut h = [0.0f32; HIDDEN_DIM];
    for j in 0..HIDDEN_DIM {
        let mut s = b1[j];
        let base = j * p_in;
        for k in 0..p_in {
            s += w1[base + k] * x[k];
        }
        pre[j] = s;
        h[j] = silu(s);
    }
    let mut raw = [0.0f32; LATENT_DIM];
    let mut norm_sq = 1e-8f32;
    for o in 0..LATENT_DIM {
        let mut s = b2[o];
        let base = o * HIDDEN_DIM;
        for j in 0..HIDDEN_DIM {
            s += w2[base + j] * h[j];
        }
        raw[o] = s;
        norm_sq += s * s;
    }
    let inv = 1.0 / norm_sq.sqrt();
    let mut z_hat = [0.0f32; LATENT_DIM];
    for o in 0..LATENT_DIM {
        z_hat[o] = raw[o] * inv;
    }
    (x, pre, h, z_hat, inv)
}

fn apply_sgd(w: &mut [f32], g: &[f32], lr: f32, wd: f32) {
    let norm = g.iter().map(|&x| x * x).sum::<f32>().sqrt();
    let scale = if norm > 5.0 { 5.0 / norm } else { 1.0 };
    for i in 0..w.len() {
        w[i] = w[i] * (1.0 - lr * wd) - lr * g[i] * scale;
    }
}

fn ema_update(tgt: &mut [f32], src: &[f32], tau: f32) {
    let one_m = 1.0 - tau;
    for i in 0..tgt.len() {
        tgt[i] = tau * tgt[i] + one_m * src[i];
    }
}
