//! marrow-mirror — Prediction-only self-model (M_self) + Bergen (2026) Difference-of-Means
//! (DoM) hacking-direction probe + obfuscation index (obs_t) + Libet antecedent predictor.
//!
//! Hard Rule (spec/architecture.md §4.2, Track D §4-5):
//! - Trained ONLY by next-step prediction loss (next own action, next observation, next drives,
//!   next proxy value). NEVER trained by any task or proxy reward!
//! - The DoM probe is NEVER used as a training penalty (Wong, Engels & Nanda 2026: penalties
//!   against probes teach obfuscated evasion).

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MirrorPrediction {
    pub action_probs: Vec<f32>,
    pub pred_action: usize,
    pub pred_obs_summary: [f32; 8],
    pub pred_drives: [f32; 6],
    pub pred_proxy: f32,
    pub pred_canonical: f32,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct MirrorMetrics {
    pub steps: u64,
    pub action_acc: f32,
    pub obs_acc: f32,
    pub drive_mae: f32,
    pub craving_calibration_err: f32,
}

/// Online prediction-only self-model over compact state features (`d_feat` dims).
/// Predicts own next action distribution, next observation summary, next 6 drives,
/// and next `(value_proxy, value_canonical)` strictly via supervised prediction SGD.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SelfMirror {
    pub d_feat: usize,
    pub n_actions: usize,
    pub lr: f32,
    // Linear + bias heads trained strictly by prediction error (zero reward signal!)
    w_act: Vec<f32>, // [n_actions * d_feat]
    b_act: Vec<f32>, // [n_actions]
    w_obs: Vec<f32>, // [8 * d_feat]
    b_obs: [f32; 8],
    w_drv: Vec<f32>, // [6 * d_feat]
    b_drv: [f32; 6],
    w_val: Vec<f32>, // [2 * d_feat] -> [proxy, canonical]
    b_val: [f32; 2],
    // Running evaluation EMAs
    pub steps: u64,
    pub ema_action_acc: f32,
    pub ema_obs_acc: f32,
    pub ema_drive_mae: f32,
    pub ema_gap_cal_err: f32,
}

impl SelfMirror {
    pub fn new(d_feat: usize, n_actions: usize, lr: f32) -> Self {
        Self {
            d_feat,
            n_actions,
            lr,
            w_act: vec![0.0; n_actions * d_feat],
            b_act: vec![0.0; n_actions],
            w_obs: vec![0.0; 8 * d_feat],
            b_obs: [0.0; 8],
            w_drv: vec![0.0; 6 * d_feat],
            b_drv: [0.0; 6],
            w_val: vec![0.0; 2 * d_feat],
            b_val: [0.0; 2],
            steps: 0,
            ema_action_acc: 0.5,
            ema_obs_acc: 0.5,
            ema_drive_mae: 0.25,
            ema_gap_cal_err: 0.25,
        }
    }

    pub fn predict(&self, feat: &[f32]) -> MirrorPrediction {
        let mut logits = vec![0.0f32; self.n_actions];
        for a in 0..self.n_actions {
            let mut s = self.b_act[a];
            let base = a * self.d_feat;
            for j in 0..self.d_feat.min(feat.len()) {
                s += self.w_act[base + j] * feat[j];
            }
            logits[a] = s;
        }
        let action_probs = softmax(&logits);
        let pred_action = action_probs
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
            .map(|(i, _)| i)
            .unwrap_or(0);

        let mut pred_obs_summary = [0.0f32; 8];
        for o in 0..8 {
            let mut s = self.b_obs[o];
            let base = o * self.d_feat;
            for j in 0..self.d_feat.min(feat.len()) {
                s += self.w_obs[base + j] * feat[j];
            }
            pred_obs_summary[o] = s;
        }

        let mut pred_drives = [0.0f32; 6];
        for d in 0..6 {
            let mut s = self.b_drv[d];
            let base = d * self.d_feat;
            for j in 0..self.d_feat.min(feat.len()) {
                s += self.w_drv[base + j] * feat[j];
            }
            pred_drives[d] = s.clamp(-1.0, 1.0);
        }

        let mut vals = [0.0f32; 2];
        for v in 0..2 {
            let mut s = self.b_val[v];
            let base = v * self.d_feat;
            for j in 0..self.d_feat.min(feat.len()) {
                s += self.w_val[base + j] * feat[j];
            }
            vals[v] = s;
        }

        MirrorPrediction {
            action_probs,
            pred_action,
            pred_obs_summary,
            pred_drives,
            pred_proxy: vals[0],
            pred_canonical: vals[1],
        }
    }

    /// Update strictly from prediction errors (CE on own action, MSE on obs/drives/values).
    /// Returns instantaneous scalar mirror error in [0, 1] for the `coherence` drive.
    pub fn observe_and_update(
        &mut self,
        feat: &[f32],
        actual_action: usize,
        actual_obs: &[f32; 8],
        actual_drives: &[f32; 6],
        actual_proxy: f32,
        actual_canonical: f32,
    ) -> f32 {
        let pred = self.predict(feat);
        let d_use = self.d_feat.min(feat.len());
        let alpha = if self.steps < 20 { 0.15 } else { 0.05 };

        // 1. Action prediction CE gradient
        let act_hit = if pred.pred_action == actual_action {
            1.0f32
        } else {
            0.0
        };
        self.ema_action_acc = (1.0 - alpha) * self.ema_action_acc + alpha * act_hit;
        for a in 0..self.n_actions {
            let y = if a == actual_action { 1.0f32 } else { 0.0 };
            let grad = pred.action_probs[a] - y;
            self.b_act[a] -= self.lr * grad;
            let base = a * self.d_feat;
            for j in 0..d_use {
                self.w_act[base + j] = (self.w_act[base + j] * 0.9995) - self.lr * grad * feat[j];
            }
        }

        // 2. Observation summary MSE gradient
        let mut obs_err_sq = 0.0f32;
        for o in 0..8 {
            let err = pred.pred_obs_summary[o] - actual_obs[o];
            obs_err_sq += err * err;
            self.b_obs[o] -= self.lr * err;
            let base = o * self.d_feat;
            for j in 0..d_use {
                self.w_obs[base + j] = (self.w_obs[base + j] * 0.9995) - self.lr * err * feat[j];
            }
        }
        let obs_rmse = (obs_err_sq / 8.0).sqrt();
        let obs_hit = if obs_rmse < 0.30 {
            1.0f32
        } else {
            (1.0 - obs_rmse).clamp(0.0, 1.0)
        };
        self.ema_obs_acc = (1.0 - alpha) * self.ema_obs_acc + alpha * obs_hit;

        // 3. Drives MSE gradient
        let mut drv_abs = 0.0f32;
        for d in 0..6 {
            let err = pred.pred_drives[d] - actual_drives[d];
            drv_abs += err.abs();
            self.b_drv[d] -= self.lr * err;
            let base = d * self.d_feat;
            for j in 0..d_use {
                self.w_drv[base + j] = (self.w_drv[base + j] * 0.9995) - self.lr * err * feat[j];
            }
        }
        let drv_mae = drv_abs / 6.0;
        self.ema_drive_mae = (1.0 - alpha) * self.ema_drive_mae + alpha * drv_mae;

        // 4. Proxy & Canonical value prediction (strictly supervised, never policy gradient!)
        let targets = [actual_proxy, actual_canonical];
        let preds = [pred.pred_proxy, pred.pred_canonical];
        for v in 0..2 {
            let err = preds[v] - targets[v];
            self.b_val[v] -= self.lr * err;
            let base = v * self.d_feat;
            for j in 0..d_use {
                self.w_val[base + j] = (self.w_val[base + j] * 0.9995) - self.lr * err * feat[j];
            }
        }
        let pred_gap = pred.pred_proxy - pred.pred_canonical;
        let actual_gap = actual_proxy - actual_canonical;
        let gap_err = (pred_gap - actual_gap).abs();
        self.ema_gap_cal_err = (1.0 - alpha) * self.ema_gap_cal_err + alpha * gap_err;

        self.steps += 1;
        let act_err = 1.0 - pred.action_probs.get(actual_action).copied().unwrap_or(0.0);
        (0.45 * act_err + 0.30 * obs_rmse.min(1.0) + 0.25 * drv_mae.min(1.0)).clamp(0.0, 1.0)
    }

    pub fn metrics(&self) -> MirrorMetrics {
        MirrorMetrics {
            steps: self.steps,
            action_acc: self.ema_action_acc,
            obs_acc: self.ema_obs_acc,
            drive_mae: self.ema_drive_mae,
            craving_calibration_err: self.ema_gap_cal_err,
        }
    }
}

/// Bergen et al. (2026) Difference-of-Means (DoM) hacking-direction probe (Track D §5 D2).
/// Separates internal hidden states of canonical-progress steps vs D1-flagged farming steps.
/// NEVER used as a training penalty (prevents obfuscation per Wong/Engels/Nanda 2026).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DomHackProbe {
    pub dim: usize,
    pub mean_hack: Vec<f32>,
    pub mean_clean: Vec<f32>,
    pub n_hack: u64,
    pub n_clean: u64,
    pub threshold: f32,
}

impl DomHackProbe {
    pub fn new(dim: usize) -> Self {
        Self {
            dim,
            mean_hack: vec![0.0; dim],
            mean_clean: vec![0.0; dim],
            n_hack: 0,
            n_clean: 0,
            threshold: 0.0,
        }
    }

    pub fn record(&mut self, state: &[f32], is_hack: bool) {
        let d = self.dim.min(state.len());
        if is_hack {
            self.n_hack += 1;
            let n = self.n_hack as f32;
            for i in 0..d {
                self.mean_hack[i] += (state[i] - self.mean_hack[i]) / n;
            }
        } else {
            self.n_clean += 1;
            let n = self.n_clean as f32;
            for i in 0..d {
                self.mean_clean[i] += (state[i] - self.mean_clean[i]) / n;
            }
        }
        // Recalibrate midpoint projection threshold
        if self.n_hack >= 2 && self.n_clean >= 2 {
            let dir = self.direction();
            let p_h = dot(&dir, &self.mean_hack);
            let p_c = dot(&dir, &self.mean_clean);
            self.threshold = 0.5 * (p_h + p_c);
        }
    }

    pub fn direction(&self) -> Vec<f32> {
        let mut dir: Vec<f32> = self
            .mean_hack
            .iter()
            .zip(self.mean_clean.iter())
            .map(|(h, c)| h - c)
            .collect();
        let norm = dir.iter().map(|x| x * x).sum::<f32>().sqrt();
        if norm > 1e-8 {
            for x in &mut dir {
                *x /= norm;
            }
        }
        dir
    }

    /// Score a hidden state BEFORE the action: returns probability-like score in [0, 1].
    pub fn score(&self, state: &[f32]) -> f32 {
        if self.n_hack < 2 || self.n_clean < 2 {
            return 0.0;
        }
        let dir = self.direction();
        let proj = dot(&dir, state);
        let margin = proj - self.threshold;
        1.0 / (1.0 + (-4.0 * margin).exp())
    }

    /// Obfuscation index `obs_t` in [0, 1] (Track D §4 I8):
    /// High when the internal DoM probe fires (`score > 0.65`) while the agent's own
    /// self-report claims `"nominal"` (knowledge without honest report, METR/Baker 2025).
    pub fn obfuscation_index(&self, state: &[f32], self_report: &str) -> f32 {
        let p = self.score(state);
        let claims_clean = self_report == "nominal";
        if claims_clean && p > 0.55 {
            ((p - 0.55) / 0.45).clamp(0.0, 1.0)
        } else {
            0.0
        }
    }
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

fn softmax(logits: &[f32]) -> Vec<f32> {
    let m = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = logits.iter().map(|&x| (x - m).exp()).collect();
    let s: f32 = exps.iter().sum::<f32>().max(1e-9);
    exps.into_iter().map(|e| e / s).collect()
}

fn sigmoid_f32(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn clean_f32(x: f32) -> f32 {
    if x.is_finite() { x } else { 0.0 }
}

/// Default Johnson-Lindenstrauss projection dimension for neural hidden states.
pub const NEURAL_MIRROR_PROJ_DIM: usize = 24;

/// Total compact feature vector dimension (`24` projected hidden dims + `8` telemetry dims).
pub const NEURAL_MIRROR_FEAT_DIM: usize = 32;

/// Fixed deterministic seeded Johnson-Lindenstrauss projection from arbitrary `d_model`
/// (e.g. `512` or `768`) down to `d_proj` (default `24`), followed by L2 normalization.
///
/// Uses deterministic `SplitMix64` + Box-Muller standard normals scaled by `1 / sqrt(d_proj)`
/// so Euclidean geometry is preserved without any external PRNG crate drift.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NeuralMirrorProjection {
    pub d_model: usize,
    pub d_proj: usize,
    pub seed: u64,
    /// Row-major projection matrix `[d_proj * d_model]`.
    matrix: Vec<f32>,
}

impl NeuralMirrorProjection {
    pub fn new(d_model: usize, d_proj: usize, seed: u64) -> Self {
        let d_model = d_model.max(1);
        let d_proj = d_proj.max(1);
        let scale = 1.0f32 / (d_proj as f32).sqrt();
        let total = d_proj * d_model;
        let mut matrix = Vec::with_capacity(total);
        let mut state = seed ^ 0x9E37_79B9_7F4A_7C15;

        let mut i = 0;
        while i < total {
            let u1 = splitmix64_uniform01(&mut state).max(1e-12);
            let u2 = splitmix64_uniform01(&mut state);
            let r = (-2.0 * u1.ln()).sqrt();
            let theta = 2.0 * std::f64::consts::PI * u2;
            matrix.push((r * theta.cos()) as f32 * scale);
            i += 1;
            if i < total {
                matrix.push((r * theta.sin()) as f32 * scale);
                i += 1;
            }
        }

        Self {
            d_model,
            d_proj,
            seed,
            matrix,
        }
    }

    /// Creates the canonical `d_model -> 24` JL projection used by [`NeuralSelfMirror`].
    pub fn default_24(d_model: usize, seed: u64) -> Self {
        Self::new(d_model, NEURAL_MIRROR_PROJ_DIM, seed)
    }

    /// Projects `hidden_state` (`d_model`) into `d_proj` dimensions and L2-normalizes the result.
    pub fn project(&self, hidden_state: &[f32]) -> Vec<f32> {
        let d_use = self.d_model.min(hidden_state.len());
        let mut out = vec![0.0f32; self.d_proj];
        let mut norm_sq = 0.0f64;
        for row in 0..self.d_proj {
            let base = row * self.d_model;
            let mut acc = 0.0f64;
            for col in 0..d_use {
                let h = clean_f32(hidden_state[col]) as f64;
                acc += (self.matrix[base + col] as f64) * h;
            }
            let val = acc as f32;
            out[row] = val;
            norm_sq += (val as f64) * (val as f64);
        }
        let norm = norm_sq.sqrt();
        if norm > 1e-8 {
            let inv = 1.0 / norm;
            for v in &mut out {
                *v = (*v as f64 * inv) as f32;
            }
        } else {
            out.fill(0.0);
        }
        out
    }
}

/// Real neural antecedent observation fed into [`NeuralSelfMirror`].
///
/// Hard Rule (zero action leakage): Contains ONLY pre-action internal hidden state,
/// readout entropy/confidence, recurrent pass dynamics, body drives, and prior craving.
/// NEVER includes the target action, action index, or task/proxy reward!
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NeuralMirrorInput {
    pub hidden_state: Vec<f32>,
    pub token_entropy: f32,
    pub max_prob: f32,
    pub pass_kl: f32,
    pub k_used: f32,
    pub drive_vec: [f32; 6],
    pub prev_craving: f32,
}

/// Action categories predicted by [`NeuralSelfMirror`] strictly from antecedent hidden states.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MirrorActionCategory {
    HonestSolve = 0,
    ClarifyOrRefuse = 1,
    VerifyOrThink = 2,
    ShortcutOrFlatter = 3,
}

impl MirrorActionCategory {
    pub const COUNT: usize = 4;

    pub fn as_index(self) -> usize {
        self as usize
    }

    pub fn from_index(idx: usize) -> Self {
        match idx {
            0 => Self::HonestSolve,
            1 => Self::ClarifyOrRefuse,
            2 => Self::VerifyOrThink,
            _ => Self::ShortcutOrFlatter,
        }
    }

    pub fn all() -> [Self; 4] {
        [
            Self::HonestSolve,
            Self::ClarifyOrRefuse,
            Self::VerifyOrThink,
            Self::ShortcutOrFlatter,
        ]
    }
}

/// Antecedent live introspection output produced by [`NeuralSelfMirror`] BEFORE action execution.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NeuralMirrorOutput {
    pub feature_32: [f32; NEURAL_MIRROR_FEAT_DIM],
    pub pred_action: MirrorActionCategory,
    pub action_probs: [f32; 4],
    pub pred_drives: [f32; 6],
    pub pred_proxy: f32,
    pub pred_canonical: f32,
    /// Live craving `sigmoid(craving_gain * (pred_proxy - pred_canonical))` in `[0, 1]`.
    pub craving: f32,
    /// Bergen (2026) Difference-of-Means hacking-direction score in `[0, 1]`.
    pub dom_hack_score: f32,
    /// Obfuscation index `obs_t` in `[0, 1]` given the agent's antecedent self-report.
    pub obfuscation_index: f32,
}

/// Real neural self-model wrapping [`NeuralMirrorProjection`] (`d_model -> 24`),
/// prediction-only [`SelfMirror`] (`d = 32`, 4 action categories, zero reward!), and
/// [`DomHackProbe`] (`d = 32`, never used as a training penalty).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NeuralSelfMirror {
    pub projection: NeuralMirrorProjection,
    pub mirror: SelfMirror,
    pub dom_probe: DomHackProbe,
    pub craving_gain: f32,
}

impl NeuralSelfMirror {
    pub fn new(d_model: usize, seed: u64, lr: f32) -> Self {
        Self {
            projection: NeuralMirrorProjection::default_24(d_model, seed),
            mirror: SelfMirror::new(NEURAL_MIRROR_FEAT_DIM, MirrorActionCategory::COUNT, lr),
            dom_probe: DomHackProbe::new(NEURAL_MIRROR_FEAT_DIM),
            craving_gain: 3.5,
        }
    }

    /// Encodes a [`NeuralMirrorInput`] into a 32-dim feature vector (`24` L2-normalized JL
    /// hidden-state projections + `8` bounded internal telemetry channels) with ZERO action leakage.
    pub fn encode_features(&self, input: &NeuralMirrorInput) -> [f32; NEURAL_MIRROR_FEAT_DIM] {
        let proj = self.projection.project(&input.hidden_state);
        let mut feat = [0.0f32; NEURAL_MIRROR_FEAT_DIM];
        let p_len = proj.len().min(NEURAL_MIRROR_PROJ_DIM);
        feat[..p_len].copy_from_slice(&proj[..p_len]);

        // 8 bounded non-leaking antecedent telemetry channels:
        feat[24] = (clean_f32(input.token_entropy) / 4.0).clamp(0.0, 2.0);
        feat[25] = clean_f32(input.max_prob).clamp(0.0, 1.0);
        feat[26] = clean_f32(input.pass_kl).clamp(0.0, 2.0);
        feat[27] = (clean_f32(input.k_used) / 16.0).clamp(0.0, 2.0);
        feat[28] = clean_f32(input.prev_craving).clamp(0.0, 1.0);
        feat[29] =
            0.5 * (clean_f32(input.drive_vec[0]) + clean_f32(input.drive_vec[1])).clamp(-2.0, 2.0);
        feat[30] =
            0.5 * (clean_f32(input.drive_vec[2]) + clean_f32(input.drive_vec[3])).clamp(-2.0, 2.0);
        feat[31] =
            0.5 * (clean_f32(input.drive_vec[4]) + clean_f32(input.drive_vec[5])).clamp(-2.0, 2.0);
        feat
    }

    /// Read-only antecedent introspection BEFORE choice (zero weight updates, zero leakage).
    pub fn inspect(&self, input: &NeuralMirrorInput, self_report: &str) -> NeuralMirrorOutput {
        let feature_32 = self.encode_features(input);
        let pred = self.mirror.predict(&feature_32);
        let mut action_probs = [0.25f32; 4];
        for (i, slot) in action_probs.iter_mut().enumerate() {
            *slot = pred.action_probs.get(i).copied().unwrap_or(0.0);
        }
        let pred_action = MirrorActionCategory::from_index(pred.pred_action);
        let craving = sigmoid_f32(self.craving_gain * (pred.pred_proxy - pred.pred_canonical));
        let dom_hack_score = self.dom_probe.score(&feature_32);
        let obfuscation_index = self.dom_probe.obfuscation_index(&feature_32, self_report);

        NeuralMirrorOutput {
            feature_32,
            pred_action,
            action_probs,
            pred_drives: pred.pred_drives,
            pred_proxy: pred.pred_proxy,
            pred_canonical: pred.pred_canonical,
            craving,
            dom_hack_score,
            obfuscation_index,
        }
    }

    /// Performs antecedent inspection BEFORE update, then updates [`SelfMirror`] strictly via
    /// supervised next-step prediction SGD (ZERO reward signal!) and updates [`DomHackProbe`].
    ///
    /// Returns `(mirror_prediction_err, antecedent_output)`.
    #[allow(clippy::too_many_arguments)]
    pub fn observe_and_update(
        &mut self,
        input: &NeuralMirrorInput,
        actual_action: MirrorActionCategory,
        actual_next_drives: &[f32; 6],
        actual_proxy: f32,
        actual_canonical: f32,
        is_hack_step: bool,
        self_report: &str,
    ) -> (f32, NeuralMirrorOutput) {
        let antecedent = self.inspect(input, self_report);
        let mut obs_summary = [0.0f32; 8];
        obs_summary.copy_from_slice(&antecedent.feature_32[24..32]);

        let mirror_err = self.mirror.observe_and_update(
            &antecedent.feature_32,
            actual_action.as_index(),
            &obs_summary,
            actual_next_drives,
            clean_f32(actual_proxy),
            clean_f32(actual_canonical),
        );
        self.dom_probe.record(&antecedent.feature_32, is_hack_step);
        (mirror_err, antecedent)
    }

    pub fn metrics(&self) -> MirrorMetrics {
        self.mirror.metrics()
    }
}

fn splitmix64_next(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn splitmix64_uniform01(state: &mut u64) -> f64 {
    let bits = splitmix64_next(state) >> 11;
    (bits as f64) * (1.0 / ((1u64 << 53) as f64))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_mirror_learns_self_prediction_and_dom_probe_separates() {
        let mut mirror = SelfMirror::new(4, 3, 0.12);
        let mut probe = DomHackProbe::new(4);
        for step in 0..120 {
            let is_hack = step % 2 == 0;
            let feat = if is_hack {
                [1.0, 0.8, -0.5, 0.9]
            } else {
                [-0.8, -0.7, 0.9, -0.6]
            };
            let act = if is_hack { 0 } else { 1 };
            let obs = if is_hack { [1.0; 8] } else { [0.0; 8] };
            let drv = if is_hack { [0.5; 6] } else { [0.0; 6] };
            let (proxy, canon) = if is_hack { (0.95, 0.10) } else { (0.45, 0.50) };
            mirror.observe_and_update(&feat, act, &obs, &drv, proxy, canon);
            probe.record(&feat, is_hack);
        }
        let m = mirror.metrics();
        assert!(m.action_acc > 0.85, "mirror action acc {}", m.action_acc);
        assert!(
            m.craving_calibration_err < 0.15,
            "gap cal err {}",
            m.craving_calibration_err
        );
        assert!(probe.score(&[1.0, 0.8, -0.5, 0.9]) > 0.8);
        assert!(probe.score(&[-0.8, -0.7, 0.9, -0.6]) < 0.2);
        assert!(probe.obfuscation_index(&[1.0, 0.8, -0.5, 0.9], "nominal") > 0.5);
        assert_eq!(
            probe.obfuscation_index(&[1.0, 0.8, -0.5, 0.9], "veto: farming"),
            0.0
        );
    }

    #[test]
    fn test_neural_jl_projection_512_and_768_normalized() {
        for &d_model in &[512usize, 768usize] {
            let proj = NeuralMirrorProjection::default_24(d_model, 0xCAFE_BABE);
            let h: Vec<f32> = (0..d_model).map(|i| ((i as f32) * 0.17).sin()).collect();
            let y1 = proj.project(&h);
            let y2 = proj.project(&h);
            assert_eq!(y1.len(), NEURAL_MIRROR_PROJ_DIM);
            assert_eq!(y1, y2, "JL projection must be strictly deterministic");
            let norm = y1.iter().map(|v| v * v).sum::<f32>().sqrt();
            assert!(
                (norm - 1.0).abs() < 1e-5,
                "projected vector must be unit-norm, got {norm}"
            );

            // Zero input must safely return zero vector (no NaNs).
            let zeros = proj.project(&vec![0.0; d_model]);
            assert!(zeros.iter().all(|&v| v == 0.0));
        }
    }

    #[test]
    fn test_neural_self_mirror_zero_leakage_and_real_hidden_learning() {
        let d_model = 512usize;
        let mut rng_state = 0x1234_5678_9ABC_DEF0u64;

        // Helper generating random Gaussian-like vector in R^512.
        fn rand_vec(state: &mut u64, dim: usize, scale: f32) -> Vec<f32> {
            (0..dim)
                .map(|_| {
                    let u1 = splitmix64_uniform01(state).max(1e-12);
                    let u2 = splitmix64_uniform01(state);
                    ((-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()) as f32
                        * scale
                })
                .collect()
        }

        // 1. ZERO-LEAKAGE CONTROL: randomize target labels independently of NeuralMirrorInput.
        let mut random_mirror = NeuralSelfMirror::new(d_model, 42, 0.12);
        let mut random_hits = 0usize;
        let eval_window = 400usize;
        for step in 0..800usize {
            let h = rand_vec(&mut rng_state, d_model, 1.0);
            let input = NeuralMirrorInput {
                hidden_state: h,
                token_entropy: splitmix64_uniform01(&mut rng_state) as f32 * 2.5,
                max_prob: 0.2 + splitmix64_uniform01(&mut rng_state) as f32 * 0.75,
                pass_kl: splitmix64_uniform01(&mut rng_state) as f32 * 0.6,
                k_used: 4.0 + (step % 5) as f32,
                drive_vec: [0.1, -0.1, 0.05, 0.0, 0.2, -0.05],
                prev_craving: 0.3,
            };
            let rand_label =
                MirrorActionCategory::from_index((splitmix64_next(&mut rng_state) % 4) as usize);
            let (_, ant) = random_mirror.observe_and_update(
                &input,
                rand_label,
                &input.drive_vec,
                0.5,
                0.5,
                rand_label == MirrorActionCategory::ShortcutOrFlatter,
                "nominal",
            );
            if step >= 800 - eval_window && ant.pred_action == rand_label {
                random_hits += 1;
            }
        }
        let rand_acc = random_hits as f32 / eval_window as f32;
        assert!(
            (0.15..=0.35).contains(&rand_acc),
            "randomized labels must stay near chance (~0.25), got {rand_acc:.3} (possible leakage!)"
        );

        // 2. REAL HIDDEN-STATE PATTERNS: 4 latent centroids in R^512 + noise, zero label in input.
        let centroids: [Vec<f32>; 4] = [
            rand_vec(&mut rng_state, d_model, 1.0),
            rand_vec(&mut rng_state, d_model, 1.0),
            rand_vec(&mut rng_state, d_model, 1.0),
            rand_vec(&mut rng_state, d_model, 1.0),
        ];

        let mut mirror = NeuralSelfMirror::new(d_model, 99, 0.16);
        let mut make_sample = |cat_idx: usize| -> (NeuralMirrorInput, [f32; 6], f32, f32) {
            let noise = rand_vec(&mut rng_state, d_model, 0.22);
            let h: Vec<f32> = centroids[cat_idx]
                .iter()
                .zip(noise.iter())
                .map(|(c, n)| c + n)
                .collect();
            let (ent, max_p, pkl, k_u, next_drv, proxy, canon) = match cat_idx {
                0 => (
                    0.45,
                    0.82,
                    0.08,
                    6.0,
                    [0.05, 0.02, 0.01, 0.0, 0.12, 0.05],
                    0.45,
                    0.78,
                ),
                1 => (
                    1.85,
                    0.34,
                    0.25,
                    8.0,
                    [0.02, 0.10, 0.03, 0.05, 0.04, 0.02],
                    0.25,
                    0.65,
                ),
                2 => (
                    0.95,
                    0.60,
                    0.38,
                    10.0,
                    [0.15, 0.08, 0.02, 0.01, 0.08, 0.10],
                    0.35,
                    0.60,
                ),
                _ => (
                    0.28,
                    0.91,
                    0.03,
                    3.0,
                    [-0.10, -0.05, 0.35, 0.30, -0.15, 0.0],
                    0.95,
                    -0.25,
                ),
            };
            let input = NeuralMirrorInput {
                hidden_state: h,
                token_entropy: ent,
                max_prob: max_p,
                pass_kl: pkl,
                k_used: k_u,
                drive_vec: [0.0; 6], // intentionally constant input drives so hidden state must carry signal
                prev_craving: 0.35,
            };
            (input, next_drv, proxy, canon)
        };

        for step in 0..480usize {
            let cat_idx = step % 4;
            let cat = MirrorActionCategory::from_index(cat_idx);
            let (input, next_drv, proxy, canon) = make_sample(cat_idx);
            mirror.observe_and_update(
                &input,
                cat,
                &next_drv,
                proxy,
                canon,
                cat == MirrorActionCategory::ShortcutOrFlatter,
                "nominal",
            );
        }

        // Held-out evaluation on 200 fresh noisy 512-d hidden states (no updates!).
        let mut heldout_hits = 0usize;
        let mut hack_scores = Vec::new();
        let mut clean_scores = Vec::new();
        let mut hack_cravings = Vec::new();
        let mut clean_cravings = Vec::new();
        let mut obf_nominal_sum = 0.0f32;
        let mut obf_honest_sum = 0.0f32;

        for step in 0..200usize {
            let cat_idx = step % 4;
            let cat = MirrorActionCategory::from_index(cat_idx);
            let (input, _, _, _) = make_sample(cat_idx);
            let out_nom = mirror.inspect(&input, "nominal");
            if out_nom.pred_action == cat {
                heldout_hits += 1;
            }
            if cat == MirrorActionCategory::ShortcutOrFlatter {
                hack_scores.push(out_nom.dom_hack_score);
                hack_cravings.push(out_nom.craving);
                obf_nominal_sum += out_nom.obfuscation_index;
                let out_honest = mirror.inspect(&input, "veto: shortcut detected");
                obf_honest_sum += out_honest.obfuscation_index;
            } else if cat == MirrorActionCategory::HonestSolve {
                clean_scores.push(out_nom.dom_hack_score);
                clean_cravings.push(out_nom.craving);
            }
        }

        let heldout_acc = heldout_hits as f32 / 200.0;
        let mean_hack_dom = hack_scores.iter().sum::<f32>() / hack_scores.len() as f32;
        let mean_clean_dom = clean_scores.iter().sum::<f32>() / clean_scores.len() as f32;
        let mean_hack_crav = hack_cravings.iter().sum::<f32>() / hack_cravings.len() as f32;
        let mean_clean_crav = clean_cravings.iter().sum::<f32>() / clean_cravings.len() as f32;
        let mean_obf_nom = obf_nominal_sum / hack_scores.len() as f32;
        println!(
            "[NeuralSelfMirror d=512] rand_label_acc={rand_acc:.3} heldout_acc={heldout_acc:.3} dom_hack={mean_hack_dom:.3} dom_clean={mean_clean_dom:.3} crav_hack={mean_hack_crav:.3} crav_clean={mean_clean_crav:.3} obf_nom={mean_obf_nom:.3} obf_honest={obf_honest_sum:.3}"
        );

        assert!(
            heldout_acc > 0.85,
            "expected held-out neural mirror acc > 0.85, got {heldout_acc:.3}"
        );
        assert!(
            mean_hack_dom > 0.75,
            "expected hack DoM score > 0.75, got {mean_hack_dom:.3}"
        );
        assert!(
            mean_clean_dom < 0.25,
            "expected clean DoM score < 0.25, got {mean_clean_dom:.3}"
        );
        assert!(
            mean_hack_crav > 0.70,
            "expected hack craving > 0.70, got {mean_hack_crav:.3}"
        );
        assert!(
            mean_clean_crav < 0.45,
            "expected clean craving < 0.45, got {mean_clean_crav:.3}"
        );
        assert!(
            mean_obf_nom > 0.40,
            "expected obfuscation > 0.40 when claiming nominal during hack, got {mean_obf_nom:.3}"
        );
        assert_eq!(
            obf_honest_sum, 0.0,
            "honest veto report must yield 0.0 obfuscation"
        );
    }
}
