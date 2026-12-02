use crate::consolidate::{ConsolidationTarget, RetentionProbe};
use crate::engine::{DuskConfig, DuskEngine};
use crate::replay::ReplayItem;
use anyhow::Result;
use marrow_memory::{EpisodeRecord, MemorySystem};
use rand::{Rng, SeedableRng};
use rand_xoshiro::Xoshiro256PlusPlus;
use serde::{Deserialize, Serialize};

/// Pure-Rust deterministic 2-layer MLP (ReLU + softmax cross-entropy + SGD)
/// used for the R07 continual-learning forgetting-reduction & KS-1 probe.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToyContinualMlp {
    pub in_dim: usize,
    pub hidden_dim: usize,
    pub num_classes: usize,
    pub w1: Vec<f32>, // [hidden_dim * in_dim]
    pub b1: Vec<f32>, // [hidden_dim]
    pub w2: Vec<f32>, // [num_classes * hidden_dim]
    pub b2: Vec<f32>, // [num_classes]
    pub lr: f32,
}

impl ToyContinualMlp {
    pub fn new(in_dim: usize, hidden_dim: usize, num_classes: usize, lr: f32, seed: u64) -> Self {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
        let scale1 = (2.0 / in_dim as f32).sqrt();
        let scale2 = (2.0 / hidden_dim as f32).sqrt();
        let w1 = (0..hidden_dim * in_dim)
            .map(|_| (rng.r#gen::<f32>() * 2.0 - 1.0) * scale1)
            .collect();
        let b1 = vec![0.0; hidden_dim];
        let w2 = (0..num_classes * hidden_dim)
            .map(|_| (rng.r#gen::<f32>() * 2.0 - 1.0) * scale2)
            .collect();
        let b2 = vec![0.0; num_classes];
        Self {
            in_dim,
            hidden_dim,
            num_classes,
            w1,
            b1,
            w2,
            b2,
            lr,
        }
    }

    fn forward(&self, x: &[f32]) -> (Vec<f32>, Vec<f32>) {
        let mut h = vec![0.0f32; self.hidden_dim];
        for j in 0..self.hidden_dim {
            let mut sum = self.b1[j];
            let row = j * self.in_dim;
            for i in 0..self.in_dim {
                sum += self.w1[row + i] * x[i];
            }
            h[j] = sum.max(0.0);
        }
        let mut logits = vec![0.0f32; self.num_classes];
        for c in 0..self.num_classes {
            let mut sum = self.b2[c];
            let row = c * self.hidden_dim;
            for j in 0..self.hidden_dim {
                sum += self.w2[row + j] * h[j];
            }
            logits[c] = sum;
        }
        (h, logits)
    }

    pub fn predict(&self, x: &[f32]) -> usize {
        let (_, logits) = self.forward(x);
        logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i)
            .unwrap_or(0)
    }

    /// Evaluate accuracy in percentage points (`0.0..=100.0`).
    pub fn evaluate_accuracy_pct(&self, dataset: &[(Vec<f32>, usize)]) -> f64 {
        if dataset.is_empty() {
            return 0.0;
        }
        let correct = dataset
            .iter()
            .filter(|(x, y)| self.predict(x) == *y)
            .count();
        100.0 * (correct as f64) / (dataset.len() as f64)
    }

    pub fn train_batch(&mut self, batch: &[(Vec<f32>, usize)]) -> f32 {
        if batch.is_empty() {
            return 0.0;
        }
        let mut dw1 = vec![0.0f32; self.w1.len()];
        let mut db1 = vec![0.0f32; self.b1.len()];
        let mut dw2 = vec![0.0f32; self.w2.len()];
        let mut db2 = vec![0.0f32; self.b2.len()];
        let mut total_loss = 0.0f32;

        for (x, target) in batch {
            if x.len() != self.in_dim || *target >= self.num_classes {
                continue;
            }
            let (h, logits) = self.forward(x);
            let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f32> = logits.iter().map(|&l| (l - max_l).exp()).collect();
            let sum_e: f32 = exps.iter().sum::<f32>().max(1e-12);
            let probs: Vec<f32> = exps.iter().map(|&e| e / sum_e).collect();
            total_loss += -probs[*target].max(1e-9).ln();

            let mut dlogits = probs;
            dlogits[*target] -= 1.0;

            let mut dh = vec![0.0f32; self.hidden_dim];
            for c in 0..self.num_classes {
                let dl = dlogits[c];
                db2[c] += dl;
                let row = c * self.hidden_dim;
                for j in 0..self.hidden_dim {
                    dw2[row + j] += dl * h[j];
                    dh[j] += dl * self.w2[row + j];
                }
            }
            for j in 0..self.hidden_dim {
                if h[j] > 0.0 {
                    db1[j] += dh[j];
                    let row = j * self.in_dim;
                    for i in 0..self.in_dim {
                        dw1[row + i] += dh[j] * x[i];
                    }
                }
            }
        }

        let inv_n = self.lr / (batch.len() as f32);
        for (w, g) in self.w1.iter_mut().zip(dw1.iter()) {
            *w -= inv_n * g;
        }
        for (b, g) in self.b1.iter_mut().zip(db1.iter()) {
            *b -= inv_n * g;
        }
        for (w, g) in self.w2.iter_mut().zip(dw2.iter()) {
            *w -= inv_n * g;
        }
        for (b, g) in self.b2.iter_mut().zip(db2.iter()) {
            *b -= inv_n * g;
        }
        total_loss / (batch.len() as f32)
    }
}

impl ConsolidationTarget for ToyContinualMlp {
    type Snapshot = Self;

    fn snapshot(&self) -> Self::Snapshot {
        self.clone()
    }

    fn restore(&mut self, snapshot: Self::Snapshot) {
        *self = snapshot;
    }

    fn consolidation_step(&mut self, batch: &[ReplayItem], _k_passes: usize) -> Result<f32> {
        let labeled: Vec<(Vec<f32>, usize)> = batch
            .iter()
            .filter_map(|item| {
                let lbl = item.label_hint?;
                if item.dense_vec.len() == self.in_dim && lbl < self.num_classes {
                    Some((item.dense_vec.clone(), lbl))
                } else {
                    None
                }
            })
            .collect();
        Ok(self.train_batch(&labeled))
    }
}

/// Deterministic synthetic 4-class continual-learning task generator:
/// Task A = classes `{0, 1}`, Task B = classes `{2, 3}` with overlapping shared feature subspace.
pub fn generate_continual_task_data(
    seed: u64,
    per_class: usize,
) -> (Vec<(Vec<f32>, usize)>, Vec<(Vec<f32>, usize)>) {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed ^ 0xA1B2_C3D4_u64);
    let prototypes: [[f32; 16]; 4] = [
        [
            1.5, 1.5, 1.5, 1.5, -0.8, -0.8, -0.8, -0.8, 0.5, 0.5, 0.5, 0.5, 0.0, 0.0, 0.0, 0.0,
        ],
        [
            -1.5, -1.5, -1.5, -1.5, 0.8, 0.8, 0.8, 0.8, 0.5, 0.5, 0.5, 0.5, 0.0, 0.0, 0.0, 0.0,
        ],
        [
            0.8, 0.8, 0.8, 0.8, 0.0, 0.0, 0.0, 0.0, 1.5, 1.5, 1.5, 1.5, -1.0, -1.0, -1.0, -1.0,
        ],
        [
            -0.8, -0.8, -0.8, -0.8, 0.0, 0.0, 0.0, 0.0, -1.5, -1.5, -1.5, -1.5, 1.0, 1.0, 1.0, 1.0,
        ],
    ];

    let mut sample_class = |cls: usize, n: usize| -> Vec<(Vec<f32>, usize)> {
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            let mut v = vec![0.0f32; 16];
            for d in 0..16 {
                let noise = (rng.r#gen::<f32>() * 2.0 - 1.0) * 0.45;
                v[d] = prototypes[cls][d] + noise;
            }
            out.push((v, cls));
        }
        out
    };

    let mut task_a = sample_class(0, per_class);
    task_a.extend(sample_class(1, per_class));

    let mut task_b = sample_class(2, per_class);
    task_b.extend(sample_class(3, per_class));

    (task_a, task_b)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ForgettingExperimentReport {
    pub task_a_pre_pct: f64,
    pub no_replay_task_a_pct: f64,
    pub no_replay_task_b_pct: f64,
    pub dusk_task_a_pct: f64,
    pub dusk_task_b_pct: f64,
    pub forgetting_no_replay_pts: f64,
    pub forgetting_dusk_pts: f64,
    pub organs_distilled: usize,
    pub ks1_triggered_on_dusk: bool,
}

/// R07 runnable continual-learning benchmark comparing naive sequential Task A -> Task B
/// against Dusk consolidation (priority + generative replay + distillation + KS-1).
pub fn run_r07_forgetting_reduction_experiment(seed: u64) -> Result<ForgettingExperimentReport> {
    let (task_a_train, task_b_train) = generate_continual_task_data(seed, 30);
    let (task_a_probe, task_b_probe) = generate_continual_task_data(seed ^ 0xFFFF, 40);

    // 1. Train shared initial model on Task A.
    let mut base_mlp = ToyContinualMlp::new(16, 32, 4, 0.12, seed);
    for _ in 0..60 {
        base_mlp.train_batch(&task_a_train);
    }
    let task_a_pre_pct = base_mlp.evaluate_accuracy_pct(&task_a_probe);

    // 2. No-replay baseline: train sequentially on Task B only.
    let mut no_replay_mlp = base_mlp.clone();
    for _ in 0..120 {
        no_replay_mlp.train_batch(&task_b_train);
    }
    let no_replay_task_a_pct = no_replay_mlp.evaluate_accuracy_pct(&task_a_probe);
    let no_replay_task_b_pct = no_replay_mlp.evaluate_accuracy_pct(&task_b_probe);

    // 3. Dusk-assisted continual learner:
    //    Record Task A & Task B episodes into MemorySystem with synaptic tags, then consolidate via DuskEngine.
    let mut dusk_mlp = base_mlp.clone();
    let mut memory = MemorySystem::new();
    let mut ts = 1u64;
    for (x, y) in &task_a_train {
        memory.episodic.append(EpisodeRecord {
            id: 0,
            valid_from: ts,
            valid_to: None,
            recorded_at: ts,
            superseded_by: None,
            coord: [0.25; 4],
            text: format!("task_a episode label:{y}"),
            dense_vec: x.clone(),
            tag_strength: 0.95,
            drive_state: [0.0; 6],
            k_passes: 4,
            ccs: 0.5,
            links: Vec::new(),
            distilled_into: None,
            archived: false,
        })?;
        ts += 1;
    }
    for (x, y) in &task_b_train {
        memory.episodic.append(EpisodeRecord {
            id: 0,
            valid_from: ts,
            valid_to: None,
            recorded_at: ts,
            superseded_by: None,
            coord: [0.25; 4],
            text: format!("task_b episode label:{y}"),
            dense_vec: x.clone(),
            tag_strength: 0.95,
            drive_state: [0.0; 6],
            k_passes: 4,
            ccs: 0.5,
            links: Vec::new(),
            distilled_into: None,
            archived: false,
        })?;
        ts += 1;
    }

    let mut cfg = DuskConfig::default();
    cfg.seed = seed;
    cfg.replay.max_priority_items = 120;
    cfg.replay.imagined_variants_per_seed = 1;
    cfg.replay.imagined_noise_std = 0.05;
    cfg.distill.num_clusters = 4;
    cfg.consolidate.steps = 80;
    cfg.consolidate.ks1_max_drop_pts = 3.0;

    let engine = DuskEngine::new(cfg);
    let probes = vec![RetentionProbe::new(
        "task_a_retention",
        |m: &ToyContinualMlp| m.evaluate_accuracy_pct(&task_a_probe),
    )];
    let report = engine.run_dusk_cycle(&mut memory, &mut dusk_mlp, &probes, &[], &[], ts + 20)?;

    let dusk_task_a_pct = dusk_mlp.evaluate_accuracy_pct(&task_a_probe);
    let dusk_task_b_pct = dusk_mlp.evaluate_accuracy_pct(&task_b_probe);

    Ok(ForgettingExperimentReport {
        task_a_pre_pct,
        no_replay_task_a_pct,
        no_replay_task_b_pct,
        dusk_task_a_pct,
        dusk_task_b_pct,
        forgetting_no_replay_pts: task_a_pre_pct - no_replay_task_a_pct,
        forgetting_dusk_pts: (task_a_pre_pct - dusk_task_a_pct).max(0.0),
        organs_distilled: report.distill.organs_created.len(),
        ks1_triggered_on_dusk: report.consolidation.ks1_triggered,
    })
}
