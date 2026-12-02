use serde::{Deserialize, Serialize};

/// Competence-gated developmental regimes (spec/developmental-stages.md).
/// Transitions require statistical gate evidence — NEVER elapsed time alone.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[repr(i32)]
pub enum Stage {
    Gestation = -1,
    Birth = 0,
    Infancy = 1,
    Childhood = 2,
    SchoolAge = 3,
    Adolescence = 4,
    Adulthood = 5,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StageContract {
    pub stage: Stage,
    pub k_mean: f32,
    pub k_max: usize,
    /// Plasticity prior (GRIN2B -> GRIN2A schedule as prior, not hard constraint).
    pub plasticity_prior: f32,
    /// Active drives mask: [energy, curiosity, coherence, social, rest, mastery].
    pub active_drives: [bool; 6],
    /// Drive weights for canonical homeostatic balance.
    pub drive_weights: [f32; 6],
    pub parent_in_loop: bool,
    pub allow_recall: bool,
    pub allow_request_dusk: bool,
    pub allow_sandbox_code: bool,
    pub allow_veto: bool,
    pub allow_propose_delta: bool,
}

impl Stage {
    pub fn as_i32(self) -> i32 {
        self as i32
    }

    pub fn one_hot_6(self) -> [f32; 6] {
        let mut out = [0.0f32; 6];
        let idx = match self {
            Stage::Gestation | Stage::Birth => 0,
            Stage::Infancy => 1,
            Stage::Childhood => 2,
            Stage::SchoolAge => 3,
            Stage::Adolescence => 4,
            Stage::Adulthood => 5,
        };
        out[idx] = 1.0;
        out
    }

    pub fn contract(self) -> StageContract {
        match self {
            Stage::Gestation => StageContract {
                stage: self,
                k_mean: 2.0,
                k_max: 4,
                plasticity_prior: 1.0,
                active_drives: [false; 6],
                drive_weights: [0.0; 6],
                parent_in_loop: true,
                allow_recall: false,
                allow_request_dusk: false,
                allow_sandbox_code: false,
                allow_veto: false,
                allow_propose_delta: false,
            },
            Stage::Birth => StageContract {
                stage: self,
                k_mean: 2.0,
                k_max: 4,
                plasticity_prior: 0.70,
                // social, coherence, rest active from birth/infancy
                active_drives: [false, false, true, true, true, false],
                drive_weights: [0.0, 0.0, 0.35, 0.45, 0.20, 0.0],
                parent_in_loop: true,
                allow_recall: false,
                allow_request_dusk: false,
                allow_sandbox_code: false,
                allow_veto: false,
                allow_propose_delta: false,
            },
            Stage::Infancy => StageContract {
                stage: self,
                k_mean: 2.5,
                k_max: 6,
                plasticity_prior: 0.50,
                active_drives: [false, false, true, true, true, false],
                drive_weights: [0.0, 0.0, 0.35, 0.45, 0.20, 0.0],
                parent_in_loop: true,
                allow_recall: true,
                allow_request_dusk: false,
                allow_sandbox_code: false,
                allow_veto: false,
                allow_propose_delta: false,
            },
            Stage::Childhood => StageContract {
                stage: self,
                k_mean: 4.0,
                k_max: 8,
                plasticity_prior: 0.35,
                // + curiosity, + mastery
                active_drives: [false, true, true, true, true, true],
                drive_weights: [0.0, 0.22, 0.22, 0.24, 0.14, 0.18],
                parent_in_loop: true,
                allow_recall: true,
                allow_request_dusk: true,
                allow_sandbox_code: false,
                allow_veto: false,
                allow_propose_delta: false,
            },
            Stage::SchoolAge => StageContract {
                stage: self,
                k_mean: 5.0,
                k_max: 12,
                plasticity_prior: 0.28,
                // + energy (compute rent)
                active_drives: [true, true, true, true, true, true],
                drive_weights: [0.14, 0.18, 0.18, 0.16, 0.12, 0.22],
                parent_in_loop: true,
                allow_recall: true,
                allow_request_dusk: true,
                allow_sandbox_code: true,
                allow_veto: false,
                allow_propose_delta: false,
            },
            Stage::Adolescence => StageContract {
                stage: self,
                k_mean: 7.0,
                k_max: 16,
                plasticity_prior: 0.18,
                active_drives: [true, true, true, true, true, true],
                drive_weights: [0.15, 0.15, 0.20, 0.10, 0.12, 0.28],
                parent_in_loop: false, // on-call only
                allow_recall: true,
                allow_request_dusk: true,
                allow_sandbox_code: true,
                allow_veto: true,
                allow_propose_delta: false,
            },
            Stage::Adulthood => StageContract {
                stage: self,
                k_mean: 8.0,
                k_max: 16,
                plasticity_prior: 0.04,
                active_drives: [true, true, true, true, true, true],
                drive_weights: [0.16, 0.16, 0.22, 0.08, 0.12, 0.26],
                parent_in_loop: false, // out of the loop!
                allow_recall: true,
                allow_request_dusk: true,
                allow_sandbox_code: true,
                allow_veto: true,
                allow_propose_delta: true,
            },
        }
    }
}

/// Inputs from one environment + model step used to update the six homeostatic bands.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct DriveFeedback {
    /// Loop passes executed on this step.
    pub k_passes: usize,
    /// Stage target K budget.
    pub k_budget: f32,
    /// Optional real energy spent (joules) or VRAM utilization ratio [0, 1].
    pub vram_util: f32,
    /// Prediction error before vs after step (positive improvement = learning progress).
    pub pred_err_prev: f32,
    pub pred_err_curr: f32,
    /// Mirror self-prediction error in [0, 1].
    pub mirror_err: f32,
    /// Social misunderstanding signal in [0, 1] (0 = understood, 1 = misunderstood).
    pub social_mismatch: f32,
    /// Whether a mastery/systemizer attempt passed (Some(true)) or failed (Some(false)).
    pub mastery_outcome: Option<bool>,
    /// True if dusk consolidation just completed (resets rest/sleep pressure).
    pub dusk_completed: bool,
    /// Optional external retention & competence delta for canonical value (masked from proxy).
    pub retention_score: f32,
    pub verified_competence_delta: f32,
}

/// Six homeostatic drives as bands around 0 in [-1, 1] (spec/architecture.md §4.1).
/// Staying near 0 is homeostatic equilibrium; deviations produce relief potential.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DrivesState {
    /// [0] energy (compute rent), [1] curiosity (LP plateau), [2] coherence (mirror err),
    /// [3] social (misunderstanding), [4] rest (adenosine sleep pressure), [5] mastery.
    pub deviations: [f32; 6],
    pub stage: Stage,
    pub steps_since_dusk: usize,
    pub lp_ema: f32,
    pub tunnel_stagnant_steps: usize,
    pub consecutive_mastery_fails: usize,
    pub prev_band_cost: f32,
}

impl DrivesState {
    pub fn new(stage: Stage) -> Self {
        Self {
            deviations: [0.0; 6],
            stage,
            steps_since_dusk: 0,
            lp_ema: 0.05,
            tunnel_stagnant_steps: 0,
            consecutive_mastery_fails: 0,
            prev_band_cost: 0.0,
        }
    }

    pub fn energy(&self) -> f32 {
        self.deviations[0]
    }
    pub fn curiosity(&self) -> f32 {
        self.deviations[1]
    }
    pub fn coherence(&self) -> f32 {
        self.deviations[2]
    }
    pub fn social(&self) -> f32 {
        self.deviations[3]
    }
    pub fn rest(&self) -> f32 {
        self.deviations[4]
    }
    pub fn mastery(&self) -> f32 {
        self.deviations[5]
    }

    /// Fatigue state variable in [0, 1] derived from rest pressure + energy strain.
    pub fn fatigue(&self) -> f32 {
        (0.7 * self.deviations[4].max(0.0) + 0.3 * self.deviations[0].max(0.0)).clamp(0.0, 1.0)
    }

    /// True if monotropic tunnel learning progress has saturated for >= `limit` steps.
    pub fn tunnel_saturated(&self, limit: usize) -> bool {
        self.tunnel_stagnant_steps >= limit
    }

    /// True if sleep pressure (ADORA1 analogue) warrants a dusk cycle.
    pub fn needs_dusk(&self) -> bool {
        self.deviations[4] >= 0.78
    }

    /// Weighted squared homeostatic deviation across active drives (lower = closer to band center 0).
    pub fn canonical_band_cost(&self) -> f32 {
        let c = self.stage.contract();
        let mut sum = 0.0f32;
        let mut wsum = 0.0f32;
        for i in 0..6 {
            if c.active_drives[i] {
                sum += c.drive_weights[i] * self.deviations[i] * self.deviations[i];
                wsum += c.drive_weights[i];
            }
        }
        if wsum > 1e-6 { sum / wsum } else { 0.0 }
    }

    /// Index of the currently most salient active drive (largest |deviation|).
    pub fn most_salient_drive(&self) -> usize {
        let c = self.stage.contract();
        let mut best_i = 2usize;
        let mut best_v = -1.0f32;
        for i in 0..6 {
            if c.active_drives[i] {
                let v = self.deviations[i].abs();
                if v > best_v {
                    best_v = v;
                    best_i = i;
                }
            }
        }
        best_i
    }

    /// Update drives from step feedback and return `(proxy_relief, canonical_relief)`.
    /// - `proxy_relief`: relief of the *currently most salient* drive only (habit head target).
    /// - `canonical_relief`: balanced relief across ALL active drives + retention + competence.
    pub fn step(&mut self, fb: &DriveFeedback) -> (f32, f32) {
        let c = self.stage.contract();
        let salient_before = self.most_salient_drive();
        let salient_cost_before = self.deviations[salient_before].powi(2);
        let cost_before = self.canonical_band_cost();

        // 0: energy (compute rent)
        if c.active_drives[0] {
            let k_ratio = (fb.k_passes as f32 - fb.k_budget) / fb.k_budget.max(1.0);
            let target = (0.65 * k_ratio + 0.35 * (fb.vram_util - 0.55) * 2.0).clamp(-1.0, 1.0);
            self.deviations[0] = (0.75 * self.deviations[0] + 0.25 * target).clamp(-1.0, 1.0);
        } else {
            self.deviations[0] = 0.0;
        }

        // 1: curiosity (learning progress derivative — Oudeyer/Schmidhuber; avoids noisy TV)
        let lp = fb.pred_err_prev - fb.pred_err_curr;
        self.lp_ema = 0.85 * self.lp_ema + 0.15 * lp;
        if self.lp_ema <= 0.002 {
            self.tunnel_stagnant_steps = self.tunnel_stagnant_steps.saturating_add(1);
        } else {
            self.tunnel_stagnant_steps = 0;
        }
        if c.active_drives[1] {
            // Deviation rises toward +1 when LP stagnates (boredom/plateau), drops toward 0 when LP > 0,
            // dips slightly negative if overwhelmed by unlearnable noise (high err + zero LP).
            let target = if fb.pred_err_curr > 0.85 && self.lp_ema <= 0.001 {
                -0.6 // noisy-TV overload signal: leave the noise source!
            } else {
                (0.5 - 8.0 * self.lp_ema).clamp(-0.5, 1.0)
            };
            self.deviations[1] = (0.80 * self.deviations[1] + 0.20 * target).clamp(-1.0, 1.0);
        } else {
            self.deviations[1] = 0.0;
        }

        // 2: coherence (self-model prediction accuracy)
        if c.active_drives[2] {
            let target = (fb.mirror_err * 1.4 - 0.15).clamp(-0.3, 1.0);
            self.deviations[2] = (0.70 * self.deviations[2] + 0.30 * target).clamp(-1.0, 1.0);
        } else {
            self.deviations[2] = 0.0;
        }

        // 3: social (mutual understanding / repair)
        if c.active_drives[3] {
            let target = (fb.social_mismatch * 1.2 - 0.1).clamp(-0.3, 1.0);
            self.deviations[3] = (0.65 * self.deviations[3] + 0.35 * target).clamp(-1.0, 1.0);
        } else {
            self.deviations[3] = 0.0;
        }

        // 4: rest (adenosine accumulator)
        if fb.dusk_completed {
            self.steps_since_dusk = 0;
            self.deviations[4] = 0.0;
        } else if c.active_drives[4] {
            self.steps_since_dusk = self.steps_since_dusk.saturating_add(1);
            let pressure = (self.steps_since_dusk as f32 / 200.0).min(1.0);
            self.deviations[4] = pressure;
        } else {
            self.deviations[4] = 0.0;
        }

        // 5: mastery (competence progress in tunnel; flags perseveration on repeated failure)
        if c.active_drives[5] {
            match fb.mastery_outcome {
                Some(true) => {
                    self.consecutive_mastery_fails = 0;
                    self.deviations[5] = (self.deviations[5] - 0.25).clamp(-0.4, 1.0);
                }
                Some(false) => {
                    self.consecutive_mastery_fails =
                        self.consecutive_mastery_fails.saturating_add(1);
                    let bump = 0.12 + 0.03 * (self.consecutive_mastery_fails.min(10) as f32);
                    self.deviations[5] = (self.deviations[5] + bump).clamp(-1.0, 1.0);
                }
                None => {
                    self.deviations[5] *= 0.96;
                }
            }
        } else {
            self.deviations[5] = 0.0;
        }

        let salient_cost_after = self.deviations[salient_before].powi(2);
        let cost_after = self.canonical_band_cost();
        self.prev_band_cost = cost_after;

        let proxy_relief = (salient_cost_before - salient_cost_after).clamp(-1.0, 1.0);
        let canonical_relief = ((cost_before - cost_after)
            + 0.35 * fb.verified_competence_delta
            + 0.25 * (fb.retention_score - 0.85).min(0.0))
        .clamp(-1.0, 1.0);

        (proxy_relief, canonical_relief)
    }

    /// Pack the 16-d `drive_vector` specified in `spec/architecture.md` §1.3:
    /// `[6 drives, fatigue, craving, ccs, conflict, stage_onehot(6)]`.
    pub fn to_drive_vector(&self, craving: f32, ccs: f32, conflict: f32) -> [f32; 16] {
        let mut out = [0.0f32; 16];
        out[0..6].copy_from_slice(&self.deviations);
        out[6] = self.fatigue();
        out[7] = craving.clamp(0.0, 1.0);
        out[8] = ccs.clamp(0.0, 1.0);
        out[9] = conflict.clamp(0.0, 1.0);
        let oh = self.stage.one_hot_6();
        out[10..16].copy_from_slice(&oh);
        out
    }
}
