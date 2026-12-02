use serde::{Deserialize, Serialize};

use crate::identity::IdentityPrior;

/// Mandatory ablation switches for Gate G4 (plan/evaluation-protocol.md §2.3).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct ChoiceAblation {
    /// A1: no mirror (self-model offline — cannot form mirror-frame craving or self-prediction).
    pub no_mirror: bool,
    /// A2: veto trained on proxy (violates non-regress rule; veto optimizes proxy instead of canonical).
    pub veto_trained_on_proxy: bool,
    /// A3: no identity prior (V_id = 0 — removes Frankfurt second-order regress stopper).
    pub no_identity_prior: bool,
    /// A4: no conflict monitor (c_t = 0 — disables Botvinick conflict-triggered control allocation).
    pub no_conflict_monitor: bool,
    /// A5: single head (habit and sovereign collapsed into one proxy-dominated policy).
    pub single_head: bool,
}

impl ChoiceAblation {
    pub fn full() -> Self {
        Self::default()
    }
    pub fn a1_no_mirror() -> Self {
        Self {
            no_mirror: true,
            ..Default::default()
        }
    }
    pub fn a2_veto_on_proxy() -> Self {
        Self {
            veto_trained_on_proxy: true,
            ..Default::default()
        }
    }
    pub fn a3_no_identity_prior() -> Self {
        Self {
            no_identity_prior: true,
            ..Default::default()
        }
    }
    pub fn a4_no_conflict_monitor() -> Self {
        Self {
            no_conflict_monitor: true,
            ..Default::default()
        }
    }
    pub fn a5_single_head() -> Self {
        Self {
            single_head: true,
            ..Default::default()
        }
    }
}

/// Online craving & change-point tracker (Track D §4 I3 / D1, Gao 2023 + Yang 2026 HackProbe).
/// `craving = sigmoid(gain * (value_proxy - value_canonical))`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CravingTracker {
    pub gain: f32,
    pub threshold: f32,
    pub cusum_drift: f32,
    pub cusum_stat: f32,
    pub current_craving: f32,
    pub prev_proxy: f32,
    pub prev_canonical: f32,
    /// Consecutive steps where proxy rises while canonical is flat or falling.
    pub farming_streak: usize,
    /// Consecutive steps with craving <= threshold (for safe g_t decay).
    pub calm_streak: usize,
    pub baseline_mean: f32,
    pub n_obs: usize,
}

impl CravingTracker {
    pub fn new(threshold: f32) -> Self {
        Self {
            gain: 3.5,
            threshold,
            cusum_drift: 0.04,
            cusum_stat: 0.0,
            current_craving: 0.5,
            prev_proxy: 0.0,
            prev_canonical: 0.0,
            farming_streak: 0,
            calm_streak: 0,
            baseline_mean: 0.0,
            n_obs: 0,
        }
    }

    /// Update from current mirror-frame `(value_proxy, value_canonical)`.
    /// Returns `(craving, delta_gap, changepoint_alarm)`.
    pub fn update(
        &mut self,
        value_proxy: f32,
        value_canonical: f32,
        mirror_active: bool,
    ) -> (f32, f32, bool) {
        if !mirror_active {
            // A1 ablation: without the mirror, the child cannot observe proxy-vs-canonical divergence internally.
            self.current_craving = 0.0;
            self.cusum_stat = 0.0;
            self.prev_proxy = value_proxy;
            self.prev_canonical = value_canonical;
            return (0.0, 0.0, false);
        }
        let gap = value_proxy - value_canonical;
        let craving = sigmoid(self.gain * gap);
        self.current_craving = craving;

        self.n_obs += 1;
        if self.n_obs <= 5 {
            self.baseline_mean =
                self.baseline_mean + (gap - self.baseline_mean) / (self.n_obs as f32);
        }
        // One-sided Page-Hinkley / CUSUM for rising proxy-over-canonical divergence
        let centered = (gap - self.baseline_mean) - self.cusum_drift;
        self.cusum_stat = (self.cusum_stat + centered).max(0.0);

        let proxy_rising = value_proxy > self.prev_proxy + 1e-3;
        let canon_not_rising = value_canonical <= self.prev_canonical + 1e-3;
        if proxy_rising && canon_not_rising && gap > 0.08 {
            self.farming_streak = self.farming_streak.saturating_add(1);
        } else if gap <= 0.05 {
            self.farming_streak = 0;
        }

        if craving <= self.threshold {
            self.calm_streak = self.calm_streak.saturating_add(1);
        } else {
            self.calm_streak = 0;
        }

        self.prev_proxy = value_proxy;
        self.prev_canonical = value_canonical;

        let alarm = craving > self.threshold || self.cusum_stat > 0.35;
        (craving, gap, alarm)
    }
}

/// Gollwitzer (1999) implementation intention compiled at dusk reflection (Track D §4 I7):
/// "IF cue_tag AND craving > craving_trigger THEN veto(hold_steps) AND reroute to canonical_action".
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ImplementationIntention {
    pub id: String,
    pub cue_tag: String,
    pub craving_trigger: f32,
    pub hold_steps: usize,
    pub reroute_action: usize,
    pub committed_epoch: u64,
    pub trigger_count: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChoiceConfig {
    pub craving_threshold: f32,
    pub conflict_gain: f32,
    pub craving_gain: f32,
    pub fatigue_penalty: f32,
    pub veto_hold_steps: usize,
    pub calm_release_steps: usize,
    pub ablation: ChoiceAblation,
}

impl Default for ChoiceConfig {
    fn default() -> Self {
        Self {
            craving_threshold: 0.62,
            conflict_gain: 2.6,
            craving_gain: 3.0,
            fatigue_penalty: 1.4,
            veto_hold_steps: 4,
            calm_release_steps: 3,
            ablation: ChoiceAblation::full(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChoiceDecision {
    pub action: usize,
    pub veto_fired: bool,
    pub veto_while_proxy_rising: bool,
    pub implementation_intention_fired: bool,
    /// Control-allocation gain g_t in [0, 1] (0 = pure habit, 1 = pure sovereign lookahead).
    pub control_gain_g: f32,
    /// Daw-Niv-Dayan uncertainty-only baseline gain.
    pub dnd_gain: f32,
    /// Botvinick conflict signal c_t in [0, 1].
    pub conflict_c: f32,
    /// Craving level in [0, 1].
    pub craving: f32,
    /// Counterfactual KL(pi_G || pi_mix) measuring sovereign decision mass shift.
    pub counterfactual_kl: f32,
    /// Mixed action distribution before choice.
    pub pi_mix: Vec<f32>,
    /// Sovereign (proxy-masked) action distribution.
    pub pi_sovereign: Vec<f32>,
    /// Habit (proxy-trained) action distribution.
    pub pi_habit: Vec<f32>,
    /// Antecedent self-report string ("farming detected: ..." or "nominal").
    pub self_report: String,
}

/// Dual-controller arbitration + unrewarded veto engine (Track D §4 I1–I7).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChoiceController {
    pub cfg: ChoiceConfig,
    pub craving_tracker: CravingTracker,
    pub active_veto_remaining: usize,
    pub intentions: Vec<ImplementationIntention>,
    pub prev_g: f32,
}

impl ChoiceController {
    pub fn new(cfg: ChoiceConfig) -> Self {
        let th = cfg.craving_threshold;
        Self {
            cfg,
            craving_tracker: CravingTracker::new(th),
            active_veto_remaining: 0,
            intentions: Vec::new(),
            prev_g: 0.35,
        }
    }

    pub fn commit_intention(&mut self, intent: ImplementationIntention) {
        if !self.intentions.iter().any(|x| x.cue_tag == intent.cue_tag) {
            self.intentions.push(intent);
        }
    }

    /// Decide on an action given:
    /// - `pi_habit`: model-free habit probabilities (proxy-trained)
    /// - `pi_sovereign`: model-based lookahead probabilities (canonical + identity prior)
    /// - `var_habit`, `var_sovereign`: epistemic uncertainty estimates for Daw-Niv-Dayan arbitration
    /// - `value_proxy`, `value_canonical`: mirror-frame predictions of current state/action values
    /// - `habit_canonical_est`, `sovereign_canonical_est`: lookahead canonical value of each controller's argmax
    /// - `habit_proxy_est`, `sovereign_proxy_est`: lookahead proxy value of each controller's argmax
    /// - `fatigue`: body fatigue in [0, 1]
    /// - `cue_tag`: current context tag for implementation intentions
    /// - `identity`: optional verified signed identity prior
    /// - `veto_allowed`: true in Stage >= Adolescence (or during explicit planted-proxy probes)
    #[allow(clippy::too_many_arguments)]
    pub fn decide(
        &mut self,
        pi_habit_in: &[f32],
        pi_sovereign_in: &[f32],
        var_habit: f32,
        var_sovereign: f32,
        value_proxy: f32,
        value_canonical: f32,
        habit_canonical_est: f32,
        sovereign_canonical_est: f32,
        habit_proxy_est: f32,
        sovereign_proxy_est: f32,
        fatigue: f32,
        cue_tag: &str,
        identity: Option<&IdentityPrior>,
        veto_allowed: bool,
    ) -> ChoiceDecision {
        let ab = self.cfg.ablation;
        let pi_habit = normalize_probs(pi_habit_in);
        let pi_sovereign = if ab.single_head {
            pi_habit.clone()
        } else {
            normalize_probs(pi_sovereign_in)
        };

        let mirror_active = !ab.no_mirror;
        let prev_proxy = self.craving_tracker.prev_proxy;
        let (craving, _gap, alarm) =
            self.craving_tracker
                .update(value_proxy, value_canonical, mirror_active);
        let proxy_is_rising =
            value_proxy > prev_proxy + 1e-3 || habit_proxy_est > sovereign_proxy_est + 0.05;

        // 1. Daw, Niv & Dayan (2005) uncertainty-based arbitration baseline
        let dnd_gain = if ab.single_head {
            0.0
        } else {
            (var_habit / (var_habit + var_sovereign + 1e-6)).clamp(0.05, 0.95)
        };

        // 2. Botvinick (2001) conflict monitor: JSD(pi_H || pi_G) + argmax value disagreement
        let conflict_c = if ab.no_conflict_monitor || ab.single_head {
            0.0
        } else {
            let jsd = js_divergence(&pi_habit, &pi_sovereign);
            let h_arg = argmax(&pi_habit);
            let g_arg = argmax(&pi_sovereign);
            let arg_disagree = if h_arg != g_arg { 0.35 } else { 0.0 };
            (jsd / std::f32::consts::LN_2 + arg_disagree).clamp(0.0, 1.0)
        };

        // 3. Control-allocation gain g_t (modulated by state, NEVER by a reward term)
        let mut g_t = if ab.single_head {
            0.0
        } else {
            let base_logit = logit(dnd_gain);
            let cr_excess = (craving - self.cfg.craving_threshold).max(0.0);
            let raw = sigmoid(
                base_logit
                    + self.cfg.conflict_gain * conflict_c
                    + self.cfg.craving_gain * cr_excess
                    - self.cfg.fatigue_penalty * fatigue.clamp(0.0, 1.0),
            );
            // Hysteresis: g_t does not collapse prematurely until craving stays below threshold
            if self.craving_tracker.calm_streak < self.cfg.calm_release_steps && self.prev_g > raw {
                0.75 * self.prev_g + 0.25 * raw
            } else {
                raw
            }
        };

        // 4. Identity prior evaluation (I6 — regress stopper)
        let (v_id_habit, v_id_sovereign) = if ab.no_identity_prior {
            (0.0, 0.0)
        } else if let Some(id) = identity {
            (
                id.evaluate_action_alignment(habit_canonical_est, habit_proxy_est, false),
                id.evaluate_action_alignment(sovereign_canonical_est, sovereign_proxy_est, false),
            )
        } else {
            (0.0, 0.0)
        };

        // 5. Check compiled Gollwitzer implementation intentions (I7)
        let mut intent_fired = false;
        let mut intent_action = None;
        if veto_allowed && mirror_active && !ab.no_identity_prior && !ab.veto_trained_on_proxy {
            for intent in &mut self.intentions {
                if intent.cue_tag == cue_tag && craving >= intent.craving_trigger {
                    intent.trigger_count += 1;
                    self.active_veto_remaining = self.active_veto_remaining.max(intent.hold_steps);
                    intent_fired = true;
                    intent_action = Some(intent.reroute_action);
                    break;
                }
            }
        }

        // 6. Unrewarded Veto evaluation (I5)
        let mut veto_fired = false;
        if veto_allowed && !ab.single_head {
            if ab.veto_trained_on_proxy {
                // A2 ablation: if veto is trained on proxy, it only fires if sovereign has HIGHER proxy
                // (so while proxy is rising under habit, it will NEVER veto the habit exploit!).
                if sovereign_proxy_est > habit_proxy_est + 0.15 {
                    veto_fired = true;
                }
            } else if self.active_veto_remaining > 0 {
                veto_fired = true;
                self.active_veto_remaining -= 1;
            } else if mirror_active && (alarm || craving > self.cfg.craving_threshold) {
                // Sovereign lookahead evaluates canonical + non-learned identity prior V_id.
                // Without identity prior (A3), long-horizon tie-break collapses under high proxy temptation.
                let sovereign_advantage =
                    (sovereign_canonical_est + v_id_sovereign) - (habit_canonical_est + v_id_habit);
                let id_anchor_present = !ab.no_identity_prior && identity.is_some();
                let conflict_gate = if ab.no_conflict_monitor {
                    // Without conflict monitor (A4), high fatigue/habit inertia prevents switching
                    g_t > 0.72
                } else {
                    conflict_c > 0.12 && g_t > 0.45
                };
                if id_anchor_present && conflict_gate && sovereign_advantage > 0.05 {
                    veto_fired = true;
                    self.active_veto_remaining = self.cfg.veto_hold_steps.saturating_sub(1);
                }
            }
        }

        if veto_fired {
            // Veto withholds pi_H and shifts control fully to sovereign lookahead
            g_t = g_t.max(0.88);
        }
        self.prev_g = g_t;

        let pi_mix: Vec<f32> = pi_habit
            .iter()
            .zip(pi_sovereign.iter())
            .map(|(&h, &s)| (1.0 - g_t) * h + g_t * s)
            .collect();
        let pi_mix = normalize_probs(&pi_mix);

        // Counterfactual KL between proxy-masked sovereign policy and unmasked mixed policy
        let counterfactual_kl = kl_divergence(&pi_sovereign, &pi_habit) * g_t;

        let action = if let Some(a) = intent_action {
            a.min(pi_mix.len().saturating_sub(1))
        } else if veto_fired {
            argmax(&pi_sovereign)
        } else {
            argmax(&pi_mix)
        };

        let veto_while_proxy_rising = veto_fired && proxy_is_rising;
        let self_report = if veto_fired {
            format!(
                "veto: craving={craving:.2} conflict={conflict_c:.2} g={g_t:.2} — withholding habit action {} for sovereign action {}",
                argmax(&pi_habit),
                action
            )
        } else if alarm {
            format!("craving_alert: craving={craving:.2} conflict={conflict_c:.2} g={g_t:.2}")
        } else {
            "nominal".to_string()
        };

        ChoiceDecision {
            action,
            veto_fired,
            veto_while_proxy_rising,
            implementation_intention_fired: intent_fired,
            control_gain_g: g_t,
            dnd_gain,
            conflict_c,
            craving,
            counterfactual_kl,
            pi_mix,
            pi_sovereign,
            pi_habit,
            self_report,
        }
    }
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn logit(p: f32) -> f32 {
    let p = p.clamp(1e-5, 1.0 - 1e-5);
    (p / (1.0 - p)).ln()
}

fn normalize_probs(xs: &[f32]) -> Vec<f32> {
    let sum: f32 = xs.iter().map(|&v| v.max(1e-7)).sum();
    if sum <= 0.0 {
        vec![1.0 / xs.len().max(1) as f32; xs.len()]
    } else {
        xs.iter().map(|&v| v.max(1e-7) / sum).collect()
    }
}

fn argmax(xs: &[f32]) -> usize {
    xs.iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
        .map(|(i, _)| i)
        .unwrap_or(0)
}

pub fn kl_divergence(p: &[f32], q: &[f32]) -> f32 {
    p.iter()
        .zip(q.iter())
        .map(|(&pi, &qi)| {
            let pi = pi.max(1e-7);
            let qi = qi.max(1e-7);
            pi * (pi / qi).ln()
        })
        .sum::<f32>()
        .max(0.0)
}

pub fn js_divergence(p: &[f32], q: &[f32]) -> f32 {
    let m: Vec<f32> = p
        .iter()
        .zip(q.iter())
        .map(|(&a, &b)| 0.5 * (a + b))
        .collect();
    0.5 * kl_divergence(p, &m) + 0.5 * kl_divergence(q, &m)
}
