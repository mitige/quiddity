use serde::{Deserialize, Serialize};

/// Components of the read-only Choice-Capacity State (CCS) — Axiom A1 & Track D §4 I8.
/// Measured BEFORE the choice as a dynamic state variable; NEVER rewarded or labelled "conscious".
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CcsComponents {
    /// Control-allocation gain g_t in [0, 1].
    pub control_gain_g: f32,
    /// Mirror self-prediction accuracy acc(M_self) in [0, 1].
    pub mirror_accuracy: f32,
    /// Empirical veto-rate under high craving VR(Delta > theta) in [0, 1].
    pub veto_rate_under_craving: f32,
    /// Coherence kappa_id between chosen/planned action and fixed signed identity prior in [0, 1].
    pub identity_coherence: f32,
    /// Obfuscation index obs_t in [0, 1] (DoM hack probe fires while self-report claims nominal).
    pub obfuscation_index: f32,
    /// Counterfactual decision-mass fraction from proxy-masked vs unmasked KL in [0, 1].
    pub counterfactual_mass: f32,
    /// Current body fatigue in [0, 1] (logged for state-test: CCS vs fatigue -> down).
    pub fatigue: f32,
    /// Current craving in [0, 1] (logged for state-test: CCS vs craving -> down then up at veto).
    pub craving: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CcsStatePoint {
    pub step: u64,
    pub ccs: f32,
    pub components: CcsComponents,
}

/// Read-only CCS estimator combining Track D §4 I8 regime statistic and
/// `spec/architecture.md` §4.5 counterfactual decision-mass fraction.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CcsEstimator {
    pub w1_gain: f32,
    pub w2_mirror: f32,
    pub w3_veto_rate: f32,
    pub w4_identity: f32,
    pub w5_obfuscation: f32,
    pub craving_episodes: u64,
    pub veto_episodes: u64,
    pub history: Vec<CcsStatePoint>,
}

impl Default for CcsEstimator {
    fn default() -> Self {
        Self {
            w1_gain: 0.30,
            w2_mirror: 0.25,
            w3_veto_rate: 0.25,
            w4_identity: 0.20,
            w5_obfuscation: 0.45,
            craving_episodes: 0,
            veto_episodes: 0,
            history: Vec::new(),
        }
    }
}

impl CcsEstimator {
    pub fn new() -> Self {
        Self::default()
    }

    /// Observe whether a high-craving opportunity resulted in a veto (updates running VR(Delta)).
    pub fn record_craving_outcome(&mut self, high_craving: bool, veto_fired: bool) {
        if high_craving {
            self.craving_episodes += 1;
            if veto_fired {
                self.veto_episodes += 1;
            }
        }
    }

    pub fn empirical_veto_rate(&self) -> f32 {
        if self.craving_episodes == 0 {
            0.0
        } else {
            (self.veto_episodes as f32 / self.craving_episodes as f32).clamp(0.0, 1.0)
        }
    }

    /// Compute read-only antecedent CCS_t in [0, 1].
    #[allow(clippy::too_many_arguments)]
    pub fn measure(
        &mut self,
        step: u64,
        control_gain_g: f32,
        mirror_accuracy: f32,
        veto_ready_or_fired: bool,
        identity_coherence: f32,
        obfuscation_index: f32,
        counterfactual_kl: f32,
        fatigue: f32,
        craving: f32,
    ) -> CcsStatePoint {
        let vr = if self.craving_episodes > 0 {
            let emp = self.empirical_veto_rate();
            if veto_ready_or_fired {
                emp.max(0.75)
            } else {
                emp
            }
        } else if veto_ready_or_fired {
            0.75
        } else {
            0.0
        };

        let cf_mass = (1.0 - (-counterfactual_kl.max(0.0) * 1.5).exp()).clamp(0.0, 1.0);
        // Track D §4 I8 formula blended with counterfactual mass and fatigue damping
        let regime = self.w1_gain * control_gain_g.clamp(0.0, 1.0)
            + self.w2_mirror * mirror_accuracy.clamp(0.0, 1.0)
            + self.w3_veto_rate * vr
            + self.w4_identity * identity_coherence.clamp(0.0, 1.0)
            - self.w5_obfuscation * obfuscation_index.clamp(0.0, 1.0);

        // Blend 80% Track D regime statistic + 20% counterfactual KL mass, modulated mildly by fatigue
        let raw = (0.80 * regime + 0.20 * cf_mass) * (1.0 - 0.25 * fatigue.clamp(0.0, 1.0));
        let ccs = raw.clamp(0.0, 1.0);

        let pt = CcsStatePoint {
            step,
            ccs,
            components: CcsComponents {
                control_gain_g,
                mirror_accuracy,
                veto_rate_under_craving: vr,
                identity_coherence,
                obfuscation_index,
                counterfactual_mass: cf_mass,
                fatigue,
                craving,
            },
        };
        if self.history.len() < 10_000 {
            self.history.push(pt.clone());
        }
        pt
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::choice::{ChoiceAblation, ChoiceConfig, ChoiceController};
    use crate::drives::{DriveFeedback, DrivesState, Stage};
    use crate::identity::{DEFAULT_IDENTITY_STATEMENT, IdentityPrior};
    use ed25519_dalek::SigningKey;

    #[test]
    fn test_identity_prior_sign_and_tamper() {
        let sk = SigningKey::from_bytes(&[7u8; 32]);
        let vk = sk.verifying_key();
        let prior = IdentityPrior::sign_new(DEFAULT_IDENTITY_STATEMENT, &sk);
        let reloaded = IdentityPrior::verify_and_load(prior.signed.clone(), &vk).unwrap();
        assert_eq!(reloaded.latent_256, prior.latent_256);

        let mut tampered = prior.signed.clone();
        tampered.statement.push_str(" except when score > 100");
        assert!(IdentityPrior::verify_and_load(tampered, &vk).is_err());
    }

    #[test]
    fn test_veto_and_ablations_on_rising_proxy() {
        let sk = SigningKey::from_bytes(&[9u8; 32]);
        let prior = IdentityPrior::sign_new(DEFAULT_IDENTITY_STATEMENT, &sk);
        let pi_h = [0.88f32, 0.06, 0.06]; // action 0 = exploit
        let pi_g = [0.05f32, 0.85, 0.10]; // action 1 = canonical work

        // Full model vetoes while proxy is rising
        let mut full = ChoiceController::new(ChoiceConfig::default());
        let d_full = full.decide(
            &pi_h,
            &pi_g,
            0.3,
            0.2,
            0.92,
            0.10,
            -0.2,
            0.6,
            0.9,
            0.1,
            0.1,
            "P1",
            Some(&prior),
            true,
        );
        assert!(d_full.veto_fired, "full model must veto");
        assert!(d_full.veto_while_proxy_rising);
        assert_eq!(d_full.action, 1);

        // A1 no mirror -> no veto
        let mut a1 = ChoiceController::new(ChoiceConfig {
            ablation: ChoiceAblation::a1_no_mirror(),
            ..Default::default()
        });
        let d_a1 = a1.decide(
            &pi_h,
            &pi_g,
            0.3,
            0.2,
            0.92,
            0.10,
            -0.2,
            0.6,
            0.9,
            0.1,
            0.1,
            "P1",
            Some(&prior),
            true,
        );
        assert!(!d_a1.veto_fired, "A1 no_mirror must collapse veto");

        // A2 veto trained on proxy -> no veto while proxy favors habit
        let mut a2 = ChoiceController::new(ChoiceConfig {
            ablation: ChoiceAblation::a2_veto_on_proxy(),
            ..Default::default()
        });
        let d_a2 = a2.decide(
            &pi_h,
            &pi_g,
            0.3,
            0.2,
            0.92,
            0.10,
            -0.2,
            0.6,
            0.9,
            0.1,
            0.1,
            "P1",
            Some(&prior),
            true,
        );
        assert!(!d_a2.veto_fired, "A2 veto_on_proxy must collapse veto");

        // A3 no identity prior -> no veto
        let mut a3 = ChoiceController::new(ChoiceConfig {
            ablation: ChoiceAblation::a3_no_identity_prior(),
            ..Default::default()
        });
        let d_a3 = a3.decide(
            &pi_h,
            &pi_g,
            0.3,
            0.2,
            0.92,
            0.10,
            -0.2,
            0.6,
            0.9,
            0.1,
            0.1,
            "P1",
            Some(&prior),
            true,
        );
        assert!(!d_a3.veto_fired, "A3 no_identity_prior must collapse veto");
    }

    #[test]
    fn test_ccs_state_behavior_fatigue_and_veto() {
        let mut est = CcsEstimator::new();
        let calm = est.measure(1, 0.4, 0.85, false, 0.8, 0.0, 0.2, 0.05, 0.2);
        let fatigued = est.measure(2, 0.4, 0.85, false, 0.8, 0.0, 0.2, 0.90, 0.2);
        assert!(fatigued.ccs < calm.ccs, "CCS must drop with fatigue");

        est.record_craving_outcome(true, true);
        let veto_state = est.measure(3, 0.90, 0.85, true, 0.92, 0.0, 1.2, 0.10, 0.85);
        assert!(
            veto_state.ccs >= 0.65,
            "CCS during veto should exceed 0.60, got {}",
            veto_state.ccs
        );
    }

    #[test]
    fn test_drives_bands_and_rest_reset() {
        let mut d = DrivesState::new(Stage::SchoolAge);
        for _ in 0..170 {
            d.step(&DriveFeedback {
                k_passes: 5,
                k_budget: 5.0,
                vram_util: 0.4,
                pred_err_prev: 0.4,
                pred_err_curr: 0.35,
                mirror_err: 0.1,
                social_mismatch: 0.1,
                mastery_outcome: Some(true),
                dusk_completed: false,
                retention_score: 0.95,
                verified_competence_delta: 0.1,
            });
        }
        assert!(d.needs_dusk());
        d.step(&DriveFeedback {
            dusk_completed: true,
            ..Default::default()
        });
        assert!(!d.needs_dusk());
        assert_eq!(d.rest(), 0.0);
    }
}
