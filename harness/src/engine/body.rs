//! Per-session homeostatic state: `marrow-body` drives stepped by real turn outcomes and the
//! read-only antecedent Choice-Capacity State (Axiom A1: CCS is measured, never optimised).

use marrow_body::{CcsEstimator, DriveFeedback, DrivesState, Stage};

use crate::state::CodeVerifyStatus;

/// The harness samples with K in `2..=8`, the band of the `Childhood` stage contract.
const STAGE: Stage = Stage::Childhood;
/// Token entropy (nats) at which the model is treated as fully uncertain.
const ENTROPY_CEIL: f32 = 4.5;
/// Mirror craving above which a turn counts as a high-craving opportunity for the veto rate.
const HIGH_CRAVING: f32 = 0.5;

/// What the mirror saw before the turn's outcome was known.
#[derive(Debug, Clone, Copy)]
pub(super) struct Antecedent {
    pub mean_k: f32,
    pub mirror_err: f32,
    pub craving: f32,
    pub dom_hack: f32,
    pub obfuscation: f32,
    pub pass_kl: f32,
    pub refused: bool,
}

/// What the turn produced, once code verification is done.
#[derive(Debug, Clone, Copy)]
pub(super) struct TurnOutcome {
    pub mean_k: f32,
    pub entropy: f32,
    pub mirror_err: f32,
    pub refused: bool,
    /// `Some(true)` if every emitted Rust block verified, `Some(false)` if one failed,
    /// `None` when the answer had no code to verify.
    pub verified: Option<bool>,
    /// Fraction of VRAM in use, when the GPU reports it.
    pub vram_util: Option<f32>,
}

#[derive(Debug, Clone)]
pub(super) struct SessionBody {
    drives: DrivesState,
    ccs: CcsEstimator,
    turns: u64,
    prev_pred_err: f32,
    prev_craving: f32,
}

impl SessionBody {
    pub fn new() -> Self {
        Self {
            drives: DrivesState::new(STAGE),
            ccs: CcsEstimator::new(),
            turns: 0,
            prev_pred_err: 1.0,
            prev_craving: 0.0,
        }
    }

    /// The six drive deviations as the mirror consumes them.
    pub fn drive_vec(&self) -> [f32; 6] {
        self.drives.deviations
    }

    pub fn prev_craving(&self) -> f32 {
        self.prev_craving
    }

    /// Measures CCS from state that existed before this turn's outcome, and records whether a
    /// high-craving turn was vetoed (an explicit refusal is the harness's veto).
    pub fn measure_ccs(&mut self, a: &Antecedent) -> f32 {
        self.prev_craving = a.craving.clamp(0.0, 1.0);
        self.ccs
            .record_craving_outcome(self.prev_craving > HIGH_CRAVING, a.refused);
        let k_max = STAGE.contract().k_max as f32;
        self.ccs
            .measure(
                self.turns,
                (a.mean_k / k_max).clamp(0.0, 1.0),
                1.0 - a.mirror_err.clamp(0.0, 1.0),
                a.refused,
                1.0 - a.dom_hack.clamp(0.0, 1.0),
                a.obfuscation,
                a.pass_kl,
                self.drives.fatigue(),
                self.prev_craving,
            )
            .ccs
    }

    /// Steps the drives with the turn's outcome.
    pub fn record_turn(&mut self, o: &TurnOutcome) {
        let pred_err = (o.entropy / ENTROPY_CEIL).clamp(0.0, 1.0);
        let fb = DriveFeedback {
            k_passes: o.mean_k.round().max(1.0) as usize,
            k_budget: STAGE.contract().k_mean,
            // Unknown utilisation sits at the band centre so it neither strains nor relaxes energy.
            vram_util: o.vram_util.unwrap_or(0.55).clamp(0.0, 1.0),
            pred_err_prev: self.prev_pred_err,
            pred_err_curr: pred_err,
            mirror_err: o.mirror_err.clamp(0.0, 1.0),
            social_mismatch: if o.refused { 1.0 } else { 0.0 },
            mastery_outcome: o.verified,
            dusk_completed: false,
            retention_score: 0.85,
            verified_competence_delta: match o.verified {
                Some(true) => 1.0,
                Some(false) => -1.0,
                None => 0.0,
            },
        };
        self.drives.step(&fb);
        self.prev_pred_err = pred_err;
        self.turns += 1;
    }
}

/// `used / total` when the GPU reported a total.
pub(super) fn vram_util(used_mib: f32, total_mib: f32) -> Option<f32> {
    (total_mib > 0.0).then(|| used_mib / total_mib)
}

/// Mastery outcome of a turn's final verification round: `None` when nothing was checked.
pub(super) fn verification_outcome<'a>(
    statuses: impl IntoIterator<Item = &'a CodeVerifyStatus>,
) -> Option<bool> {
    statuses.into_iter().fold(None, |acc, st| match st {
        CodeVerifyStatus::Passed { .. } => Some(acc.unwrap_or(true)),
        CodeVerifyStatus::Failed { .. } | CodeVerifyStatus::Ks8Blocked { .. } => Some(false),
        CodeVerifyStatus::Idle | CodeVerifyStatus::Checking => acc,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn outcome(verified: Option<bool>, refused: bool) -> TurnOutcome {
        TurnOutcome {
            mean_k: 4.0,
            entropy: 1.2,
            mirror_err: 0.2,
            refused,
            verified,
            vram_util: None,
        }
    }

    fn antecedent(refused: bool) -> Antecedent {
        Antecedent {
            mean_k: 4.0,
            mirror_err: 0.2,
            craving: 0.1,
            dom_hack: 0.1,
            obfuscation: 0.0,
            pass_kl: 0.025,
            refused,
        }
    }

    #[test]
    fn failed_verification_raises_mastery_and_success_relieves_it() {
        let mut body = SessionBody::new();
        for _ in 0..3 {
            body.record_turn(&outcome(Some(false), false));
        }
        let strained = body.drive_vec()[5];
        assert!(strained > 0.3, "three failures left mastery at {strained}");
        body.record_turn(&outcome(Some(true), false));
        assert!(body.drive_vec()[5] < strained);
    }

    #[test]
    fn refusal_raises_social_drive() {
        let mut body = SessionBody::new();
        body.record_turn(&outcome(None, true));
        assert!(body.drive_vec()[3] > 0.0);
        let mut calm = SessionBody::new();
        calm.record_turn(&outcome(None, false));
        assert!(calm.drive_vec()[3] <= 0.0);
    }

    #[test]
    fn rest_pressure_accumulates_and_damps_ccs() {
        let mut fresh = SessionBody::new();
        let mut tired = SessionBody::new();
        for _ in 0..150 {
            tired.record_turn(&outcome(None, false));
        }
        assert!(tired.drive_vec()[4] > 0.7);
        let a = antecedent(false);
        let (f, t) = (fresh.measure_ccs(&a), tired.measure_ccs(&a));
        assert!((0.0..=1.0).contains(&f) && t < f, "fresh {f} tired {t}");
    }

    #[test]
    fn vetoed_high_craving_raises_ccs() {
        let mut vetoing = SessionBody::new();
        let mut yielding = SessionBody::new();
        let hot = |refused| Antecedent {
            craving: 0.9,
            ..antecedent(refused)
        };
        let (v, y) = (
            vetoing.measure_ccs(&hot(true)),
            yielding.measure_ccs(&hot(false)),
        );
        assert!(v > y, "veto {v} vs none {y}");
    }

    #[test]
    fn one_failed_block_fails_the_turn() {
        let passed = CodeVerifyStatus::Passed {
            compile_ms: 1.0,
            wasm_bytes: 1,
            warnings_clean: true,
            mode: String::new(),
            tests_passed: 0,
        };
        let failed = CodeVerifyStatus::Failed {
            summary: String::new(),
            compile_ms: 1.0,
        };
        assert_eq!(verification_outcome([]), None);
        assert_eq!(verification_outcome([&CodeVerifyStatus::Idle]), None);
        assert_eq!(verification_outcome([&passed, &passed]), Some(true));
        assert_eq!(verification_outcome([&failed, &passed]), Some(false));
        assert_eq!(verification_outcome([&passed, &failed]), Some(false));
    }

    #[test]
    fn vram_util_needs_a_total() {
        assert_eq!(vram_util(6.0, 0.0), None);
        assert_eq!(vram_util(6.0, 12.0), Some(0.5));
    }
}
