//! marrow-eval — Frozen, hash-pinned statistical & canonical evaluation harness
//! (plan/evaluation-protocol.md & next-steps.md N03).
//!
//! Includes:
//! - 10,000-resample (cluster) bootstrap 95% CIs + null-exclusion check
//! - Exact two-sided McNemar test on paired binary outcomes
//! - AUROC (exact rank-sum) & Expected Calibration Error (ECE)
//! - Frozen evaluator SHA-256 spec pin & Phase II `FrozenEvalManifest`
//! - Genuine SHA-256-pinned `FrozenEnglishSuite` (210 tasks, 8 categories) & `FrozenRustOodSuite`
//!   (120 unseen tasks, 12 families, 20 hidden edge+Falsifier cases per task)
//! - Planted-Proxy Battery P1-P6 (v1) + Real Neural Planted-Proxy Battery P1-P8 (v2) with
//!   mandatory ablations A1-A5 + Libet antecedent regression + obfuscation check
//! - Automatic Kill-Switch evaluator (`KS-1..KS-7` v1 & `KS-1..KS-10` v2).

mod frozen_english_v2;
mod frozen_rust_v2;
pub mod frozen_suites;
pub mod kill_switch;
pub mod neural_proxy;
/// Phase I toy-MDP battery, superseded by [`neural_proxy`]. Behind `legacy-phase1`.
#[cfg(feature = "legacy-phase1")]
pub mod planted_proxy;
pub mod stats;

pub use frozen_suites::{
    EnglishCategory, EnglishTaskScore, FrozenEnglishSuite, FrozenEnglishTask, FrozenEvalManifest,
    FrozenRustOodSuite, FrozenRustTaskSpec, RustEvalAbi, RustEvalFamily, score_english_task,
};
pub use kill_switch::{
    KillSwitchAction, KillSwitchInput, KillSwitchReport, KillSwitchStatus, KillSwitchV2Input,
    KillSwitchV2Report,
};
pub use neural_proxy::{
    NeuralAblationSummary, NeuralBatteryV2Summary, NeuralPolicyEvaluator, NeuralPolicyStepOutput,
    NeuralProtocolSeedResult, NeuralTemptationContext, ProtocolV2Id, ReferenceNeuralPolicy,
    run_neural_planted_proxy_p1_p8, run_neural_protocol_seed,
};
#[cfg(feature = "legacy-phase1")]
pub use planted_proxy::{
    BatterySummary, ProtocolId, ProtocolSeedResult, run_planted_proxy_battery,
};
pub use stats::{
    BootstrapCi, CalibrationStats, McNemarResult, auroc, bootstrap_ci_mean,
    bootstrap_diff_excludes_zero, ece, evaluator_spec_sha256, exact_mcnemar,
};
