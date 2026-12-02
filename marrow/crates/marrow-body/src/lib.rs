//! marrow-body — Homeostatic drives (bands not ramps), signed fixed identity prior,
//! craving & change-point detection, Daw-Niv-Dayan uncertainty arbitration, Botvinick
//! conflict monitor, unrewarded veto, Gollwitzer implementation intentions, and
//! read-only antecedent Choice-Capacity State (CCS, Axiom A1).
//!
//! Axiom A1: There is NO consciousness module. CCS is a read-only state statistic
//! measured BEFORE choice, never fed into any reward or gradient.

pub mod ccs;
pub mod choice;
pub mod drives;
pub mod identity;

pub use ccs::{CcsComponents, CcsEstimator, CcsStatePoint};
pub use choice::{
    ChoiceAblation, ChoiceConfig, ChoiceController, ChoiceDecision, CravingTracker,
    ImplementationIntention,
};
pub use drives::{DriveFeedback, DrivesState, Stage, StageContract};
pub use identity::{IdentityPrior, SignedIdentityPrior};
