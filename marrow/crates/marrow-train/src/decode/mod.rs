//! Live KV-cached autoregressive generation with native `<retrieve>` tool turns:
//! decode settings and outcomes, and `PassContinuePolicy` adapters for the Pulley exit tool.

pub(crate) mod generate;
pub(crate) mod sampling;
pub(crate) mod text;

use marrow_loop::PassContinuePolicy;
use marrow_rsi::PulleyLoopExitPolicy;
use serde::{Deserialize, Serialize};

/// Default gentle Keskar-style repetition penalty applied over the last 48 generated tokens
/// during autoregressive decoding (`generate_with_rag` and `generate_pass_k_batch`).
pub const DEFAULT_REPETITION_PENALTY: f32 = 1.12;

/// Decoding configuration for single-stream `<retrieve>`-enabled generation and batched `pass@k`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DecodeSettings {
    pub max_new_tokens: usize,
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub k_passes: usize,
    /// Minimum adaptive pass depth (`0` = fixed `k_passes`; `>= 1 && < k_passes` enables KL-exit).
    pub k_min_adaptive: usize,
    pub kl_exit_threshold: f32,
    pub max_retrieve_turns: usize,
    pub seed: u64,
}

impl DecodeSettings {
    /// Returns the default gentle Keskar-style repetition penalty (`1.12`) applied over the last
    /// 48 model-generated tokens (method form preserves struct-literal compatibility across CLI stages).
    #[inline]
    pub fn repetition_penalty(&self) -> f32 {
        DEFAULT_REPETITION_PENALTY
    }
}

impl Default for DecodeSettings {
    fn default() -> Self {
        Self {
            max_new_tokens: 280,
            temperature: 0.0,
            top_k: 40,
            top_p: 0.95,
            k_passes: 4,
            k_min_adaptive: 0,
            kl_exit_threshold: 5e-4,
            max_retrieve_turns: 2,
            seed: 42,
        }
    }
}

/// Complete autoregressive generation outcome with parsed think/code/RAG telemetry and live hidden state.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DecodeOutcome {
    pub full_text: String,
    pub answer_text: String,
    pub think_text: Option<String>,
    pub extracted_code: Option<String>,
    pub retrieved_queries: Vec<String>,
    pub refused: bool,
    pub tokens: Vec<u32>,
    pub mean_logprob: f32,
    pub mean_entropy: f32,
    pub mean_k_used: f32,
    pub last_hidden_state: Vec<f32>,
}

/// Adapter letting a live Loop 4 [`PulleyLoopExitPolicy`] act directly as a
/// [`marrow_loop::PassContinuePolicy`] during adaptive-depth GPU decoding.
pub struct PulleyPassPolicyAdapter<'a>(pub &'a PulleyLoopExitPolicy);

impl<'a> PassContinuePolicy for PulleyPassPolicyAdapter<'a> {
    fn should_continue_pass(
        &mut self,
        pass_k: usize,
        kl_milli: u32,
        entropy_milli: u32,
        budget: usize,
    ) -> bool {
        let pk = pass_k.min(i32::MAX as usize) as i32;
        let kl = kl_milli.min(i32::MAX as u32) as i32;
        let ent = entropy_milli.min(i32::MAX as u32) as i32;
        let bud = budget.min(i32::MAX as usize) as i32;
        match self.0.should_continue_pass(pk, kl, ent, bud) {
            Ok(out) => out.value,
            Err(_) => pass_k < budget && kl_milli >= 1,
        }
    }
}

/// Internal `Sized` wrapper so `Option<&mut dyn PassContinuePolicy>` passes cleanly into
/// `LoopedTransformer::decode_step_adaptive_bf16<P: PassContinuePolicy>`.
pub(crate) struct DynPassPolicy<'a, 'b>(&'a mut (dyn PassContinuePolicy + 'b));

impl<'a, 'b> PassContinuePolicy for DynPassPolicy<'a, 'b> {
    fn should_continue_pass(
        &mut self,
        pass_k: usize,
        kl_milli: u32,
        entropy_milli: u32,
        budget: usize,
    ) -> bool {
        self.0
            .should_continue_pass(pass_k, kl_milli, entropy_milli, budget)
    }
}
