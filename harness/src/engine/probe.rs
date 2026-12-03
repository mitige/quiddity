//! `probe_haec_neural_state`: one forward pass to read haec's next-token statistics and self-mirror.

use super::*;

impl EngineWorker {
    /// Runs a fast CUDA looped prefill probe through `haec-s2` to obtain its genuine `d=512`
    /// neural hidden state, Shannon entropy `H`, and special-token probabilities.
    pub(super) fn probe_haec_neural_state(
        &mut self,
        turns: &[(String, String)],
        mode: GenerationMode,
    ) -> Result<HaecProbeSignal> {
        let env = self
            .cuda
            .as_ref()
            .ok_or_else(|| anyhow!("CUDA environment not ready"))?;
        let kb = self
            .kb
            .as_ref()
            .ok_or_else(|| anyhow!("KernelBank not ready"))?;
        let loaded = self
            .loaded
            .as_mut()
            .ok_or_else(|| anyhow!("No checkpoint loaded"))?;

        let prompt = format_prompt_for_inference(HAEC_SYSTEM_PROMPT, turns);
        let mut prompt_u32 = loaded.tok.encode_with_specials(&prompt);
        if prompt_u32.first().copied() != Some(BOS_ID) {
            prompt_u32.insert(0, BOS_ID);
        }
        // Keep probe strictly within fast CUDA window (<= 768 tokens).
        if prompt_u32.len() > 768 {
            let tail_start = prompt_u32.len() - 767;
            let mut trimmed = Vec::with_capacity(768);
            trimmed.push(BOS_ID);
            trimmed.extend_from_slice(&prompt_u32[tail_start..]);
            prompt_u32 = trimmed;
        }

        let d = loaded.model.cfg.d_model;
        let k_probe = mode
            .k_max()
            .clamp(1, loaded.model.cfg.max_lora_passes.max(1));
        let max_t = prompt_u32.len() + 4;
        let mut cache = LoopedKvCache::new(env, &loaded.model.cfg, 1, max_t, k_probe)?;
        let prompt_i32: Vec<i32> = prompt_u32.iter().map(|&id| id as i32).collect();
        let logits_dev = loaded.model.prefill_bf16(
            env,
            kb,
            &mut cache,
            &prompt_i32,
            1,
            prompt_i32.len(),
            k_probe,
        )?;
        let logits_host = env.stream.clone_dtoh(&logits_dev)?;
        let hidden_state: Vec<f32> = env
            .stream
            .clone_dtoh(&cache.last_y_final.slice(0..d))?
            .into_iter()
            .map(|x| x.to_f32())
            .collect();

        let (entropy, refusal_prob, code_prob, retrieve_prob) = inspect_probe_logits(&logits_host);

        Ok(HaecProbeSignal {
            hidden_state,
            entropy,
            refusal_prob,
            code_prob,
            retrieve_prob,
            k_used: k_probe,
        })
    }
}

/// Computes Shannon entropy `H` and exact softmax probabilities on `REFUSE_ID`, `CODE_START_ID`,
/// and `RETRIEVE_START_ID` from `haec-s2`'s BF16 next-token logit vector.
pub(super) fn inspect_probe_logits(row_bf16: &[bf16]) -> (f32, f32, f32, f32) {
    if row_bf16.is_empty() {
        return (0.0, 0.0, 0.0, 0.0);
    }
    let mut max_raw = f32::NEG_INFINITY;
    for &x in row_bf16 {
        let xf = x.to_f32();
        if xf > max_raw {
            max_raw = xf;
        }
    }
    let mut sum_exp = 0.0f64;
    for &x in row_bf16 {
        sum_exp += ((x.to_f32() - max_raw) as f64).exp();
    }
    let log_z = max_raw as f64 + sum_exp.ln();
    let mut entropy = 0.0f64;
    for &x in row_bf16 {
        let lp = x.to_f32() as f64 - log_z;
        let p = lp.exp();
        if p > 1e-12 {
            entropy -= p * lp;
        }
    }
    let prob_of = |id: u32| -> f32 {
        row_bf16
            .get(id as usize)
            .map_or(0.0, |x| ((x.to_f32() as f64 - log_z).exp()) as f32)
    };
    (
        entropy as f32,
        prob_of(REFUSE_ID),
        prob_of(CODE_START_ID),
        prob_of(RETRIEVE_START_ID),
    )
}
