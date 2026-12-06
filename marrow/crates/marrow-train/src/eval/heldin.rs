//! Fast GPU held-in ZPD validation loss (anti-overfitting monitor).

use anyhow::Result;
use marrow_cuda::CudaEnv;
use marrow_curriculum::PackedBatch;
use marrow_kernels::KernelBank;
use marrow_nn::LoopedTransformer;

/// Computes exact weighted cross-entropy loss (in nats per supervised token) over up to
/// `max_batches` held-in ZPD validation [`PackedBatch`]es using forward-only GPU
/// `LoopedTransformer::forward_logprobs_bf16` (zero backward graph, zero weight mutation).
///
/// Works seamlessly for BOTH Stage A0 full-LM validation batches (`weight = 1.0` on all
/// in-doc tokens) AND Stage A1/A2 assistant-masked SFT validation batches (`weight = 1.0`
/// strictly on assistant tokens, `0.0` on prompts/tool results/padding).
pub fn eval_heldin_val_loss(
    env: &CudaEnv,
    kb: &KernelBank,
    model: &LoopedTransformer,
    batches: &[PackedBatch],
    k_passes: usize,
    max_batches: usize,
) -> Result<f32> {
    if batches.is_empty() || max_batches == 0 {
        return Ok(0.0);
    }
    let k_eff = k_passes.clamp(1, model.cfg.max_lora_passes.max(1));
    let n_eval = batches.len().min(max_batches);
    let mut total_nll = 0.0f64;
    let mut total_weight = 0.0f64;

    for pb in &batches[..n_eval] {
        let n = pb.b * pb.t;
        if n == 0 || pb.input_ids.len() != n || pb.targets.len() != n || pb.weights.len() != n {
            continue;
        }
        let mut masked_targets = Vec::with_capacity(n);
        let mut active_in_batch = 0usize;
        for i in 0..n {
            if pb.targets[i] >= 0 && pb.weights[i] > 0.0 {
                masked_targets.push(pb.targets[i]);
                active_in_batch += 1;
            } else {
                masked_targets.push(-1);
            }
        }
        if active_in_batch == 0 {
            continue;
        }

        if model.cfg.use_bf16 {
            let lps = model.forward_logprobs_bf16(
                env,
                kb,
                &pb.input_ids,
                &masked_targets,
                pb.b,
                pb.t,
                k_eff,
            )?;
            for i in 0..n {
                let w = pb.weights[i];
                if masked_targets[i] >= 0 && w > 0.0 {
                    if !lps[i].is_finite() {
                        // Never silently drop NaN/-Inf validation logprobs and report 0.0,
                        // which would overwrite best_val_snapshot with a diverged model.
                        return Ok(f32::NAN);
                    }
                    total_nll += (-lps[i] as f64) * (w as f64);
                    total_weight += w as f64;
                }
            }
        } else {
            let met = model.forward_eval_lm(
                env,
                kb,
                &pb.input_ids,
                &masked_targets,
                pb.b,
                pb.t,
                k_eff,
                0,
            )?;
            if met.valid_tokens > 0 {
                if !met.loss.is_finite() {
                    return Ok(f32::NAN);
                }
                total_nll += met.loss * (met.valid_tokens as f64);
                total_weight += met.valid_tokens as f64;
            }
        }
    }

    if total_weight <= 0.0 {
        Ok(f32::NAN)
    } else {
        Ok((total_nll / total_weight) as f32)
    }
}
