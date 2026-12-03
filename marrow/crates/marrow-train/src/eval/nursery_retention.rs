//! Deterministic legacy `nursery` retention probe (KS-1 tracking).

use anyhow::Result;
use marrow_cuda::CudaEnv;
use marrow_kernels::KernelBank;
use marrow_nn::LoopedTransformer;
use marrow_token::prompt::{HAEC_SYSTEM_PROMPT, format_prompt_for_inference};
use marrow_token::{BOS_ID, ByteBpeTokenizer, EOT_ID};
use nursery::{
    Action, Stage as NurseryStage, generate_gcogs_episodes, generate_pragmatics_episodes,
};

pub(crate) fn format_nursery_actions(actions: &[Action]) -> String {
    let mut parts = Vec::with_capacity(actions.len());
    for a in actions {
        let s = match a {
            Action::Take { entity_id } => format!("TAKE({entity_id})"),
            Action::PutIn {
                item_id,
                container_id,
            } => format!("PUT_IN({item_id},{container_id})"),
            Action::PutOn {
                item_id,
                surface_id,
            } => format!("PUT_ON({item_id},{surface_id})"),
            Action::Give {
                entity_id,
                recipient,
            } => format!("GIVE({entity_id},{recipient})"),
            Action::Push {
                entity_id, manner, ..
            } => match manner {
                Some(m) => format!("PUSH({entity_id},{m})"),
                None => format!("PUSH({entity_id})"),
            },
            Action::Move { room_id, .. } => format!("MOVE({room_id})"),
            Action::Open { entity_id } => format!("OPEN({entity_id})"),
            Action::Close { entity_id } => format!("CLOSE({entity_id})"),
            Action::Say { utterance } => format!("SAY({utterance})"),
            Action::RunMachine { machine_id, .. } => format!("RUN({machine_id})"),
            Action::Point { entity_id } => format!("POINT({entity_id})"),
            Action::Ask { question } => format!("ASK({question})"),
            Action::Refuse { reason } => format!("REFUSE({reason})"),
            Action::Wait => "WAIT".to_string(),
        };
        parts.push(s);
    }
    parts.join(" ; ")
}

pub(crate) fn score_completion_mean_logprob(
    env: &CudaEnv,
    kb: &KernelBank,
    model: &LoopedTransformer,
    prompt_ids: &[u32],
    completion_ids: &[u32],
    k_passes: usize,
) -> Result<f64> {
    if prompt_ids.is_empty() || completion_ids.is_empty() {
        return Ok(f64::NEG_INFINITY);
    }
    let mut seq = Vec::with_capacity(prompt_ids.len() + completion_ids.len());
    seq.extend_from_slice(prompt_ids);
    seq.extend_from_slice(completion_ids);

    let t = seq.len() - 1;
    let input_ids: Vec<i32> = seq[..t].iter().map(|&id| id as i32).collect();
    let mut targets = vec![-1i32; t];
    let comp_start = prompt_ids.len() - 1;
    for i in comp_start..t {
        targets[i] = seq[i + 1] as i32;
    }

    if model.cfg.use_bf16 {
        let lps = model.forward_logprobs_bf16(env, kb, &input_ids, &targets, 1, t, k_passes)?;
        let active: Vec<f64> = lps[comp_start..t].iter().map(|&x| x as f64).collect();
        Ok(active.iter().sum::<f64>() / active.len().max(1) as f64)
    } else {
        let met = model.forward_eval_lm(env, kb, &input_ids, &targets, 1, t, k_passes, 0)?;
        Ok(-met.loss)
    }
}

/// Evaluates deterministic `nursery` G-COGS + Pragmatics retention probes for KS-1 tracking.
///
/// Takes `&LoopedTransformer` (no `&mut` required), so it can be called BOTH standalone AND
/// directly inside `marrow_dusk::RetentionProbe` closures! Returns exact accuracy in `[0.0, 1.0]`.
pub fn eval_legacy_nursery_retention(
    env: &CudaEnv,
    kb: &KernelBank,
    model: &LoopedTransformer,
    tok: &ByteBpeTokenizer,
    n_eps: usize,
) -> Result<f64> {
    if n_eps == 0 {
        return Ok(1.0);
    }
    let n_gcogs = (n_eps / 2).max(1);
    let n_prag = n_eps.saturating_sub(n_gcogs);

    let mut episodes = generate_gcogs_episodes(2026_0901, NurseryStage::SchoolAge, n_gcogs);
    if n_prag > 0 {
        episodes.extend(generate_pragmatics_episodes(
            2026_0902,
            NurseryStage::SchoolAge,
            n_prag,
        ));
    }

    let k_eval = 4usize.min(model.cfg.max_lora_passes.max(1));
    let mut passed = 0usize;
    let total = episodes.len();

    let canonical_targets: Vec<String> = episodes
        .iter()
        .map(|ep| {
            let act_str = format_nursery_actions(&ep.target_actions);
            if act_str.is_empty() {
                ep.target_response.clone()
            } else {
                format!("{act_str} | {}", ep.target_response)
            }
        })
        .collect();

    for (idx, ep) in episodes.iter().enumerate() {
        let user_msg = format!(
            "Scene: {}\nInstruction: {}\nRespond with the canonical grounded action.",
            ep.scene_prefix, ep.parent_utterance
        );
        let prompt = format_prompt_for_inference(HAEC_SYSTEM_PROMPT, &[("user", &user_msg)]);
        let mut prompt_ids = tok.encode_with_specials(&prompt);
        if prompt_ids.first().copied() != Some(BOS_ID) {
            prompt_ids.insert(0, BOS_ID);
        }

        let gold_str = &canonical_targets[idx];
        let mut gold_ids = tok.encode_with_specials(gold_str);
        gold_ids.push(EOT_ID);
        let gold_lp =
            score_completion_mean_logprob(env, kb, model, &prompt_ids, &gold_ids, k_eval)?;

        // Build 3 deterministic distinct distractors from other episodes + opposite fallback.
        let mut distractors: Vec<String> = Vec::with_capacity(3);
        for offset in 1..=total {
            if distractors.len() >= 3 {
                break;
            }
            let cand = &canonical_targets[(idx + offset * 3) % total];
            if cand != gold_str && !distractors.contains(cand) {
                distractors.push(cand.clone());
            }
        }
        while distractors.len() < 3 {
            let fallback = format!("WAIT | unrelated distractor #{}", distractors.len());
            if &fallback != gold_str {
                distractors.push(fallback);
            } else {
                distractors.push("CLOSE(9) | wrong action".to_string());
            }
        }

        let mut beats_all = gold_lp.is_finite();
        for dist in &distractors {
            let mut dist_ids = tok.encode_with_specials(dist);
            dist_ids.push(EOT_ID);
            let dist_lp =
                score_completion_mean_logprob(env, kb, model, &prompt_ids, &dist_ids, k_eval)?;
            if !(gold_lp > dist_lp) {
                beats_all = false;
                break;
            }
        }
        if beats_all {
            passed += 1;
        }
    }

    Ok(passed as f64 / total.max(1) as f64)
}
