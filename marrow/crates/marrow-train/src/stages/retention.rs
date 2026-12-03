//! GPU `DuskEngine` consolidation and English log-prob retention probe.

use anyhow::Result;
use marrow_cuda::CudaEnv;
use marrow_curriculum::DialogueExample;
use marrow_dusk::{DuskConfig, DuskEngine, DuskReport, RetentionProbe};
use marrow_kernels::KernelBank;
use marrow_memory::{EpisodeRecord, MemorySystem};
use marrow_nn::LoopedTransformer;
use marrow_token::prompt::{HAEC_SYSTEM_PROMPT, format_prompt_for_inference};
use marrow_token::{BOS_ID, ByteBpeTokenizer, EOT_ID};
use rand::{Rng, SeedableRng};
use rand_xoshiro::Xoshiro256PlusPlus;

use crate::stages::helpers::strip_tag_block;
use crate::{GpuDuskConsolidator, eval_legacy_nursery_retention};

pub(crate) struct EnglishLogprobProbe {
    prompt_ids: Vec<u32>,
    gold_ids: Vec<u32>,
    distractor_ids: Vec<Vec<u32>>,
}

pub(crate) fn build_english_retention_probes(
    seed_en: &[DialogueExample],
    tok: &ByteBpeTokenizer,
    max_probes: usize,
) -> Vec<EnglishLogprobProbe> {
    if seed_en.is_empty() || max_probes == 0 {
        return Vec::new();
    }
    let n = seed_en.len().min(max_probes);
    let step = (seed_en.len() / n).max(1);
    let selected: Vec<&DialogueExample> = seed_en.iter().step_by(step).take(n).collect();
    let gold_answers: Vec<String> = selected
        .iter()
        .map(|ex| {
            let raw = ex
                .turns
                .iter()
                .rev()
                .find(|t| t.role == "assistant")
                .map(|t| t.content.as_str())
                .unwrap_or("");
            let cleaned = strip_tag_block(raw, "<think>", "</think>")
                .trim()
                .to_string();
            cleaned.chars().take(180).collect()
        })
        .collect();

    let mut probes = Vec::with_capacity(selected.len());
    for (idx, ex) in selected.iter().enumerate() {
        let user_msg = ex
            .turns
            .iter()
            .find(|t| t.role == "user")
            .map(|t| t.content.as_str())
            .unwrap_or("");
        let prompt = format_prompt_for_inference(HAEC_SYSTEM_PROMPT, &[("user", user_msg)]);
        let mut prompt_ids = tok.encode_with_specials(&prompt);
        if prompt_ids.first().copied() != Some(BOS_ID) {
            prompt_ids.insert(0, BOS_ID);
        }
        let mut gold_ids = tok.encode_with_specials(&gold_answers[idx]);
        gold_ids.push(EOT_ID);
        if gold_ids.len() < 2 {
            continue;
        }

        let mut distractor_ids = Vec::with_capacity(3);
        for offset in 1..=selected.len() {
            if distractor_ids.len() >= 3 {
                break;
            }
            let cand = &gold_answers[(idx + offset * 3) % selected.len()];
            if cand != &gold_answers[idx] && !cand.is_empty() {
                let mut d_ids = tok.encode_with_specials(cand);
                d_ids.push(EOT_ID);
                if d_ids.len() >= 2 {
                    distractor_ids.push(d_ids);
                }
            }
        }
        if !distractor_ids.is_empty() {
            probes.push(EnglishLogprobProbe {
                prompt_ids,
                gold_ids,
                distractor_ids,
            });
        }
    }
    probes
}

pub(crate) fn eval_english_logprob_retention(
    env: &CudaEnv,
    kb: &KernelBank,
    model: &LoopedTransformer,
    probes: &[EnglishLogprobProbe],
) -> Result<f64> {
    if probes.is_empty() {
        return Ok(1.0);
    }
    let k_eval = 4usize.min(model.cfg.max_lora_passes.max(1));
    let mut passed = 0usize;
    for p in probes {
        let gold_lp = score_completion_mean_lp(env, kb, model, &p.prompt_ids, &p.gold_ids, k_eval)?;
        let mut beats_all = gold_lp.is_finite();
        for dist in &p.distractor_ids {
            let d_lp = score_completion_mean_lp(env, kb, model, &p.prompt_ids, dist, k_eval)?;
            if !(gold_lp > d_lp) {
                beats_all = false;
                break;
            }
        }
        if beats_all {
            passed += 1;
        }
    }
    Ok(passed as f64 / probes.len() as f64)
}

pub(crate) fn score_completion_mean_lp(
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
    if seq.len() > 513 {
        seq.truncate(513);
    }
    let t = seq.len().saturating_sub(1);
    let comp_start = prompt_ids.len().saturating_sub(1);
    if t == 0 || comp_start >= t {
        return Ok(f64::NEG_INFINITY);
    }
    let input_ids: Vec<i32> = seq[..t].iter().map(|&id| id as i32).collect();
    let mut targets = vec![-1i32; t];
    for i in comp_start..t {
        targets[i] = seq[i + 1] as i32;
    }
    let lps = model.forward_logprobs_bf16(env, kb, &input_ids, &targets, 1, t, k_passes)?;
    let sum: f64 = lps[comp_start..t].iter().map(|&x| x as f64).sum();
    Ok(sum / (t - comp_start).max(1) as f64)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn run_gpu_dusk_consolidation(
    env: &CudaEnv,
    kb: &KernelBank,
    model: &mut LoopedTransformer,
    tok: &ByteBpeTokenizer,
    memory: &mut MemorySystem,
    anchor_dialogues: Vec<DialogueExample>,
    english_probes: &[EnglishLogprobProbe],
    lr: f32,
    batch_size: usize,
    seq_len: usize,
    ripple_k: usize,
    now_ts: u64,
    seed: u64,
) -> Result<DuskReport> {
    let mut dusk_cfg = DuskConfig::default();
    dusk_cfg.seed = seed;
    dusk_cfg.consolidate.steps = 6;
    dusk_cfg.consolidate.ripple_k = ripple_k.min(model.cfg.max_lora_passes.max(1));
    dusk_cfg.consolidate.ks1_max_drop_pts = 3.0;
    dusk_cfg.distill.num_clusters = 3;
    dusk_cfg.distill.min_cluster_size = 2;
    let dusk = DuskEngine::new(dusk_cfg);

    let mut target = GpuDuskConsolidator::new(env, kb, model, tok)
        .with_lr(lr)
        .with_batch_shape(batch_size.max(2), seq_len.clamp(128, 512))
        .with_max_k(ripple_k.max(1), ripple_k.clamp(1, 4))
        .with_anchor_dialogues(anchor_dialogues)
        .with_seed(seed);

    let mut probes: Vec<RetentionProbe<'_, GpuDuskConsolidator<'_>>> = vec![RetentionProbe::new(
        "legacy_nursery",
        |t: &GpuDuskConsolidator<'_>| {
            eval_legacy_nursery_retention(t.env, t.kb, t.model, t.tok, 20).unwrap_or(0.0) * 100.0
        },
    )];
    if !english_probes.is_empty() {
        probes.push(RetentionProbe::new(
            "english_retention",
            move |t: &GpuDuskConsolidator<'_>| {
                eval_english_logprob_retention(t.env, t.kb, t.model, english_probes).unwrap_or(0.0)
                    * 100.0
            },
        ));
    }

    dusk.run_dusk_cycle(memory, &mut target, &probes, &[], &[], now_ts)
}

pub(crate) fn build_memory_from_dialogues(
    examples: &[DialogueExample],
    priority_examples: &[DialogueExample],
    max_records: usize,
    seed: u64,
) -> Result<MemorySystem> {
    let mut memory = MemorySystem::new();
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
    let mut count = 0usize;

    let mut push_ex = |ex: &DialogueExample, tag: f32, ts: u64| -> Result<bool> {
        let user = ex
            .turns
            .iter()
            .find(|t| t.role == "user")
            .map(|t| t.content.as_str())
            .unwrap_or("");
        let asst = ex
            .turns
            .iter()
            .rev()
            .find(|t| t.role == "assistant")
            .map(|t| t.content.as_str())
            .unwrap_or("");
        if user.is_empty() || asst.is_empty() {
            return Ok(false);
        }
        let formatted = format!("<user>{user}<eot><assistant>{asst}<eot>");
        let mut dense = vec![0.0f32; 16];
        for (i, b) in formatted.bytes().take(256).enumerate() {
            dense[i % 16] += (b as f32) / 255.0;
        }
        let norm = dense.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-6);
        for x in &mut dense {
            *x /= norm;
        }
        memory.episodic.append(EpisodeRecord {
            id: 0,
            valid_from: ts,
            valid_to: None,
            recorded_at: ts,
            superseded_by: None,
            coord: [0.25; 4],
            text: formatted,
            dense_vec: dense,
            tag_strength: tag,
            drive_state: [0.1, 0.1, 0.0, 0.0, 0.2, 0.1],
            k_passes: 6,
            ccs: 0.78,
            links: Vec::new(),
            distilled_into: None,
            archived: false,
        })?;
        Ok(true)
    };

    for ex in priority_examples.iter().take(max_records / 2) {
        if push_ex(ex, 0.95, count as u64 + 1)? {
            count += 1;
        }
    }
    if !examples.is_empty() {
        let need = max_records.saturating_sub(count);
        for _ in 0..need {
            let idx = rng.gen_range(0..examples.len());
            let ex = &examples[idx];
            let tag = if ex.is_refusal || ex.is_anti_sycophancy || ex.requires_retrieve {
                0.85
            } else {
                0.65
            };
            if push_ex(ex, tag, count as u64 + 1)? {
                count += 1;
            }
        }
    }

    Ok(memory)
}
