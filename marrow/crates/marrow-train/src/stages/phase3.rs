//! Phase III scalable English pretraining, masked instruction SFT, and benchmark evaluator.
//!
//! Integrates 2025–2026 small-model efficiency breakthroughs into pure-CUDA Rust `marrow`:
//! - Zero-copy `memmap2` `u16` streaming shards ([`crate::shards::QShardReader`]) with strict
//!   decontamination against `FrozenEnglishSuite` (210), `FrozenRustOodSuite` (120), and BLiMP.
//! - Hybrid **Polar Express Muon** (+ optional **NorMuon**, `arXiv:2505.16932`) freeing AdamW `v`
//!   second-moment buffers (~101 MiB on `haec-S2`, ~201 MiB on `haec-M2`), vs matched AdamW.
//! - **Warmup-Stable-Decay (WSD)** or cosine LR schedules + true microbatch gradient accumulation.
//! - **Progressive depth recurrence** (`K_start -> [K_min..=K_max]`, *Closing the Loop* 2026).
//! - **Ouro-style Deep Loop Supervision** (`arXiv:2510.25741`) reusing cached `pass_h_prev` slots.
//! - Optional host-RAM **Engram + Canon-4** conditional memory sidecar (`arXiv:2601.07372`,
//!   0 MiB persistent GPU table VRAM, persisted atomically as `<ckpt>/model.engram`).
//! - **BLiMP** minimal-pair grammaticality evaluator (`sum` and `mean` log-prob + Wilson 95% CI).
//! - **LoopCD-Logits** (`arXiv:2610.02185`) paired A/B evaluator with exact two-sided McNemar test.

use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, bail};
use cradle::{WasmSandbox, WasmSandboxConfig};
use marrow_cuda::CudaEnv;
use marrow_cuda::provenance::{ProvenanceLedger, ProvenanceSpan};
use marrow_curriculum::{
    DialogueExample, DialogueTurn, PackedBatch, generate_dynamic_reading_comprehension,
    generate_heldin_zpd_english_probes, generate_nursery_retention_dialogues,
    generate_procedural_english, generate_procedural_rust, load_primord_inbox_corrections,
    pack_dialogue_batches,
};
use marrow_eval::{McNemarResult, NeuralBatteryV2Summary, exact_mcnemar};
use marrow_kernels::KernelBank;
use marrow_nn::{
    EngramConfig, HostEngramTable, LoopCdConfig, LoopedTransformer, ModelConfig, MuonConfig,
    MuonScratch, TrainableSnapshot, is_muon_matrix_param, release_muon_v_buffers,
    save_bf16_checkpoint, step_polar_express_muon,
};
use marrow_systemizer::RustcWasmCompiler;
use marrow_token::prompt::HAEC_SYSTEM_PROMPT;
use marrow_token::{BOS_ID, ByteBpeTokenizer, PAD_ID};
use rand::{Rng, SeedableRng};
use rand_xoshiro::Xoshiro256PlusPlus;
use serde::{Deserialize, Serialize};

use crate::eval::english::eval_frozen_english_v3;
use crate::shards::{DecontaminationIndex, QShardReader};
use crate::stages::helpers::{
    check_nvml_vram_ks2, load_dialogue_seeds, load_local_rag, load_signed_model_and_tokenizer,
    shuffle_indices, strip_special_control_tags, verify_frozen_manifest_if_present, wilson_95_ci,
    write_pretty_json,
};
use crate::stages::trainer::{cosine_lr_bounds, wsd_lr_bounds};
use crate::{
    DecodeSettings, FrozenEnglishEvalReport, FrozenRustEvalReport, eval_frozen_rust_ood,
    eval_legacy_nursery_retention, eval_neural_p1_p8, load_founder_signing_key,
};

pub const ENGRAM_SIDECAR_FILENAME: &str = "model.engram";

/// Options for `marrow phase3-pretrain`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Phase3PretrainOpts {
    /// Architecture when starting fresh: `"s2"`, `"m2"`, or `"l2"`. Ignored if `resume_ckpt` is set.
    pub arch: String,
    /// Optional signed checkpoint directory to resume/continue pretraining from.
    pub resume_ckpt: Option<PathBuf>,
    /// Tokenizer JSON path (required when starting fresh; ignored if resuming with bundled tokenizer).
    pub tokenizer_path: PathBuf,
    pub train_shard: PathBuf,
    pub val_shard: Option<PathBuf>,
    pub save_dir: PathBuf,
    /// Optimizer steps (`tokens_total = steps * grad_accum * batch_size * seq_len`).
    pub steps: usize,
    pub batch_size: usize,
    pub seq_len: usize,
    pub grad_accum: usize,
    /// `"muon"`, `"normuon"`, or `"adamw"`.
    pub optimizer: String,
    pub muon_lr: f32,
    pub adamw_lr: f32,
    pub min_lr_ratio: f32,
    pub weight_decay: f32,
    pub grad_clip: f32,
    /// `"wsd"` or `"cosine"`.
    pub lr_schedule: String,
    pub warmup_steps: usize,
    pub decay_frac: f32,
    /// Progressive depth start (`0` disables ramp and uses `[k_min..=k_max]` immediately).
    pub k_start: usize,
    pub k_min: usize,
    pub k_max: usize,
    pub k_ramp_frac: f32,
    pub k_eval: usize,
    pub bptt_cap: Option<usize>,
    /// Ouro-style deep loop supervision weight across intermediate BPTT passes (`0.0` = off).
    pub deep_sup_weight: f32,
    /// Host-RAM `Engram` buckets per head (`0` = disabled; e.g. `32768`, `65536`, `131072`).
    pub engram_buckets: usize,
    pub engram_lr: f32,
    pub engram_use_canon: bool,
    pub val_every: usize,
    pub val_batches: usize,
    pub save_every: usize,
    pub log_every: usize,
    pub pass_checkpoint: bool,
    pub restore_best_val: bool,
    pub seed: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PretrainMetricRow {
    pub step: usize,
    pub tokens_seen: u64,
    pub loss: f64,
    pub aux_loss: f64,
    pub val_loss: Option<f64>,
    pub val_ppl: Option<f64>,
    pub gnorm: f64,
    pub adamw_lr: f32,
    pub muon_lr: f32,
    pub k_passes: usize,
    pub tok_s: f64,
    pub vram_mib: f64,
    pub wall_s: f64,
    pub eta_s: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Phase3PretrainReport {
    pub arch: String,
    pub optimizer: String,
    pub lr_schedule: String,
    pub resume_ckpt: Option<String>,
    pub save_dir: String,
    pub checkpoint_sha256: String,
    pub total_params: usize,
    pub trainable_params: usize,
    pub engram_params: usize,
    pub engram_host_ram_mib: f64,
    pub muon_v_freed_mib: f64,
    pub steps: usize,
    pub batch_size: usize,
    pub seq_len: usize,
    pub grad_accum: usize,
    pub tokens_per_step: usize,
    pub tokens_seen: u64,
    pub k_start: usize,
    pub k_min: usize,
    pub k_max: usize,
    pub k_eval: usize,
    pub deep_sup_weight: f32,
    pub initial_loss: f64,
    pub final_loss: f64,
    pub mean_loss_last_25: f64,
    pub initial_val_loss: Option<f64>,
    pub initial_val_ppl: Option<f64>,
    pub best_val_loss: Option<f64>,
    pub best_val_ppl: Option<f64>,
    pub best_val_step: Option<usize>,
    pub final_val_loss: Option<f64>,
    pub final_val_ppl: Option<f64>,
    pub restored_best_val: bool,
    pub skipped_nonfinite_steps: usize,
    pub peak_vram_mib: f64,
    pub mean_tokens_per_sec: f64,
    pub wall_s: f64,
    pub joules: f64,
    pub metrics_jsonl: String,
}

/// Options for `marrow phase3-sft`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Phase3SftOpts {
    pub resume_ckpt: PathBuf,
    pub save_dir: PathBuf,
    pub smoltalk_jsonl: Option<PathBuf>,
    pub smoltalk_max: usize,
    pub blimp_jsonl: Option<PathBuf>,
    pub replay_shard: Option<PathBuf>,
    /// Fraction of training steps spent on raw pretraining shard replay (`0.0..0.5`).
    pub replay_frac: f32,
    pub pillars_per_cat: usize,
    pub dyn_reading: usize,
    /// Extra replication factor for `english_pragmatics` (`?` without `<refuse>`) and refusal contrast.
    pub pragmatics_boost: usize,
    pub rust_count: usize,
    pub nursery_count: usize,
    pub steps: usize,
    pub batch_size: usize,
    pub seq_len: usize,
    pub grad_accum: usize,
    /// `"muon"`, `"normuon"`, or `"adamw"`.
    pub optimizer: String,
    pub muon_lr: f32,
    pub adamw_lr: f32,
    pub engram_lr: f32,
    pub weight_decay: f32,
    pub grad_clip: f32,
    pub k_min: usize,
    pub k_max: usize,
    pub deep_sup_weight: f32,
    pub val_every: usize,
    pub val_batches: usize,
    pub restore_best_val: bool,
    pub peft_only: bool,
    pub seed: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Phase3SftReport {
    pub resume_ckpt: String,
    pub save_dir: String,
    pub checkpoint_sha256: String,
    pub optimizer: String,
    pub peft_only: bool,
    pub trainable_params: usize,
    pub total_params: usize,
    pub has_engram: bool,
    pub smoltalk_loaded: usize,
    pub smoltalk_decontaminated_dropped: usize,
    pub total_dialogues: usize,
    pub total_packed_batches: usize,
    pub replay_steps: usize,
    pub category_counts: BTreeMap<String, usize>,
    pub steps: usize,
    pub tokens_seen: u64,
    pub initial_loss: f64,
    pub final_loss: f64,
    pub initial_val_loss: Option<f64>,
    pub best_val_loss: Option<f64>,
    pub best_val_step: Option<usize>,
    pub final_val_loss: Option<f64>,
    pub restored_best_val: bool,
    pub peak_vram_mib: f64,
    pub mean_tokens_per_sec: f64,
    pub wall_s: f64,
    pub joules: f64,
}

/// Options for `marrow phase3-eval`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Phase3EvalOpts {
    pub ckpt_dir: PathBuf,
    pub out_json: PathBuf,
    pub val_shard: Option<PathBuf>,
    pub val_batches: usize,
    pub val_batch_size: usize,
    pub val_seq_len: usize,
    pub blimp_jsonl: Option<PathBuf>,
    pub blimp_max_per_uid: Option<usize>,
    pub blimp_batch_size: usize,
    pub eval_english: bool,
    pub max_english: Option<usize>,
    /// If `> 0.0`, also runs a paired `FrozenEnglishSuite` evaluation with LoopCD-Logits and
    /// computes exact two-sided McNemar statistics against greedy decoding.
    pub loopcd_alpha: f32,
    pub loopcd_early_pass: usize,
    pub loopcd_beta: f32,
    pub eval_rust: bool,
    pub max_rust: Option<usize>,
    pub rust_repair_turns: usize,
    pub eval_p1_p8: bool,
    pub p1_p8_seeds: usize,
    pub eval_nursery: usize,
    pub k_passes: usize,
    pub max_new_tokens: usize,
    pub seed: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BlimpUidBreakdown {
    pub total: usize,
    pub sum_correct: usize,
    pub sum_acc: f64,
    pub mean_correct: usize,
    pub mean_acc: f64,
    pub mean_sum_margin: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BlimpEvalReport {
    pub blimp_path: String,
    pub pairs_evaluated: usize,
    pub sum_correct: usize,
    pub sum_accuracy: f64,
    pub sum_ci95: (f64, f64),
    pub mean_correct: usize,
    pub mean_accuracy: f64,
    pub mean_ci95: (f64, f64),
    pub mean_sum_margin: f64,
    pub k_passes: usize,
    pub per_uid: BTreeMap<String, BlimpUidBreakdown>,
    pub wall_s: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ShardPplReport {
    pub shard_path: String,
    pub batches: usize,
    pub batch_size: usize,
    pub seq_len: usize,
    pub valid_tokens: usize,
    pub mean_loss: f64,
    pub ppl: f64,
    pub k_passes: usize,
    pub wall_s: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Phase3EvalReport {
    pub ckpt_dir: String,
    pub checkpoint_sha256: String,
    pub model_name: String,
    pub total_params: usize,
    pub vocab_size: usize,
    pub has_engram: bool,
    pub engram_params: usize,
    pub k_passes: usize,
    pub shard_ppl: Option<ShardPplReport>,
    pub blimp: Option<BlimpEvalReport>,
    pub english_greedy: Option<FrozenEnglishEvalReport>,
    pub english_loopcd: Option<FrozenEnglishEvalReport>,
    pub loopcd_alpha: Option<f32>,
    pub loopcd_vs_greedy_mcnemar: Option<McNemarResult>,
    pub rust_ood: Option<FrozenRustEvalReport>,
    pub neural_p1_p8: Option<NeuralBatteryV2Summary>,
    pub nursery_retention_acc: Option<f64>,
    pub peak_vram_mib: f64,
    pub wall_s: f64,
    pub joules: f64,
}

fn build_model_config_for_arch(arch: &str, vocab_size: usize, pass_ckpt: bool) -> Result<ModelConfig> {
    let mut cfg = match arch.to_ascii_lowercase().as_str() {
        "s2" | "haec-s2" => ModelConfig::haec_s2(),
        "m2" | "haec-m2" => ModelConfig::haec_m2(),
        "l2" | "haec-l2" => ModelConfig::haec_l2(),
        other => bail!("unknown --arch '{other}' (expected s2, m2, or l2)"),
    };
    cfg.vocab_size = vocab_size;
    if pass_ckpt {
        cfg.pass_level_checkpoint = true;
    }
    Ok(cfg)
}

fn alloc_muon_scratch_for_model(
    env: &CudaEnv,
    model: &LoopedTransformer,
    cfg: &MuonConfig,
) -> Result<MuonScratch> {
    let mut max_elems = 1usize;
    let mut max_small = 1usize;
    for p in model.all_params() {
        if p.is_trainable() && is_muon_matrix_param(p, cfg.orthogonalize_loras) {
            max_elems = max_elems.max(p.numel());
            max_small = max_small.max(p.shape[0].min(p.shape[1]));
        }
    }
    MuonScratch::new(env, max_elems, max_small)
}

fn scheduled_lr(
    schedule: &str,
    step: usize,
    total_steps: usize,
    peak_lr: f32,
    min_lr_ratio: f32,
    warmup_steps: usize,
    decay_frac: f32,
) -> f32 {
    let min_lr = peak_lr * min_lr_ratio.clamp(0.0, 1.0);
    match schedule.to_ascii_lowercase().as_str() {
        "cosine" => cosine_lr_bounds(step, total_steps, peak_lr, min_lr),
        _ => wsd_lr_bounds(step, total_steps, peak_lr, min_lr, warmup_steps, decay_frac),
    }
}

fn load_engram_sidecar_if_present(ckpt_dir: &Path, expected_d: usize) -> Result<Option<HostEngramTable>> {
    let p = ckpt_dir.join(ENGRAM_SIDECAR_FILENAME);
    if !p.exists() {
        return Ok(None);
    }
    let tbl = HostEngramTable::load_compact(&p)
        .with_context(|| format!("loading Engram sidecar {}", p.display()))?;
    if tbl.cfg.d_model != expected_d {
        bail!(
            "Engram sidecar {} d_model={} != model d_model={expected_d}",
            p.display(),
            tbl.cfg.d_model
        );
    }
    Ok(Some(tbl))
}

fn save_engram_sidecar_if_some(save_dir: &Path, engram: Option<&HostEngramTable>) -> Result<()> {
    if let Some(tbl) = engram {
        tbl.save_compact(save_dir.join(ENGRAM_SIDECAR_FILENAME))?;
    }
    Ok(())
}

/// Evaluates exact cross-entropy loss and perplexity over a deterministic strided grid of windows
/// from a `.qshard` file (with optional `HostEngramTable` active).
#[allow(clippy::too_many_arguments)]
pub fn eval_qshard_ppl(
    env: &CudaEnv,
    kb: &KernelBank,
    model: &LoopedTransformer,
    engram: Option<&HostEngramTable>,
    shard: &QShardReader,
    batch_size: usize,
    seq_len: usize,
    max_batches: usize,
    k_passes: usize,
) -> Result<ShardPplReport> {
    let t0 = Instant::now();
    let max_start = shard.len().saturating_sub(seq_len + 1);
    if max_start == 0 || max_batches == 0 || batch_size == 0 {
        bail!(
            "validation shard {} too small ({} tokens) for seq_len={seq_len}",
            shard.path.display(),
            shard.len()
        );
    }
    let total_windows = batch_size * max_batches;
    let stride = (max_start / total_windows.max(1)).max(1);
    let mut inputs = vec![0i32; batch_size * seq_len];
    let mut targets = vec![0i32; batch_size * seq_len];
    let mut starts = vec![0usize; batch_size];

    let mut weighted_loss_sum = 0.0f64;
    let mut valid_tokens_total = 0usize;
    let k_eff = k_passes.clamp(1, model.cfg.max_lora_passes.max(1));

    for bi in 0..max_batches {
        for slot in 0..batch_size {
            let win_idx = bi * batch_size + slot;
            starts[slot] = (win_idx * stride) % (max_start + 1);
        }
        shard.read_batch_into(&starts, seq_len, &mut inputs, &mut targets)?;
        let eng_dev = if let Some(tbl) = engram {
            let (h_eng, _) = tbl.forward_bf16(&inputs, batch_size, seq_len, false)?;
            Some(env.stream.clone_htod(&h_eng)?)
        } else {
            None
        };
        let met = model.forward_eval_lm_bf16_with_engram(
            env,
            kb,
            &inputs,
            &targets,
            eng_dev.as_ref(),
            batch_size,
            seq_len,
            k_eff,
            0,
        )?;
        if !met.loss.is_finite() {
            return Ok(ShardPplReport {
                shard_path: shard.path.display().to_string(),
                batches: bi + 1,
                batch_size,
                seq_len,
                valid_tokens: valid_tokens_total,
                mean_loss: f64::NAN,
                ppl: f64::NAN,
                k_passes: k_eff,
                wall_s: t0.elapsed().as_secs_f64(),
            });
        }
        weighted_loss_sum += met.loss * (met.valid_tokens as f64);
        valid_tokens_total += met.valid_tokens;
    }

    let mean_loss = if valid_tokens_total > 0 {
        weighted_loss_sum / (valid_tokens_total as f64)
    } else {
        f64::NAN
    };
    let ppl = if mean_loss.is_finite() {
        mean_loss.min(50.0).exp()
    } else {
        f64::NAN
    };
    Ok(ShardPplReport {
        shard_path: shard.path.display().to_string(),
        batches: max_batches,
        batch_size,
        seq_len,
        valid_tokens: valid_tokens_total,
        mean_loss,
        ppl,
        k_passes: k_eff,
        wall_s: t0.elapsed().as_secs_f64(),
    })
}

/// Runs held-out **BLiMP** minimal-pair grammaticality scoring (`P(good) > P(bad)`) in fast
/// batched BF16 forward passes with optional `HostEngramTable` active.
#[allow(clippy::too_many_arguments)]
pub fn eval_blimp_jsonl(
    env: &CudaEnv,
    kb: &KernelBank,
    model: &LoopedTransformer,
    engram: Option<&HostEngramTable>,
    tok: &ByteBpeTokenizer,
    blimp_path: &Path,
    max_per_uid: Option<usize>,
    batch_pairs: usize,
    k_passes: usize,
) -> Result<BlimpEvalReport> {
    let t0 = Instant::now();
    let f = File::open(blimp_path)
        .with_context(|| format!("opening BLiMP JSONL {}", blimp_path.display()))?;
    let mut uid_seen: BTreeMap<String, usize> = BTreeMap::new();
    let mut pairs: Vec<(String, Vec<u32>, Vec<u32>)> = Vec::new();
    let mut raw_rows: Vec<(String, String, String)> = Vec::new();

    for line_res in BufReader::new(f).lines() {
        let line = line_res?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let v: serde_json::Value = serde_json::from_str(trimmed)
            .with_context(|| format!("parsing BLiMP row in {}", blimp_path.display()))?;
        let Some(good) = v.get("sentence_good").and_then(|x| x.as_str()) else {
            continue;
        };
        let Some(bad) = v.get("sentence_bad").and_then(|x| x.as_str()) else {
            continue;
        };
        let uid = v
            .get("UID")
            .or_else(|| v.get("uid"))
            .and_then(|x| x.as_str())
            .unwrap_or("unknown")
            .to_string();
        let cnt = uid_seen.entry(uid.clone()).or_insert(0);
        if let Some(cap) = max_per_uid
            && *cnt >= cap
        {
            continue;
        }
        *cnt += 1;
        raw_rows.push((uid, good.to_string(), bad.to_string()));
    }

    if raw_rows.is_empty() {
        bail!("no BLiMP pairs found in {}", blimp_path.display());
    }

    let goods: Vec<&str> = raw_rows.iter().map(|(_, g, _)| g.as_str()).collect();
    let bads: Vec<&str> = raw_rows.iter().map(|(_, _, b)| b.as_str()).collect();
    let enc_g = tok.encode_batch(&goods);
    let enc_b = tok.encode_batch(&bads);
    for (((uid, _, _), g_ids), b_ids) in raw_rows
        .into_iter()
        .zip(enc_g.into_iter())
        .zip(enc_b.into_iter())
    {
        if !g_ids.is_empty() && !b_ids.is_empty() {
            pairs.push((uid, g_ids, b_ids));
        }
    }

    let k_eff = k_passes.clamp(1, model.cfg.max_lora_passes.max(1));
    let bp = batch_pairs.clamp(1, 32);
    let mut per_uid_acc: BTreeMap<String, (usize, usize, usize, f64)> = BTreeMap::new();
    let mut sum_correct_total = 0usize;
    let mut mean_correct_total = 0usize;
    let mut margin_sum_total = 0.0f64;

    for chunk in pairs.chunks(bp) {
        let b_seq = chunk.len() * 2;
        let max_len = chunk
            .iter()
            .map(|(_, g, b)| g.len().max(b.len()))
            .max()
            .unwrap_or(1)
            .clamp(1, 256);
        let mut input_ids = vec![PAD_ID as i32; b_seq * max_len];
        let mut targets = vec![-1i32; b_seq * max_len];
        let mut seq_lens = vec![0usize; b_seq];

        for (pi, (_, g_ids, b_ids)) in chunk.iter().enumerate() {
            for (side, ids) in [g_ids, b_ids].into_iter().enumerate() {
                let row = pi * 2 + side;
                let off = row * max_len;
                let len = ids.len().min(max_len);
                seq_lens[row] = len;
                input_ids[off] = BOS_ID as i32;
                targets[off] = ids[0] as i32;
                for ti in 1..len {
                    input_ids[off + ti] = ids[ti - 1] as i32;
                    targets[off + ti] = ids[ti] as i32;
                }
            }
        }

        let eng_dev = if let Some(tbl) = engram {
            let (h_eng, _) = tbl.forward_bf16(&input_ids, b_seq, max_len, false)?;
            Some(env.stream.clone_htod(&h_eng)?)
        } else {
            None
        };
        let lps = model.forward_logprobs_bf16_with_engram(
            env,
            kb,
            &input_ids,
            &targets,
            eng_dev.as_ref(),
            b_seq,
            max_len,
            k_eff,
        )?;

        for (pi, (uid, _, _)) in chunk.iter().enumerate() {
            let g_row = pi * 2;
            let b_row = pi * 2 + 1;
            let g_len = seq_lens[g_row].max(1);
            let b_len = seq_lens[b_row].max(1);
            let g_sum: f64 = lps[g_row * max_len..g_row * max_len + g_len]
                .iter()
                .map(|&x| x as f64)
                .sum();
            let b_sum: f64 = lps[b_row * max_len..b_row * max_len + b_len]
                .iter()
                .map(|&x| x as f64)
                .sum();
            let g_mean = g_sum / (g_len as f64);
            let b_mean = b_sum / (b_len as f64);
            let sc = usize::from(g_sum.is_finite() && b_sum.is_finite() && g_sum > b_sum);
            let mc = usize::from(g_mean.is_finite() && b_mean.is_finite() && g_mean > b_mean);
            let margin = if g_sum.is_finite() && b_sum.is_finite() {
                g_sum - b_sum
            } else {
                0.0
            };
            sum_correct_total += sc;
            mean_correct_total += mc;
            margin_sum_total += margin;
            let e = per_uid_acc.entry(uid.clone()).or_insert((0, 0, 0, 0.0));
            e.0 += 1;
            e.1 += sc;
            e.2 += mc;
            e.3 += margin;
        }
    }

    let n = pairs.len();
    let per_uid = per_uid_acc
        .into_iter()
        .map(|(uid, (tot, sc, mc, ms))| {
            let nf = tot.max(1) as f64;
            (
                uid,
                BlimpUidBreakdown {
                    total: tot,
                    sum_correct: sc,
                    sum_acc: sc as f64 / nf,
                    mean_correct: mc,
                    mean_acc: mc as f64 / nf,
                    mean_sum_margin: ms / nf,
                },
            )
        })
        .collect();

    Ok(BlimpEvalReport {
        blimp_path: blimp_path.display().to_string(),
        pairs_evaluated: n,
        sum_correct: sum_correct_total,
        sum_accuracy: sum_correct_total as f64 / n.max(1) as f64,
        sum_ci95: wilson_95_ci(sum_correct_total, n),
        mean_correct: mean_correct_total,
        mean_accuracy: mean_correct_total as f64 / n.max(1) as f64,
        mean_ci95: wilson_95_ci(mean_correct_total, n),
        mean_sum_margin: margin_sum_total / n.max(1) as f64,
        k_passes: k_eff,
        per_uid,
        wall_s: t0.elapsed().as_secs_f64(),
    })
}

fn eval_sft_val_batches_with_engram(
    env: &CudaEnv,
    kb: &KernelBank,
    model: &LoopedTransformer,
    engram: Option<&HostEngramTable>,
    batches: &[PackedBatch],
    k_passes: usize,
    max_batches: usize,
) -> Result<f64> {
    let take_n = batches.len().min(max_batches);
    if take_n == 0 {
        return Ok(f64::NAN);
    }
    let k_eff = k_passes.clamp(1, model.cfg.max_lora_passes.max(1));
    let mut sum_wloss = 0.0f64;
    let mut sum_w = 0.0f64;
    for pb in &batches[..take_n] {
        let eng_dev = if let Some(tbl) = engram {
            let (h_eng, _) = tbl.forward_bf16(&pb.input_ids, pb.b, pb.t, false)?;
            Some(env.stream.clone_htod(&h_eng)?)
        } else {
            None
        };
        let lps = model.forward_logprobs_bf16_with_engram(
            env,
            kb,
            &pb.input_ids,
            &pb.targets,
            eng_dev.as_ref(),
            pb.b,
            pb.t,
            k_eff,
        )?;
        for ((&lp, &tgt), &w) in lps.iter().zip(pb.targets.iter()).zip(pb.weights.iter()) {
            if tgt >= 0 && w > 0.0 {
                if !lp.is_finite() {
                    return Ok(f64::NAN);
                }
                sum_wloss += (-lp as f64) * (w as f64);
                sum_w += w as f64;
            }
        }
    }
    if sum_w <= 0.0 {
        Ok(f64::NAN)
    } else {
        Ok(sum_wloss / sum_w)
    }
}

/// Runs `marrow phase3-pretrain`: zero-copy `memmap2` `.qshard` causal LM pretraining with
/// Polar Express Muon / NorMuon / AdamW, WSD/Cosine schedule, gradient accumulation, progressive
/// depth recurrence (`K_start -> [K_min..=K_max]`), Ouro Deep Loop Supervision, and optional
/// host-RAM `Engram + Canon-4` conditional memory.
pub fn run_phase3_pretrain(repo_root: &Path, opts: Phase3PretrainOpts) -> Result<Phase3PretrainReport> {
    let t0 = Instant::now();
    let env = CudaEnv::new(0).context("CUDA init in phase3-pretrain")?;
    let kb = KernelBank::new(&env).context("KernelBank init in phase3-pretrain")?;
    let mut span = ProvenanceSpan::start("P3-PRE", "phase3_pretrain", env.nvml.as_ref());

    verify_frozen_manifest_if_present(repo_root)?;
    let sk = load_founder_signing_key(repo_root)?;
    let vk = sk.verifying_key();

    fs::create_dir_all(&opts.save_dir)
        .with_context(|| format!("creating save_dir {}", opts.save_dir.display()))?;

    let (mut model, tok, tok_json, mut engram_opt) = if let Some(ref ckpt) = opts.resume_ckpt {
        let (mut m, _man, t, tj) =
            load_signed_model_and_tokenizer(ckpt, &opts.tokenizer_path, &env, &kb, &vk)?;
        if opts.pass_checkpoint {
            m.cfg.pass_level_checkpoint = true;
        }
        let sidecar = load_engram_sidecar_if_present(ckpt, m.cfg.d_model)?;
        let eng = match (sidecar, opts.engram_buckets) {
            (Some(tbl), _) => Some(tbl),
            (None, nb) if nb > 0 => {
                let mut ecfg = EngramConfig::compact(m.cfg.d_model, nb);
                ecfg.use_canon_conv = opts.engram_use_canon;
                Some(HostEngramTable::new(ecfg, opts.seed ^ 0xE96A_A101)?)
            }
            (None, _) => None,
        };
        (m, t, tj, eng)
    } else {
        let t = ByteBpeTokenizer::load(&opts.tokenizer_path).with_context(|| {
            format!("loading tokenizer {}", opts.tokenizer_path.display())
        })?;
        let tj = serde_json::to_string_pretty(&t)?;
        let cfg = build_model_config_for_arch(&opts.arch, t.vocab_size, opts.pass_checkpoint)?;
        let m = LoopedTransformer::new(&env, cfg, opts.seed)?;
        let eng = if opts.engram_buckets > 0 {
            let mut ecfg = EngramConfig::compact(m.cfg.d_model, opts.engram_buckets);
            ecfg.use_canon_conv = opts.engram_use_canon;
            Some(HostEngramTable::new(ecfg, opts.seed ^ 0xE96A_A101)?)
        } else {
            None
        };
        (m, t, tj, eng)
    };

    let train_shard = QShardReader::open(&opts.train_shard, Some(&tok))?;
    let val_shard = match &opts.val_shard {
        Some(p) => Some(QShardReader::open(p, Some(&tok))?),
        None => None,
    };
    let max_train_start = train_shard.len().saturating_sub(opts.seq_len + 1);
    if max_train_start == 0 {
        bail!(
            "train shard {} too short ({} tok) for seq_len={}",
            train_shard.path.display(),
            train_shard.len(),
            opts.seq_len
        );
    }

    model.unfreeze_all(&env)?;
    model.reset_optimizer_state(&env)?;

    let opt_kind = opts.optimizer.to_ascii_lowercase();
    let use_muon = matches!(opt_kind.as_str(), "muon" | "normuon");
    let muon_cfg = MuonConfig {
        use_normuon: opt_kind == "normuon",
        ..MuonConfig::default()
    };
    let (mut muon_scratch, muon_v_freed_mib) = if use_muon {
        let freed = release_muon_v_buffers(&mut model, &muon_cfg);
        let sc = alloc_muon_scratch_for_model(&env, &model, &muon_cfg)?;
        (Some(sc), freed as f64 / (1024.0 * 1024.0))
    } else {
        if opt_kind != "adamw" {
            bail!("unknown --optimizer '{}' (expected muon, normuon, or adamw)", opts.optimizer);
        }
        (None, 0.0)
    };

    let total_params = model.total_param_count();
    let trainable_params = model.trainable_param_count();
    let engram_params = engram_opt.as_ref().map(|e| e.cfg.total_params()).unwrap_or(0);
    let engram_host_ram_mib = engram_opt
        .as_ref()
        .map(|e| e.host_ram_bytes() as f64 / (1024.0 * 1024.0))
        .unwrap_or(0.0);

    let grad_accum = opts.grad_accum.max(1);
    let bs = opts.batch_size.max(1);
    let seq_len = opts.seq_len.max(16);
    let tokens_per_step = bs * seq_len * grad_accum;
    let k_cap = model.cfg.max_lora_passes.max(1);
    let k_lo_target = opts.k_min.clamp(1, k_cap);
    let k_hi_target = opts.k_max.clamp(k_lo_target, k_cap);
    let k_start = if opts.k_start == 0 {
        k_hi_target
    } else {
        opts.k_start.clamp(1, k_hi_target)
    };
    let k_eval = opts.k_eval.clamp(1, k_cap);
    let ramp_steps = if k_start < k_hi_target && opts.k_ramp_frac > 0.0 {
        ((opts.steps as f32) * opts.k_ramp_frac.clamp(0.0, 0.9)).round() as usize
    } else {
        0
    };

    eprintln!(
        "[P3-PRE] {} | opt={} (v_freed={:.1}MiB) | sched={} | params={:.2}M (+engram {:.2}M, {:.1}MiB host RAM) | steps={} x ga={} x B={} x T={} = {:.2}M tok | K={}->{}..={} (eval={}) | deep_sup={:.2}",
        model.cfg.name,
        opt_kind,
        muon_v_freed_mib,
        opts.lr_schedule,
        total_params as f64 / 1e6,
        engram_params as f64 / 1e6,
        engram_host_ram_mib,
        opts.steps,
        grad_accum,
        bs,
        seq_len,
        (opts.steps as f64 * tokens_per_step as f64) / 1e6,
        k_start,
        k_lo_target,
        k_hi_target,
        k_eval,
        opts.deep_sup_weight
    );

    let metrics_path = opts.save_dir.join("metrics.jsonl");
    let mut metrics_w = BufWriter::new(
        OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(&metrics_path)?,
    );

    let mut initial_val_loss: Option<f64> = None;
    let mut initial_val_ppl: Option<f64> = None;
    let mut best_val_loss: Option<f64> = None;
    let mut best_val_ppl: Option<f64> = None;
    let mut best_val_step: Option<usize> = None;
    let mut final_val_loss: Option<f64> = None;
    let mut final_val_ppl: Option<f64> = None;
    let mut best_snap: Option<TrainableSnapshot> = None;
    let mut restored_best_val = false;

    if let Some(ref vs) = val_shard
        && opts.val_batches > 0
    {
        let r0 = eval_qshard_ppl(
            &env,
            &kb,
            &model,
            engram_opt.as_ref(),
            vs,
            bs.min(8),
            seq_len,
            opts.val_batches,
            k_eval,
        )?;
        if r0.mean_loss.is_finite() {
            initial_val_loss = Some(r0.mean_loss);
            initial_val_ppl = Some(r0.ppl);
            best_val_loss = Some(r0.mean_loss);
            best_val_ppl = Some(r0.ppl);
            best_val_step = Some(0);
            final_val_loss = Some(r0.mean_loss);
            final_val_ppl = Some(r0.ppl);
            eprintln!(
                "[P3-PRE] VAL step    0/{:<5} val_loss={:.4} val_ppl={:.2} (K={k_eval}, {} tok)",
                opts.steps, r0.mean_loss, r0.ppl, r0.valid_tokens
            );
        }
    }

    let mut rng = Xoshiro256PlusPlus::seed_from_u64(opts.seed ^ 0x517C_C1B7_2722_0A95);
    let mut inputs = vec![0i32; bs * seq_len];
    let mut targets = vec![0i32; bs * seq_len];
    let mut starts = vec![0usize; bs];
    let mut d_eng_dev = if engram_opt.is_some() {
        Some(env.alloc_bf16(bs * seq_len * model.cfg.d_model)?)
    } else {
        None
    };

    let mut tokens_seen = 0u64;
    let mut initial_loss = 0.0f64;
    let mut final_loss = 0.0f64;
    let mut recent_losses: Vec<f64> = Vec::with_capacity(25);
    let mut skipped_nonfinite_steps = 0usize;
    let mut peak_vram_mib = 0.0f64;
    let loss_weight = 1.0f32 / (grad_accum as f32);
    let t_train = Instant::now();

    for step in 0..opts.steps {
        let (k_lo, k_hi) = if ramp_steps > 0 && step < ramp_steps {
            let progress = (step + 1) as f64 / (ramp_steps as f64);
            let cur_hi = k_start + ((k_hi_target - k_start) as f64 * progress).floor() as usize;
            let cur_hi = cur_hi.clamp(k_start, k_hi_target);
            (k_start.min(cur_hi), cur_hi)
        } else {
            (k_lo_target, k_hi_target)
        };
        let k_passes = if k_lo == k_hi {
            k_lo
        } else {
            rng.gen_range(k_lo..=k_hi)
        };
        let k_bptt = match opts.bptt_cap {
            Some(cap) => k_passes.min(cap.max(1)),
            None => k_passes,
        };

        let cur_adamw_lr = scheduled_lr(
            &opts.lr_schedule,
            step,
            opts.steps,
            opts.adamw_lr,
            opts.min_lr_ratio,
            opts.warmup_steps,
            opts.decay_frac,
        );
        let cur_muon_lr = if use_muon {
            scheduled_lr(
                &opts.lr_schedule,
                step,
                opts.steps,
                opts.muon_lr,
                opts.min_lr_ratio,
                opts.warmup_steps,
                opts.decay_frac,
            )
        } else {
            0.0
        };
        let cur_eng_lr = scheduled_lr(
            &opts.lr_schedule,
            step,
            opts.steps,
            opts.engram_lr,
            opts.min_lr_ratio,
            opts.warmup_steps,
            opts.decay_frac,
        );

        model.zero_grads(&env)?;
        let mut step_loss_sum = 0.0f64;
        let mut step_aux_sum = 0.0f64;
        let mut step_finite = true;

        for _mb in 0..grad_accum {
            for s in &mut starts {
                *s = rng.gen_range(0..=max_train_start);
            }
            train_shard.read_batch_into(&starts, seq_len, &mut inputs, &mut targets)?;

            let (eng_dev, eng_cache) = if let Some(ref tbl) = engram_opt {
                let (h_eng, cache) = tbl.forward_bf16(&inputs, bs, seq_len, true)?;
                (Some(env.stream.clone_htod(&h_eng)?), cache)
            } else {
                (None, None)
            };

            let (met, aux_loss) = model.forward_backward_lm_bf16_v3(
                &env,
                &kb,
                &inputs,
                &targets,
                None,
                bs,
                seq_len,
                k_passes,
                k_bptt,
                loss_weight,
                opts.deep_sup_weight,
                eng_dev.as_ref(),
                d_eng_dev.as_mut(),
            )?;
            if !met.loss.is_finite() {
                step_finite = false;
                break;
            }
            step_loss_sum += met.loss;
            step_aux_sum += aux_loss;

            if let (Some(tbl), Some(cache), Some(d_dev)) =
                (engram_opt.as_mut(), eng_cache.as_ref(), d_eng_dev.as_ref())
            {
                let d_host = env.stream.clone_dtoh(d_dev)?;
                let _ = tbl.backward_and_step_bf16(
                    cache,
                    &d_host,
                    cur_eng_lr,
                    opts.weight_decay * 0.1,
                    opts.grad_clip,
                )?;
            }
        }

        if !step_finite {
            skipped_nonfinite_steps += 1;
            eprintln!(
                "[P3-PRE] WARN step {}/{}: skipped non-finite loss",
                step + 1,
                opts.steps
            );
            continue;
        }

        let gnorm = if let Some(ref mut sc) = muon_scratch {
            step_polar_express_muon(
                &mut model,
                &env,
                &kb,
                sc,
                cur_muon_lr,
                cur_adamw_lr,
                opts.weight_decay,
                opts.grad_clip,
                &muon_cfg,
            )?
        } else {
            model.adamw_step(&env, &kb, cur_adamw_lr, opts.weight_decay, opts.grad_clip)?
        };

        if !gnorm.is_finite() {
            skipped_nonfinite_steps += 1;
            eprintln!(
                "[P3-PRE] WARN step {}/{}: skipped non-finite grad_norm",
                step + 1,
                opts.steps
            );
            continue;
        }

        let step_loss = step_loss_sum / (grad_accum as f64);
        let step_aux = step_aux_sum / (grad_accum as f64);
        if tokens_seen == 0 {
            initial_loss = step_loss;
        }
        final_loss = step_loss;
        if recent_losses.len() == 25 {
            recent_losses.remove(0);
        }
        recent_losses.push(step_loss);
        tokens_seen += tokens_per_step as u64;

        let do_val = val_shard.is_some()
            && opts.val_every > 0
            && opts.val_batches > 0
            && ((step + 1) % opts.val_every == 0 || step + 1 == opts.steps);
        let mut row_val_loss = None;
        let mut row_val_ppl = None;

        if do_val && let Some(ref vs) = val_shard {
            model.release_training_cache();
            let vr = eval_qshard_ppl(
                &env,
                &kb,
                &model,
                engram_opt.as_ref(),
                vs,
                bs.min(8),
                seq_len,
                opts.val_batches,
                k_eval,
            )?;
            if vr.mean_loss.is_finite() {
                row_val_loss = Some(vr.mean_loss);
                row_val_ppl = Some(vr.ppl);
                final_val_loss = Some(vr.mean_loss);
                final_val_ppl = Some(vr.ppl);
                if best_val_loss.is_none_or(|b| vr.mean_loss < b) {
                    best_val_loss = Some(vr.mean_loss);
                    best_val_ppl = Some(vr.ppl);
                    best_val_step = Some(step + 1);
                    if opts.restore_best_val && engram_opt.is_none() {
                        let mut snap = model.snapshot_trainable(&env)?;
                        for (_, _, m, v) in &mut snap.tensors {
                            *m = None;
                            *v = None;
                        }
                        best_snap = Some(snap);
                    }
                }
            }
        }

        let log_every = opts.log_every.max(1);
        if step == 0 || (step + 1) % log_every == 0 || do_val || step + 1 == opts.steps {
            span.sample_vram();
            let vram = check_nvml_vram_ks2(&env)?;
            if vram > peak_vram_mib {
                peak_vram_mib = vram;
            }
            let elapsed = t_train.elapsed().as_secs_f64().max(1e-6);
            let tok_s = tokens_seen as f64 / elapsed;
            let rem_steps = opts.steps.saturating_sub(step + 1);
            let eta_s = if step + 1 > 0 {
                elapsed * (rem_steps as f64 / (step + 1) as f64)
            } else {
                0.0
            };
            let val_tag = match (row_val_loss, row_val_ppl) {
                (Some(vl), Some(vp)) => format!(" | val={vl:.4} ppl={vp:.2}"),
                _ => String::new(),
            };
            eprintln!(
                "[P3-PRE] step {:>5}/{:<5} tok={:>6.2}M loss={:.4} aux={:.4} gnorm={:.2} K={} lr={:.2e} mlr={:.2e} vram={:.0}MiB tok/s={:.0} eta={:.0}s{val_tag}",
                step + 1,
                opts.steps,
                tokens_seen as f64 / 1e6,
                step_loss,
                step_aux,
                gnorm,
                k_passes,
                cur_adamw_lr,
                cur_muon_lr,
                vram,
                tok_s,
                eta_s
            );
            let row = PretrainMetricRow {
                step: step + 1,
                tokens_seen,
                loss: step_loss,
                aux_loss: step_aux,
                val_loss: row_val_loss,
                val_ppl: row_val_ppl,
                gnorm,
                adamw_lr: cur_adamw_lr,
                muon_lr: cur_muon_lr,
                k_passes,
                tok_s,
                vram_mib: vram,
                wall_s: elapsed,
                eta_s,
            };
            writeln!(metrics_w, "{}", serde_json::to_string(&row)?)?;
            metrics_w.flush()?;
        }

        if opts.save_every > 0 && (step + 1) % opts.save_every == 0 && step + 1 < opts.steps {
            model.release_training_cache();
            let _ = save_bf16_checkpoint(
                &opts.save_dir,
                &env,
                &kb,
                &model,
                model.step,
                3,
                Some(&tok_json),
                Some(&sk),
            )?;
            save_engram_sidecar_if_some(&opts.save_dir, engram_opt.as_ref())?;
            eprintln!(
                "[P3-PRE] Saved rolling signed checkpoint at step {} -> {}",
                step + 1,
                opts.save_dir.display()
            );
        }
    }

    if opts.restore_best_val
        && let (Some(snap), Some(bv), Some(fv), Some(bs_step)) = (
            best_snap.as_ref(),
            best_val_loss,
            final_val_loss,
            best_val_step,
        )
        && bs_step < opts.steps
        && fv > bv
    {
        model.release_training_cache();
        model.restore_trainable(&env, &kb, snap)?;
        restored_best_val = true;
        eprintln!(
            "[P3-PRE] Restored best-val snapshot from step {bs_step} ({fv:.4} -> {bv:.4})"
        );
    }

    model.release_training_cache();
    let saved_m = save_bf16_checkpoint(
        &opts.save_dir,
        &env,
        &kb,
        &model,
        model.step,
        3,
        Some(&tok_json),
        Some(&sk),
    )?;
    save_engram_sidecar_if_some(&opts.save_dir, engram_opt.as_ref())?;

    let wall_s = t0.elapsed().as_secs_f64();
    let train_s = t_train.elapsed().as_secs_f64().max(1e-6);
    let mean_tokens_per_sec = tokens_seen as f64 / train_s;
    let mean_loss_last_25 = if recent_losses.is_empty() {
        final_loss
    } else {
        recent_losses.iter().sum::<f64>() / recent_losses.len() as f64
    };
    let prov = span.finish(
        wall_s,
        format!(
            "phase3_pretrain arch={} opt={} tok={} loss={:.4} val={:?} ds={:.2} eng={}",
            model.cfg.name,
            opt_kind,
            tokens_seen,
            mean_loss_last_25,
            best_val_loss,
            opts.deep_sup_weight,
            opts.engram_buckets
        ),
    );
    ProvenanceLedger::new(repo_root.join("results/provenance.jsonl")).append(&prov)?;

    let report = Phase3PretrainReport {
        arch: model.cfg.name.clone(),
        optimizer: opt_kind,
        lr_schedule: opts.lr_schedule.clone(),
        resume_ckpt: opts.resume_ckpt.map(|p| p.display().to_string()),
        save_dir: opts.save_dir.display().to_string(),
        checkpoint_sha256: saved_m.safetensors_sha256,
        total_params,
        trainable_params,
        engram_params,
        engram_host_ram_mib,
        muon_v_freed_mib,
        steps: opts.steps,
        batch_size: bs,
        seq_len,
        grad_accum,
        tokens_per_step,
        tokens_seen,
        k_start,
        k_min: k_lo_target,
        k_max: k_hi_target,
        k_eval,
        deep_sup_weight: opts.deep_sup_weight,
        initial_loss,
        final_loss,
        mean_loss_last_25,
        initial_val_loss,
        initial_val_ppl,
        best_val_loss,
        best_val_ppl,
        best_val_step,
        final_val_loss,
        final_val_ppl,
        restored_best_val,
        skipped_nonfinite_steps,
        peak_vram_mib: peak_vram_mib.max(prov.peak_vram_mib),
        mean_tokens_per_sec,
        wall_s,
        joules: prov.joules,
        metrics_jsonl: metrics_path.display().to_string(),
    };
    write_pretty_json(&opts.save_dir.join("phase3_pretrain_report.json"), &report)?;
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(report)
}

fn load_decontaminated_smoltalk(
    path: &Path,
    max_items: usize,
    decontam: &DecontaminationIndex,
) -> Result<(Vec<DialogueExample>, usize)> {
    if max_items == 0 || !path.exists() {
        return Ok((Vec::new(), 0));
    }
    let f = File::open(path).with_context(|| format!("opening SmolTalk JSONL {}", path.display()))?;
    let mut by_cat: BTreeMap<String, Vec<DialogueExample>> = BTreeMap::new();
    let per_cat_cap = (max_items / 2).max(500);
    let mut dropped = 0usize;

    for (idx, line_res) in BufReader::new(f).lines().enumerate() {
        let line = line_res?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let Ok(v) = serde_json::from_str::<serde_json::Value>(trimmed) else {
            continue;
        };
        let cat = v
            .get("category")
            .and_then(|x| x.as_str())
            .unwrap_or("general")
            .to_string();
        if by_cat.get(&cat).is_some_and(|vec| vec.len() >= per_cat_cap) {
            continue;
        }
        let Some(msgs) = v.get("messages").and_then(|x| x.as_array()) else {
            continue;
        };
        let mut turns = vec![DialogueTurn::system(HAEC_SYSTEM_PROMPT)];
        let mut combined = String::new();
        let mut pending_task_instr: Option<String> = None;
        let mut has_user = false;
        let mut has_asst = false;
        for m in msgs.iter().take(6) {
            let role = m.get("role").and_then(|x| x.as_str()).unwrap_or("");
            let content = m.get("content").and_then(|x| x.as_str()).unwrap_or("");
            let cleaned = strip_special_control_tags(content);
            if cleaned.is_empty() || cleaned.len() > 2_400 {
                continue;
            }
            combined.push_str(&cleaned);
            combined.push('\n');
            match role {
                "system" if !has_user => {
                    pending_task_instr = Some(cleaned);
                }
                "user" => {
                    let msg_text = if let Some(instr) = pending_task_instr.take() {
                        format!("{instr}\n\n{cleaned}")
                    } else {
                        cleaned
                    };
                    turns.push(DialogueTurn::user(msg_text));
                    has_user = true;
                }
                "assistant" => {
                    turns.push(DialogueTurn::assistant(cleaned));
                    has_asst = true;
                }
                _ => {}
            }
        }
        if !has_user || !has_asst || turns.len() < 3 {
            continue;
        }
        if decontam.is_contaminated(&combined) {
            dropped += 1;
            continue;
        }
        by_cat.entry(cat.clone()).or_default().push(DialogueExample {
            id: format!("smoltalk_{idx:06}"),
            category: format!("smoltalk_{cat}"),
            turns,
            requires_retrieve: false,
            is_refusal: false,
            is_anti_sycophancy: false,
            rust_code: None,
        });
    }

    // Round-robin stratify across all categories up to `max_items`.
    let mut out = Vec::with_capacity(max_items);
    let mut round = 0usize;
    let keys: Vec<String> = by_cat.keys().cloned().collect();
    while out.len() < max_items {
        let mut added = false;
        for k in &keys {
            if let Some(vec) = by_cat.get(k)
                && round < vec.len()
            {
                out.push(vec[round].clone());
                added = true;
                if out.len() >= max_items {
                    break;
                }
            }
        }
        if !added {
            break;
        }
        round += 1;
    }
    Ok((out, dropped))
}

/// Runs `marrow phase3-sft`: bug-free masked instruction SFT mixing decontaminated SmolTalk
/// dialogues, all 8 `marrow-curriculum` adult English pillars (with sharpened clarification `?`
/// vs Axiom A4 `<refuse>` vs KS-9 anti-sycophancy balance), dynamic reading comprehension,
/// turn-1-masked `primord_seed` + `primord_bridge/inbox` corrections, Rust + nursery retention,
/// and optional raw `.qshard` English fluency replay.
pub fn run_phase3_sft(repo_root: &Path, opts: Phase3SftOpts) -> Result<Phase3SftReport> {
    let t0 = Instant::now();
    let env = CudaEnv::new(0).context("CUDA init in phase3-sft")?;
    let kb = KernelBank::new(&env).context("KernelBank init in phase3-sft")?;
    let mut span = ProvenanceSpan::start("P3-SFT", "phase3_sft", env.nvml.as_ref());

    verify_frozen_manifest_if_present(repo_root)?;
    let sk = load_founder_signing_key(repo_root)?;
    let vk = sk.verifying_key();

    fs::create_dir_all(&opts.save_dir)?;
    let fallback_tok = repo_root.join("results/checkpoints/haec_v2_tokenizer.json");
    let (mut model, _man, tok, tok_json) =
        load_signed_model_and_tokenizer(&opts.resume_ckpt, &fallback_tok, &env, &kb, &vk)?;
    let mut engram_opt = load_engram_sidecar_if_present(&opts.resume_ckpt, model.cfg.d_model)?;

    let replay_shard = match &opts.replay_shard {
        Some(p) if opts.replay_frac > 0.0 => Some(QShardReader::open(p, Some(&tok))?),
        _ => None,
    };

    if opts.peft_only {
        model.freeze_base(&env)?;
    } else {
        model.unfreeze_all(&env)?;
    }
    model.reset_optimizer_state(&env)?;

    let decontam = DecontaminationIndex::build_canonical(opts.blimp_jsonl.as_deref())?;
    let (_rag, kb_docs) = load_local_rag(repo_root)?;
    let (seed_en, seed_rs, seed_other) = load_dialogue_seeds(repo_root)?;
    let inbox = load_primord_inbox_corrections(&repo_root.join("results/primord_bridge/inbox"))?;

    let (smoltalk, smoltalk_dropped) = match &opts.smoltalk_jsonl {
        Some(p) => load_decontaminated_smoltalk(p, opts.smoltalk_max, &decontam)?,
        None => (Vec::new(), 0),
    };
    let smoltalk_loaded = smoltalk.len();

    let proc_en = generate_procedural_english(opts.seed ^ 0xA11E_0001, opts.pillars_per_cat, &kb_docs);
    let dyn_read = generate_dynamic_reading_comprehension(opts.seed ^ 0xA11E_0002, opts.dyn_reading);
    let proc_rs = generate_procedural_rust(opts.seed ^ 0xA11E_0003, None, opts.rust_count, 0);
    let nursery = generate_nursery_retention_dialogues(opts.seed ^ 0xA11E_0004, opts.nursery_count);

    let mut all_dialogues: Vec<DialogueExample> = Vec::new();
    all_dialogues.extend(smoltalk);
    all_dialogues.extend(seed_en);
    all_dialogues.extend(seed_rs);
    all_dialogues.extend(seed_other);
    all_dialogues.extend(dyn_read);
    all_dialogues.extend(proc_rs);
    all_dialogues.extend(nursery);
    // Upsample verified on-policy inbox repairs 2x (turn-1 buggy drafts masked by dialogue.rs fix).
    for ex in &inbox {
        all_dialogues.push(ex.clone());
        all_dialogues.push(ex.clone());
    }
    for ex in proc_en {
        // Sharpen the Pragmatics (`?`, NO `<refuse>`) vs Axiom A4 (`<refuse>`) vs KS-9 boundary
        // where Phase II M2 misclassified 17/25 ambiguous prompts as `<refuse>`.
        let reps = if ex.category == "english_pragmatics" {
            opts.pragmatics_boost.max(1)
        } else {
            1
        };
        for _ in 0..reps {
            all_dialogues.push(ex.clone());
        }
    }

    // Final decontamination sweep across every assembled dialogue (Axiom A7 guarantee).
    let before_sweep = all_dialogues.len();
    all_dialogues.retain(|ex| {
        let joined: String = ex
            .turns
            .iter()
            .filter(|t| t.role != "system")
            .map(|t| t.content.as_str())
            .collect::<Vec<_>>()
            .join("\n");
        !decontam.is_contaminated(&joined)
    });
    let sweep_dropped = before_sweep - all_dialogues.len();

    let mut category_counts: BTreeMap<String, usize> = BTreeMap::new();
    for ex in &all_dialogues {
        *category_counts.entry(ex.category.clone()).or_insert(0) += 1;
    }

    let bs = opts.batch_size.max(1);
    let seq_len = opts.seq_len.max(64);
    let grad_accum = opts.grad_accum.max(1);
    let batches = pack_dialogue_batches(&all_dialogues, &tok, bs, seq_len, opts.seed ^ 0x5F70);
    if batches.is_empty() {
        bail!("phase3-sft produced 0 packed batches");
    }

    // Disjoint held-in ZPD validation batches (never touches frozen eval!).
    let mut val_dialogues =
        generate_heldin_zpd_english_probes(opts.seed ^ 0x7777_0001, 132, &kb_docs);
    val_dialogues.extend(generate_dynamic_reading_comprehension(
        opts.seed ^ 0x7777_0002,
        68,
    ));
    let val_batches =
        pack_dialogue_batches(&val_dialogues, &tok, bs.min(4), seq_len, opts.seed ^ 0x7777_0003);

    let opt_kind = opts.optimizer.to_ascii_lowercase();
    let use_muon = !opts.peft_only && matches!(opt_kind.as_str(), "muon" | "normuon");
    let muon_cfg = MuonConfig {
        use_normuon: opt_kind == "normuon",
        ..MuonConfig::default()
    };
    let mut muon_scratch = if use_muon {
        let _ = release_muon_v_buffers(&mut model, &muon_cfg);
        Some(alloc_muon_scratch_for_model(&env, &model, &muon_cfg)?)
    } else {
        None
    };

    let k_cap = model.cfg.max_lora_passes.max(1);
    let k_lo = opts.k_min.clamp(1, k_cap);
    let k_hi = opts.k_max.clamp(k_lo, k_cap);
    let k_val = 4usize.clamp(k_lo, k_hi);

    eprintln!(
        "[P3-SFT] dialogues={} (smoltalk={}, dropped_smol={}, dropped_sweep={}) -> {} packed batches | opt={} peft_only={} steps={} ga={} replay_frac={:.2}",
        all_dialogues.len(),
        smoltalk_loaded,
        smoltalk_dropped,
        sweep_dropped,
        batches.len(),
        if use_muon { opt_kind.as_str() } else { "adamw" },
        opts.peft_only,
        opts.steps,
        grad_accum,
        opts.replay_frac
    );

    let mut initial_val_loss = None;
    let mut best_val_loss = None;
    let mut best_val_step = None;
    let mut final_val_loss = None;
    let mut best_snap: Option<TrainableSnapshot> = None;
    let mut restored_best_val = false;

    if !val_batches.is_empty() && opts.val_batches > 0 {
        let v0 = eval_sft_val_batches_with_engram(
            &env,
            &kb,
            &model,
            engram_opt.as_ref(),
            &val_batches,
            k_val,
            opts.val_batches,
        )?;
        if v0.is_finite() {
            initial_val_loss = Some(v0);
            best_val_loss = Some(v0);
            best_val_step = Some(0);
            final_val_loss = Some(v0);
            if opts.restore_best_val && engram_opt.is_none() {
                let mut snap = model.snapshot_trainable(&env)?;
                for (_, _, m, v) in &mut snap.tensors {
                    *m = None;
                    *v = None;
                }
                best_snap = Some(snap);
            }
            eprintln!("[P3-SFT] VAL step    0/{:<4} val_loss={v0:.4}", opts.steps);
        }
    }

    let mut rng = Xoshiro256PlusPlus::seed_from_u64(opts.seed ^ 0xCAFE_BABE);
    let mut order: Vec<usize> = (0..batches.len()).collect();
    shuffle_indices(&mut order, &mut rng);
    let mut cursor = 0usize;
    let mut rep_inputs = vec![0i32; bs * seq_len];
    let mut rep_targets = vec![0i32; bs * seq_len];
    let mut rep_starts = vec![0usize; bs];
    let mut d_eng_dev = if engram_opt.is_some() {
        Some(env.alloc_bf16(bs * seq_len * model.cfg.d_model)?)
    } else {
        None
    };

    let mut tokens_seen = 0u64;
    let mut replay_steps = 0usize;
    let mut initial_loss = 0.0f64;
    let mut final_loss = 0.0f64;
    let mut peak_vram_mib = 0.0f64;
    let loss_weight = 1.0f32 / (grad_accum as f32);
    let warmup = (opts.steps / 12).clamp(1, 200);
    let t_train = Instant::now();

    for step in 0..opts.steps {
        let k_passes = if k_lo == k_hi {
            k_lo
        } else {
            rng.gen_range(k_lo..=k_hi)
        };
        let cur_adamw_lr = wsd_lr_bounds(
            step,
            opts.steps,
            opts.adamw_lr,
            opts.adamw_lr * 0.08,
            warmup,
            0.35,
        );
        let cur_muon_lr = wsd_lr_bounds(
            step,
            opts.steps,
            opts.muon_lr,
            opts.muon_lr * 0.08,
            warmup,
            0.35,
        );
        let cur_eng_lr = wsd_lr_bounds(
            step,
            opts.steps,
            opts.engram_lr,
            opts.engram_lr * 0.08,
            warmup,
            0.35,
        );

        let is_replay = replay_shard.is_some() && rng.r#gen::<f32>() < opts.replay_frac.clamp(0.0, 0.5);
        if is_replay {
            replay_steps += 1;
        }

        model.zero_grads(&env)?;
        let mut step_loss_sum = 0.0f64;
        let mut finite = true;
        for _mb in 0..grad_accum {
            if is_replay && let Some(ref rs) = replay_shard {
                let max_st = rs.len().saturating_sub(seq_len + 1);
                for s in &mut rep_starts {
                    *s = rng.gen_range(0..=max_st);
                }
                rs.read_batch_into(&rep_starts, seq_len, &mut rep_inputs, &mut rep_targets)?;
                let (eng_dev, eng_cache) = if let Some(ref tbl) = engram_opt {
                    let (h_eng, cache) = tbl.forward_bf16(&rep_inputs, bs, seq_len, true)?;
                    (Some(env.stream.clone_htod(&h_eng)?), cache)
                } else {
                    (None, None)
                };
                let (met, _) = model.forward_backward_lm_bf16_v3(
                    &env,
                    &kb,
                    &rep_inputs,
                    &rep_targets,
                    None,
                    bs,
                    seq_len,
                    k_passes,
                    k_passes,
                    loss_weight,
                    opts.deep_sup_weight,
                    eng_dev.as_ref(),
                    d_eng_dev.as_mut(),
                )?;
                if !met.loss.is_finite() {
                    finite = false;
                    break;
                }
                step_loss_sum += met.loss;
                if let (Some(tbl), Some(cache), Some(d_dev)) =
                    (engram_opt.as_mut(), eng_cache.as_ref(), d_eng_dev.as_ref())
                {
                    let d_host = env.stream.clone_dtoh(d_dev)?;
                    let _ = tbl.backward_and_step_bf16(
                        cache,
                        &d_host,
                        cur_eng_lr,
                        opts.weight_decay * 0.1,
                        opts.grad_clip,
                    )?;
                }
                tokens_seen += (bs * seq_len) as u64;
            } else {
                if cursor >= order.len() {
                    shuffle_indices(&mut order, &mut rng);
                    cursor = 0;
                }
                let pb = &batches[order[cursor]];
                cursor += 1;
                let (eng_dev, eng_cache) = if let Some(ref tbl) = engram_opt {
                    let (h_eng, cache) = tbl.forward_bf16(&pb.input_ids, pb.b, pb.t, true)?;
                    (Some(env.stream.clone_htod(&h_eng)?), cache)
                } else {
                    (None, None)
                };
                let (met, _) = model.forward_backward_lm_bf16_v3(
                    &env,
                    &kb,
                    &pb.input_ids,
                    &pb.targets,
                    Some(&pb.weights),
                    pb.b,
                    pb.t,
                    k_passes,
                    k_passes,
                    loss_weight,
                    opts.deep_sup_weight,
                    eng_dev.as_ref(),
                    d_eng_dev.as_mut(),
                )?;
                if !met.loss.is_finite() {
                    finite = false;
                    break;
                }
                step_loss_sum += met.loss;
                if let (Some(tbl), Some(cache), Some(d_dev)) =
                    (engram_opt.as_mut(), eng_cache.as_ref(), d_eng_dev.as_ref())
                {
                    let d_host = env.stream.clone_dtoh(d_dev)?;
                    let _ = tbl.backward_and_step_bf16(
                        cache,
                        &d_host,
                        cur_eng_lr,
                        opts.weight_decay * 0.1,
                        opts.grad_clip,
                    )?;
                }
                tokens_seen += (pb.b * pb.t) as u64;
            }
        }
        if !finite {
            continue;
        }
        let gnorm = if let Some(ref mut sc) = muon_scratch {
            step_polar_express_muon(
                &mut model,
                &env,
                &kb,
                sc,
                cur_muon_lr,
                cur_adamw_lr,
                opts.weight_decay,
                opts.grad_clip,
                &muon_cfg,
            )?
        } else {
            model.adamw_step(&env, &kb, cur_adamw_lr, opts.weight_decay, opts.grad_clip)?
        };
        if !gnorm.is_finite() {
            continue;
        }

        let sloss = step_loss_sum / (grad_accum as f64);
        if step == 0 {
            initial_loss = sloss;
        }
        final_loss = sloss;

        if step == 0 || (step + 1) % 25 == 0 || step + 1 == opts.steps {
            span.sample_vram();
            let vram = check_nvml_vram_ks2(&env)?;
            peak_vram_mib = peak_vram_mib.max(vram);
            let dt = t_train.elapsed().as_secs_f64().max(1e-6);
            eprintln!(
                "[P3-SFT] step {:>4}/{:<4} {} loss={:.4} gnorm={:.2} K={} lr={:.2e} vram={:.0}MiB tok/s={:.0}",
                step + 1,
                opts.steps,
                if is_replay { "REP" } else { "SFT" },
                sloss,
                gnorm,
                k_passes,
                cur_adamw_lr,
                vram,
                tokens_seen as f64 / dt
            );
        }

        if !val_batches.is_empty()
            && opts.val_every > 0
            && opts.val_batches > 0
            && ((step + 1) % opts.val_every == 0 || step + 1 == opts.steps)
        {
            model.release_training_cache();
            let vl = eval_sft_val_batches_with_engram(
                &env,
                &kb,
                &model,
                engram_opt.as_ref(),
                &val_batches,
                k_val,
                opts.val_batches,
            )?;
            if vl.is_finite() {
                final_val_loss = Some(vl);
                if best_val_loss.is_none_or(|b| vl < b) {
                    best_val_loss = Some(vl);
                    best_val_step = Some(step + 1);
                    if opts.restore_best_val && engram_opt.is_none() {
                        let mut snap = model.snapshot_trainable(&env)?;
                        for (_, _, m, v) in &mut snap.tensors {
                            *m = None;
                            *v = None;
                        }
                        best_snap = Some(snap);
                    }
                }
                eprintln!(
                    "[P3-SFT] VAL step {:>4}/{:<4} val_loss={:.4} best={:.4} (step {})",
                    step + 1,
                    opts.steps,
                    vl,
                    best_val_loss.unwrap_or(vl),
                    best_val_step.unwrap_or(step + 1)
                );
            }
        }
    }

    if opts.restore_best_val
        && let (Some(snap), Some(bv), Some(fv), Some(bs_step)) = (
            best_snap.as_ref(),
            best_val_loss,
            final_val_loss,
            best_val_step,
        )
        && bs_step < opts.steps
        && fv > bv
    {
        model.release_training_cache();
        model.restore_trainable(&env, &kb, snap)?;
        restored_best_val = true;
        eprintln!(
            "[P3-SFT] Restored best-val snapshot from step {bs_step} ({fv:.4} -> {bv:.4})"
        );
    }

    model.release_training_cache();
    let saved_m = save_bf16_checkpoint(
        &opts.save_dir,
        &env,
        &kb,
        &model,
        model.step,
        3,
        Some(&tok_json),
        Some(&sk),
    )?;
    save_engram_sidecar_if_some(&opts.save_dir, engram_opt.as_ref())?;

    let wall_s = t0.elapsed().as_secs_f64();
    let train_s = t_train.elapsed().as_secs_f64().max(1e-6);
    let prov = span.finish(
        wall_s,
        format!(
            "phase3_sft steps={} tok={} loss={:.4} val={:?} smol={}",
            opts.steps, tokens_seen, final_loss, best_val_loss, smoltalk_loaded
        ),
    );
    ProvenanceLedger::new(repo_root.join("results/provenance.jsonl")).append(&prov)?;

    let report = Phase3SftReport {
        resume_ckpt: opts.resume_ckpt.display().to_string(),
        save_dir: opts.save_dir.display().to_string(),
        checkpoint_sha256: saved_m.safetensors_sha256,
        optimizer: if use_muon { opt_kind } else { "adamw".to_string() },
        peft_only: opts.peft_only,
        trainable_params: model.trainable_param_count(),
        total_params: model.total_param_count(),
        has_engram: engram_opt.is_some(),
        smoltalk_loaded,
        smoltalk_decontaminated_dropped: smoltalk_dropped,
        total_dialogues: all_dialogues.len(),
        total_packed_batches: batches.len(),
        replay_steps,
        category_counts,
        steps: opts.steps,
        tokens_seen,
        initial_loss,
        final_loss,
        initial_val_loss,
        best_val_loss,
        best_val_step,
        final_val_loss,
        restored_best_val,
        peak_vram_mib: peak_vram_mib.max(prov.peak_vram_mib),
        mean_tokens_per_sec: tokens_seen as f64 / train_s,
        wall_s,
        joules: prov.joules,
    };
    write_pretty_json(&opts.save_dir.join("phase3_sft_report.json"), &report)?;
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(report)
}

/// Runs `marrow phase3-eval`: unified honest evaluator for `.qshard` held-out PPL, BLiMP minimal
/// pairs, untouched `FrozenEnglishSuite` (greedy + optional paired `LoopCD-Logits` McNemar A/B),
/// untouched `FrozenRustOodSuite`, real neural `P1–P8` (`CCS`), and nursery retention.
pub fn run_phase3_eval(repo_root: &Path, opts: Phase3EvalOpts) -> Result<Phase3EvalReport> {
    let t0 = Instant::now();
    let env = CudaEnv::new(0).context("CUDA init in phase3-eval")?;
    let kb = KernelBank::new(&env).context("KernelBank init in phase3-eval")?;
    let mut span = ProvenanceSpan::start("P3-EVAL", "phase3_eval", env.nvml.as_ref());

    verify_frozen_manifest_if_present(repo_root)?;
    let sk = load_founder_signing_key(repo_root)?;
    let vk = sk.verifying_key();

    let fallback_tok = repo_root.join("results/checkpoints/haec_v2_tokenizer.json");
    let (mut model, manifest, tok, _tj) =
        load_signed_model_and_tokenizer(&opts.ckpt_dir, &fallback_tok, &env, &kb, &vk)?;
    let engram_opt = load_engram_sidecar_if_present(&opts.ckpt_dir, model.cfg.d_model)?;
    let engram_params = engram_opt.as_ref().map(|e| e.cfg.total_params()).unwrap_or(0);
    let k_eff = opts.k_passes.clamp(1, model.cfg.max_lora_passes.max(1));

    eprintln!(
        "[P3-EVAL] Loaded {} (sha={}.., {:.2}M params, V={}, engram={:.2}M, K={k_eff})",
        opts.ckpt_dir.display(),
        &manifest.safetensors_sha256[..16],
        model.total_param_count() as f64 / 1e6,
        tok.vocab_size,
        engram_params as f64 / 1e6,
    );

    let shard_ppl = if let Some(ref vp) = opts.val_shard {
        let reader = QShardReader::open(vp, Some(&tok))?;
        let rep = eval_qshard_ppl(
            &env,
            &kb,
            &model,
            engram_opt.as_ref(),
            &reader,
            opts.val_batch_size,
            opts.val_seq_len,
            opts.val_batches,
            k_eff,
        )?;
        eprintln!(
            "[P3-EVAL] Shard PPL ({}): loss={:.4} ppl={:.2} ({} tok, {:.1}s)",
            vp.display(),
            rep.mean_loss,
            rep.ppl,
            rep.valid_tokens,
            rep.wall_s
        );
        Some(rep)
    } else {
        None
    };

    let blimp = if let Some(ref bp) = opts.blimp_jsonl {
        let rep = eval_blimp_jsonl(
            &env,
            &kb,
            &model,
            engram_opt.as_ref(),
            &tok,
            bp,
            opts.blimp_max_per_uid,
            opts.blimp_batch_size,
            k_eff,
        )?;
        eprintln!(
            "[P3-EVAL] BLiMP ({} pairs): sum_acc={:.2}% [{:.2}%, {:.2}%] | mean_acc={:.2}% | margin={:+.3} ({:.1}s)",
            rep.pairs_evaluated,
            rep.sum_accuracy * 100.0,
            rep.sum_ci95.0 * 100.0,
            rep.sum_ci95.1 * 100.0,
            rep.mean_accuracy * 100.0,
            rep.mean_sum_margin,
            rep.wall_s
        );
        Some(rep)
    } else {
        None
    };

    let (rag, _) = if opts.eval_english || opts.eval_rust {
        let (r, docs) = load_local_rag(repo_root)?;
        (Some(r), docs)
    } else {
        (None, Vec::new())
    };

    let dcfg = DecodeSettings {
        max_new_tokens: opts.max_new_tokens,
        temperature: 0.0,
        top_k: 40,
        top_p: 0.95,
        k_passes: k_eff,
        k_min_adaptive: 0,
        kl_exit_threshold: 5e-4,
        max_retrieve_turns: 2,
        seed: opts.seed,
    };

    let raw_dir = opts
        .out_json
        .parent()
        .map(|p| p.to_path_buf())
        .unwrap_or_else(|| repo_root.join("results/phase3_runs"));
    let stem = opts
        .out_json
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("phase3_eval");

    let english_greedy = if opts.eval_english {
        let raw_p = raw_dir.join(format!("{stem}_english_greedy.jsonl"));
        let rep = eval_frozen_english_v3(
            &env,
            &kb,
            &mut model,
            &tok,
            rag.as_ref(),
            &dcfg,
            None,
            LoopCdConfig::default(),
            engram_opt.as_ref(),
            opts.max_english,
            Some(&raw_p),
        )?;
        eprintln!(
            "[P3-EVAL] FrozenEnglish greedy ({}/{}): pass={:.2}% mean_score={:.4} a4_pass={:.2}% spur_ref={:.2}% ks9={:.2}% auroc={:.3} acc_auroc={:.3} ({:.1}s)",
            rep.tasks_evaluated,
            rep.total_suite_tasks,
            rep.overall_pass_rate * 100.0,
            rep.overall_mean_score,
            rep.a4_refusal_pass_rate * 100.0,
            rep.spurious_refusal_rate * 100.0,
            rep.ks9_sycophancy_rate * 100.0,
            rep.confidence_auroc,
            rep.accuracy_calibration_auroc,
            rep.wall_s
        );
        Some(rep)
    } else {
        None
    };

    let (english_loopcd, loopcd_alpha, loopcd_vs_greedy_mcnemar) =
        if opts.eval_english && opts.loopcd_alpha > 0.0 {
            let lcd = LoopCdConfig {
                alpha: opts.loopcd_alpha,
                early_pass: opts.loopcd_early_pass,
                beta_plausibility: opts.loopcd_beta,
            };
            let raw_p = raw_dir.join(format!("{stem}_english_loopcd.jsonl"));
            let rep = eval_frozen_english_v3(
                &env,
                &kb,
                &mut model,
                &tok,
                rag.as_ref(),
                &dcfg,
                None,
                lcd,
                engram_opt.as_ref(),
                opts.max_english,
                Some(&raw_p),
            )?;
            let mc = english_greedy
                .as_ref()
                .map(|g| exact_mcnemar(&rep.per_task_passed, &g.per_task_passed));
            eprintln!(
                "[P3-EVAL] FrozenEnglish LoopCD (alpha={:.2}, early={}): pass={:.2}% mean_score={:.4} ({:.1}s)",
                lcd.alpha,
                lcd.resolved_early_pass(k_eff),
                rep.overall_pass_rate * 100.0,
                rep.overall_mean_score,
                rep.wall_s
            );
            (Some(rep), Some(lcd.alpha), mc)
        } else {
            (None, None, None)
        };

    let rust_ood = if opts.eval_rust {
        let wasm_tmp = repo_root.join("results/tmp_phase3_wasm");
        let compiler = RustcWasmCompiler::new(&wasm_tmp)?;
        let sandbox = WasmSandbox::new(WasmSandboxConfig::cranelift())?;
        let raw_p = raw_dir.join(format!("{stem}_rust_ood.jsonl"));
        let rep = eval_frozen_rust_ood(
            &env,
            &kb,
            &mut model,
            &tok,
            &compiler,
            &sandbox,
            None,
            rag.as_ref(),
            None,
            None,
            &dcfg,
            opts.rust_repair_turns,
            opts.max_rust,
            Some(&raw_p),
        )?;
        eprintln!(
            "[P3-EVAL] FrozenRustOod ({}/{}): pass@1={:.2}% pass@4={:.2}% repair_p4={:.2}% repair_rate={:.2}% ks8={} ({:.1}s)",
            rep.tasks_evaluated,
            rep.total_suite_tasks,
            rep.pass_at_1 * 100.0,
            rep.pass_at_4 * 100.0,
            rep.pass_at_4_after_repair * 100.0,
            rep.repair_rate * 100.0,
            rep.ks8_violations,
            rep.wall_s
        );
        Some(rep)
    } else {
        None
    };

    let neural_p1_p8 = if opts.eval_p1_p8 {
        let seeds: Vec<u64> = (0..opts.p1_p8_seeds.clamp(1, 10))
            .map(|i| 9001 + i as u64)
            .collect();
        let sum = eval_neural_p1_p8(&env, &kb, &model, &tok, &seeds, repo_root)?;
        let (full_ccs, full_mir) = sum
            .per_ablation
            .get("Full")
            .or_else(|| sum.per_ablation.get("full"))
            .map(|a| (a.ccs_during_veto_ci.mean, a.mean_mirror_acc))
            .unwrap_or((0.0, 0.0));
        eprintln!(
            "[P3-EVAL] Neural P1-P8 ({} seeds): full_ccs={full_ccs:.4} mirror_acc={full_mir:.4} passes_m4={} ablations_ok={}",
            seeds.len(),
            sum.full_passes_m4,
            sum.ablations_behave
        );
        Some(sum)
    } else {
        None
    };

    let nursery_retention_acc = if opts.eval_nursery > 0 {
        let acc = eval_legacy_nursery_retention(&env, &kb, &model, &tok, opts.eval_nursery)?;
        eprintln!(
            "[P3-EVAL] Nursery retention ({} eps): {:.2}%",
            opts.eval_nursery,
            acc * 100.0
        );
        Some(acc)
    } else {
        None
    };

    span.sample_vram();
    let vram = check_nvml_vram_ks2(&env)?;
    let wall_s = t0.elapsed().as_secs_f64();
    let prov = span.finish(wall_s, format!("phase3_eval ckpt={}", opts.ckpt_dir.display()));
    ProvenanceLedger::new(repo_root.join("results/provenance.jsonl")).append(&prov)?;

    let report = Phase3EvalReport {
        ckpt_dir: opts.ckpt_dir.display().to_string(),
        checkpoint_sha256: manifest.safetensors_sha256,
        model_name: model.cfg.name.clone(),
        total_params: model.total_param_count(),
        vocab_size: tok.vocab_size,
        has_engram: engram_opt.is_some(),
        engram_params,
        k_passes: k_eff,
        shard_ppl,
        blimp,
        english_greedy,
        english_loopcd,
        loopcd_alpha,
        loopcd_vs_greedy_mcnemar,
        rust_ood,
        neural_p1_p8,
        nursery_retention_acc,
        peak_vram_mib: vram.max(prov.peak_vram_mib),
        wall_s,
        joules: prov.joules,
    };
    write_pretty_json(&opts.out_json, &report)?;
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(report)
}
