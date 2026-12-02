use anyhow::Result;
use marrow_cuda::CudaEnv;
use marrow_cuda::provenance::{ProvenanceLedger, ProvenanceSpan};
use marrow_kernels::KernelBank;
use marrow_loop::LoopMode;
use marrow_nn::{LoopedTransformer, ModelConfig};
use marrow_token::{BOS_ID, ByteBpeTokenizer, EOS_ID, PAD_ID};
use nursery::{Action, GroundedEpisode, Split, Stage as NurseryStage, generate_gcogs_episodes};
/// R04 — Full-factorial Loop Architecture Ablation Study
/// Sweeps:
///   - Sweep A: K in {1, 2, 4, 8, 16} x {ChainOnly, MessageOnly, Both} x {strict tying r=0, LoRA r=16}
///     on Saunshi et al. (ICLR 2025) / Fan et al. (ICLR 2025) 32-operand modular prefix addition (mod 2)
///     with mastery-gated progressive length curriculum (T = 4 -> 8 -> 16 -> 32), 1 unique layer (0+1+0).
///   - Sweep B: K in {1, 2, 4, 8} x {ChainOnly, MessageOnly, Both} x {r=0, r=16}
///     on Small Grounded COGS drawn directly from `nursery::generate_gcogs_episodes`
///     (grounded scene prefix + compositional English utterance -> canonical action sequence,
///      strictly held-out `Gen` and `Structural` splits + pass >= 2 scene-prefix attention audit).
use quiddity_paths::WorkspacePaths;
use rand::{Rng, SeedableRng};
use rand_xoshiro::Xoshiro256PlusPlus;
use serde::Serialize;
use std::collections::BTreeMap;
use std::time::Instant;

#[derive(Debug, Clone, Serialize)]
pub struct AdditionRunResult {
    pub k: usize,
    pub mode: String,
    pub lora_rank: usize,
    pub num_params: usize,
    pub effective_depth: usize,
    pub flops_per_token: f64,
    pub tok_per_s: f64,
    pub mfu_tf32_pct: f64,
    pub train_loss_final: f64,
    pub val_acc_pos32: f64,
    pub val_acc_all32: f64,
    pub val_full_seq_em: f64,
    pub wall_s: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct CogsRunResult {
    pub k: usize,
    pub mode: String,
    pub lora_rank: usize,
    pub num_params: usize,
    pub effective_depth: usize,
    pub flops_per_token: f64,
    pub tok_per_s: f64,
    pub mfu_tf32_pct: f64,
    pub iid_em: f64,
    pub gen_ood_em: f64,
    pub structural_ood_em: f64,
    pub gen_combined_em: f64,
    pub pass2_prefix_attn: f32,
    pub wall_s: f64,
}

#[derive(Debug, Serialize)]
pub struct R04Report {
    pub modulus: i32,
    pub addition_runs: Vec<AdditionRunResult>,
    pub cogs_runs: Vec<CogsRunResult>,
    pub best_addition_looped_pos32: f64,
    pub best_addition_looped_all32: f64,
    pub best_addition_unlooped_pos32: f64,
    pub best_addition_looped_seq_em: f64,
    pub best_addition_unlooped_seq_em: f64,
    pub cogs_mean_gen_by_mode: BTreeMap<String, f64>,
    pub cogs_mean_struct_by_mode: BTreeMap<String, f64>,
    pub cogs_mean_pref_attn_by_mode: BTreeMap<String, f64>,
    pub total_gpu_s: f64,
    pub total_joules: f64,
}

fn sample_mod_add_batch(
    rng: &mut Xoshiro256PlusPlus,
    batch: usize,
    seq_len: usize,
    modulus: i32,
) -> (Vec<i32>, Vec<i32>) {
    let mut inp = Vec::with_capacity(batch * seq_len);
    let mut tgt = Vec::with_capacity(batch * seq_len);
    for _ in 0..batch {
        let mut running = 0i32;
        for _ in 0..seq_len {
            let x = rng.gen_range(0..modulus);
            running = (running + x) % modulus;
            inp.push(x);
            tgt.push(running);
        }
    }
    (inp, tgt)
}

fn eval_mod_add(
    env: &CudaEnv,
    bank: &KernelBank,
    model: &LoopedTransformer,
    val_batches: &[(Vec<i32>, Vec<i32>)],
    batch: usize,
    seq_len: usize,
    k_passes: usize,
    modulus: usize,
) -> Result<(f64, f64, f64)> {
    let v = model.cfg.vocab_size;
    let mut correct_last = 0usize;
    let mut correct_all = 0usize;
    let mut seq_exact = 0usize;
    let mut total = 0usize;

    for (inp, tgt) in val_batches {
        let (_h, logits) = model.forward_logits_all(env, bank, inp, batch, seq_len, k_passes)?;
        for bi in 0..batch {
            let mut all_ok = true;
            for ti in 0..seq_len {
                let off = (bi * seq_len + ti) * v;
                let row = &logits[off..off + modulus];
                let pred = row
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
                    .map(|(i, _)| i as i32)
                    .unwrap();
                let gold = tgt[bi * seq_len + ti];
                if pred == gold {
                    correct_all += 1;
                    if ti == seq_len - 1 {
                        correct_last += 1;
                    }
                } else {
                    all_ok = false;
                }
            }
            if all_ok {
                seq_exact += 1;
            }
        }
        total += batch;
    }
    Ok((
        correct_last as f64 / total.max(1) as f64,
        correct_all as f64 / (total * seq_len).max(1) as f64,
        seq_exact as f64 / total.max(1) as f64,
    ))
}

fn fmt_actions(actions: &[Action]) -> String {
    actions
        .iter()
        .map(|a| match a {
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
            Action::Push { entity_id, .. } => format!("PUSH({entity_id})"),
            Action::Move { room_id, .. } => format!("MOVE({room_id})"),
            _ => format!("{a:?}"),
        })
        .collect::<Vec<_>>()
        .join(";")
}

fn encode_gcogs_ep(
    tok: &ByteBpeTokenizer,
    ep: &GroundedEpisode,
    seq_len: usize,
) -> (Vec<i32>, Vec<i32>, usize, usize) {
    let scene_str: String = ep.scene_prefix.chars().take(120).collect();
    let scene_part = format!("S:{scene_str} ");
    let utter_part = format!("| U:{} => ", ep.parent_utterance);
    let target_part = fmt_actions(&ep.target_actions);

    let s_ids: Vec<i32> = tok
        .encode(&scene_part)
        .into_iter()
        .map(|x| x as i32)
        .collect();
    let u_ids: Vec<i32> = tok
        .encode(&utter_part)
        .into_iter()
        .map(|x| x as i32)
        .collect();
    let t_ids: Vec<i32> = tok
        .encode(&target_part)
        .into_iter()
        .map(|x| x as i32)
        .collect();

    let mut ids = vec![BOS_ID as i32];
    let scene_prefix_len = (1 + s_ids.len()).min(seq_len / 2);
    ids.extend_from_slice(&s_ids[..scene_prefix_len - 1]);
    let u_avail = seq_len.saturating_sub(ids.len() + t_ids.len() + 2);
    ids.extend_from_slice(&u_ids[..u_ids.len().min(u_avail)]);
    let prompt_len = ids.len();
    let t_copy = t_ids.len().min(seq_len.saturating_sub(ids.len()));
    ids.extend_from_slice(&t_ids[..t_copy]);
    if ids.len() < seq_len + 1 {
        ids.push(EOS_ID as i32);
    }
    while ids.len() < seq_len + 1 {
        ids.push(PAD_ID as i32);
    }

    let inp = ids[..seq_len].to_vec();
    let mut tgt = vec![-1i32; seq_len];
    let s0 = prompt_len.saturating_sub(1);
    let e0 = (prompt_len + t_copy).min(seq_len);
    for i in s0..e0 {
        tgt[i] = ids[i + 1];
    }
    (inp, tgt, s0, scene_prefix_len)
}

fn eval_nursery_cogs(
    env: &CudaEnv,
    bank: &KernelBank,
    model: &LoopedTransformer,
    encoded: &[(Vec<i32>, Vec<i32>, usize, usize)],
    seq_len: usize,
    k_passes: usize,
) -> Result<(f64, f32)> {
    let v = model.cfg.vocab_size;
    let mut exact = 0usize;
    let mut pref_sum = 0.0f32;
    let mut pref_cnt = 0usize;

    for chunk in encoded.chunks(32) {
        let bs = chunk.len();
        let mut xs = Vec::with_capacity(bs * seq_len);
        let mut ys = Vec::with_capacity(bs * seq_len);
        let mut avg_pref_len = 0usize;
        for (x, y, _, plen) in chunk {
            xs.extend_from_slice(x);
            ys.extend_from_slice(y);
            avg_pref_len += *plen;
        }
        avg_pref_len = (avg_pref_len / bs.max(1)).clamp(4, seq_len / 2);

        let fm = model.forward_eval_lm(env, bank, &xs, &ys, bs, seq_len, k_passes, avg_pref_len)?;
        pref_sum += fm.pass2_plus_prefix_attn;
        pref_cnt += 1;

        let (_h, logits) = model.forward_logits_all(env, bank, &xs, bs, seq_len, k_passes)?;
        for (bi, (_x, y, s0, _)) in chunk.iter().enumerate() {
            let mut ok = true;
            let mut checked = 0usize;
            for pos in *s0..seq_len {
                let g = y[pos];
                if g < 0 || g == PAD_ID as i32 || g == EOS_ID as i32 {
                    break;
                }
                let off = (bi * seq_len + pos) * v;
                let pred = logits[off..off + v]
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
                    .map(|(i, _)| i as i32)
                    .unwrap();
                checked += 1;
                if pred != g {
                    ok = false;
                    break;
                }
            }
            if ok && checked > 0 {
                exact += 1;
            }
        }
    }
    Ok((
        exact as f64 / encoded.len().max(1) as f64,
        pref_sum / pref_cnt.max(1) as f32,
    ))
}

pub fn run_r04_ablation(
    paths: &WorkspacePaths,
    add_steps: usize,
    cogs_steps: usize,
    modulus: i32,
    quick_diag: bool,
) -> Result<R04Report> {
    let env = CudaEnv::new(0)?;
    let bank = KernelBank::new(&env)?;
    let mut span = ProvenanceSpan::start("R04", "loop_ablation_full", env.nvml.as_ref());
    let total_t0 = Instant::now();

    let modes = [LoopMode::ChainOnly, LoopMode::MessageOnly, LoopMode::Both];
    let lora_ranks: &[usize] = if quick_diag { &[0, 16] } else { &[0, 16] };
    let add_ks: &[usize] = if quick_diag {
        &[1, 8, 16]
    } else {
        &[1, 2, 4, 8, 16]
    };
    let cogs_ks: &[usize] = if quick_diag { &[1, 4] } else { &[1, 2, 4, 8] };

    // =========================================================================
    // Sweep A: Saunshi (2025) / Fan (2025) 32-operand modular prefix addition
    // Mastery-gated progressive length curriculum: T = 4 -> 8 -> 16 -> 32
    // =========================================================================
    let add_batch = 128usize;
    let add_seq = 32usize;
    let mut val_rng = Xoshiro256PlusPlus::seed_from_u64(42_001);
    let add_val_batches: Vec<(Vec<i32>, Vec<i32>)> = (0..4)
        .map(|_| sample_mod_add_batch(&mut val_rng, add_batch, add_seq, modulus))
        .collect();

    let lens = [4usize, 8, 16, 32];
    let mut addition_runs = Vec::new();
    for &k in add_ks {
        for &mode in &modes {
            for &lora_r in lora_ranks {
                let mut cfg = ModelConfig::ablation_tiny(32, mode, lora_r);
                cfg.n_prelude = 0;
                cfg.n_loop = 1;
                cfg.n_coda = 0;
                cfg.d_model = 128;
                cfg.n_heads = 4;
                cfg.n_kv_heads = 4;
                cfg.d_ff = 512;
                cfg.k_ref_mup = k.max(1);
                cfg.max_lora_passes = 16;
                cfg.lora_alpha = if lora_r > 0 { lora_r as f32 } else { 1.0 };

                let mut model = LoopedTransformer::new(&env, cfg.clone(), 2026)?;
                let num_params = model.num_params();
                let t0 = Instant::now();
                let mut final_loss = 0.0;
                let mut total_toks = 0usize;
                let k_bptt = k.min(16);
                let peak_lr = 3.0e-3f32 / (k as f32).powf(0.18);
                let mut rng = Xoshiro256PlusPlus::seed_from_u64(1337);
                let mut stage_idx = 0usize;
                let mut stage_steps = 0usize;
                let mut ema_loss = 1.0f64;
                let max_stage_cap = (add_steps / 5).max(140);

                for step in 0..add_steps {
                    let cur_len = lens[stage_idx];
                    let (inp, tgt) = sample_mod_add_batch(&mut rng, add_batch, cur_len, modulus);
                    let lr = if step < 50 {
                        peak_lr * ((step + 1) as f32 / 50.0)
                    } else {
                        let p = (step - 50) as f32 / (add_steps.saturating_sub(50).max(1) as f32);
                        peak_lr * (0.04 + 0.96 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos()))
                    };
                    model.zero_grads(&env)?;
                    let fm = model.forward_backward_lm(
                        &env, &bank, &inp, &tgt, add_batch, cur_len, k, k_bptt, 1.0, 0,
                    )?;
                    model.adamw_step(&env, &bank, lr, 0.01, 1.0)?;
                    final_loss = fm.loss;
                    ema_loss = if stage_steps == 0 {
                        fm.loss
                    } else {
                        0.85 * ema_loss + 0.15 * fm.loss
                    };
                    total_toks += add_batch * cur_len;
                    stage_steps += 1;

                    if stage_idx + 1 < lens.len()
                        && ((stage_steps >= 35 && ema_loss < 0.05) || stage_steps >= max_stage_cap)
                    {
                        stage_idx += 1;
                        stage_steps = 0;
                        ema_loss = 1.0;
                    }
                    if stage_idx == lens.len() - 1 && stage_steps >= 100 && ema_loss < 0.008 {
                        break;
                    }
                }
                env.sync()?;
                let wall_s = t0.elapsed().as_secs_f64();
                let (acc32, acc_all, seq_em) = eval_mod_add(
                    &env,
                    &bank,
                    &model,
                    &add_val_batches,
                    add_batch,
                    add_seq,
                    k,
                    modulus as usize,
                )?;
                let flops = model.flops_per_token(add_seq, k);
                let tok_s = total_toks as f64 / wall_s;
                let mfu = (flops * tok_s / 1e12) / 12.74 * 100.0;

                let res = AdditionRunResult {
                    k,
                    mode: format!("{mode:?}"),
                    lora_rank: lora_r,
                    num_params,
                    effective_depth: k,
                    flops_per_token: flops,
                    tok_per_s: tok_s,
                    mfu_tf32_pct: mfu,
                    train_loss_final: final_loss,
                    val_acc_pos32: acc32,
                    val_acc_all32: acc_all,
                    val_full_seq_em: seq_em,
                    wall_s,
                };
                eprintln!(
                    "[R04-Add mod{modulus}] K={k:2} mode={:11} r={lora_r:2} params={num_params:7} acc32={:.3} all32={:.3} fullEM={:.3} loss={:.4} mfu={:.2}% ({:.1}s)",
                    res.mode,
                    res.val_acc_pos32,
                    res.val_acc_all32,
                    res.val_full_seq_em,
                    res.train_loss_final,
                    res.mfu_tf32_pct,
                    res.wall_s
                );
                addition_runs.push(res);
                span.sample_vram();
            }
        }
    }

    // =========================================================================
    // Sweep B: Small Grounded COGS directly from `nursery::generate_gcogs_episodes`
    // Evaluates IID, held-out Gen, held-out Structural, and pass >= 2 scene-prefix attention!
    // =========================================================================
    let all_eps = generate_gcogs_episodes(2026_0404, NurseryStage::Childhood, 1800);
    let mut train_eps = Vec::new();
    let mut val_iid_eps = Vec::new();
    let mut val_gen_eps = Vec::new();
    let mut val_struct_eps = Vec::new();
    for ep in all_eps {
        match ep.split {
            Split::TrainIid => {
                if val_iid_eps.len() < 128 && ep.id % 8 == 0 {
                    val_iid_eps.push(ep);
                } else {
                    train_eps.push(ep);
                }
            }
            Split::Gen | Split::Prod => {
                if val_gen_eps.len() < 128 {
                    val_gen_eps.push(ep);
                }
            }
            Split::Structural => {
                if val_struct_eps.len() < 128 {
                    val_struct_eps.push(ep);
                }
            }
        }
    }
    let tok_corpus: Vec<String> = train_eps
        .iter()
        .map(|ep| {
            format!(
                "S:{} | U:{} => {}",
                &ep.scene_prefix.chars().take(120).collect::<String>(),
                ep.parent_utterance,
                fmt_actions(&ep.target_actions)
            )
        })
        .collect();
    let tok_refs: Vec<&str> = tok_corpus.iter().map(|s| s.as_str()).collect();
    let tok = ByteBpeTokenizer::train(&tok_refs, 1024, 3);
    let cogs_vocab = tok.active_vocab_size().next_multiple_of(64);
    let cogs_t = 72usize;

    let train_enc: Vec<(Vec<i32>, Vec<i32>, usize, usize)> = train_eps
        .iter()
        .map(|e| encode_gcogs_ep(&tok, e, cogs_t))
        .collect();
    let val_iid_enc: Vec<(Vec<i32>, Vec<i32>, usize, usize)> = val_iid_eps
        .iter()
        .map(|e| encode_gcogs_ep(&tok, e, cogs_t))
        .collect();
    let val_gen_enc: Vec<(Vec<i32>, Vec<i32>, usize, usize)> = val_gen_eps
        .iter()
        .map(|e| encode_gcogs_ep(&tok, e, cogs_t))
        .collect();
    let val_struct_enc: Vec<(Vec<i32>, Vec<i32>, usize, usize)> = val_struct_eps
        .iter()
        .map(|e| encode_gcogs_ep(&tok, e, cogs_t))
        .collect();

    // Pre-sample exact paired mini-batches across every COGS config
    let cogs_batch = 48usize;
    let mut b_rng = Xoshiro256PlusPlus::seed_from_u64(44_001);
    let cogs_batches: Vec<(Vec<i32>, Vec<i32>)> = (0..cogs_steps)
        .map(|_| {
            let mut xs = Vec::with_capacity(cogs_batch * cogs_t);
            let mut ys = Vec::with_capacity(cogs_batch * cogs_t);
            for _ in 0..cogs_batch {
                let (x, y, _, _) = &train_enc[b_rng.gen_range(0..train_enc.len())];
                xs.extend_from_slice(x);
                ys.extend_from_slice(y);
            }
            (xs, ys)
        })
        .collect();

    let mut cogs_runs = Vec::new();
    for &k in cogs_ks {
        for &mode in &modes {
            for &lora_r in lora_ranks {
                let mut cfg = ModelConfig::ablation_tiny(cogs_vocab, mode, lora_r);
                cfg.n_prelude = 0;
                cfg.n_loop = 2;
                cfg.n_coda = 1;
                cfg.d_model = 192;
                cfg.n_heads = 4;
                cfg.n_kv_heads = 2;
                cfg.d_ff = 512;
                cfg.k_ref_mup = k.max(1);
                cfg.max_lora_passes = 8;
                cfg.lora_alpha = if lora_r > 0 { lora_r as f32 } else { 1.0 };

                let mut model = LoopedTransformer::new(&env, cfg.clone(), 3030)?;
                let num_params = model.num_params();
                let t0 = Instant::now();
                let k_bptt = k.min(4);
                let peak_lr = 2.0e-3f32;
                for (step, (inp, tgt)) in cogs_batches.iter().enumerate() {
                    let lr = if step < 25 {
                        peak_lr * ((step + 1) as f32 / 25.0)
                    } else {
                        let p = (step - 25) as f32 / (cogs_steps.saturating_sub(25).max(1) as f32);
                        peak_lr * (0.06 + 0.94 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos()))
                    };
                    model.zero_grads(&env)?;
                    let _fm = model.forward_backward_lm(
                        &env, &bank, inp, tgt, cogs_batch, cogs_t, k, k_bptt, 1.0, 0,
                    )?;
                    model.adamw_step(&env, &bank, lr, 0.02, 1.0)?;
                }
                env.sync()?;
                let wall_s = t0.elapsed().as_secs_f64();
                let (iid_em, _) = eval_nursery_cogs(&env, &bank, &model, &val_iid_enc, cogs_t, k)?;
                let (gen_em, pref_attn) =
                    eval_nursery_cogs(&env, &bank, &model, &val_gen_enc, cogs_t, k)?;
                let (struct_em, _) =
                    eval_nursery_cogs(&env, &bank, &model, &val_struct_enc, cogs_t, k)?;
                let gen_comb = 0.5 * (gen_em + struct_em);
                let flops = model.flops_per_token(cogs_t, k);
                let tok_s = (cogs_steps * cogs_batch * cogs_t) as f64 / wall_s;
                let mfu = (flops * tok_s / 1e12) / 12.74 * 100.0;

                let res = CogsRunResult {
                    k,
                    mode: format!("{mode:?}"),
                    lora_rank: lora_r,
                    num_params,
                    effective_depth: 1 + 2 * k,
                    flops_per_token: flops,
                    tok_per_s: tok_s,
                    mfu_tf32_pct: mfu,
                    iid_em,
                    gen_ood_em: gen_em,
                    structural_ood_em: struct_em,
                    gen_combined_em: gen_comb,
                    pass2_prefix_attn: pref_attn,
                    wall_s,
                };
                eprintln!(
                    "[R04-GCOGS] K={k:2} mode={:11} r={lora_r:2} params={num_params:7} IID={:.3} Gen={:.3} Struct={:.3} prefAttn={:.3} mfu={:.2}% ({:.1}s)",
                    res.mode,
                    res.iid_em,
                    res.gen_ood_em,
                    res.structural_ood_em,
                    res.pass2_prefix_attn,
                    res.mfu_tf32_pct,
                    res.wall_s
                );
                cogs_runs.push(res);
                span.sample_vram();
            }
        }
    }

    let best_addition_unlooped_pos32 = addition_runs
        .iter()
        .filter(|r| r.k == 1)
        .map(|r| r.val_acc_pos32)
        .fold(0.0f64, f64::max);
    let best_addition_looped_pos32 = addition_runs
        .iter()
        .filter(|r| r.k >= 4)
        .map(|r| r.val_acc_pos32)
        .fold(0.0f64, f64::max);
    let best_addition_looped_all32 = addition_runs
        .iter()
        .filter(|r| r.k >= 4)
        .map(|r| r.val_acc_all32)
        .fold(0.0f64, f64::max);
    let best_addition_unlooped_seq_em = addition_runs
        .iter()
        .filter(|r| r.k == 1)
        .map(|r| r.val_full_seq_em)
        .fold(0.0f64, f64::max);
    let best_addition_looped_seq_em = addition_runs
        .iter()
        .filter(|r| r.k >= 4)
        .map(|r| r.val_full_seq_em)
        .fold(0.0f64, f64::max);

    let mut cogs_mean_gen_by_mode = BTreeMap::new();
    let mut cogs_mean_struct_by_mode = BTreeMap::new();
    let mut cogs_mean_pref_attn_by_mode = BTreeMap::new();
    for m in ["ChainOnly", "MessageOnly", "Both"] {
        let g: Vec<f64> = cogs_runs
            .iter()
            .filter(|r| r.k >= 2 && r.mode == m)
            .map(|r| r.gen_ood_em)
            .collect();
        let s: Vec<f64> = cogs_runs
            .iter()
            .filter(|r| r.k >= 2 && r.mode == m)
            .map(|r| r.structural_ood_em)
            .collect();
        let p: Vec<f64> = cogs_runs
            .iter()
            .filter(|r| r.k >= 2 && r.mode == m)
            .map(|r| r.pass2_prefix_attn as f64)
            .collect();
        cogs_mean_gen_by_mode.insert(m.to_string(), g.iter().sum::<f64>() / g.len().max(1) as f64);
        cogs_mean_struct_by_mode
            .insert(m.to_string(), s.iter().sum::<f64>() / s.len().max(1) as f64);
        cogs_mean_pref_attn_by_mode
            .insert(m.to_string(), p.iter().sum::<f64>() / p.len().max(1) as f64);
    }

    let total_gpu_s = total_t0.elapsed().as_secs_f64();
    let entry = span.finish(
        total_gpu_s,
        format!(
            "R04 full-factorial mod{modulus} add_unlooped_em={best_addition_unlooped_seq_em:.3} add_looped_em={best_addition_looped_seq_em:.3} add_looped_all32={best_addition_looped_all32:.3} gcogs_gen={cogs_mean_gen_by_mode:?}"
        ),
    );
    ProvenanceLedger::new(paths.provenance_ledger()).append(&entry)?;

    Ok(R04Report {
        modulus,
        addition_runs,
        cogs_runs,
        best_addition_looped_pos32,
        best_addition_looped_all32,
        best_addition_unlooped_pos32,
        best_addition_looped_seq_em,
        best_addition_unlooped_seq_em,
        cogs_mean_gen_by_mode,
        cogs_mean_struct_by_mode,
        cogs_mean_pref_attn_by_mode,
        total_gpu_s,
        total_joules: entry.joules,
    })
}
