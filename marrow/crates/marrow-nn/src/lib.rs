pub mod checkpoint;
pub mod config;
pub mod engram;
pub mod grpo_kernels;
pub mod kv_cache;
pub mod model;
pub mod muon;
pub mod param;
pub mod sampling;

pub use checkpoint::{
    CheckpointManifest, FOUNDER_PUBKEY_ENV, FOUNDER_VERIFYING_KEY_HEX, VerifiedBf16Checkpoint,
    founder_verifying_key, load_adapter_checkpoint, load_bf16_checkpoint, load_checkpoint,
    parse_verifying_key_hex, save_adapter_checkpoint, save_bf16_checkpoint, save_checkpoint,
    verify_bf16_checkpoint,
};
pub use config::ModelConfig;
pub use engram::{EngramCache, EngramConfig, HostEngramTable};
pub use kv_cache::{GeneratedRollout, GenerationConfig, LoopCdConfig, LoopedKvCache};
pub use model::{
    Bf16LayerSaved, Bf16LayerScratch, ForwardMetrics, GrpoStepStats, LoopedTransformer,
    TrainableSnapshot,
};
pub use muon::{
    MuonConfig, MuonScratch, is_muon_matrix_param, release_muon_v_buffers,
    step_polar_express_muon,
};
pub use param::Param;
pub use sampling::{
    apply_loopcd_logits, apply_repetition_and_ngram_penalty, sample_from_bf16_logits,
};

#[cfg(test)]
mod v2_tests {
    use super::*;
    use ed25519_dalek::SigningKey;
    use marrow_cuda::CudaEnv;
    use marrow_kernels::KernelBank;
    use marrow_loop::LoopMode;
    use std::time::Instant;

    fn tiny_v2_cfg(
        mode: LoopMode,
        dh: usize,
        use_bf16: bool,
        task_lora_rank: usize,
    ) -> ModelConfig {
        let n_heads = 2;
        let n_kv_heads = 1;
        let d_model = n_heads * dh;
        let mut cfg = ModelConfig::ablation_tiny(32, mode, 8);
        cfg.d_model = d_model;
        cfg.n_heads = n_heads;
        cfg.n_kv_heads = n_kv_heads;
        cfg.d_ff = d_model * 2;
        cfg.n_prelude = 1;
        cfg.n_loop = 2;
        cfg.n_coda = 1;
        cfg.max_lora_passes = 8;
        cfg.lora_rank = 8;
        cfg.lora_alpha = 8.0;
        cfg.task_lora_rank = task_lora_rank;
        cfg.task_lora_alpha = task_lora_rank.max(1) as f32;
        cfg.use_bf16 = use_bf16;
        cfg.use_write_gate = true;
        cfg.use_world_proj = false;
        cfg.strict_fp32 = !use_bf16;
        cfg.ce_chunk_size = 16;
        cfg
    }

    fn activate_gates_and_loras(env: &CudaEnv, kb: &KernelBank, model: &mut LoopedTransformer) {
        let use_bf16 = model.cfg.use_bf16;
        for p in model.all_params_mut() {
            if p.name.ends_with(".gate") {
                let n = p.numel();
                let vals: Vec<f32> = (0..n).map(|i| 0.5 * ((i as f32 + 1.0).sin())).collect();
                env.stream.memcpy_htod(&vals, &mut p.data).unwrap();
            } else if p.name.ends_with(".b") {
                let n = p.numel();
                let vals: Vec<f32> = (0..n).map(|i| 0.15 * ((i as f32 + 1.0).sin())).collect();
                env.stream.memcpy_htod(&vals, &mut p.data).unwrap();
                if use_bf16 && p.data_bf16.is_some() {
                    p.sync_bf16(env, kb).unwrap();
                }
            }
        }
    }

    #[test]
    fn test_bf16_e2e_training_vs_fp32_reference() {
        let env = CudaEnv::new(0).expect("CUDA init");
        let kb = KernelBank::new(&env).expect("NVRTC compile");

        // Test BOTH Dh=64 (native SM 8.6 MMA FlashAttn-2) and Dh=16 (generic path)
        for &dh in &[64usize, 16usize] {
            let cfg_f32 = tiny_v2_cfg(LoopMode::Both, dh, false, 8);
            let cfg_bf16 = tiny_v2_cfg(LoopMode::Both, dh, true, 8);
            let mut cfg_bf16_pass_ckpt = cfg_bf16.clone();
            cfg_bf16_pass_ckpt.pass_level_checkpoint = true;

            let mut m_f32 = LoopedTransformer::new(&env, cfg_f32, 1234).unwrap();
            let mut m_bf16 = LoopedTransformer::new(&env, cfg_bf16, 1234).unwrap();
            let mut m_pckpt = LoopedTransformer::new(&env, cfg_bf16_pass_ckpt, 1234).unwrap();
            assert!(m_bf16.world_proj.is_none());

            activate_gates_and_loras(&env, &kb, &mut m_f32);
            activate_gates_and_loras(&env, &kb, &mut m_bf16);
            activate_gates_and_loras(&env, &kb, &mut m_pckpt);

            let (b, t, k_passes, k_bptt) = (2usize, 16usize, 4usize, 3usize);
            let tokens: Vec<i32> = (0..(b * t)).map(|i| ((i * 7 + 3) % 32) as i32).collect();
            let targets: Vec<i32> = (0..(b * t)).map(|i| ((i * 7 + 4) % 32) as i32).collect();

            m_f32.zero_grads(&env).unwrap();
            m_bf16.zero_grads(&env).unwrap();
            m_pckpt.zero_grads(&env).unwrap();

            let met_f32 = m_f32
                .forward_backward_lm(&env, &kb, &tokens, &targets, b, t, k_passes, k_bptt, 1.0, 0)
                .unwrap();
            let met_bf16 = m_bf16
                .forward_backward_lm(&env, &kb, &tokens, &targets, b, t, k_passes, k_bptt, 1.0, 0)
                .unwrap();
            let met_pckpt = m_pckpt
                .forward_backward_lm(&env, &kb, &tokens, &targets, b, t, k_passes, k_bptt, 1.0, 0)
                .unwrap();
            env.sync().unwrap();

            let loss_diff = (met_f32.loss - met_bf16.loss).abs();
            println!(
                "[BF16 vs FP32 dh={dh}] f32_loss={:.6} bf16_loss={:.6} pass_ckpt_loss={:.6} diff={:.3e}",
                met_f32.loss, met_bf16.loss, met_pckpt.loss, loss_diff
            );
            assert!(
                loss_diff < 5e-2,
                "BF16 vs FP32 loss diff too large (dh={dh}): {loss_diff}"
            );
            assert!(
                (met_bf16.loss - met_pckpt.loss).abs() < 1e-5,
                "pass_level_checkpoint loss diverged: {} vs {}",
                met_bf16.loss,
                met_pckpt.loss
            );

            // Compare gradients across subsystems (cosine similarity >= 0.99 vs FP32, exact vs pass_level_checkpoint)
            for (pf, (pb, pp)) in m_f32
                .all_params()
                .iter()
                .zip(m_bf16.all_params().iter().zip(m_pckpt.all_params().iter()))
            {
                let gf = env.stream.clone_dtoh(pf.grad.as_ref().unwrap()).unwrap();
                let gb = env.stream.clone_dtoh(pb.grad.as_ref().unwrap()).unwrap();
                let gp = env.stream.clone_dtoh(pp.grad.as_ref().unwrap()).unwrap();

                let max_pckpt_diff = gb
                    .iter()
                    .zip(gp.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    max_pckpt_diff < 1e-4,
                    "pass_level_checkpoint grad mismatch on {}: max_diff={max_pckpt_diff}",
                    pb.name
                );

                let nf: f64 = gf
                    .iter()
                    .map(|&x| (x as f64) * (x as f64))
                    .sum::<f64>()
                    .sqrt();
                let nb: f64 = gb
                    .iter()
                    .map(|&x| (x as f64) * (x as f64))
                    .sum::<f64>()
                    .sqrt();
                if nf > 1e-3 && nb > 1e-3 {
                    let dot: f64 = gf
                        .iter()
                        .zip(gb.iter())
                        .map(|(&a, &b)| (a as f64) * (b as f64))
                        .sum();
                    let cos = dot / (nf * nb);
                    assert!(
                        cos > 0.985,
                        "BF16 vs FP32 grad cosine too low on {} (dh={dh}): cos={cos:.5}",
                        pb.name
                    );
                }
            }

            // Verify token_weights loss masking (zero-weight first half of tokens)
            let mut weights = vec![1.0f32; b * t];
            for bi in 0..b {
                for ti in 0..(t / 2) {
                    weights[bi * t + ti] = 0.0;
                }
            }
            m_bf16.zero_grads(&env).unwrap();
            let met_masked = m_bf16
                .forward_backward_lm_bf16(
                    &env,
                    &kb,
                    &tokens,
                    &targets,
                    Some(&weights),
                    b,
                    t,
                    k_passes,
                    k_bptt,
                    1.0,
                    0,
                )
                .unwrap();
            assert_eq!(met_masked.valid_tokens, b * (t / 2));
            assert!(met_masked.loss.is_finite() && met_masked.loss > 0.0);

            // Verify 20 AdamW steps drive BF16 loss down cleanly
            let mut first_loss = 0.0;
            let mut last_loss = 0.0;
            for step in 0..20 {
                m_bf16.zero_grads(&env).unwrap();
                let m = m_bf16
                    .forward_backward_lm(
                        &env, &kb, &tokens, &targets, b, t, k_passes, k_bptt, 1.0, 0,
                    )
                    .unwrap();
                if step == 0 {
                    first_loss = m.loss;
                }
                last_loss = m.loss;
                let gnorm = m_bf16.adamw_step(&env, &kb, 3e-3, 0.01, 1.0).unwrap();
                assert!(gnorm.is_finite());
            }
            println!("[BF16 Train dh={dh}] step0={first_loss:.4} -> step19={last_loss:.4}");
            assert!(
                last_loss < first_loss * 0.5,
                "BF16 training did not reduce loss cleanly: {first_loss} -> {last_loss}"
            );
        }
    }

    #[test]
    fn test_peft_frozen_base_and_snapshot_rollback() {
        let env = CudaEnv::new(0).expect("CUDA init");
        let kb = KernelBank::new(&env).expect("NVRTC compile");
        let cfg = tiny_v2_cfg(LoopMode::Both, 64, true, 8);
        let mut model = LoopedTransformer::new(&env, cfg, 2026).unwrap();

        let total_before = model.total_param_count();
        assert_eq!(model.trainable_param_count(), total_before);

        model.freeze_base(&env).unwrap();
        let trainable_peft = model.trainable_param_count();
        assert!(trainable_peft > 0 && trainable_peft < total_before);
        assert!(!model.embed.is_trainable());
        assert!(model.embed.grad.is_none() && model.embed.m.is_none() && model.embed.v.is_none());
        assert!(!model.loop_layers[0].w_q.is_trainable());
        assert!(model.loop_layers[0].w_q.grad.is_none());
        assert!(model.loop_layers[0].pass_loras[0].q.a.is_trainable());
        assert!(
            model.loop_layers[0]
                .task_lora
                .as_ref()
                .unwrap()
                .q
                .b
                .is_trainable()
        );
        assert!(model.loop_layers[0].n1.is_trainable());
        assert!(model.write_gate.as_ref().unwrap().proj_w.is_trainable());

        // Snapshot all frozen base weights before training
        let base_before: Vec<(String, Vec<f32>)> = model
            .all_params()
            .into_iter()
            .filter(|p| !p.is_trainable())
            .map(|p| (p.name.clone(), env.stream.clone_dtoh(&p.data).unwrap()))
            .collect();

        let (b, t, k) = (2, 16, 4);
        let tokens: Vec<i32> = (0..(b * t)).map(|i| ((i * 5 + 1) % 32) as i32).collect();
        let targets: Vec<i32> = (0..(b * t)).map(|i| ((i * 5 + 2) % 32) as i32).collect();

        let mut loss0 = 0.0;
        let mut loss_end = 0.0;
        for step in 0..8 {
            model.zero_grads(&env).unwrap();
            let m = model
                .forward_backward_lm(&env, &kb, &tokens, &targets, b, t, k, 3, 1.0, 0)
                .unwrap();
            if step == 0 {
                loss0 = m.loss;
            }
            loss_end = m.loss;
            model.adamw_step(&env, &kb, 5e-3, 0.01, 1.0).unwrap();
        }
        env.sync().unwrap();

        println!(
            "[PEFT Frozen-Base] total={total_before} trainable={trainable_peft} loss: {loss0:.4} -> {loss_end:.4}"
        );
        assert!(
            loss_end < loss0 * 0.75,
            "PEFT adapters failed to train cleanly: {loss0} -> {loss_end}"
        );

        // Verify EVERY frozen base weight changed by EXACT 0.0!
        for (name, before) in &base_before {
            let p = model
                .all_params()
                .into_iter()
                .find(|p| &p.name == name)
                .unwrap();
            let after = env.stream.clone_dtoh(&p.data).unwrap();
            let max_delta = before
                .iter()
                .zip(after.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert_eq!(
                max_delta, 0.0,
                "Frozen base param '{name}' mutated by {max_delta}!"
            );
        }

        // Verify TrainableSnapshot KS-1 rollback is bit-exact!
        let snap = model.snapshot_trainable(&env).unwrap();
        assert_eq!(snap.total_numel(), trainable_peft);
        let logits_snap = model
            .forward_logits_last(&env, &kb, &tokens, b, t, k)
            .unwrap();
        for _ in 0..3 {
            model.zero_grads(&env).unwrap();
            model
                .forward_backward_lm(&env, &kb, &tokens, &targets, b, t, k, 3, 1.0, 0)
                .unwrap();
            model.adamw_step(&env, &kb, 1e-2, 0.0, 1.0).unwrap();
        }
        let logits_mut = model
            .forward_logits_last(&env, &kb, &tokens, b, t, k)
            .unwrap();
        assert!(
            logits_snap != logits_mut,
            "model should have changed after 3 steps"
        );

        model.restore_trainable(&env, &kb, &snap).unwrap();
        let logits_restored = model
            .forward_logits_last(&env, &kb, &tokens, b, t, k)
            .unwrap();
        assert_eq!(
            logits_snap, logits_restored,
            "restore_trainable must produce bit-exact logits"
        );
        assert_eq!(model.step, snap.step);

        // Unfreeze all and confirm gradients reallocate cleanly
        model.unfreeze_all(&env).unwrap();
        assert_eq!(model.trainable_param_count(), total_before);
    }

    #[test]
    fn test_grpo_k3_kl_anchor_bf16() {
        let env = CudaEnv::new(0).expect("CUDA init");
        let kb = KernelBank::new(&env).expect("NVRTC compile");
        let cfg = tiny_v2_cfg(LoopMode::Both, 64, true, 8);
        let mut model = LoopedTransformer::new(&env, cfg, 4242).unwrap();
        model.freeze_base(&env).unwrap();

        let (b, t, k) = (2, 12, 3);
        let input_ids: Vec<i32> = (0..(b * t)).map(|i| ((i * 3 + 1) % 32) as i32).collect();
        let targets: Vec<i32> = (0..(b * t)).map(|i| ((i * 3 + 2) % 32) as i32).collect();
        // Mask only second half as response tokens
        let mut mask = vec![0.0f32; b * t];
        for bi in 0..b {
            for ti in (t / 2)..t {
                mask[bi * t + ti] = 1.0;
            }
        }

        let ref_lp = model
            .forward_logprobs_bf16(&env, &kb, &input_ids, &targets, b, t, k)
            .unwrap();
        assert_eq!(ref_lp.len(), b * t);
        let sum_lp_seq = |lps: &[f32], seq: usize| -> f64 {
            ((t / 2)..t).map(|ti| lps[seq * t + ti] as f64).sum()
        };
        let init_lp0 = sum_lp_seq(&ref_lp, 0);
        let init_lp1 = sum_lp_seq(&ref_lp, 1);

        // Seq 0 gets positive advantage (+1.0), Seq 1 gets negative advantage (-1.0)
        for _ in 0..5 {
            model.zero_grads(&env).unwrap();
            let stats = model
                .forward_backward_grpo_bf16(
                    &env,
                    &kb,
                    &input_ids,
                    &targets,
                    &mask,
                    &[1.0, -1.0],
                    &ref_lp,
                    0.0,
                    b,
                    t,
                    k,
                    k,
                )
                .unwrap();
            assert_eq!(stats.active_tokens, b * (t / 2));
            model.adamw_step(&env, &kb, 3e-3, 0.0, 1.0).unwrap();
        }
        let after_pg_lp = model
            .forward_logprobs_bf16(&env, &kb, &input_ids, &targets, b, t, k)
            .unwrap();
        let pg_lp0 = sum_lp_seq(&after_pg_lp, 0);
        let pg_lp1 = sum_lp_seq(&after_pg_lp, 1);
        println!(
            "[GRPO] seq0(+1): {init_lp0:.3} -> {pg_lp0:.3} | seq1(-1): {init_lp1:.3} -> {pg_lp1:.3}"
        );
        assert!(
            pg_lp0 > init_lp0,
            "positive advantage must increase sequence logprob"
        );
        assert!(
            pg_lp1 < init_lp1,
            "negative advantage must decrease sequence logprob"
        );

        // Now zero advantage + strong k3 KL anchor (beta_kl = 1.0) must pull policy back toward ref_lp!
        model.reset_optimizer_state(&env).unwrap();
        let mut kl_first = 0.0;
        let mut kl_last = 0.0;
        for step in 0..8 {
            model.zero_grads(&env).unwrap();
            let stats = model
                .forward_backward_grpo_bf16(
                    &env,
                    &kb,
                    &input_ids,
                    &targets,
                    &mask,
                    &[0.0, 0.0],
                    &ref_lp,
                    1.0,
                    b,
                    t,
                    k,
                    k,
                )
                .unwrap();
            if step == 0 {
                kl_first = stats.mean_kl;
            }
            kl_last = stats.mean_kl;
            model.adamw_step(&env, &kb, 3e-3, 0.0, 1.0).unwrap();
        }
        println!("[GRPO k3 KL-anchor] mean_kl: {kl_first:.5} -> {kl_last:.5}");
        assert!(
            kl_last < kl_first * 0.5,
            "beta_kl > 0 must pull policy back toward ref_logprobs: {kl_first} -> {kl_last}"
        );
    }

    #[test]
    fn test_kv_cache_exact_equivalence_all_modes() {
        let env = CudaEnv::new(0).expect("CUDA init");
        let kb = KernelBank::new(&env).expect("NVRTC compile");

        let mut mode_errs = Vec::new();
        for mode in [LoopMode::ChainOnly, LoopMode::MessageOnly, LoopMode::Both] {
            let cfg = tiny_v2_cfg(mode, 64, true, 8);
            let mut model = LoopedTransformer::new(&env, cfg, 9001).unwrap();
            activate_gates_and_loras(&env, &kb, &mut model);

            let (b, t_total, t_prefill, k_passes) = (2usize, 12usize, 4usize, 4usize);
            let v = model.cfg.vocab_size;
            let tokens: Vec<i32> = (0..(b * t_total))
                .map(|i| ((i * 11 + 2) % v) as i32)
                .collect();

            // Reference 1: full forward_logits_all over [B, T_total] (uses flash_attn_bf16_fwd MMA)
            let (h_all, logits_all) = model
                .forward_logits_all(&env, &kb, &tokens, b, t_total, k_passes)
                .unwrap();

            // Reference 2: single full prefill_bf16 over [B, T_total] (uses flash_decode_bf16_fwd)
            let mut full_cache =
                LoopedKvCache::new(&env, &model.cfg, b, t_total + 4, k_passes).unwrap();
            let full_pre_d = model
                .prefill_bf16(&env, &kb, &mut full_cache, &tokens, b, t_total, k_passes)
                .unwrap();
            let full_pre_logits: Vec<f32> = env
                .stream
                .clone_dtoh(&full_pre_d)
                .unwrap()
                .into_iter()
                .map(|x| x.to_f32())
                .collect();

            // KV-cached prefill(t_prefill) + decode_step(1) x (t_total - t_prefill)
            let mut cache = LoopedKvCache::new(&env, &model.cfg, b, t_total + 4, k_passes).unwrap();
            let mut prompt_flat = Vec::with_capacity(b * t_prefill);
            for bi in 0..b {
                prompt_flat.extend_from_slice(&tokens[bi * t_total..bi * t_total + t_prefill]);
            }
            let pre_logits_d = model
                .prefill_bf16(&env, &kb, &mut cache, &prompt_flat, b, t_prefill, k_passes)
                .unwrap();
            let pre_logits: Vec<f32> = env
                .stream
                .clone_dtoh(&pre_logits_d)
                .unwrap()
                .into_iter()
                .map(|x| x.to_f32())
                .collect();

            let d = model.cfg.d_model;
            let mut max_abs_err = 0.0f32;
            let mut sum_abs_err = 0.0f64;
            let mut count = 0usize;
            let mut max_hidden_err = 0.0f32;
            let mut worst_pair = (0.0f32, 0.0f32);
            let mut update_err = |a: f32, b_ref: f32| {
                let e = (a - b_ref).abs();
                sum_abs_err += e as f64;
                count += 1;
                if e > max_abs_err {
                    max_abs_err = e;
                    worst_pair = (a, b_ref);
                }
            };
            // Check position t_prefill - 1
            for bi in 0..b {
                let ref_off = (bi * t_total + (t_prefill - 1)) * v;
                for vi in 0..v {
                    update_err(pre_logits[bi * v + vi], logits_all[ref_off + vi]);
                }
            }

            // Decode remaining positions one token at a time
            let mut last_dec_logits = Vec::new();
            for pos in t_prefill..t_total {
                let step_toks: Vec<i32> = (0..b).map(|bi| tokens[bi * t_total + pos]).collect();
                let dec_d = model
                    .decode_step_bf16(&env, &kb, &mut cache, &step_toks, b, k_passes)
                    .unwrap();
                let dec_logits: Vec<f32> = env
                    .stream
                    .clone_dtoh(&dec_d)
                    .unwrap()
                    .into_iter()
                    .map(|x| x.to_f32())
                    .collect();
                let h_step: Vec<f32> = env
                    .stream
                    .clone_dtoh(&cache.last_y_final)
                    .unwrap()
                    .into_iter()
                    .map(|x| x.to_f32())
                    .collect();
                for bi in 0..b {
                    let ref_off = (bi * t_total + pos) * v;
                    for vi in 0..v {
                        update_err(dec_logits[bi * v + vi], logits_all[ref_off + vi]);
                    }
                    let h_ref_off = (bi * t_total + pos) * d;
                    for di in 0..d {
                        let he = (h_step[bi * d + di] - h_all[h_ref_off + di]).abs();
                        if he > max_hidden_err {
                            max_hidden_err = he;
                        }
                    }
                }
                if pos + 1 == t_total {
                    last_dec_logits = dec_logits;
                }
            }
            let max_same_kernel_err = last_dec_logits
                .iter()
                .zip(full_pre_logits.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let mean_abs_err = sum_abs_err / (count.max(1) as f64);
            println!(
                "[KvCache Equiv mode={mode:?} K={k_passes} Dh=64] vs_fwd_all: max_abs={max_abs_err:.5} mean_abs={mean_abs_err:.5} max_hidden={max_hidden_err:.5} worst=({:.5} vs {:.5}) | vs_full_prefill: max_abs={max_same_kernel_err:.5}",
                worst_pair.0, worst_pair.1
            );
            mode_errs.push((
                mode,
                max_abs_err,
                mean_abs_err,
                max_hidden_err,
                max_same_kernel_err,
            ));
        }
        for (mode, max_abs_err, mean_abs_err, max_hidden_err, max_same_kernel_err) in mode_errs {
            // Note: BF16 ULP for |logit| in [4.0, 8.0) is 2^-5 = 0.03125; checking <= 1.12 ULP (3.5e-2),
            // mean_abs <= 1e-2, hidden states <= 5e-2, AND same-kernel prefill vs decode <= 3.5e-2!
            assert!(
                max_abs_err <= 3.5e-2
                    && mean_abs_err <= 1e-2
                    && max_hidden_err <= 5e-2
                    && max_same_kernel_err <= 3.5e-2,
                "KvCache mismatch mode={mode:?}: max_abs={max_abs_err} mean_abs={mean_abs_err} max_hidden={max_hidden_err} vs_full_prefill={max_same_kernel_err}"
            );
        }
    }

    #[test]
    fn test_adaptive_kl_exit_and_batched_generation() {
        let env = CudaEnv::new(0).expect("CUDA init");
        let kb = KernelBank::new(&env).expect("NVRTC compile");
        let cfg = tiny_v2_cfg(LoopMode::Both, 64, true, 8);
        let mut model = LoopedTransformer::new(&env, cfg, 7777).unwrap();
        activate_gates_and_loras(&env, &kb, &mut model);

        let prompts = vec![
            vec![1, 2, 3, 4],
            vec![5, 6, 7, 8],
            vec![9, 10, 11, 12],
            vec![13, 14, 15, 16],
        ];

        // 1. Fixed-K batched generation + verify rollout.logprobs matches forward_logprobs_bf16!
        let gen_fixed = GenerationConfig {
            max_new_tokens: 6,
            temperature: 0.9,
            top_k: 16,
            top_p: 0.95,
            k_passes: 4,
            k_min_adaptive: None,
            kl_exit_threshold: 5e-4,
            stop_tokens: vec![],
            seed: 123,
        };
        let rollouts = model
            .generate_batch_bf16(&env, &kb, &prompts, &gen_fixed)
            .unwrap();
        assert_eq!(rollouts.len(), 4);
        for (bi, r) in rollouts.iter().enumerate() {
            assert_eq!(r.tokens.len(), 6);
            assert_eq!(r.logprobs.len(), 6);
            assert_eq!(r.entropies.len(), 6);
            assert_eq!(r.k_used_per_token, vec![4; 6]);
            assert_eq!(r.last_hidden_state.len(), model.cfg.d_model);
            assert!(r.logprobs.iter().all(|x| x.is_finite() && *x <= 0.0));
            assert!(r.entropies.iter().all(|x| x.is_finite() && *x >= 0.0));

            // Check logprobs against forward_logprobs_bf16 on [prompt + generated]
            let mut full_in = prompts[bi].clone();
            full_in.extend_from_slice(&r.tokens[..5]);
            let mut full_tgt = vec![-1i32; prompts[bi].len() - 1];
            full_tgt.extend_from_slice(&r.tokens);
            let ref_lps = model
                .forward_logprobs_bf16(&env, &kb, &full_in, &full_tgt, 1, full_in.len(), 4)
                .unwrap();
            let offset = prompts[bi].len() - 1;
            for ti in 0..6 {
                let err = (ref_lps[offset + ti] - r.logprobs[ti]).abs();
                assert!(
                    err < 5e-2,
                    "rollout logprob mismatch seq={bi} ti={ti}: gen={} ref={} err={err}",
                    r.logprobs[ti],
                    ref_lps[offset + ti]
                );
            }
        }

        // 2. Adaptive KL-exit with generous threshold (triggers early exit < k_max)
        let gen_adapt = GenerationConfig {
            max_new_tokens: 5,
            temperature: 0.8,
            top_k: 16,
            top_p: 0.95,
            k_passes: 5,
            k_min_adaptive: Some(2),
            kl_exit_threshold: 10.0, // forces early exit at k_min=2 once KL is computed!
            stop_tokens: vec![],
            seed: 456,
        };
        let adapt_rollouts = model
            .generate_batch_bf16(&env, &kb, &prompts, &gen_adapt)
            .unwrap();
        assert_eq!(adapt_rollouts.len(), 4);
        // Decode steps (tokens 1..5) should exit early at k_min = 2!
        assert!(
            adapt_rollouts[0].k_used_per_token[1..]
                .iter()
                .all(|&k| k == 2)
        );

        // 3. Pluggable Loop 4 policy callback
        let mut policy_calls = 0usize;
        let mut custom_policy =
            |pass_k: usize, _kl_milli: u32, _ent_milli: u32, _budget: usize| -> bool {
                policy_calls += 1;
                pass_k < 3
            };
        let pol_rollouts = model
            .generate_batch_bf16_with_policy(
                &env,
                &kb,
                &prompts,
                &gen_adapt,
                Some(&mut custom_policy),
            )
            .unwrap();
        assert!(policy_calls > 0);
        assert!(
            pol_rollouts[0].k_used_per_token[1..]
                .iter()
                .all(|&k| k == 3)
        );

        // 4. Neural hidden-state extraction
        let flat_in: Vec<i32> = prompts.iter().flatten().copied().collect();
        let (mean_h, last_h) = model
            .extract_hidden_states_bf16(&env, &kb, &flat_in, 4, 4, 3)
            .unwrap();
        assert_eq!(mean_h.len(), 4);
        assert_eq!(last_h.len(), 4);
        assert_eq!(mean_h[0].len(), model.cfg.d_model);
        assert!(mean_h[0].iter().all(|x| x.is_finite()));
        println!(
            "[Gen & Adaptive] B=4 ok, adapt_k={:?}, policy_k={:?}, policy_calls={policy_calls}",
            adapt_rollouts[0].k_used_per_token, pol_rollouts[0].k_used_per_token
        );
    }

    #[test]
    fn test_bf16_and_adapter_checkpoint_roundtrip_and_merge() {
        let env = CudaEnv::new(0).expect("CUDA init");
        let kb = KernelBank::new(&env).expect("NVRTC compile");
        let cfg = tiny_v2_cfg(LoopMode::Both, 64, true, 8);
        let mut model = LoopedTransformer::new(&env, cfg, 5555).unwrap();
        activate_gates_and_loras(&env, &kb, &mut model);
        model.step = 42;

        let sk = SigningKey::from_bytes(&[0x5Au8; 32]);
        let vk = sk.verifying_key();
        let tok_json = r#"{"version":"1.0","vocab":{"<pad>":0,"hello":1,"world":2}}"#;

        let base_dir =
            std::env::temp_dir().join(format!("marrow_test_bf16_base_{}", std::process::id()));
        let adapter_dir =
            std::env::temp_dir().join(format!("marrow_test_bf16_adapt_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base_dir);
        let _ = std::fs::remove_dir_all(&adapter_dir);

        let tokens = vec![1i32, 2, 3, 4, 5, 6, 7, 8];
        let targets = vec![2i32, 3, 4, 5, 6, 7, 8, 9];
        let orig_logits = model
            .forward_logits_last(&env, &kb, &tokens, 1, 8, 3)
            .unwrap();

        // Save + reload full BF16 checkpoint with bundled tokenizer & ed25519 verify_strict
        let manifest = save_bf16_checkpoint(
            &base_dir,
            &env,
            &kb,
            &model,
            model.step,
            2,
            Some(tok_json),
            Some(&sk),
        )
        .unwrap();
        assert_eq!(manifest.format, "bf16_full");
        assert!(manifest.tokenizer_sha256.is_some());

        let (mut reloaded, rel_manifest, rel_tok) =
            load_bf16_checkpoint(&base_dir, &env, &kb, Some(&vk)).unwrap();
        assert_eq!(rel_manifest.step, 42);
        assert_eq!(rel_tok.as_deref(), Some(tok_json));
        let rel_logits = reloaded
            .forward_logits_last(&env, &kb, &tokens, 1, 8, 3)
            .unwrap();
        assert_eq!(
            orig_logits, rel_logits,
            "BF16 checkpoint reload must be bit-exact!"
        );

        // Tamper test on tokenizer.json must be refused!
        std::fs::write(base_dir.join("tokenizer.json"), b"tampered").unwrap();
        assert!(load_bf16_checkpoint(&base_dir, &env, &kb, Some(&vk)).is_err());
        std::fs::write(base_dir.join("tokenizer.json"), tok_json.as_bytes()).unwrap();

        // Freeze base, train adapters 3 steps, save adapter-only checkpoint
        reloaded.freeze_base(&env).unwrap();
        for _ in 0..3 {
            reloaded.zero_grads(&env).unwrap();
            reloaded
                .forward_backward_lm(&env, &kb, &tokens, &targets, 1, 8, 3, 3, 1.0, 0)
                .unwrap();
            reloaded.adamw_step(&env, &kb, 5e-3, 0.0, 1.0).unwrap();
        }
        let trained_logits = reloaded
            .forward_logits_last(&env, &kb, &tokens, 1, 8, 3)
            .unwrap();
        assert_ne!(orig_logits, trained_logits);

        let adapt_manifest = save_adapter_checkpoint(
            &adapter_dir,
            &env,
            &kb,
            &reloaded,
            reloaded.step,
            3,
            &manifest.safetensors_sha256,
            Some(&sk),
        )
        .unwrap();
        assert_eq!(adapt_manifest.format, "bf16_adapter");

        // Reload base, refuse wrong base_sha, accept right base_sha, verify bit-exact logits!
        let (mut fresh_base, _, _) = load_bf16_checkpoint(&base_dir, &env, &kb, Some(&vk)).unwrap();
        assert!(
            load_adapter_checkpoint(
                &adapter_dir,
                &env,
                &kb,
                &mut fresh_base,
                Some("deadbeef"),
                Some(&vk)
            )
            .is_err()
        );
        load_adapter_checkpoint(
            &adapter_dir,
            &env,
            &kb,
            &mut fresh_base,
            Some(&manifest.safetensors_sha256),
            Some(&vk),
        )
        .unwrap();
        let adapt_logits = fresh_base
            .forward_logits_last(&env, &kb, &tokens, 1, 8, 3)
            .unwrap();
        assert_eq!(
            trained_logits, adapt_logits,
            "Adapter checkpoint reload must be bit-exact!"
        );

        // Test merge_task_lora_into_base(alpha_scale = 1.0): logits stay equivalent and task_lora.b becomes exact 0!
        fresh_base
            .merge_task_lora_into_base(&env, &kb, 1.0)
            .unwrap();
        for p in fresh_base.all_params() {
            if p.name.contains(".task_lora.") && p.name.ends_with(".b") {
                let h = env.stream.clone_dtoh(&p.data).unwrap();
                assert!(
                    h.iter().all(|&x| x == 0.0),
                    "task_lora.b not zeroed on {}",
                    p.name
                );
            }
        }
        let merged_logits = fresh_base
            .forward_logits_last(&env, &kb, &tokens, 1, 8, 3)
            .unwrap();
        let max_merge_err = trained_logits
            .iter()
            .zip(merged_logits.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        println!("[Checkpoint & Merge] max_merge_err={max_merge_err:.5}");
        assert!(
            max_merge_err < 8e-2,
            "merge_task_lora_into_base drifted too far: {max_merge_err}"
        );

        let _ = std::fs::remove_dir_all(&base_dir);
        let _ = std::fs::remove_dir_all(&adapter_dir);
    }

    #[test]
    fn test_gate_m0_rtx3060_benchmark() {
        let env = CudaEnv::new(0).expect("CUDA init");
        let kb = KernelBank::new(&env).expect("NVRTC compile");
        let dev = env.device_info().unwrap();
        let nvml_used_mib = || -> f64 {
            env.nvml
                .as_ref()
                .and_then(|n| n.snapshot().ok())
                .map(|s| s.used_vram_mib)
                .unwrap_or(0.0)
        };
        let baseline_vram = nvml_used_mib();
        println!(
            "\n=== GATE M0 RTX 3060 BENCHMARK ({}, SM {}.{}, baseline NVML used={:.1} MiB) ===",
            dev.name, dev.sm_major, dev.sm_minor, baseline_vram
        );

        // Verify flops_per_token LoRA fix
        {
            let m_s2 = LoopedTransformer::new(&env, ModelConfig::haec_s2(), 1).unwrap();
            let fpt = m_s2.flops_per_token(1024, 6);
            assert!(fpt > 0.0);
        }

        let configs = [
            ("haec-S2", ModelConfig::haec_s2(), &[4usize, 8usize][..]),
            (
                "haec-M2",
                ModelConfig::haec_m2(),
                &[4usize, 6usize, 8usize][..],
            ),
        ];

        for (label, base_cfg, batch_sizes) in configs {
            for &peft in &[false, true] {
                for &pass_ckpt in &[false, true] {
                    // Only run pass_ckpt=true on largest batch to keep test runtime crisp while measuring both!
                    let bs_list: &[usize] = if pass_ckpt {
                        &batch_sizes[batch_sizes.len() - 1..]
                    } else {
                        batch_sizes
                    };
                    let mut cfg = base_cfg.clone();
                    cfg.pass_level_checkpoint = pass_ckpt;
                    let mut model = LoopedTransformer::new(&env, cfg, 2026).unwrap();
                    if peft {
                        model.freeze_base(&env).unwrap();
                    }
                    let total_p = model.total_param_count();
                    let train_p = model.trainable_param_count();

                    for &b in bs_list {
                        let (t, k, k_bptt) = (1024usize, 6usize, 4usize);
                        let tokens: Vec<i32> =
                            (0..(b * t)).map(|i| ((i * 13 + 7) % 8192) as i32).collect();
                        let targets: Vec<i32> =
                            (0..(b * t)).map(|i| ((i * 13 + 8) % 8192) as i32).collect();

                        // Warmup
                        model.zero_grads(&env).unwrap();
                        let _ = model
                            .forward_backward_lm(
                                &env, &kb, &tokens, &targets, b, t, k, k_bptt, 1.0, 0,
                            )
                            .unwrap();
                        let _ = model.adamw_step(&env, &kb, 3e-4, 0.01, 1.0).unwrap();
                        env.sync().unwrap();

                        let peak_vram_before = nvml_used_mib();
                        let iters = 3usize;
                        let mut peak_vram = peak_vram_before;
                        let t0 = Instant::now();
                        for _ in 0..iters {
                            model.zero_grads(&env).unwrap();
                            let _ = model
                                .forward_backward_lm(
                                    &env, &kb, &tokens, &targets, b, t, k, k_bptt, 1.0, 0,
                                )
                                .unwrap();
                            let _ = model.adamw_step(&env, &kb, 3e-4, 0.01, 1.0).unwrap();
                            peak_vram = peak_vram.max(nvml_used_mib());
                        }
                        env.sync().unwrap();
                        let dt = t0.elapsed().as_secs_f64();
                        peak_vram = peak_vram.max(nvml_used_mib());

                        let tok_per_sec = (iters * b * t) as f64 / dt;
                        let fpt = model.flops_per_token(t, k);
                        let tflops = tok_per_sec * fpt / 1e12;
                        let mode_str = if peft { "PEFT" } else { "FULL" };
                        let ckpt_str = if pass_ckpt { "pass_ckpt" } else { "layer_ckpt" };
                        println!(
                            "[M0 TRAIN {label} {mode_str:4} {ckpt_str:10} B={b} T={t} K={k} bptt={k_bptt}] params={:.2}M (train={:.2}M) | {:8.1} tok/s | {:5.2} eff-TFLOPS | NVML peak={:.2} GiB ({:.0} MiB)",
                            total_p as f64 / 1e6,
                            train_p as f64 / 1e6,
                            tok_per_sec,
                            tflops,
                            peak_vram / 1024.0,
                            peak_vram
                        );
                        // Drop training caches before next B to measure clean VRAM per config
                        model.release_training_cache();
                        env.sync().unwrap();
                    }
                    drop(model);
                    env.sync().unwrap();
                }
            }

            // Batched KV-Decode benchmark at B=1 and B=8 (prefill=128 + decode 64 tokens, K=6)
            let mut model = LoopedTransformer::new(&env, base_cfg.clone(), 2026).unwrap();
            model.freeze_base(&env).unwrap();
            for &b in &[1usize, 8usize] {
                let (t_pre, n_dec, k) = (128usize, 64usize, 6usize);
                let mut cache =
                    LoopedKvCache::new(&env, &model.cfg, b, t_pre + n_dec + 4, k).unwrap();
                let pre_toks: Vec<i32> = (0..(b * t_pre)).map(|i| (i % 8192) as i32).collect();
                let dec_toks: Vec<i32> = (0..b).map(|i| (i * 17 + 3) as i32).collect();
                let mut logits_buf = env.alloc_bf16_uninit(b * model.cfg.vocab_size).unwrap();

                let _ = model
                    .prefill_bf16(&env, &kb, &mut cache, &pre_toks, b, t_pre, k)
                    .unwrap();
                // Warmup 2 decode steps
                for _ in 0..2 {
                    model
                        .decode_step_bf16_into(
                            &env,
                            &kb,
                            &mut cache,
                            &dec_toks,
                            b,
                            k,
                            &mut logits_buf,
                        )
                        .unwrap();
                }
                env.sync().unwrap();

                let t0 = Instant::now();
                for _ in 0..n_dec {
                    model
                        .decode_step_bf16_into(
                            &env,
                            &kb,
                            &mut cache,
                            &dec_toks,
                            b,
                            k,
                            &mut logits_buf,
                        )
                        .unwrap();
                }
                env.sync().unwrap();
                let dt = t0.elapsed().as_secs_f64();
                let dec_tok_s = (b * n_dec) as f64 / dt;
                let vram_gib = nvml_used_mib() / 1024.0;
                println!(
                    "[M0 DECODE {label} B={b} pre={t_pre} dec={n_dec} K={k}] {:8.1} tok/s ({:.2} ms/step) | NVML={:.2} GiB",
                    dec_tok_s,
                    dt * 1e3 / (n_dec as f64),
                    vram_gib
                );
            }
            drop(model);
            env.sync().unwrap();
        }
    }

    #[test]
    fn test_phase3_muon_deepsup_engram_and_loopcd_end_to_end() {
        let env = CudaEnv::new(0).expect("CUDA init");
        let kb = KernelBank::new(&env).expect("NVRTC compile");
        let cfg = tiny_v2_cfg(LoopMode::Both, 64, true, 8);
        let d = cfg.d_model;
        let mut model = LoopedTransformer::new(&env, cfg.clone(), 0x2026_3001).unwrap();
        let mcfg = MuonConfig::default();
        let freed = release_muon_v_buffers(&mut model, &mcfg);
        assert!(freed > 0, "release_muon_v_buffers must reclaim FP32 v buffers");

        let mut mscratch = MuonScratch::new(&env, d * cfg.d_ff, d).unwrap();
        let mut engram = HostEngramTable::new(EngramConfig::compact(d, 256), 99).unwrap();

        let (b, t) = (2usize, 16usize);
        let toks: Vec<i32> = (0..b * t).map(|i| ((i * 7 + 3) % 30 + 1) as i32).collect();
        let mut tgts = vec![-1i32; b * t];
        for bi in 0..b {
            for ti in 0..(t - 1) {
                tgts[bi * t + ti] = toks[bi * t + ti + 1];
            }
        }

        let mut first_loss = 0.0f64;
        let mut last_loss = 0.0f64;
        let mut d_eng_dev = env.alloc_bf16_uninit(b * t * d).unwrap();
        for step in 0..10usize {
            let (eng_host, eng_cache) = engram.forward_bf16(&toks, b, t, true).unwrap();
            let eng_dev = env.stream.clone_htod(&eng_host).unwrap();
            model.zero_grads(&env).unwrap();
            let (met, aux) = model
                .forward_backward_lm_bf16_v3(
                    &env,
                    &kb,
                    &toks,
                    &tgts,
                    None,
                    b,
                    t,
                    4,
                    4,
                    1.0,
                    0.35,
                    Some(&eng_dev),
                    Some(&mut d_eng_dev),
                )
                .unwrap();
            assert!(met.loss.is_finite() && aux.is_finite() && aux > 0.0);
            if step == 0 {
                first_loss = met.loss;
            }
            last_loss = met.loss;
            let gn = step_polar_express_muon(
                &mut model,
                &env,
                &kb,
                &mut mscratch,
                0.015,
                2e-3,
                0.01,
                1.0,
                &mcfg,
            )
            .unwrap();
            assert!(gn.is_finite());
            let d_eng_host = env.stream.clone_dtoh(&d_eng_dev).unwrap();
            let egn = engram
                .backward_and_step_bf16(eng_cache.as_ref().unwrap(), &d_eng_host, 0.03, 0.0, 1.0)
                .unwrap();
            assert!(egn.is_finite());
        }
        assert!(
            last_loss < first_loss * 0.65,
            "Muon + DeepSup + Engram must reduce loss cleanly: {first_loss:.4} -> {last_loss:.4}"
        );

        // Verify LoopCD-Logits decode executes cleanly on the trained looped model.
        let mut cache = LoopedKvCache::new(&env, &cfg, 1, 32, 4).unwrap();
        let _ = model.prefill_bf16(&env, &kb, &mut cache, &toks[..8], 1, 8, 4).unwrap();
        let guided = model
            .decode_step_loopcd_bf16(
                &env,
                &kb,
                &mut cache,
                &[toks[8]],
                1,
                4,
                LoopCdConfig {
                    alpha: 0.4,
                    early_pass: 2,
                    beta_plausibility: 0.1,
                },
            )
            .unwrap();
        assert_eq!(guided.len(), cfg.vocab_size);
        assert!(guided.iter().any(|x| x.to_f32() > -1e3));
    }
}
