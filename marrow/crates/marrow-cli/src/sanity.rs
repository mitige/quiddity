//! R03 `sanity`: grounded-story trainer sanity gate against a unigram bits-per-char baseline.

use std::collections::HashMap;
use std::time::Instant;

use anyhow::Result;
use ed25519_dalek::SigningKey;
use marrow_cuda::CudaEnv;
use marrow_cuda::provenance::{ProvenanceLedger, ProvenanceSpan};
use marrow_kernels::KernelBank;
use marrow_loop::{LoopCountSampler, LoopScheduleConfig};
use marrow_nn::{LoopedTransformer, ModelConfig};
use marrow_token::{BOS_ID, ByteBpeTokenizer, EOS_ID, PAD_ID};
use quiddity_paths::WorkspacePaths;
use rand::{Rng, SeedableRng};
use rand_xoshiro::Xoshiro256PlusPlus;
use serde::Serialize;

pub(crate) fn generate_grounded_stories(count: usize, seed: u64) -> Vec<String> {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
    let names = [
        "Lily", "Tom", "Mia", "Ben", "Nora", "Sam", "Ava", "Leo", "Ella", "Max", "Zoe", "Owen",
    ];
    let friends = [
        "Mom",
        "Dad",
        "Grandma",
        "the puppy",
        "the kitten",
        "the little bird",
        "her brother",
        "his friend",
    ];
    let rooms = [
        "kitchen", "garden", "bedroom", "sunroom", "hallway", "workshop", "porch", "library",
    ];
    let colors = [
        "red", "blue", "green", "yellow", "wooden", "shiny", "soft", "painted", "striped", "tiny",
    ];
    let objects = [
        "ball", "cup", "box", "block", "drum", "book", "kite", "spoon", "lantern", "wagon", "bell",
        "marble",
    ];
    let containers = [
        "basket", "shelf", "table", "crate", "chest", "rug", "bench", "drawer",
    ];
    let actions = [
        "picked up",
        "rolled",
        "carried",
        "opened",
        "stacked",
        "cleaned",
        "painted",
        "fixed",
    ];
    let feelings = ["happy", "proud", "curious", "calm", "excited", "surprised"];
    let lessons = [
        "Sharing made the game much better.",
        "Trying slowly helped solve the puzzle.",
        "Asking kindly brought a warm smile.",
        "Putting things back kept the room neat.",
        "Listening carefully made the next step clear.",
        "Working together finished the job before dusk.",
    ];

    let mut stories = Vec::with_capacity(count);
    for _ in 0..count {
        let name = names[rng.gen_range(0..names.len())];
        let friend = friends[rng.gen_range(0..friends.len())];
        let room = rooms[rng.gen_range(0..rooms.len())];
        let c1 = colors[rng.gen_range(0..colors.len())];
        let o1 = objects[rng.gen_range(0..objects.len())];
        let c2 = colors[rng.gen_range(0..colors.len())];
        let o2 = objects[rng.gen_range(0..objects.len())];
        let cont = containers[rng.gen_range(0..containers.len())];
        let act = actions[rng.gen_range(0..actions.len())];
        let feel = feelings[rng.gen_range(0..feelings.len())];
        let lesson = lessons[rng.gen_range(0..lessons.len())];

        let s = format!(
            "[SCENE room={room} agent={name} other={friend} obj1={c1}_{o1} obj2={c2}_{o2} loc={cont}] \
             One morning in the {room}, {name} saw a {c1} {o1} resting on the {cont}. \
             {name} {act} the {c1} {o1} and showed it to {friend}. \
             Look at this {c1} {o1}, said {name}, it is right beside the {c2} {o2}! \
             {friend} smiled and placed the {c2} {o2} into the {cont} so nothing would roll away. \
             {name} felt very {feel} because they built a tidy little game together. \
             {lesson}\n"
        );
        stories.push(s);
    }
    stories
}

#[derive(Serialize)]
pub(crate) struct SanityReport {
    model_name: String,
    num_params: usize,
    vocab_active: usize,
    steps: usize,
    tokens_seen: usize,
    unigram_val_bpc: f64,
    initial_val_bpc: f64,
    final_val_bpc: f64,
    bpc_reduction_vs_unigram_pct: f64,
    r03_bpc_gate_passed: bool,
    ckpt_roundtrip_bit_exact: bool,
    ckpt_tamper_rejected: bool,
    r03_go: bool,
    wall_s: f64,
    joules: f64,
}

pub(crate) fn compute_unigram_bpc(train_text: &str, val_text: &str) -> f64 {
    let mut counts: HashMap<u8, usize> = HashMap::new();
    let total_train = train_text.len() + 256; // Laplace smoothing
    for b in 0u8..=255 {
        counts.insert(b, 1);
    }
    for &b in train_text.as_bytes() {
        *counts.entry(b).or_insert(1) += 1;
    }
    let mut bits = 0.0f64;
    for &b in val_text.as_bytes() {
        let p = counts[&b] as f64 / total_train as f64;
        bits += -p.log2();
    }
    bits / val_text.len().max(1) as f64
}

pub(crate) fn run_sanity(
    paths: &WorkspacePaths,
    steps: usize,
    batch: usize,
    seq_len: usize,
) -> Result<()> {
    let env = CudaEnv::new(0)?;
    let bank = KernelBank::new(&env)?;
    let mut span = ProvenanceSpan::start("R03", "sanity_tinystories", env.nvml.as_ref());

    let train_stories = generate_grounded_stories(2400, 3001);
    let val_stories = generate_grounded_stories(200, 9001);
    let train_refs: Vec<&str> = train_stories.iter().map(|s| s.as_str()).collect();
    let tok = ByteBpeTokenizer::train(&train_refs, 2048, 4);

    let train_concat = train_stories.join("");
    let val_concat = val_stories.join("");
    let unigram_val_bpc = compute_unigram_bpc(&train_concat, &val_concat);

    let mut train_ids: Vec<i32> = Vec::new();
    for s in &train_stories {
        train_ids.push(BOS_ID as i32);
        train_ids.extend(tok.encode(s).into_iter().map(|x| x as i32));
        train_ids.push(EOS_ID as i32);
    }
    let mut val_ids: Vec<i32> = Vec::new();
    let mut val_chars = 0usize;
    for s in &val_stories {
        val_chars += s.len();
        val_ids.push(BOS_ID as i32);
        val_ids.extend(tok.encode(s).into_iter().map(|x| x as i32));
        val_ids.push(EOS_ID as i32);
    }

    let mut cfg = ModelConfig::s_35m();
    cfg.vocab_size = tok.active_vocab_size().next_multiple_of(64);
    let mut model = LoopedTransformer::new(&env, cfg.clone(), 42)?;
    let num_params = model.num_params();

    let eval_bpc = |m: &LoopedTransformer| -> Result<f64> {
        let n_eval_seqs = (val_ids.len() / (seq_len + 1)).min(16).max(1);
        let mut total_nats = 0.0f64;
        let mut total_toks = 0usize;
        for si in 0..n_eval_seqs {
            let off = si * (seq_len + 1);
            let inp = &val_ids[off..off + seq_len];
            let tgt = &val_ids[off + 1..off + 1 + seq_len];
            let fm = m.forward_eval_lm(&env, &bank, inp, tgt, 1, seq_len, 4, 0)?;
            total_nats += fm.loss * fm.valid_tokens as f64;
            total_toks += fm.valid_tokens;
        }
        let chars_per_tok = (val_chars as f64) / (val_ids.len().max(1) as f64);
        let bits_per_tok = (total_nats / total_toks.max(1) as f64) / std::f64::consts::LN_2;
        Ok(bits_per_tok / chars_per_tok)
    };

    let initial_val_bpc = eval_bpc(&model)?;
    let mut k_sampler = LoopCountSampler::new(LoopScheduleConfig::for_stage(2), 77);
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(555);

    let t0 = Instant::now();
    let mut tokens_seen = 0usize;
    let max_off = train_ids.len().saturating_sub(seq_len + 2);
    for step in 0..steps {
        let mut inp = vec![PAD_ID as i32; batch * seq_len];
        let mut tgt = vec![-1i32; batch * seq_len];
        for bi in 0..batch {
            let off = rng.gen_range(0..max_off);
            inp[bi * seq_len..(bi + 1) * seq_len].copy_from_slice(&train_ids[off..off + seq_len]);
            tgt[bi * seq_len..(bi + 1) * seq_len]
                .copy_from_slice(&train_ids[off + 1..off + 1 + seq_len]);
        }
        let k = k_sampler.sample_k().min(6);
        let lr = if step < 15 {
            3e-4 * ((step + 1) as f32 / 15.0)
        } else {
            let prog = (step - 15) as f32 / (steps.saturating_sub(15).max(1) as f32);
            3e-4 * (0.1 + 0.9 * 0.5 * (1.0 + (std::f32::consts::PI * prog).cos()))
        };
        model.zero_grads(&env)?;
        let _fm =
            model.forward_backward_lm(&env, &bank, &inp, &tgt, batch, seq_len, k, 4, 1.0, 0)?;
        model.adamw_step(&env, &bank, lr, 0.1, 1.0)?;
        tokens_seen += batch * seq_len;
        if step % 20 == 0 {
            span.sample_vram();
        }
    }
    env.sync()?;
    let wall_s = t0.elapsed().as_secs_f64();
    let final_val_bpc = eval_bpc(&model)?;
    let bpc_reduction_vs_unigram_pct = (1.0 - final_val_bpc / unigram_val_bpc) * 100.0;
    let r03_bpc_gate_passed = final_val_bpc < unigram_val_bpc * 0.80;

    // Verify signed checkpoint save + bit-exact reload + tamper rejection (KS-7)
    let ckpt_dir = paths.checkpoint("r03_sanity");
    let sk_bytes = [0x42u8; 32];
    let sk = SigningKey::from_bytes(&sk_bytes);
    let vk = sk.verifying_key();
    let _manifest = model.save_ckpt(&env, -1, &ckpt_dir, Some(&sk))?;

    let mut reloaded = LoopedTransformer::new(&env, cfg.clone(), 9999)?;
    reloaded.load_ckpt(&env, &ckpt_dir, Some(&vk))?;
    let reloaded_bpc = eval_bpc(&reloaded)?;
    let ckpt_roundtrip_bit_exact = (reloaded_bpc - final_val_bpc).abs() == 0.0;

    // Tamper test: flip 1 byte in a copy and assert load_ckpt refuses!
    let tamper_dir = paths.checkpoint("r03_tamper_test");
    std::fs::create_dir_all(&tamper_dir)?;
    std::fs::copy(
        ckpt_dir.join("manifest.json"),
        tamper_dir.join("manifest.json"),
    )?;
    let mut raw = std::fs::read(ckpt_dir.join("wmuu-haec.safetensors"))?;
    if let Some(last) = raw.last_mut() {
        *last ^= 0x01;
    }
    std::fs::write(tamper_dir.join("wmuu-haec.safetensors"), &raw)?;
    let ckpt_tamper_rejected = reloaded.load_ckpt(&env, &tamper_dir, Some(&vk)).is_err();
    let _ = std::fs::remove_dir_all(&tamper_dir);

    let r03_go = r03_bpc_gate_passed && ckpt_roundtrip_bit_exact && ckpt_tamper_rejected;
    let entry = span.finish(
        wall_s,
        format!(
            "sanity steps={steps} unigram_bpc={unigram_val_bpc:.3} val_bpc={final_val_bpc:.3} red={bpc_reduction_vs_unigram_pct:.1}% ckpt_ok={ckpt_roundtrip_bit_exact} tamper_rej={ckpt_tamper_rejected}"
        ),
    );
    ProvenanceLedger::new(paths.provenance_ledger()).append(&entry)?;

    let report = SanityReport {
        model_name: cfg.name,
        num_params,
        vocab_active: tok.active_vocab_size(),
        steps,
        tokens_seen,
        unigram_val_bpc,
        initial_val_bpc,
        final_val_bpc,
        bpc_reduction_vs_unigram_pct,
        r03_bpc_gate_passed,
        ckpt_roundtrip_bit_exact,
        ckpt_tamper_rejected,
        r03_go,
        wall_s,
        joules: entry.joules,
    };
    println!("{}", serde_json::to_string_pretty(&report)?);
    if !r03_go {
        anyhow::bail!("R03 sanity gate FAILED");
    }
    Ok(())
}
