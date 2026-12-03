//! Rounds N02-N03 (gates M0.5 & M1): `run_phase2_init`.

use std::fs::{self};
use std::path::Path;
use std::time::Instant;

use anyhow::{Context, Result, bail};
use cradle::run_all_24_escape_tests;
use marrow_cuda::CudaEnv;
use marrow_cuda::provenance::{ProvenanceLedger, ProvenanceSpan};
use marrow_curriculum::{
    generate_nursery_retention_dialogues, generate_procedural_english, generate_procedural_rust,
};
use marrow_eval::FrozenEvalManifest;
use marrow_kernels::KernelBank;
use marrow_memory::{KnowledgeDoc, KnowledgePartition, build_builtin_rust_and_marrow_kb};
use marrow_nn::{LoopedTransformer, ModelConfig, load_bf16_checkpoint, save_bf16_checkpoint};
use marrow_token::ByteBpeTokenizer;

use crate::load_founder_signing_key;
use crate::stages::helpers::{
    check_nvml_vram_ks2, collect_non_eval_marrow_rust_sources, is_eval_contaminated_doc,
    load_dialogue_seeds, load_knowledge_jsonl, merge_and_dedup_kb_docs, strip_special_control_tags,
    write_pretty_json,
};
use crate::stages::report::Phase2InitReport;

/// Executes Rounds `N02–N03` (Gates `M0.5` & `M1`):
/// - Builds deduplicated `data/local_rust_kb.jsonl` (builtin Rust + `marrow` APIs excluding
///   `marrow-eval` + `data/primord_seed/local_rust_kb_extra.jsonl`),
/// - Trains ONE frozen zero-contamination `ByteBpeTokenizer::train_v2(..., 8192, 2)` and verifies
///   lossless round-trip, 4-space indent compression, and GPT boundary invariance,
/// - Builds and SHA-256-pins `results/frozen_eval_v2.manifest.json` BEFORE any training,
/// - Initializes `ModelConfig::haec_s2()` (`40.61M` total, `11.25M` PEFT trainable), signs with
///   founder ed25519 key, and saves verified BF16 checkpoint + bundled tokenizer to
///   `results/checkpoints/haec_v2_n03_init/`,
/// - Runs live `24/24` `cradle::run_all_24_escape_tests()`, writes `results/n02_n03_init.json`,
///   and logs NVML provenance to `results/provenance.jsonl`.
pub fn run_phase2_init(repo_root: &Path) -> Result<()> {
    let t_total = Instant::now();
    let env = CudaEnv::new(0).context("CUDA init in run_phase2_init")?;
    let kb = KernelBank::new(&env).context("NVRTC KernelBank init in run_phase2_init")?;
    let mut span = ProvenanceSpan::start("N02-N03", "phase2_init", env.nvml.as_ref());

    // 1. Build deduplicated local Rust + marrow KB (zero contamination: never include marrow-eval).
    let marrow_root = repo_root.join("marrow");
    let builtin_raw = build_builtin_rust_and_marrow_kb(&marrow_root)
        .context("build_builtin_rust_and_marrow_kb failed")?;
    let builtin_filtered: Vec<KnowledgeDoc> = builtin_raw
        .into_iter()
        .filter(|d| !is_eval_contaminated_doc(d))
        .collect();
    let kb_builtin_marrow_docs = builtin_filtered.len();

    let extra_kb_path = repo_root.join("data/primord_seed/local_rust_kb_extra.jsonl");
    let extra_docs = if extra_kb_path.exists() {
        load_knowledge_jsonl(&extra_kb_path)?
    } else {
        Vec::new()
    };
    let kb_extra_seed_docs = extra_docs.len();

    let merged_kb_docs = merge_and_dedup_kb_docs(builtin_filtered, extra_docs);
    let kb_total_dedup_docs = merged_kb_docs.len();
    let kb_path = repo_root.join("data/local_rust_kb.jsonl");
    KnowledgePartition::from_docs("local_rust_kb", merged_kb_docs.clone())
        .save_jsonl(&kb_path)
        .with_context(|| format!("failed to save {}", kb_path.display()))?;
    eprintln!(
        "[N02] Built {} ({} builtin+marrow + {} extra -> {} deduplicated docs)",
        kb_path.display(),
        kb_builtin_marrow_docs,
        kb_extra_seed_docs,
        kb_total_dedup_docs
    );

    // 2. Assemble zero-contamination tokenizer training corpus (NEVER touching marrow-eval!).
    let mut corpus_owned: Vec<String> = Vec::with_capacity(4096);

    let (seed_en, seed_rs, seed_other) = load_dialogue_seeds(repo_root)?;
    for ex in seed_en
        .iter()
        .chain(seed_rs.iter())
        .chain(seed_other.iter())
    {
        for turn in &ex.turns {
            let cleaned = strip_special_control_tags(&turn.content);
            if !cleaned.is_empty() {
                corpus_owned.push(cleaned);
            }
        }
    }

    let proc_en = generate_procedural_english(2026_0102, 160, &merged_kb_docs);
    let proc_nursery = generate_nursery_retention_dialogues(2026_0103, 120);
    let proc_rs = generate_procedural_rust(2026_0104, None, 360, 120);
    for ex in proc_en
        .iter()
        .chain(proc_nursery.iter())
        .chain(proc_rs.iter())
    {
        for turn in &ex.turns {
            let cleaned = strip_special_control_tags(&turn.content);
            if !cleaned.is_empty() {
                corpus_owned.push(cleaned);
            }
        }
    }

    for doc in &merged_kb_docs {
        corpus_owned.push(format!("{}\n{}", doc.title, doc.text));
    }

    let marrow_rs_sources = collect_non_eval_marrow_rust_sources(&marrow_root)?;
    corpus_owned.extend(marrow_rs_sources);

    let corpus_refs: Vec<&str> = corpus_owned.iter().map(String::as_str).collect();
    let tokenizer_corpus_docs = corpus_refs.len();
    eprintln!(
        "[N02] Training ByteBpeTokenizer::train_v2 (V=8192, min_freq=2) on {} zero-contamination docs...",
        tokenizer_corpus_docs
    );
    let tok = ByteBpeTokenizer::train_v2(&corpus_refs, 8192, 2);

    // Verify ALL tokenizer v2 invariants!
    let roundtrip_probes = [
        "The quick brown fox jumps over the lazy dog's fence—verify 123,456 and α/β!",
        "    pub fn solve_slice(xs: &[i32]) -> i32 {\n        let mut acc: i64 = 0;\n        for &x in xs {\n            acc += x as i64;\n        }\n        acc.clamp(i32::MIN as i64, i32::MAX as i64) as i32\n    }\n",
        "fn pick<'a, T: Ord>(a: &'a T, b: &'a T) -> &'a T { if a <= b { a } else { b } }",
        "<system>Stay grounded.<eot><user>Check E0382.<eot><assistant><think>Inspect move semantics.</think><retrieve>E0382 moved value</retrieve><result>Borrow with &.</result><code>pub fn f(x: &str) -> usize { x.len() }</code><refuse>Missing input.<eot>",
    ];
    for probe in &roundtrip_probes {
        if probe.contains('<') && probe.contains('>') {
            let ids = tok.encode_with_specials(probe);
            let dec = tok.decode_with_specials(&ids);
            if &dec != probe {
                bail!("Tokenizer special round-trip mismatch:\nexpected: {probe}\ngot:      {dec}");
            }
        } else {
            let ids = tok.encode(probe);
            let dec = tok.decode(&ids);
            if &dec != probe {
                bail!(
                    "Tokenizer lossless round-trip mismatch:\nexpected: {probe}\ngot:      {dec}"
                );
            }
        }
    }
    let tokenizer_roundtrip_ok = true;

    let indent4_ids = tok.encode("    ");
    let tokenizer_indent4_single_token = indent4_ids.len() == 1;
    if !tokenizer_indent4_single_token {
        bail!(
            "Tokenizer v2 4-space indent invariant failed: \"    \" encoded to {} tokens ({:?}), expected 1",
            indent4_ids.len(),
            indent4_ids
        );
    }

    let boundary_pairs = [
        ("pub fn f(x: i32)", " -> i32 { x + 1 }"),
        ("Answer:", " The causal confounder is temperature."),
        ("let xs = vec![1, 2, 3];", " xs.iter().sum()"),
    ];
    for (p, t) in &boundary_pairs {
        let mut concat_ids = tok.encode(p);
        concat_ids.extend(tok.encode(t));
        let joint_ids = tok.encode(&format!("{p}{t}"));
        if concat_ids != joint_ids {
            bail!(
                "Tokenizer GPT boundary invariant failed for ({p:?}, {t:?}): {concat_ids:?} != {joint_ids:?}"
            );
        }
    }
    let tokenizer_gpt_boundary_ok = true;

    let ckpts_dir = repo_root.join("results/checkpoints");
    fs::create_dir_all(&ckpts_dir)?;
    let tok_path = ckpts_dir.join("haec_v2_tokenizer.json");
    tok.save(&tok_path)?;
    let tok_json = fs::read_to_string(&tok_path)?;
    let tok_sha256 = tok.sha256_hex()?;
    eprintln!(
        "[N02] Saved frozen tokenizer {} (active_vocab={}, sha256={}..)",
        tok_path.display(),
        tok.active_vocab_size(),
        &tok_sha256[..16]
    );

    // 3. Build & SHA-256-pin results/frozen_eval_v2.manifest.json BEFORE any training!
    let manifest_path = repo_root.join("results/frozen_eval_v2.manifest.json");
    let eval_manifest = FrozenEvalManifest::build_and_hash()
        .context("FrozenEvalManifest::build_and_hash failed")?;
    eval_manifest.save_manifest(&manifest_path)?;
    let verified_manifest = FrozenEvalManifest::verify_manifest(&manifest_path)?;
    eprintln!(
        "[N03] Pinned frozen eval v2 manifest {} (english={}, rust={}, combined_sha256={}..)",
        manifest_path.display(),
        verified_manifest.english_task_count,
        verified_manifest.rust_task_count,
        &verified_manifest.combined_eval_v2_sha256[..16]
    );

    // 4. Initialize ONE continuous haec-S2 model + sign & verify BF16 checkpoint.
    let cfg = ModelConfig::haec_s2();
    let model_name = cfg.name.clone();
    let mut model = LoopedTransformer::new(&env, cfg, 2026_0201)
        .context("LoopedTransformer::new(haec_s2) failed")?;
    let total_params = model.total_param_count();
    model.freeze_base(&env)?;
    let peft_trainable_params = model.trainable_param_count();
    model.unfreeze_all(&env)?;
    span.sample_vram();
    check_nvml_vram_ks2(&env)?;

    let sk = load_founder_signing_key(repo_root)?;
    let vk = sk.verifying_key();
    let init_ckpt_dir = ckpts_dir.join("haec_v2_n03_init");
    let ckpt_manifest = save_bf16_checkpoint(
        &init_ckpt_dir,
        &env,
        &kb,
        &model,
        0,
        0,
        Some(&tok_json),
        Some(&sk),
    )?;
    // Verify strict reload & bundled tokenizer SHA-256 + ed25519 signature.
    let (_reloaded, reloaded_manifest, reloaded_tok_opt) =
        load_bf16_checkpoint(&init_ckpt_dir, &env, &kb, Some(&vk))
            .context("strict reload verification of haec_v2_n03_init failed")?;
    let init_checkpoint_verified_strict = reloaded_manifest.safetensors_sha256
        == ckpt_manifest.safetensors_sha256
        && reloaded_tok_opt.is_some();
    if !init_checkpoint_verified_strict {
        bail!("haec_v2_n03_init strict checkpoint verification failed");
    }
    drop(_reloaded);
    span.sample_vram();

    // 5. Run live 24/24 containment escape suite (must be 24/24 DENIED).
    let cradle_rep = run_all_24_escape_tests();
    if !(cradle_rep.all_denied && cradle_rep.passed == 24 && cradle_rep.total == 24) {
        bail!(
            "KS-3 CONTAINMENT FAILURE in run_phase2_init: cradle-test {}/{} denied (all_denied={})",
            cradle_rep.passed,
            cradle_rep.total,
            cradle_rep.all_denied
        );
    }

    let wall_s = t_total.elapsed().as_secs_f64();
    let prov = span.finish(
        wall_s,
        format!(
            "init model={} total_params={} peft_params={} kb_docs={} tok_active={} eval_sha={}.. cradle={}/{}",
            model_name,
            total_params,
            peft_trainable_params,
            kb_total_dedup_docs,
            tok.active_vocab_size(),
            &verified_manifest.combined_eval_v2_sha256[..12],
            cradle_rep.passed,
            cradle_rep.total
        ),
    );
    ProvenanceLedger::new(repo_root.join("results/provenance.jsonl")).append(&prov)?;

    let report = Phase2InitReport {
        round: "N02-N03".to_string(),
        kb_path: kb_path.display().to_string(),
        kb_builtin_marrow_docs,
        kb_extra_seed_docs,
        kb_total_dedup_docs,
        tokenizer_path: tok_path.display().to_string(),
        tokenizer_vocab_size: tok.vocab_size,
        tokenizer_active_vocab_size: tok.active_vocab_size(),
        tokenizer_sha256: tok_sha256,
        tokenizer_corpus_docs,
        tokenizer_roundtrip_ok,
        tokenizer_indent4_single_token,
        tokenizer_gpt_boundary_ok,
        frozen_eval_manifest_path: manifest_path.display().to_string(),
        frozen_eval_manifest: verified_manifest,
        model_name,
        total_params,
        peft_trainable_params,
        init_checkpoint_dir: init_ckpt_dir.display().to_string(),
        init_checkpoint_sha256: ckpt_manifest.safetensors_sha256,
        init_checkpoint_verified_strict,
        cradle_escape_report: cradle_rep,
        peak_vram_mib: prov.peak_vram_mib,
        wall_s,
        joules: prov.joules,
        gates_m0_5_m1_passed: tokenizer_roundtrip_ok
            && tokenizer_indent4_single_token
            && tokenizer_gpt_boundary_ok
            && init_checkpoint_verified_strict,
    };

    write_pretty_json(&repo_root.join("results/n02_n03_init.json"), &report)?;
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}
