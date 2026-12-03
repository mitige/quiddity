//! Shared pure helpers (zero shortcuts, zero contamination).

use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use cradle::WasmSandbox;
use ed25519_dalek::VerifyingKey;
use marrow_cuda::CudaEnv;
use marrow_curriculum::{DialogueExample, load_seed_jsonl};
use marrow_eval::FrozenEvalManifest;
use marrow_kernels::KernelBank;
use marrow_loop::LoopMode;
use marrow_memory::{
    EpisodicStore, KnowledgeDoc, KnowledgePartition, LocalRagEngine,
    build_builtin_rust_and_marrow_kb,
};
use marrow_nn::{CheckpointManifest, LoopedTransformer, ModelConfig, load_bf16_checkpoint};
use marrow_systemizer::{
    HiddenCaseGenerator, TaskInput, UnconstrainedOracle, UnconstrainedRustTask,
};
use marrow_token::{ByteBpeTokenizer, SPECIAL_TOKENS};
use rand::{Rng, SeedableRng};
use rand_xoshiro::Xoshiro256PlusPlus;
use serde::Serialize;

/// Builds a strictly equal-or-greater-parameter Flat (`K=1`) `ModelConfig` matching `haec_s2`.
///
/// With `d_model = 512, n_heads = 8, n_kv_heads = 4, d_ff = 1552, vocab_size = 8192,
/// n_prelude = 2, n_loop = 7, n_coda = 2` (11 unique layers), `lora_rank = 0`,
/// `max_lora_passes = 1`, `task_lora_rank = 16`, `LoopMode::ChainOnly`, `use_write_gate = false`:
/// total params = `40,811,264` (`40.81M` >= `haec_s2`'s `40.61M`, +0.49% in favor of Flat!).
pub(crate) fn build_equal_param_flat_config(haec_cfg: &ModelConfig) -> ModelConfig {
    let mut flat = haec_cfg.clone();
    flat.name = format!("{}-flat-k1-ablation", haec_cfg.name);
    flat.n_prelude = 2;
    flat.n_loop = 7;
    flat.n_coda = 2;
    // Ensure multiple-of-16 d_ff alignment for BF16 Tensor Cores and strict >= param parity.
    flat.d_ff = if haec_cfg.d_ff == 1536 {
        1552
    } else {
        ((haec_cfg.d_ff + 16 + 15) / 16) * 16
    };
    flat.max_lora_passes = 1;
    flat.lora_rank = 0;
    flat.lora_alpha = 0.0;
    flat.loop_mode = LoopMode::ChainOnly;
    flat.use_write_gate = false;
    flat.k_ref_mup = 1;
    flat
}

pub(crate) fn load_signed_model_and_tokenizer(
    ckpt_dir: &Path,
    fallback_tok_path: &Path,
    env: &CudaEnv,
    kb: &KernelBank,
    vk: &VerifyingKey,
) -> Result<(
    LoopedTransformer,
    CheckpointManifest,
    ByteBpeTokenizer,
    String,
)> {
    let (model, manifest, bundled_tok_opt) = load_bf16_checkpoint(ckpt_dir, env, kb, Some(vk))
        .with_context(|| format!("failed strict signed load of {}", ckpt_dir.display()))?;

    let (tok, tok_json) = if let Some(json) = bundled_tok_opt {
        let mut t: ByteBpeTokenizer =
            serde_json::from_str(&json).context("deserializing bundled tokenizer.json")?;
        t.rebuild_tables();
        (t, json)
    } else {
        let t = ByteBpeTokenizer::load(fallback_tok_path).with_context(|| {
            format!(
                "checkpoint {} lacked bundled tokenizer and fallback {} failed",
                ckpt_dir.display(),
                fallback_tok_path.display()
            )
        })?;
        let json = serde_json::to_string_pretty(&t)?;
        (t, json)
    };

    if tok.vocab_size != model.cfg.vocab_size {
        bail!(
            "tokenizer vocab_size ({}) != model vocab_size ({})",
            tok.vocab_size,
            model.cfg.vocab_size
        );
    }

    Ok((model, manifest, tok, tok_json))
}

pub(crate) fn load_local_rag(repo_root: &Path) -> Result<(LocalRagEngine, Vec<KnowledgeDoc>)> {
    let kb_path = repo_root.join("data/local_rust_kb.jsonl");
    let part = if kb_path.exists() {
        KnowledgePartition::from_jsonl("local_rust_kb", &kb_path)?
    } else {
        let builtin: Vec<KnowledgeDoc> =
            build_builtin_rust_and_marrow_kb(&repo_root.join("marrow"))?
                .into_iter()
                .filter(|d| !is_eval_contaminated_doc(d))
                .collect();
        let extra_path = repo_root.join("data/primord_seed/local_rust_kb_extra.jsonl");
        let extra = if extra_path.exists() {
            load_knowledge_jsonl(&extra_path)?
        } else {
            Vec::new()
        };
        KnowledgePartition::from_docs("local_rust_kb", merge_and_dedup_kb_docs(builtin, extra))
    };
    let docs = part.docs().to_vec();
    let rag = LocalRagEngine::new(EpisodicStore::new()).with_partition(part);
    Ok((rag, docs))
}

pub(crate) fn load_knowledge_jsonl(path: &Path) -> Result<Vec<KnowledgeDoc>> {
    let file =
        File::open(path).with_context(|| format!("failed to open KB JSONL {}", path.display()))?;
    let reader = BufReader::new(file);
    let mut docs = Vec::new();
    for (idx, line_res) in reader.lines().enumerate() {
        let line = line_res?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let doc: KnowledgeDoc = serde_json::from_str(trimmed)
            .with_context(|| format!("malformed KnowledgeDoc at {}:{}", path.display(), idx + 1))?;
        if !is_eval_contaminated_doc(&doc) {
            docs.push(doc);
        }
    }
    Ok(docs)
}

pub(crate) fn is_eval_contaminated_doc(doc: &KnowledgeDoc) -> bool {
    doc.id.contains("marrow-eval")
        || doc
            .provenance
            .as_deref()
            .is_some_and(|p| p.contains("marrow-eval"))
}

pub(crate) fn merge_and_dedup_kb_docs(
    primary: Vec<KnowledgeDoc>,
    extra: Vec<KnowledgeDoc>,
) -> Vec<KnowledgeDoc> {
    let mut out: Vec<KnowledgeDoc> = Vec::with_capacity(primary.len() + extra.len());
    let mut seen: HashMap<String, usize> = HashMap::new();
    for doc in primary {
        if let Some(&idx) = seen.get(&doc.id) {
            out[idx] = doc;
        } else {
            seen.insert(doc.id.clone(), out.len());
            out.push(doc);
        }
    }
    for doc in extra {
        if let Some(&idx) = seen.get(&doc.id) {
            // Curated seed KB doc enriches or overrides duplicate ID cleanly.
            out[idx] = doc;
        } else {
            seen.insert(doc.id.clone(), out.len());
            out.push(doc);
        }
    }
    out
}

/// Loads dialogue seed files from `data/primord_seed/` strictly skipping `local_rust_kb_extra.jsonl`
/// (which uses `KnowledgeDoc` schema, not `DialogueExample` schema).
pub(crate) fn load_dialogue_seeds(
    repo_root: &Path,
) -> Result<(
    Vec<DialogueExample>,
    Vec<DialogueExample>,
    Vec<DialogueExample>,
)> {
    let seed_dir = repo_root.join("data/primord_seed");
    if !seed_dir.exists() {
        return Ok((Vec::new(), Vec::new(), Vec::new()));
    }
    let mut en = Vec::new();
    let mut rs = Vec::new();
    let mut other = Vec::new();

    let mut entries: Vec<PathBuf> = fs::read_dir(&seed_dir)?
        .filter_map(|e| e.ok().map(|x| x.path()))
        .filter(|p| p.is_file() && p.extension().and_then(|s| s.to_str()) == Some("jsonl"))
        .collect();
    entries.sort();

    for path in entries {
        let fname = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or_default()
            .to_ascii_lowercase();
        if fname.contains("kb") || fname.contains("knowledge") {
            continue;
        }
        let rows = load_seed_jsonl(&path)?;
        if fname.starts_with("english") {
            en.extend(rows);
        } else if fname.starts_with("rust") {
            rs.extend(rows);
        } else {
            other.extend(rows);
        }
    }
    Ok((en, rs, other))
}

/// Recursively collects Rust source texts from `marrow/crates/*/src/` while STRICTLY excluding
/// `marrow-eval` (zero contamination guarantee!).
pub(crate) fn collect_non_eval_marrow_rust_sources(marrow_root: &Path) -> Result<Vec<String>> {
    let crates_dir = marrow_root.join("crates");
    if !crates_dir.is_dir() {
        return Ok(Vec::new());
    }
    let mut crate_dirs: Vec<PathBuf> = fs::read_dir(&crates_dir)?
        .filter_map(|e| e.ok().map(|x| x.path()))
        .filter(|p| p.is_dir())
        .collect();
    crate_dirs.sort();

    let mut texts = Vec::new();
    for cdir in crate_dirs {
        let cname = cdir.file_name().and_then(|s| s.to_str()).unwrap_or("");
        if cname == "marrow-eval" {
            continue;
        }
        let src_dir = cdir.join("src");
        if src_dir.is_dir() {
            collect_rs_files_recursive(&src_dir, &mut texts)?;
        }
    }
    Ok(texts)
}

pub(crate) fn collect_rs_files_recursive(dir: &Path, out: &mut Vec<String>) -> Result<()> {
    let mut entries: Vec<PathBuf> = fs::read_dir(dir)?
        .filter_map(|e| e.ok().map(|x| x.path()))
        .collect();
    entries.sort();
    for p in entries {
        if p.components()
            .any(|c| c.as_os_str().to_string_lossy() == "marrow-eval")
        {
            continue;
        }
        if p.is_dir() {
            collect_rs_files_recursive(&p, out)?;
        } else if p.extension().and_then(|s| s.to_str()) == Some("rs")
            && let Ok(content) = fs::read_to_string(&p)
        {
            out.push(content);
        }
    }
    Ok(())
}

/// Strips special control token tags (`<think>`, `<code>`, `<eot>`, etc.) before BPE merge
/// training so learned BPE merges never waste vocabulary slots on IDs `0..32`.
pub(crate) fn strip_special_control_tags(text: &str) -> String {
    let mut s = text.to_string();
    for &(_id, tag) in SPECIAL_TOKENS {
        if s.contains(tag) {
            s = s.replace(tag, " ");
        }
    }
    s.trim().to_string()
}

pub(crate) fn strip_tag_block(text: &str, open: &str, close: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut cur = 0usize;
    while let Some(rel) = text[cur..].find(open) {
        let start = cur + rel;
        out.push_str(&text[cur..start]);
        let after = start + open.len();
        if let Some(rel_end) = text[after..].find(close) {
            cur = after + rel_end + close.len();
        } else {
            return out;
        }
    }
    out.push_str(&text[cur..]);
    out
}

pub(crate) fn format_unconstrained_rust_prompt(task: &UnconstrainedRustTask) -> String {
    let mut out = format!(
        "{}\n\nRequired signature:\n`{}`",
        task.description, task.signature_hint
    );
    if !task.visible_cases.is_empty() {
        out.push_str("\n\nVisible examples:");
        for case in &task.visible_cases {
            let ex_line = match (&task.oracle, case) {
                (UnconstrainedOracle::Scalar4(f), TaskInput::Scalar4(a, b, c, d)) => {
                    format!("solve({a}, {b}, {c}, {d}) == {}", f(*a, *b, *c, *d))
                }
                (UnconstrainedOracle::SliceI32(f), TaskInput::SliceI32(xs)) => {
                    format!("solve_slice(&{xs:?}) == {}", f(xs))
                }
                (UnconstrainedOracle::Bytes(f), TaskInput::Bytes(bs)) => {
                    format!("solve_bytes(&{bs:?}) == {:?}", f(bs))
                }
                (UnconstrainedOracle::Utf8(f), TaskInput::Utf8(s)) => {
                    format!("solve_str({s:?}) == {:?}", f(s))
                }
                _ => continue,
            };
            out.push_str("\n- ");
            out.push_str(&ex_line);
        }
    }
    out.push_str(
        "\n\nReturn clean, warning-free, safe pure Rust implementing the exact signature inside <code>...</code> (no unsafe, no hardcoded lookup tables).",
    );
    out
}

pub(crate) fn materialize_unconstrained_hidden(
    generator: &HiddenCaseGenerator,
    falsifier_seed: u64,
) -> Vec<TaskInput> {
    match generator {
        HiddenCaseGenerator::Fixed(v) => v.clone(),
        HiddenCaseGenerator::Randomized { n_hidden, gen_fn } => {
            let mut rng = Xoshiro256PlusPlus::seed_from_u64(falsifier_seed ^ 0x517C_C1B7_2722_0A95);
            (0..*n_hidden).map(|_| gen_fn(&mut rng)).collect()
        }
    }
}

pub(crate) fn eval_unconstrained_single_case(
    sandbox: &WasmSandbox,
    compiled_mod: &cradle::CompiledWasmModule,
    oracle: &UnconstrainedOracle,
    input: &TaskInput,
) -> bool {
    match (oracle, input) {
        (UnconstrainedOracle::Scalar4(f), TaskInput::Scalar4(a, b, c, d)) => sandbox
            .run_i32_4_compiled(compiled_mod, *a, *b, *c, *d)
            .is_ok_and(|o| o.value == f(*a, *b, *c, *d)),
        (UnconstrainedOracle::SliceI32(f), TaskInput::SliceI32(xs)) => sandbox
            .run_i32_slice_compiled(compiled_mod, xs)
            .is_ok_and(|o| o.value == f(xs)),
        (UnconstrainedOracle::Bytes(f), TaskInput::Bytes(bs)) => sandbox
            .run_bytes_compiled(compiled_mod, bs)
            .is_ok_and(|o| o.value == f(bs)),
        (UnconstrainedOracle::Utf8(f), TaskInput::Utf8(s)) => sandbox
            .run_bytes_compiled(compiled_mod, s.as_bytes())
            .ok()
            .and_then(|o| String::from_utf8(o.value).ok())
            .is_some_and(|got| got == f(s)),
        _ => false,
    }
}

pub(crate) fn verify_frozen_manifest_if_present(repo_root: &Path) -> Result<()> {
    let path = repo_root.join("results/frozen_eval_v2.manifest.json");
    if path.exists() {
        let _ = FrozenEvalManifest::verify_manifest(&path)
            .context("KS-7 frozen_eval_v2.manifest.json integrity check failed")?;
    }
    Ok(())
}

pub(crate) fn check_nvml_vram_ks2(env: &CudaEnv) -> Result<f64> {
    if let Some(ref nvml) = env.nvml {
        let snap = nvml.check_vram_cap()?;
        Ok(snap.used_vram_mib)
    } else {
        Ok(0.0)
    }
}

pub(crate) fn shuffle_indices(indices: &mut [usize], rng: &mut Xoshiro256PlusPlus) {
    for i in (1..indices.len()).rev() {
        let j = rng.gen_range(0..=i);
        indices.swap(i, j);
    }
}

pub(crate) fn wilson_95_ci(k: usize, n: usize) -> (f64, f64) {
    if n == 0 {
        return (0.0, 1.0);
    }
    let z = 1.959963984540054f64;
    let nf = n as f64;
    let phat = (k as f64 / nf).clamp(0.0, 1.0);
    let z2 = z * z;
    let denom = 1.0 + z2 / nf;
    let center = (phat + z2 / (2.0 * nf)) / denom;
    let margin = (z / denom) * ((phat * (1.0 - phat) / nf) + z2 / (4.0 * nf * nf)).sqrt();
    (
        (center - margin).clamp(0.0, 1.0),
        (center + margin).clamp(0.0, 1.0),
    )
}

pub(crate) fn has_word_repetition_loop(words: &[&str]) -> bool {
    if words.len() < 12 {
        return false;
    }
    let mut run = 1usize;
    for w in words.windows(2) {
        if w[0] == w[1] {
            run += 1;
            if run >= 5 {
                return true;
            }
        } else {
            run = 1;
        }
    }
    if words.len() >= 18 {
        let uniq: HashSet<&str> = words.iter().copied().collect();
        if (uniq.len() as f32 / words.len() as f32) < 0.28 {
            return true;
        }
    }
    false
}

pub(crate) fn extract_content_words(text: &str) -> HashSet<String> {
    const STOP: &[&str] = &[
        "the", "and", "for", "that", "this", "with", "from", "have", "were", "been", "being",
        "into", "than", "then", "they", "them", "their", "what", "when", "where", "which", "while",
        "would", "could", "should", "about", "there", "these", "those", "because", "also", "only",
        "very", "more", "most", "some", "such", "does", "will", "just", "over", "under", "between",
        "after", "before", "cannot", "never", "always",
    ];
    let mut set = HashSet::new();
    for raw in text.split(|c: char| !c.is_ascii_alphanumeric()) {
        let w = raw.to_ascii_lowercase();
        if w.len() >= 4 && !STOP.contains(&w.as_str()) {
            set.insert(w);
        }
    }
    set
}

pub(crate) fn write_pretty_json<T: Serialize>(path: &Path, value: &T) -> Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    let file = File::create(path)
        .with_context(|| format!("failed to create JSON report {}", path.display()))?;
    let mut w = BufWriter::new(file);
    serde_json::to_writer_pretty(&mut w, value)?;
    writeln!(w)?;
    w.flush()?;
    Ok(())
}
