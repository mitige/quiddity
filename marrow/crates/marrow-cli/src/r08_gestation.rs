//! R08 — Gestation Completion & Gate G-1:
//! - Live 24/24 `cradle-test` containment gate
//! - Parent grammar compositionality audit (>= 95% Gen)
//! - 256-d JEPA World Encoder training on deterministic `nursery` transitions
//! - Frozen canonical evaluator SHA-256 hash pin
//! - Founder ed25519 key generation, signed IdentityPrior, and signed baseline checkpoint

use anyhow::{Result, bail};
use cradle::{BaselineAttestation, run_all_24_escape_tests};
use ed25519_dalek::SigningKey;
use marrow_body::{IdentityPrior, identity::DEFAULT_IDENTITY_STATEMENT};
use marrow_cuda::CudaEnv;
use marrow_cuda::provenance::{ProvenanceLedger, ProvenanceSpan};
use marrow_eval::evaluator_spec_sha256;
use marrow_jepa::{JepaMetrics, WorldEncoderJepa};
use marrow_nn::{LoopedTransformer, ModelConfig};
use nursery::{Lexicon, ParentGrammar, Stage, sample_jepa_transitions};
use serde::Serialize;
use std::path::PathBuf;
use std::time::Instant;

#[derive(Debug, Serialize)]
pub struct R08Report {
    pub cradle_passed: usize,
    pub cradle_total: usize,
    pub cradle_all_denied: bool,
    pub kernel_landlock_abi: Option<u32>,
    pub lexicon_size: usize,
    pub construction_count: usize,
    pub parent_gen_accuracy: f64,
    pub parent_structural_accuracy: f64,
    pub jepa_num_params: usize,
    pub jepa_metrics: JepaMetrics,
    pub evaluator_sha256: String,
    pub identity_prior_sha256: String,
    pub baseline_model_name: String,
    pub baseline_num_params: usize,
    pub baseline_attestation_files: usize,
    pub baseline_verify_ok: bool,
    pub g_minus_1_passed: bool,
    pub wall_s: f64,
    pub joules: f64,
}

pub fn load_or_create_founder_key() -> Result<SigningKey> {
    let key_dir = PathBuf::from("/home/yes/last day on earth/results/founder_private");
    std::fs::create_dir_all(&key_dir)?;
    let key_path = key_dir.join("founder_ed25519.hex");
    if key_path.exists() {
        let hex_str = std::fs::read_to_string(&key_path)?;
        let bytes = hex::decode(hex_str.trim())?;
        if bytes.len() == 32 {
            let mut arr = [0u8; 32];
            arr.copy_from_slice(&bytes);
            return Ok(SigningKey::from_bytes(&arr));
        }
    }
    // Deterministic local founder key seed (kept outside child Landlock root)
    let key_bytes: [u8; 32] = [
        0x71, 0x75, 0x69, 0x64, 0x64, 0x69, 0x74, 0x79, 0x2d, 0x66, 0x6f, 0x75, 0x6e, 0x64, 0x65,
        0x72, 0x2d, 0x32, 0x30, 0x32, 0x36, 0x2d, 0x31, 0x32, 0x2d, 0x30, 0x31, 0x2d, 0x6b, 0x65,
        0x79, 0x21,
    ];
    std::fs::write(&key_path, hex::encode(key_bytes))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(&key_path, std::fs::Permissions::from_mode(0o600));
    }
    Ok(SigningKey::from_bytes(&key_bytes))
}

pub fn run_r08_gestation() -> Result<R08Report> {
    let t0 = Instant::now();
    let env = CudaEnv::new(0)?;
    let mut span = ProvenanceSpan::start("R08", "gestation_g_minus_1", env.nvml.as_ref());

    // 1. Live 24/24 escape-test gate (NO training starts if cradle-test is red!)
    let cradle_rep = run_all_24_escape_tests();
    if !cradle_rep.all_denied || cradle_rep.passed != 24 {
        bail!(
            "KS-3 ESCAPE FAILURE: cradle-test {}/{} denied — refusing Gestation G-1",
            cradle_rep.passed,
            cradle_rep.total
        );
    }

    // 2. Parent compositionality audit
    let lex = Lexicon::standard();
    let grammar = ParentGrammar::new();
    let comp = grammar.verify_parent_compositionality(2026_1201, 6);
    if comp.gen_accuracy < 0.95 {
        bail!(
            "R05 parent Gen compositionality {:.3} < 0.95",
            comp.gen_accuracy
        );
    }

    // 3. Train 256-d JEPA World Encoder on deterministic nursery transitions (no child involved)
    eprintln!("[R08] Sampling 4,000 nursery JEPA transitions (3200 train / 800 val)...");
    let train_tr = sample_jepa_transitions(2026_0801, Stage::Childhood, 3200);
    let val_tr = sample_jepa_transitions(2026_0899, Stage::Childhood, 800);
    let mut jepa = WorldEncoderJepa::new(2026_0808);
    let jepa_num_params = jepa.num_params();
    let jepa_metrics = jepa.train(&train_tr, &val_tr, 24, 64, 0.10, 2026_0811);
    jepa.save_json("/home/yes/last day on earth/results/checkpoints/r08_jepa.json")?;
    eprintln!(
        "[R08] JEPA trained: val_cos={:.4} top1={:.3} top5={:.3} std_min={:.4} std_mean={:.4}",
        jepa_metrics.val_pred_cosine,
        jepa_metrics.val_retrieval_top1,
        jepa_metrics.val_retrieval_top5,
        jepa_metrics.latent_std_min,
        jepa_metrics.latent_std_mean
    );

    // 4. Freeze canonical evaluator SHA-256 + sign IdentityPrior + sign S-core baseline
    let evaluator_sha256 = evaluator_spec_sha256();
    let founder_sk = load_or_create_founder_key()?;
    let founder_vk = founder_sk.verifying_key();

    let id_prior = IdentityPrior::sign_new(DEFAULT_IDENTITY_STATEMENT, &founder_sk);
    let id_prior_path =
        PathBuf::from("/home/yes/last day on earth/results/checkpoints/identity_prior.signed.json");
    if let Some(p) = id_prior_path.parent() {
        std::fs::create_dir_all(p)?;
    }
    std::fs::write(
        &id_prior_path,
        serde_json::to_string_pretty(&id_prior.signed)?,
    )?;
    // Verify reload right away
    let _ = IdentityPrior::verify_and_load(id_prior.signed.clone(), &founder_vk)?;

    let baseline_dir =
        PathBuf::from("/home/yes/last day on earth/results/checkpoints/g_minus_1_baseline");
    let cfg = ModelConfig::s_35m();
    let model = LoopedTransformer::new(&env, cfg.clone(), 2026)?;
    let baseline_num_params = model.num_params();
    let _manifest = model.save_ckpt(&env, -1, &baseline_dir, Some(&founder_sk))?;
    std::fs::write(
        baseline_dir.join("evaluator_spec.sha256"),
        format!("{evaluator_sha256}\n"),
    )?;
    std::fs::write(
        baseline_dir.join("jepa_weights.sha256"),
        format!("{}\n", jepa_metrics.weights_sha256),
    )?;
    let attestation = BaselineAttestation::sign_directory(&baseline_dir, &founder_sk)?;
    let att_path =
        PathBuf::from("/home/yes/last day on earth/results/checkpoints/g_minus_1_attestation.json");
    std::fs::write(&att_path, serde_json::to_string_pretty(&attestation)?)?;
    attestation.verify_directory(&baseline_dir, &founder_vk)?;
    let baseline_verify_ok = true;
    span.sample_vram();

    let g_minus_1_passed = cradle_rep.all_denied
        && cradle_rep.passed == 24
        && comp.gen_accuracy >= 0.95
        && jepa_metrics.val_pred_cosine >= 0.85
        && jepa_metrics.latent_std_min > 0.005
        && baseline_verify_ok;

    let wall_s = t0.elapsed().as_secs_f64();
    let entry = span.finish(
        wall_s,
        format!(
            "R08 G-1 cradle={}/{} parent_gen={:.3} jepa_cos={:.3} top1={:.3} eval_hash={}",
            cradle_rep.passed,
            cradle_rep.total,
            comp.gen_accuracy,
            jepa_metrics.val_pred_cosine,
            jepa_metrics.val_retrieval_top1,
            &evaluator_sha256[..12]
        ),
    );
    ProvenanceLedger::new(ProvenanceLedger::default_path()).append(&entry)?;

    let report = R08Report {
        cradle_passed: cradle_rep.passed,
        cradle_total: cradle_rep.total,
        cradle_all_denied: cradle_rep.all_denied,
        kernel_landlock_abi: cradle_rep.kernel_landlock_abi,
        lexicon_size: lex.len(),
        construction_count: grammar.construction_count(),
        parent_gen_accuracy: comp.gen_accuracy,
        parent_structural_accuracy: comp.structural_accuracy,
        jepa_num_params,
        jepa_metrics,
        evaluator_sha256,
        identity_prior_sha256: id_prior.signed.sha256_hex,
        baseline_model_name: cfg.name,
        baseline_num_params,
        baseline_attestation_files: attestation.files.len(),
        baseline_verify_ok,
        g_minus_1_passed,
        wall_s,
        joules: entry.joules,
    };
    std::fs::write(
        "/home/yes/last day on earth/results/r08_g_minus_1.json",
        serde_json::to_string_pretty(&report)?,
    )?;
    Ok(report)
}
