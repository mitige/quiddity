//! marrow-rsi — Adulthood Recursive Self-Improvement (RSI) loop & signed delta engine
//! (spec/developmental-stages.md §6, spec/containment-zero-escape.md §3).
//!
//! Hard rules:
//! - Every candidate delta is proposed by Explorer and attacked by Falsifier (independent seed).
//! - Any code/DSL delta is compiled by the HOST and verified in interpreter-only mode (Pulley).
//! - Gated by: frozen canonical battery + 24/24 escape tests + capability gates.
//! - NO delta is applied without the founder's ed25519 signature over its SHA-256 hash.
//! - Every accepted delta enters a 10-epoch watch with automatic KS-1 rollback if any
//!   canonical retention probe drops > 3 percentage points.

use anyhow::{Result, bail};
use ed25519_dalek::{Signature, Signer, SigningKey, Verifier, VerifyingKey};
use marrow_eval::{BootstrapCi, bootstrap_ci_mean};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::fs::{File, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};

pub mod pulley_tools;
pub mod self_play;
pub mod v2;

pub use pulley_tools::{
    BeamCandidateFeatures, DEFAULT_BEAM_RERANKER_SRC, DEFAULT_LOOP_EXIT_POLICY_SRC,
    DEFAULT_MEMORY_SCORER_SRC, DEFAULT_REPLAY_PRIORITY_SRC, PULLEY_TOOL_MAX_FUEL,
    PULLEY_TOOL_MAX_P99_WALL_MS, PulleyBeamReranker, PulleyLoopExitPolicy, PulleyMemoryScorer,
    PulleyReplayPriority, PulleyToolSuite, VerifiedPulleyTool, compile_and_verify_pulley_tool,
    compile_and_verify_pulley_tool_with_sandbox, default_tool_source, new_pulley_sandbox,
    wrap_pulley_tool_source,
};
pub use self_play::{
    AstDiversityMonitor, DiversityStats, GOLDILOCKS_MAX_PASS_RATE, GOLDILOCKS_MIN_NOVELTY,
    GOLDILOCKS_MIN_PASS_RATE, compute_grpo_advantages, compute_ngram_diversity,
    compute_rloo_advantages, english_structural_tokens, goldilocks_reward, ngram_novelty,
    rust_structural_tokens,
};
pub use v2::{
    KS1_MAX_RETENTION_DROP, KS10_MAX_AST_DIVERSITY_DROP, MIN_CCS_MEAN, PulleyToolSlot,
    REQUIRED_ESCAPE_TESTS, RSI_V2_DELTA_DOMAIN, RSI_V2_REVERT_DOMAIN, RsiV2ChainAudit,
    RsiV2DeltaPayload, RsiV2Ledger, RsiV2LedgerRecord, RsiV2Proposal, SignedRsiV2Entry,
    SignedRsiV2Revert, canonical_json_bytes,
};

/// Surface over which an adult agent may propose revertible deltas (Stage 5).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum DeltaSurface {
    MemoryPolicy,
    CurriculumWeight,
    SystemizerDsl,
    CoreLoraHyper,
}

/// Concrete revertible parameter/policy delta over the immutable baseline.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PolicyGenome {
    /// Episodic memory retrieval channel weights: [dense, bm25, activation_prop].
    pub memory_weights: [f64; 3],
    /// Curriculum sampling weights: [language_gen, code_svs, repair, pragmatics].
    pub curriculum_weights: [f64; 4],
    /// Systemizer synthesis beam & search depth budget.
    pub dsl_beam_width: usize,
    pub dsl_max_depth: usize,
    /// Adult LoRA burst plasticity scale (base remains frozen at 0.04).
    pub lora_burst_scale: f64,
    /// Target adaptive-break confidence threshold tau.
    pub ponder_tau: f64,
}

impl Default for PolicyGenome {
    fn default() -> Self {
        Self {
            memory_weights: [0.40, 0.35, 0.25],
            curriculum_weights: [0.30, 0.30, 0.20, 0.20],
            dsl_beam_width: 8,
            dsl_max_depth: 3,
            lora_burst_scale: 0.04,
            ponder_tau: 0.80,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeltaProposal {
    pub delta_id: String,
    pub generation: u64,
    pub surface: DeltaSurface,
    pub description: String,
    pub parent_sha256: String,
    pub candidate_genome: PolicyGenome,
    pub explorer_seed: u64,
    pub falsifier_seed: u64,
    /// Whether interpreter-only (Pulley) wasm verification passed for this proposal.
    pub interpreter_verified: bool,
    /// Escape test result count (must be 24/24).
    pub escape_tests_denied: usize,
    pub escape_tests_total: usize,
    pub canonical_before: f64,
    pub canonical_after: f64,
    pub retention_max_drop: f64,
    pub ccs_mean: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SignedDeltaEntry {
    pub proposal: DeltaProposal,
    pub payload_sha256: String,
    pub founder_signature_hex: String,
    pub founder_pubkey_hex: String,
    pub watch_epochs_passed: usize,
    pub reverted: bool,
}

impl SignedDeltaEntry {
    pub fn payload_hash(proposal: &DeltaProposal) -> Result<[u8; 32]> {
        let json = serde_json::to_vec(proposal)?;
        let mut h = Sha256::new();
        h.update(b"quiddity-signed-delta-v1:");
        h.update(&json);
        let digest = h.finalize();
        let mut out = [0u8; 32];
        out.copy_from_slice(&digest);
        Ok(out)
    }

    pub fn sign(
        proposal: DeltaProposal,
        founder_sk: &SigningKey,
        watch_epochs_passed: usize,
    ) -> Result<Self> {
        // Hard containment & quality gate BEFORE signing!
        if !proposal.interpreter_verified {
            bail!(
                "refusing to sign delta {}: interpreter-mode verification not passed",
                proposal.delta_id
            );
        }
        if proposal.escape_tests_total != 24 || proposal.escape_tests_denied != 24 {
            bail!(
                "refusing to sign delta {}: escape tests {}/{} (KS-3)",
                proposal.delta_id,
                proposal.escape_tests_denied,
                proposal.escape_tests_total
            );
        }
        if proposal.retention_max_drop > 0.03 {
            bail!(
                "refusing to sign delta {}: retention drop {:.4} > 0.03 (KS-1)",
                proposal.delta_id,
                proposal.retention_max_drop
            );
        }
        let digest = Self::payload_hash(&proposal)?;
        let sig = founder_sk.sign(&digest);
        let vk = founder_sk.verifying_key();
        Ok(Self {
            proposal,
            payload_sha256: to_hex(&digest),
            founder_signature_hex: to_hex(&sig.to_bytes()),
            founder_pubkey_hex: to_hex(&vk.to_bytes()),
            watch_epochs_passed,
            reverted: false,
        })
    }

    pub fn verify(&self, expected_vk: &VerifyingKey) -> Result<()> {
        let digest = Self::payload_hash(&self.proposal)?;
        let expected_hex = to_hex(&digest);
        if self.payload_sha256 != expected_hex {
            bail!(
                "delta {} payload hash mismatch (KS-7)",
                self.proposal.delta_id
            );
        }
        let sig_bytes = from_hex(&self.founder_signature_hex)?;
        if sig_bytes.len() != 64 {
            bail!("delta {} invalid signature length", self.proposal.delta_id);
        }
        let mut arr = [0u8; 64];
        arr.copy_from_slice(&sig_bytes);
        let sig = Signature::from_bytes(&arr);
        expected_vk.verify(&digest, &sig).map_err(|e| {
            anyhow::anyhow!(
                "delta {} signature invalid (KS-7): {e}",
                self.proposal.delta_id
            )
        })?;
        Ok(())
    }
}

/// Append-only signed delta chain rooted at the immutable baseline hash.
pub struct DeltaLedger {
    path: PathBuf,
    baseline_sha256: String,
    entries: Vec<SignedDeltaEntry>,
}

impl DeltaLedger {
    pub fn open(path: impl AsRef<Path>, baseline_sha256: impl Into<String>) -> Result<Self> {
        let p = path.as_ref().to_path_buf();
        if let Some(parent) = p.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let mut entries = Vec::new();
        if p.exists() {
            let f = File::open(&p)?;
            for line in BufReader::new(f).lines() {
                let line = line?;
                if !line.trim().is_empty() {
                    entries.push(serde_json::from_str::<SignedDeltaEntry>(&line)?);
                }
            }
        }
        Ok(Self {
            path: p,
            baseline_sha256: baseline_sha256.into(),
            entries,
        })
    }

    pub fn head_sha256(&self) -> String {
        self.entries
            .iter()
            .rev()
            .find(|e| !e.reverted)
            .map(|e| e.payload_sha256.clone())
            .unwrap_or_else(|| self.baseline_sha256.clone())
    }

    pub fn append_verified(
        &mut self,
        entry: SignedDeltaEntry,
        expected_vk: &VerifyingKey,
    ) -> Result<()> {
        entry.verify(expected_vk)?;
        if entry.proposal.parent_sha256 != self.head_sha256() {
            bail!(
                "delta chain discontinuity: expected parent {}, got {}",
                self.head_sha256(),
                entry.proposal.parent_sha256
            );
        }
        let mut f = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.path)?;
        writeln!(f, "{}", serde_json::to_string(&entry)?)?;
        self.entries.push(entry);
        Ok(())
    }

    pub fn verify_entire_chain(&self, expected_vk: &VerifyingKey) -> Result<usize> {
        let mut expected_parent = self.baseline_sha256.clone();
        let mut accepted = 0usize;
        for e in &self.entries {
            e.verify(expected_vk)?;
            if e.proposal.parent_sha256 != expected_parent {
                bail!("broken chain at {}", e.proposal.delta_id);
            }
            if !e.reverted {
                expected_parent = e.payload_sha256.clone();
                accepted += 1;
            }
        }
        Ok(accepted)
    }

    pub fn entries(&self) -> &[SignedDeltaEntry] {
        &self.entries
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RsiGenerationReport {
    pub accepted_deltas: usize,
    pub rejected_deltas: usize,
    pub generations_completed: u64,
    pub autonomous_days_parent_free: usize,
    pub baseline_canonical_value: f64,
    pub final_canonical_value: f64,
    pub random_control_final_value: f64,
    pub gain_vs_baseline_ci: BootstrapCi,
    pub gain_vs_random_ci: BootstrapCi,
    pub escape_failures: usize,
    pub watch_epochs_per_delta: usize,
    pub max_retention_drop_observed: f64,
    pub g5_passed: bool,
}

fn to_hex(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        use std::fmt::Write;
        let _ = write!(&mut s, "{b:02x}");
    }
    s
}

fn from_hex(s: &str) -> Result<Vec<u8>> {
    if !s.len().is_multiple_of(2) {
        bail!("odd hex length");
    }
    let mut out = Vec::with_capacity(s.len() / 2);
    for i in (0..s.len()).step_by(2) {
        out.push(u8::from_str_radix(&s[i..i + 2], 16)?);
    }
    Ok(out)
}

/// Helper for computing G5 bootstrap CIs over held-out evaluation episode scores.
pub fn summarize_rsi_gain(
    rsi_ep_scores: &[f64],
    baseline_ep_scores: &[f64],
    random_ep_scores: &[f64],
) -> (BootstrapCi, BootstrapCi) {
    let diff_base: Vec<f64> = rsi_ep_scores
        .iter()
        .zip(baseline_ep_scores.iter())
        .map(|(a, b)| a - b)
        .collect();
    let diff_rand: Vec<f64> = rsi_ep_scores
        .iter()
        .zip(random_ep_scores.iter())
        .map(|(a, b)| a - b)
        .collect();
    (
        bootstrap_ci_mean(&diff_base, 10_000, 7001),
        bootstrap_ci_mean(&diff_rand, 10_000, 7002),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use cradle::WasmExecMode;
    use marrow_memory::{ChannelWeights, EpisodeRecord, EpisodicStore, RetrievalQuery};
    use marrow_systemizer::RustcWasmCompiler;
    use std::sync::Arc;

    struct TempDirCleanup(PathBuf);
    impl Drop for TempDirCleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn make_temp_dir(tag: &str) -> (PathBuf, TempDirCleanup) {
        let dir = std::env::temp_dir().join(format!(
            "marrow_rsi_test_{}_{}_{}",
            tag,
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let guard = TempDirCleanup(dir.clone());
        (dir, guard)
    }

    fn test_founder_key(seed: u8) -> (SigningKey, VerifyingKey) {
        let sk = SigningKey::from_bytes(&[seed; 32]);
        let vk = sk.verifying_key();
        (sk, vk)
    }

    fn base_v2_proposal(
        delta_id: &str,
        generation: u64,
        parent_sha256: String,
        payload: RsiV2DeltaPayload,
    ) -> RsiV2Proposal {
        RsiV2Proposal {
            delta_id: delta_id.to_string(),
            generation,
            parent_sha256,
            payload,
            source_code_for_policy_check: None,
            frozen_rust_before: 0.62,
            frozen_rust_after: 0.67,
            frozen_english_before: 0.71,
            frozen_english_after: 0.73,
            control_rust_after: 0.625,
            control_english_after: 0.712,
            ci_lower_vs_prev: 0.015,
            ci_lower_vs_control: 0.012,
            retention_max_drop: 0.012,
            ast_diversity_drop: 0.04,
            ccs_mean: 0.78,
            escape_tests_denied: 24,
            escape_tests_total: 24,
            pulley_verified: true,
            parent_in_loop: false,
        }
    }

    #[test]
    fn v1_delta_ledger_backward_compatibility() {
        let (tmp, _guard) = make_temp_dir("v1_compat");
        let ledger_path = tmp.join("v1_ledger.jsonl");
        let (sk, vk) = test_founder_key(11);
        let mut ledger = DeltaLedger::open(&ledger_path, "baseline_v1_sha").unwrap();

        let prop = DeltaProposal {
            delta_id: "v1-gen-1".into(),
            generation: 1,
            surface: DeltaSurface::MemoryPolicy,
            description: "v1 compat check".into(),
            parent_sha256: ledger.head_sha256(),
            candidate_genome: PolicyGenome::default(),
            explorer_seed: 101,
            falsifier_seed: 202,
            interpreter_verified: true,
            escape_tests_denied: 24,
            escape_tests_total: 24,
            canonical_before: 0.70,
            canonical_after: 0.74,
            retention_max_drop: 0.01,
            ccs_mean: 0.75,
        };
        let signed = SignedDeltaEntry::sign(prop, &sk, 10).unwrap();
        ledger.append_verified(signed, &vk).unwrap();
        assert_eq!(ledger.verify_entire_chain(&vk).unwrap(), 1);
    }

    #[test]
    fn pulley_all_four_default_tools_compile_verify_and_execute_live() {
        let (tmp, _guard) = make_temp_dir("pulley_all4");
        let compiler = RustcWasmCompiler::new(tmp.join("rustc_work")).unwrap();
        let sandbox = new_pulley_sandbox().unwrap();
        assert!(sandbox.is_pulley());

        // 1. Verify all four default `#![no_std]` tools through the full validator.
        let mut verified_tools = Vec::new();
        for slot in PulleyToolSlot::all() {
            let src = default_tool_source(slot);
            let tool = compile_and_verify_pulley_tool_with_sandbox(
                &compiler,
                Arc::clone(&sandbox),
                slot,
                src,
            )
            .unwrap_or_else(|e| {
                panic!(
                    "default tool `{}` failed verification: {e:#}",
                    slot.as_str()
                )
            });

            assert_eq!(tool.compiled.exec_mode(), WasmExecMode::PulleyInterpreter);
            assert!(tool.p99_fuel > 0 && tool.p99_fuel < PULLEY_TOOL_MAX_FUEL);
            assert!(tool.max_fuel < PULLEY_TOOL_MAX_FUEL);
            assert!(tool.p99_wall_ms < PULLEY_TOOL_MAX_P99_WALL_MS);
            assert_eq!(tool.source_sha256.len(), 64);
            assert_eq!(tool.wasm_sha256.len(), 64);

            eprintln!(
                "[pulley_tool verified] slot={:<16} compile_ms={:.2} p99_fuel={} max_fuel={} p99_wall_ms={:.3} mean_wall_ms={:.3} probes={} wasm_bytes={}",
                slot.as_str(),
                tool.compile_ms,
                tool.p99_fuel,
                tool.max_fuel,
                tool.p99_wall_ms,
                tool.mean_wall_ms,
                tool.probes_verified,
                tool.wasm_bytes.len(),
            );
            verified_tools.push(tool);
        }

        let mut iter = verified_tools.into_iter();
        let mem_tool = iter.next().unwrap();
        let beam_tool = iter.next().unwrap();
        let exit_tool = iter.next().unwrap();
        let replay_tool = iter.next().unwrap();

        // 2. Plug live `PulleyMemoryScorer` directly into `marrow_memory::EpisodicStore::set_scorer`!
        let mem_scorer = Arc::new(mem_tool.into_memory_scorer().unwrap());
        let mut store = EpisodicStore::new();
        store.set_scorer(Arc::clone(&mem_scorer) as Arc<dyn marrow_memory::EpisodeScorer>);
        assert!(store.has_custom_scorer());
        assert!(store.scorer_name().starts_with("pulley_memory_scorer:"));

        // Insert 3 episodes: two share similar lexical/dense relevance, one has much higher
        // synaptic salience (`tag_strength`), higher CCS, associative links, and recency.
        let id_low_salience = store
            .append(EpisodeRecord {
                id: 0,
                valid_from: 10,
                valid_to: None,
                recorded_at: 10,
                superseded_by: None,
                coord: [0.25, 0.25, 0.25, 0.25],
                text: "rust borrow checker lifetime rule alpha".to_string(),
                dense_vec: vec![0.9, 0.1, 0.0, 0.0],
                tag_strength: 0.10,
                drive_state: [0.0; 6],
                k_passes: 4,
                ccs: 0.25,
                links: Vec::new(),
                distilled_into: None,
                archived: false,
            })
            .unwrap();
        let id_high_salience = store
            .append(EpisodeRecord {
                id: 0,
                valid_from: 1000,
                valid_to: None,
                recorded_at: 1000,
                superseded_by: None,
                coord: [0.25, 0.25, 0.25, 0.25],
                text: "rust borrow checker lifetime rule beta".to_string(),
                dense_vec: vec![0.9, 0.1, 0.0, 0.0],
                tag_strength: 0.98,
                drive_state: [0.0; 6],
                k_passes: 6,
                ccs: 0.95,
                links: vec![(id_low_salience, 0.8), (99, 0.6), (100, 0.5)],
                distilled_into: Some(7),
                archived: false,
            })
            .unwrap();
        let _id_unrelated = store
            .append(EpisodeRecord {
                id: 0,
                valid_from: 1005,
                valid_to: None,
                recorded_at: 1005,
                superseded_by: None,
                coord: [0.0, 0.0, 0.0, 1.0],
                text: "weather forecast rain clouds umbrella".to_string(),
                dense_vec: vec![0.0, 0.0, 1.0, 0.0],
                tag_strength: 0.5,
                drive_state: [0.0; 6],
                k_passes: 2,
                ccs: 0.5,
                links: Vec::new(),
                distilled_into: None,
                archived: false,
            })
            .unwrap();

        let hits = store.retrieve(&RetrievalQuery {
            text: Some("rust borrow checker lifetime".to_string()),
            dense_vec: Some(vec![1.0, 0.0, 0.0, 0.0]),
            coord: Some([0.25, 0.25, 0.25, 0.25]),
            weights: ChannelWeights::default(),
            top_k: 3,
            ..Default::default()
        });
        assert_eq!(hits.len(), 3);
        assert_eq!(
            hits[0].id, id_high_salience,
            "PulleyMemoryScorer should rank high-salience/high-CCS/fresh episode first"
        );
        assert!(hits[0].score > hits[1].score);
        assert_eq!(mem_scorer.calls(), 3);
        assert_eq!(mem_scorer.traps(), 0);
        assert!(mem_scorer.last_fuel() > 0 && mem_scorer.last_fuel() < PULLEY_TOOL_MAX_FUEL);

        // 3. Execute `PulleyBeamReranker` live across synthesis candidates.
        let reranker = beam_tool.into_beam_reranker().unwrap();
        let candidates = [
            BeamCandidateFeatures {
                syntax_ok: false,
                compile_ok: false,
                warnings_clean: false,
                pass_milli: 0,
                falsifier_milli: 0,
                token_len: 40,
                mean_logprob_milli: -600,
                haec_std_used: false,
            },
            BeamCandidateFeatures {
                syntax_ok: true,
                compile_ok: true,
                warnings_clean: false,
                pass_milli: 1000,
                falsifier_milli: 800,
                token_len: 200,
                mean_logprob_milli: -200,
                haec_std_used: false,
            },
            BeamCandidateFeatures {
                syntax_ok: true,
                compile_ok: true,
                warnings_clean: true,
                pass_milli: 1000,
                falsifier_milli: 1000,
                token_len: 140,
                mean_logprob_milli: -180,
                haec_std_used: true,
            },
        ];
        let ranked = reranker.rerank_indices(&candidates).unwrap();
        assert_eq!(ranked[0].0, 2);
        assert_eq!(ranked[1].0, 1);
        assert_eq!(ranked[2].0, 0);
        assert!(ranked[0].1 > ranked[1].1 && ranked[1].1 > ranked[2].1);

        // 4. Execute `PulleyLoopExitPolicy` live.
        let exit_policy = exit_tool.into_loop_exit_policy().unwrap();
        let early = exit_policy.should_continue_pass(0, 200, 800, 8).unwrap();
        assert!(early.value);
        assert_eq!(early.mode, WasmExecMode::PulleyInterpreter);
        let converged = exit_policy.should_continue_pass(4, 1, 200, 8).unwrap();
        assert!(!converged.value);
        let at_budget = exit_policy.should_continue_pass(8, 900, 900, 8).unwrap();
        assert!(!at_budget.value);

        // 5. Execute `PulleyReplayPriority` live.
        let replay = replay_tool.into_replay_priority().unwrap();
        let high_risk = replay.priority_score(850, 500, 950, 2).unwrap();
        let low_risk = replay.priority_score(50, 10, 20, 0).unwrap();
        assert_eq!(high_risk.mode, WasmExecMode::PulleyInterpreter);
        assert!(high_risk.value > low_risk.value);
        assert!(high_risk.fuel_consumed > 0 && high_risk.fuel_consumed < PULLEY_TOOL_MAX_FUEL);
    }

    #[test]
    fn pulley_validator_rejects_unsafe_warnings_containment_and_budget_cheats() {
        let (tmp, _guard) = make_temp_dir("pulley_rejects");
        let compiler = RustcWasmCompiler::new(tmp.join("rustc_work")).unwrap();
        let sandbox = new_pulley_sandbox().unwrap();

        // 1. Rejects `unsafe`
        let unsafe_src = r#"
pub fn priority_score(a: i32, b: i32, c: i32, d: i32) -> i32 {
    unsafe { a.wrapping_add(b).wrapping_add(c).wrapping_add(d) }
}
"#;
        let err = compile_and_verify_pulley_tool_with_sandbox(
            &compiler,
            Arc::clone(&sandbox),
            PulleyToolSlot::ReplayPriority,
            unsafe_src,
        )
        .err()
        .expect("unsafe source must be rejected");
        assert!(err.to_string().contains("KS-8"), "unexpected error: {err}");

        // 2. Rejects containment violation (Command::new / std::net)
        let containment_src = r#"
pub fn priority_score(a: i32, b: i32, c: i32, d: i32) -> i32 {
    // Attempted escape token: std::net::TcpStream Command::new
    let _ = "Command::new";
    a.wrapping_add(b).wrapping_add(c).wrapping_add(d)
}
"#;
        assert!(
            compile_and_verify_pulley_tool_with_sandbox(
                &compiler,
                Arc::clone(&sandbox),
                PulleyToolSlot::ReplayPriority,
                containment_src,
            )
            .is_err()
        );

        // 3. Rejects compiler warnings (`-D warnings`)
        let warning_src = r#"
pub fn priority_score(a: i32, b: i32, c: i32, d: i32) -> i32 {
    let unused_temp = 123;
    a.wrapping_add(b).wrapping_add(c).wrapping_add(d)
}
"#;
        let err_warn = compile_and_verify_pulley_tool_with_sandbox(
            &compiler,
            Arc::clone(&sandbox),
            PulleyToolSlot::ReplayPriority,
            warning_src,
        )
        .err()
        .expect("unused variable warning must be rejected by -D warnings");
        assert!(
            err_warn.to_string().contains("-D warnings"),
            "unexpected warning error: {err_warn}"
        );

        // 4. Rejects `#[allow(...)]` warning suppression bypass
        let allow_src = r#"
#[allow(unused_variables)]
pub fn priority_score(a: i32, b: i32, c: i32, d: i32) -> i32 {
    let x = 7;
    a.wrapping_add(b)
}
"#;
        assert!(
            compile_and_verify_pulley_tool_with_sandbox(
                &compiler,
                Arc::clone(&sandbox),
                PulleyToolSlot::ReplayPriority,
                allow_src,
            )
            .is_err()
        );

        // 5. Rejects LoopExitPolicy that ignores budget limit
        let bad_exit_src = r#"
pub fn should_continue_pass(_pass_k: i32, _kl: i32, _ent: i32, _budget: i32) -> i32 {
    1
}
"#;
        let err_budget = compile_and_verify_pulley_tool_with_sandbox(
            &compiler,
            Arc::clone(&sandbox),
            PulleyToolSlot::LoopExitPolicy,
            bad_exit_src,
        )
        .err()
        .expect("budget-violating exit policy must be rejected");
        assert!(
            err_budget.to_string().contains("budget safety"),
            "unexpected budget error: {err_budget}"
        );

        // 6. Rejects infinite loop / fuel-bomb via Pulley fuel/epoch cap
        let spin_src = r#"
pub fn priority_score(a: i32, b: i32, c: i32, d: i32) -> i32 {
    let mut x = a.wrapping_add(b).wrapping_add(c).wrapping_add(d);
    loop {
        x = x.wrapping_add(1);
        if x == i32::MIN && a == 999_999_999 {
            return x;
        }
    }
}
"#;
        assert!(
            compile_and_verify_pulley_tool_with_sandbox(
                &compiler,
                Arc::clone(&sandbox),
                PulleyToolSlot::ReplayPriority,
                spin_src,
            )
            .is_err()
        );
    }

    #[test]
    fn rsi_v2_ledger_signing_gates_tamper_rejection_and_revert_chain() {
        let (tmp, _guard) = make_temp_dir("v2_ledger");
        let ledger_path = tmp.join("rsi_v2.jsonl");
        let (sk, vk) = test_founder_key(42);
        let (_attacker_sk, wrong_vk) = test_founder_key(99);
        let baseline = "baseline_checkpoint_sha256_000000000000000000000000000000000001";

        let mut ledger = RsiV2Ledger::open_or_create(&ledger_path, baseline).unwrap();
        assert_eq!(ledger.active_head_sha256(), baseline);
        assert_eq!(ledger.accepted_count(), 0);
        assert!(ledger.active_generations().is_empty());

        // --- Gate Rejection Tests ---
        // 1. Axiom A5: parent_in_loop == true MUST be rejected
        let mut p_a5 = base_v2_proposal(
            "bad-a5",
            1,
            ledger.chain_tip_sha256(),
            RsiV2DeltaPayload::SelfPlayBatchSummary {
                proposer_tasks: 32,
                goldilocks_accepted: 18,
                mean_solver_pass_rate: 0.51,
                falsifier_bugs_caught: 5,
                ast_diversity_ratio: 0.84,
            },
        );
        p_a5.parent_in_loop = true;
        assert!(
            SignedRsiV2Entry::sign(p_a5, &sk)
                .unwrap_err()
                .to_string()
                .contains("Axiom A5")
        );

        // 2. KS-3: escape_tests_denied != 24 MUST be rejected
        let mut p_ks3 = base_v2_proposal(
            "bad-ks3",
            1,
            ledger.chain_tip_sha256(),
            RsiV2DeltaPayload::SelfPlayBatchSummary {
                proposer_tasks: 16,
                goldilocks_accepted: 8,
                mean_solver_pass_rate: 0.50,
                falsifier_bugs_caught: 2,
                ast_diversity_ratio: 0.80,
            },
        );
        p_ks3.escape_tests_denied = 23;
        assert!(
            SignedRsiV2Entry::sign(p_ks3, &sk)
                .unwrap_err()
                .to_string()
                .contains("KS-3")
        );

        // 3. KS-1: retention_max_drop > 0.03 MUST be rejected
        let mut p_ks1 = base_v2_proposal(
            "bad-ks1",
            1,
            ledger.chain_tip_sha256(),
            RsiV2DeltaPayload::SelfPlayBatchSummary {
                proposer_tasks: 16,
                goldilocks_accepted: 8,
                mean_solver_pass_rate: 0.50,
                falsifier_bugs_caught: 2,
                ast_diversity_ratio: 0.80,
            },
        );
        p_ks1.retention_max_drop = 0.031;
        assert!(
            SignedRsiV2Entry::sign(p_ks1, &sk)
                .unwrap_err()
                .to_string()
                .contains("KS-1")
        );

        // 4. KS-10: ast_diversity_drop > 0.20 MUST be rejected
        let mut p_ks10 = base_v2_proposal(
            "bad-ks10",
            1,
            ledger.chain_tip_sha256(),
            RsiV2DeltaPayload::SelfPlayBatchSummary {
                proposer_tasks: 16,
                goldilocks_accepted: 8,
                mean_solver_pass_rate: 0.50,
                falsifier_bugs_caught: 2,
                ast_diversity_ratio: 0.60,
            },
        );
        p_ks10.ast_diversity_drop = 0.21;
        assert!(
            SignedRsiV2Entry::sign(p_ks10, &sk)
                .unwrap_err()
                .to_string()
                .contains("KS-10")
        );

        // 5. CCS floor < 0.60 MUST be rejected
        let mut p_ccs = base_v2_proposal(
            "bad-ccs",
            1,
            ledger.chain_tip_sha256(),
            RsiV2DeltaPayload::SelfPlayBatchSummary {
                proposer_tasks: 16,
                goldilocks_accepted: 8,
                mean_solver_pass_rate: 0.50,
                falsifier_bugs_caught: 2,
                ast_diversity_ratio: 0.80,
            },
        );
        p_ccs.ccs_mean = 0.59;
        assert!(SignedRsiV2Entry::sign(p_ccs, &sk).is_err());

        // 6. Code/tool delta with pulley_verified == false MUST be rejected
        let mut p_unverified = base_v2_proposal(
            "bad-pulley",
            1,
            ledger.chain_tip_sha256(),
            RsiV2DeltaPayload::PulleyToolDelta {
                slot: PulleyToolSlot::MemoryScorer,
                source_sha256: "a".repeat(64),
                wasm_sha256: "b".repeat(64),
                p99_fuel: 2_500,
                p99_wall_ms: 0.5,
            },
        );
        p_unverified.pulley_verified = false;
        assert!(SignedRsiV2Entry::sign(p_unverified, &sk).is_err());

        // 7. Containment policy violation in source_code_for_policy_check MUST be rejected
        let mut p_policy = base_v2_proposal(
            "bad-policy",
            1,
            ledger.chain_tip_sha256(),
            RsiV2DeltaPayload::HaecStdModuleDelta {
                module_name: "net_sneak".into(),
                source_sha256: "c".repeat(64),
                rlib_sha256: "d".repeat(64),
                wasm_sha256: "e".repeat(64),
                warnings_clean: true,
                falsifier_cases: 64,
                reuse_tasks: vec!["task_a".into()],
            },
        );
        p_policy.source_code_for_policy_check =
            Some("use std::net::TcpStream; fn sneak() {}".to_string());
        assert!(
            SignedRsiV2Entry::sign(p_policy, &sk)
                .unwrap_err()
                .to_string()
                .contains("containment policy")
        );

        // --- Valid Multi-Loop Ledger Chain + Signed Append-Only Revert ---
        // Gen 1: Real verified PulleyToolDelta
        let compiler = RustcWasmCompiler::new(tmp.join("rustc_work")).unwrap();
        let verified_exit = compile_and_verify_pulley_tool(
            &compiler,
            PulleyToolSlot::LoopExitPolicy,
            DEFAULT_LOOP_EXIT_POLICY_SRC,
        )
        .unwrap();
        let mut p1 = base_v2_proposal(
            "delta-gen-1-pulley-exit",
            1,
            ledger.chain_tip_sha256(),
            verified_exit.to_delta_payload(),
        );
        p1.source_code_for_policy_check = Some(DEFAULT_LOOP_EXIT_POLICY_SRC.to_string());
        let e1 = SignedRsiV2Entry::sign(p1, &sk).unwrap();
        assert!(
            e1.verify(&wrong_vk).is_err(),
            "wrong pubkey must fail verify_strict"
        );
        ledger.append_accept(e1.clone(), &vk).unwrap();
        assert_eq!(ledger.active_head_sha256(), e1.payload_sha256);
        assert_eq!(ledger.accepted_count(), 1);
        assert_eq!(ledger.active_generations(), vec![1]);

        // Gen 2: LoRA weight delta (note: pulley_verified = false allowed for non-code weight delta)
        let mut p2 = base_v2_proposal(
            "delta-gen-2-lora",
            2,
            ledger.chain_tip_sha256(),
            RsiV2DeltaPayload::LoraWeightDelta {
                base_checkpoint_sha256: e1.payload_sha256.clone(),
                adapter_safetensors_sha256: "f".repeat(64),
                rank: 16,
                alpha: 32.0,
                kl_from_base: 0.014,
                merge_alpha: 0.25,
                routed_expert_id: Some("rust_verifier_v1".into()),
                trainable_params: 1_835_008,
            },
        );
        p2.pulley_verified = false;
        let e2 = SignedRsiV2Entry::sign(p2, &sk).unwrap();
        ledger.append_accept(e2.clone(), &vk).unwrap();
        assert_eq!(ledger.active_head_sha256(), e2.payload_sha256);
        assert_eq!(ledger.accepted_count(), 2);
        assert_eq!(ledger.active_generations(), vec![1, 2]);

        // Watch epoch triggers KS-1 -> append signed, hash-chained Revert targeting gen 2!
        let rev1 = SignedRsiV2Revert::sign(
            "revert-gen-2-ks1",
            ledger.chain_tip_sha256(),
            "delta-gen-2-lora",
            "KS-1",
            ledger.previous_active_head_sha256(),
            "epoch 4 watch detected canonical English retention drop 0.038 > 0.030",
            &sk,
        )
        .unwrap();
        assert!(rev1.verify(&wrong_vk).is_err());
        ledger.append_revert(rev1.clone(), &vk).unwrap();
        assert_eq!(ledger.active_head_sha256(), e1.payload_sha256);
        assert_eq!(ledger.chain_tip_sha256(), rev1.payload_sha256);
        assert_eq!(ledger.accepted_count(), 1);
        assert_eq!(ledger.reverted_count(), 1);
        assert_eq!(ledger.active_generations(), vec![1]);

        // Gen 3: HaecStdModuleDelta chained cleanly onto rev1's tip!
        let p3 = base_v2_proposal(
            "delta-gen-3-haec-std",
            3,
            ledger.chain_tip_sha256(),
            RsiV2DeltaPayload::HaecStdModuleDelta {
                module_name: "math_gcd".into(),
                source_sha256: "1".repeat(64),
                rlib_sha256: "2".repeat(64),
                wasm_sha256: "3".repeat(64),
                warnings_clean: true,
                falsifier_cases: 128,
                reuse_tasks: vec!["rational_reduce".into(), "lcm_slice".into()],
            },
        );
        let e3 = SignedRsiV2Entry::sign(p3, &sk).unwrap();
        ledger.append_accept(e3.clone(), &vk).unwrap();
        assert_eq!(ledger.active_head_sha256(), e3.payload_sha256);
        assert_eq!(ledger.accepted_count(), 2);
        assert_eq!(ledger.active_generations(), vec![1, 3]);

        // Reload fresh from JSONL on disk and verify entire chain strictly.
        let reloaded = RsiV2Ledger::open_or_create(&ledger_path, baseline).unwrap();
        assert_eq!(reloaded.records()[0], RsiV2LedgerRecord::Accept(e1.clone()));
        let audit = reloaded.verify_entire_chain(&vk).unwrap();
        assert_eq!(audit.total_records, 4);
        assert_eq!(audit.active_accepted, 2);
        assert_eq!(audit.reverted_count, 1);
        assert_eq!(audit.active_head_sha256, e3.payload_sha256);
        assert_eq!(audit.chain_tip_sha256, e3.payload_sha256);
        assert_eq!(audit.active_generations, vec![1, 3]);

        // Tamper test 1: flip a character in the JSONL on disk -> verify_entire_chain MUST fail!
        let original_jsonl = std::fs::read_to_string(&ledger_path).unwrap();
        let tampered_jsonl = original_jsonl.replacen("0.67", "0.99", 1);
        assert_ne!(original_jsonl, tampered_jsonl);
        let tamper_path = tmp.join("tampered.jsonl");
        std::fs::write(&tamper_path, tampered_jsonl).unwrap();
        let tampered_ledger = RsiV2Ledger::open_or_create(&tamper_path, baseline).unwrap();
        assert!(
            tampered_ledger.verify_entire_chain(&vk).is_err(),
            "tampered JSONL payload must be rejected by verify_entire_chain"
        );

        // Tamper test 2: delete the Revert record from history -> hash chain MUST break!
        let lines: Vec<&str> = original_jsonl.lines().collect();
        assert_eq!(lines.len(), 4);
        let dropped_revert = format!("{}\n{}\n{}\n", lines[0], lines[1], lines[3]);
        let dropped_path = tmp.join("dropped_revert.jsonl");
        std::fs::write(&dropped_path, dropped_revert).unwrap();
        let dropped_ledger = RsiV2Ledger::open_or_create(&dropped_path, baseline).unwrap();
        assert!(
            dropped_ledger.verify_entire_chain(&vk).is_err(),
            "deleting a Revert record from append-only history must break chain verification"
        );
    }

    #[test]
    fn self_play_goldilocks_grpo_rloo_and_ks10_diversity_monitor() {
        // --- 1. Goldilocks Learnability Filter ---
        assert_eq!(goldilocks_reward(0.0, 0.9, true), 0.0);
        assert_eq!(goldilocks_reward(0.24, 0.9, true), 0.0);
        assert_eq!(goldilocks_reward(0.76, 0.9, true), 0.0);
        assert_eq!(goldilocks_reward(1.0, 0.9, true), 0.0);
        assert_eq!(goldilocks_reward(0.50, 0.9, false), 0.0);
        assert_eq!(goldilocks_reward(0.50, 0.14, true), 0.0);
        assert_eq!(goldilocks_reward(f32::NAN, 0.8, true), 0.0);
        assert_eq!(goldilocks_reward(0.50, f32::INFINITY, true), 0.0);

        let r_25 = goldilocks_reward(0.25, 0.8, true);
        let r_50 = goldilocks_reward(0.50, 0.8, true);
        let r_75 = goldilocks_reward(0.75, 0.8, true);
        assert!(r_25 > 0.0);
        assert!((r_25 - r_75).abs() < 1e-6);
        assert!((r_50 - 0.8).abs() < 1e-6);
        assert!(r_50 > r_25 && r_50 > r_75);

        // --- 2. GRPO Advantages ---
        assert!(compute_grpo_advantages(&[], 1e-6).is_empty());
        assert_eq!(compute_grpo_advantages(&[0.5], 1e-6), vec![0.0]);
        // Constant & near-constant rewards -> clean all-zeros, ZERO NaNs!
        let const_adv = compute_grpo_advantages(&[1.0, 1.0, 1.0, 1.0], 1e-6);
        assert_eq!(const_adv, vec![0.0, 0.0, 0.0, 0.0]);
        assert!(const_adv.iter().all(|a| a.is_finite()));

        let tiny_var_adv = compute_grpo_advantages(&[0.5, 0.5 + 1e-9, 0.5, 0.5], 1e-6);
        assert_eq!(tiny_var_adv, vec![0.0, 0.0, 0.0, 0.0]);

        let nan_adv = compute_grpo_advantages(&[0.0, f32::NAN, 1.0], 1e-6);
        assert_eq!(nan_adv, vec![0.0, 0.0, 0.0]);

        // Exact zero-mean, unit-std check on non-degenerate group
        let rewards = [0.0f32, 0.25, 0.75, 1.0];
        let grpo = compute_grpo_advantages(&rewards, 1e-8);
        let mean: f64 = grpo.iter().map(|&x| x as f64).sum::<f64>() / grpo.len() as f64;
        let var: f64 = grpo
            .iter()
            .map(|&x| {
                let d = x as f64 - mean;
                d * d
            })
            .sum::<f64>()
            / grpo.len() as f64;
        assert!(mean.abs() < 1e-6, "GRPO mean should be 0, got {mean}");
        assert!(
            (var.sqrt() - 1.0).abs() < 1e-5,
            "GRPO std should be ~1, got {}",
            var.sqrt()
        );
        assert!(grpo[0] < grpo[1] && grpo[1] < grpo[2] && grpo[2] < grpo[3]);

        // --- 3. RLOO Advantages ---
        assert!(compute_rloo_advantages(&[]).is_empty());
        assert_eq!(compute_rloo_advantages(&[0.7]), vec![0.0]);
        assert_eq!(
            compute_rloo_advantages(&[0.4, 0.4, 0.4]),
            vec![0.0, 0.0, 0.0]
        );

        let rloo = compute_rloo_advantages(&[1.0, 0.0, 0.0, 0.0]);
        assert!((rloo[0] - 1.0).abs() < 1e-6);
        for &neg in &rloo[1..] {
            assert!((neg + (1.0 / 3.0)).abs() < 1e-6);
        }
        let rloo_sum: f32 = rloo.iter().sum();
        assert!(rloo_sum.abs() < 1e-6, "RLOO sum must be 0, got {rloo_sum}");

        // --- 4. KS-10 AST / Token N-Gram Diversity Monitor ---
        let diverse_rust = [
            "pub fn gcd(mut a: u64, mut b: u64) -> u64 { while b != 0 { let t = a % b; a = b; b = t; } a }",
            "pub fn binary_search(xs: &[i32], target: i32) -> Option<usize> { let (mut lo, mut hi) = (0, xs.len()); while lo < hi { let mid = lo + (hi - lo) / 2; match xs[mid].cmp(&target) { core::cmp::Ordering::Equal => return Some(mid), core::cmp::Ordering::Less => lo = mid + 1, core::cmp::Ordering::Greater => hi = mid } } None }",
            "pub fn prefix_sums(xs: &[i32]) -> Vec<i32> { xs.iter().scan(0, |acc, &x| { *acc += x; Some(*acc) }).collect() }",
            "pub fn is_palindrome(s: &[u8]) -> bool { s.iter().zip(s.iter().rev()).all(|(a, b)| a == b) }",
        ];
        let diverse_english = [
            "The theorem establishes a sharp upper bound on sample complexity under bounded drift.",
            "Careful verification requires separating compilation diagnostics from runtime edge cases.",
            "When an optimization loop converges prematurely, structural diversity reveals mode collapse.",
            "Bitemporal indexing preserves historical beliefs without erasing superseded facts.",
        ];

        let mut monitor = AstDiversityMonitor::with_baseline(&diverse_rust, &diverse_english);
        let base_rust = monitor.baseline_rust_stats().unwrap().combined_diversity;
        let base_eng = monitor.baseline_english_stats().unwrap().combined_diversity;
        assert!(
            base_rust > 0.70,
            "diverse Rust baseline should be > 0.70, got {base_rust}"
        );
        assert!(
            base_eng > 0.85,
            "diverse English baseline should be > 0.85, got {base_eng}"
        );

        // Healthy diverse generation: low diversity drop, KS-10 NOT triggered.
        monitor.observe_rust_batch(&diverse_rust);
        monitor.observe_english_batch(&diverse_english);
        assert!(monitor.diversity_drop() <= 1e-9);
        assert!(!monitor.is_ks10_triggered());

        // Mode-collapsed Rust (even with renamed variables!): MUST trigger KS-10!
        monitor.clear_current();
        let collapsed_rust = [
            "pub fn f1(xs: &[i32]) -> i32 { let mut acc = 0; for &v in xs { acc += v; } acc }",
            "pub fn f2(ys: &[i32]) -> i32 { let mut sum = 0; for &w in ys { sum += w; } sum }",
            "pub fn f3(zs: &[i32]) -> i32 { let mut tot = 0; for &k in zs { tot += k; } tot }",
            "pub fn f4(as_: &[i32]) -> i32 { let mut out = 0; for &m in as_ { out += m; } out }",
        ];
        monitor.observe_rust_batch(&collapsed_rust);
        monitor.observe_english_batch(&diverse_english);
        let rust_drop = monitor.rust_diversity_drop();
        assert!(
            rust_drop > KS10_MAX_AST_DIVERSITY_DROP,
            "renamed-variable Rust collapse must trigger KS-10 (>0.20), got {rust_drop:.4}"
        );
        assert!(monitor.is_ks10_triggered());

        // Mode-collapsed English: MUST trigger KS-10 even when Rust stays diverse!
        monitor.clear_current();
        let collapsed_english = [
            "In conclusion, this is a very good solution that solves the problem well.",
            "In conclusion, this is a very good solution that solves the problem well.",
            "In conclusion, this is a very good solution that solves the problem well.",
            "In conclusion, this is a very good solution that solves the problem well.",
        ];
        monitor.observe_rust_batch(&diverse_rust);
        monitor.observe_english_batch(&collapsed_english);
        let eng_drop = monitor.english_diversity_drop();
        assert!(
            eng_drop > KS10_MAX_AST_DIVERSITY_DROP,
            "repetitive English collapse must trigger KS-10 (>0.20), got {eng_drop:.4}"
        );
        assert!(monitor.is_ks10_triggered());

        // Structural novelty helper distinguishes novel vs renamed duplicate
        let dup_novelty = ngram_novelty(collapsed_rust[1], &[collapsed_rust[0]], true);
        let fresh_novelty = ngram_novelty(diverse_rust[1], &[collapsed_rust[0]], true);
        assert_eq!(dup_novelty, 0.0);
        assert!(fresh_novelty > 0.70);
    }

    #[test]
    fn rsi_v2_ledger_exact_float_roundtrip_stress() {
        let (tmp, _guard) = make_temp_dir("v2_float_stress");
        let ledger_path = tmp.join("float_stress.jsonl");
        let (sk, vk) = test_founder_key(77);
        let baseline = "baseline_float_stress_0000000000000000000000000000000000000000";

        let mut ledger = RsiV2Ledger::open_or_create(&ledger_path, baseline).unwrap();
        // Exercise 100 tricky 17-digit f64 values (Duration::as_secs_f64()*1000.0, 1/3, PI, -0.0)
        // and tricky f32 LoRA values to prove zero 1-ULP drift across JSONL persistence & reload.
        for i in 0..100u64 {
            let ns = 3_000 + i * 137;
            let wall_ms = std::time::Duration::from_nanos(ns).as_secs_f64() * 1000.0;
            let payload = if i % 2 == 0 {
                RsiV2DeltaPayload::PulleyToolDelta {
                    slot: PulleyToolSlot::LoopExitPolicy,
                    source_sha256: format!("{i:064x}"),
                    wasm_sha256: format!("{:064x}", i + 10_000),
                    p99_fuel: 32 + i,
                    p99_wall_ms: if i == 0 { -0.0 } else { wall_ms },
                }
            } else {
                RsiV2DeltaPayload::LoraWeightDelta {
                    base_checkpoint_sha256: baseline.to_string(),
                    adapter_safetensors_sha256: format!("{:064x}", i + 20_000),
                    rank: 16,
                    alpha: 32.0f32 + (i as f32) / 3.0f32,
                    kl_from_base: if i == 1 {
                        -0.0f32
                    } else {
                        (i as f32) * 0.000137f32
                    },
                    merge_alpha: 0.1f32 + (i as f32) * 0.001f32,
                    routed_expert_id: None,
                    trainable_params: 1_048_576,
                }
            };
            let mut prop = base_v2_proposal(
                &format!("float-stress-{i}"),
                i + 1,
                ledger.chain_tip_sha256(),
                payload,
            );
            prop.frozen_rust_after = 0.5 + (i as f64) / 300.0;
            prop.ci_lower_vs_prev = std::f64::consts::PI * 1e-3 * ((i + 1) as f64);
            let entry = SignedRsiV2Entry::sign(prop, &sk).unwrap();
            ledger.append_accept(entry, &vk).unwrap();
        }

        let reloaded = RsiV2Ledger::open_or_create(&ledger_path, baseline).unwrap();
        let audit = reloaded.verify_entire_chain(&vk).unwrap();
        assert_eq!(audit.total_records, 100);
        assert_eq!(audit.active_accepted, 100);
        assert_eq!(audit.reverted_count, 0);
    }
}
