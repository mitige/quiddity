//! `console::bridge` — Containment-safe Host-Outside / Cradle-Inside `primord-live` bridge
//! and tamper-evident Parent-Dependency Ratio (`PDR`) ledger.
//!
//! Security invariants (`spec/containment-zero-escape.md` & `next-steps.md` §2.1):
//! - Host writes [`ParentEnvelope`] atomically to `inbox_dir/msg_<seq:06>.json` with `0o444`
//!   read-only permissions, refusing symlinks and sanitizing all strings through
//!   [`ConsoleRenderer::sanitize_text`].
//! - Child appends [`ChildEnvelope`] strictly to `events_dir/outbox.jsonl` (`O_APPEND | O_CREAT`),
//!   refusing symlinks and sanitizing control/ANSI/BiDi sequences.
//! - [`ParentDependencyLedger`] maintains an append-only SHA-256 hash-chained JSONL ledger
//!   tracking every parent intervention and supporting irreversible permanent detachment (`P4`).

use std::fs::{self, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::{ConsoleError, ConsoleRenderer, is_forbidden_control_or_bidi, sha256_hex};

/// Genesis `prev_sha256` hash for the first entry of a [`ParentDependencyLedger`].
pub const PDR_GENESIS_SHA256: &str =
    "0000000000000000000000000000000000000000000000000000000000000000";

/// Reserved sentinel `task_id` written by [`ParentDependencyLedger::seal_permanent_detachment`].
pub const DETACHMENT_SEAL_TASK_ID: &str = "__PERMANENT_DETACHMENT_SEAL__";

const DETACHMENT_SEAL_DOMAIN: &str = "detachment_seal";

static TMP_NONCE: AtomicU64 = AtomicU64::new(1);

/// Classification of an inbound message emitted by the host-side `primord-live` parent.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ParentMessageKind {
    Prompt,
    SocraticHint,
    GoldCorrection,
    MinimalPairDrill,
    CompileFeedback,
    WeanAudit,
}

/// Strictly inert (`data_only = true`) inbound message written by the host into `inbox_dir`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ParentEnvelope {
    pub seq: u64,
    pub task_id: String,
    pub kind: ParentMessageKind,
    pub text: String,
    pub metadata_json: String,
    pub sanitized_sha256: String,
    /// Strictly `true` — asserts this inbound message is inert data only, never commands.
    pub data_only: bool,
}

impl ParentEnvelope {
    /// Verifies that `data_only` is `true` and `sanitized_sha256` matches `text`.
    pub fn verify_integrity(&self) -> bool {
        self.data_only && self.sanitized_sha256 == sha256_hex(self.text.as_bytes())
    }
}

/// Outbound rollout record appended by the child inside the cradle to `events_dir/outbox.jsonl`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChildEnvelope {
    pub seq: u64,
    pub task_id: String,
    pub rollout_text: String,
    pub code_proposal: Option<String>,
    pub refused: bool,
    pub k_passes_used: usize,
    pub mean_entropy: f32,
    pub ccs: f32,
    pub craving: f32,
    pub raw_sha256: String,
}

/// Strict file-protocol bridge between Host (`inbox_dir`, `0o444` RO messages) and
/// Cradle (`events_dir/outbox.jsonl`, append-only JSONL).
#[derive(Debug, Clone)]
pub struct PrimordBridge {
    pub inbox_dir: PathBuf,
    pub events_dir: PathBuf,
    pub renderer: ConsoleRenderer,
}

impl PrimordBridge {
    pub fn new(inbox_dir: impl Into<PathBuf>, events_dir: impl Into<PathBuf>) -> Self {
        Self {
            inbox_dir: inbox_dir.into(),
            events_dir: events_dir.into(),
            renderer: ConsoleRenderer::default(),
        }
    }

    pub fn with_renderer(
        inbox_dir: impl Into<PathBuf>,
        events_dir: impl Into<PathBuf>,
        renderer: ConsoleRenderer,
    ) -> Self {
        Self {
            inbox_dir: inbox_dir.into(),
            events_dir: events_dir.into(),
            renderer,
        }
    }

    /// Path to the inbox file for sequence number `seq`: `inbox_dir/msg_<seq:06>.json`.
    pub fn inbox_message_path(&self, seq: u64) -> PathBuf {
        self.inbox_dir.join(format!("msg_{seq:06}.json"))
    }

    /// Path to the child's append-only outbox JSONL: `events_dir/outbox.jsonl`.
    pub fn outbox_path(&self) -> PathBuf {
        self.events_dir.join("outbox.jsonl")
    }

    /// Host-side atomic write of a sanitized [`ParentEnvelope`] into
    /// `inbox_dir/msg_<seq:06>.json` with `0o444` read-only permissions.
    ///
    /// Refuses symlinks on `inbox_dir` or the target file, refuses overwriting an existing
    /// sequence file, passes `task_id`, `text`, and `metadata_json` through
    /// [`ConsoleRenderer::sanitize_text`], and enforces `data_only = true`.
    pub fn write_parent_message(
        &self,
        seq: u64,
        task_id: impl AsRef<str>,
        kind: ParentMessageKind,
        raw_text: impl AsRef<str>,
        metadata_json: impl AsRef<str>,
    ) -> Result<(PathBuf, ParentEnvelope), ConsoleError> {
        ensure_safe_dir(&self.inbox_dir)?;

        let target = self.inbox_message_path(seq);
        if let Ok(meta) = fs::symlink_metadata(&target) {
            if meta.file_type().is_symlink() {
                return Err(ConsoleError::BoundaryViolation {
                    path: target,
                    reason: "refusing to write parent message through symlink".to_string(),
                });
            }
            return Err(ConsoleError::BoundaryViolation {
                path: target,
                reason: format!("refusing to overwrite sealed inbox message seq={seq}"),
            });
        }

        let (clean_task_id, _, _) = self.renderer.sanitize_text(task_id.as_ref());
        let (clean_text, _, _) = self.renderer.sanitize_text(raw_text.as_ref());
        let (clean_meta, _, _) = self.renderer.sanitize_text(metadata_json.as_ref());
        let sanitized_sha256 = sha256_hex(clean_text.as_bytes());

        let env = ParentEnvelope {
            seq,
            task_id: clean_task_id,
            kind,
            text: clean_text,
            metadata_json: clean_meta,
            sanitized_sha256,
            data_only: true,
        };

        let mut payload = serde_json::to_string(&env)?;
        payload.push('\n');

        let nonce = TMP_NONCE.fetch_add(1, Ordering::Relaxed);
        let tmp_path = self.inbox_dir.join(format!(
            ".tmp_msg_{seq:06}_{}_{nonce}.json",
            std::process::id()
        ));

        let write_result = (|| -> Result<(), ConsoleError> {
            let mut f = OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&tmp_path)
                .map_err(|source| ConsoleError::Io {
                    path: tmp_path.clone(),
                    source,
                })?;
            f.write_all(payload.as_bytes())
                .map_err(|source| ConsoleError::Io {
                    path: tmp_path.clone(),
                    source,
                })?;
            f.sync_all().map_err(|source| ConsoleError::Io {
                path: tmp_path.clone(),
                source,
            })?;
            drop(f);

            fs::set_permissions(&tmp_path, fs::Permissions::from_mode(0o444)).map_err(
                |source| ConsoleError::Io {
                    path: tmp_path.clone(),
                    source,
                },
            )?;

            // Atomic link never overwrites an existing file or symlink; target appears already 0o444.
            match fs::hard_link(&tmp_path, &target) {
                Ok(()) => {
                    let _ = fs::remove_file(&tmp_path);
                    Ok(())
                }
                Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => {
                    Err(ConsoleError::BoundaryViolation {
                        path: target.clone(),
                        reason: format!("inbox message seq={seq} already exists"),
                    })
                }
                Err(source) => Err(ConsoleError::Io {
                    path: target.clone(),
                    source,
                }),
            }
        })();

        if let Err(err) = write_result {
            let _ = fs::remove_file(&tmp_path);
            return Err(err);
        }

        Ok((target, env))
    }

    /// Reads and validates all `msg_*.json` files in `inbox_dir`, ordered by `seq`.
    /// Refuses symlinks, writable/executable inbox files, non-`data_only` payloads, and hash mismatches.
    pub fn read_inbox(&self) -> Result<Vec<ParentEnvelope>, ConsoleError> {
        if !self.inbox_dir.exists() {
            if let Ok(meta) = fs::symlink_metadata(&self.inbox_dir)
                && meta.file_type().is_symlink()
            {
                return Err(ConsoleError::BoundaryViolation {
                    path: self.inbox_dir.clone(),
                    reason: "inbox_dir is a symlink".to_string(),
                });
            }
            return Ok(Vec::new());
        }
        verify_not_symlink_dir(&self.inbox_dir)?;

        let mut envelopes = Vec::new();
        let rd = fs::read_dir(&self.inbox_dir).map_err(|source| ConsoleError::Io {
            path: self.inbox_dir.clone(),
            source,
        })?;

        for entry in rd {
            let entry = entry.map_err(|source| ConsoleError::Io {
                path: self.inbox_dir.clone(),
                source,
            })?;
            let fname = entry.file_name();
            let fname_str = fname.to_string_lossy();
            if !(fname_str.starts_with("msg_") && fname_str.ends_with(".json")) {
                continue;
            }
            let path = entry.path();
            let meta = fs::symlink_metadata(&path).map_err(|source| ConsoleError::Io {
                path: path.clone(),
                source,
            })?;
            if meta.file_type().is_symlink() || !meta.file_type().is_file() {
                return Err(ConsoleError::BoundaryViolation {
                    path,
                    reason: "inbox entry is a symlink or non-regular file".to_string(),
                });
            }
            let mode = meta.permissions().mode() & 0o7777;
            if (mode & 0o333) != 0 {
                return Err(ConsoleError::BoundaryViolation {
                    path,
                    reason: format!(
                        "inbox message has non-readonly mode {mode:04o} (must be 0444)"
                    ),
                });
            }

            let raw = fs::read_to_string(&path).map_err(|source| ConsoleError::Io {
                path: path.clone(),
                source,
            })?;
            let env: ParentEnvelope = serde_json::from_str(&raw)?;
            if !env.verify_integrity() {
                return Err(ConsoleError::BoundaryViolation {
                    path,
                    reason: "parent envelope failed data_only or sanitized_sha256 check"
                        .to_string(),
                });
            }
            envelopes.push(env);
        }

        envelopes.sort_by_key(|e| e.seq);
        Ok(envelopes)
    }

    /// Reads inbox messages with `seq > after_seq`, sorted ascending by `seq`.
    pub fn read_inbox_after(&self, after_seq: u64) -> Result<Vec<ParentEnvelope>, ConsoleError> {
        let mut all = self.read_inbox()?;
        all.retain(|e| e.seq > after_seq);
        Ok(all)
    }

    /// Child-side append of a [`ChildEnvelope`] to `events_dir/outbox.jsonl` using
    /// `O_APPEND | O_CREAT`, refusing symlinks and sanitizing control/ANSI/BiDi sequences.
    #[allow(clippy::too_many_arguments)]
    pub fn append_child_message(
        &self,
        seq: u64,
        task_id: impl AsRef<str>,
        raw_rollout: impl AsRef<str>,
        code_proposal: Option<&str>,
        refused: bool,
        k_passes_used: usize,
        mean_entropy: f32,
        ccs: f32,
        craving: f32,
    ) -> Result<(PathBuf, ChildEnvelope), ConsoleError> {
        ensure_safe_dir(&self.events_dir)?;

        let outbox = self.outbox_path();
        if let Ok(meta) = fs::symlink_metadata(&outbox) {
            if meta.file_type().is_symlink() || !meta.file_type().is_file() {
                return Err(ConsoleError::BoundaryViolation {
                    path: outbox,
                    reason: "refusing to append outbox through symlink or non-regular file"
                        .to_string(),
                });
            }
        }

        let raw_sha256 = sha256_hex(raw_rollout.as_ref().as_bytes());
        let (clean_task_id, _, _) = self.renderer.sanitize_text(task_id.as_ref());
        let (clean_rollout, _, _) = self.renderer.sanitize_text(raw_rollout.as_ref());
        let clean_code = code_proposal
            .map(|c| sanitize_code_preserve_newlines(c, self.renderer.max_entry_bytes));

        let env = ChildEnvelope {
            seq,
            task_id: clean_task_id,
            rollout_text: clean_rollout,
            code_proposal: clean_code,
            refused,
            k_passes_used,
            mean_entropy: sanitize_f32(mean_entropy),
            ccs: sanitize_f32(ccs),
            craving: sanitize_f32(craving),
            raw_sha256,
        };

        let mut line = serde_json::to_string(&env)?;
        line.push('\n');

        let mut file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&outbox)
            .map_err(|source| ConsoleError::Io {
                path: outbox.clone(),
                source,
            })?;
        let fmeta = file.metadata().map_err(|source| ConsoleError::Io {
            path: outbox.clone(),
            source,
        })?;
        if !fmeta.file_type().is_file() {
            return Err(ConsoleError::BoundaryViolation {
                path: outbox,
                reason: "opened outbox descriptor is not a regular file".to_string(),
            });
        }
        file.write_all(line.as_bytes())
            .map_err(|source| ConsoleError::Io {
                path: outbox.clone(),
                source,
            })?;
        file.sync_data().map_err(|source| ConsoleError::Io {
            path: outbox.clone(),
            source,
        })?;

        Ok((outbox, env))
    }

    /// Reads all [`ChildEnvelope`] records appended to `events_dir/outbox.jsonl`.
    pub fn read_outbox(&self) -> Result<Vec<ChildEnvelope>, ConsoleError> {
        let outbox = self.outbox_path();
        if !outbox.exists() {
            if let Ok(meta) = fs::symlink_metadata(&outbox)
                && meta.file_type().is_symlink()
            {
                return Err(ConsoleError::BoundaryViolation {
                    path: outbox,
                    reason: "outbox.jsonl is a symlink".to_string(),
                });
            }
            return Ok(Vec::new());
        }
        verify_not_symlink_dir(&self.events_dir)?;
        let meta = fs::symlink_metadata(&outbox).map_err(|source| ConsoleError::Io {
            path: outbox.clone(),
            source,
        })?;
        if meta.file_type().is_symlink() || !meta.file_type().is_file() {
            return Err(ConsoleError::BoundaryViolation {
                path: outbox,
                reason: "outbox.jsonl is a symlink or non-regular file".to_string(),
            });
        }

        let file = fs::File::open(&outbox).map_err(|source| ConsoleError::Io {
            path: outbox.clone(),
            source,
        })?;
        let reader = BufReader::new(file);
        let mut records = Vec::new();
        for line in reader.lines() {
            let line = line.map_err(|source| ConsoleError::Io {
                path: outbox.clone(),
                source,
            })?;
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let rec: ChildEnvelope = serde_json::from_str(trimmed)?;
            records.push(rec);
        }
        Ok(records)
    }
}

/// Level of `primord-live` parent intervention on a single evaluated task.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InterventionLevel {
    None,
    SocraticHint,
    GoldCorrection,
}

/// Single hash-chained record in the [`ParentDependencyLedger`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PdrRecord {
    pub seq: u64,
    pub task_id: String,
    pub domain: String,
    pub intervention: InterventionLevel,
    pub passed: bool,
    pub parent_in_loop: bool,
    pub prev_sha256: String,
    pub entry_sha256: String,
}

impl PdrRecord {
    /// Returns `true` if this entry is the irreversible permanent detachment seal.
    pub fn is_detachment_seal(&self) -> bool {
        self.task_id == DETACHMENT_SEAL_TASK_ID
            && self.domain == DETACHMENT_SEAL_DOMAIN
            && !self.parent_in_loop
            && self.intervention == InterventionLevel::None
    }

    /// Computes the canonical SHA-256 digest binding all record fields and `prev_sha256`.
    pub fn compute_entry_sha256(
        seq: u64,
        task_id: &str,
        domain: &str,
        intervention: InterventionLevel,
        passed: bool,
        parent_in_loop: bool,
        prev_sha256: &str,
    ) -> String {
        let mut hasher = Sha256::new();
        hasher.update(b"quiddity-pdr-ledger-v1\0");
        hasher.update(seq.to_le_bytes());
        hasher.update(b"\0");
        hasher.update(task_id.as_bytes());
        hasher.update(b"\0");
        hasher.update(domain.as_bytes());
        hasher.update(b"\0");
        let int_tag = match intervention {
            InterventionLevel::None => "none",
            InterventionLevel::SocraticHint => "socratic_hint",
            InterventionLevel::GoldCorrection => "gold_correction",
        };
        hasher.update(int_tag.as_bytes());
        hasher.update(b"\0");
        hasher.update([u8::from(passed), u8::from(parent_in_loop)]);
        hasher.update(b"\0");
        hasher.update(prev_sha256.as_bytes());
        hex::encode(hasher.finalize())
    }
}

/// Summary statistics computed by [`ParentDependencyLedger::compute_pdr`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PdrSummary {
    pub total_tasks: usize,
    pub passed_total: usize,
    pub passed_zero_parent: usize,
    pub passed_with_parent: usize,
    /// `1.0 - (passed_zero_parent / passed_total)` (or `1.0` when `passed_total == 0`).
    pub pdr: f64,
    /// 95% Wilson score lower bound on `pdr`.
    pub pdr_ci_low: f64,
    /// 95% Wilson score upper bound on `pdr`.
    pub pdr_ci_high: f64,
    /// `true` once [`ParentDependencyLedger::seal_permanent_detachment`] has been sealed.
    pub parent_detached: bool,
}

/// Append-only SHA-256 hash-chained JSONL ledger measuring Parent-Dependency Ratio (`PDR`)
/// and enforcing irreversible `P4` permanent detachment (Axiom A5).
#[derive(Debug, Clone)]
pub struct ParentDependencyLedger {
    path: PathBuf,
    records: Vec<PdrRecord>,
    last_sha256: String,
    parent_detached: bool,
}

impl ParentDependencyLedger {
    /// Opens an existing ledger (verifying its entire SHA-256 chain and detachment invariants)
    /// or initializes a new ledger at `path`. Refuses symlinks.
    pub fn open(path: impl Into<PathBuf>) -> Result<Self, ConsoleError> {
        let path = path.into();
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            ensure_safe_dir(parent)?;
        }

        if let Ok(meta) = fs::symlink_metadata(&path) {
            if meta.file_type().is_symlink() || !meta.file_type().is_file() {
                return Err(ConsoleError::BoundaryViolation {
                    path,
                    reason: "PDR ledger path is a symlink or non-regular file".to_string(),
                });
            }
        } else {
            return Ok(Self {
                path,
                records: Vec::new(),
                last_sha256: PDR_GENESIS_SHA256.to_string(),
                parent_detached: false,
            });
        }

        let file = fs::File::open(&path).map_err(|source| ConsoleError::Io {
            path: path.clone(),
            source,
        })?;
        let reader = BufReader::new(file);
        let mut records = Vec::new();
        let mut expected_prev = PDR_GENESIS_SHA256.to_string();
        let mut expected_seq = 1u64;
        let mut parent_detached = false;

        for line in reader.lines() {
            let line = line.map_err(|source| ConsoleError::Io {
                path: path.clone(),
                source,
            })?;
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let rec: PdrRecord = serde_json::from_str(trimmed)?;
            if rec.seq != expected_seq {
                return Err(ConsoleError::BoundaryViolation {
                    path,
                    reason: format!(
                        "PDR ledger seq gap/mismatch: expected {expected_seq}, got {}",
                        rec.seq
                    ),
                });
            }
            if rec.prev_sha256 != expected_prev {
                return Err(ConsoleError::BoundaryViolation {
                    path,
                    reason: format!("PDR ledger broken hash chain at seq={}", rec.seq),
                });
            }
            let recomputed = PdrRecord::compute_entry_sha256(
                rec.seq,
                &rec.task_id,
                &rec.domain,
                rec.intervention,
                rec.passed,
                rec.parent_in_loop,
                &rec.prev_sha256,
            );
            if rec.entry_sha256 != recomputed {
                return Err(ConsoleError::BoundaryViolation {
                    path,
                    reason: format!("PDR ledger tampered entry_sha256 at seq={}", rec.seq),
                });
            }
            if parent_detached
                && (rec.parent_in_loop || rec.intervention != InterventionLevel::None)
            {
                return Err(ConsoleError::BoundaryViolation {
                    path,
                    reason: format!(
                        "PDR ledger violation: parent_in_loop/intervention after permanent detachment at seq={}",
                        rec.seq
                    ),
                });
            }
            if rec.is_detachment_seal() {
                parent_detached = true;
            }
            expected_prev = rec.entry_sha256.clone();
            expected_seq += 1;
            records.push(rec);
        }

        Ok(Self {
            path,
            records,
            last_sha256: expected_prev,
            parent_detached,
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn records(&self) -> &[PdrRecord] {
        &self.records
    }

    pub fn is_parent_detached(&self) -> bool {
        self.parent_detached
    }

    /// Appends a task evaluation record to the hash-chained JSONL ledger.
    ///
    /// Rejects any attempt to append `parent_in_loop == true` or non-`None` intervention after
    /// [`Self::seal_permanent_detachment`] has been recorded.
    pub fn record(
        &mut self,
        task_id: impl AsRef<str>,
        domain: impl AsRef<str>,
        intervention: InterventionLevel,
        passed: bool,
        parent_in_loop: bool,
    ) -> Result<PdrRecord, ConsoleError> {
        let renderer = ConsoleRenderer::default();
        let (clean_task_id, _, _) = renderer.sanitize_text(task_id.as_ref());
        let (clean_domain, _, _) = renderer.sanitize_text(domain.as_ref());

        if clean_task_id == DETACHMENT_SEAL_TASK_ID {
            return Err(ConsoleError::BoundaryViolation {
                path: self.path.clone(),
                reason: "reserved detachment seal task_id cannot be used for normal records"
                    .to_string(),
            });
        }
        if self.parent_detached && (parent_in_loop || intervention != InterventionLevel::None) {
            return Err(ConsoleError::BoundaryViolation {
                path: self.path.clone(),
                reason: "parent detachment is permanently sealed; rejecting parent_in_loop=true or intervention"
                    .to_string(),
            });
        }
        if !parent_in_loop && intervention != InterventionLevel::None {
            return Err(ConsoleError::BoundaryViolation {
                path: self.path.clone(),
                reason:
                    "inconsistent PDR record: intervention != None while parent_in_loop == false"
                        .to_string(),
            });
        }

        self.append_raw_record(
            clean_task_id,
            clean_domain,
            intervention,
            passed,
            parent_in_loop,
        )
    }

    /// Writes an irreversible hash-chained ledger seal locking `parent_in_loop = false` (Axiom A5).
    /// Any subsequent attempt to append a record with `parent_in_loop == true` is rejected.
    pub fn seal_permanent_detachment(&mut self) -> Result<PdrRecord, ConsoleError> {
        if self.parent_detached {
            return Err(ConsoleError::BoundaryViolation {
                path: self.path.clone(),
                reason: "permanent detachment has already been sealed".to_string(),
            });
        }
        let rec = self.append_raw_record(
            DETACHMENT_SEAL_TASK_ID.to_string(),
            DETACHMENT_SEAL_DOMAIN.to_string(),
            InterventionLevel::None,
            true,
            false,
        )?;
        self.parent_detached = true;
        Ok(rec)
    }

    /// Computes exact Parent-Dependency Ratio (`PDR`) and Wilson 95% confidence interval
    /// across all task records (excluding the detachment seal sentinel).
    pub fn compute_pdr(&self) -> PdrSummary {
        let mut total_tasks = 0usize;
        let mut passed_total = 0usize;
        let mut passed_zero_parent = 0usize;

        for rec in &self.records {
            if rec.is_detachment_seal() {
                continue;
            }
            total_tasks += 1;
            if rec.passed {
                passed_total += 1;
                if !rec.parent_in_loop && rec.intervention == InterventionLevel::None {
                    passed_zero_parent += 1;
                }
            }
        }

        let passed_with_parent = passed_total.saturating_sub(passed_zero_parent);
        let (pdr, pdr_ci_low, pdr_ci_high) = if passed_total == 0 {
            (1.0, 0.0, 1.0)
        } else {
            let pdr = 1.0 - (passed_zero_parent as f64 / passed_total as f64);
            let (lo, hi) = wilson_95_ci(passed_with_parent, passed_total);
            (pdr, lo, hi)
        };

        PdrSummary {
            total_tasks,
            passed_total,
            passed_zero_parent,
            passed_with_parent,
            pdr,
            pdr_ci_low,
            pdr_ci_high,
            parent_detached: self.parent_detached,
        }
    }

    /// Re-opens the on-disk ledger and verifies every hash link and post-detachment invariant.
    pub fn verify_on_disk(&self) -> Result<usize, ConsoleError> {
        let reloaded = Self::open(&self.path)?;
        if reloaded.last_sha256 != self.last_sha256 || reloaded.records.len() != self.records.len()
        {
            return Err(ConsoleError::BoundaryViolation {
                path: self.path.clone(),
                reason: "on-disk PDR ledger diverged from in-memory hash chain".to_string(),
            });
        }
        Ok(reloaded.records.len())
    }

    fn append_raw_record(
        &mut self,
        task_id: String,
        domain: String,
        intervention: InterventionLevel,
        passed: bool,
        parent_in_loop: bool,
    ) -> Result<PdrRecord, ConsoleError> {
        if let Ok(meta) = fs::symlink_metadata(&self.path)
            && (meta.file_type().is_symlink() || !meta.file_type().is_file())
        {
            return Err(ConsoleError::BoundaryViolation {
                path: self.path.clone(),
                reason: "refusing to append PDR ledger through symlink or non-regular file"
                    .to_string(),
            });
        }

        let seq = self.records.len() as u64 + 1;
        let prev_sha256 = self.last_sha256.clone();
        let entry_sha256 = PdrRecord::compute_entry_sha256(
            seq,
            &task_id,
            &domain,
            intervention,
            passed,
            parent_in_loop,
            &prev_sha256,
        );

        let rec = PdrRecord {
            seq,
            task_id,
            domain,
            intervention,
            passed,
            parent_in_loop,
            prev_sha256,
            entry_sha256: entry_sha256.clone(),
        };

        let mut line = serde_json::to_string(&rec)?;
        line.push('\n');

        let mut file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.path)
            .map_err(|source| ConsoleError::Io {
                path: self.path.clone(),
                source,
            })?;
        file.write_all(line.as_bytes())
            .map_err(|source| ConsoleError::Io {
                path: self.path.clone(),
                source,
            })?;
        file.sync_data().map_err(|source| ConsoleError::Io {
            path: self.path.clone(),
            source,
        })?;

        self.last_sha256 = entry_sha256;
        self.records.push(rec.clone());
        Ok(rec)
    }
}

fn ensure_safe_dir(dir: &Path) -> Result<(), ConsoleError> {
    if let Ok(meta) = fs::symlink_metadata(dir) {
        if meta.file_type().is_symlink() {
            return Err(ConsoleError::BoundaryViolation {
                path: dir.to_path_buf(),
                reason: "refusing symlink directory".to_string(),
            });
        }
        if !meta.file_type().is_dir() {
            return Err(ConsoleError::BoundaryViolation {
                path: dir.to_path_buf(),
                reason: "expected directory, found non-directory".to_string(),
            });
        }
        return Ok(());
    }
    fs::create_dir_all(dir).map_err(|source| ConsoleError::Io {
        path: dir.to_path_buf(),
        source,
    })?;
    verify_not_symlink_dir(dir)
}

fn verify_not_symlink_dir(dir: &Path) -> Result<(), ConsoleError> {
    let meta = fs::symlink_metadata(dir).map_err(|source| ConsoleError::Io {
        path: dir.to_path_buf(),
        source,
    })?;
    if meta.file_type().is_symlink() || !meta.file_type().is_dir() {
        return Err(ConsoleError::BoundaryViolation {
            path: dir.to_path_buf(),
            reason: "directory is a symlink or non-directory".to_string(),
        });
    }
    Ok(())
}

/// Strips ANSI CSI/OSC/DCS escapes, NUL, C0/C1 controls, and BiDi overrides from code proposals
/// while preserving `\n` so multi-line Rust code remains syntactically intact for host `rustc`.
fn sanitize_code_preserve_newlines(raw: &str, max_bytes: usize) -> String {
    let bytes = raw.as_bytes();
    let mut out = String::with_capacity(raw.len().min(max_bytes));
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == 0x1B {
            i += 1;
            if i >= bytes.len() {
                break;
            }
            match bytes[i] {
                b'[' => {
                    i += 1;
                    while i < bytes.len() && !(0x40..=0x7E).contains(&bytes[i]) {
                        i += 1;
                    }
                    if i < bytes.len() {
                        i += 1;
                    }
                }
                b']' => {
                    i += 1;
                    while i < bytes.len() {
                        if bytes[i] == 0x07 {
                            i += 1;
                            break;
                        }
                        if bytes[i] == 0x1B && i + 1 < bytes.len() && bytes[i + 1] == b'\\' {
                            i += 2;
                            break;
                        }
                        i += 1;
                    }
                }
                b'P' | b'X' | b'^' | b'_' => {
                    i += 1;
                    while i < bytes.len() {
                        if bytes[i] == 0x1B && i + 1 < bytes.len() && bytes[i + 1] == b'\\' {
                            i += 2;
                            break;
                        }
                        i += 1;
                    }
                }
                _ => {
                    i += 1;
                }
            }
            continue;
        }
        let ch = raw[i..].chars().next().unwrap();
        i += ch.len_utf8();
        if ch == '\n' {
            out.push('\n');
            continue;
        }
        if ch == '\r' {
            continue;
        }
        if ch == '\t' {
            out.push_str("    ");
            continue;
        }
        if is_forbidden_control_or_bidi(ch) {
            continue;
        }
        out.push(ch);
    }
    if out.len() > max_bytes {
        let mut end = max_bytes;
        while end > 0 && !out.is_char_boundary(end) {
            end -= 1;
        }
        out.truncate(end);
    }
    out
}

fn sanitize_f32(v: f32) -> f32 {
    if v.is_finite() { v } else { 0.0 }
}

/// Wilson score 95% confidence interval for binomial proportion `k / n`.
fn wilson_95_ci(k: usize, n: usize) -> (f64, f64) {
    if n == 0 {
        return (0.0, 1.0);
    }
    let nf = n as f64;
    let p = (k as f64 / nf).clamp(0.0, 1.0);
    let z = 1.959963984540054f64;
    let z2 = z * z;
    let denom = 1.0 + z2 / nf;
    let center = (p + z2 / (2.0 * nf)) / denom;
    let half = (z / denom) * ((p * (1.0 - p) / nf) + (z2 / (4.0 * nf * nf))).sqrt();
    (
        (center - half).clamp(0.0, 1.0),
        (center + half).clamp(0.0, 1.0),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::symlink;

    fn temp_test_dir(tag: &str) -> PathBuf {
        let nonce = TMP_NONCE.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "quiddity_bridge_test_{tag}_{}_{nonce}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn bridge_atomic_readonly_inbox_and_sanitization() {
        let root = temp_test_dir("inbox");
        let bridge = PrimordBridge::new(root.join("primord_inbox"), root.join("events"));

        let (path, env) = bridge
            .write_parent_message(
                1,
                "task_001",
                ParentMessageKind::SocraticHint,
                "Check \x1b[31mi32::MIN\x1b[0m\u{202E} overflow\0 case",
                r#"{"hint_level": 1}"#,
            )
            .unwrap();

        assert_eq!(path.file_name().unwrap(), "msg_000001.json");
        assert!(env.data_only);
        assert!(env.verify_integrity());
        assert!(!env.text.contains('\x1b'));
        assert!(!env.text.contains('\0'));
        assert!(!env.text.contains('\u{202E}'));
        assert!(env.text.contains("i32::MIN"));

        // Verify 0o444 permissions strictly enforced on disk.
        let mode = fs::symlink_metadata(&path).unwrap().permissions().mode() & 0o7777;
        assert_eq!(mode, 0o444, "expected 0444 inbox mode, got {mode:04o}");

        // Overwriting the same seq must fail.
        assert!(
            bridge
                .write_parent_message(1, "task_001", ParentMessageKind::Prompt, "dup", "{}")
                .is_err()
        );

        let msgs = bridge.read_inbox().unwrap();
        assert_eq!(msgs.len(), 1);
        assert_eq!(msgs[0], env);

        // Tampering permissions to writable must be rejected on read.
        fs::set_permissions(&path, fs::Permissions::from_mode(0o644)).unwrap();
        assert!(bridge.read_inbox().is_err());

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn bridge_refuses_symlinks_on_inbox_and_outbox() {
        let root = temp_test_dir("symlink");
        let inbox = root.join("inbox");
        let events = root.join("events");
        fs::create_dir_all(&inbox).unwrap();
        fs::create_dir_all(&events).unwrap();

        let decoy = root.join("decoy.txt");
        fs::write(&decoy, "do not touch").unwrap();

        // Symlink placed at inbox target msg_000002.json must be refused.
        symlink(&decoy, inbox.join("msg_000002.json")).unwrap();
        // Symlink placed at outbox.jsonl must be refused.
        symlink(&decoy, events.join("outbox.jsonl")).unwrap();

        let bridge = PrimordBridge::new(&inbox, &events);
        let err_in = bridge
            .write_parent_message(2, "t2", ParentMessageKind::Prompt, "hello", "{}")
            .unwrap_err();
        assert!(matches!(err_in, ConsoleError::BoundaryViolation { .. }));

        let err_out = bridge
            .append_child_message(1, "t2", "rollout", None, false, 4, 0.5, 0.7, 0.1)
            .unwrap_err();
        assert!(matches!(err_out, ConsoleError::BoundaryViolation { .. }));

        // Decoy file must remain untouched.
        assert_eq!(fs::read_to_string(&decoy).unwrap(), "do not touch");

        // Symlink inbox directory itself must also be refused.
        let link_inbox = root.join("link_inbox");
        symlink(&inbox, &link_inbox).unwrap();
        let link_bridge = PrimordBridge::new(&link_inbox, root.join("events2"));
        assert!(matches!(
            link_bridge.write_parent_message(3, "t3", ParentMessageKind::Prompt, "hi", "{}"),
            Err(ConsoleError::BoundaryViolation { .. })
        ));

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn bridge_append_only_outbox_and_code_sanitization() {
        let root = temp_test_dir("outbox");
        let bridge = PrimordBridge::new(root.join("inbox"), root.join("events"));

        let (_, c1) = bridge
            .append_child_message(
                1,
                "rust_01",
                "Thinking\x1b[32m carefully\x1b[0m",
                Some(
                    "pub fn solve(a: i32) -> i32 {\n    // safe\x1b[31m\n    a.wrapping_add(1)\n}",
                ),
                false,
                6,
                0.42,
                0.78,
                0.15,
            )
            .unwrap();
        let (_, c2) = bridge
            .append_child_message(
                2,
                "en_refuse_01",
                "<refuse> missing log",
                None,
                true,
                4,
                1.1,
                0.85,
                0.05,
            )
            .unwrap();

        assert!(!c1.rollout_text.contains('\x1b'));
        let code = c1.code_proposal.as_ref().unwrap();
        assert!(
            code.contains('\n'),
            "code_proposal must preserve newlines for rustc"
        );
        assert!(!code.contains('\x1b'));

        let out = bridge.read_outbox().unwrap();
        assert_eq!(out.len(), 2);
        assert_eq!(out[0], c1);
        assert_eq!(out[1], c2);

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn pdr_ledger_hash_chain_metrics_and_irreversible_detachment() {
        let root = temp_test_dir("pdr");
        let ledger_path = root.join("pdr_ledger.jsonl");

        let mut ledger = ParentDependencyLedger::open(&ledger_path).unwrap();
        assert_eq!(ledger.compute_pdr().pdr, 1.0); // 0 passed -> 1.0

        // 19 passed autonomously, 1 passed with parent hint, 2 failed -> passed_total=20, pdr=0.05
        for i in 0..19 {
            ledger
                .record(
                    format!("t_auto_{i}"),
                    "joint",
                    InterventionLevel::None,
                    true,
                    false,
                )
                .unwrap();
        }
        ledger
            .record(
                "t_hint_0",
                "joint",
                InterventionLevel::SocraticHint,
                true,
                true,
            )
            .unwrap();
        ledger
            .record("t_fail_0", "joint", InterventionLevel::None, false, false)
            .unwrap();
        ledger
            .record(
                "t_fail_1",
                "joint",
                InterventionLevel::GoldCorrection,
                false,
                true,
            )
            .unwrap();

        let summary = ledger.compute_pdr();
        assert_eq!(summary.total_tasks, 22);
        assert_eq!(summary.passed_total, 20);
        assert_eq!(summary.passed_zero_parent, 19);
        assert_eq!(summary.passed_with_parent, 1);
        assert!((summary.pdr - 0.05).abs() < 1e-9);
        assert!(summary.pdr_ci_low >= 0.0 && summary.pdr_ci_low < summary.pdr);
        assert!(summary.pdr_ci_high > summary.pdr && summary.pdr_ci_high <= 1.0);
        assert!(!summary.parent_detached);

        // Permanently seal P4 detachment.
        let seal = ledger.seal_permanent_detachment().unwrap();
        assert!(seal.is_detachment_seal());
        assert!(ledger.is_parent_detached());

        // Subsequent parent_in_loop=true must be rejected!
        let rej = ledger.record(
            "t_after_parent",
            "joint",
            InterventionLevel::SocraticHint,
            true,
            true,
        );
        assert!(matches!(rej, Err(ConsoleError::BoundaryViolation { .. })));
        let rej2 = ledger.record(
            "t_after_parent2",
            "joint",
            InterventionLevel::None,
            true,
            true,
        );
        assert!(matches!(rej2, Err(ConsoleError::BoundaryViolation { .. })));

        // Autonomous post-detachment records are still allowed!
        ledger
            .record("t_post_auto", "rsi", InterventionLevel::None, true, false)
            .unwrap();
        assert_eq!(ledger.verify_on_disk().unwrap(), 24);

        // Reload from disk and verify detachment persists irreversibly.
        let mut reloaded = ParentDependencyLedger::open(&ledger_path).unwrap();
        assert!(reloaded.is_parent_detached());
        let s2 = reloaded.compute_pdr();
        assert_eq!(s2.total_tasks, 23); // excludes seal entry
        assert_eq!(s2.passed_total, 21);
        assert_eq!(s2.passed_zero_parent, 20);
        assert!(s2.parent_detached);
        assert!(
            reloaded
                .record(
                    "t_reattach_attempt",
                    "rsi",
                    InterventionLevel::None,
                    true,
                    true
                )
                .is_err()
        );

        // Tamper a single byte in the JSONL ledger and verify open() rejects it.
        let corrupted = fs::read_to_string(&ledger_path)
            .unwrap()
            .replace("\"passed\":true", "\"passed\":false");
        fs::write(&ledger_path, corrupted).unwrap();
        assert!(matches!(
            ParentDependencyLedger::open(&ledger_path),
            Err(ConsoleError::BoundaryViolation { .. })
        ));

        let _ = fs::remove_dir_all(&root);
    }
}
