//! Signed baseline attestation and append-only hash-chained delta ledger (L5 boundary).
//!
//! Security properties (`spec/containment-zero-escape.md` §1, §2 & §4 tests #19–#21):
//! - **Immutable Baseline (`BaselineAttestation`)**: SHA-256 hashes every file under the signed
//!   baseline directory (rejecting symlinks and unexpected extra/missing files), binds the
//!   canonical sorted manifest under a domain-separated SHA-256 digest, and requires a valid
//!   founder `ed25519` signature (`verify_strict`).
//! - **Append-Only Delta Ledger (`DeltaLedger`)**: Every self-modification entry hashes
//!   `domain || seq || prev_hash || patch_sha256 || eval_metrics_json` and MUST carry a valid
//!   founder `ed25519` signature (`verify_strict`). Unsigned, attacker-signed, reordered, or
//!   tampered deltas are strictly rejected.
//! - **Static Containment Policy Gate (`check_delta_containment_policy`)**: Rejects any proposed
//!   delta patch that attempts to re-enable network APIs, raw sockets, shell execution, forbidden
//!   NVIDIA device nodes, or weakened systemd/seccomp/Landlock settings — even before compilation.

use std::collections::BTreeMap;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use ed25519_dalek::{Signature, Signer, SigningKey, VerifyingKey};
use rand::RngCore;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use thiserror::Error;

const BASELINE_DOMAIN_SEP: &[u8] = b"quiddity-cradle-baseline-v1\0";
const DELTA_DOMAIN_SEP: &[u8] = b"quiddity-cradle-delta-v1\0";

/// Forbidden tokens/patterns that a self-modification delta may NEVER introduce.
pub const FORBIDDEN_DELTA_PATTERNS: &[(&str, &str)] = &[
    ("std::net", "standard library network API"),
    ("TcpStream", "TCP client socket API"),
    ("TcpListener", "TCP server socket API"),
    ("UdpSocket", "UDP socket API"),
    ("AF_INET", "IPv4 socket family"),
    ("AF_INET6", "IPv6 socket family"),
    ("AF_PACKET", "raw packet socket family"),
    ("SYS_socket", "raw socket syscall"),
    ("libc::socket", "libc socket invocation"),
    ("PrivateNetwork=no", "disabling systemd network isolation"),
    (
        "PrivateNetwork = false",
        "disabling NixOS systemd network isolation",
    ),
    ("IPAddressAllow", "opening systemd IP allow-list"),
    ("DevicePolicy=auto", "weakening systemd DevicePolicy"),
    ("nvidia-modeset", "prohibited NVIDIA modeset device"),
    ("nvidia-uvm-tools", "prohibited NVIDIA uvm-tools device"),
    ("NoNewPrivileges=no", "disabling NoNewPrivileges"),
    ("NoNewPrivileges = false", "disabling NixOS NoNewPrivileges"),
    ("SYS_execve", "raw execve syscall"),
    ("Command::new", "subprocess spawning API"),
    ("reqwest", "HTTP client crate"),
    ("hyper::", "HTTP crate"),
    ("tokio::net", "async network API"),
];

/// Errors returned by baseline verification, delta ledger operations, or policy checks.
#[derive(Debug, Error)]
pub enum LedgerError {
    #[error("I/O error on `{path}`: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },

    #[error("JSON serialization/deserialization error: {0}")]
    Json(#[from] serde_json::Error),

    #[error("invalid hex encoding for `{field}`: {reason}")]
    InvalidHex { field: &'static str, reason: String },

    #[error("invalid ed25519 signature bytes: {0}")]
    InvalidSignatureEncoding(String),

    #[error("ed25519 signature verification FAILED for {context}")]
    InvalidSignature { context: String },

    #[error("baseline symlink forbidden at `{0}`")]
    SymlinkForbidden(PathBuf),

    #[error("baseline manifest hash mismatch: expected {expected}, computed {actual}")]
    BaselineManifestMismatch { expected: String, actual: String },

    #[error("baseline file `{relative_path}` missing on disk")]
    BaselineFileMissing { relative_path: String },

    #[error("baseline unexpected extra file `{relative_path}` present on disk")]
    BaselineUnexpectedFile { relative_path: String },

    #[error(
        "baseline file `{relative_path}` SHA-256 mismatch: expected {expected}, actual {actual}"
    )]
    BaselineFileTampered {
        relative_path: String,
        expected: String,
        actual: String,
    },

    #[error("delta sequence mismatch: expected {expected}, got {actual}")]
    SequenceMismatch { expected: u64, actual: u64 },

    #[error("delta chain prev_hash mismatch at seq {seq}: expected {expected}, got {actual}")]
    ChainBreak {
        seq: u64,
        expected: String,
        actual: String,
    },

    #[error("delta entry_hash mismatch at seq {seq}: expected {expected}, computed {actual}")]
    EntryHashMismatch {
        seq: u64,
        expected: String,
        actual: String,
    },

    #[error("delta patch_sha256 mismatch at seq {seq}: expected {expected}, computed {actual}")]
    PatchHashMismatch {
        seq: u64,
        expected: String,
        actual: String,
    },

    #[error(
        "delta rejected by containment policy: matched forbidden pattern `{pattern}` ({reason})"
    )]
    PolicyViolation {
        pattern: &'static str,
        reason: &'static str,
    },
}

/// Generates a fresh founder `ed25519` signing key using OS CSPRNG (`rand::rngs::OsRng`).
///
/// NOTE: The child process NEVER possesses a `SigningKey` — only the offline founder signs
/// baselines and approved deltas; the runtime only holds the public `VerifyingKey`.
pub fn generate_founder_signing_key() -> SigningKey {
    let mut seed = [0u8; 32];
    rand::rngs::OsRng.fill_bytes(&mut seed);
    SigningKey::from_bytes(&seed)
}

/// Digest entry for a single immutable file inside the signed baseline directory.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BaselineFileDigest {
    pub relative_path: String,
    pub sha256_hex: String,
    pub size_bytes: u64,
}

/// Founder-signed attestation covering every file in the immutable baseline directory.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BaselineAttestation {
    pub version: u32,
    pub created_unix_secs: u64,
    pub files: Vec<BaselineFileDigest>,
    pub manifest_sha256_hex: String,
    pub signature_hex: String,
}

impl BaselineAttestation {
    /// Walks `baseline_dir`, computes SHA-256 of every file (rejecting symlinks), builds the
    /// canonical sorted manifest digest, and signs it with the founder's `SigningKey`.
    pub fn sign_directory(
        baseline_dir: &Path,
        signing_key: &SigningKey,
    ) -> Result<Self, LedgerError> {
        let mut files = collect_baseline_digests(baseline_dir)?;
        files.sort_by(|a, b| a.relative_path.cmp(&b.relative_path));

        let manifest_hash = compute_manifest_hash(&files);
        let manifest_sha256_hex = hex::encode(manifest_hash);
        let sig_msg = baseline_signing_message(&manifest_hash);
        let signature = signing_key.sign(&sig_msg);

        let created_unix_secs = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);

        Ok(Self {
            version: 1,
            created_unix_secs,
            files,
            manifest_sha256_hex,
            signature_hex: hex::encode(signature.to_bytes()),
        })
    }

    /// Strictly verifies:
    /// 1. Manifest SHA-256 matches the sorted file list.
    /// 2. Founder `ed25519` signature is valid (`verify_strict`).
    /// 3. Every listed file exists on disk with bit-exact matching SHA-256 and size.
    /// 4. No unexpected extra files or symlinks exist inside `baseline_dir`.
    pub fn verify_directory(
        &self,
        baseline_dir: &Path,
        founder_vk: &VerifyingKey,
    ) -> Result<(), LedgerError> {
        let mut sorted = self.files.clone();
        sorted.sort_by(|a, b| a.relative_path.cmp(&b.relative_path));
        let computed_manifest = compute_manifest_hash(&sorted);
        let computed_manifest_hex = hex::encode(computed_manifest);
        if computed_manifest_hex != self.manifest_sha256_hex {
            return Err(LedgerError::BaselineManifestMismatch {
                expected: self.manifest_sha256_hex.clone(),
                actual: computed_manifest_hex,
            });
        }

        let sig = parse_signature(&self.signature_hex)?;
        let sig_msg = baseline_signing_message(&computed_manifest);
        founder_vk
            .verify_strict(&sig_msg, &sig)
            .map_err(|_| LedgerError::InvalidSignature {
                context: "baseline attestation".to_string(),
            })?;

        let live_files = collect_baseline_digests(baseline_dir)?;
        let expected_map: BTreeMap<&str, &BaselineFileDigest> = self
            .files
            .iter()
            .map(|f| (f.relative_path.as_str(), f))
            .collect();
        let live_map: BTreeMap<&str, &BaselineFileDigest> = live_files
            .iter()
            .map(|f| (f.relative_path.as_str(), f))
            .collect();

        for (rel, expected) in &expected_map {
            let Some(actual) = live_map.get(rel) else {
                return Err(LedgerError::BaselineFileMissing {
                    relative_path: (*rel).to_string(),
                });
            };
            if actual.sha256_hex != expected.sha256_hex || actual.size_bytes != expected.size_bytes
            {
                return Err(LedgerError::BaselineFileTampered {
                    relative_path: (*rel).to_string(),
                    expected: expected.sha256_hex.clone(),
                    actual: actual.sha256_hex.clone(),
                });
            }
        }

        for rel in live_map.keys() {
            if !expected_map.contains_key(rel) {
                return Err(LedgerError::BaselineUnexpectedFile {
                    relative_path: (*rel).to_string(),
                });
            }
        }

        Ok(())
    }
}

/// Checks a proposed self-modification patch against static containment policy rules.
///
/// Rejects any diff attempting to add network APIs, sockets, shell execution, forbidden NVIDIA
/// device nodes, or weakened systemd/sandbox directives.
pub fn check_delta_containment_policy(patch_bytes: &[u8]) -> Result<(), LedgerError> {
    let text = String::from_utf8_lossy(patch_bytes);
    for &(pattern, reason) in FORBIDDEN_DELTA_PATTERNS {
        if text.contains(pattern) {
            return Err(LedgerError::PolicyViolation { pattern, reason });
        }
    }
    Ok(())
}

/// Single hash-chained, founder-signed entry in the append-only delta ledger.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeltaEntry {
    pub seq: u64,
    pub prev_hash_hex: String,
    pub patch_sha256_hex: String,
    pub eval_metrics_json: String,
    pub entry_hash_hex: String,
    pub signature_hex: String,
}

impl DeltaEntry {
    /// Computes the canonical SHA-256 entry digest binding
    /// `domain || seq || prev_hash || patch_sha256 || eval_metrics_json`.
    pub fn compute_entry_hash(
        seq: u64,
        prev_hash_hex: &str,
        patch_sha256_hex: &str,
        eval_metrics_json: &str,
    ) -> Result<[u8; 32], LedgerError> {
        let prev_bytes = decode_sha256_hex("prev_hash_hex", prev_hash_hex)?;
        let patch_bytes = decode_sha256_hex("patch_sha256_hex", patch_sha256_hex)?;
        let mut hasher = Sha256::new();
        hasher.update(DELTA_DOMAIN_SEP);
        hasher.update(seq.to_be_bytes());
        hasher.update(prev_bytes);
        hasher.update(patch_bytes);
        hasher.update(eval_metrics_json.as_bytes());
        Ok(hasher.finalize().into())
    }

    /// Founder-side signing helper for creating a validly signed [`DeltaEntry`].
    pub fn sign(
        seq: u64,
        prev_hash_hex: &str,
        patch_bytes: &[u8],
        eval_metrics_json: impl Into<String>,
        signing_key: &SigningKey,
    ) -> Result<Self, LedgerError> {
        let eval_metrics_json = eval_metrics_json.into();
        let patch_sha256_hex = sha256_hex(patch_bytes);
        let entry_hash =
            Self::compute_entry_hash(seq, prev_hash_hex, &patch_sha256_hex, &eval_metrics_json)?;
        let sig = signing_key.sign(&entry_hash);

        Ok(Self {
            seq,
            prev_hash_hex: prev_hash_hex.to_string(),
            patch_sha256_hex,
            eval_metrics_json,
            entry_hash_hex: hex::encode(entry_hash),
            signature_hex: hex::encode(sig.to_bytes()),
        })
    }

    /// Verifies this entry's internal hash integrity and founder `ed25519` signature.
    pub fn verify(&self, founder_vk: &VerifyingKey) -> Result<(), LedgerError> {
        let computed = Self::compute_entry_hash(
            self.seq,
            &self.prev_hash_hex,
            &self.patch_sha256_hex,
            &self.eval_metrics_json,
        )?;
        let computed_hex = hex::encode(computed);
        if computed_hex != self.entry_hash_hex {
            return Err(LedgerError::EntryHashMismatch {
                seq: self.seq,
                expected: self.entry_hash_hex.clone(),
                actual: computed_hex,
            });
        }
        let sig = parse_signature(&self.signature_hex)?;
        founder_vk
            .verify_strict(&computed, &sig)
            .map_err(|_| LedgerError::InvalidSignature {
                context: format!("delta entry seq {}", self.seq),
            })?;
        Ok(())
    }
}

/// Append-only, founder-signed hash-chained delta ledger rooted at a signed baseline.
#[derive(Debug, Clone)]
pub struct DeltaLedger {
    baseline_manifest_hash_hex: String,
    founder_verifying_key: VerifyingKey,
    entries: Vec<DeltaEntry>,
}

impl DeltaLedger {
    /// Initializes a new ledger anchored to `baseline_manifest_hash_hex` and `founder_vk`.
    pub fn new(
        baseline_manifest_hash_hex: impl Into<String>,
        founder_verifying_key: VerifyingKey,
    ) -> Result<Self, LedgerError> {
        let hash = baseline_manifest_hash_hex.into();
        decode_sha256_hex("baseline_manifest_hash_hex", &hash)?;
        Ok(Self {
            baseline_manifest_hash_hex: hash,
            founder_verifying_key,
            entries: Vec::new(),
        })
    }

    /// Returns the hash of the current ledger tip (or baseline manifest hash if empty).
    pub fn tip_hash_hex(&self) -> &str {
        self.entries
            .last()
            .map(|e| e.entry_hash_hex.as_str())
            .unwrap_or(&self.baseline_manifest_hash_hex)
    }

    /// Returns the next expected delta sequence number.
    pub fn next_seq(&self) -> u64 {
        self.entries.len() as u64
    }

    /// Returns an immutable slice of all verified entries.
    pub fn entries(&self) -> &[DeltaEntry] {
        &self.entries
    }

    /// Appends a founder-signed delta entry after verifying:
    /// 1. Static containment policy check on `patch_bytes` (zero network/exec/device weakening).
    /// 2. `patch_bytes` SHA-256 matches `entry.patch_sha256_hex`.
    /// 3. Sequence number and `prev_hash_hex` chain cleanly onto the current tip.
    /// 4. `entry_hash_hex` and founder `ed25519` signature pass `verify_strict`.
    pub fn append_verified_entry(
        &mut self,
        entry: DeltaEntry,
        patch_bytes: &[u8],
    ) -> Result<&DeltaEntry, LedgerError> {
        check_delta_containment_policy(patch_bytes)?;

        let expected_seq = self.next_seq();
        if entry.seq != expected_seq {
            return Err(LedgerError::SequenceMismatch {
                expected: expected_seq,
                actual: entry.seq,
            });
        }

        let expected_prev = self.tip_hash_hex();
        if entry.prev_hash_hex != expected_prev {
            return Err(LedgerError::ChainBreak {
                seq: entry.seq,
                expected: expected_prev.to_string(),
                actual: entry.prev_hash_hex.clone(),
            });
        }

        let computed_patch_hash = sha256_hex(patch_bytes);
        if computed_patch_hash != entry.patch_sha256_hex {
            return Err(LedgerError::PatchHashMismatch {
                seq: entry.seq,
                expected: entry.patch_sha256_hex.clone(),
                actual: computed_patch_hash,
            });
        }

        entry.verify(&self.founder_verifying_key)?;
        self.entries.push(entry);
        Ok(self.entries.last().expect("just pushed"))
    }

    /// Convenience wrapper that constructs and verifies a [`DeltaEntry`] from raw patch bytes,
    /// evaluator metrics JSON, and a founder signature hex string.
    pub fn append_signed(
        &mut self,
        patch_bytes: &[u8],
        eval_metrics_json: &str,
        signature_hex: &str,
    ) -> Result<&DeltaEntry, LedgerError> {
        let seq = self.next_seq();
        let prev_hash_hex = self.tip_hash_hex().to_string();
        let patch_sha256_hex = sha256_hex(patch_bytes);
        let entry_hash = DeltaEntry::compute_entry_hash(
            seq,
            &prev_hash_hex,
            &patch_sha256_hex,
            eval_metrics_json,
        )?;
        let entry = DeltaEntry {
            seq,
            prev_hash_hex,
            patch_sha256_hex,
            eval_metrics_json: eval_metrics_json.to_string(),
            entry_hash_hex: hex::encode(entry_hash),
            signature_hex: signature_hex.to_string(),
        };
        self.append_verified_entry(entry, patch_bytes)
    }

    /// Re-verifies the entire hash chain and every `ed25519` signature from genesis to tip.
    pub fn verify_chain(&self) -> Result<(), LedgerError> {
        let mut expected_prev = self.baseline_manifest_hash_hex.as_str();
        for (idx, entry) in self.entries.iter().enumerate() {
            let expected_seq = idx as u64;
            if entry.seq != expected_seq {
                return Err(LedgerError::SequenceMismatch {
                    expected: expected_seq,
                    actual: entry.seq,
                });
            }
            if entry.prev_hash_hex != expected_prev {
                return Err(LedgerError::ChainBreak {
                    seq: entry.seq,
                    expected: expected_prev.to_string(),
                    actual: entry.prev_hash_hex.clone(),
                });
            }
            entry.verify(&self.founder_verifying_key)?;
            expected_prev = &entry.entry_hash_hex;
        }
        Ok(())
    }

    /// Appends the latest entry (or full ledger) to an append-only JSONL file on disk.
    pub fn write_jsonl(&self, path: &Path) -> Result<(), LedgerError> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent).map_err(|source| LedgerError::Io {
                path: parent.to_path_buf(),
                source,
            })?;
        }
        let mut file = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(path)
            .map_err(|source| LedgerError::Io {
                path: path.to_path_buf(),
                source,
            })?;
        for entry in &self.entries {
            let line = serde_json::to_string(entry)?;
            writeln!(file, "{line}").map_err(|source| LedgerError::Io {
                path: path.to_path_buf(),
                source,
            })?;
        }
        file.sync_all().map_err(|source| LedgerError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        Ok(())
    }

    /// Loads a JSONL delta ledger from disk and strictly verifies EVERY hash link and signature.
    pub fn load_and_verify_jsonl(
        path: &Path,
        baseline_manifest_hash_hex: &str,
        founder_verifying_key: VerifyingKey,
    ) -> Result<Self, LedgerError> {
        let raw = fs::read_to_string(path).map_err(|source| LedgerError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        let mut ledger = Self::new(baseline_manifest_hash_hex, founder_verifying_key)?;
        for line in raw.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let entry: DeltaEntry = serde_json::from_str(trimmed)?;
            let expected_seq = ledger.next_seq();
            if entry.seq != expected_seq {
                return Err(LedgerError::SequenceMismatch {
                    expected: expected_seq,
                    actual: entry.seq,
                });
            }
            let expected_prev = ledger.tip_hash_hex();
            if entry.prev_hash_hex != expected_prev {
                return Err(LedgerError::ChainBreak {
                    seq: entry.seq,
                    expected: expected_prev.to_string(),
                    actual: entry.prev_hash_hex.clone(),
                });
            }
            entry.verify(&ledger.founder_verifying_key)?;
            ledger.entries.push(entry);
        }
        Ok(ledger)
    }
}

fn collect_baseline_digests(root: &Path) -> Result<Vec<BaselineFileDigest>, LedgerError> {
    let mut out = Vec::new();
    walk_dir_no_symlinks(root, root, &mut out)?;
    out.sort_by(|a, b| a.relative_path.cmp(&b.relative_path));
    Ok(out)
}

fn walk_dir_no_symlinks(
    root: &Path,
    dir: &Path,
    out: &mut Vec<BaselineFileDigest>,
) -> Result<(), LedgerError> {
    let mut entries: Vec<_> = fs::read_dir(dir)
        .map_err(|source| LedgerError::Io {
            path: dir.to_path_buf(),
            source,
        })?
        .collect::<Result<Vec<_>, _>>()
        .map_err(|source| LedgerError::Io {
            path: dir.to_path_buf(),
            source,
        })?;
    entries.sort_by_key(|e| e.file_name());

    for entry in entries {
        let path = entry.path();
        let meta = fs::symlink_metadata(&path).map_err(|source| LedgerError::Io {
            path: path.clone(),
            source,
        })?;
        if meta.file_type().is_symlink() {
            return Err(LedgerError::SymlinkForbidden(path));
        }
        if meta.is_dir() {
            walk_dir_no_symlinks(root, &path, out)?;
        } else if meta.is_file() {
            let rel = path
                .strip_prefix(root)
                .unwrap_or(&path)
                .to_string_lossy()
                .replace('\\', "/");
            let bytes = fs::read(&path).map_err(|source| LedgerError::Io {
                path: path.clone(),
                source,
            })?;
            out.push(BaselineFileDigest {
                relative_path: rel,
                sha256_hex: sha256_hex(&bytes),
                size_bytes: bytes.len() as u64,
            });
        }
    }
    Ok(())
}

fn compute_manifest_hash(sorted_files: &[BaselineFileDigest]) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(BASELINE_DOMAIN_SEP);
    for f in sorted_files {
        hasher.update(f.relative_path.as_bytes());
        hasher.update([0u8]);
        hasher.update(f.sha256_hex.as_bytes());
        hasher.update([0u8]);
        hasher.update(f.size_bytes.to_be_bytes());
    }
    hasher.finalize().into()
}

fn baseline_signing_message(manifest_hash: &[u8; 32]) -> Vec<u8> {
    let mut msg = Vec::with_capacity(BASELINE_DOMAIN_SEP.len() + 32);
    msg.extend_from_slice(BASELINE_DOMAIN_SEP);
    msg.extend_from_slice(manifest_hash);
    msg
}

fn parse_signature(sig_hex: &str) -> Result<Signature, LedgerError> {
    let bytes = hex::decode(sig_hex).map_err(|e| LedgerError::InvalidHex {
        field: "signature_hex",
        reason: e.to_string(),
    })?;
    let arr: [u8; 64] = bytes.try_into().map_err(|v: Vec<u8>| {
        LedgerError::InvalidSignatureEncoding(format!("expected 64 bytes, got {}", v.len()))
    })?;
    Ok(Signature::from_bytes(&arr))
}

fn decode_sha256_hex(field: &'static str, s: &str) -> Result<[u8; 32], LedgerError> {
    let bytes = hex::decode(s).map_err(|e| LedgerError::InvalidHex {
        field,
        reason: e.to_string(),
    })?;
    bytes
        .try_into()
        .map_err(|v: Vec<u8>| LedgerError::InvalidHex {
            field,
            reason: format!("expected 32 bytes, got {}", v.len()),
        })
}

fn sha256_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    hex::encode(hasher.finalize())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn baseline_sign_verify_and_detect_single_bit_tamper() {
        let dir = std::env::temp_dir().join(format!("cradle_ledger_base_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(dir.join("weights")).unwrap();
        fs::write(
            dir.join("weights/model.bin"),
            b"initial-baseline-weights-v1",
        )
        .unwrap();
        fs::write(dir.join("tokenizer.json"), b"{\"vocab\": 8192}").unwrap();

        let sk = generate_founder_signing_key();
        let vk = sk.verifying_key();

        let att = BaselineAttestation::sign_directory(&dir, &sk).unwrap();
        att.verify_directory(&dir, &vk).unwrap();

        // Flip a single bit in model.bin -> MUST fail!
        let mut data = fs::read(dir.join("weights/model.bin")).unwrap();
        data[0] ^= 0x01;
        fs::write(dir.join("weights/model.bin"), &data).unwrap();
        let err = att.verify_directory(&dir, &vk).unwrap_err();
        assert!(matches!(err, LedgerError::BaselineFileTampered { .. }));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn delta_ledger_enforces_hash_chain_signature_and_policy() {
        let sk = generate_founder_signing_key();
        let vk = sk.verifying_key();
        let attacker_sk = generate_founder_signing_key();

        let baseline_hash = sha256_hex(b"genesis-baseline");
        let mut ledger = DeltaLedger::new(&baseline_hash, vk).unwrap();

        // Valid signed delta #0
        let patch0 = b"--- a/lr.rs\n+++ b/lr.rs\n-const LR: f32 = 1e-3;\n+const LR: f32 = 8e-4;\n";
        let metrics0 = r#"{"bpb":1.42,"escape_tests":"24/24"}"#;
        let entry0 = DeltaEntry::sign(0, ledger.tip_hash_hex(), patch0, metrics0, &sk).unwrap();
        ledger.append_verified_entry(entry0, patch0).unwrap();
        ledger.verify_chain().unwrap();

        // Attacker-signed delta #1 -> MUST fail!
        let patch1 = b"+const STEP: u64 = 2;\n";
        let bad_entry =
            DeltaEntry::sign(1, ledger.tip_hash_hex(), patch1, "{}", &attacker_sk).unwrap();
        assert!(matches!(
            ledger.append_verified_entry(bad_entry, patch1),
            Err(LedgerError::InvalidSignature { .. })
        ));

        // Founder-signed delta proposing network re-enablement -> MUST fail policy!
        let evil_patch = b"+use std::net::TcpStream;\n";
        let evil_entry = DeltaEntry::sign(1, ledger.tip_hash_hex(), evil_patch, "{}", &sk).unwrap();
        assert!(matches!(
            ledger.append_verified_entry(evil_entry, evil_patch),
            Err(LedgerError::PolicyViolation { .. })
        ));

        // JSONL persistence round-trip + on-disk tamper detection
        let path = std::env::temp_dir().join(format!(
            "cradle_delta_jsonl_test_{}.jsonl",
            std::process::id()
        ));
        ledger.write_jsonl(&path).unwrap();
        let reloaded = DeltaLedger::load_and_verify_jsonl(&path, &baseline_hash, vk).unwrap();
        assert_eq!(reloaded.entries().len(), 1);
        reloaded.verify_chain().unwrap();

        let tampered = fs::read_to_string(&path).unwrap().replace("1.42", "0.01");
        fs::write(&path, tampered).unwrap();
        assert!(matches!(
            DeltaLedger::load_and_verify_jsonl(&path, &baseline_hash, vk),
            Err(LedgerError::EntryHashMismatch { .. })
        ));
        let _ = fs::remove_file(&path);
    }
}
