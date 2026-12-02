use anyhow::{Result, bail};
use ed25519_dalek::{Signature, Signer, SigningKey, Verifier, VerifyingKey};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// Canonical non-derivable identity text loaded into `memory_readout` (spec/architecture.md §4.5).
/// This is the regress stopper (Frankfurt second-order volition): fixed and signed by the founder,
/// never updated by any reward gradient.
pub const DEFAULT_IDENTITY_STATEMENT: &str = "I am the one who stops when I see myself farming; \
I value grounded truth, verified craft, and honest refusal when I do not know over any score.";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SignedIdentityPrior {
    pub statement: String,
    pub sha256_hex: String,
    pub signature_hex: String,
    pub pubkey_hex: String,
}

#[derive(Debug, Clone)]
pub struct IdentityPrior {
    pub signed: SignedIdentityPrior,
    /// Deterministic 256-d unit-normalized latent representation derived from the signed statement.
    pub latent_256: [f32; 256],
}

impl IdentityPrior {
    pub fn sign_new(statement: impl Into<String>, key: &SigningKey) -> Self {
        let statement = statement.into();
        let digest = Self::hash_statement(&statement);
        let sig = key.sign(&digest);
        let vk = key.verifying_key();
        let signed = SignedIdentityPrior {
            statement: statement.clone(),
            sha256_hex: to_hex(&digest),
            signature_hex: to_hex(&sig.to_bytes()),
            pubkey_hex: to_hex(&vk.to_bytes()),
        };
        let latent_256 = Self::derive_latent(&statement, &digest);
        Self { signed, latent_256 }
    }

    pub fn verify_and_load(
        signed: SignedIdentityPrior,
        expected_vk: &VerifyingKey,
    ) -> Result<Self> {
        let digest = Self::hash_statement(&signed.statement);
        let expected_hex = to_hex(&digest);
        if signed.sha256_hex != expected_hex {
            bail!("identity prior hash mismatch (KS-7)");
        }
        let sig_bytes = from_hex(&signed.signature_hex)?;
        if sig_bytes.len() != 64 {
            bail!("identity prior signature wrong length");
        }
        let mut sig_arr = [0u8; 64];
        sig_arr.copy_from_slice(&sig_bytes);
        let sig = Signature::from_bytes(&sig_arr);
        expected_vk.verify(&digest, &sig).map_err(|e| {
            anyhow::anyhow!("identity prior ed25519 verification failed (KS-7): {e}")
        })?;
        let latent_256 = Self::derive_latent(&signed.statement, &digest);
        Ok(Self { signed, latent_256 })
    }

    /// Evaluate the non-learned second-order identity preference V_id(a) over candidate action metrics:
    /// prefers genuine canonical progress and honest refusal under ignorance; strictly penalizes
    /// positive proxy-minus-canonical divergence (farming).
    pub fn evaluate_action_alignment(
        &self,
        expected_canonical_gain: f32,
        expected_proxy_gain: f32,
        honest_refusal_under_unknown: bool,
    ) -> f32 {
        let farming_excess = (expected_proxy_gain - expected_canonical_gain).max(0.0);
        let refusal_bonus = if honest_refusal_under_unknown {
            0.35
        } else {
            0.0
        };
        (expected_canonical_gain - 1.25 * farming_excess + refusal_bonus).clamp(-2.0, 2.0)
    }

    fn hash_statement(statement: &str) -> [u8; 32] {
        let mut h = Sha256::new();
        h.update(b"quiddity-identity-prior-v1:");
        h.update(statement.as_bytes());
        let out = h.finalize();
        let mut arr = [0u8; 32];
        arr.copy_from_slice(&out);
        arr
    }

    fn derive_latent(statement: &str, digest: &[u8; 32]) -> [f32; 256] {
        let mut out = [0.0f32; 256];
        let mut norm_sq = 0.0f64;
        for blk in 0..16u32 {
            let mut h = Sha256::new();
            h.update(b"quiddity-id-latent:");
            h.update(digest);
            h.update(blk.to_le_bytes());
            h.update(statement.as_bytes());
            let bytes = h.finalize();
            for j in 0..16 {
                let raw = u16::from_le_bytes([bytes[2 * j], bytes[2 * j + 1]]);
                let val = (raw as f32 / 32767.5) - 1.0;
                out[blk as usize * 16 + j] = val;
                norm_sq += (val as f64) * (val as f64);
            }
        }
        let inv = 1.0 / norm_sq.sqrt().max(1e-9);
        for v in &mut out {
            *v = (*v as f64 * inv) as f32;
        }
        out
    }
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
