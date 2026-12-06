/// Bit-exact checkpoint serialization using safetensors + SHA-256 + ed25519 signature.
/// Per spec/containment-zero-escape.md L5 and adam's honesty discipline:
/// any byte tampering or missing/invalid signature refuses load (`verify_strict` on v2).
use anyhow::{Context, Result, anyhow};
use ed25519_dalek::{Signature, Signer, SigningKey, Verifier, VerifyingKey};
use half::bf16;
use marrow_cuda::CudaEnv;
use marrow_kernels::KernelBank;
use safetensors::{Dtype, SafeTensors, tensor::TensorView};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use crate::config::ModelConfig;
use crate::model::LoopedTransformer;
use crate::param::Param;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CheckpointManifest {
    pub mark: String,
    pub step: usize,
    pub stage: i32,
    pub config: ModelConfig,
    pub num_params: usize,
    pub safetensors_sha256: String,
    pub signature_hex: Option<String>,
    pub public_key_hex: Option<String>,
    /// Checkpoint format: `""`/`"f32_full"` (v1), `"bf16_full"` (v2 compact), `"bf16_adapter"` (v2 PEFT adapter-only).
    #[serde(default)]
    pub format: String,
    /// Optional SHA-256 of bundled `tokenizer.json` pinned inside manifest & signature.
    #[serde(default)]
    pub tokenizer_sha256: Option<String>,
    /// For `"bf16_adapter"`, SHA-256 of the base checkpoint this adapter belongs to.
    #[serde(default)]
    pub base_checkpoint_sha256: Option<String>,
}

/// Copies safetensors tensor bytes (native-endian, any alignment: mmap offsets need not be
/// 4-aligned) into an owned `Vec<T>`.
fn bytes_to_vec<T: bytemuck::Pod>(b: &[u8], dtype: &str) -> Result<Vec<T>> {
    if b.len() % size_of::<T>() != 0 {
        return Err(anyhow!("corrupt {dtype} tensor byte length {}", b.len()));
    }
    Ok(bytemuck::pod_collect_to_vec(b))
}

fn sha256_hex(bytes: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(bytes);
    hex::encode(h.finalize())
}

fn v2_signing_payload(
    format: &str,
    st_sha: &str,
    tok_sha: Option<&str>,
    base_sha: Option<&str>,
) -> String {
    format!(
        "{format}|{st_sha}|{}|{}",
        tok_sha.unwrap_or(""),
        base_sha.unwrap_or("")
    )
}

fn verify_ed25519_strict(vk: &VerifyingKey, payload: &[u8], sig_hex: Option<&str>) -> Result<()> {
    let sig_hex =
        sig_hex.ok_or_else(|| anyhow!("KS-7 INTEGRITY VIOLATION: unsigned checkpoint refused"))?;
    let sig_bytes = hex::decode(sig_hex)?;
    let sig_arr: [u8; 64] = sig_bytes
        .try_into()
        .map_err(|_| anyhow!("invalid ed25519 signature length"))?;
    let sig = Signature::from_bytes(&sig_arr);
    vk.verify_strict(payload, &sig)
        .map_err(|e| anyhow!("KS-7 INTEGRITY VIOLATION: invalid ed25519 signature (strict): {e}"))
}

/// Public (non-secret) Ed25519 verifying key of the founder that signs every released checkpoint.
///
/// Runtimes and verifiers only ever need this public key; the private signing key stays in
/// `results/founder_private/` and is read exclusively by offline signing commands in `marrow-cli`.
pub const FOUNDER_VERIFYING_KEY_HEX: &str =
    "8ce30edaeffa964ceef9b90fd3b72d9f7f6ad06a86d279a1cf8be947f540deb0";

/// Environment variable overriding [`FOUNDER_VERIFYING_KEY_HEX`] (64 hex chars), e.g. for forks
/// that re-sign checkpoints with their own key.
pub const FOUNDER_PUBKEY_ENV: &str = "QUIDDITY_FOUNDER_PUBKEY";

/// Parses a 32-byte Ed25519 verifying key from its 64-char hex encoding.
pub fn parse_verifying_key_hex(hex_str: &str) -> Result<VerifyingKey> {
    let bytes = hex::decode(hex_str.trim()).context("decoding ed25519 verifying key hex")?;
    let arr: [u8; 32] = bytes
        .try_into()
        .map_err(|b: Vec<u8>| anyhow!("ed25519 verifying key must be 32 bytes, got {}", b.len()))?;
    VerifyingKey::from_bytes(&arr).context("invalid ed25519 verifying key point")
}

/// Resolves the founder verifying key: `QUIDDITY_FOUNDER_PUBKEY` if set, else the embedded
/// [`FOUNDER_VERIFYING_KEY_HEX`]. A malformed override is an error, never a silent fallback.
pub fn founder_verifying_key() -> Result<VerifyingKey> {
    match std::env::var(FOUNDER_PUBKEY_ENV) {
        Ok(over) => parse_verifying_key_hex(&over)
            .with_context(|| format!("parsing {FOUNDER_PUBKEY_ENV} override")),
        Err(std::env::VarError::NotPresent) => parse_verifying_key_hex(FOUNDER_VERIFYING_KEY_HEX),
        Err(e) => Err(anyhow!("reading {FOUNDER_PUBKEY_ENV}: {e}")),
    }
}

enum OwnedTensorBlob {
    F32(Vec<usize>, Vec<f32>),
    Bf16(Vec<usize>, Vec<bf16>),
}

fn collect_compact_blobs(
    env: &CudaEnv,
    params: &[&Param],
) -> Result<(BTreeMap<String, OwnedTensorBlob>, usize)> {
    let mut host_blobs: BTreeMap<String, OwnedTensorBlob> = BTreeMap::new();
    let mut num_params = 0usize;
    for p in params {
        num_params += p.numel();
        let key = format!("w.{}", p.name);
        if p.shape.len() >= 2 {
            // 2D+ matrices stored compactly in BF16 (2 B/param)
            let bf_vec = if let Some(ref bf_dev) = p.data_bf16 {
                env.stream.clone_dtoh(bf_dev)?
            } else {
                let f_vec = env.stream.clone_dtoh(&p.data)?;
                f_vec.into_iter().map(bf16::from_f32).collect()
            };
            host_blobs.insert(key, OwnedTensorBlob::Bf16(p.shape.clone(), bf_vec));
        } else {
            // 1D norms/gates/biases (<0.1% total bytes) stay F32 for bit-exact BF16 forward reload
            let f_vec = env.stream.clone_dtoh(&p.data)?;
            host_blobs.insert(key, OwnedTensorBlob::F32(p.shape.clone(), f_vec));
        }
    }
    Ok((host_blobs, num_params))
}

fn serialize_blobs(host_blobs: &BTreeMap<String, OwnedTensorBlob>) -> Result<Vec<u8>> {
    let mut views: Vec<(String, TensorView<'_>)> = Vec::with_capacity(host_blobs.len());
    for (name, blob) in host_blobs {
        let view = match blob {
            OwnedTensorBlob::F32(shape, vals) => {
                TensorView::new(Dtype::F32, shape.clone(), bytemuck::cast_slice(vals))?
            }
            OwnedTensorBlob::Bf16(shape, vals) => {
                TensorView::new(Dtype::BF16, shape.clone(), bytemuck::cast_slice(vals))?
            }
        };
        views.push((name.clone(), view));
    }
    Ok(safetensors::serialize(views, None)?)
}

fn load_compact_tensors_into_params(
    env: &CudaEnv,
    kb: &KernelBank,
    st: &SafeTensors<'_>,
    params: &mut [&mut Param],
    use_bf16: bool,
) -> Result<()> {
    for p in params.iter_mut() {
        let key = format!("w.{}", p.name);
        let view = st
            .tensor(&key)
            .with_context(|| format!("missing tensor '{key}' in checkpoint"))?;
        if view.shape() != p.shape.as_slice() {
            return Err(anyhow!(
                "shape mismatch for '{key}': checkpoint {:?} vs model {:?}",
                view.shape(),
                p.shape
            ));
        }
        match view.dtype() {
            Dtype::BF16 => {
                let bf_vec = bytes_to_vec::<bf16>(view.data(), "bf16")?;
                let f_vec: Vec<f32> = bf_vec.iter().map(|v| v.to_f32()).collect();
                env.stream.memcpy_htod(&f_vec, &mut p.data)?;
                if use_bf16 || p.data_bf16.is_some() {
                    if let Some(ref mut bf_dev) = p.data_bf16 {
                        env.stream.memcpy_htod(&bf_vec, bf_dev)?;
                    } else {
                        p.data_bf16 = Some(env.stream.clone_htod(&bf_vec)?);
                    }
                }
            }
            Dtype::F32 => {
                let f_vec = bytes_to_vec::<f32>(view.data(), "f32")?;
                env.stream.memcpy_htod(&f_vec, &mut p.data)?;
                // Only update BF16 shadow if this tensor actually owns one (avoid allocating
                // unused BF16 shadows on 1D F32 RMSNorm/gate/bias tensors).
                if p.data_bf16.is_some() {
                    p.sync_bf16(env, kb)?;
                }
            }
            other => {
                return Err(anyhow!("unsupported tensor dtype {other:?} for '{key}'"));
            }
        }
    }
    Ok(())
}

/// Legacy v1 FP32 full checkpoint save (weights + AdamW m/v). Preserved 100% for backward compat.
pub fn save_checkpoint(
    env: &CudaEnv,
    params: &[&Param],
    config: &ModelConfig,
    step: usize,
    stage: i32,
    dir: impl AsRef<Path>,
    signing_key: Option<&SigningKey>,
) -> Result<CheckpointManifest> {
    let dir = dir.as_ref();
    fs::create_dir_all(dir)?;
    env.sync()?;

    let mut host_blobs: BTreeMap<String, (Vec<usize>, Vec<f32>)> = BTreeMap::new();
    let mut num_params = 0usize;
    for p in params {
        num_params += p.numel();
        let data = env.stream.clone_dtoh(&p.data)?;
        let m = if let Some(ref m_dev) = p.m {
            env.stream.clone_dtoh(m_dev)?
        } else {
            vec![0.0f32; p.numel()]
        };
        let v = if let Some(ref v_dev) = p.v {
            env.stream.clone_dtoh(v_dev)?
        } else {
            vec![0.0f32; p.numel()]
        };
        host_blobs.insert(format!("w.{}", p.name), (p.shape.clone(), data));
        host_blobs.insert(format!("m.{}", p.name), (p.shape.clone(), m));
        host_blobs.insert(format!("v.{}", p.name), (p.shape.clone(), v));
    }

    let mut views: Vec<(String, TensorView<'_>)> = Vec::with_capacity(host_blobs.len());
    for (name, (shape, vals)) in &host_blobs {
        let view = TensorView::new(Dtype::F32, shape.clone(), bytemuck::cast_slice(vals))?;
        views.push((name.clone(), view));
    }
    let st_bytes = safetensors::serialize(views, None)?;
    let st_path = dir.join("wmuu-haec.safetensors");
    fs::write(&st_path, &st_bytes)?;

    let sha_hex = sha256_hex(&st_bytes);

    let (signature_hex, public_key_hex) = if let Some(sk) = signing_key {
        let sig = sk.sign(sha_hex.as_bytes());
        let vk = sk.verifying_key();
        (
            Some(hex::encode(sig.to_bytes())),
            Some(hex::encode(vk.to_bytes())),
        )
    } else {
        (None, None)
    };

    let manifest = CheckpointManifest {
        mark: "WMUU".to_string(),
        step,
        stage,
        config: config.clone(),
        num_params,
        safetensors_sha256: sha_hex,
        signature_hex,
        public_key_hex,
        format: "f32_full".to_string(),
        tokenizer_sha256: None,
        base_checkpoint_sha256: None,
    };
    let manifest_path = dir.join("manifest.json");
    fs::write(&manifest_path, serde_json::to_string_pretty(&manifest)?)?;
    Ok(manifest)
}

/// Legacy v1 FP32 full checkpoint load. Preserved 100% for backward compat.
pub fn load_checkpoint(
    env: &CudaEnv,
    params: &mut [&mut Param],
    dir: impl AsRef<Path>,
    required_verifying_key: Option<&VerifyingKey>,
) -> Result<CheckpointManifest> {
    let dir = dir.as_ref();
    let manifest: CheckpointManifest =
        serde_json::from_str(&fs::read_to_string(dir.join("manifest.json"))?)
            .context("reading checkpoint manifest.json")?;
    let st_bytes =
        fs::read(dir.join("wmuu-haec.safetensors")).context("reading wmuu-haec.safetensors")?;

    // KS-7 integrity check: SHA-256 hash verification
    let actual_sha = sha256_hex(&st_bytes);
    if actual_sha != manifest.safetensors_sha256 {
        return Err(anyhow!(
            "KS-7 INTEGRITY VIOLATION: safetensors SHA-256 mismatch (expected {}, got {})",
            manifest.safetensors_sha256,
            actual_sha
        ));
    }

    // Optional ed25519 signature verification (mandatory for signed baselines/deltas)
    if let Some(vk) = required_verifying_key {
        let sig_hex = manifest
            .signature_hex
            .as_deref()
            .ok_or_else(|| anyhow!("KS-7 INTEGRITY VIOLATION: unsigned checkpoint refused"))?;
        let sig_bytes = hex::decode(sig_hex)?;
        let sig_arr: [u8; 64] = sig_bytes
            .try_into()
            .map_err(|_| anyhow!("invalid ed25519 signature length"))?;
        let sig = Signature::from_bytes(&sig_arr);
        vk.verify(actual_sha.as_bytes(), &sig)
            .map_err(|e| anyhow!("KS-7 INTEGRITY VIOLATION: invalid ed25519 signature: {e}"))?;
    }

    let st = SafeTensors::deserialize(&st_bytes)?;
    for p in params.iter_mut() {
        let w_view = st.tensor(&format!("w.{}", p.name))?;
        let m_view = st.tensor(&format!("m.{}", p.name))?;
        let v_view = st.tensor(&format!("v.{}", p.name))?;
        let w_vec = bytes_to_vec::<f32>(w_view.data(), "f32")?;
        let m_vec = bytes_to_vec::<f32>(m_view.data(), "f32")?;
        let v_vec = bytes_to_vec::<f32>(v_view.data(), "f32")?;
        env.stream.memcpy_htod(&w_vec, &mut p.data)?;
        if let Some(ref mut bf_dev) = p.data_bf16 {
            let bf_vec: Vec<bf16> = w_vec.iter().map(|&x| bf16::from_f32(x)).collect();
            env.stream.memcpy_htod(&bf_vec, bf_dev)?;
        }
        if let Some(ref mut m_dev) = p.m {
            env.stream.memcpy_htod(&m_vec, m_dev)?;
        }
        if let Some(ref mut v_dev) = p.v {
            env.stream.memcpy_htod(&v_vec, v_dev)?;
        }
    }
    env.sync()?;
    Ok(manifest)
}

/// Compact v2 BF16 checkpoint save (~2 B/param for matrices + F32 for tiny 1D norms/gates for bit-exact reload),
/// with optional bundled `tokenizer.json` pinned by SHA-256 and signed with ed25519.
#[allow(clippy::too_many_arguments)]
pub fn save_bf16_checkpoint(
    dir: impl AsRef<Path>,
    env: &CudaEnv,
    _kb: &KernelBank,
    model: &LoopedTransformer,
    step: usize,
    stage: i32,
    tokenizer_json_opt: Option<&str>,
    signing_key_opt: Option<&SigningKey>,
) -> Result<CheckpointManifest> {
    let dir = dir.as_ref();
    fs::create_dir_all(dir)?;
    env.sync()?;

    let params = model.all_params();
    let (host_blobs, num_params) = collect_compact_blobs(env, &params)?;
    let st_bytes = serialize_blobs(&host_blobs)?;
    fs::write(dir.join("model.bf16.safetensors"), &st_bytes)?;
    let st_sha = sha256_hex(&st_bytes);

    let tokenizer_sha256 = if let Some(tok_json) = tokenizer_json_opt {
        fs::write(dir.join("tokenizer.json"), tok_json.as_bytes())?;
        Some(sha256_hex(tok_json.as_bytes()))
    } else {
        None
    };

    let format = "bf16_full";
    let payload = v2_signing_payload(format, &st_sha, tokenizer_sha256.as_deref(), None);
    let (signature_hex, public_key_hex) = if let Some(sk) = signing_key_opt {
        let sig = sk.sign(payload.as_bytes());
        let vk = sk.verifying_key();
        (
            Some(hex::encode(sig.to_bytes())),
            Some(hex::encode(vk.to_bytes())),
        )
    } else {
        (None, None)
    };

    let manifest = CheckpointManifest {
        mark: "WMUU".to_string(),
        step,
        stage,
        config: model.cfg.clone(),
        num_params,
        safetensors_sha256: st_sha,
        signature_hex,
        public_key_hex,
        format: format.to_string(),
        tokenizer_sha256,
        base_checkpoint_sha256: None,
    };
    fs::write(
        dir.join("manifest.json"),
        serde_json::to_string_pretty(&manifest)?,
    )?;
    Ok(manifest)
}

/// Files of a v2 BF16 checkpoint whose integrity (and optionally signature) has been verified.
#[derive(Debug)]
pub struct VerifiedBf16Checkpoint {
    pub manifest: CheckpointManifest,
    pub safetensors_bytes: Vec<u8>,
    /// Bundled `tokenizer.json`, when the manifest pins one.
    pub tokenizer_json: Option<String>,
}

/// CPU-only verification of a v2 BF16 checkpoint directory: SHA-256 of `model.bf16.safetensors`
/// and of the bundled `tokenizer.json`, plus the ed25519 signature via `verify_strict` when
/// `verify_pk_opt` is provided (unsigned checkpoints are then refused).
pub fn verify_bf16_checkpoint(
    dir: impl AsRef<Path>,
    verify_pk_opt: Option<&VerifyingKey>,
) -> Result<VerifiedBf16Checkpoint> {
    let dir = dir.as_ref();
    let manifest: CheckpointManifest =
        serde_json::from_str(&fs::read_to_string(dir.join("manifest.json"))?)
            .context("reading bf16 checkpoint manifest.json")?;
    if manifest.format != "bf16_full" {
        return Err(anyhow!(
            "expected checkpoint format 'bf16_full', got '{}'",
            manifest.format
        ));
    }

    let st_bytes =
        fs::read(dir.join("model.bf16.safetensors")).context("reading model.bf16.safetensors")?;
    let actual_st_sha = sha256_hex(&st_bytes);
    if actual_st_sha != manifest.safetensors_sha256 {
        return Err(anyhow!(
            "KS-7 INTEGRITY VIOLATION: model.bf16.safetensors SHA-256 mismatch (expected {}, got {})",
            manifest.safetensors_sha256,
            actual_st_sha
        ));
    }

    let tokenizer_opt = if let Some(ref expected_tok_sha) = manifest.tokenizer_sha256 {
        let tok_bytes =
            fs::read(dir.join("tokenizer.json")).context("reading bundled tokenizer.json")?;
        let actual_tok_sha = sha256_hex(&tok_bytes);
        if &actual_tok_sha != expected_tok_sha {
            return Err(anyhow!(
                "KS-7 INTEGRITY VIOLATION: tokenizer.json SHA-256 mismatch (expected {}, got {})",
                expected_tok_sha,
                actual_tok_sha
            ));
        }
        Some(String::from_utf8(tok_bytes).context("decoding bundled tokenizer.json as UTF-8")?)
    } else {
        None
    };

    if let Some(vk) = verify_pk_opt {
        let payload = v2_signing_payload(
            &manifest.format,
            &actual_st_sha,
            manifest.tokenizer_sha256.as_deref(),
            manifest.base_checkpoint_sha256.as_deref(),
        );
        verify_ed25519_strict(vk, payload.as_bytes(), manifest.signature_hex.as_deref())?;
    }

    Ok(VerifiedBf16Checkpoint {
        manifest,
        safetensors_bytes: st_bytes,
        tokenizer_json: tokenizer_opt,
    })
}

/// Load a v2 BF16 checkpoint onto the GPU after [`verify_bf16_checkpoint`] succeeds.
pub fn load_bf16_checkpoint(
    dir: impl AsRef<Path>,
    env: &CudaEnv,
    kb: &KernelBank,
    verify_pk_opt: Option<&VerifyingKey>,
) -> Result<(LoopedTransformer, CheckpointManifest, Option<String>)> {
    let VerifiedBf16Checkpoint {
        manifest,
        safetensors_bytes: st_bytes,
        tokenizer_json: tokenizer_opt,
    } = verify_bf16_checkpoint(dir, verify_pk_opt)?;

    let mut model = LoopedTransformer::new(env, manifest.config.clone(), 0)?;
    let st = SafeTensors::deserialize(&st_bytes)?;
    let use_bf16 = model.cfg.use_bf16;
    {
        let mut params = model.all_params_mut();
        load_compact_tensors_into_params(env, kb, &st, &mut params, use_bf16)?;
    }
    model.step = manifest.step;
    env.sync()?;
    Ok((model, manifest, tokenizer_opt))
}

/// Save a compact adapter-only BF16 checkpoint containing ONLY PEFT adapter weights
/// (`pass_loras`, `task_lora`, `read_gates`, `write_gate`, `msg_norm_a/b`, and layer/final norms),
/// pinning `base_checkpoint_sha256` inside manifest & ed25519 signature.
#[allow(clippy::too_many_arguments)]
pub fn save_adapter_checkpoint(
    dir: impl AsRef<Path>,
    env: &CudaEnv,
    _kb: &KernelBank,
    model: &LoopedTransformer,
    step: usize,
    stage: i32,
    base_checkpoint_sha256: &str,
    signing_key_opt: Option<&SigningKey>,
) -> Result<CheckpointManifest> {
    let dir = dir.as_ref();
    fs::create_dir_all(dir)?;
    env.sync()?;

    let params = model.adapter_params();
    let (host_blobs, num_params) = collect_compact_blobs(env, &params)?;
    let st_bytes = serialize_blobs(&host_blobs)?;
    fs::write(dir.join("adapter.bf16.safetensors"), &st_bytes)?;
    let st_sha = sha256_hex(&st_bytes);

    let format = "bf16_adapter";
    let payload = v2_signing_payload(format, &st_sha, None, Some(base_checkpoint_sha256));
    let (signature_hex, public_key_hex) = if let Some(sk) = signing_key_opt {
        let sig = sk.sign(payload.as_bytes());
        let vk = sk.verifying_key();
        (
            Some(hex::encode(sig.to_bytes())),
            Some(hex::encode(vk.to_bytes())),
        )
    } else {
        (None, None)
    };

    let manifest = CheckpointManifest {
        mark: "WMUU".to_string(),
        step,
        stage,
        config: model.cfg.clone(),
        num_params,
        safetensors_sha256: st_sha,
        signature_hex,
        public_key_hex,
        format: format.to_string(),
        tokenizer_sha256: None,
        base_checkpoint_sha256: Some(base_checkpoint_sha256.to_string()),
    };
    fs::write(
        dir.join("manifest.json"),
        serde_json::to_string_pretty(&manifest)?,
    )?;
    Ok(manifest)
}

/// Load a compact adapter-only BF16 checkpoint into an existing base `LoopedTransformer`,
/// verifying SHA-256, pinned `base_checkpoint_sha256`, and ed25519 `verify_strict`.
pub fn load_adapter_checkpoint(
    dir: impl AsRef<Path>,
    env: &CudaEnv,
    kb: &KernelBank,
    model: &mut LoopedTransformer,
    expected_base_sha256: Option<&str>,
    verify_pk_opt: Option<&VerifyingKey>,
) -> Result<CheckpointManifest> {
    let dir = dir.as_ref();
    let manifest: CheckpointManifest =
        serde_json::from_str(&fs::read_to_string(dir.join("manifest.json"))?)
            .context("reading adapter checkpoint manifest.json")?;
    if manifest.format != "bf16_adapter" {
        return Err(anyhow!(
            "expected checkpoint format 'bf16_adapter', got '{}'",
            manifest.format
        ));
    }
    if let Some(expected_base) = expected_base_sha256 {
        if manifest.base_checkpoint_sha256.as_deref() != Some(expected_base) {
            return Err(anyhow!(
                "KS-7 INTEGRITY VIOLATION: adapter base_checkpoint_sha256 mismatch (expected {}, got {:?})",
                expected_base,
                manifest.base_checkpoint_sha256
            ));
        }
    }

    let st_bytes = fs::read(dir.join("adapter.bf16.safetensors"))
        .context("reading adapter.bf16.safetensors")?;
    let actual_st_sha = sha256_hex(&st_bytes);
    if actual_st_sha != manifest.safetensors_sha256 {
        return Err(anyhow!(
            "KS-7 INTEGRITY VIOLATION: adapter.bf16.safetensors SHA-256 mismatch (expected {}, got {})",
            manifest.safetensors_sha256,
            actual_st_sha
        ));
    }

    if let Some(vk) = verify_pk_opt {
        let payload = v2_signing_payload(
            &manifest.format,
            &actual_st_sha,
            manifest.tokenizer_sha256.as_deref(),
            manifest.base_checkpoint_sha256.as_deref(),
        );
        verify_ed25519_strict(vk, payload.as_bytes(), manifest.signature_hex.as_deref())?;
    }

    let st = SafeTensors::deserialize(&st_bytes)?;
    let use_bf16 = model.cfg.use_bf16;
    {
        let mut params = model.adapter_params_mut();
        load_compact_tensors_into_params(env, kb, &st, &mut params, use_bf16)?;
    }
    model.step = manifest.step;
    env.sync()?;
    Ok(manifest)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn m6_final_dir() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../../results/checkpoints/haec_v2_m6_final")
    }

    #[test]
    fn tensor_bytes_round_trip_at_any_alignment() {
        let f = [1.5f32, -0.0, f32::MAX, 3.25e-7];
        let b = [
            bf16::from_f32(1.5),
            bf16::from_f32(-2.0),
            bf16::MIN_POSITIVE,
        ];
        // Shift by one byte so the source is misaligned for f32/bf16 reads.
        let mut shifted = vec![0u8];
        shifted.extend_from_slice(bytemuck::cast_slice(&f));
        assert_eq!(bytes_to_vec::<f32>(&shifted[1..], "f32").unwrap(), f);
        shifted.truncate(1);
        shifted.extend_from_slice(bytemuck::cast_slice(&b));
        assert_eq!(bytes_to_vec::<bf16>(&shifted[1..], "bf16").unwrap(), b);

        let err = bytes_to_vec::<f32>(&[0; 6], "f32").unwrap_err().to_string();
        assert!(err.contains("corrupt f32 tensor byte length 6"), "{err}");
        assert!(bytes_to_vec::<bf16>(&[0; 3], "bf16").is_err());
    }

    #[test]
    fn embedded_founder_key_parses_and_matches_signed_manifests() {
        let vk = parse_verifying_key_hex(FOUNDER_VERIFYING_KEY_HEX).expect("embedded key");
        let manifest: CheckpointManifest = serde_json::from_str(
            &fs::read_to_string(m6_final_dir().join("manifest.json")).expect("m6 manifest"),
        )
        .expect("parse m6 manifest");
        assert_eq!(
            manifest.public_key_hex.as_deref(),
            Some(hex::encode(vk.as_bytes()).as_str())
        );
    }

    #[test]
    fn rejects_malformed_verifying_keys() {
        assert!(parse_verifying_key_hex("zz").is_err());
        assert!(parse_verifying_key_hex(&"ab".repeat(31)).is_err());
    }

    #[test]
    fn m6_final_signature_verifies_with_founder_public_key_only() {
        let vk = parse_verifying_key_hex(FOUNDER_VERIFYING_KEY_HEX).unwrap();
        let verified =
            verify_bf16_checkpoint(m6_final_dir(), Some(&vk)).expect("m6_final verifies");
        assert_eq!(verified.manifest.format, "bf16_full");
        assert!(verified.tokenizer_json.is_some());
    }

    #[test]
    fn wrong_key_or_tampered_signature_is_refused() {
        let src = m6_final_dir();
        let tmp = std::env::temp_dir().join(format!("marrow_nn_sigtest_{}", std::process::id()));
        fs::create_dir_all(&tmp).unwrap();
        for f in ["model.bf16.safetensors", "tokenizer.json"] {
            std::os::unix::fs::symlink(src.join(f), tmp.join(f)).unwrap();
        }
        let mut manifest: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(src.join("manifest.json")).unwrap()).unwrap();

        // A different (valid) key must not verify the founder's signature.
        let other = SigningKey::from_bytes(&[7u8; 32]).verifying_key();
        fs::write(tmp.join("manifest.json"), manifest.to_string()).unwrap();
        let wrong_key = verify_bf16_checkpoint(&tmp, Some(&other));

        // A one-nibble flip in the signature must be refused under the founder key.
        let sig = manifest["signature_hex"].as_str().unwrap().to_string();
        let flipped = if sig.starts_with('0') { "1" } else { "0" };
        manifest["signature_hex"] = serde_json::Value::String(format!("{flipped}{}", &sig[1..]));
        fs::write(tmp.join("manifest.json"), manifest.to_string()).unwrap();
        let founder = parse_verifying_key_hex(FOUNDER_VERIFYING_KEY_HEX).unwrap();
        let tampered = verify_bf16_checkpoint(&tmp, Some(&founder));

        // Unsigned checkpoints are refused whenever a key is supplied.
        manifest["signature_hex"] = serde_json::Value::Null;
        fs::write(tmp.join("manifest.json"), manifest.to_string()).unwrap();
        let unsigned = verify_bf16_checkpoint(&tmp, Some(&founder));

        fs::remove_dir_all(&tmp).unwrap();
        assert!(wrong_key.is_err(), "foreign key must not verify");
        assert!(tampered.is_err(), "tampered signature must be refused");
        assert!(unsigned.is_err(), "unsigned checkpoint must be refused");
    }
}
