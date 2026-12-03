//! Founder ed25519 signing key loader.

use std::fs::{self};
use std::path::Path;

use anyhow::{Context, Result, bail};
use ed25519_dalek::SigningKey;

/// Loads the founder's ed25519 signing key from `results/founder_private/founder_ed25519.hex`
/// under `repo_root` (also checking `repo_root.parent()` if `repo_root` points to `marrow/`).
pub fn load_founder_signing_key(repo_root: &Path) -> Result<SigningKey> {
    let direct = repo_root.join("results/founder_private/founder_ed25519.hex");
    let key_path = if direct.exists() {
        direct
    } else if let Some(parent_candidate) = repo_root
        .parent()
        .map(|p| p.join("results/founder_private/founder_ed25519.hex"))
        .filter(|p| p.exists())
    {
        parent_candidate
    } else {
        bail!(
            "founder signing key not found at {} (nor parent directory)",
            direct.display()
        );
    };

    let hex_str = fs::read_to_string(&key_path)
        .with_context(|| format!("failed to read founder key {}", key_path.display()))?;
    let bytes = hex::decode(hex_str.trim())
        .with_context(|| format!("invalid hex in founder key {}", key_path.display()))?;
    if bytes.len() != 32 {
        bail!(
            "founder key {} has {} bytes, expected 32",
            key_path.display(),
            bytes.len()
        );
    }
    let mut arr = [0u8; 32];
    arr.copy_from_slice(&bytes);
    Ok(SigningKey::from_bytes(&arr))
}
