#!/usr/bin/env bash
set -Eeuo pipefail

# Fetch and SHA-256 verify external GGUF expert models (Hugging Face) and/or
# historical custom haec checkpoints (private GitHub Release on mitige/quiddity).
#
# Usage:
#   ./scripts/fetch-models.sh --gguf          # Download stable Qwen3.8-4B & 9B GGUFs (~8.0 GiB)
#   ./scripts/fetch-models.sh --qwen4-preview # Download optional Qwen4-9B-Preview (~3.05 GiB)
#   ./scripts/fetch-models.sh --checkpoints   # Download 10 historical .safetensors (~1.375 GiB) via gh
#   ./scripts/fetch-models.sh --all           # Download both GGUFs and historical checkpoints
#   ./scripts/fetch-models.sh --verify        # Verify SHA-256 of all locally present weights

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPO="${QUIDDITY_GH_REPO:-mitige/quiddity}"
RELEASE_TAG="${QUIDDITY_RELEASE_TAG:-v0.1.0-checkpoints}"

# Format: "relative_path|sha256|url"
GGUF_SPECS=(
  "models/Qwen3.8-4B-Q4_K_M.gguf|dec96e8cf2e11b613bb46513dec485377f9ca5a351e71712ee0e244f287c6790|https://huggingface.co/empero-ai/Qwen3.8-4B-Distill-GGUF/resolve/main/Qwen3.8-4B-Q4_K_M.gguf"
  "models/Qwen3.8-9B-Q4_K_M.gguf|df13d66021cef676f82be74053220fd75af6bf2a6a7fb77f5222ab9e50744a7a|https://huggingface.co/empero-ai/Qwen3.8-9B-Distill-GGUF/resolve/main/Qwen3.8-9B-Q4_K_M.gguf"
)

# Experimental opt-in preview; fetched only with --qwen4-preview (or verified if present).
QWEN4_GGUF_SPEC=(
  "models/Qwen4-9B-Preview.gguf|56f1e966d69d2a57fc72c82b6246a3e7f6630d195622f639340c00d67c1baf63|https://huggingface.co/AGofficial/Qwen4-9b-Preview/resolve/main/Qwen4-9B-Preview.gguf"
)

# Format: "relative_path|sha256|release_asset_name"
CHECKPOINT_SPECS=(
  "results/checkpoints/haec_v2_m6_final/model.bf16.safetensors|b38c3fcadfca4a080a485f4acc4ba4cee26bf203463a7cbaed967fe62ab41213|IN_GIT"
  "results/checkpoints/haec_v2_n03_init/model.bf16.safetensors|ab281b6f7ce0606d7910d293cdc878f6e4231811b010ce1ebe19d9df0f17831b|haec_v2_n03_init__model.bf16.safetensors"
  "results/checkpoints/haec_v2_m2_english/model.bf16.safetensors|1c03cd2889090a0d810677a589838437476a6e612ef6a9cd2d98e8a971bce425|haec_v2_m2_english__model.bf16.safetensors"
  "results/checkpoints/haec_v2_m2_english_adapter/adapter.bf16.safetensors|908405af191b0558753854e6cf64e53b36ef60a6f23eda607244650ef3a31b87|haec_v2_m2_english_adapter__adapter.bf16.safetensors"
  "results/checkpoints/haec_v2_m3_rust/model.bf16.safetensors|fa78db255739c14839fccc30949b794096f8d252fc83ae97e69287e915ac484c|haec_v2_m3_rust__model.bf16.safetensors"
  "results/checkpoints/haec_v2_m3_rust_adapter/adapter.bf16.safetensors|6e1cab132bf268bc682bcbe7c0f8253dbddbb2c15aa85c3ef8bf9aed0d6b03fb|haec_v2_m3_rust_adapter__adapter.bf16.safetensors"
  "results/checkpoints/haec_v2_m4_weaned/model.bf16.safetensors|b38c3fcadfca4a080a485f4acc4ba4cee26bf203463a7cbaed967fe62ab41213|haec_v2_m4_weaned__model.bf16.safetensors"
  "results/checkpoints/haec_v2_m4_weaned_adapter/adapter.bf16.safetensors|606ccb91c755ed8a54143551d009d2c1e2d2dd76d39c9fc307ab619198dece7b|haec_v2_m4_weaned_adapter__adapter.bf16.safetensors"
  "results/checkpoints/g2_pre_dusk_s2001/wmuu-haec.safetensors|a29e42df25c901e9096aade3672ee4c1fcd2ba511fc279892786d777dd55b2c7|g2_pre_dusk_s2001__wmuu-haec.safetensors"
  "results/checkpoints/g_minus_1_baseline/wmuu-haec.safetensors|cd11ac2f12cfc44812183c0eae362b1fb14c8f1ff393f86566966b2cf84d7519|g_minus_1_baseline__wmuu-haec.safetensors"
  "results/checkpoints/r03_sanity/wmuu-haec.safetensors|2e009bcb95581245d1d80bd769a342312f53c972a1d321e53f47985c576388c4|r03_sanity__wmuu-haec.safetensors"
)

verify_sha256() {
  local file="$1"
  local expected="$2"
  local actual
  actual="$(sha256sum "$file" | awk '{print $1}')"
  if [[ "$actual" != "$expected" ]]; then
    echo "[ERROR] SHA-256 mismatch for $file" >&2
    echo "  expected: $expected" >&2
    echo "  actual:   $actual" >&2
    return 1
  fi
  echo "[OK] SHA-256 verified: ${file#"$ROOT_DIR"/}"
}

fetch_specs() {
  command -v curl >/dev/null 2>&1 || { echo "[ERROR] curl is required." >&2; exit 1; }
  mkdir -p "$ROOT_DIR/models"
  for spec in "$@"; do
    IFS='|' read -r rel sha url <<<"$spec"
    local dst="$ROOT_DIR/$rel"
    if [[ -f "$dst" ]]; then
      echo "[SKIP] Exists: $rel (verifying checksum...)"
      verify_sha256 "$dst" "$sha"
      continue
    fi
    echo "[FETCH] $rel <- $url"
    curl -fL --retry 3 --retry-delay 3 -C - -o "${dst}.part" "$url"
    if ! verify_sha256 "${dst}.part" "$sha"; then
      echo "[WARN] Removing corrupt partial download ${dst}.part so next retry starts clean." >&2
      rm -f "${dst}.part"
      return 1
    fi
    mv "${dst}.part" "$dst"
  done
}

fetch_gguf() {
  fetch_specs "${GGUF_SPECS[@]}"
}

fetch_qwen4_preview() {
  fetch_specs "${QWEN4_GGUF_SPEC[@]}"
}

fetch_checkpoints() {
  command -v gh >/dev/null 2>&1 || {
    echo "[ERROR] GitHub CLI ('gh') is required to download private Release assets from $REPO." >&2
    echo "        Install/run via: nix-shell -p gh --run 'gh auth login && ./scripts/fetch-models.sh --checkpoints'" >&2
    exit 1
  }
  local tmp_dir
  tmp_dir="$(mktemp -d)"
  trap 'rm -rf "$tmp_dir"' RETURN

  for spec in "${CHECKPOINT_SPECS[@]}"; do
    IFS='|' read -r rel sha asset <<<"$spec"
    local dst="$ROOT_DIR/$rel"
    if [[ "$asset" == "IN_GIT" ]]; then
      if [[ -f "$dst" ]]; then
        verify_sha256 "$dst" "$sha"
      else
        echo "[WARN] Active checkpoint missing: $rel (should be tracked in Git)" >&2
      fi
      continue
    fi
    if [[ -f "$dst" ]]; then
      echo "[SKIP] Exists: $rel (verifying checksum...)"
      verify_sha256 "$dst" "$sha"
      continue
    fi
    mkdir -p "$(dirname "$dst")"
    echo "[FETCH] $rel <- release $REPO@$RELEASE_TAG ($asset)"
    gh release download "$RELEASE_TAG" -R "$REPO" -p "$asset" -D "$tmp_dir" --clobber
    verify_sha256 "$tmp_dir/$asset" "$sha"
    mv "$tmp_dir/$asset" "$dst"
  done
}

verify_all_present() {
  local checked=0
  for spec in "${GGUF_SPECS[@]}" "${QWEN4_GGUF_SPEC[@]}" "${CHECKPOINT_SPECS[@]}"; do
    IFS='|' read -r rel sha _ <<<"$spec"
    local dst="$ROOT_DIR/$rel"
    if [[ -f "$dst" ]]; then
      verify_sha256 "$dst" "$sha"
      checked=$((checked + 1))
    else
      echo "[MISS] Not downloaded: $rel"
    fi
  done
  echo "Verified $checked local model/checkpoint files."
}

usage() {
  cat <<'EOF'
Usage: ./scripts/fetch-models.sh [--gguf | --qwen4-preview | --checkpoints | --all | --verify]

Options:
  --gguf          Download & SHA-256 verify stable Qwen3.8-4B + Qwen3.8-9B GGUFs (~8.0 GiB)
  --qwen4-preview Download experimental Qwen4-9B-Preview GGUF (~3.05 GiB); opt in with HAEC_DEEP_MODEL
  --checkpoints   Download & SHA-256 verify all 10 historical custom checkpoints from GitHub Release (~1.375 GiB)
  --all           Download stable GGUFs and historical custom checkpoints (not the Qwen4 preview)
  --verify        Verify SHA-256 checksums of all locally present models & checkpoints
EOF
}

if [[ $# -eq 0 ]]; then
  usage
  exit 1
fi

for arg in "$@"; do
  case "$arg" in
    --gguf) fetch_gguf ;;
    --qwen4-preview) fetch_qwen4_preview ;;
    --checkpoints) fetch_checkpoints ;;
    --all) fetch_gguf; fetch_checkpoints ;;
    --verify) verify_all_present ;;
    -h|--help) usage ;;
    *) echo "Unknown option: $arg" >&2; usage; exit 1 ;;
  esac
done
