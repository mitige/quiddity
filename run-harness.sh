#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BIN="${ROOT_DIR}/target/release/haec-harness"

export HAEC_ROOT="${ROOT_DIR}"

# Prefer the verified Vast RSI package when installed. Callers can select any
# other discovered bf16_full checkpoint explicitly with HAEC_CHECKPOINT.
if [[ -z "${HAEC_CHECKPOINT:-}" && -d "${ROOT_DIR}/results/checkpoints/haec_v2_rsi_vast_verified" ]]; then
  export HAEC_CHECKPOINT="haec_v2_rsi_vast_verified"
fi

# Inside the root flake's dev shell when Nix is available; otherwise the caller's own
# environment must provide CUDA (LD_LIBRARY_PATH) and, for MoE experts, llama-server.
in_env() {
  if command -v nix >/dev/null 2>&1; then
    nix develop "${ROOT_DIR}" --command "$@"
  else
    "$@"
  fi
}

if [[ ! -x "${BIN}" || "${1:-}" == "--build" ]]; then
  if [[ "${1:-}" == "--build" ]]; then
    shift
  fi
  echo "building haec-harness (release)..."
  in_env cargo build --release --manifest-path "${ROOT_DIR}/Cargo.toml" -p haec-harness
fi

in_env "${BIN}" "$@"
