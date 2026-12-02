#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HARNESS_DIR="${ROOT_DIR}/harness"
BIN="${HARNESS_DIR}/target/release/haec-harness"

export HAEC_ROOT="${ROOT_DIR}"

if [[ ! -x "${BIN}" || "${1:-}" == "--build" ]]; then
  if [[ "${1:-}" == "--build" ]]; then
    shift
  fi
  echo "building haec-harness (release)..."
  nix develop "${HARNESS_DIR}" --command bash -lc "cd \"${HARNESS_DIR}\" && cargo build --release"
fi

exec nix develop "${HARNESS_DIR}" --command "${BIN}" "$@"
