#!/usr/bin/env bash
# Build allowlisted Quiddity binary and model archives from a clean tagged source tree.
set -euo pipefail

VERSION=${1:-v1.1.0}
if [[ ! "$VERSION" =~ ^[A-Za-z0-9._-]+$ ]] || [[ "$VERSION" == *".."* ]]; then
  echo "[ERROR] Invalid release version '$VERSION' (must match ^[A-Za-z0-9._-]+$ without '..')." >&2
  exit 2
fi
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
OUT="$ROOT/release"
BUNDLE="quiddity-${VERSION}-x86_64-nixos"
MODEL_BUNDLE="quiddity-${VERSION}-haec_v2_rsi_vast_verified"
STAGE="$OUT/$BUNDLE"
MODEL_STAGE="$OUT/$MODEL_BUNDLE"
# Reproduce the release alias from the tracked, byte-identical signed checkpoint;
# no ignored operator-local directory or prior model download is required.
CKPT="$ROOT/results/checkpoints/haec_v2_m6_final"
TARGET_DIR=${CARGO_TARGET_DIR:-$ROOT/target}

cd "$ROOT"
git diff --quiet
git diff --cached --quiet
if [[ -n "$(git ls-files --others --exclude-standard)" ]]; then
  echo "[ERROR] Untracked files present in working tree; commit, ignore, or remove them first." >&2
  exit 1
fi
for f in manifest.json model.bf16.safetensors tokenizer.json; do
  test -f "$CKPT/$f"
done
test "$(sha256sum "$CKPT/model.bf16.safetensors" | awk '{print $1}')" = \
  b38c3fcadfca4a080a485f4acc4ba4cee26bf203463a7cbaed967fe62ab41213
test "$(sha256sum "$CKPT/tokenizer.json" | awk '{print $1}')" = \
  39b4ce7a2bdaec0f845b9db241ab00998aded0f8aa30e039c86f3657027d39d9

nix develop . --command \
  cargo build --locked --release -p marrow-cli -p cradle -p haec-harness
for f in marrow haec-harness cradle-test; do
  test -x "$TARGET_DIR/release/$f"
done

# Resolved targets are confined below this repository's generated release directory.
mkdir -p "$OUT"
[[ "$STAGE" == "$OUT/quiddity-"* ]]
[[ "$MODEL_STAGE" == "$OUT/quiddity-"* ]]
rm -rf -- "$STAGE" "$MODEL_STAGE"
mkdir -p \
  "$STAGE/bin" "$STAGE/config" "$STAGE/data" "$STAGE/docs" \
  "$STAGE/models" "$STAGE/results/checkpoints" "$STAGE/results/haec_std_crate" \
  "$STAGE/scripts" "$MODEL_STAGE/docs"

# Explicit allowlist: never recursively archive the working tree or results/.
install -m755 "$TARGET_DIR/release/marrow" "$TARGET_DIR/release/haec-harness" \
  "$TARGET_DIR/release/cradle-test" "$STAGE/bin/"
install -m644 flake.nix flake.lock Cargo.toml Cargo.lock deny.toml README.md "$STAGE/"
cp -a config/moe.toml "$STAGE/config/"
cp -a data/local_rust_kb.jsonl "$STAGE/data/"
cp -a results/haec_std_crate/. "$STAGE/results/haec_std_crate/"
cp -a "$CKPT" "$STAGE/results/checkpoints/haec_v2_rsi_vast_verified"
install -m755 scripts/fetch-models.sh "$STAGE/scripts/"
install -m644 models/README.md "$STAGE/models/"
cp -a docs/HARNESS.md docs/MODELS.md docs/RSI_VAST_2026-12-06.md docs/RELEASE_v1.1.0.md \
  "$STAGE/docs/"

cat >"$STAGE/launch.sh" <<'LAUNCHER'
#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
case "${0##*/}" in
  run-harness.sh) BIN=haec-harness ;;
  run-marrow.sh) BIN=marrow ;;
  run-cradle-test.sh) BIN=cradle-test ;;
  *) echo "invoke through run-harness.sh, run-marrow.sh, or run-cradle-test.sh" >&2; exit 2 ;;
esac
command -v nix >/dev/null 2>&1 || {
  echo "Nix is required to materialize the pinned runtime; see docs/RELEASE_v1.1.0.md" >&2
  exit 1
}
# The flake materializes the same interpreter and dlopen dependencies used for
# the build. NVIDIA driver libraries remain a host prerequisite.
exec nix develop "$ROOT" --command bash -lc '
  export QUIDDITY_ROOT="$1" HAEC_ROOT="$1"
  export HAEC_CHECKPOINT="${HAEC_CHECKPOINT:-haec_v2_rsi_vast_verified}"
  shift
  exec "$@"
' _ "$ROOT" "$ROOT/bin/$BIN" "$@"
LAUNCHER
chmod 755 "$STAGE/launch.sh"
for name in run-harness.sh run-marrow.sh run-cradle-test.sh; do
  ln -s launch.sh "$STAGE/$name"
done

cat >"$STAGE/BUILD_INFO.txt" <<INFO
version=$VERSION
git_commit=$(git rev-parse HEAD)
llama_cpp=build 12973, commit 59b716523f1ba73be12a9f0f51eb4c072b7fa523 (official Vulkan archive)
rust=$(nix develop . --command rustc --version)
runtime=NixOS x86_64; launch through run-harness.sh/run-marrow.sh/run-cradle-test.sh
portability=Nix + compatible NVIDIA driver required; not a static distribution-independent binary
external_models=Use scripts/fetch-models.sh; GGUFs and rejected RSI candidates are not bundled
INFO

cp -a "$CKPT" "$MODEL_STAGE/haec_v2_rsi_vast_verified"
cp -a docs/RSI_VAST_2026-12-06.md "$MODEL_STAGE/docs/"
cat >"$MODEL_STAGE/README.md" <<'MODELREADME'
# Verified Quiddity native checkpoint

`haec_v2_rsi_vast_verified` is the signed 40,610,305-parameter BF16 fallback selected after the 2026-12-06 Vast RSI run. No experimental candidate passed the acceptance gates; this package is byte-identical to `haec_v2_m6_final` and is not a claimed new capability tier.

Files:

- `haec_v2_rsi_vast_verified/manifest.json`
- `haec_v2_rsi_vast_verified/model.bf16.safetensors`
- `haec_v2_rsi_vast_verified/tokenizer.json`

Expected model SHA-256: `b38c3fcadfca4a080a485f4acc4ba4cee26bf203463a7cbaed967fe62ab41213`
Expected tokenizer SHA-256: `39b4ce7a2bdaec0f845b9db241ab00998aded0f8aa30e039c86f3657027d39d9`

The local Ed25519 signature and final remote/local backup hashes were verified. See `docs/RSI_VAST_2026-12-06.md` for measurements and audit limits.
MODELREADME

# Checksums cover every regular file in each archive; symlinks are launch aliases.
checksum_tree() {
  local dir=$1
  (cd "$dir" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum >SHA256SUMS)
}
checksum_tree "$STAGE"
checksum_tree "$MODEL_STAGE"

export SOURCE_DATE_EPOCH=$(git log -1 --format=%ct)
tar --sort=name --mtime="@$SOURCE_DATE_EPOCH" --owner=0 --group=0 --numeric-owner \
  -C "$OUT" -czf "$OUT/$BUNDLE.tar.gz" "$BUNDLE"
tar --sort=name --mtime="@$SOURCE_DATE_EPOCH" --owner=0 --group=0 --numeric-owner \
  -C "$OUT" -czf "$OUT/$MODEL_BUNDLE.tar.gz" "$MODEL_BUNDLE"
(cd "$OUT" && sha256sum "$BUNDLE.tar.gz" "$MODEL_BUNDLE.tar.gz" >SHA256SUMS)
printf 'Created:\n%s\n%s\n%s\n' \
  "$OUT/$BUNDLE.tar.gz" "$OUT/$MODEL_BUNDLE.tar.gz" "$OUT/SHA256SUMS"
