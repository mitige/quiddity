#!/usr/bin/env bash
# Reproducible offline English pretraining, SFT, and held-out BLiMP corpus preparation
# for quiddity Phase III (strictly decontaminated against FrozenEnglishSuite 210,
# FrozenRustOodSuite 120, and BLiMP minimal pairs — Founder Axiom A7).
#
# Output paths (all gitignored):
#   data/raw_corpora/english_pretrain_mix.jsonl
#   data/raw_corpora/english_sft_smoltalk.jsonl
#   data/raw_corpora/eval_blimp/blimp_pairs.jsonl   (EVAL ONLY — NEVER TRAIN ON THIS)
#   data/shards/en_v3_train.qshard
#   data/shards/en_v3_val.qshard
#   data/shards/en_v3_shards.meta.json
#   results/checkpoints/haec_v3_tokenizer.json      (V=8192 English+Rust v2 BPE)
set -Eeuo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RAW_DIR="${RAW_DIR:-$ROOT/data/raw_corpora}"
SHARD_DIR="${SHARD_DIR:-$ROOT/data/shards}"
MARROW_BIN="${MARROW_BIN:-$ROOT/target/release/marrow}"
TOK_V2="${TOK_V2:-$ROOT/results/checkpoints/haec_v2_tokenizer.json}"
TOK_V3="${TOK_V3:-$ROOT/results/checkpoints/haec_v3_tokenizer.json}"
TARGET_VOCAB="${TARGET_VOCAB:-8192}"
TOK_SAMPLE_DOCS="${TOK_SAMPLE_DOCS:-20000}"
SKIP_DOWNLOAD="${SKIP_DOWNLOAD:-0}"
CLIMBMIX_SHARDS="${CLIMBMIX_SHARDS:-3}"   # Increase (e.g. 20..80) on Vast.ai for 2B-10B+ tokens!
COSMO_SHARDS="${COSMO_SHARDS:-1}"         # Increase (e.g. 4..10) on Vast.ai

mkdir -p "$RAW_DIR/eval_blimp" "$SHARD_DIR"

fetch_if_missing() {
  local url="$1"
  local dst="$2"
  if [[ -s "$dst" ]]; then
    echo "[corpus] already exists: $dst"
    return 0
  fi
  local tmp="${dst}.part"
  rm -f "$tmp"
  echo "[corpus] downloading $(basename "$dst")..."
  curl -fL --retry 3 --retry-delay 2 -o "$tmp" "$url"
  mv -f "$tmp" "$dst"
}

if [[ "$SKIP_DOWNLOAD" != "1" ]]; then
  # 1. karpathy/climbmix-400b-shuffle (MIT) — high-density clustered web/educational English
  for ((i = 0; i < CLIMBMIX_SHARDS; i++)); do
    idx="$(printf "%05d" "$i")"
    fetch_if_missing \
      "https://huggingface.co/datasets/karpathy/climbmix-400b-shuffle/resolve/main/shard_${idx}.parquet" \
      "$RAW_DIR/climbmix_${idx}.parquet"
  done

  # 2. HuggingFaceTB/smollm-corpus cosmopedia-v2 (ODC-BY) — synthetic textbooks & explanations
  for ((i = 0; i < COSMO_SHARDS; i++)); do
    idx="$(printf "%05d" "$i")"
    fetch_if_missing \
      "https://huggingface.co/datasets/HuggingFaceTB/smollm-corpus/resolve/main/cosmopedia-v2/train-${idx}-of-00104.parquet" \
      "$RAW_DIR/cosmopedia_v2_${idx}.parquet"
  done

  # 3. roneneldan/TinyStories (CDLA-Sharing-1.0) — clean grammatical narrative English
  fetch_if_missing \
    "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/data/train-00000-of-00004-2d5a1467fff1081b.parquet" \
    "$RAW_DIR/tinystories_00000.parquet"

  # 4. HuggingFaceTB/smoltalk — everyday conversations, register rewriting, summarization (SFT)
  fetch_if_missing \
    "https://huggingface.co/datasets/HuggingFaceTB/smoltalk/resolve/main/data/everyday-conversations/train-00000-of-00001.parquet" \
    "$RAW_DIR/smoltalk_everyday.parquet"
  fetch_if_missing \
    "https://huggingface.co/datasets/HuggingFaceTB/smoltalk/resolve/main/data/smol-rewrite/train-00000-of-00001.parquet" \
    "$RAW_DIR/smoltalk_rewrite.parquet"
  fetch_if_missing \
    "https://huggingface.co/datasets/HuggingFaceTB/smoltalk/resolve/main/data/smol-summarize/train-00000-of-00001.parquet" \
    "$RAW_DIR/smoltalk_summarize.parquet"

  # 5. nyu-mll/blimp — 10 diagnostic minimal-pair grammaticality phenomena (EVAL ONLY!)
  BLIMP_UIDS=(
    anaphor_gender_agreement
    determiner_noun_agreement_1
    distractor_agreement_relational_noun
    existential_there_subject_raising
    irregular_past_participle_verbs
    npi_present_1
    passive_1
    principle_A_c_command
    sentential_negation_npi_scope
    wh_questions_object_gap
  )
  for uid in "${BLIMP_UIDS[@]}"; do
    fetch_if_missing \
      "https://huggingface.co/datasets/nyu-mll/blimp/resolve/main/${uid}/train-00000-of-00001.parquet" \
      "$RAW_DIR/eval_blimp/${uid}.parquet"
  done
fi

if [[ ! -s "$RAW_DIR/english_pretrain_mix.jsonl" || ! -s "$RAW_DIR/english_sft_smoltalk.jsonl" || ! -s "$RAW_DIR/eval_blimp/blimp_pairs.jsonl" ]]; then
  if ! command -v duckdb >/dev/null 2>&1; then
    echo "[corpus] ERROR: duckdb not found in PATH (on NixOS: run via nix-shell -p duckdb)" >&2
    exit 1
  fi
  echo "[corpus] exporting hash-shuffled JSONL via duckdb..."
  duckdb -batch -c "
    COPY (
      SELECT text, src FROM (
        SELECT text, 'climbmix' AS src FROM read_parquet('${RAW_DIR}/climbmix_*.parquet') WHERE length(text) >= 64
        UNION ALL
        SELECT text, 'cosmopedia' AS src FROM read_parquet('${RAW_DIR}/cosmopedia_v2_*.parquet') WHERE length(text) >= 64
        UNION ALL
        SELECT text, 'tinystories' AS src FROM read_parquet('${RAW_DIR}/tinystories_*.parquet') WHERE length(text) >= 64
      )
      ORDER BY hash(text, 20261206)
    ) TO '${RAW_DIR}/english_pretrain_mix.jsonl' (FORMAT JSON);

    COPY (
      SELECT category, messages FROM (
        SELECT 'smoltalk_everyday' AS category, messages FROM read_parquet('${RAW_DIR}/smoltalk_everyday.parquet')
        UNION ALL
        SELECT 'smoltalk_rewrite' AS category, messages FROM read_parquet('${RAW_DIR}/smoltalk_rewrite.parquet')
        UNION ALL
        SELECT 'smoltalk_summarize' AS category, messages FROM read_parquet('${RAW_DIR}/smoltalk_summarize.parquet')
      )
      ORDER BY hash(CAST(messages AS VARCHAR), 20261207)
    ) TO '${RAW_DIR}/english_sft_smoltalk.jsonl' (FORMAT JSON);

    COPY (
      SELECT sentence_good, sentence_bad, field, linguistics_term, UID
      FROM read_parquet('${RAW_DIR}/eval_blimp/*.parquet')
      ORDER BY UID, sentence_good
    ) TO '${RAW_DIR}/eval_blimp/blimp_pairs.jsonl' (FORMAT JSON);
  "
fi

if [[ ! -x "$MARROW_BIN" ]]; then
  echo "[corpus] ERROR: $MARROW_BIN missing; build with 'cargo build --release -p marrow-cli'" >&2
  exit 1
fi

TOK_ARGS=(--tokenizer "$TOK_V2")
if [[ ! -s "$TOK_V3" ]]; then
  TOK_ARGS+=(--train-new-tokenizer "$TOK_V3" --target-vocab "$TARGET_VOCAB" --tok-sample-docs "$TOK_SAMPLE_DOCS")
else
  TOK_ARGS=(--tokenizer "$TOK_V3")
fi

"$MARROW_BIN" --repo-root "$ROOT" tokenize-shards \
  --input-jsonl "$RAW_DIR/english_pretrain_mix.jsonl" \
  --out-dir "$SHARD_DIR" \
  --prefix en_v3 \
  "${TOK_ARGS[@]}" \
  --blimp-jsonl "$RAW_DIR/eval_blimp/blimp_pairs.jsonl" \
  --val-frac 0.01 \
  --max-val-tokens 2000000 \
  --seed 20261206
