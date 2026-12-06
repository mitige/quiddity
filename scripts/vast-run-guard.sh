#!/usr/bin/env bash
# Generic budget/safety guard for remote Vast.ai Quiddity training or RSI runs.
# Periodically syncs artifacts locally, sends SIGTERM to flush checkpoints before
# stopping the instance on deadline/credit-reserve/completion/crash, and verifies
# SHA-256 hashes of the target checkpoint directory.
#
# Required env vars:
#   VAST_INSTANCE_ID   Numeric Vast.ai instance ID
#   VAST_SSH_HOST      SSH target, e.g. root@ssh4.vast.ai
#   VAST_SSH_PORT      SSH port
#   REMOTE_ROOT        Remote quiddity checkout path, e.g. /workspace/quiddity
#
# Optional env vars:
#   REMOTE_RUN_DIR     Relative or absolute remote results dir (default: $REMOTE_ROOT/results)
#   REMOTE_LOG         Remote log file path (default: $REMOTE_ROOT/run.log)
#   REMOTE_PID         Optional numeric remote trainer PID to monitor for crash-stop
#   REMOTE_PROC_MATCH  Substring expected in /proc/$REMOTE_PID/cmdline (default: marrow)
#   REMOTE_CKPT_REL    Checkpoint subdir under REMOTE_RUN_DIR to hash-verify (optional)
#   REMOTE_DONE_FILE   File path whose existence signals clean completion (optional)
#   LOCAL_DEST         Local backup dir (default: ./results_vast/instance_${VAST_INSTANCE_ID})
#   DEADLINE_EPOCH     Unix epoch deadline (default: now + 3600)
#   CREDIT_RESERVE     Stop when Vast.ai credit <= this USD amount (default: 0.25)
#   SYNC_INTERVAL_S    Seconds between incremental rsyncs (default: 120)
#   GRACE_SHUTDOWN_S   Seconds to wait after SIGTERM before stopping instance (default: 45)
#   STOP_ON_DEAD_PID   1 to sync & stop when REMOTE_PID exits (default: 1)
#   VASTAI_BIN         Path to vastai CLI (default: command -v vastai)
#   DRY_RUN            1 to skip SSH/stop actions and validate configuration only
set -Euo pipefail

usage() {
  sed -n '2,27p' "$0" | sed 's/^# \{0,1\}//'
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  usage
  exit 0
fi

INSTANCE_ID="${VAST_INSTANCE_ID:-}"
REMOTE="${VAST_SSH_HOST:-}"
PORT="${VAST_SSH_PORT:-}"
REMOTE_ROOT="${REMOTE_ROOT:-}"

for req in INSTANCE_ID REMOTE PORT REMOTE_ROOT; do
  if [[ -z "${!req}" ]]; then
    echo "[ERROR] Missing required environment variable for $req (see --help)." >&2
    exit 2
  fi
done

if [[ ! "$INSTANCE_ID" =~ ^[0-9]+$ ]]; then
  echo "[ERROR] VAST_INSTANCE_ID must be numeric, got '$INSTANCE_ID'." >&2
  exit 2
fi
if [[ ! "$PORT" =~ ^[0-9]+$ ]]; then
  echo "[ERROR] VAST_SSH_PORT must be numeric, got '$PORT'." >&2
  exit 2
fi

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REMOTE_RUN_DIR="${REMOTE_RUN_DIR:-$REMOTE_ROOT/results}"
REMOTE_LOG="${REMOTE_LOG:-$REMOTE_ROOT/run.log}"
TRAIN_PID="${REMOTE_PID:-}"
PROC_MATCH="${REMOTE_PROC_MATCH:-marrow}"
CKPT_REL="${REMOTE_CKPT_REL:-}"
DONE_FILE="${REMOTE_DONE_FILE:-}"
DEST="${LOCAL_DEST:-$ROOT_DIR/results_vast/instance_${INSTANCE_ID}}"
DEADLINE_EPOCH="${DEADLINE_EPOCH:-$(( $(date +%s) + 3600 ))}"
CREDIT_RESERVE="${CREDIT_RESERVE:-0.25}"
SYNC_INTERVAL_S="${SYNC_INTERVAL_S:-120}"
GRACE_SHUTDOWN_S="${GRACE_SHUTDOWN_S:-45}"
STOP_ON_DEAD_PID="${STOP_ON_DEAD_PID:-1}"
VASTAI="${VASTAI_BIN:-$(command -v vastai || true)}"
DRY_RUN="${DRY_RUN:-0}"

if [[ "$DRY_RUN" == "1" ]]; then
  printf '[DRY-RUN] ok instance=%s host=%s:%s remote_run=%s dest=%s reserve=$%s deadline=%s\n' \
    "$INSTANCE_ID" "$REMOTE" "$PORT" "$REMOTE_RUN_DIR" "$DEST" "$CREDIT_RESERVE" "$DEADLINE_EPOCH"
  exit 0
fi

if [[ -z "$VASTAI" || ! -x "$VASTAI" ]]; then
  echo "[ERROR] vastai CLI not found; set VASTAI_BIN." >&2
  exit 2
fi

SSH=(ssh -p "$PORT" -o BatchMode=yes -o ConnectTimeout=10 -o ServerAliveInterval=15 -o ServerAliveCountMax=2 "$REMOTE")
SCP=(scp -q -P "$PORT" -o BatchMode=yes -o ConnectTimeout=10)
RSYNC_SSH="ssh -p $PORT -o BatchMode=yes -o ConnectTimeout=10"

mkdir -p "$DEST"
exec 9>"$DEST/.vast-run-guard.lock"
if ! flock -n 9; then
  printf '%s another guard holds lock for %s\n' "$(date --iso-8601=seconds)" "$DEST"
  exit 0
fi

log() {
  printf '%s %s\n' "$(date --iso-8601=seconds)" "$*" | tee -a "$DEST/guard.log"
}

sync_all() {
  local ok=0
  rsync -az --timeout=60 \
    --exclude='wasm_build_*/' \
    --exclude='*.tmp' \
    -e "$RSYNC_SSH" "$REMOTE:$REMOTE_RUN_DIR/" "$DEST/" \
    >>"$DEST/guard-rsync.log" 2>&1 || ok=1
  # Log fetch is best-effort so a missing log never blocks checkpoint hash verification.
  "${SCP[@]}" "$REMOTE:$REMOTE_LOG" "$DEST/remote_run.log" \
    >>"$DEST/guard-rsync.log" 2>&1 || true
  return "$ok"
}

graceful_stop_remote_trainer() {
  [[ -z "$TRAIN_PID" ]] && return 0
  if [[ ! "$TRAIN_PID" =~ ^[0-9]+$ ]]; then
    return 0
  fi
  log "sending SIGTERM to remote PID $TRAIN_PID (grace ${GRACE_SHUTDOWN_S}s)"
  "${SSH[@]}" "if kill -0 $TRAIN_PID 2>/dev/null; then kill -TERM $TRAIN_PID; fi" >/dev/null 2>&1 || true
  local waited=0
  while (( waited < GRACE_SHUTDOWN_S )); do
    local still
    still=$("${SSH[@]}" "if kill -0 $TRAIN_PID 2>/dev/null; then echo 1; else echo 0; fi" 2>/dev/null || echo 0)
    if [[ "$still" == "0" ]]; then
      log "remote PID $TRAIN_PID exited cleanly after ${waited}s"
      return 0
    fi
    sleep 3
    waited=$((waited + 3))
  done
  log "remote PID $TRAIN_PID still running after ${GRACE_SHUTDOWN_S}s grace window"
}

verify_checkpoint() {
  [[ -z "$CKPT_REL" ]] && return 0
  local remote_dir="$REMOTE_RUN_DIR/$CKPT_REL"
  local local_dir="$DEST/$CKPT_REL"
  local remote_hashes local_hashes
  remote_hashes=$("${SSH[@]}" "cd '$remote_dir' && sha256sum manifest.json *.safetensors tokenizer.json 2>/dev/null | sort") || return 1
  if [[ ! -d "$local_dir" ]]; then
    return 1
  fi
  local_hashes=$(cd "$local_dir" && sha256sum manifest.json *.safetensors tokenizer.json 2>/dev/null | sort) || return 1
  printf '%s\n' "$remote_hashes" >"$DEST/final_checkpoint_sha256.remote.txt"
  printf '%s\n' "$local_hashes" >"$DEST/final_checkpoint_sha256.local.txt"
  [[ -n "$remote_hashes" && "$remote_hashes" == "$local_hashes" ]]
}

finalize_and_stop() {
  local reason="$1"
  local sync_ok=1 hash_ok=1 stopped=1 attempt
  log "finalizing instance $INSTANCE_ID: $reason"
  graceful_stop_remote_trainer
  for attempt in 1 2 3; do
    if sync_all; then
      sync_ok=0
      break
    fi
    log "final rsync attempt $attempt failed"
    sleep 5
  done
  if (( sync_ok == 0 )); then
    if verify_checkpoint; then
      hash_ok=0
      log "checkpoint SHA-256 verification passed (target=${CKPT_REL:-none})"
    else
      log "checkpoint SHA-256 verification FAILED (target=$CKPT_REL)"
    fi
  fi
  printf 'reason=%s\nsync_ok=%s\nhash_ok=%s\nfinished_at=%s\n' \
    "$reason" "$sync_ok" "$hash_ok" "$(date --iso-8601=seconds)" >"$DEST/guard-final-sync.status"
  for attempt in 1 2 3; do
    if "$VASTAI" stop instance "$INSTANCE_ID" --raw >"$DEST/vast-stop.json" 2>"$DEST/vast-stop.err"; then
      stopped=0
      log "Vast.ai instance $INSTANCE_ID stopped (disk preserved)"
      break
    fi
    log "vastai stop attempt $attempt failed"
    sleep 5
  done
  if (( stopped != 0 )); then
    log "CRITICAL: failed to stop instance $INSTANCE_ID"
    exit 3
  fi
  if (( sync_ok != 0 || hash_ok != 0 )); then
    exit 2
  fi
  exit 0
}

log "guard armed instance=$INSTANCE_ID host=$REMOTE:$PORT reserve=\$$CREDIT_RESERVE deadline=$DEADLINE_EPOCH"
last_sync=0
last_credit=0
dead_checks=0

while :; do
  now=$(date +%s)
  if (( now >= DEADLINE_EPOCH )); then
    finalize_and_stop "wall-clock deadline reached"
  fi

  if (( now - last_credit >= 300 )); then
    raw=$("$VASTAI" show user --raw 2>/dev/null || true)
    if [[ $raw =~ \"credit\"[[:space:]]*:[[:space:]]*([0-9]+([.][0-9]+)?) ]]; then
      credit="${BASH_REMATCH[1]}"
      log "observed Vast.ai credit=\$$credit"
      if awk -v c="$credit" -v r="$CREDIT_RESERVE" 'BEGIN { exit !(c <= r) }'; then
        finalize_and_stop "credit reserve reached (\$$credit <= \$$CREDIT_RESERVE)"
      fi
    fi
    last_credit=$now
  fi

  if [[ -n "$DONE_FILE" ]]; then
    done_hit=$("${SSH[@]}" "[[ -f '$DONE_FILE' ]] && echo 1 || echo 0" 2>/dev/null || echo 0)
    if [[ "$done_hit" == "1" ]]; then
      finalize_and_stop "completion marker found ($DONE_FILE)"
    fi
  fi

  if [[ -n "$TRAIN_PID" && "$STOP_ON_DEAD_PID" == "1" ]]; then
    alive=$("${SSH[@]}" "if [[ -r /proc/$TRAIN_PID/cmdline ]] && tr '\\0' ' ' </proc/$TRAIN_PID/cmdline | grep -Fq '$PROC_MATCH'; then echo 1; else echo 0; fi" 2>/dev/null || echo unknown)
    if [[ "$alive" == "0" ]]; then
      dead_checks=$((dead_checks + 1))
      log "remote PID $TRAIN_PID no longer active (check $dead_checks/2)"
      if (( dead_checks >= 2 )); then
        finalize_and_stop "remote trainer PID $TRAIN_PID exited"
      fi
    elif [[ "$alive" == "1" ]]; then
      dead_checks=0
    fi
  fi

  if (( now - last_sync >= SYNC_INTERVAL_S )); then
    if sync_all; then
      log "periodic rsync ok"
    else
      log "periodic rsync failed; retrying next interval"
    fi
    last_sync=$now
  fi
  sleep 30
done
