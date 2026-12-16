#!/bin/bash
# One original-entry A/B process for the strict_safe_host candidate.
# Usage: run_strict_safe_host_ab.sh <on|off> <name> [card]
# Env: OUTROOT, LOGDIR, MAX_SAMPLES (default 600), EVAL_MAX_SAMPLES (default 256),
#      FS_TREE (default /workspace/FlagScale), EV (default /workspace/evidence)
# Writes run_env.json (with switch_snapshot + loaded_module_files) and
# input-fingerprint.json in the run config dir, and appends full-process wall
# time to $OUTROOT/full_wall.jsonl.
set -uo pipefail
MODE=${1:?on|off}; NAME=${2:?name}; CARD=${3:-3}
case "$MODE" in on) SW=1 ;; off) SW=0 ;; *) echo "mode must be on|off" >&2; exit 2 ;; esac
EV=${EV:-/workspace/evidence}
OUTROOT=${OUTROOT:-$EV/results-clean/strict-safe-host-ab}
LOGDIR=${LOGDIR:-$EV/logs-clean/strict-safe-host-ab}
mkdir -p "$OUTROOT" "$LOGDIR"
START=$(date +%s.%N)
FLAGSCALE_FAST_ATTN_MASK=$SW FLAGSCALE_PINNED_H2D=$SW FLAGSCALE_DEFER_LOSS_SYNC=$SW \
FLAGSCALE_STRICT_STATS=0 FLAGSCALE_RECORD_INPUT_FINGERPRINT=1 \
OUTROOT="$OUTROOT" LOGDIR="$LOGDIR" \
MAX_SAMPLES=${MAX_SAMPLES:-600} EVAL_MAX_SAMPLES=${EVAL_MAX_SAMPLES:-256} \
TRAIN_CARD="$CARD" FS_TREE=${FS_TREE:-/workspace/FlagScale} \
USE_FLAGGEMS_CFG=false FLAGSCALE_ADAMW_FUSED=0 \
bash "$EV/run_trainer_entry.sh" "$NAME" 1
RC=$?
END=$(date +%s.%N)
python3 - "$OUTROOT/full_wall.jsonl" "$NAME" "$MODE" "$SW" "$CARD" "$START" "$END" "$RC" <<'PY'
import json, sys
path, name, mode, sw, card, start, end, rc = sys.argv[1:]
rec = {"name": name, "mode": mode, "switch": int(sw), "card": int(card),
       "start": float(start), "end": float(end), "wall_s": round(float(end) - float(start), 3),
       "rc": int(rc)}
with open(path, "a") as f:
    f.write(json.dumps(rec) + "\n")
print("full_wall", json.dumps(rec), flush=True)
PY
exit $RC
