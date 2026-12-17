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
mkdir -p "$OUTROOT" "$LOGDIR" "$OUTROOT/$NAME/r1"
START=$(date +%s.%N)
python3 "$EV/capture_device_context.py" --out "$OUTROOT/$NAME/r1/context_before.json" --card "$CARD" 2>/dev/null || true
FLAGSCALE_FAST_ATTN_MASK=$SW FLAGSCALE_PINNED_H2D=$SW FLAGSCALE_DEFER_LOSS_SYNC=$SW \
FLAGSCALE_STRICT_STATS=0 FLAGSCALE_RECORD_INPUT_FINGERPRINT=1 \
FLAGSCALE_RECORD_HOST_RSS=${FLAGSCALE_RECORD_HOST_RSS:-1} \
FLAGSCALE_INPROC_LABEL="$NAME" \
OUTROOT="$OUTROOT" LOGDIR="$LOGDIR" \
MAX_SAMPLES=${MAX_SAMPLES:-600} EVAL_MAX_SAMPLES=${EVAL_MAX_SAMPLES:-256} \
TRAIN_CARD="$CARD" FS_TREE=${FS_TREE:-/workspace/FlagScale} \
USE_FLAGGEMS_CFG=false FLAGSCALE_ADAMW_FUSED=0 \
bash "$EV/run_trainer_entry.sh" "$NAME" 1
RC=$?
END=$(date +%s.%N)
python3 "$EV/capture_device_context.py" --out "$OUTROOT/$NAME/r1/context_after.json" --card "$CARD" 2>/dev/null || true
python3 "$EV/summarize_ab_resource.py" \
  --rss "$OUTROOT/$NAME/r1/host_rss_samples.txt" \
  --mem "$LOGDIR/${NAME}_r1.log.mem" \
  --log "$LOGDIR/${NAME}_r1.log" \
  --out "$OUTROOT/$NAME/r1/resource_peak.json" > "$OUTROOT/$NAME/r1/resource_summary.log" 2>&1 || true
python3 - "$OUTROOT/full_wall.jsonl" "$NAME" "$MODE" "$SW" "$CARD" "$START" "$END" "$RC" "$OUTROOT/$NAME/r1/run_timing.json" "$OUTROOT/$NAME/r1/fingerprint_timing.json" <<'PY'
import json, os, sys
path, name, mode, sw, card, start, end, rc, timing_path, fp_path = sys.argv[1:]
start, end, rc = float(start), float(end), int(rc)
flow_end = end
fp_wall = None
if os.path.exists(timing_path):
    try:
        flow_end = float(json.load(open(timing_path))["cmd_end"])
    except Exception:
        flow_end = end
if os.path.exists(fp_path):
    try:
        fp_wall = float(json.load(open(fp_path))["fingerprint_wall_s"])
    except Exception:
        fp_wall = None
rec = {"name": name, "mode": mode, "switch": int(sw), "card": int(card),
       "start": start, "end": end, "wall_s": round(flow_end - start, 3),
       "harness_wall_s": round(end - start, 3),
       "fingerprint_wall_s": fp_wall, "full_process_end": round(end, 3),
       "rc": rc}
with open(path, "a") as f:
    f.write(json.dumps(rec) + "\n")
print("full_wall", json.dumps(rec), flush=True)
PY
exit $RC
