#!/bin/bash
# Isolated-window fixed three-pair retest (Dec 17, 2026), same original plan:
# card 3, original entry, candidate source unchanged, batch 10/accum 4/seed 42,
# MAX_SAMPLES=2200 (5 warmup + 50 timed updates), order on/off, off/on, on/off.
# Requires TRAIN_SCRIPT=/workspace/evidence/train_with_inproc_evidence.py for in-process evidence.
set -uo pipefail
EV=${EV:-/workspace/evidence}
OUTROOT=${OUTROOT:-$EV/results-clean/strict-safe-host-ab-v4-isolated-2026-12-17}
LOGDIR=${LOGDIR:-$EV/logs-clean/strict-safe-host-ab-v4-isolated-2026-12-17}
CARD=${CARD:-3}
export MAX_SAMPLES=${MAX_SAMPLES:-2200}
export EVAL_MAX_SAMPLES=${EVAL_MAX_SAMPLES:-256}
export EV OUTROOT LOGDIR
mkdir -p "$OUTROOT" "$LOGDIR"
run() {
  local mode=$1 name=$2
  echo "START $(date -u +%FT%TZ) $name mode=$mode" | tee -a "$OUTROOT/schedule.log"
  timeout -k 30 700 bash "$EV/run_strict_safe_host_ab.sh" "$mode" "$name" "$CARD"
  local rc=$?
  echo "DONE $(date -u +%FT%TZ) $name rc=$rc" | tee -a "$OUTROOT/schedule.log"
  return $rc
}
fail=0
run on  v4_on_p1  || fail=1
run off v4_off_p1 || fail=1
run off v4_off_p2 || fail=1
run on  v4_on_p2  || fail=1
run on  v4_on_p3  || fail=1
run off v4_off_p3 || fail=1
echo "ALLDONE $(date -u +%FT%TZ) fail=$fail" | tee -a "$OUTROOT/schedule.log"
exit $fail
