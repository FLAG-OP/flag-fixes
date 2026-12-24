#!/bin/bash
# Fixed three-pair long-window A/B: 5 warmup + 50 timed updates per run.
# Pair order: on/off, off/on, on/off on healthy card 3 (original entry).
set -uo pipefail
EV=${EV:-/workspace/evidence}
OUTROOT=${OUTROOT:-$EV/results-clean/strict-safe-host-ab-v3-2026-12-16}
LOGDIR=${LOGDIR:-$EV/logs-clean/strict-safe-host-ab-v3-2026-12-16}
CARD=${CARD:-3}
export MAX_SAMPLES=${MAX_SAMPLES:-2200}
export EVAL_MAX_SAMPLES=${EVAL_MAX_SAMPLES:-256}
export EV OUTROOT LOGDIR
mkdir -p "$OUTROOT" "$LOGDIR"
run() {
  local mode=$1 name=$2
  echo "START $(date -u +%FT%TZ) $name mode=$mode" | tee -a "$OUTROOT/schedule.log"
  timeout -k 30 600 bash "$EV/run_strict_safe_host_ab.sh" "$mode" "$name" "$CARD"
  local rc=$?
  echo "DONE $(date -u +%FT%TZ) $name rc=$rc" | tee -a "$OUTROOT/schedule.log"
  return $rc
}
fail=0
run on  v3_on_p1  || fail=1
run off v3_off_p1 || fail=1
run off v3_off_p2 || fail=1
run on  v3_on_p2  || fail=1
run on  v3_on_p3  || fail=1
run off v3_off_p3 || fail=1
echo "ALLDONE $(date -u +%FT%TZ) fail=$fail" | tee -a "$OUTROOT/schedule.log"
exit $fail
