#!/usr/bin/env bash
# Shared phase bookkeeping for run_all.sh (review round 1, item 1).
# A phase that exits differently from its DECLARED expectation, or produces no
# log, is recorded as ok=0 and makes phase_summary return non-zero — the
# driver can no longer return 0 after arms failing.
#
# Records one JSON line per phase in $PHASE_RC_FILE:
#   {"phase":"__meta__","run_start":<epoch>}
#   {"name":..., "expect":"0|1", "rc":<int>, "ok":0|1, "t0":<epoch>, "t1":<epoch>}
# Expectations are EXACT codes ("0"/"1"): this is a regression gate — a change
# in the expected outcome (e.g. accuracy hard failures disappearing) must fail
# loudly and be re-declared, not silently accepted.
PHASE_RC_FILE=${PHASE_RC_FILE:-logs/phase_rc.jsonl}

phase_run_start() {
  mkdir -p logs
  printf '{"phase":"__meta__","run_start":%d}\n' "$(date +%s)" > "$PHASE_RC_FILE"
}

phase_run() {
  local name=$1 expect=$2
  shift 2
  echo "=== [$name] $* ===" | tee -a logs/run_all.log
  local t0 t1 rc ok
  t0=$(date +%s)
  "$@" > "logs/$name.log" 2>&1
  rc=$?
  t1=$(date +%s)
  ok=0
  if [ "$expect" = "X" ]; then
    [ -s "logs/$name.log" ] && ok=1
  elif [ "$rc" -eq "$expect" ]; then
    ok=1
  fi
  printf '{"name":"%s","expect":"%s","rc":%d,"ok":%d,"t0":%d,"t1":%d}\n' \
    "$name" "$expect" "$rc" "$ok" "$t0" "$t1" >> "$PHASE_RC_FILE"
  echo "[$name] rc=$rc (expected=$expect) ok=$ok" | tee -a logs/run_all.log
}

phase_summary() {
  local total fails
  total=$(grep -c '"name":' "$PHASE_RC_FILE" 2>/dev/null || true)
  fails=$(grep -c '"ok":0' "$PHASE_RC_FILE" 2>/dev/null || true)
  echo "[phase_summary] phases=$total failures=$fails" | tee -a logs/run_all.log
  if [ "${fails:-0}" -gt 0 ]; then
    grep '"ok":0' "$PHASE_RC_FILE" | sed 's/^/[FAILED PHASE] /' | tee -a logs/run_all.log
    return 1
  fi
  return 0
}
