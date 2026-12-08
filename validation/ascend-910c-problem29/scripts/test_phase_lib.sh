#!/usr/bin/env bash
# Regression self-test for scripts/phase_lib.sh (review round 1, item 1).
# Case A: a subcommand that exits 23 where 0 is declared must be recorded as a
#         failure and phase_summary must return non-zero (the
#         "all subcommands failed but the driver still returned 0" regression).
# Case B: when every phase matches its declared expectation, phase_summary
#         returns 0 (no false positives).
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
cd "$TMP"
mkdir -p logs
fails=0
check() { # name, condition-status
  if [ "$2" -eq 0 ]; then echo "PASS $1"; else echo "FAIL $1"; fails=$((fails + 1)); fi
}

# ---- scenario A: expected failure detection ----
export PHASE_RC_FILE=$TMP/logs/phase_A.jsonl
# shellcheck source=/dev/null
source "$HERE/phase_lib.sh"
phase_run_start
phase_run ok_phase 0 bash -c 'echo hello'
phase_run exp1_phase 1 bash -c 'exit 1'
phase_run bad_phase 0 bash -c 'exit 23'
grep -q '"name":"ok_phase","expect":"0","rc":0,"ok":1' "$PHASE_RC_FILE"
check "matching phase recorded ok=1" $?
grep -q '"name":"exp1_phase","expect":"1","rc":1,"ok":1' "$PHASE_RC_FILE"
check "declared non-zero expectation accepted" $?
grep -q '"name":"bad_phase","expect":"0","rc":23,"ok":0' "$PHASE_RC_FILE"
check "exit 23 where 0 expected recorded as failure (rc=23, ok=0)" $?
phase_summary > /dev/null 2>&1
rc=$?
[ "$rc" -ne 0 ]
check "phase_summary returns non-zero when a phase deviates" $?
phase_summary > /tmp/phase_summary_A.txt 2>&1
grep -q 'bad_phase' /tmp/phase_summary_A.txt
check "phase_summary names the failed phase" $?

# ---- scenario B: clean run must not be flagged ----
export PHASE_RC_FILE=$TMP/logs/phase_B.jsonl
phase_run_start
phase_run p1 0 bash -c 'echo a'
phase_run p2 1 bash -c 'exit 1'
phase_summary > /dev/null 2>&1
rc=$?
[ "$rc" -eq 0 ]
check "phase_summary returns 0 when all phases match expectations" $?

# ---- scenario C: empty log under expectation X is a failure ----
if grep -q '"expect":"X"' "$HERE/phase_lib.sh"; then
  export PHASE_RC_FILE=$TMP/logs/phase_C.jsonl
  phase_run_start
  phase_run x_empty X bash -c 'exit 0'   # empty output
  grep -q '"name":"x_empty".*"ok":0' "$PHASE_RC_FILE"
  check "empty log with expectation X recorded as failure" $?
fi

echo ""
echo "$fails failure(s)"
exit $([ "$fails" -eq 0 ] && echo 0 || echo 1)
