#!/usr/bin/env bash
# CPU-only acceptance for the runners' failure propagation and the summarizer's
# exact run enumeration.
#
# Scenarios:
#   1. single runner: fail gelu_fixed/run1 before it writes; old JSON is removed,
#      the whole runner exits non-zero, later runs are fresh.
#   2. single runner: write a complete gelu_fixed/run1 JSON, then exit 23; the
#      staged file must NOT be published, and the summarizer must fail.
#   3. 3-card runner: fail all_reset/r1 before writing; old rank files removed,
#      whole runner exits non-zero, later runs fresh.
#   4. 3-card runner: write complete rank0/1/2, then exit 23; staged dir must
#      NOT be published.
#   5. summarizer: delete native/run3.json but leave run2.backup.json; it must
#      report the missing run3.json and exit non-zero.  The complete batch must
#      still rebuild the archived values.
set -uo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
BASE_TMP=${TMPDIR:-/tmp}
if ! TMP=$(mktemp -d "${BASE_TMP%/}/flag-fixes-runner-failure.XXXXXX"); then
  echo "TEST FAIL: cannot create temp dir under $BASE_TMP" >&2
  exit 1
fi
if [ -z "${TMP:-}" ] || [ ! -d "$TMP" ]; then
  echo "TEST FAIL: temp dir was not created" >&2
  exit 1
fi
trap 'rm -rf "$TMP"' EXIT
mkdir -p "$TMP/bin" "$TMP/scripts" "$TMP/evidence" "$TMP/logs" "$TMP/cache"
cp "$HERE/run_perf_single_fixed.sh" "$HERE/run_perf_3proc_reset3.sh" "$HERE/runner_common.sh" "$TMP/scripts/"

cat > "$TMP/bin/python3" <<'FAKE'
#!/usr/bin/env bash
set -u
out=""; outdir=""; label=""
i=0
while [ "$i" -lt "$#" ]; do
  case "${!i}" in
    --out) i=$((i+1)); out="${!i}" ;;
    --out-dir) i=$((i+1)); outdir="${!i}" ;;
    --label) i=$((i+1)); label="${!i}" ;;
  esac
  i=$((i+1))
done
if [ -n "$outdir" ]; then
  cfg=$(basename "$(dirname "$outdir")")
  run=$(basename "$outdir")
  world=3; samples=120; target="$outdir"
else
  cfg=$(basename "$(dirname "$out")")
  run=$label
  world=1; samples=40; target="$out"
fi
write_one() {
  local path=$1
  cat > "$path" <<JSON
{"label":"$run","world":$world,"steps":6,"warmup":0,"warmup_steps":6,
 "batch_size":10,"accum":4,"samples_per_step":$samples,
 "wall_ms_per_step":[1000,1001,1002,1003,1004,1005],
 "steady_ms":[1000,1001,1002,1003,1004,1005],
 "median_ms":1002.5,"wall_ms_median":1002.5,"p95_ms":1005,
 "samples_per_s":39.9,"cold_ms":2000,
 "optimizer_impl":{"fused":false}}
JSON
}
write_all() {
  mkdir -p "$target"
  if [ -n "$outdir" ]; then
    write_one "$outdir/rank0.json"
    write_one "$outdir/rank1.json"
    write_one "$outdir/rank2.json"
  else
    write_one "$out/$run.json"
  fi
}
if [ "${FAIL_CFG:-}" = "$cfg" ] && [ "${FAIL_RUN:-}" = "$run" ]; then
  if [ "${FAIL_AFTER_WRITE:-0}" = "1" ]; then
    write_all
    echo "fake failure after writing $cfg/$run" >&2
  else
    echo "fake failure for $cfg/$run" >&2
  fi
  exit 23
fi
write_all
exit 0
FAKE
chmod +x "$TMP/bin/python3"
export PATH="$TMP/bin:$PATH"
export PYTHON_VALIDATE=/usr/bin/python3

fail() { echo "TEST FAIL: $*" >&2; exit 1; }
pass() { echo "TEST PASS: $*"; }

# --- 1. single runner: fail before write, pre-populate an old file ---
mkdir -p "$TMP/single/gelu_fixed" "$TMP/single/all_fixed"
echo '{"old":true}' > "$TMP/single/gelu_fixed/run1.json"
set +e
FAIL_CFG=gelu_fixed FAIL_RUN=run1 \
  EV="$TMP/evidence" ROOT="$TMP/single" BATCH="$TMP/single" LOGDIR="$TMP/logs" CACHE_ROOT="$TMP/cache" \
  bash "$TMP/scripts/run_perf_single_fixed.sh" > "$TMP/single.log" 2>&1
rc=$?
set -e
[ "$rc" -ne 0 ] || fail "single runner returned 0 after a sub-run failure"
[ ! -e "$TMP/single/gelu_fixed/run1.json" ] || fail "old gelu_fixed/run1.json was reused"
[ ! -e "$TMP/single/.staging/gelu_fixed/run1" ] || fail "failed single stage was not removed"
[ -s "$TMP/single/gelu_fixed/run2.json" ] || fail "gelu_fixed/run2.json missing after later success"
[ -s "$TMP/single/all_fixed/run1.json" ] || fail "all_fixed/run1.json missing after later success"
grep -q "FAILED: gelu_fixed run1" "$TMP/single.log" || fail "single failure summary missing"
pass "single runner: non-zero exit, old JSON removed, later runs fresh"

# --- 2. single runner: write complete JSON then exit 23; must not publish ---
mkdir -p "$TMP/single_after/gelu_fixed" "$TMP/single_after/all_fixed"
echo '{"old":true}' > "$TMP/single_after/gelu_fixed/run1.json"
set +e
FAIL_CFG=gelu_fixed FAIL_RUN=run1 FAIL_AFTER_WRITE=1 \
  EV="$TMP/evidence" ROOT="$TMP/single_after" BATCH="$TMP/single_after" LOGDIR="$TMP/logs" CACHE_ROOT="$TMP/cache" \
  bash "$TMP/scripts/run_perf_single_fixed.sh" > "$TMP/single_after.log" 2>&1
rc=$?
set -e
[ "$rc" -ne 0 ] || fail "single runner returned 0 after write-then-fail"
[ ! -e "$TMP/single_after/gelu_fixed/run1.json" ] || fail "write-then-fail JSON was published"
[ ! -e "$TMP/single_after/.staging/gelu_fixed/run1" ] || fail "write-then-fail stage was not removed"
# add the other required configs so the summarizer reaches gelu_fixed/run1
for cfg in native gemm glue opt; do
  for run in 1 2 3; do
    env -u FAIL_CFG -u FAIL_RUN -u FAIL_AFTER_WRITE "$TMP/bin/python3" --out "$TMP/single_after/$cfg" --label run$run
  done
done
set +e
/usr/bin/python3 "$HERE/perf_summarize.py" --root "$TMP/single_after" --single-dir . --out "$TMP/single_after_summary.json" > "$TMP/single_after_summary.log" 2>&1
rc=$?
set -e
[ "$rc" -ne 0 ] || fail "summarizer returned 0 with a write-then-fail run missing"
grep -q "missing expected file" "$TMP/single_after_summary.log" || fail "summarizer missing-file error absent"
grep -q "gelu_fixed/run1.json" "$TMP/single_after_summary.log" || fail "summarizer did not name gelu_fixed/run1.json"
pass "single runner + summarizer: write-then-fail cannot enter the table"

# --- 3. 3-card runner: fail before write, pre-populate an old rank file ---
mkdir -p "$TMP/three/all_reset/r1" "$TMP/three/native_reset"
echo '{"old":true}' > "$TMP/three/all_reset/r1/rank0.json"
set +e
FAIL_CFG=all_reset FAIL_RUN=r1 \
  EV="$TMP/evidence" ROOT="$TMP/three" BATCH="$TMP/three" LOGDIR="$TMP/logs" CACHE_ROOT="$TMP/cache" \
  bash "$TMP/scripts/run_perf_3proc_reset3.sh" > "$TMP/three.log" 2>&1
rc=$?
set -e
[ "$rc" -ne 0 ] || fail "3-card runner returned 0 after a sub-run failure"
[ ! -e "$TMP/three/all_reset/r1/rank0.json" ] || fail "old all_reset/r1 rank0.json was reused"
[ ! -e "$TMP/three/.staging/all_reset/r1" ] || fail "failed 3-card stage was not removed"
[ -s "$TMP/three/all_reset/r2/rank0.json" ] || fail "all_reset/r2 rank0.json missing after later success"
[ -s "$TMP/three/native_reset/r1/rank0.json" ] || fail "native_reset/r1 rank0.json missing after later success"
grep -q "FAILED: all_reset run1" "$TMP/three.log" || fail "3-card failure summary missing"
pass "3-card runner: non-zero exit, old rank file removed, later runs fresh"

# --- 4. 3-card runner: write complete ranks then exit 23; must not publish ---
mkdir -p "$TMP/three_after/all_reset/r1" "$TMP/three_after/native_reset"
echo '{"old":true}' > "$TMP/three_after/all_reset/r1/rank0.json"
set +e
FAIL_CFG=all_reset FAIL_RUN=r1 FAIL_AFTER_WRITE=1 \
  EV="$TMP/evidence" ROOT="$TMP/three_after" BATCH="$TMP/three_after" LOGDIR="$TMP/logs" CACHE_ROOT="$TMP/cache" \
  bash "$TMP/scripts/run_perf_3proc_reset3.sh" > "$TMP/three_after.log" 2>&1
rc=$?
set -e
[ "$rc" -ne 0 ] || fail "3-card runner returned 0 after write-then-fail"
[ ! -e "$TMP/three_after/all_reset/r1/rank0.json" ] || fail "write-then-fail rank dir was published"
[ ! -e "$TMP/three_after/.staging/all_reset/r1" ] || fail "write-then-fail 3-card stage was not removed"
pass "3-card runner: write-then-fail cannot publish rank artifacts"

# --- 5. summarizer: backup cannot fill a missing numbered run ---
RESULTS_DIR=${RESULTS_DIR:-$HERE/../results}
if [ -d "$RESULTS_DIR/single/native" ]; then
  cp -r "$RESULTS_DIR" "$TMP/archived"
  rm -f "$TMP/archived/single/native/run3.json"
  echo '{"backup":true}' > "$TMP/archived/single/native/run2.backup.json"
  set +e
  /usr/bin/python3 "$HERE/perf_summarize.py" --root "$TMP/archived" --out "$TMP/archived_summary.json" > "$TMP/archived_summary.log" 2>&1
  rc=$?
  set -e
  [ "$rc" -ne 0 ] || fail "summarizer accepted a backup as a missing run"
  grep -q "missing expected file" "$TMP/archived_summary.log" || fail "missing-file error absent"
  grep -q "run3.json" "$TMP/archived_summary.log" || fail "missing-file error did not name run3.json"
  pass "summarizer: backup cannot replace run3.json"

  # the complete copy must still rebuild the archived values
  cp -r "$RESULTS_DIR" "$TMP/archived_ok"
  /usr/bin/python3 "$HERE/perf_summarize.py" --root "$TMP/archived_ok" --out "$TMP/archived_ok_summary.json" > "$TMP/archived_ok_summary.log" 2>&1
  /usr/bin/python3 - "$TMP/archived_ok_summary.json" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
assert abs(d["single_card"]["all_fixed"]["median_ms_median"] - 2431.5) < 0.06, d["single_card"]["all_fixed"]["median_ms_median"]
assert abs(d["three_card_fsdp2"]["native_reset"]["median_ms_median"] - 4828.45) < 0.06, d["three_card_fsdp2"]["native_reset"]["median_ms_median"]
PY
  pass "summarizer: complete batch still rebuilds the archived values"
else
  echo "TEST SKIP: no archived results at $RESULTS_DIR"
fi

echo "ALL RUNNER FAILURE TESTS PASSED"
