#!/usr/bin/env bash
# CPU-only acceptance for the runners' failure propagation.
#
# Scenario (from the PR #24 review): pre-populate an old result JSON, make the
# first gelu_fixed/run1 (single) or all_reset/r1 (3-card) sub-run fail with
# exit 23, and check that:
#   * the whole runner exits non-zero,
#   * the failure is listed in the summary,
#   * the old JSON was removed and did not enter the new table,
#   * the later sub-runs still produced fresh files.
set -uo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
TMP=$(mktemp -d /tmp/opencode/runner-failure.XXXXXX)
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
  cfg=$(basename "$out")
  run=$label
  world=1; samples=40; target="$out"
fi
if [ "${FAIL_CFG:-}" = "$cfg" ] && [ "${FAIL_RUN:-}" = "$run" ]; then
  echo "fake failure for $cfg/$run" >&2
  exit 23
fi
mkdir -p "$target"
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
if [ -n "$outdir" ]; then
  write_one "$outdir/rank0.json"
  write_one "$outdir/rank1.json"
  write_one "$outdir/rank2.json"
else
  write_one "$out/$run.json"
fi
exit 0
FAKE
chmod +x "$TMP/bin/python3"
export PATH="$TMP/bin:$PATH"

fail() { echo "TEST FAIL: $*" >&2; exit 1; }
pass() { echo "TEST PASS: $*"; }

# --- single-card runner: fail gelu_fixed/run1, pre-populate an old file ---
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
[ -s "$TMP/single/gelu_fixed/run2.json" ] || fail "gelu_fixed/run2.json missing after later success"
[ -s "$TMP/single/all_fixed/run1.json" ] || fail "all_fixed/run1.json missing after later success"
grep -q "FAILED: gelu_fixed run1" "$TMP/single.log" || fail "single failure summary missing"
pass "single runner: non-zero exit, old JSON removed, later runs fresh"

# --- 3-card runner: fail all_reset/r1, pre-populate an old rank file ---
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
[ -s "$TMP/three/all_reset/r2/rank0.json" ] || fail "all_reset/r2 rank0.json missing after later success"
[ -s "$TMP/three/native_reset/r1/rank0.json" ] || fail "native_reset/r1 rank0.json missing after later success"
grep -q "FAILED: all_reset run1" "$TMP/three.log" || { cat "$TMP/three.log"; fail "3-card failure summary missing"; }
pass "3-card runner: non-zero exit, old rank file removed, later runs fresh"

echo "ALL RUNNER FAILURE TESTS PASSED"
