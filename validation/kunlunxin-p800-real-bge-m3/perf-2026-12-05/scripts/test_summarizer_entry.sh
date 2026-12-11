#!/usr/bin/env bash
# CPU acceptance for the original-entry summarizer: fixed steps 6-15 window,
# complete 15-step runs, suite-log ok, and the three missing/failed counterexamples.
set -uo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
LOGS_DIR=${LOGS_DIR:-$HERE/../logs/trainer-entry}
BASE_TMP=${TMPDIR:-/tmp}
if ! TMP=$(mktemp -d "${BASE_TMP%/}/flag-fixes-summarizer-entry.XXXXXX"); then
  echo "TEST FAIL: cannot create temp dir" >&2
  exit 1
fi
trap 'rm -rf "$TMP"' EXIT
cp -r "$LOGS_DIR" "$TMP/logs"
SUMMARIZER=${SUMMARIZER:-$HERE/summarize_trainer_entry.py}
OUT=$TMP/summary.json
run_summary() {
  /usr/bin/python3 "$SUMMARIZER" --root "$TMP" --logs "$TMP/logs" --out "$OUT" \
    --configs native,stock_selective,gelu_fixed,all_fixed,gemm,glue \
    --first-measured-step 6 --require-steps 15 \
    --suite-log "$TMP/logs/suite.log" > "$TMP/summary.log" 2>&1
}
pass() { echo "TEST PASS: $*"; }
fail() { echo "TEST FAIL: $*" >&2; cat "$TMP/summary.log" >&2 2>/dev/null; exit 1; }

# complete batch: fixed window and reference values
run_summary || fail "complete batch returned non-zero"
/usr/bin/python3 - "$OUT" <<'PY' || fail "complete batch reference values"
import json, sys
d = json.load(open(sys.argv[1]))["configs"]
assert abs(d["native"]["median_ms_median"] - 2812.2) < 0.06, d["native"]["median_ms_median"]
assert abs(d["native"]["samples_per_s"] - 14.62) < 0.01, d["native"]["samples_per_s"]
assert abs(d["all_fixed"]["median_ms_median"] - 2450.6) < 0.06, d["all_fixed"]["median_ms_median"]
assert abs(d["all_fixed"]["samples_per_s"] - 16.34) < 0.01, d["all_fixed"]["samples_per_s"]
assert d["all_fixed"]["whole_window_samples"] == 1200
PY
pass "complete batch: 2812.2/2450.6, 14.62/16.34, 1200 samples"

# missing run3 log
cp -r "$LOGS_DIR" "$TMP/logs_missing_run"
rm -f "$TMP/logs_missing_run/native_r3.log"
/usr/bin/python3 "$SUMMARIZER" --root "$TMP" --logs "$TMP/logs_missing_run" --out "$TMP/missing_run.json" \
  --configs native,stock_selective,gelu_fixed,all_fixed,gemm,glue --first-measured-step 6 --require-steps 15 \
  --suite-log "$TMP/logs_missing_run/suite.log" > "$TMP/missing_run.log" 2>&1
rc=$?
[ "$rc" -ne 0 ] || fail "missing native_r3.log returned 0"
grep -q "missing log" "$TMP/missing_run.log" || fail "missing-run error text"
pass "missing native_r3.log -> exit $rc"

# missing step15 in all_fixed_r3 (keep eval/save)
cp -r "$LOGS_DIR" "$TMP/logs_missing_step"
/usr/bin/python3 - "$TMP/logs_missing_step/all_fixed_r3.log" <<'PY'
import sys
p = sys.argv[1]
lines = [ln for ln in open(p, errors="ignore") if "optimizer_step=15 " not in ln]
open(p, "w").writelines(lines)
PY
/usr/bin/python3 "$SUMMARIZER" --root "$TMP" --logs "$TMP/logs_missing_step" --out "$TMP/missing_step.json" \
  --configs native,stock_selective,gelu_fixed,all_fixed,gemm,glue --first-measured-step 6 --require-steps 15 \
  --suite-log "$TMP/logs_missing_step/suite.log" > "$TMP/missing_step.log" 2>&1
rc=$?
[ "$rc" -ne 0 ] || fail "missing all_fixed step15 returned 0"
grep -q "14 optimizer steps" "$TMP/missing_step.log" || fail "missing-step error text"
pass "all_fixed_r3 missing step15 -> exit $rc"

# complete log but process failed: suite records FAILED / no ok
cp -r "$LOGS_DIR" "$TMP/logs_failed_after_log"
sed -i 's/trainer-entry all_fixed r3 ok/trainer-entry all_fixed r3 FAILED/' "$TMP/logs_failed_after_log/suite.log"
/usr/bin/python3 "$SUMMARIZER" --root "$TMP" --logs "$TMP/logs_failed_after_log" --out "$TMP/failed_after_log.json" \
  --configs native,stock_selective,gelu_fixed,all_fixed,gemm,glue --first-measured-step 6 --require-steps 15 \
  --suite-log "$TMP/logs_failed_after_log/suite.log" > "$TMP/failed_after_log.log" 2>&1
rc=$?
[ "$rc" -ne 0 ] || fail "suite FAILED with complete log returned 0"
grep -q "FAILED" "$TMP/failed_after_log.log" || fail "failed-after-log error text"
pass "complete log + suite FAILED -> exit $rc"

echo "ALL SUMMARIZER-ENTRY TESTS PASSED"
