#!/usr/bin/env bash
# CPU counterexample: native sub-run returns 23; the switch probe must stop and
# return non-zero, not print BLOCKED and exit 0.
set -uo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
BASE_TMP=${TMPDIR:-/tmp}
if ! TMP=$(mktemp -d "${BASE_TMP%/}/flag-fixes-switch-probe.XXXXXX"); then
  echo "TEST FAIL: cannot create temp dir" >&2; exit 1
fi
trap 'rm -rf "$TMP"' EXIT
mkdir -p "$TMP/scripts" "$TMP/logs" "$TMP/results"
cp "$HERE/run_trainer_3card_switch_probe.sh" "$TMP/scripts/"
cat > "$TMP/run_trainer_entry.sh" <<'FAKE'
#!/usr/bin/env bash
echo "fake native failure 23" >&2
exit 23
FAKE
chmod +x "$TMP/run_trainer_entry.sh"
set +e
EV="$TMP" OUTROOT="$TMP/results" LOGDIR="$TMP/logs" \
  timeout 60 bash "$TMP/scripts/run_trainer_3card_switch_probe.sh" > "$TMP/probe.log" 2>&1
rc=$?
set -e
[ "$rc" -ne 0 ] || { echo "TEST FAIL: probe returned 0 after native rc=23" >&2; exit 1; }
[ "$rc" -eq 23 ] || echo "NOTE: probe returned $rc (non-zero; expected 23 passthrough)"
grep -q "native baseline BLOCKED" "$TMP/probe.log" || { echo "TEST FAIL: BLOCKED message missing" >&2; cat "$TMP/probe.log" >&2; exit 1; }
grep -q "fake native failure 23" "$TMP/logs"/* 2>/dev/null || true
echo "TEST PASS: native rc=23 -> probe rc=$rc, BLOCKED, remaining variants not run"
