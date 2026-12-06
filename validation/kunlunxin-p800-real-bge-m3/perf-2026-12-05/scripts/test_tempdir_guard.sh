#!/usr/bin/env bash
# CPU-only guard: if mktemp fails, test_runner_failure.sh must exit before it
# registers cleanup or writes any test file (never fall back to an empty TMP
# and paths such as /bin).
set -uo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REAL_MKTEMP=$(command -v mktemp) || { echo "TEST FAIL: no mktemp" >&2; exit 1; }
if ! FAKE=$("$REAL_MKTEMP" -d "${TMPDIR:-/tmp}/flag-fixes-tempdir-guard.XXXXXX"); then
  echo "TEST FAIL: cannot create the fake bin dir" >&2
  exit 1
fi
trap 'rm -rf "$FAKE"' EXIT
cat > "$FAKE/mktemp" <<'EOF'
#!/usr/bin/env bash
exit 1
EOF
chmod +x "$FAKE/mktemp"
LOG=$FAKE/out.log
set +e
PATH="$FAKE:$PATH" bash "$HERE/test_runner_failure.sh" > "$LOG" 2>&1
rc=$?
set -e
[ "$rc" -ne 0 ] || { echo "TEST FAIL: test_runner_failure.sh returned 0 when mktemp failed" >&2; exit 1; }
grep -q "cannot create temp dir" "$LOG" || { echo "TEST FAIL: missing mktemp error" >&2; cat "$LOG" >&2; exit 1; }
[ ! -e "$FAKE/bin" ] || { echo "TEST FAIL: test wrote $FAKE/bin after mktemp failure" >&2; exit 1; }
[ ! -e "$FAKE/scripts" ] || { echo "TEST FAIL: test wrote $FAKE/scripts after mktemp failure" >&2; exit 1; }
echo "TEST PASS: mktemp failure exits before any test-file write"
