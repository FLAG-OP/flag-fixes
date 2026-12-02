#!/usr/bin/env bash
# CPU-surrogate tests for the clean-pass verdict rules (issue #9).  No device, no trainer: every
# case is a synthetic exit code plus a log, and the expected verdict is fixed here.
#
#   1. exit 0 with a fresh artefact              -> PASS
#   2. exit 0 without the artefact              -> FAIL   (exit 0 + no output cannot pass)
#   3. exit 0 with an empty artefact            -> FAIL
#   4. exit 0 with a stale artefact             -> FAIL   (a file from an earlier run is not this run)
#   5. ordinary exception                       -> FAIL
#   6. unknown error, no platform signature     -> FAIL
#   7. missing config file                      -> FAIL
#   8. config error even if a platform string also appears -> FAIL (config errors win)
#   9. recognized platform signature            -> BLOCKED
#  10. timeout with a recognized hang signature -> BLOCKED
#  11. timeout without a signature              -> FAIL
#  12. recognized platform record F-P800-1      -> BLOCKED
#  13. exit 0 with a fresh artefact and a warning that contains a platform string -> PASS
set -uo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$HERE/clean_pass_lib.sh"
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
ok=0; bad=0

check() {
  local name=$1 want=$2 rc=$3 log=$4 art=$5 t0=${6:-0} got
  got=$(classify_stage "$rc" "$log" "$art" "$t0")
  if [ "$got" = "$want" ]; then
    printf '  ok   %-52s %s\n' "$name" "$got"; ok=$((ok + 1))
  else
    printf '  FAIL %-52s want %s got %s\n' "$name" "$want" "$got"; bad=$((bad + 1))
  fi
}

: > "$TMP/empty"
printf 'fresh\n' > "$TMP/art"
printf 'stale\n' > "$TMP/stale"
touch -d '2 hours ago' "$TMP/stale"
STALE_MTIME=$(stat -c %Y "$TMP/stale"); STALE_T0=$((STALE_MTIME + 1))
NOW=$(date +%s)
printf 'Traceback (most recent call last):\nRuntimeError: boom\n' > "$TMP/ordinary.log"
printf 'something went wrong\n' > "$TMP/unknown.log"
printf "FileNotFoundError: [Errno 2] No such file or directory: 'config.yaml'\n" > "$TMP/config.log"
printf "FileNotFoundError: [Errno 2] No such file or directory: 'config.yaml'\nRuntimeError: KL_XID_KERNEL_EXCEPTION\n" > "$TMP/config_plus_platform.log"
printf 'RuntimeError: KL_XID_KERNEL_EXCEPTION\n' > "$TMP/platform.log"
printf 'XCCL all_reduce collective timeout after 180 s\n' > "$TMP/hang.log"
printf 'job still running\n' > "$TMP/timeout.log"
printf 'blocked by platform issue F-P800-1\n' > "$TMP/record.log"
printf 'warning: KL_XID_KERNEL_EXCEPTION was seen once, run continued\n' > "$TMP/warn.log"

check "exit 0, fresh artefact" PASS 0 /dev/null "$TMP/art" "$NOW"
check "exit 0, missing artefact" FAIL 0 /dev/null "$TMP/missing" "$NOW"
check "exit 0, empty artefact" FAIL 0 /dev/null "$TMP/empty" "$NOW"
check "exit 0, stale artefact" FAIL 0 /dev/null "$TMP/stale" "$STALE_T0"
check "ordinary exception" FAIL 1 "$TMP/ordinary.log" "$TMP/art" 0
check "unknown error" FAIL 1 "$TMP/unknown.log" "$TMP/art" 0
check "missing config file" FAIL 1 "$TMP/config.log" "$TMP/art" 0
check "config error plus platform string" FAIL 1 "$TMP/config_plus_platform.log" "$TMP/art" 0
check "recognized platform signature" BLOCKED 1 "$TMP/platform.log" "$TMP/art" 0
check "timeout with hang signature" BLOCKED 124 "$TMP/hang.log" "$TMP/art" 0
check "timeout without signature" FAIL 124 "$TMP/timeout.log" "$TMP/art" 0
check "recorded platform blocker F-P800-1" BLOCKED 1 "$TMP/record.log" "$TMP/art" 0
check "exit 0 wins over a platform warning" PASS 0 "$TMP/warn.log" "$TMP/art" "$NOW"

echo "clean-pass rule selftest: $ok passed, $bad failed"
[ "$bad" -eq 0 ]
