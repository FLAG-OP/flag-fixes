#!/usr/bin/env bash
# CPU-surrogate tests through the SAME run_stage entry that run_clean_pass.sh uses.
#
# The stage wrapper only relays a short tail; the platform signature or config error is in the real
# job log named by CLASSIFY_LOG.  These cases prove that the outer verdict reads that log:
#   1. real log says XCCL timeout, wrapper only prints rc=1 -> BLOCKED
#   2. real log says FileNotFoundError                      -> FAIL
#   3. real log has both a config error and a platform tag  -> FAIL (config errors win)
#   4. real log has an ordinary exception                   -> FAIL
#   5. exit 0 with a fresh artefact                         -> PASS
set -uo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$HERE/clean_pass_lib.sh"
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
LOGDIR=$TMP/logs
mkdir -p "$LOGDIR"
declare -a STAGE_NAMES STAGE_VERDICTS STAGE_DETAILS
FAILED=0; BLOCKED=0
ok=0; bad=0

check_last() {
  local name=$1 want=$2 got=${STAGE_VERDICTS[${#STAGE_VERDICTS[@]}-1]}
  if [ "$got" = "$want" ]; then
    printf '  ok   %-58s %s\n' "$name" "$got"; ok=$((ok + 1))
  else
    printf '  FAIL %-58s want %s got %s\n' "$name" "$want" "$got"; bad=$((bad + 1))
  fi
}

printf 'artifact\n' > "$TMP/art"
printf 'XCCL all_reduce collective timeout after 180 s\n' > "$TMP/real-platform.log"
CLASSIFY_LOG=$TMP/real-platform.log run_stage surrogate-platform "$TMP/art" 20 \
  bash -c 'echo "wrapper tail: rc=1"; exit 1'
check_last "platform signature only in the real job log" BLOCKED
if grep -q "XCCL" "$LOGDIR/surrogate-platform.log"; then
  printf '  FAIL %-58s %s\n' "wrapper log must not contain the signature" "it does"; bad=$((bad + 1))
else
  printf '  ok   %-58s %s\n' "wrapper log only relays a short tail" "no signature"; ok=$((ok + 1))
fi

printf "FileNotFoundError: [Errno 2] No such file or directory: 'config.yaml'\n" > "$TMP/real-config.log"
CLASSIFY_LOG=$TMP/real-config.log run_stage surrogate-config "$TMP/art" 20 \
  bash -c 'echo "wrapper tail: rc=1"; exit 1'
check_last "config error only in the real job log" FAIL

printf "FileNotFoundError: [Errno 2] No such file or directory: 'config.yaml'\nXCCL timeout\n" > "$TMP/real-both.log"
CLASSIFY_LOG=$TMP/real-both.log run_stage surrogate-both "$TMP/art" 20 \
  bash -c 'echo "wrapper tail: rc=1"; exit 1'
check_last "config error wins over a platform tag" FAIL

printf 'Traceback (most recent call last):\nRuntimeError: boom\n' > "$TMP/real-ordinary.log"
CLASSIFY_LOG=$TMP/real-ordinary.log run_stage surrogate-ordinary "$TMP/art" 20 \
  bash -c 'echo "wrapper tail: rc=1"; exit 1'
check_last "ordinary exception in the real job log" FAIL

CLASSIFY_LOG=$TMP/absent.log run_stage surrogate-pass "$TMP/art" 20 \
  bash -c 'exit 0'
check_last "exit 0 with a fresh artefact" PASS

echo "clean-pass entry selftest: $ok passed, $bad failed"
[ "$bad" -eq 0 ]
