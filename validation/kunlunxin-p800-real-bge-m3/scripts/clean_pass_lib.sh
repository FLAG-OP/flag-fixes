#!/usr/bin/env bash
# Verdict rules for run_clean_pass.sh (issue #9).  Pure shell: no device access, so the rules can be
# exercised by test_clean_pass.sh on a CPU-only host.
#
#   PASS     exit 0 AND the declared artefact exists, is non-empty, and was written by this run
#   FAIL     exit 0 without a fresh artefact; config errors, missing files, ordinary exceptions,
#            and timeouts without a recognized platform signature
#   BLOCKED  non-zero exit AND the log carries a recognized platform signature, and the log does not
#            carry a config / missing-file error
#
# A BLOCKED stage is never counted as passed.  Only the signatures below may produce BLOCKED; an
# arbitrary "Error"/"Traceback"/"timeout" string is not enough.

PLATFORM_SIGNATURES=(
  'KL_XID_KERNEL_EXCEPTION'
  'Xid.*[Kk]ernel [Ee]xception'
  'BKCL.*(timeout|timed out|hang)'
  'XCCL.*(timeout|timed out|hang)'
  'collective.*(timeout|timed out|hang)'
  'watchdog.*(timeout|timed out)'
  'F-P800-1'
)

CONFIG_ERROR_PATTERNS=(
  'FileNotFoundError'
  'ModuleNotFoundError'
  'No such file or directory'
  'MissingMandatoryValue'
  'ConfigAttributeError'
  'ConfigKeyError'
  'omegaconf'
  'Could not load config'
  'invalid config'
  'yaml\.(scanner|parser)\.'
)

# artefact_fresh PATH T0 -- non-empty regular file whose mtime is not older than T0 (epoch seconds).
artefact_fresh() {
  local path=$1 t0=${2:-0} mtime
  [ -n "$path" ] && [ -f "$path" ] && [ -s "$path" ] || return 1
  mtime=$(stat -c %Y -- "$path" 2>/dev/null) || return 1
  [ "$mtime" -ge "$t0" ]
}

# classify_stage RC LOG ARTEFACT [T0] -- prints PASS / FAIL / BLOCKED.
classify_stage() {
  local rc=$1 log=$2 artefact=$3 t0=${4:-0} pat
  if [ "$rc" -eq 0 ]; then
    if artefact_fresh "$artefact" "$t0"; then echo PASS; else echo FAIL; fi
    return 0
  fi
  [ -f "$log" ] || { echo FAIL; return 0; }
  for pat in "${CONFIG_ERROR_PATTERNS[@]}"; do
    if grep -Eq -- "$pat" "$log"; then echo FAIL; return 0; fi
  done
  for pat in "${PLATFORM_SIGNATURES[@]}"; do
    if grep -Eq -- "$pat" "$log"; then echo BLOCKED; return 0; fi
  done
  echo FAIL
}
