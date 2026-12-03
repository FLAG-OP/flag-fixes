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

# classify_stage RC LOG ARTEFACT [T0] [EXTRA_LOG...] -- prints PASS / FAIL / BLOCKED.
# EXTRA_LOG is the real job log when the wrapper only relays a short tail (the trainer writes its
# own log); signatures are searched in every log, config errors still win over platform blocks.
classify_stage() {
  local rc=$1 log=$2 artefact=$3 t0=${4:-0} pat f
  if [ $# -ge 4 ]; then shift 4; else shift $#; fi
  if [ "$rc" -eq 0 ]; then
    if artefact_fresh "$artefact" "$t0"; then echo PASS; else echo FAIL; fi
    return 0
  fi
  local -a logs=("$log" "$@")
  for pat in "${CONFIG_ERROR_PATTERNS[@]}"; do
    for f in "${logs[@]}"; do
      if [ -f "$f" ] && grep -Eq -- "$pat" "$f"; then echo FAIL; return 0; fi
    done
  done
  for pat in "${PLATFORM_SIGNATURES[@]}"; do
    for f in "${logs[@]}"; do
      if [ -f "$f" ] && grep -Eq -- "$pat" "$f"; then echo BLOCKED; return 0; fi
    done
  done
  echo FAIL
}

# run_stage NAME ARTEFACT LIMIT COMMAND... -- run one command through the verdict rules.
# Globals (set by the caller): LOGDIR, STAGE_NAMES, STAGE_VERDICTS, STAGE_DETAILS, FAILED, BLOCKED.
# CLASSIFY_LOG (optional) names the real job log; it is searched in addition to the wrapper log.
run_stage() {
  local name=$1 artefact=$2 limit=$3
  shift 3
  mkdir -p "$LOGDIR"
  local log=$LOGDIR/$name.log t0 rc elapsed verdict
  local -a extra=()
  if [ -n "${CLASSIFY_LOG:-}" ] && [ "$CLASSIFY_LOG" != "$log" ]; then extra+=("$CLASSIFY_LOG"); fi
  t0=$(date +%s)
  timeout --kill-after=30 "$limit" "$@" >"$log" 2>&1
  rc=$?
  elapsed=$(( $(date +%s) - t0 ))
  verdict=$(classify_stage "$rc" "$log" "$artefact" "$t0" "${extra[@]}")
  STAGE_NAMES+=("$name")
  STAGE_VERDICTS+=("$verdict")
  STAGE_DETAILS+=("rc=$rc elapsed=${elapsed}s log=$log${extra:+ classify_log=${extra[*]}} artefact=$artefact")
  echo "### stage $name -> $verdict (rc=$rc, ${elapsed}s)"
  case $verdict in
    FAIL) FAILED=$((FAILED + 1)) ;;
    BLOCKED) BLOCKED=$((BLOCKED + 1)) ;;
  esac
  return 0
}
