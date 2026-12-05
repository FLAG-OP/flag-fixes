#!/usr/bin/env bash
# Shared failure propagation and freshness checks for the Issue #9 perf runners.
#
# A runner must not exit 0 when any sub-run failed or when a result file is
# missing/stale.  Each runner removes the target artifact before the run and
# checks that a fresh file appeared afterwards, so an old JSON can never be
# summarized as if it came from the current batch.

FAILS=0
FAILED_RUNS=()

mark_fail() {
  FAILS=$((FAILS + 1))
  FAILED_RUNS+=("$1")
  echo "FAILED: $1" >&2
}

require_fresh_artifact() {
  local path=$1 since=$2 label=$3
  if [ ! -s "$path" ]; then
    mark_fail "$label missing artifact: $path"
    return 1
  fi
  local mtime
  mtime=$(stat -c %Y "$path" 2>/dev/null || echo 0)
  if [ "$mtime" -lt "$since" ]; then
    mark_fail "$label stale artifact: $path (mtime $mtime < run start $since)"
    return 1
  fi
  return 0
}

finish_runs() {
  if [ "$FAILS" -ne 0 ]; then
    echo "=== FAILURES: $FAILS" >&2
    local item
    for item in "${FAILED_RUNS[@]}"; do
      echo "  $item" >&2
    done
    exit 1
  fi
  echo "=== all runs passed"
}
