#!/usr/bin/env bash
# Shared failure propagation, staging/publish, and freshness checks for the
# Issue #9 perf runners.
#
# A sub-run writes into a staging path.  Only after it exits 0 AND the staged
# artifacts pass completeness validation are they moved to the official path.
# A failed run therefore cannot leave a complete-looking JSON/rank dir in the
# table; the summarizer additionally enumerates run1..runN exactly and refuses
# to use backups or a short batch.

FAILS=0
FAILED_RUNS=()
PYTHON_VALIDATE=${PYTHON_VALIDATE:-/usr/bin/python3}
if [ ! -x "$PYTHON_VALIDATE" ]; then
  PYTHON_VALIDATE=python3
fi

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

validate_single_artifact() {
  local path=$1 label=$2 steps=$3 samples=$4
  "$PYTHON_VALIDATE" - "$path" "$label" "$steps" "$samples" <<'PY'
import json
import sys
path, label, steps, samples = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
with open(path) as f:
    d = json.load(f)
assert d.get("label") == label, f"label={d.get('label')!r}, expected {label!r}"
assert int(d.get("steps", 0)) == steps, f"steps={d.get('steps')}, expected {steps}"
assert len(d.get("wall_ms_per_step") or []) == steps, "wall_ms_per_step length mismatch"
assert int(d.get("samples_per_step", 0)) == samples, "samples_per_step mismatch"
assert int(d.get("world", 1)) == 1, "world mismatch"
PY
}

validate_three_artifacts() {
  local dir=$1 steps=$2
  "$PYTHON_VALIDATE" - "$dir" "$steps" <<'PY'
import json
import os
import sys
dir, steps = sys.argv[1], int(sys.argv[2])
counts = []
for rank in range(3):
    path = os.path.join(dir, f"rank{rank}.json")
    with open(path) as f:
        d = json.load(f)
    assert int(d.get("world", 0)) == 3, f"{path}: world={d.get('world')}"
    assert int(d.get("steps", 0)) == steps, f"{path}: steps={d.get('steps')}"
    assert len(d.get("wall_ms_per_step") or []) == steps, f"{path}: wall length mismatch"
    assert int(d.get("samples_per_step", 0)) == 120, f"{path}: samples_per_step mismatch"
    counts.append(len(d["wall_ms_per_step"]))
assert len(set(counts)) == 1, f"rank step counts differ: {counts}"
PY
}

publish_single() {
  local staged=$1 final=$2
  mkdir -p "$(dirname "$final")"
  rm -f "$final"
  mv "$staged" "$final"
}

publish_three() {
  local staged_dir=$1 final_dir=$2
  mkdir -p "$(dirname "$final_dir")"
  rm -rf "$final_dir"
  mv "$staged_dir" "$final_dir"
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
