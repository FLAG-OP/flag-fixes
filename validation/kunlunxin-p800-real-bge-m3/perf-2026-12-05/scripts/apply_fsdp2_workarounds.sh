#!/usr/bin/env bash
# Apply the FSDP2 single-stream + phase-sync workarounds to a FlagScale tree.
# Usage: apply_fsdp2_workarounds.sh [TREE]  (default /workspace/FlagScale)
# Exit codes: 0 applied/already applied; 2 invalid tree/patch; 3 patch mismatch.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
TREE=${1:-/workspace/FlagScale}
if [ ! -f "$TREE/flagscale/train/utils/parallel.py" ] || \
   [ ! -f "$TREE/flagscale/train/train_retrieval.py" ]; then
  echo "not a FlagScale source tree (missing parallel.py or train_retrieval.py): $TREE" >&2
  exit 2
fi
for patch_name in fsdp2_single_comm_stream.patch fsdp2_phase_sync.patch; do
  PATCH="$HERE/$patch_name"
  [ -f "$PATCH" ] || { echo "missing $PATCH" >&2; exit 2; }
  if patch -d "$TREE" -p1 --dry-run --reverse < "$PATCH" >/dev/null 2>&1; then
    echo "already applied: $patch_name"
    continue
  fi
  if ! patch -d "$TREE" -p1 --dry-run --forward < "$PATCH" >/dev/null 2>&1; then
    echo "does not apply (neither forward nor reverse dry-run): $patch_name" >&2
    exit 3
  fi
  patch -d "$TREE" -p1 --forward < "$PATCH"
  echo "applied: $patch_name"
done
