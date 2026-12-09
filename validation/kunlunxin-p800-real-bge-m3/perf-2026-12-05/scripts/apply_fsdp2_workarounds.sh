#!/usr/bin/env bash
# Apply the FSDP2 single-stream + phase-sync workarounds to a FlagScale tree.
# Usage: apply_fsdp2_workarounds.sh [TREE]  (default /workspace/FlagScale)
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
TREE=${1:-/workspace/FlagScale}
for patch_name in fsdp2_single_comm_stream.patch fsdp2_phase_sync.patch; do
  PATCH="$HERE/$patch_name"
  [ -f "$PATCH" ] || { echo "missing $PATCH" >&2; exit 2; }
  if patch -d "$TREE" -p1 --dry-run --forward < "$PATCH" >/dev/null 2>&1; then
    patch -d "$TREE" -p1 --forward < "$PATCH"
    echo "applied $patch_name to $TREE"
  else
    echo "skipped (already applied or does not apply): $patch_name"
  fi
done
