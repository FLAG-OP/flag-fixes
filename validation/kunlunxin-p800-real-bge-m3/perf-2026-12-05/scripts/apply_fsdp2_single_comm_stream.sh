#!/usr/bin/env bash
# Apply the FSDP2 single-stream workaround patch to a FlagScale tree.
# Usage: apply_fsdp2_single_comm_stream.sh [TREE]  (default /workspace/FlagScale)
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
TREE=${1:-/workspace/FlagScale}
PATCH="$HERE/fsdp2_single_comm_stream.patch"
[ -f "$PATCH" ] || { echo "missing $PATCH" >&2; exit 2; }
if grep -q "def install_fsdp2_single_comm_stream" "$TREE/flagscale/train/utils/parallel.py" 2>/dev/null; then
  echo "already applied: $TREE/flagscale/train/utils/parallel.py"
  exit 0
fi
patch -d "$TREE" -p1 --forward < "$PATCH"
echo "applied to $TREE"
