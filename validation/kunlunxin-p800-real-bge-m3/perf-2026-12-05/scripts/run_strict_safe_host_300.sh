#!/bin/bash
# 300-step strict trajectory for the strict_safe_host candidate or control.
# Usage: run_strict_safe_host_300.sh <on|off> <seed> <outroot> [label] [card]
set -uo pipefail
MODE=${1:?on|off}; SEED=${2:?seed}; OUTROOT=${3:?outroot}; LABEL=${4:-strict_safe_host}; CARD=${5:-3}
case "$MODE" in on) SW=1 ;; off) SW=0 ;; *) echo "mode must be on|off" >&2; exit 2 ;; esac
EV=${EV:-/workspace/evidence}
LOG=${LOGDIR:-$EV/logs-clean}/numerics-${LABEL}-s${SEED}.log
mkdir -p "$OUTROOT" "$(dirname "$LOG")"
FLAGSCALE_FAST_ATTN_MASK=$SW FLAGSCALE_PINNED_H2D=$SW FLAGSCALE_DEFER_LOSS_SYNC=$SW \
FLAGSCALE_STRICT_STATS=1 CUDA_VISIBLE_DEVICES=$CARD XPU_EVENT_KL3_ENABLE=0 OMP_NUM_THREADS=1 \
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false \
FLAGSCALE_DEVICE=cuda FS_PLATFORM=cuda GEMS_VENDOR=kunlunxin FLAGSCALE_ADAMW_FUSED=0 \
PYTHONPATH=/tmp/opencode/pydeps:${FS_TREE:-/workspace/FlagScale} PYTHONDONTWRITEBYTECODE=1 \
python3 "$EV/strict_trajectory_fast.py" --label "$LABEL" --out "$OUTROOT" --steps 300 --seed "$SEED" \
  --flagscale-root "${FS_TREE:-/workspace/FlagScale}" --save-final "$OUTROOT/$LABEL/final.pt" > "$LOG" 2>&1
RC=$?
echo "strict_300 mode=$MODE seed=$SEED label=$LABEL rc=$RC log=$LOG"
tail -2 "$LOG"
exit $RC
