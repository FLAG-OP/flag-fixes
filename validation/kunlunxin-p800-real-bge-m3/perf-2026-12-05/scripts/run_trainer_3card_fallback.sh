#!/usr/bin/env bash
# Full 3-card original-entry run of one switch/fallback configuration.
# Usage: run_trainer_3card_fallback.sh <native|gelu_only|fast_only|combo>
# 600 samples/rank, eval/test 256/rank (matching the archived split), input trace
# and faulthandler enabled.  The step timing includes the trace tokenization;
# use the step-level benchmark for the primary performance number.
set -uo pipefail
EV=${EV:-/workspace/evidence}
MODE=${1:?mode}
OUTROOT=${OUTROOT:-$EV/results-clean/trainer-3card-fallback-2026-12-08}
LOGDIR=${LOGDIR:-$EV/logs-clean/trainer-3card-fallback-2026-12-08}
mkdir -p "$OUTROOT" "$LOGDIR"
CACHE_ROOT=$OUTROOT/$MODE/r1/cache
# TRACE_SCRIPT="" runs the unmodified trainer (primary timing); the default
# input-trace wrapper records actual batch consumption but changes timing
# enough to expose a separate race, so it is not used for acceptance timing.
TRACE_SCRIPT=${TRACE_SCRIPT-$EV/train_with_input_trace.py}
BASE_ENV=(
  OUTROOT="$OUTROOT" LOGDIR="$LOGDIR" CACHE_ROOT="$CACHE_ROOT"
  NPROC=3 PARALLEL=fsdp2 CARDS=${CARDS:-3,4,5}
  MAX_SAMPLES=600 EVAL_MAX_SAMPLES=256
  TRAIN_SCRIPT="$TRACE_SCRIPT"
  # 2026-12-08 root-cause isolation: with the vendor event queue enabled the
  # first FSDP2 all-gather hangs (600 s); disabling it makes the same 2- and
  # 3-card original entry complete.  Keep it explicit so the workaround is
  # visible and can be removed once the platform fixes the event path.
  XPU_EVENT_KL3_ENABLE=${XPU_EVENT_KL3_ENABLE:-0}
  FLAGSCALE_SAVE_EVERY_EPOCH=false FLAGSCALE_FAULT_SEC=60
  PYDEPS="$EV/timeout_sitecustomize:${PYDEPS:-/tmp/opencode/pydeps}"
  TORCH_XCCL_HEARTBEAT_TIMEOUT_SEC=1800
)
case "$MODE" in
  native)
    ENV=(FS_TREE=/workspace/FlagScale-stock USE_FLAGGEMS_CFG=false FLAGSCALE_ADAMW_FUSED=0) ;;
  gelu_only)
    ENV=(FS_TREE=/workspace/FlagScale FG_TREE=/workspace/FlagGems-fixed/src
         USE_FLAGGEMS_CFG=true FLAGGEMS_INCLUDE=gelu,gelu_backward GEMS_VENDOR=kunlunxin
         FLAGSCALE_ADAMW_FUSED=0) ;;
  fast_only)
    ENV=(FS_TREE=/workspace/FlagScale-stock USE_FLAGGEMS_CFG=false FLAGSCALE_ADAMW_FUSED=0
         XMLIR_MATMUL_FAST_MODE=1 XMLIR_MATMUL_FAST_TUNE=1) ;;
  combo)
    ENV=(FS_TREE=/workspace/FlagScale FG_TREE=/workspace/FlagGems-fixed/src
         USE_FLAGGEMS_CFG=true FLAGGEMS_INCLUDE=gelu,gelu_backward GEMS_VENDOR=kunlunxin
         FLAGSCALE_ADAMW_FUSED=auto XMLIR_MATMUL_FAST_MODE=1 XMLIR_MATMUL_FAST_TUNE=1) ;;
  *) echo "unknown mode $MODE" >&2; exit 2 ;;
esac
echo "=== 3card-fallback $MODE $(date +%T)"
env "${BASE_ENV[@]}" "${ENV[@]}" bash "$EV/run_trainer_entry.sh" "fallback_$MODE" 1
