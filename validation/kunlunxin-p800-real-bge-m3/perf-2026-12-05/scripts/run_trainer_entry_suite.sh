#!/usr/bin/env bash
# Original-entry single-card suite: native, stock FlagGems/selective,
# fixed-GELU selective, final all, GEMM-only and glue-only.
# Each FlagGems config gets one prewarm run (r0) to fill its per-config cache,
# then 3 independent measured runs (r1-r3) with the same cache and data order.
# Native needs no prewarm; its 3 runs use fresh config/checkpoint dirs.
set -uo pipefail
EV=${EV:-/workspace/evidence}
OUTROOT=${OUTROOT:-$EV/results-clean/trainer-entry-2026-12-07}
LOGDIR=${LOGDIR:-$EV/logs-clean/trainer-entry-2026-12-07}
MAX_SAMPLES=${MAX_SAMPLES:-600}
EVAL_MAX_SAMPLES=${EVAL_MAX_SAMPLES:-256}
FAILS=0
FAILED=()
mkdir -p "$OUTROOT" "$LOGDIR"

run_cfg() {
  local name=$1 rep=$2; shift 2
  local cache=$OUTROOT/$name/cache
  echo "=== trainer-entry $name r$rep $(date +%T) cache=$cache"
  if env "$@" OUTROOT="$OUTROOT" LOGDIR="$LOGDIR" MAX_SAMPLES="$MAX_SAMPLES" \
      EVAL_MAX_SAMPLES="$EVAL_MAX_SAMPLES" CACHE_ROOT="$cache" TRAIN_CARD=6 \
      bash "$EV/run_trainer_entry.sh" "$name" "$rep"; then
    echo "trainer-entry $name r$rep ok"
  else
    echo "trainer-entry $name r$rep FAILED"
    FAILS=$((FAILS + 1)); FAILED+=("$name r$rep")
  fi
}

prewarm_and_reps() {
  local name=$1; shift
  rm -rf "$OUTROOT/$name/cache"
  run_cfg "$name" 0 "$@"
  for rep in 1 2 3; do run_cfg "$name" "$rep" "$@"; done
}

# Native: no FlagGems/FAST/fused.
for rep in 1 2 3; do
  run_cfg native "$rep" FS_TREE=/workspace/FlagScale-stock USE_FLAGGEMS_CFG=false FLAGSCALE_ADAMW_FUSED=0
done

# Original selective FlagGems (site-packages stock): the pow backward path.
prewarm_and_reps stock_selective FS_TREE=/workspace/FlagScale USE_FLAGGEMS_CFG=true \
  FLAGGEMS_INCLUDE=gelu,gelu_backward GEMS_VENDOR=kunlunxin FLAGSCALE_ADAMW_FUSED=0

# Fixed-GELU selective (current FlagGems fixed tree), no FAST/fused.
prewarm_and_reps gelu_fixed FS_TREE=/workspace/FlagScale FG_TREE=/workspace/FlagGems-fixed/src \
  USE_FLAGGEMS_CFG=true FLAGGEMS_INCLUDE=gelu,gelu_backward GEMS_VENDOR=kunlunxin FLAGSCALE_ADAMW_FUSED=0

# Final all: fixed GELU + FAST GEMM + fused AdamW.
prewarm_and_reps all_fixed FS_TREE=/workspace/FlagScale FG_TREE=/workspace/FlagGems-fixed/src \
  USE_FLAGGEMS_CFG=true FLAGGEMS_INCLUDE=gelu,gelu_backward GEMS_VENDOR=kunlunxin FLAGSCALE_ADAMW_FUSED=auto \
  XMLIR_MATMUL_FAST_MODE=1 XMLIR_MATMUL_FAST_TUNE=1

# Ablations on the original entry (one warm-cache run each; benchmark has 3 reps).
rm -rf "$OUTROOT/gemm/cache" "$OUTROOT/glue/cache"
run_cfg gemm 1 FS_TREE=/workspace/FlagScale-stock USE_FLAGGEMS_CFG=false FLAGSCALE_ADAMW_FUSED=0 \
  XMLIR_MATMUL_FAST_MODE=1 XMLIR_MATMUL_FAST_TUNE=1
run_cfg glue 1 FS_TREE=/workspace/FlagScale-stock USE_FLAGGEMS_CFG=false FLAGSCALE_ADAMW_FUSED=0 \
  XMLIR_ENABLE_LINEAR_FC_FUSION=0

if [ "$FAILS" -ne 0 ]; then
  echo "=== TRAINER-ENTRY FAILURES: $FAILS" >&2
  printf '  %s\n' "${FAILED[@]}" >&2
  exit 1
fi
echo "=== trainer-entry suite passed"
