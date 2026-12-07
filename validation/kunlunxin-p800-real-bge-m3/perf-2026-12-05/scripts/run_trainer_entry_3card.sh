#!/usr/bin/env bash
# One short 3-card FSDP2 run of the original trainer entry with the actual
# final configuration (fixed GELU + FAST GEMM + fused AdamW auto; the DTensor
# guard keeps fused=false).  Used for the training/validation loss and input
# split of the 3-card configuration, not as a 300-step quality run.
set -uo pipefail
EV=${EV:-/workspace/evidence}
OUTROOT=${OUTROOT:-$EV/results-clean/trainer-entry-3card-2026-12-07}
LOGDIR=${LOGDIR:-$EV/logs-clean/trainer-entry-3card-2026-12-07}
mkdir -p "$OUTROOT" "$LOGDIR"
export NPROC=3 PARALLEL=fsdp2 CARDS=3,4,5
export MAX_SAMPLES=${MAX_SAMPLES:-600} EVAL_MAX_SAMPLES=${EVAL_MAX_SAMPLES:-64}
export FS_TREE=/workspace/FlagScale FG_TREE=/workspace/FlagGems-fixed/src
export USE_FLAGGEMS_CFG=true FLAGGEMS_INCLUDE=gelu,gelu_backward GEMS_VENDOR=kunlunxin
export FLAGSCALE_ADAMW_FUSED=auto XMLIR_MATMUL_FAST_MODE=1 XMLIR_MATMUL_FAST_TUNE=1
export FLAGSCALE_SAVE_EVERY_EPOCH=false
export CACHE_ROOT=$OUTROOT/all_reset_3card/cache
rm -rf "$CACHE_ROOT"; mkdir -p "$CACHE_ROOT"
# Reuse the 3-card all_reset benchmark's compiled fixed-GELU/FAST kernels.
if [ -d /tmp/opencode/perf-3proc-reset3-cache/all_reset/r1 ]; then
  cp -r /tmp/opencode/perf-3proc-reset3-cache/all_reset/r1/. "$CACHE_ROOT"/
fi
export PYDEPS="$EV/timeout_sitecustomize:${PYDEPS:-/tmp/opencode/pydeps}"
bash "$EV/run_trainer_entry.sh" all_reset_3card 1
