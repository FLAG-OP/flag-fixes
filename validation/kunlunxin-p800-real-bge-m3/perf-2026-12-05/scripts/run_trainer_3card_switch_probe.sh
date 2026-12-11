#!/usr/bin/env bash
# 3-card FSDP2 first-step switch probe on the ORIGINAL trainer entry.
# Variants: native, fixed-GELU only, FAST only, fixed-GELU+FAST (combo).
# 80 samples/rank (2 optimizer steps), eval 8, input trace + faulthandler.
# The trace records the batches actually pulled by train_epoch on each rank;
# faulthandler dumps all thread stacks every 60 s; the sitecustomize prints the
# requested PG timeout and XCCL timeout env.
set -uo pipefail
EV=${EV:-/workspace/evidence}
OUTROOT=${OUTROOT:-$EV/results-clean/trainer-3card-probe-2026-12-08}
LOGDIR=${LOGDIR:-$EV/logs-clean/trainer-3card-probe-2026-12-08}
MAX_SAMPLES=${MAX_SAMPLES:-80}
EVAL_MAX_SAMPLES=${EVAL_MAX_SAMPLES:-8}
mkdir -p "$OUTROOT" "$LOGDIR"
FAILS=0
declare -A STATUS=()

run_variant() {
  local name=$1; shift
  local cache=$OUTROOT/$name/r1/cache
  echo "=== 3card-probe $name $(date +%T) -> $OUTROOT/$name/r1"
  set +e
  env "$@" \
    OUTROOT="$OUTROOT" LOGDIR="$LOGDIR" CACHE_ROOT="$cache" \
    NPROC=3 PARALLEL=fsdp2 CARDS=${CARDS:-3,4,5} \
    MAX_SAMPLES="$MAX_SAMPLES" EVAL_MAX_SAMPLES="$EVAL_MAX_SAMPLES" \
    TRAIN_SCRIPT="$EV/train_with_input_trace.py" \
    FLAGSCALE_SAVE_EVERY_EPOCH=false FLAGSCALE_FAULT_SEC=60 \
    PYDEPS="$EV/timeout_sitecustomize:${PYDEPS:-/tmp/opencode/pydeps}" \
    TORCH_XCCL_HEARTBEAT_TIMEOUT_SEC=1800 \
    bash "$EV/run_trainer_entry.sh" "$name" 1
  local rc=$?
  set -e
  STATUS[$name]=$rc
  echo "3card-probe $name exit=$rc"
  if [ $rc -ne 0 ]; then FAILS=$((FAILS + 1)); fi
}

run_variant native \
  FS_TREE=/workspace/FlagScale-stock USE_FLAGGEMS_CFG=false FLAGSCALE_ADAMW_FUSED=0
if [ "${STATUS[native]:-1}" -ne 0 ]; then
  echo "=== native baseline BLOCKED (rc=${STATUS[native]}); stop switch probe"
  for k in native gelu_only fast_only combo; do echo "  $k rc=${STATUS[$k]:-not-run}"; done
  exit "${STATUS[native]:-2}"
fi
run_variant gelu_only \
  FS_TREE=/workspace/FlagScale FG_TREE=/workspace/FlagGems-fixed/src \
  USE_FLAGGEMS_CFG=true FLAGGEMS_INCLUDE=gelu,gelu_backward GEMS_VENDOR=kunlunxin \
  FLAGSCALE_ADAMW_FUSED=0
run_variant fast_only \
  FS_TREE=/workspace/FlagScale-stock USE_FLAGGEMS_CFG=false FLAGSCALE_ADAMW_FUSED=0 \
  XMLIR_MATMUL_FAST_MODE=1 XMLIR_MATMUL_FAST_TUNE=1
run_variant combo \
  FS_TREE=/workspace/FlagScale FG_TREE=/workspace/FlagGems-fixed/src \
  USE_FLAGGEMS_CFG=true FLAGGEMS_INCLUDE=gelu,gelu_backward GEMS_VENDOR=kunlunxin \
  FLAGSCALE_ADAMW_FUSED=auto XMLIR_MATMUL_FAST_MODE=1 XMLIR_MATMUL_FAST_TUNE=1

echo "=== 3card-probe summary"
for k in native gelu_only fast_only combo; do
  echo "  $k rc=${STATUS[$k]:-missing}"
done
[ "$FAILS" -eq 0 ]
