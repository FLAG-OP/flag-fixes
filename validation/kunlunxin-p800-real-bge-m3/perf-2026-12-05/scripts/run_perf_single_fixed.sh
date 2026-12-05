#!/usr/bin/env bash
# Single-card corrected final-config runs: gelu_fixed + all_fixed, 3 runs each.
# Failure of any sub-run makes the whole runner exit non-zero; old result files
# are removed before each run and a fresh file is required afterwards.
set -uo pipefail
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
EV=${EV:-/workspace/evidence}
ROOT=${ROOT:-$EV/results-clean/perf-2026-12-05/single}
BATCH=${BATCH:-$ROOT}
CARD=${CARD:-6}
LOGDIR=${LOGDIR:-$EV/logs-clean/perf-2026-12-05}
CACHE_ROOT=${CACHE_ROOT:-/tmp/opencode/perf-single-fixed-cache}
source "$SCRIPT_DIR/runner_common.sh"
mkdir -p "$BATCH" "$LOGDIR"
export KLX_USE_AUTOTUNE=0 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export FLAGSCALE_DEVICE=cuda FS_PLATFORM=cuda FLAGSCALE_AUTOCAST_DEVICE=cuda

run_one() {
  local cfg=$1 run=$2 include=$3; shift 3
  local cache=$CACHE_ROOT/$cfg/r$run
  rm -rf "$cache"; mkdir -p "$cache" "$BATCH/$cfg"
  export TRITON_CACHE_DIR=$cache/triton FLAGGEMS_CACHE_DIR=$cache/flaggems TORCH_EXTENSIONS_DIR=$cache/ext
  local artifact="$BATCH/$cfg/run$run.json"
  rm -f "$artifact"
  local args=(); [ -n "$include" ] && args+=(--flaggems-include "$include")
  local log="$LOGDIR/single_${cfg}_r${run}.log"
  echo "=== $cfg run$run $(date +%T) -> $artifact"
  local started
  started=$(date +%s)
  env "$@" CUDA_VISIBLE_DEVICES=$CARD \
    PYTHONPATH=/tmp/opencode/pydeps:/workspace/FlagScale:/workspace/FlagGems-fixed/src \
    timeout 1800 python3 $EV/perf_step_bench.py --label run$run --out "$BATCH/$cfg" \
    --steps 6 --warmup 0 --prewarm-steps 6 --flagscale-root /workspace/FlagScale \
    --flaggems-root /workspace/FlagGems-fixed/src "${args[@]}" \
    > "$log" 2>&1
  local rc=$?
  echo "$cfg run$run exit=$rc"
  if [ "$rc" -ne 0 ]; then
    mark_fail "$cfg run$run rc=$rc (log $log)"
    return 1
  fi
  require_fresh_artifact "$artifact" "$started" "$cfg run$run" || return 1
  grep -a "cold .* steady median" "$log" | tail -1 | cut -c1-180 || true
  return 0
}

for run in 1 2 3; do
  run_one gelu_fixed "$run" gelu,gelu_backward GEMS_VENDOR=kunlunxin FLAGSCALE_ADAMW_FUSED=0
  run_one all_fixed "$run" gelu,gelu_backward GEMS_VENDOR=kunlunxin FLAGSCALE_ADAMW_FUSED=auto XMLIR_MATMUL_FAST_MODE=1 XMLIR_MATMUL_FAST_TUNE=1
done
finish_runs
