#!/usr/bin/env bash
# Single-card corrected final-config runs: gelu_fixed + all_fixed, 3 runs each.
# Each sub-run writes into .staging; only a successful, complete artifact is
# published to the official path.  Any failure makes the whole runner exit
# non-zero.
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
  local final="$BATCH/$cfg/run$run.json"
  local stage="$BATCH/.staging/$cfg/run$run"
  rm -rf "$cache" "$stage"; rm -f "$final"
  mkdir -p "$cache" "$stage"
  export TRITON_CACHE_DIR=$cache/triton FLAGGEMS_CACHE_DIR=$cache/flaggems TORCH_EXTENSIONS_DIR=$cache/ext
  local args=(); [ -n "$include" ] && args+=(--flaggems-include "$include")
  local log="$LOGDIR/single_${cfg}_r${run}.log"
  echo "=== $cfg run$run $(date +%T) -> $final (stage $stage)"
  local started
  started=$(date +%s)
  env "$@" CUDA_VISIBLE_DEVICES=$CARD \
    PYTHONPATH=/tmp/opencode/pydeps:/workspace/FlagScale:/workspace/FlagGems-fixed/src \
    timeout 1800 python3 $EV/perf_step_bench.py --label run$run --out "$stage" \
    --steps 6 --warmup 0 --prewarm-steps 6 --flagscale-root /workspace/FlagScale \
    --flaggems-root /workspace/FlagGems-fixed/src "${args[@]}" \
    > "$log" 2>&1
  local rc=$?
  echo "$cfg run$run exit=$rc"
  if [ "$rc" -ne 0 ]; then
    mark_fail "$cfg run$run rc=$rc (log $log)"
    rm -rf "$stage"
    return 1
  fi
  if ! require_fresh_artifact "$stage/run$run.json" "$started" "$cfg run$run" >>"$log" 2>&1; then
    rm -rf "$stage"
    return 1
  fi
  if ! validate_single_artifact "$stage/run$run.json" "run$run" 6 40 >>"$log" 2>&1; then
    mark_fail "$cfg run$run incomplete artifact (log $log)"
    rm -rf "$stage"
    return 1
  fi
  if ! publish_single "$stage/run$run.json" "$final"; then
    mark_fail "$cfg run$run publish failed (log $log)"
    rm -rf "$stage"
    return 1
  fi
  echo "published $final"
  grep -a "cold .* steady median" "$log" | tail -1 | cut -c1-180 || true
  return 0
}

for run in 1 2 3; do
  run_one gelu_fixed "$run" gelu,gelu_backward GEMS_VENDOR=kunlunxin FLAGSCALE_ADAMW_FUSED=0
  run_one all_fixed "$run" gelu,gelu_backward GEMS_VENDOR=kunlunxin FLAGSCALE_ADAMW_FUSED=auto XMLIR_MATMUL_FAST_MODE=1 XMLIR_MATMUL_FAST_TUNE=1
done
finish_runs
