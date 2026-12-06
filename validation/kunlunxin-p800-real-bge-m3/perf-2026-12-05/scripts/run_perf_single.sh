#!/usr/bin/env bash
# Single-card six-config suite: native / gemm / gelu (stock) / glue / opt / all (stock),
# 3 independent runs each.  Each sub-run writes into .staging; only a successful,
# complete artifact is published to the official path.  Any failure makes the
# whole runner exit non-zero.
# NOTE: the gelu/all rows intentionally import the stock site-packages
# flag_gems (PYTHONPATH has no FlagGems-fixed) to reproduce the harness bug
# documented in the report.  The corrected final config is run by
# run_perf_single_fixed.sh.
set -uo pipefail
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
EV=${EV:-/workspace/evidence}
ROOT=${ROOT:-$EV/results-clean/perf-2026-12-05/single}
BATCH=${BATCH:-$ROOT}
CARD=${CARD:-6}
LOGDIR=${LOGDIR:-$EV/logs-clean/perf-2026-12-05}
CACHE_ROOT=${CACHE_ROOT:-/tmp/opencode/perf-single-cache}
source "$SCRIPT_DIR/runner_common.sh"
mkdir -p "$BATCH" "$LOGDIR"
export KLX_USE_AUTOTUNE=0 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export FLAGSCALE_DEVICE=cuda FS_PLATFORM=cuda FLAGSCALE_AUTOCAST_DEVICE=cuda

run_one() {
  local cfg=$1 run=$2 fs=$3 pp=$4 include=$5 fgr=$6
  shift 6
  local cache=$CACHE_ROOT/$cfg/r$run
  local final="$BATCH/$cfg/run$run.json"
  local stage="$BATCH/.staging/$cfg/run$run"
  rm -rf "$cache" "$stage"; rm -f "$final"
  mkdir -p "$cache" "$stage"
  export TRITON_CACHE_DIR=$cache/triton FLAGGEMS_CACHE_DIR=$cache/flaggems TORCH_EXTENSIONS_DIR=$cache/ext
  local args=()
  [ -n "$include" ] && args+=(--flaggems-include "$include")
  [ -n "$fgr" ] && args+=(--flaggems-root "$fgr")
  local log="$LOGDIR/single_${cfg}_r${run}.log"
  echo "=== $cfg run$run $(date +%T) -> $final (stage $stage)"
  local started
  started=$(date +%s)
  env "$@" CUDA_VISIBLE_DEVICES=$CARD PYTHONPATH=/tmp/opencode/pydeps:$pp \
    timeout 1800 python3 $EV/perf_step_bench.py --label run$run --out "$stage" \
    --steps 6 --warmup 0 --prewarm-steps 6 --flagscale-root "$fs" "${args[@]}" \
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
  run_one native "$run" /workspace/FlagScale-stock /workspace/FlagScale-stock "" ""
  run_one gemm "$run" /workspace/FlagScale-stock /workspace/FlagScale-stock "" "" XMLIR_MATMUL_FAST_MODE=1 XMLIR_MATMUL_FAST_TUNE=1
  run_one gelu "$run" /workspace/FlagScale /workspace/FlagScale gelu,gelu_backward /workspace/FlagGems-fixed/src GEMS_VENDOR=kunlunxin FLAGSCALE_ADAMW_FUSED=0
  run_one glue "$run" /workspace/FlagScale-stock /workspace/FlagScale-stock "" "" XMLIR_ENABLE_LINEAR_FC_FUSION=0
  run_one opt "$run" /workspace/FlagScale /workspace/FlagScale "" "" FLAGSCALE_ADAMW_FUSED=auto
  run_one all "$run" /workspace/FlagScale /workspace/FlagScale gelu,gelu_backward /workspace/FlagGems-fixed/src GEMS_VENDOR=kunlunxin FLAGSCALE_ADAMW_FUSED=auto XMLIR_MATMUL_FAST_MODE=1 XMLIR_MATMUL_FAST_TUNE=1
done
finish_runs
