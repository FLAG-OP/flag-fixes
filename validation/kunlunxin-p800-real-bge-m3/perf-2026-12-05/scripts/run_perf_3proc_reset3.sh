#!/usr/bin/env bash
# Three-card FSDP2 corrected suite: native_reset + all_reset, 3 runs each.
# warmup 6 + measured 6 + reset loader.  Each sub-run writes into .staging;
# only a successful, complete three-rank artifact is published to the official
# r$run directory.  Any failed/missing rank makes the whole runner exit non-zero.
set -uo pipefail
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
EV=${EV:-/workspace/evidence}
ROOT=${ROOT:-$EV/results-clean/perf-2026-12-05/fsdp2-reset3}
BATCH=${BATCH:-$ROOT}
LOGDIR=${LOGDIR:-$EV/logs-clean/perf-2026-12-05}
CACHE_ROOT=${CACHE_ROOT:-/tmp/opencode/perf-3proc-reset3-cache}
source "$SCRIPT_DIR/runner_common.sh"
mkdir -p "$BATCH" "$LOGDIR"
export KLX_USE_AUTOTUNE=0 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export FLAGSCALE_DEVICE=cuda FS_PLATFORM=cuda FLAGSCALE_AUTOCAST_DEVICE=cuda
export CUDA_VISIBLE_DEVICES=3,4,5 XPU_EVENT_KL3_ENABLE=0
unset XPU_ENABLE_PROFILER_TRACING XPU_CUPTI_ENABLE_DEVICE

run_one() {
  local cfg=$1 run=$2 fs=$3 pp=$4 include=$5; shift 5
  local cache=$CACHE_ROOT/$cfg/r$run
  local final="$BATCH/$cfg/r$run"
  local stage="$BATCH/.staging/$cfg/r$run"
  rm -rf "$cache" "$stage" "$final"
  mkdir -p "$cache" "$stage"
  export TRITON_CACHE_DIR=$cache/triton FLAGGEMS_CACHE_DIR=$cache/flaggems TORCH_EXTENSIONS_DIR=$cache/ext
  local args=(--no-profile --steps 6 --warmup-steps 6 --reset-loader --flagscale-root "$fs")
  [ -n "$include" ] && args+=(--flaggems-include "$include")
  local log="$LOGDIR/fsdp2_reset3_${cfg}_r${run}.log"
  echo "=== 3proc $cfg run$run $(date +%T) -> $final (stage $stage)"
  local started
  started=$(date +%s)
  env "$@" PYTHONPATH=/tmp/opencode/pydeps:$pp timeout 2400 \
    python3 -m torch.distributed.run --standalone --nproc_per_node=3 \
    $EV/fsdp2_profile_step.py --out-dir "$stage" "${args[@]}" \
    > "$log" 2>&1
  local rc=$?
  echo "3proc $cfg run$run exit=$rc"
  if [ "$rc" -ne 0 ]; then
    mark_fail "$cfg run$run rc=$rc (log $log)"
    rm -rf "$stage"
    return 1
  fi
  local rank ok=0
  for rank in 0 1 2; do
    require_fresh_artifact "$stage/rank${rank}.json" "$started" "$cfg run$run rank$rank" >>"$log" 2>&1 || ok=1
  done
  if [ "$ok" -ne 0 ]; then
    rm -rf "$stage"
    return 1
  fi
  if ! validate_three_artifacts "$stage" 6 >>"$log" 2>&1; then
    mark_fail "$cfg run$run incomplete rank artifacts (log $log)"
    rm -rf "$stage"
    return 1
  fi
  if ! publish_three "$stage" "$final"; then
    mark_fail "$cfg run$run publish failed (log $log)"
    rm -rf "$stage"
    return 1
  fi
  echo "published $final"
  grep -a "rank0 step" "$log" | tail -2 | cut -c1-120 || true
  return 0
}

for run in 1 2 3; do
  run_one all_reset "$run" /workspace/FlagScale /workspace/FlagScale:/workspace/FlagGems-fixed/src gelu,gelu_backward GEMS_VENDOR=kunlunxin FLAGSCALE_ADAMW_FUSED=auto XMLIR_MATMUL_FAST_MODE=1 XMLIR_MATMUL_FAST_TUNE=1
  run_one native_reset "$run" /workspace/FlagScale-stock /workspace/FlagScale-stock ""
done
finish_runs
