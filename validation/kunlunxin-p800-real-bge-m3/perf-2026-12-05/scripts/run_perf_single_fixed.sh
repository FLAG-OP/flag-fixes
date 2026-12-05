#!/usr/bin/env bash
set -uo pipefail
EV=/workspace/evidence
ROOT=$EV/results-clean/perf-2026-12-05/single
CARD=${CARD:-6}
mkdir -p "$ROOT" "$EV/logs-clean/perf-2026-12-05"
export KLX_USE_AUTOTUNE=0 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export FLAGSCALE_DEVICE=cuda FS_PLATFORM=cuda FLAGSCALE_AUTOCAST_DEVICE=cuda
run_one() {
  local cfg=$1 run=$2 include=$3; shift 3
  local cache=/tmp/opencode/perf-single-fixed-cache/$cfg/r$run
  rm -rf "$cache"; mkdir -p "$cache" "$ROOT/$cfg"
  export TRITON_CACHE_DIR=$cache/triton FLAGGEMS_CACHE_DIR=$cache/flaggems TORCH_EXTENSIONS_DIR=$cache/ext
  local args=(); [ -n "$include" ] && args+=(--flaggems-include "$include")
  echo "=== $cfg run$run $(date +%T)"
  env "$@" CUDA_VISIBLE_DEVICES=$CARD \
    PYTHONPATH=/tmp/opencode/pydeps:/workspace/FlagScale:/workspace/FlagGems-fixed/src \
    timeout 1800 python3 $EV/perf_step_bench.py --label run$run --out "$ROOT/$cfg" \
    --steps 6 --warmup 0 --prewarm-steps 6 --flagscale-root /workspace/FlagScale \
    --flaggems-root /workspace/FlagGems-fixed/src "${args[@]}" \
    > "$EV/logs-clean/perf-2026-12-05/single_${cfg}_r${run}.log" 2>&1
  echo "$cfg run$run exit=$?"
  grep -a "cold .* steady median" "$EV/logs-clean/perf-2026-12-05/single_${cfg}_r${run}.log" | tail -1 | cut -c1-180
}
for run in 1 2 3; do
  run_one gelu_fixed "$run" gelu,gelu_backward GEMS_VENDOR=kunlunxin FLAGSCALE_ADAMW_FUSED=0
  run_one all_fixed "$run" gelu,gelu_backward GEMS_VENDOR=kunlunxin FLAGSCALE_ADAMW_FUSED=auto XMLIR_MATMUL_FAST_MODE=1 XMLIR_MATMUL_FAST_TUNE=1
done
