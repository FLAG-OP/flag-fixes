#!/usr/bin/env bash
set -uo pipefail
EV=/workspace/evidence
ROOT=$EV/results-clean/perf-2026-12-05/single
CARD=${CARD:-6}
mkdir -p "$ROOT" "$EV/logs-clean/perf-2026-12-05"
export TRITON_CACHE_DIR=$EV/.triton FLAGGEMS_CACHE_DIR=$EV/.flaggems TORCH_EXTENSIONS_DIR=$EV/.torch_ext
export KLX_USE_AUTOTUNE=0 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export FLAGSCALE_DEVICE=cuda FS_PLATFORM=cuda FLAGSCALE_AUTOCAST_DEVICE=cuda
run_one() {
  local cfg=$1 run=$2 fs=$3 pp=$4 include=$5 fgr=$6
  shift 6
  local cache=/tmp/opencode/perf-single-cache/$cfg/r$run
  rm -rf "$cache"; mkdir -p "$cache" "$ROOT/$cfg"
  export TRITON_CACHE_DIR=$cache/triton FLAGGEMS_CACHE_DIR=$cache/flaggems TORCH_EXTENSIONS_DIR=$cache/ext
  local args=()
  [ -n "$include" ] && args+=(--flaggems-include "$include")
  [ -n "$fgr" ] && args+=(--flaggems-root "$fgr")
  echo "=== $cfg run$run $(date +%T)"
  env "$@" CUDA_VISIBLE_DEVICES=$CARD PYTHONPATH=/tmp/opencode/pydeps:$pp \
    timeout 1800 python3 $EV/perf_step_bench.py --label run$run --out "$ROOT/$cfg" \
    --steps 6 --warmup 0 --prewarm-steps 6 --flagscale-root "$fs" "${args[@]}" \
    > "$EV/logs-clean/perf-2026-12-05/single_${cfg}_r${run}.log" 2>&1
  echo "$cfg run$run exit=$?"
  grep -a "cold .* steady median" "$EV/logs-clean/perf-2026-12-05/single_${cfg}_r${run}.log" | tail -1 | cut -c1-180
}
for run in 1 2 3; do
  run_one native "$run" /workspace/FlagScale-stock /workspace/FlagScale-stock "" ""
  run_one gemm "$run" /workspace/FlagScale-stock /workspace/FlagScale-stock "" "" XMLIR_MATMUL_FAST_MODE=1 XMLIR_MATMUL_FAST_TUNE=1
  run_one gelu "$run" /workspace/FlagScale /workspace/FlagScale gelu,gelu_backward /workspace/FlagGems-fixed/src GEMS_VENDOR=kunlunxin FLAGSCALE_ADAMW_FUSED=0
  run_one glue "$run" /workspace/FlagScale-stock /workspace/FlagScale-stock "" "" XMLIR_ENABLE_LINEAR_FC_FUSION=0
  run_one opt "$run" /workspace/FlagScale /workspace/FlagScale "" "" FLAGSCALE_ADAMW_FUSED=auto
  run_one all "$run" /workspace/FlagScale /workspace/FlagScale gelu,gelu_backward /workspace/FlagGems-fixed/src GEMS_VENDOR=kunlunxin FLAGSCALE_ADAMW_FUSED=auto XMLIR_MATMUL_FAST_MODE=1 XMLIR_MATMUL_FAST_TUNE=1
done
