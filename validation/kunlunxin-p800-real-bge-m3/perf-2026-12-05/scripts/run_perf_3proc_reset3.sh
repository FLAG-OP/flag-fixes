#!/usr/bin/env bash
set -uo pipefail
EV=/workspace/evidence
ROOT=$EV/results-clean/perf-2026-12-05/fsdp2-reset3
mkdir -p "$ROOT" "$EV/logs-clean/perf-2026-12-05"
export KLX_USE_AUTOTUNE=0 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export FLAGSCALE_DEVICE=cuda FS_PLATFORM=cuda FLAGSCALE_AUTOCAST_DEVICE=cuda
export CUDA_VISIBLE_DEVICES=3,4,5 XPU_EVENT_KL3_ENABLE=0
unset XPU_ENABLE_PROFILER_TRACING XPU_CUPTI_ENABLE_DEVICE
run_one() {
  local cfg=$1 run=$2 fs=$3 pp=$4 include=$5; shift 5
  local cache=/tmp/opencode/perf-3proc-reset3-cache/$cfg/r$run
  rm -rf "$cache"; mkdir -p "$cache" "$ROOT/$cfg/r$run"
  export TRITON_CACHE_DIR=$cache/triton FLAGGEMS_CACHE_DIR=$cache/flaggems TORCH_EXTENSIONS_DIR=$cache/ext
  local args=(--no-profile --steps 6 --warmup-steps 6 --reset-loader --flagscale-root "$fs")
  [ -n "$include" ] && args+=(--flaggems-include "$include")
  echo "=== 3proc $cfg run$run $(date +%T)"
  env "$@" PYTHONPATH=/tmp/opencode/pydeps:$pp timeout 2400 \
    python3 -m torch.distributed.run --standalone --nproc_per_node=3 \
    $EV/fsdp2_profile_step.py --out-dir "$ROOT/$cfg/r$run" "${args[@]}" \
    > "$EV/logs-clean/perf-2026-12-05/fsdp2_reset3_${cfg}_r${run}.log" 2>&1
  echo "3proc $cfg run$run exit=$?"
  grep -a "rank0 step" "$EV/logs-clean/perf-2026-12-05/fsdp2_reset3_${cfg}_r${run}.log" | tail -2 | cut -c1-120
}
for run in 1 2 3; do
  run_one all_reset "$run" /workspace/FlagScale /workspace/FlagScale:/workspace/FlagGems-fixed/src gelu,gelu_backward GEMS_VENDOR=kunlunxin FLAGSCALE_ADAMW_FUSED=auto XMLIR_MATMUL_FAST_MODE=1 XMLIR_MATMUL_FAST_TUNE=1
  run_one native_reset "$run" /workspace/FlagScale-stock /workspace/FlagScale-stock ""
done
