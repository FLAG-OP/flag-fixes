#!/usr/bin/env bash
# One full FSDP2 epoch on 3 cards (no CUPTI), real trainer, native config.
set -uo pipefail
EV=/workspace/evidence
OUT=$EV/results-clean/fsdp2-epoch3/native
LOG=$EV/logs-clean/fsdp2-epoch3/native.log
mkdir -p "$OUT" "$(dirname "$LOG")"
export TRITON_CACHE_DIR=$EV/.triton FLAGGEMS_CACHE_DIR=$EV/.flaggems TORCH_EXTENSIONS_DIR=$EV/.torch_ext
export KLX_USE_AUTOTUNE=0 OMP_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export FLAGSCALE_DEVICE=cuda FS_PLATFORM=cuda FLAGSCALE_AUTOCAST_DEVICE=cuda
export CUDA_VISIBLE_DEVICES=${FSDP2_CARDS:-3,4,5}
export XPU_EVENT_KL3_ENABLE=0
export PYTHONPATH=/tmp/opencode/pydeps:/workspace/FlagScale-stock
unset XPU_ENABLE_PROFILER_TRACING XPU_CUPTI_ENABLE_DEVICE
FS_ROOT=/workspace/FlagScale-stock NPROC=3 MAX_SAMPLES=${MAX_SAMPLES:-600} \
  python3 "$EV/compose_fsdp2_cfg.py" "$OUT" > /dev/null || exit 2
python3 -m torch.distributed.run --standalone --nproc_per_node=3 \
  -m flagscale.train.train_retrieval --config-file "$OUT/config.yaml" \
  2>&1 | while IFS= read -r line; do printf '%s %s\n' "$(date +%s.%N)" "$line"; done > "$LOG"
RC=${PIPESTATUS[0]}
echo "rc=$RC"
grep -E "optimizer_step|validation_loss|test_loss|saved" "$LOG" | tail -8 | sed 's/^/    /'
exit $RC
