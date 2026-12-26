#!/usr/bin/env bash
# One run of the ORIGINAL FlagScale trainer entry (flagscale.train.train_retrieval)
# on the real bge_m3 config, with externally timestamped stdout so per-optimizer-step
# walls can be extracted from the log.  Single-card (NPROC=1) or FSDP2 (NPROC=3).
#
# Usage: run_trainer_entry.sh <name> <rep>
# Env: FS_TREE FG_TREE USE_FLAGGEMS_CFG FLAGGEMS_INCLUDE FLAGSCALE_ADAMW_FUSED
#      XMLIR_MATMUL_FAST_MODE XMLIR_MATMUL_FAST_TUNE XMLIR_ENABLE_LINEAR_FC_FUSION
#      MAX_SAMPLES EVAL_MAX_SAMPLES NPROC PARALLEL TRAIN_CARD CARDS OUTROOT LOGDIR
set -uo pipefail
EV=${EV:-/workspace/evidence}
FS=${FS_TREE:-/workspace/FlagScale}
FG=${FG_TREE:-}
NAME=$1
REP=$2
OUTROOT=${OUTROOT:-$EV/results-clean/trainer-entry-2026-12-07}
LOGDIR=${LOGDIR:-$EV/logs-clean/trainer-entry-2026-12-07}
NPROC=${NPROC:-1}
PARALLEL=${PARALLEL:-$([ "$NPROC" -gt 1 ] && echo fsdp2 || echo ddp)}
MAX_SAMPLES=${MAX_SAMPLES:-600}
EVAL_MAX_SAMPLES=${EVAL_MAX_SAMPLES:-256}
USE_FLAGGEMS_CFG=${USE_FLAGGEMS_CFG:-false}
FLAGGEMS_INCLUDE=${FLAGGEMS_INCLUDE:-}
FLAGSCALE_ADAMW_FUSED=${FLAGSCALE_ADAMW_FUSED:-0}
XMLIR_MATMUL_FAST_MODE=${XMLIR_MATMUL_FAST_MODE:-}
XMLIR_MATMUL_FAST_TUNE=${XMLIR_MATMUL_FAST_TUNE:-}
XMLIR_ENABLE_LINEAR_FC_FUSION=${XMLIR_ENABLE_LINEAR_FC_FUSION:-}
CARD=${TRAIN_CARD:-6}
if [ "$NPROC" -gt 1 ]; then
  export CUDA_VISIBLE_DEVICES=${CARDS:-3,4,5}
else
  export CUDA_VISIBLE_DEVICES=$CARD
fi
CFG=$OUTROOT/$NAME/r$REP
CACHE_ROOT=${CACHE_ROOT:-$CFG/cache}
LOG=$LOGDIR/${NAME}_r${REP}.log
mkdir -p "$CFG" "$LOGDIR" "$CACHE_ROOT"
PYDEPS=${PYDEPS:-/tmp/opencode/pydeps}
export PYTHONPATH=$PYDEPS:$FS${FG:+:$FG}
export MAX_SAMPLES EVAL_MAX_SAMPLES USE_FLAGGEMS_CFG FLAGGEMS_INCLUDE
export FLAGSCALE_ADAMW_FUSED
FAST_MODE=${XMLIR_MATMUL_FAST_MODE:-}
FAST_TUNE=${XMLIR_MATMUL_FAST_TUNE:-}
LINEAR_FUSION=${XMLIR_ENABLE_LINEAR_FC_FUSION:-}
GEMS_SAVE=${GEMS_VENDOR:-}
unset XMLIR_MATMUL_FAST_MODE XMLIR_MATMUL_FAST_TUNE XMLIR_ENABLE_LINEAR_FC_FUSION GEMS_VENDOR
[ -n "$FAST_MODE" ] && export XMLIR_MATMUL_FAST_MODE="$FAST_MODE"
[ -n "$FAST_TUNE" ] && export XMLIR_MATMUL_FAST_TUNE="$FAST_TUNE"
[ -n "$LINEAR_FUSION" ] && export XMLIR_ENABLE_LINEAR_FC_FUSION="$LINEAR_FUSION"
[ -n "$GEMS_SAVE" ] && export GEMS_VENDOR="$GEMS_SAVE"
export FLAGSCALE_SAVE_EVERY_EPOCH=${FLAGSCALE_SAVE_EVERY_EPOCH:-false}
export FLAGSCALE_FAULT_LOG=${FLAGSCALE_FAULT_LOG:-$CFG/faulthandler.log}
export FLAGSCALE_FAULT_SEC=${FLAGSCALE_FAULT_SEC:-60}
export FLAGSCALE_INPUT_TRACE_DIR=${FLAGSCALE_INPUT_TRACE_DIR:-$CFG/input-trace}
export TRITON_CACHE_DIR=$CACHE_ROOT/triton
export FLAGGEMS_CACHE_DIR=$CACHE_ROOT/flaggems
export TORCH_EXTENSIONS_DIR=$CACHE_ROOT/ext
export KLX_USE_AUTOTUNE=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 FLAGSCALE_DEVICE=cuda FS_PLATFORM=cuda FLAGSCALE_AUTOCAST_DEVICE=cuda
unset XPU_ENABLE_PROFILER_TRACING XPU_CUPTI_ENABLE_DEVICE
mkdir -p "$TRITON_CACHE_DIR" "$FLAGGEMS_CACHE_DIR" "$TORCH_EXTENSIONS_DIR"

echo "trainer-entry: name=$NAME rep=$REP nproc=$NPROC parallel=$PARALLEL cards=$CUDA_VISIBLE_DEVICES fs=$FS fg=${FG:-none} use_flaggems=$USE_FLAGGEMS_CFG include=$FLAGGEMS_INCLUDE fused=$FLAGSCALE_ADAMW_FUSED fast=${FAST_MODE:-none}/${FAST_TUNE:-none} max_samples=$MAX_SAMPLES eval_max=$EVAL_MAX_SAMPLES"
echo "trainer-entry workarounds: xpu_event=${XPU_EVENT_KL3_ENABLE:-unset} single_stream=${FLAGSCALE_FSDP2_SINGLE_COMM_STREAM:-0} phase_sync=${FLAGSCALE_FSDP2_PHASE_SYNC:-0} world_size=$NPROC"

FS_ROOT=$FS python3 "$EV/compose_train_cfg.py" "$CFG" > "$CFG/compose.log" 2>&1
RC=$?
if [ $RC -ne 0 ]; then
  echo "compose failed rc=$RC"; tail -20 "$CFG/compose.log"; exit $RC
fi
if [ -n "${TRAIN_SCRIPT:-}" ]; then
  CMD="python3 -m torch.distributed.run --standalone --nproc_per_node=$NPROC $TRAIN_SCRIPT --config-file $CFG/config.yaml"
else
  CMD="python3 -m torch.distributed.run --standalone --nproc_per_node=$NPROC -m flagscale.train.train_retrieval --config-file $CFG/config.yaml"
fi
python3 "$EV/record_trainer_env.py" --out "$CFG/run_env.json" --config "$CFG/config.yaml" \
  --fs "$FS" --fg "$FG" --command "$CMD" --card "$CUDA_VISIBLE_DEVICES" \
  --extra "{\"name\":\"$NAME\",\"rep\":$REP,\"nproc\":$NPROC,\"parallel\":\"$PARALLEL\",\"max_samples\":$MAX_SAMPLES,\"eval_max_samples\":$EVAL_MAX_SAMPLES}" \
  > "$CFG/run_env.log" 2>&1 || true

MEMLOG=$LOG.mem
if [ "$NPROC" -eq 1 ] && command -v xpu-smi >/dev/null 2>&1; then
  ( while sleep 2; do xpu-smi -i "${CARD}" 2>/dev/null | grep -E "MiB" | sed "s/^/$(date +%s) /" >> "$MEMLOG"; done ) &
  SAMPLER=$!
else
  SAMPLER=""
fi
HOST_RSS_SAMPLER=""
if [ "${FLAGSCALE_RECORD_HOST_RSS:-0}" = "1" ] && [ -f "$EV/sample_host_rss.py" ]; then
  python3 "$EV/sample_host_rss.py" "$CFG/config.yaml" "$CFG/host_rss_samples.txt" 0.5 > "$CFG/host_rss_sampler.log" 2>&1 &
  HOST_RSS_SAMPLER=$!
fi

set -o pipefail
CMD_START=$(date +%s.%N)
$CMD 2>&1 | while IFS= read -r line; do printf '%s %s\n' "$(date +%s.%N)" "$line"; done > "$LOG"
RC=${PIPESTATUS[0]}
CMD_END=$(date +%s.%N)
if [ -n "$SAMPLER" ]; then kill "$SAMPLER" 2>/dev/null; fi
if [ -n "$HOST_RSS_SAMPLER" ]; then kill "$HOST_RSS_SAMPLER" 2>/dev/null; fi
python3 - "$CFG/run_timing.json" "$CMD_START" "$CMD_END" "$RC" <<'PY'
import json, sys
path, start, end, rc = sys.argv[1:]
json.dump({"cmd_start": float(start), "cmd_end": float(end),
           "cmd_wall_s": round(float(end) - float(start), 3), "rc": int(rc)}, open(path, "w"), indent=1)
PY
if [ "${FLAGSCALE_RECORD_INPUT_FINGERPRINT:-0}" = "1" ] && [ -f "$EV/trainer_input_fingerprint.py" ]; then
  FP_START=$(date +%s.%N)
  python3 "$EV/trainer_input_fingerprint.py" --config "$CFG/config.yaml" \
    --out "$CFG/input-fingerprint.json" > "$CFG/input-fingerprint.log" 2>&1 || true
  FP_END=$(date +%s.%N)
  python3 - "$CFG/fingerprint_timing.json" "$FP_START" "$FP_END" <<'PY'
import json, sys
path, start, end = sys.argv[1:]
json.dump({"fingerprint_start": float(start), "fingerprint_end": float(end),
           "fingerprint_wall_s": round(float(end) - float(start), 3)}, open(path, "w"), indent=1)
PY
fi
echo "trainer-entry rc=$RC log=$LOG"
grep -E "optimizer_step|epoch=.*train_loss|test_loss|Traceback|Error" "$LOG" | tail -10 | cut -c1-220
exit $RC
