#!/usr/bin/env bash
# Clean authoritative pass: strictly sequential single-job stages on one usable card (default 5).
#
# Every stage's real exit code is captured immediately after the command -- never overwritten by
# echo/grep/tail -- and classified by clean_pass_lib.sh:
#   PASS     exit 0 and a fresh, non-empty artefact
#   FAIL     exit 0 without an artefact; config/missing-file errors; ordinary exceptions; timeouts
#            without a recognized platform signature
#   BLOCKED  non-zero exit whose log carries a recognized platform signature (never counted as passed)
#
# Exit: 0 all PASS, 1 any FAIL, 3 BLOCKED but no FAIL.  A BLOCKED stage is not a success.
#
# usage: CARD=5 bash run_clean_pass.sh
# Env: CARD, FSDP2_CARDS, STAGE limits via the run_stage arguments, LOGDIR.
set -uo pipefail
EV=/workspace/evidence
if [ "${1:-}" = "--selftest" ]; then
  exec bash "$EV/test_clean_pass_entry.sh"
fi
CARD=${CARD:-5}
SAMPLE_CARD=${SAMPLE_CARD:-$CARD}
STAMP=${STAMP:-$(date +%Y%m%d-%H%M%S)}
LOGDIR=${LOGDIR:-$EV/logs-clean/clean-pass-$STAMP}
mkdir -p "$LOGDIR"
source "$EV/clean_pass_lib.sh"
export CARD SAMPLE_CARD
export FSDP2_CARDS=${FSDP2_CARDS:-5,6}

declare -a STAGE_NAMES STAGE_VERDICTS STAGE_DETAILS
FAILED=0
BLOCKED=0

echo "=== clean pass start $(date) train card $CARD sample card $SAMPLE_CARD fsdp2 cards $FSDP2_CARDS logs $LOGDIR"
if ! bash "$EV/test_clean_pass.sh" > "$LOGDIR/rules-selftest.log" 2>&1; then
  echo "clean-pass rule selftest FAILED (see $LOGDIR/rules-selftest.log)"
  exit 1
fi
echo "=== rule selftest OK $(date)"

run_stage ablation-matrix "$EV/results-clean/segments/native_r1.json" 7200 \
  bash "$EV/run_ablation_matrix.sh"

run_stage gemm-sweep "$EV/results-clean/gemm/base.json" 3600 \
  bash "$EV/run_gemm_sweep.sh"

CLASSIFY_LOG=$EV/logs/trainer/native_r1.log run_stage trainer-native-r1 "$EV/logs/trainer/native_r1.log" 3600 \
  env MAX_SAMPLES=600 FLAGSCALE_SAVE_EVERY_EPOCH=false FS_TREE=/workspace/FlagScale-stock \
      FLAGSCALE_ADAMW_FUSED=0 TRAIN_CARD="$CARD" SAMPLE_CARD="$SAMPLE_CARD" \
  bash "$EV/train_entry.sh" native 1 "$EV/results-clean/trainer"

CLASSIFY_LOG=$EV/logs/trainer/native_r2.log run_stage trainer-native-r2 "$EV/logs/trainer/native_r2.log" 3600 \
  env MAX_SAMPLES=600 FLAGSCALE_SAVE_EVERY_EPOCH=false FS_TREE=/workspace/FlagScale-stock \
      FLAGSCALE_ADAMW_FUSED=0 TRAIN_CARD="$CARD" SAMPLE_CARD="$SAMPLE_CARD" \
  bash "$EV/train_entry.sh" native 2 "$EV/results-clean/trainer"

CLASSIFY_LOG=$EV/logs/trainer/gelu_r1.log run_stage trainer-gelu-r1 "$EV/logs/trainer/gelu_r1.log" 5400 \
  env MAX_SAMPLES=600 FLAGSCALE_SAVE_EVERY_EPOCH=false FS_TREE=/workspace/FlagScale \
      FG_TREE=/workspace/FlagGems-fixed/src USE_FLAGGEMS_CFG=true GEMS_VENDOR=kunlunxin \
      FLAGGEMS_INCLUDE=gelu,gelu_backward FLAGSCALE_ADAMW_FUSED=0 TRAIN_CARD="$CARD" SAMPLE_CARD="$SAMPLE_CARD" \
  bash "$EV/train_entry.sh" gelu 1 "$EV/results-clean/trainer"

CLASSIFY_LOG=$EV/logs/trainer/all_r1.log run_stage trainer-all-r1 "$EV/logs/trainer/all_r1.log" 5400 \
  env MAX_SAMPLES=600 FLAGSCALE_SAVE_EVERY_EPOCH=false FS_TREE=/workspace/FlagScale \
      FG_TREE=/workspace/FlagGems-fixed/src USE_FLAGGEMS_CFG=true GEMS_VENDOR=kunlunxin \
      FLAGGEMS_INCLUDE=gelu,gelu_backward FLAGSCALE_ADAMW_FUSED=auto \
      XMLIR_MATMUL_FAST_MODE=1 XMLIR_MATMUL_FAST_TUNE=1 TRAIN_CARD="$CARD" SAMPLE_CARD="$SAMPLE_CARD" \
  bash "$EV/train_entry.sh" all 1 "$EV/results-clean/trainer"

CLASSIFY_LOG=$EV/logs/trainer/gemm_r1.log run_stage trainer-gemm-r1 "$EV/logs/trainer/gemm_r1.log" 3600 \
  env MAX_SAMPLES=600 FLAGSCALE_SAVE_EVERY_EPOCH=false FS_TREE=/workspace/FlagScale-stock \
      FLAGSCALE_ADAMW_FUSED=0 XMLIR_MATMUL_FAST_MODE=1 XMLIR_MATMUL_FAST_TUNE=1 TRAIN_CARD="$CARD" SAMPLE_CARD="$SAMPLE_CARD" \
  bash "$EV/train_entry.sh" gemm 1 "$EV/results-clean/trainer"

# Multi-card stages: blocked on platform issue F-P800-1 only when the log carries its recognized
# signature; any other failure is FAIL.  The collective switch is pinned because without it the
# same pair of cards passed twice and hung once (probe_xccl_collectives.py, 2026-12-02).
run_stage fsdp2-profile-native "$EV/logs-clean/fsdp2/profile-native.log" 1800 \
  bash "$EV/run_fsdp2.sh" profile-native
run_stage fsdp2-native "$EV/logs-clean/fsdp2/native.log" 1800 \
  bash "$EV/run_fsdp2.sh" native
run_stage fsdp2-profile-all "$EV/logs-clean/fsdp2/profile-all.log" 1800 \
  bash "$EV/run_fsdp2.sh" profile-all
run_stage fsdp2-all "$EV/logs-clean/fsdp2/all.log" 1800 \
  bash "$EV/run_fsdp2.sh" all

echo "=== stage summary ==="
for i in "${!STAGE_NAMES[@]}"; do
  printf '  %-8s %-24s %s\n' "${STAGE_VERDICTS[$i]}" "${STAGE_NAMES[$i]}" "${STAGE_DETAILS[$i]}"
done
PASSED=$(( ${#STAGE_NAMES[@]} - FAILED - BLOCKED ))
echo "clean pass: $PASSED passed, $FAILED failed, $BLOCKED blocked (blocked is not passed)"
if [ "$FAILED" -ne 0 ]; then
  echo "CLEAN PASS FAILED"
  exit 1
fi
if [ "$BLOCKED" -ne 0 ]; then
  echo "CLEAN PASS INCOMPLETE (blocked stages remain)"
  exit 3
fi
echo "CLEAN PASS OK"
