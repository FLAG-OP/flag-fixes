#!/usr/bin/env bash
# Full-size BGE-M3 (910C) config matrix — issue #4 round-5 acceptance.
# One config per process, 3 independent processes per config, no profiler.
# 15 steps each: 1-5 warmup, 6-15 measured window (matching the kunlunxin
# trace's optimizer steps).
set -u
cd "$(dirname "$0")/.."
HERE=$(pwd)/scripts
mkdir -p results logs
BASE_TREE=${BASE_TREE:-/root/FlagGems}
CAND_TREE=${CAND_TREE:-/root/FlagGems-candidate}
export ASCEND_RT_VISIBLE_DEVICES=${ASCEND_RT_VISIBLE_DEVICES:-2}
PY=python3
source ../scripts/phase_lib.sh
PHASE_RC_FILE=logs/phase_rc.jsonl
phase_run_start
source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null || true

# assets must exist
[ -f assets/model_init.pt ] || $PY "$HERE/build_model.py" --out assets/model_init.pt
[ -f assets/inputs.pt ] || $PY "$HERE/make_inputs.py" --trace assets/input_trace_rank0.jsonl --out assets/inputs.pt

for rep in 1 2 3; do
  phase_run fs_native_r$rep 0 env PYTHONPATH=$BASE_TREE/src $PY "$HERE/train_step.py" --config native --out results/fs_native_r$rep.json
done
for rep in 1 2 3; do
  phase_run fs_gems_full_r$rep X env PYTHONPATH=$BASE_TREE/src $PY "$HERE/train_step.py" --config gems_full --out results/fs_gems_full_r$rep.json
done
for rep in 1 2 3; do
  phase_run fs_gems_selective_r$rep 0 env PYTHONPATH=$BASE_TREE/src $PY "$HERE/train_step.py" --config gems_selective --out results/fs_gems_selective_r$rep.json
done
# single-item candidates (native base)
for rep in 1 2 3; do
  phase_run fs_native_fused_r$rep 0 env PYTHONPATH=$BASE_TREE/src $PY "$HERE/train_step.py" --config native --adamw-fused --out results/fs_native_fused_r$rep.json
  phase_run fs_native_trim_r$rep 0 env PYTHONPATH=$BASE_TREE/src $PY "$HERE/train_step.py" --config native --regroup trim --out results/fs_native_trim_r$rep.json
done
# combos
for rep in 1 2 3; do
  phase_run fs_sel_fused_r$rep 0 env PYTHONPATH=$BASE_TREE/src $PY "$HERE/train_step.py" --config gems_selective --adamw-fused --out results/fs_sel_fused_r$rep.json
  phase_run fs_native_trim_fused_r$rep 0 env PYTHONPATH=$BASE_TREE/src $PY "$HERE/train_step.py" --config native --regroup trim --adamw-fused --out results/fs_native_trim_fused_r$rep.json
  phase_run fs_sel_trim_fused_r$rep X env PYTHONPATH=$BASE_TREE/src $PY "$HERE/train_step.py" --config gems_selective --regroup trim --adamw-fused --out results/fs_sel_trim_fused_r$rep.json
done
# msprof swimlanes (separate processes, one step each; not used for wall claims)
phase_run fs_native_prof 0 env PYTHONPATH=$BASE_TREE/src $PY "$HERE/train_step.py" --config native --profile-step 8 --out results/fs_native_prof.json
phase_run fs_sel_fused_prof 0 env PYTHONPATH=$BASE_TREE/src $PY "$HERE/train_step.py" --config gems_selective --adamw-fused --profile-step 8 --out results/fs_sel_fused_prof.json
if phase_summary; then echo "fullsize matrix: PASS"; else echo "fullsize matrix: FAIL"; exit 1; fi
