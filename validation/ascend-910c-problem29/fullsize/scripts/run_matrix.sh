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

# --- hit probes: per (tree, config) import path / commit / kernels ---
phase_run hits_native 0 env PYTHONPATH=$BASE_TREE/src EXPECTED_FLAGGEMS_TREE=/root/FlagGems $PY "$HERE/hit_probe.py" --config native --no-probe --out results/hits_native.json
phase_run hits_base_sel 0 env PYTHONPATH=$BASE_TREE/src EXPECTED_FLAGGEMS_TREE=/root/FlagGems $PY "$HERE/hit_probe.py" --config gems_selective --no-probe --out results/hits_base_sel.json
phase_run hits_cand_sel 0 env PYTHONPATH=$CAND_TREE/src EXPECTED_FLAGGEMS_TREE=/root/FlagGems-candidate $PY "$HERE/hit_probe.py" --config gems_selective --no-probe --out results/hits_cand_sel.json
phase_run hits_cand_full 1 env PYTHONPATH=$CAND_TREE/src EXPECTED_FLAGGEMS_TREE=/root/FlagGems-candidate $PY "$HERE/hit_probe.py" --config gems_full --out results/hits_cand_full.json

# --- native rows ---
for rep in 1 2 3; do
  phase_run fs_native_r$rep 0 env PYTHONPATH=$BASE_TREE/src EXPECTED_FLAGGEMS_TREE=/root/FlagGems $PY "$HERE/train_step.py" --config native --no-probe --out results/fs_native_r$rep.json
done
for rep in 1 2 3; do
  phase_run fs_native_fused_r$rep 0 env PYTHONPATH=$BASE_TREE/src EXPECTED_FLAGGEMS_TREE=/root/FlagGems $PY "$HERE/train_step.py" --config native --adamw-fused --no-probe --out results/fs_native_fused_r$rep.json
done
for rep in 1 2 3; do
  phase_run fs_native_trim_r$rep 0 env PYTHONPATH=$BASE_TREE/src EXPECTED_FLAGGEMS_TREE=/root/FlagGems $PY "$HERE/train_step.py" --config native --regroup trim --no-probe --out results/fs_native_trim_r$rep.json
done
for rep in 1 2 3; do
  phase_run fs_native_trim_fused_r$rep 0 env PYTHONPATH=$BASE_TREE/src EXPECTED_FLAGGEMS_TREE=/root/FlagGems $PY "$HERE/train_step.py" --config native --regroup trim --adamw-fused --no-probe --out results/fs_native_trim_fused_r$rep.json
done
# online regroup (round-7: true online, from raw branches) x3
for rep in 1 2 3; do
  phase_run fs_native_online_r$rep 0 env PYTHONPATH=$BASE_TREE/src EXPECTED_FLAGGEMS_TREE=/root/FlagGems $PY "$HERE/train_step.py" --config native --regroup online --no-probe --out results/fs_native_online_r$rep.json
done

# --- FlagGems baseline tree (BASE_TREE) selective rows ---
for rep in 1 2 3; do
  phase_run fs_base_sel_r$rep 0 env PYTHONPATH=$BASE_TREE/src EXPECTED_FLAGGEMS_TREE=/root/FlagGems $PY "$HERE/train_step.py" --config gems_selective --no-probe --out results/fs_base_sel_r$rep.json
done
for rep in 1 2 3; do
  phase_run fs_base_sel_fused_r$rep 0 env PYTHONPATH=$BASE_TREE/src EXPECTED_FLAGGEMS_TREE=/root/FlagGems $PY "$HERE/train_step.py" --config gems_selective --adamw-fused --no-probe --out results/fs_base_sel_fused_r$rep.json
done
for rep in 1 2 3; do
  phase_run fs_base_sel_trim_r$rep 0 env PYTHONPATH=$BASE_TREE/src EXPECTED_FLAGGEMS_TREE=/root/FlagGems $PY "$HERE/train_step.py" --config gems_selective --regroup trim --no-probe --out results/fs_base_sel_trim_r$rep.json
done
for rep in 1 2 3; do
  phase_run fs_base_sel_trim_fused_r$rep 0 env PYTHONPATH=$BASE_TREE/src EXPECTED_FLAGGEMS_TREE=/root/FlagGems $PY "$HERE/train_step.py" --config gems_selective --regroup trim --adamw-fused --no-probe --out results/fs_base_sel_trim_fused_r$rep.json
done

# --- candidate tree (CAND_TREE, wt fix set) selective rows ---
for rep in 1 2 3; do
  phase_run fs_cand_sel_r$rep 0 env PYTHONPATH=$CAND_TREE/src EXPECTED_FLAGGEMS_TREE=/root/FlagGems-candidate $PY "$HERE/train_step.py" --config gems_selective --no-probe --out results/fs_cand_sel_r$rep.json
done
for rep in 1 2 3; do
  phase_run fs_cand_sel_fused_r$rep 0 env PYTHONPATH=$CAND_TREE/src EXPECTED_FLAGGEMS_TREE=/root/FlagGems-candidate $PY "$HERE/train_step.py" --config gems_selective --adamw-fused --no-probe --out results/fs_cand_sel_fused_r$rep.json
done
for rep in 1 2 3; do
  phase_run fs_cand_sel_trim_r$rep 0 env PYTHONPATH=$CAND_TREE/src EXPECTED_FLAGGEMS_TREE=/root/FlagGems-candidate $PY "$HERE/train_step.py" --config gems_selective --regroup trim --no-probe --out results/fs_cand_sel_trim_r$rep.json
done
for rep in 1 2 3; do
  phase_run fs_cand_sel_trim_fused_r$rep 0 env PYTHONPATH=$CAND_TREE/src EXPECTED_FLAGGEMS_TREE=/root/FlagGems-candidate $PY "$HERE/train_step.py" --config gems_selective --regroup trim --adamw-fused --no-probe --out results/fs_cand_sel_trim_fused_r$rep.json
done

# --- full registration F-6 evidence (both trees, single run each) ---
phase_run fs_cand_full 1 env PYTHONPATH=$CAND_TREE/src EXPECTED_FLAGGEMS_TREE=/root/FlagGems-candidate $PY "$HERE/train_step.py" --config gems_full --out results/fs_cand_full.json
phase_run fs_base_full 1 env PYTHONPATH=$BASE_TREE/src EXPECTED_FLAGGEMS_TREE=/root/FlagGems $PY "$HERE/train_step.py" --config gems_full --out results/fs_base_full.json

# --- msprof swimlanes (3: native / base_sel_fused / cand_sel_fused) ---
phase_run fs_native_prof 0 env PYTHONPATH=$BASE_TREE/src EXPECTED_FLAGGEMS_TREE=/root/FlagGems $PY "$HERE/train_step.py" --config native --profile-step 8 --out results/fs_native_prof.json
phase_run fs_base_sel_fused_prof 0 env PYTHONPATH=$BASE_TREE/src EXPECTED_FLAGGEMS_TREE=/root/FlagGems $PY "$HERE/train_step.py" --config gems_selective --adamw-fused --profile-step 8 --out results/fs_base_sel_fused_prof.json
phase_run fs_cand_sel_fused_prof 0 env PYTHONPATH=$CAND_TREE/src EXPECTED_FLAGGEMS_TREE=/root/FlagGems-candidate $PY "$HERE/train_step.py" --config gems_selective --adamw-fused --profile-step 8 --out results/fs_cand_sel_fused_prof.json

# --- BASE/CAND selective + online and online+fused (round-11) ---
for rep in 1 2 3; do
  phase_run fs_base_sel_online_r$rep 0 env PYTHONPATH=$BASE_TREE/src EXPECTED_FLAGGEMS_TREE=/root/FlagGems $PY "$HERE/train_step.py" --config gems_selective --regroup online --no-probe --steps 15 --out results/fs_base_sel_online_r$rep.json
done
for rep in 1 2 3; do
  phase_run fs_base_sel_online_fused_r$rep 0 env PYTHONPATH=$BASE_TREE/src EXPECTED_FLAGGEMS_TREE=/root/FlagGems $PY "$HERE/train_step.py" --config gems_selective --regroup online --adamw-fused --no-probe --steps 15 --out results/fs_base_sel_online_fused_r$rep.json
done
for rep in 1 2 3; do
  phase_run fs_cand_sel_online_r$rep 0 env PYTHONPATH=$CAND_TREE/src EXPECTED_FLAGGEMS_TREE=/root/FlagGems-candidate $PY "$HERE/train_step.py" --config gems_selective --regroup online --no-probe --steps 15 --out results/fs_cand_sel_online_r$rep.json
done
for rep in 1 2 3; do
  phase_run fs_cand_sel_online_fused_r$rep 0 env PYTHONPATH=$CAND_TREE/src EXPECTED_FLAGGEMS_TREE=/root/FlagGems-candidate $PY "$HERE/train_step.py" --config gems_selective --regroup online --adamw-fused --no-probe --steps 15 --out results/fs_cand_sel_online_fused_r$rep.json
done

if phase_summary; then echo "fullsize matrix: PASS"; else echo "fullsize matrix: FAIL"; exit 1; fi
