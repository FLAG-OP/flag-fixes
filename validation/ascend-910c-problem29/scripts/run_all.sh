#!/usr/bin/env bash
# Ascend 910C problem29 (issue #4) full driver.
# One chip per run (ASCEND_RT_VISIBLE_DEVICES), per-config process isolation.
#
# Every phase declares its EXPECTED exit code; phase_summary returns non-zero
# if any phase deviates (review round 1, item 1 — a driver that always exits 0
# cannot be trusted). Expected non-zero exits are part of the evidence:
#   - accuracy_matrix with hard failures -> 1
#   - --inject-fail selftest              -> 1 (corrupted case must FAIL)
#   - probe7 F-4 reproduction             -> 1
#   - gems_full small-model / 2-card runs -> 1 (blocked by F-4)
#   - check_run + negative self-tests     -> 0
set -u
cd "$(dirname "$0")/.."
HERE=$(pwd)/scripts
mkdir -p results logs results/small_model

BASE_TREE=${BASE_TREE:-/root/FlagGems}
CAND_TREE=${CAND_TREE:-/root/FlagGems-candidate}
export ASCEND_RT_VISIBLE_DEVICES=${ASCEND_RT_VISIBLE_DEVICES:-2}
PY=python3

source "$HERE/phase_lib.sh"
source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null || true
phase_run_start

# ---- 0. environment record ----
phase_run env_record 0 $PY "$HERE/env_record.py" --out results/env_record.json

# ---- 1. dispatch/registration/hit evidence (baseline tree) ----
phase_run probe1_dispatch 0 env PYTHONPATH=$BASE_TREE/src $PY "$HERE/probe1_dispatch.py" --out results/probe1_dispatch.json

# ---- 2. comparator device-independent selftests ----
phase_run comparator_selftest 0 $PY "$HERE/comparator.py"
phase_run comparator_negative 0 $PY "$HERE/test_comparator_negative.py"

# ---- 3. accuracy matrix: inject-fail (expected 1), baseline, candidate ----
phase_run accuracy_inject 1 env PYTHONPATH=$BASE_TREE/src $PY "$HERE/accuracy_matrix.py" --out results/accuracy_matrix_inject.json --tree-label baseline --inject-fail
phase_run accuracy_baseline 1 env PYTHONPATH=$BASE_TREE/src $PY "$HERE/accuracy_matrix.py" --out results/accuracy_matrix_baseline.json --tree-label baseline
phase_run accuracy_candidate 1 env PYTHONPATH=$CAND_TREE/src $PY "$HERE/accuracy_matrix.py" --out results/accuracy_matrix_candidate.json --tree-label candidate

# ---- 4. performance matrix: 3 independent processes per (config, tree) ----
for rep in 1 2 3; do
  phase_run perf_native_r$rep 0 env PYTHONPATH=$BASE_TREE/src $PY "$HERE/perf_matrix.py" --config native --tree-label baseline --out results/perf_native_r$rep.json
done
for cfg in gems_full gems_selective; do
  for tree in $BASE_TREE $CAND_TREE; do
    tag=$([ "$tree" = "$BASE_TREE" ] && echo baseline || echo candidate)
    for rep in 1 2 3; do
      phase_run perf_${cfg}_${tag}_r$rep 0 env PYTHONPATH=$tree/src $PY "$HERE/perf_matrix.py" --config $cfg --tree-label $tag --out results/perf_${cfg}_${tag}_r$rep.json
    done
  done
done

# ---- 5. scaling + overhead attribution (incl. same-shape device execution) ----
phase_run probe3_scaling_hits 0 env PYTHONPATH=$BASE_TREE/src $PY "$HERE/probe3_scaling_hits.py" --out results/probe3_scaling_hits.json
phase_run probe5_overhead 0 env PYTHONPATH=$BASE_TREE/src $PY "$HERE/probe5_overhead_attribution.py"

# ---- 6. AdamW correctness (harness-ok gate) + perf ----
phase_run adamw_check 0 env PYTHONPATH=$BASE_TREE/src $PY "$HERE/adamw_check.py" --out results/adamw_check.json
phase_run probe6_adamw_perf 0 env PYTHONPATH=$BASE_TREE/src $PY "$HERE/probe6_adamw_perf.py"

# ---- 7. small model: 3 configs x 3 reps (baseline) + candidate full/selective x 3 reps;
#         gems_full blocked by F-4 -> expected rc 1 with the chunk error in the log ----
for rep in 1 2 3; do
  for cfg in native gems_full gems_selective; do
    exp=0; [ "$cfg" = "gems_full" ] && exp=1
    phase_run small_${cfg}_baseline_r$rep $exp env PYTHONPATH=$BASE_TREE/src $PY "$HERE/small_model.py" --config $cfg --tree-label baseline --out results/small_model/${cfg}_baseline_r$rep.json
  done
done
for rep in 1 2 3; do
  for cfg in gems_full gems_selective; do
    exp=0; [ "$cfg" = "gems_full" ] && exp=1
    phase_run small_${cfg}_candidate_r$rep $exp env PYTHONPATH=$CAND_TREE/src $PY "$HERE/small_model.py" --config $cfg --tree-label candidate --out results/small_model/${cfg}_candidate_r$rep.json
  done
done

# ---- 7b. F-5 minimal repro on both trees (gelu on transposed input) ----
phase_run repro_gelu_transposed 0 env PYTHONPATH=$BASE_TREE/src $PY "$HERE/repro_gelu_transposed.py"
phase_run repro_gelu_transposed_candidate 0 env PYTHONPATH=$CAND_TREE/src $PY "$HERE/repro_gelu_transposed.py"

# ---- 8. platform blocker candidates (F-4/F-5 expected, single trigger each) ----
phase_run probe7_platform_blockers 1 env PYTHONPATH=$BASE_TREE/src $PY "$HERE/probe7_platform_blockers.py"

# ---- 9. multi-card: DDP 2-rank x 3 configs; FSDP2 probe (native) ----
for cfg in native gems_full gems_selective; do
  exp=0; [ "$cfg" = "gems_full" ] && exp=1
  phase_run probe8_ddp_$cfg $exp env PYTHONPATH=$BASE_TREE/src ASCEND_RT_VISIBLE_DEVICES=2,3 \
    torchrun --nproc_per_node=2 "$HERE/probe8_multicard.py" --config $cfg --mode ddp --out results/probe8_ddp_${cfg}.json
done
phase_run probe8_fsdp2_native 0 env PYTHONPATH=$BASE_TREE/src ASCEND_RT_VISIBLE_DEVICES=2,3 \
  torchrun --nproc_per_node=2 "$HERE/probe8_multicard.py" --config native --mode fsdp2 --out results/probe8_fsdp2_native.json

# ---- 10. regression self-tests for the driver/verifier itself ----
phase_run test_phase_lib 0 bash "$HERE/test_phase_lib.sh"
phase_run test_check_run_negative 0 $PY "$HERE/test_check_run_negative.py" --root .

# ---- 11. post-run verifier: expectations, artifacts, 3x30 samples, per-rank, reasons ----
phase_run check_run 0 $PY "$HERE/check_run.py" --root .

# ---- verdict ----
if phase_summary; then
  echo "run_all: PASS" | tee -a logs/run_all.log
else
  echo "run_all: FAIL" | tee -a logs/run_all.log
  exit 1
fi
