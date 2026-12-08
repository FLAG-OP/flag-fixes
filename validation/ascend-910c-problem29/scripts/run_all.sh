#!/usr/bin/env bash
# Ascend 910C problem29 (issue #4) full first-round driver.
# One chip per run (ASCEND_RT_VISIBLE_DEVICES), per-config process isolation.
# Expected non-zero exits are RECORDED, never treated as pass:
#   - accuracy_matrix hard failures -> exit 1 (documented verdict basis)
#   - probe7 hangs/fails -> exit 1 (blocker evidence)
set -u
cd "$(dirname "$0")/.."
HERE=$(pwd)/scripts
mkdir -p results logs

BASE_TREE=${BASE_TREE:-/root/FlagGems}
CAND_TREE=${CAND_TREE:-/root/FlagGems-candidate}
export ASCEND_RT_VISIBLE_DEVICES=${ASCEND_RT_VISIBLE_DEVICES:-2}
PY=python3

SUMMARY=results/run_all_summary.json
declare -A RC

phase() { # name, expected_rc, cmd...
  local name=$1 expect=$2; shift 2
  echo "=== [$name] $* ===" | tee -a logs/run_all.log
  "$@" > "logs/$name.log" 2>&1
  local rc=$?
  RC[$name]=$rc
  echo "[$name] rc=$rc (expected=$expect)" | tee -a logs/run_all.log
}

source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null || true

# ---- 0. environment record ----
phase env_record 0 $PY "$HERE/env_record.py" --out results/env_record.json

# ---- 1. dispatch/registration/hit evidence (baseline tree) ----
phase probe1_dispatch 0 env PYTHONPATH=$BASE_TREE/src $PY "$HERE/probe1_dispatch.py" --out results/probe1_dispatch.json

# ---- 2. comparator device-independent selftests ----
phase comparator_selftest 0 $PY "$HERE/comparator.py"
phase comparator_negative 0 $PY "$HERE/test_comparator_negative.py"

# ---- 3. accuracy matrix: inject-fail (expected exit 1), baseline, candidate ----
phase accuracy_inject 1 env PYTHONPATH=$BASE_TREE/src $PY "$HERE/accuracy_matrix.py" --out results/accuracy_matrix_inject.json --tree-label baseline --inject-fail
phase accuracy_baseline X env PYTHONPATH=$BASE_TREE/src $PY "$HERE/accuracy_matrix.py" --out results/accuracy_matrix_baseline.json --tree-label baseline
phase accuracy_candidate X env PYTHONPATH=$CAND_TREE/src $PY "$HERE/accuracy_matrix.py" --out results/accuracy_matrix_candidate.json --tree-label candidate

# ---- 4. performance matrix: 3 independent processes per (config, tree) ----
for rep in 1 2 3; do
  phase perf_native_r$rep 0 env PYTHONPATH=$BASE_TREE/src $PY "$HERE/perf_matrix.py" --config native --tree-label baseline --out results/perf_native_r$rep.json
done
for cfg in gems_full gems_selective; do
  for tree in $BASE_TREE $CAND_TREE; do
    tag=$([ "$tree" = "$BASE_TREE" ] && echo baseline || echo candidate)
    for rep in 1 2 3; do
      phase perf_${cfg}_${tag}_r$rep X env PYTHONPATH=$tree/src $PY "$HERE/perf_matrix.py" --config $cfg --tree-label $tag --out results/perf_${cfg}_${tag}_r$rep.json
    done
  done
done

# ---- 5. scaling + overhead attribution (baseline tree) ----
phase probe3_scaling_hits 0 env PYTHONPATH=$BASE_TREE/src $PY "$HERE/probe3_scaling_hits.py" --out results/probe3_scaling_hits.json
phase probe5_overhead 0 env PYTHONPATH=$BASE_TREE/src $PY "$HERE/probe5_overhead_attribution.py"

# ---- 6. AdamW correctness + perf ----
phase adamw_check X env PYTHONPATH=$BASE_TREE/src $PY "$HERE/adamw_check.py" --out results/adamw_check.json
phase probe6_adamw_perf 0 env PYTHONPATH=$BASE_TREE/src $PY "$HERE/probe6_adamw_perf.py"

# ---- 7. small model: 3 configs x 3 reps (baseline) + candidate full/selective x 3 reps ----
mkdir -p results/small_model
for rep in 1 2 3; do
  for cfg in native gems_full gems_selective; do
    phase small_${cfg}_baseline_r$rep X env PYTHONPATH=$BASE_TREE/src $PY "$HERE/small_model.py" --config $cfg --tree-label baseline --out results/small_model/${cfg}_baseline_r$rep.json
  done
done
for rep in 1 2 3; do
  for cfg in gems_full gems_selective; do
    phase small_${cfg}_candidate_r$rep X env PYTHONPATH=$CAND_TREE/src $PY "$HERE/small_model.py" --config $cfg --tree-label candidate --out results/small_model/${cfg}_candidate_r$rep.json
  done
done

# ---- 8. platform blocker candidates (single trigger each) ----
phase probe7_platform_blockers X env PYTHONPATH=$BASE_TREE/src $PY "$HERE/probe7_platform_blockers.py"

# ---- 9. multi-card: DDP 2-rank x 3 configs; FSDP2 probe (native) ----
for cfg in native gems_full gems_selective; do
  phase probe8_ddp_$cfg X env PYTHONPATH=$BASE_TREE/src ASCEND_RT_VISIBLE_DEVICES=2,3 \
    torchrun --nproc_per_node=2 "$HERE/probe8_multicard.py" --config $cfg --mode ddp --out results/probe8_ddp_${cfg}.json
done
phase probe8_fsdp2_native X env PYTHONPATH=$BASE_TREE/src ASCEND_RT_VISIBLE_DEVICES=2,3 \
  torchrun --nproc_per_node=2 "$HERE/probe8_multicard.py" --config native --mode fsdp2 --out results/probe8_fsdp2_native.json

# ---- summary ----
$PY - "$SUMMARY" <<'EOF'
import glob, json, sys
out = {}
for k in ("env_record","probe1_dispatch","comparator_selftest","comparator_negative","accuracy_inject","accuracy_baseline","accuracy_candidate","probe3_scaling_hits","probe5_overhead","adamw_check","probe6_adamw_perf","probe7_platform_blockers","probe8_ddp_native","probe8_ddp_gems_full","probe8_ddp_gems_selective","probe8_fsdp2_native"):
    out[k] = open(f"logs/{k}.log").read().strip().splitlines()[-1][:120] if __import__("os").path.exists(f"logs/{k}.log") else "missing"
perf = {}
for f in sorted(glob.glob("results/perf_*.json")):
    try:
        d = json.load(open(f))
        perf[f.split("/")[-1]] = d["results"]["_meta"]["all_ok"]
    except Exception as e:
        perf[f.split("/")[-1]] = f"parse-error: {e}"
small = {}
for f in sorted(glob.glob("results/small_model/*.json")):
    try:
        d = json.load(open(f))
        small[f.split("/")[-1]] = {"params_all_npu": d.get("params_all_npu_before_optim"), "grads_npu": d.get("grads_all_on_npu"), "losses_head": d.get("losses", [])[:3]}
    except Exception as e:
        small[f.split("/")[-1]] = f"parse-error: {e}"
json.dump({"phase_logs_tail": out, "perf_all_ok": perf, "small_model": small}, open(sys.argv[1], "w"), indent=1)
print(json.dumps(out, indent=1))
EOF
echo "run_all complete; summary at $SUMMARY"
