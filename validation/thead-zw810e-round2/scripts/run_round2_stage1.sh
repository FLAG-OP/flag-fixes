#!/bin/bash
# ZW810E round-2 orchestrator (PR #8 follow-ups; issue #13 item 7 included).
# Every stage hard-stops without a PPU device: this repo does not claim
# results from environments that do not exist.
#
# Usage:  bash run_round2_stage1.sh <stage>
# Stages: adamw-stable-ref | flagscale-integration | gelu-tanh-residual |
#         f1f2-recheck | issue13-remeasure
set -u
STAGE=${1:-}
HERE="$(cd "$(dirname "$0")" && pwd)"
P29="$(cd "$HERE/../../thead-zw810e-problem29/scripts" && pwd)"
NLR="$(cd "$HERE/../../../fixes/negative-length-regroup" && pwd)"
OUT="$HERE/results"
mkdir -p "$OUT"

ppu_gate() {
  python3 - <<'EOF' || { echo "BLOCKED: no PPU/ZW810E device detected; results must not be produced elsewhere." >&2; exit 97; }
import importlib.util
spec = importlib.util.find_spec("torch")
if spec is None:
    raise SystemExit(1)
import torch
import torch_npu  # noqa
import os
if not (hasattr(torch, "npu") and torch.npu.is_available()):
    raise SystemExit(1)
print("PPU ok:", torch.__version__)
EOF
}

case "$STAGE" in
  adamw-stable-ref)
    ppu_gate
    cd "$P29" && mkdir -p results
    # existing round-12/13 gate (declared in adamw_stable_ref_v2.py)
    python3 adamw_stable_ref_v2.py > "$OUT/adamw_stable_ref_v4.log" 2>&1
    echo "stable-ref rc=$? (gate v3 proposal requires maintainer review BEFORE any acceptance use; see README item 1)"
    ;;
  flagscale-integration)
    ppu_gate
    : "${FLAGSCALE_TREE:?set FLAGSCALE_TREE to the FlagScale 89f342e6 worktree}"
    cd "$NLR"
    # fixed-seed native vs fused A/B; three independent processes each
    for arm in native fused; do
      for rep in 1 2 3; do
        if [ "$arm" = fused ]; then
          FLAGSCALE_FUSED_ADAMW=1 FLAGSCALE_FUSED_ADAMW_SEED=42 \
          PYTHONPATH="$FLAGSCALE_TREE" FLAGSCALE_DEVICE=cuda \
          python3 tests/replay_original_step4_numeric.py \
            --conf tests/bge_m3_issue13_upstream.yaml --device 0 \
            --warmup-steps 4 --target-step 4 --accum 4 --max-grad-norm 1.0 \
            --output "$OUT/flagscale_${arm}_rep${rep}.json"
        else
          PYTHONPATH="$FLAGSCALE_TREE" FLAGSCALE_DEVICE=cuda \
          python3 tests/replay_original_step4_numeric.py \
            --conf tests/bge_m3_issue13_upstream.yaml --device 0 \
            --warmup-steps 4 --target-step 4 --accum 4 --max-grad-norm 1.0 \
            --output "$OUT/flagscale_${arm}_rep${rep}.json"
        fi
      done
    done
    echo "NOTE: FLAGSCALE_FUSED_ADAMW env wiring is the pending integration work (README item 2) — this stage fails fast until build_optimizer integration lands."
    ;;
  gelu-tanh-residual)
    ppu_gate
    cd "$P29" && mkdir -p results
    python3 fail_attribution_v2.py > "$OUT/fail_attribution_v2_rerun.log" 2>&1
    echo "attribution rerun rc=$?"
    echo "long-step negative-tail A/B: run accuracy_closure.py / accuracy_hit_step.py with the round-2 configs and archive JSON; thresholds stay as declared (no gate change)."
    ;;
  f1f2-recheck)
    ppu_gate
    cd "$P29" && mkdir -p results
    echo "single-trigger isolation: see README item 5 for the exact shapes and the 300s no-compile-activity rule; controls must pass in the same session; NO retries."
    ;;
  issue13-remeasure)
    ppu_gate
    : "${ORIGINAL_TORCH_FL_CONTAINER:?set ORIGINAL_TORCH_FL_CONTAINER (docker/oci ref) — the historical 2549ms/2531ms scope only exists there}"
    cd "$NLR"
    bash -c "set -e; nohup true >/dev/null; docker run --rm $ORIGINAL_TORCH_FL_CONTAINER echo container-ok" || { echo "original container not runnable" >&2; exit 97; }
    echo "then run reproduce-the-three-paired-timings inside that container (see fixes/negative-length-regroup/README.md); archive both JSON arms plus logs."
    ;;
  *)
    echo "unknown stage: $STAGE (stages: adamw-stable-ref flagscale-integration gelu-tanh-residual f1f2-recheck issue13-remeasure)" >&2
    exit 9
    ;;
esac
