# Negative token-length regrouping

- ID: `negative-length-regroup`
- Status: draft (not deployable)
- Owner: unassigned
- Upstream: [FLAG-OP/flag-fixes#7](https://github.com/FLAG-OP/flag-fixes/issues/7)
- Affected layer: FlagScale text-retrieval hard-negative encoding
- Backends: Thead ZW810E candidate; no hardware verification yet

## How the optimization works

Within one micro-batch, BGE-M3 encodes each named negative slot
(`negative_1/2/3`) as a separate fixed-size group padded to the batch-wide
maximum, so every slot pays for its longest member. With
`FLAGSCALE_NEGATIVE_LENGTH_REGROUP=1` and
`FLAGSCALE_NEGATIVE_LENGTH_REGROUP_PADDING=crop`, the candidate instead
tokenizes all hard negatives once, sorts them by their real
`attention_mask` length, re-chunks them into fixed-size groups, and crops
each group to its own maximum valid token length. Encoded embeddings are
scattered back to their original `(query, negative slot)` positions before
the contrastive loss, so pairs and labels are unchanged; masks that are not
strictly right-padded (or are non-binary, all-zero, or empty) fall back to
the original path. The default path is untouched when the flag is unset.

On the real problem29 optimizer-step-4 window (four micro-batches), the
negative-example right-padded positions drop from **31,828 to 9,978**
([replay JSON](results/issue13/negative_length_crop_numeric_replay_original_step4_r70.json),
`crop_verification.per_micro`). Forward embeddings and cross-entropy logits
stay bitwise identical to native on that window — cropping right padding is
numerically exact in the forward pass.

## What it saves on ZW810E

| workload | timing method | baseline | corrected crop | delta | evidence |
| --- | --- | ---: | ---: | ---: | --- |
| ZW810E original upstream command (original loader window) | `profile_step_segments.py --steps 6 --skip 4 --prof-steps 4`; no-profiler wall is the median of 6 steps per process, mean of 3 processes; `aten::` device time is the 4 profiled steps / 4 | 2,103.13 ms wall, 1,946.26 ms device | 1,553.78 ms wall, 1,408.97 ms device | wall **-549.35 ms (26.12%)**, device -537.29 ms | [upstream-equivalent summary](results/issue13_upstream_equivalent_summary.json) |
| ZW810E continuous-loader issue13 run | 3 steps per process (skip 2), median per process, mean of 3 | 2,115.10 ms wall, 2,033.64 ms kernel | 1,562.07 ms wall, 1,480.29 ms kernel | wall -553.03 ms, kernel -553.35 ms | [issue13 summary](results/issue13_summary.json) |
| ZW810E fixed four micro-batches (problem29 512-token config) | one in-process warmup update, then one timed complete update | 1,579.61 ms wall | 1,382.21 ms wall | -197.39 ms | [round-62 summary](results/summary_r62.json) |

The A/B/C controls are part of the evidence: A encodes each slot separately,
B sorts and backfills but keeps the global padded width (slower than A:
2,172.53 ms on the fixed 512 workload), and C sorts and crops (1,382.21 ms).
Only C reduces the actual work; see
[validation](reports/validation.md#original-512-token-one-update-abc) for the
workload table (`Σ B×L`, `Σ B×L²`, padded positions).

Main result scope: single PPU-ZW810E card in the ZW810E compatibility
environment (torch 2.11.0 PPU build exposed as `cuda`, no torch-fl), real
`BAAI/bge-m3` weights, T2Ranking triplet-15 data, bf16, batch 10, gradient
accumulation 4, `max_length=512`, seed 42, `FL_FLAGGEMS=""`,
`FL_ADAMW_FUSED=0`; the crop arm adds
`FLAGSCALE_NEGATIVE_LENGTH_REGROUP=1 FLAGSCALE_NEGATIVE_LENGTH_REGROUP_PADDING=crop`.
### Reproduce the three paired timings

Use the ZW810E compatibility environment and a FlagScale test checkout at
`89f342e6` with this fix applied. Both arms import that same checkout.
Set the four absolute paths below to the manager repository, patched target,
BGE-M3 checkpoint and T2Ranking triplet-15 parquet directory. Select one idle
PPU. The example makes a local copy of the archived configuration and writes
both arms' JSON and console logs into a new results directory.

```bash
(
set -e
MANAGER=/path/to/flag-fixes
TARGET=/path/to/patched/FlagScale
MODEL=/path/to/bge-m3
DATA=/path/to/triplet-15
export CUDA_VISIBLE_DEVICES=0  # replace with the chosen idle card
export FLAGSCALE_DEVICE=cuda FL_FLAGGEMS="" FL_ADAMW_FUSED=0
export PYTHONPATH="$TARGET${PYTHONPATH:+:$PYTHONPATH}"
FIX="$MANAGER/fixes/negative-length-regroup"
RUN_DIR=$(mktemp -d "$PWD/pr8-profile.XXXXXX")
echo "Results: $RUN_DIR"
cd "$TARGET"
# Verify that this checkout contains the crop implementation before timing.
echo 'a68d1404810a0c0665637ad3abe17dd7b3ef4b72749c1c8ba094dd444f5f7093  flagscale/train/losses/retrieval.py' | sha256sum -c -

python - "$FIX/tests/bge_m3_issue13_upstream.yaml" "$RUN_DIR" "$MODEL" "$DATA" <<'PY'
import sys
from pathlib import Path
from omegaconf import OmegaConf

source, run_dir, model_dir, data_dir = sys.argv[1:]
cfg = OmegaConf.load(source)
cfg.model.model_path = model_dir
for key in ("path", "validation_path", "test_path"):
    cfg.data[key] = data_dir
cfg.output_dir = str(Path(run_dir) / "training")
OmegaConf.save(cfg, Path(run_dir) / "config.yaml")
PY

for rep in 1 2 3; do
    for arm in native crop; do
        unset FLAGSCALE_NEGATIVE_LENGTH_REGROUP FLAGSCALE_NEGATIVE_LENGTH_REGROUP_PADDING
        if [[ "$arm" == crop ]]; then
            export FLAGSCALE_NEGATIVE_LENGTH_REGROUP=1 FLAGSCALE_NEGATIVE_LENGTH_REGROUP_PADDING=crop
        fi
        python examples/retrieval/profile_step_segments.py \
            --conf "$RUN_DIR/config.yaml" --steps 6 --skip 4 --prof-steps 4 --device cuda \
            --out "$RUN_DIR/${arm}-${rep}.json" > "$RUN_DIR/${arm}-${rep}.log" 2>&1
    done
done
)
```

Compare the no-profiler wall time within each pair, then average the three
savings. The table above reports device time from the four profiled steps.
The [archived paired results](results/issue13_upstream_equivalent_summary.json)
include all six per-process measurements.

The paired ZW810E compatibility-environment runs complete the performance
evaluation for this development round. The measured saving of 549.35 ms per
step falls below the 1-second target. The historical Torch-FL run reported
2,549 ms/step wall time and 2,531 ms/step device time. The cumulative change
for each historical figure is unverified. A paired run in the original runtime
can establish those figures when the platform environment becomes available.
[Historical environment record](https://github.com/FLAG-OP/flag-fixes/issues/13#issuecomment-7333740741)

## Precision verdict on the accelerated path

The round-72 numeric replay runs original optimizer step 4 (micro-batches
16–19, window fingerprints matching the archived upstream records) with
explicit per-arm switches, independent per-micro capture, and isolated
AdamW snapshots. Forward embeddings, cross-entropy logits, and losses are
bitwise identical across arms. Accumulated gradients differ by `0.44%`
relative L2 (inside the documented bf16 floor). The strict per-tensor bound
on the AdamW update deltas fails (`204/391` tensors differ, `160` over the
per-tensor floor, `5.13%` concatenated relative L2) and acceptance exits 3;
post-update parameters stay within `4.9e-05` per-tensor relative L2. A CPU
standard-bf16-AdamW cross-check with the archived inputs reproduces both
write-backs exactly for element 28 of the layer-15 attention query bias.
[Single-element replay](reports/validation.md#bf16-adamw-replay-for-one-query-bias-element)
Broader multi-epoch/multi-card quality and hardware counters remain
outstanding; do not enable this in production yet.

Short-horizon training and full held-out retrieval metrics were neutral.
Read [diagnosis](reports/diagnosis.md) for the rejected routes and
[validation](reports/validation.md) for commands, scope, and quality
evidence.
