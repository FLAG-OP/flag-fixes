# Validation status

## Completed locally

Command:

```bash
python3 fixes/negative-length-regroup/tests/test_negative_length_regroup.py
```

Round-63 CPU regression output is archived in
`results/cpu_regression_r63.log`; it includes the source and patch hashes used
by that revision. Round-64 adds the training-order cross-entropy check below and
includes NaN/Inf, empty-width, and empty-batch mask tests.

Observed output:

```text
PASS: width 72->48; actual cross-entropy logits/labels match; negative-only
swap interchanges exactly two negative columns
```

The test uses a deterministic mock encoder. It verifies that:

- the default path does not enter the regrouping branch;
- the opt-in path flattens the negative slots before tokenization;
- encoded candidates are restored to their original positions;
- the crop fast path accepts only 0/1, non-empty, right-padded masks in their
  original dtype and falls back for other layouts, including left-padded,
  non-binary `[1, 0.25, 0]`, and all-zero counterexamples;
- NaN/Inf masks, an empty sequence width, and an empty batch all return to the
  native fallback instead of entering the crop branch;
- the contrastive loss remains unchanged when encoder outputs are independent of
  padding and group composition.
- both the native and candidate paths capture the actual `F.cross_entropy`
  inputs; logits match the production per-query `[positive, negatives]`
  ordering exactly, and labels are `[0, 3, 6]`;
- a negative-only swap of two distinguishable candidates interchanges exactly
  the corresponding two logits columns while labels and all other columns remain
  unchanged.
- NaN/Inf masks, an empty sequence width, and an empty batch all return to the
  native fallback instead of entering the crop branch.

## Not completed

- Broader multi-epoch/multi-card training-quality validation.
- More independent whole-entry and segment-attribution repetitions.
- HBM/matrix-unit hardware counters.

PCM/HBM counters remain separately blocked in PR8. This fix must remain
`deployable=false` and `hardware_status=unverified` until those A/B results are
available and reviewed.

## PPU smoke and microbenchmark

A minimal real-model check ran on PPU-ZW810E with `BAAI/bge-m3` and the T2Ranking
triplet-15 parquet shard. It used three rows and two negative slots:

```text
legacy loss  1.4054532
regroup loss 1.4048704
abs diff     5.83e-4
tokenize/encode calls 4 -> 3
```

The small loss delta is expected because different padding groups change the
floating-point execution; the pair association and labels remain unchanged.

The first round used global padding before indexing and was therefore a negative
control. Round 60 adds three modes:

- A (`legacy`): encode each negative slot separately.
- B (`regroup_full`): sort and backfill, but retain the global padded width.
- C (`regroup_crop`): sort, backfill, and crop each group to its own maximum
  valid token length.

The real-model benchmark records every forward shape. With rows 10/30/60 and
seed 42, the negative forward calls for C had padded widths `[256,181,104]`,
`[256,254,98]`, and `[256,234,89]`; legacy and B retained width 256 for every
negative group. Median timing was:

| rows | A ms | B ms | C ms | C minus A ms |
| ---: | ---: | ---: | ---: | ---: |
| 10 | 293.63 | 292.55 | 257.46 | -36.17 |
| 30 | 770.48 | 771.16 | 667.38 | -103.11 |
| 60 | 1474.67 | 1478.31 | 1233.07 | -241.60 |

C also reduced peak allocated memory: 9.45/26.83/50.82 GiB for A versus
8.03/22.69/42.08 GiB for C at rows 10/30/60.

This is a sensitivity check, not a deployment result. The candidate therefore
remains draft and unverified.

## Same-batch workload estimate and original-input shapes

The archived rows 10/30/60 microbenchmarks were re-tokenized with the same
model tokenizer and `max_length=256`. Legacy groups are `negative_1/2/3`; the
candidate sorts all hard negatives by descending token length and chunks them
by the original group size. B intentionally retains the global width:

| rows | A `Σ B×L` | B `Σ B×L` | C `Σ B×L` | A `Σ B×L²` | B `Σ B×L²` | C `Σ B×L²` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10 | 7,680 | 7,680 | 5,410 | 1,966,080 | 1,966,080 | 1,091,130 |
| 30 | 23,040 | 23,040 | 18,240 | 5,898,240 | 5,898,240 | 4,189,680 |
| 60 | 46,080 | 46,080 | 34,740 | 11,796,480 | 11,796,480 | 7,692,780 |

For the 160-row original-entry workload, negative padding across 16 micro-batches
was 115,270 positions for A, 122,790 for B (+6.52%), and 78,540 for C
(-31.87% versus A). Attention shape work was 28,065,010 for A, 31,411,470 for B
(+11.94%), and 15,618,640 for C (-44.35%). This matches the review's concern:
only C actually shortens the model input.

## Original-entry four optimizer-step A/B/C

The original `flagscale/train/train_retrieval.py` entry ran three independent
timed processes per arm after one separate one-optimizer-step warmup process per
arm. Each arm used `BAAI/bge-m3`, T2Ranking triplet-15, `max_samples=160`,
`batch_size=10`, `gradient_accumulation_steps=4`, one epoch, four optimizer
steps, 91,528 valid tokens, bf16, and dropout 0.1. Internal timing excludes
model load/checkpoint save but includes the final validation pass reported by
the entry.

| arm | elapsed reps | median | mean | peak memory |
| --- | --- | ---: | ---: | ---: |
| A legacy | 7.5, 7.5, 7.5 s | 7.5 s | 7.50 s | 17.44 GiB |
| B regroup_full | 7.6, 7.8, 7.6 s | 7.6 s | 7.67 s | 16.85 GiB |
| C regroup_crop | 6.8, 6.8, 6.8 s | 6.8 s | 6.80 s | 14.79 GiB |

The paired four-process delta (C minus A) was `-0.700 s` in all three pairs.
With only three timed processes and 0.1 s internal-time resolution, this is
consistent evidence rather than a high-power acceptance run. B was
`+0.167 s` on average with 95% paired-t interval `[-0.120, +0.454] s`.
Train losses were 1.017787 for A, 1.025214 for B, and 1.011438 for C; all runs
had finite losses. A possible cause is that dropout consumes a different number
of RNG values under a different forward shape; the deterministic dropout=0 runs
below still show small parameter differences, so this is not claimed as an exact
identity explanation.

## Short-horizon training quality

The corrected C arm ran three independent 3-epoch training processes (seeds 42,
43, 44). Each run had `max_samples=400`, 120 micro-batches, 30 optimizer steps,
bf16, and dropout 0.1. Internal elapsed excludes load/save and includes the
entry's final validation.

| arm | internal reps | mean | train loss mean | validation loss reps |
| --- | --- | ---: | ---: | --- |
| A legacy | 41.0, 41.0, 40.9 s | 40.97 s | 0.800917 | 3.458333, 3.447917, 3.447917 |
| C regroup_crop | 35.4, 35.5, 35.5 s | 35.47 s | 0.805366 | 3.447917, 3.447917, 3.447917 |

The paired C-A interval was `-5.6/-5.5/-5.4 s`, mean `-5.50 s`, and the paired-t
95% interval was `[-5.748, -5.252] s`. The small train-loss difference is not a
quality verdict because dropout consumes different RNG sequences under different
forward shapes.

## Retrieval metrics

Seed-42 A/C checkpoints and the base model were evaluated on the full held-out
test split with 1,486 queries, 3 hard negatives, batch 16, and max length 256.
Each metric record now contains provenance: the exact checkpoint path and
`model.safetensors` SHA-256, training seed 42, 3 epochs, 30 optimizer steps, the
exact evaluation-training source file, evaluation command, and prediction
archive SHA-256. The A/C checkpoint hashes are `6995364370666bce...7349f3` and
`9e611dea271d284c...e6ead7c0`. For each checkpoint, `AutoModel.from_pretrained`
was compared tensor-by-tensor to `safetensors.load_file("model.safetensors")`:
391/391 tensors were equal with max difference 0 and no non-finite values. See
`ppu_bge_m3_retrieval_checkpoint_reconciliation.json` and
`ppu_bge_m3_retrieval_eval_training_runs.json`.
Recall@1 was `0.73755/0.73957/0.73755` for base/A/C, MRR was
`0.84343/0.84455/0.84354`, and nDCG@10 was
`0.88300/0.88383/0.88308`; Recall@5/10/20 was 1.0 for all arms. Compared with
base, A changed 10 query ranks and C changed 15; C was Recall@1-neutral and
MRR-neutral to `1.12e-4`. These are training-noise-scale differences, not a
production benchmark.

## Deterministic long-horizon state

With dropout 0.0 and deterministic mode, seed-42 A/C ran 3 epochs and 30
optimizer steps. Internal elapsed was `41.7 s` versus `36.3 s`; train loss was
`0.740241` versus `0.740066`. The final checkpoints were not bitwise equal:
319 of 391 parameter tensors differed, with maximum absolute difference
`4.57763671875e-05` and no non-finite values. This is expected from different
batched GEMM/attention shapes and is recorded as a state-consistency limit, not
an accuracy failure.

## Segment attribution

`profile_step_segments.py` used the real batch/accumulation configuration, 3
timed steps after 1 warm-up, and 2 profiled steps per arm. The median whole step
was `1304.14 ms` for A and `1141.34 ms` for C (`-162.79 ms`, `-12.48%`).
Per-step medians were:

| segment | A ms | C ms | delta ms |
| --- | ---: | ---: | ---: |
| data | 0.53 | 0.70 | +0.17 |
| forward incl. tokenize/H2D | 428.56 | 401.50 | -27.06 |
| forward pure device | 378.23 | 348.53 | -29.70 |
| backward | 852.47 | 728.51 | -123.96 |
| clip + optimizer | 20.51 | 20.27 | -0.23 |

At the non-double-counted aten level, device kernel time was `981.00 ms` for A
and `861.31 ms` for C. The GEMM (`mm`/`addmm`) total difference was `141.79 ms`
over 2 profiled steps, or `70.90 ms` per step. The attention difference was
`67.74 ms` total, or `33.87 ms` per step. These operator totals are separate
from the already per-step backward segment saving of `123.96 ms`. Copy, layer
norm, GELU, and dropout also fell. Thus the saving is dominated by shorter
backward GEMM/attention shapes rather than grouping overhead.

## Original 512-token one-update A/B/C

Round 62 adds the problem29 `max_length=512` configuration with the same BGE-M3
model/data pipeline, batch 10, four micro-batches, bf16, gradient clipping, and
AdamW. Each independent process ran one in-process warmup update, then timed a
separate complete update from the first micro through AdamW completion. Model
load, data load, evaluation, and checkpoint save are excluded. The same four
micro-batches were used for A/B/C and each run records SHA-256 fingerprints of
the consumed token IDs, masks, and text; 20,790 valid tokens were consumed.

| arm | update ms reps | mean | tokens/s mean | peak memory |
| --- | --- | ---: | ---: | ---: |
| A legacy | 1581.05, 1582.88, 1574.89 | 1579.61 | 13,162 | 17.71 GiB |
| B regroup_full | 2173.41, 2170.17, 2174.03 | 2172.53 | 9,569 | 23.69 GiB |
| C regroup_crop | 1374.61, 1374.69, 1397.34 | 1382.21 | 15,042 | 16.77 GiB |

The paired C-A difference was `-206.44/-208.19/-177.54 ms`, mean `-197.39 ms`,
with paired-t 95% interval `[-240.15, -154.64] ms`. B was slower by a mean
`+592.93 ms`, confirming that sorting without group cropping increases work.
Across four micro-batches, negative padded positions were 32,350 for A, 50,040
for B (+54.68%), and 23,030 for C (-28.81%). Attention-shape `Σ B×L²` was
10,791,350 for A, 22,767,720 for B (+110.98%), and 8,237,690 for C
(-23.66%).
This timing applies to the tested configuration: fixed inputs are prefetched and
reused, each process warms up once, then times one complete update. Tokens/s is
the mean of per-run values.

## Previously tested operator routes

The earlier dW Python-route candidate covered 12 whitelisted shapes and was
faster in 5/6 whole-step pairs with a 5.6 ms median saving; it was not expanded
to the highest-cost non-whitelisted dW/dX shapes in round 60. The earlier
FlagGems attention candidate was rejected for the real additive mask, training
dropout 0.1, and reverse-layout limits at S=214/228; no new attention backend
was available this round. These items therefore remain separate from the
negative-length candidate and are not evidence for deploying it.

## Issue 13: original 512-token profiler and no-profiler repeat

This is the issue-13 workload, not the fixed-input round-62 benchmark: the
original loader stream is used, 3 timed steps follow 2 skips, and each profile
run contains one continuous profiler window. `capture_training_trace.py` and
`parse_training_trace.py` accumulate Chrome-trace `cat=="kernel"` events for
this round; the problem29 original instead read `key_averages()`
`aten::` `self_device_time_total`, so the two aggregations are not directly
comparable. The same seven capture passes have identical sample/token/mask
fingerprints. `FL_FLAGGEMS`
is empty and `FL_ADAMW_FUSED=0`; the profile-only config does not enable
FlagGems.

The original 2,531ms problem29 source was not available locally. The closest
pre-candidate reconstruction measured `2,033.67ms` kernel/step and `2,252.7ms`
profiled wall median, so a cumulative claim against exactly 2,531ms cannot be
made.

| group | kernel ms/step | no-profiler wall ms by rep | wall mean |
| --- | ---: | --- | ---: |
| historical / native | 2,033.67 | 2115.0, 2123.7, 2127.6 | 2122.1 |
| current / native | 2033.51, 2033.50, 2033.91 | 2112.8, 2119.2, 2113.3 | 2115.1 |
| current / crop | 1480.07, 1480.48, 1480.33 | 1549.1, 1552.4, 1584.7 | 1562.1 |

Paired wall savings were `-560.03ms` for historical→crop (95% CI
`[-597.50, -522.57]`) and `-553.03ms` for current-native→crop (95% CI
`[-605.74, -500.33]`). Paired kernel saving for current-native→crop was
`-553.35ms` (95% CI `[-554.07, -552.62]`). Raw analysis/meta files are under
`results/issue13/`; the Chrome traces are in the draft release archive
`pr8-issue13-raw-traces.tar.gz`.

The answer to issue 13 is **no**: no observed or stable full-step wall saving
reaches 1,000ms. By rep, current-native→crop saves `528.6-566.8ms`; historical→crop
saves `542.9-571.3ms`.

## Original optimizer step 4 numeric replay

Round 70 rebuilds this diagnostic after the review of `2025475d`. The previous
JSON (`negative_length_crop_numeric_replay_original_step4.json`) is retained as
history only and its numbers must not be quoted: its three arms shared one
environment, so the candidate never engaged the regroup branch and its losses,
logits, and gradients were bitwise identical to native by construction. Its
four capture records were aliases of one dictionary, which inflated the
negative-row count to 720 and produced slot indices up to 17. It also restored
all three arms from one shared AdamW snapshot whose `step` tensor was mutated
in place by each update, so the arms started their updates at steps 4, 5, and
6. The round-70 CPU checks
(`results/cpu_replay_fixes_r70.log`) reproduce the shared-snapshot mutation on
CPU and verify the fix.

The corrected harness (`tests/replay_original_step4_numeric.py`,
schema_version 2, source sha256
`0a0106057177fdcabe8e1031fc4e358414a678b0c44519d82a3363d0ce9c192b` was the
superseded revision; the round-70 script hash is recorded in
[`numeric_replay_provenance.json`](../results/issue13/numeric_replay_provenance.json)):

1. Sets the regroup environment explicitly per arm. Warmup, native, and
   native-repeat run with `FLAGSCALE_NEGATIVE_LENGTH_REGROUP=0`; only the
   candidate sets `FLAGSCALE_NEGATIVE_LENGTH_REGROUP=1` and
   `FLAGSCALE_NEGATIVE_LENGTH_REGROUP_PADDING=crop`. The environment each arm
   actually ran under is recorded in the JSON.
2. Gives every micro-batch an independent capture record and asserts the
   structure: five model calls per micro, exactly one cross-entropy capture,
   30 negative rows per micro, 120 per arm, negative slots only 0/1/2.
3. Verifies candidate engagement and crop hit. Each micro-batch records its
   actual negative forward widths and padded-position counts, and the run
   fails loudly when the candidate never crops.
4. Restores each arm from an independent deep copy of the AdamW snapshot and
   records the optimizer signature (step value, momentum hashes) before and
   after the update.
5. Recovers the original `(query, negative_slot)` of every candidate row from
   the replicated regroup permutation and checks it against the captured
   token-id hashes — no multiset matching.
6. Compares candidate-vs-native against the same-snapshot native-repeat
   calibration with the documented bound of four times that calibration; when
   the calibration is bitwise zero the bf16 re-rounding floor applies instead
   (8 x 2**-8 relative L2, and 8 x 2**-8 x the largest reference magnitude on
   max abs). Per-item verdicts, the first diverging tensor, and a per-tensor
   AdamW update summary are reported.
7. Supports `--acceptance`: the JSON carries an `overall_acceptance` verdict
   over the eight mandatory items (six precision verdicts plus
   forward-finiteness and label-expected checks, with non-finite values
   failing their items outright), and the process
   exits non-zero (3) when any mandatory item fails. Without the flag the run
   is diagnostic and precision failures stay in the JSON while the exit code
   only reflects structural failures (2).

The replay ran on one ZW810E PPU (Torch 2.11.0 PPU build, `cuda` shim, idle
card), real `BAAI/bge-m3` weights, BF16, `model.eval()` with all 73 Dropout
modules inactive, four warmup updates then optimizer step 4 over loader
micro-batches 16-19. The window reproduces the archived upstream fingerprints
exactly: valid tokens `8,200 / 7,578 / 8,270 / 11,458`. The crop path engaged
on every micro-batch and actually shortened the negative forwards:

| micro | native padded | candidate padded | candidate group widths |
| ---: | ---: | ---: | --- |
| 16 | 10,005 | 2,255 | 512 -> 65/184/512 |
| 17 | 6,376 | 2,776 | 512 -> 69/155/493 |
| 18 | 7,651 | 2,591 | 512 -> 66/167/512 |
| 19 | 7,796 | 2,356 | 512 -> 152/328/512 |

Row accounting is exact: 120 native and 120 candidate negative rows, zero
token-id mismatches, zero permutation mismatches. All three arms restored
step 4.0 and identical momentum hashes before their update, and step 5.0
after.

Precision verdicts (authoritative run: acceptance-mode rerun on the idle
card, exit code 3 because one mandatory item fails; the JSON records every
number below):

- **Forward path is bitwise identical**: all 120 candidate negative-row
  embeddings and all four cross-entropy logits match native with max absolute
  difference 0.0; the four losses are exactly equal across all three arms
  (`0.680176 / 0.825000 / 0.722754 / 0.759949`). With 0/1 right-padded masks,
  cropping padded columns is numerically exact in the forward pass.
- **Accumulated gradients**: candidate-vs-native flat max abs `3.91e-03`
  (pre-clip) and relative L2 `0.44%`, within the 3.125% bf16 re-rounding
  floor; the same-snapshot native-repeat calibration is bitwise zero on this
  card, so the floor bound applies.
- **AdamW parameter update (`after - before`)** — reported separately from
  the post-update parameters. Of 391 parameter tensors, 204 have update
  deltas that differ from native and 160 exceed the per-tensor 3.125% floor;
  concatenated, the update deltas differ by `5.13%` relative L2 with max abs
  `3.05e-05`. The worst single tensor is
  `backbone.encoder.layer.15.attention.self.query.bias` at `34.4%` relative
  L2. This verdict is reported as **fail** at the strict bound.
- **Post-update parameters**: 204 of 391 tensors differ; none exceeds the
  per-tensor floor — maximum `4.9e-05` relative L2
  (layer-22 `attention.self.value.bias`), concatenated `1.4e-06`. For
  training-objective scale, the deterministic 30-update comparison above
  already shows this class of shape-induced drift accumulating to `4.6e-05`
  max absolute difference with train loss `0.740241` vs `0.740066`. No
  NaN/Inf gradients, deltas, or parameters in any arm.
- **Forward finiteness and labels are formal acceptance items**: every
  captured embedding of all three arms, every cross-entropy logits tensor,
  and every loss must be finite, and the CE labels must be equal across arms
  and match the expected positive positions (`query * (1 + negative_slots)`).
  Both items pass on this run. The summaries propagate non-finite rows into
  every verdict, so a NaN in any compared group fails that item outright
  instead of slipping through the numeric bound.
- **Acceptance decision**: `overall_acceptance` is `false` with failed item
  `adamw_delta` only; the acceptance-mode process exit code was 3. Earlier
  acceptance runs failed the same single item with different per-tensor
  exceed lists (209/161 at `45807da`, 212/172 in the first round-71 rerun,
  204/160 now; flat relative L2 `5.2%`/`5.1%`/`5.1%`; worst tensor
  layer-6/layer-8/layer-15). Per-tensor exceed lists therefore move between
  runs while the aggregate picture is stable. Within one run the unchanged
  native path is bitwise self-consistent across arms (calibration zero);
  across processes even native losses shift in the last digits, which is why
  the report treats the within-run native-repeat calibration as the
  meaningful noise measure. The CPU regression `test_replay_fixes_cpu.py`
  pins the exit-code behaviour for the "capture success, `adamw_delta`
  failure" outcome (acceptance exit 3, diagnostic exit 0, structural exit 2,
  all-pass exit 0), the "NaN in a later comparison group" case (forward
  verdict fails, exit 3), and the "finite values, misaligned labels" case
  (`labels_expected` fails, exit 3).
- A supplementary run with a random-initialized full-size BGE-M3
  (`negative_length_crop_numeric_replay_original_step4_randominit_r70.json`,
  acceptance exit code 3) shows the same forward-exactness and records the
  stricter case where gradient re-rounding also exceeds the zero-calibration
  floor (`token_type_embeddings` reduction). It is a harness validation, not
  model evidence.

## Why the AdamW update deltas move: standard bf16 arithmetic, confirmed

An earlier revision of this report hypothesised an fp16 intermediate in the
backend optimizer. That hypothesis is **withdrawn**: it rested on comparing
the observed quanta against the bf16 grid at the wrong parameter magnitude.
For the audited element (`backbone.encoder.layer.15.attention.self.query.bias`,
element 28, θ ≈ `-0.00534`, magnitude bucket `2**-8`), the bf16 quantum is
`2**-15` and the fp16 quantum would be `2**-18` — the observed `3.05e-05`
differences are exactly bf16 quanta.

The confirmed mechanism is standard bf16 AdamW arithmetic. The round-72 fp64
emulation audit (`ulp_audit`) showed that the two arms' gradients at the
element differ by `2.09e-07`, their ideal fp64 updates differ by `3.44e-08`
(`0.0011` quanta), and the ideal bf16 rounding of both pre-rounding values
would be the same `-0.005340576` — while the crop arm writes
`-0.005371094`, one quantum further. Standard bf16 AdamW does not compute
that ideal value: it performs the moment and parameter updates in bf16, and
the intermediate rounding places the crop arm's write-back one quantum
lower. A CPU cross-check with the archived inputs (parameter, gradient,
step, momentum from `ulp_audit.per_arm`) under standard PyTorch bf16 AdamW
reproduces both PPU write-backs exactly — native `-0.005340576171875` and
crop `-0.00537109375` (review reproduction, re-verified in
`test_replay_fixes_cpu.py::check_bf16_adamw_cpu_replay`). The mechanism is
therefore confirmed as standard bf16 rounding, not a lower-precision
backend intermediate.

The strict acceptance verdict still fails on the update deltas (`204/391`
tensors differ, `160` over the per-tensor floor, `5.13%` concatenated
relative L2, worst tensor `34.4%`; acceptance exit code 3), and that finding
stays open in the verdicts. The effect on the training objective is bounded
by the post-update comparison above (`4.9e-05` worst per-tensor relative
L2, `1.4e-06` concatenated) and by the deterministic 30-update comparison
above (shape-induced drift accumulating to `4.6e-05` max absolute
difference, train loss `0.740241` vs `0.740066`).

Status is unchanged by this diagnostic: the fix remains
`draft / deployable=false` and `hardware_status=unverified`; the strict-bound
`adamw_delta` finding stays open in the verdicts and is not claimed as
accepted.

Raw JSON and provenance:
[`issue13/negative_length_crop_numeric_replay_original_step4_r70.json`](../results/issue13/negative_length_crop_numeric_replay_original_step4_r70.json),
[`issue13/negative_length_crop_numeric_replay_original_step4_randominit_r70.json`](../results/issue13/negative_length_crop_numeric_replay_original_step4_randominit_r70.json),
[`issue13/numeric_replay_provenance.json`](../results/issue13/numeric_replay_provenance.json).
Reproduction command:

```bash
CUDA_VISIBLE_DEVICES=6 PYTHONPATH=<FlagScale-89f342e6-tree> FLAGSCALE_DEVICE=cuda \
python3 fixes/negative-length-regroup/tests/replay_original_step4_numeric.py \
  --conf fixes/negative-length-regroup/tests/bge_m3_issue13_upstream.yaml \
  --device 0 --warmup-steps 4 --target-step 4 --accum 4 --max-grad-norm 1.0 \
  --acceptance \
  --output fixes/negative-length-regroup/results/issue13/negative_length_crop_numeric_replay_original_step4_r70.json
```

The acceptance-mode run and the CPU checks log their actual exit codes in
[`results/issue13/replay_acceptance_r72.log`](../results/issue13/replay_acceptance_r72.log)
(real weights 3, random-init 3, CPU checks 0).

## Install and rollback expectation

Because this entry is `deployable=false`, the manager must refuse installation.
The expected boundary command is:

```bash
flag-fixes --root . apply negative-length-regroup --target <FlagScale-source-root>
```

The expected result is a non-zero refusal that names the draft/non-deployable
state. Rollback is therefore also a refusal because no managed installation was
created:

```bash
flag-fixes --root . rollback --target <FlagScale-source-root>
```

Review/installation rehearsal is a source-level baseline check, not device
acceptance. To evaluate on a matched FlagScale source, apply
`patches/negative-length-regroup.patch` manually in a clean tree, verify
`fix.yaml.targets[*].after_sha256`, and remove it with `git checkout --`.

## Issue 13: upstream-equivalent command

The upstream command was rerun on the exposed PPU shim with
`FLAGSCALE_DEVICE=cuda` because the local training environment has no
`torch-fl`. Three independent native/crop pairs used
`profile_step_segments.py --steps 6 --skip 4 --prof-steps 4`; no-profiler wall
is the median of six steps and `aten::` device time is the four profiled steps
divided by four. Inputs are the original loader stream and text/token-ID/mask
signatures are recorded separately in original sample order.

| arm | wall ms reps | wall mean | device ms/step reps | device mean |
| --- | --- | ---: | --- | ---: |
| native | 2101.20, 2098.74, 2109.44 | 2103.13 | 1944.92, 1947.23, 1946.62 | 1946.26 |
| crop | 1547.15, 1533.14, 1581.04 | 1553.78 | 1452.57, 1386.46, 1387.88 | 1408.97 |

Paired wall savings were `-554.06/-565.60/-528.40ms` (mean `-549.35ms`, 95% CI
`[-596.65, -502.05]`). Paired device savings were
`-492.36/-560.77/-558.74ms` (mean `-537.29ms`, 95% CI
`[-633.98, -440.59]`). This still does not reach 1,000ms and is not the missing
original 2,549/2,531ms container.
