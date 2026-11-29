# Validation status

## Completed locally

Command:

```bash
python3 fixes/negative-length-regroup/tests/test_negative_length_regroup.py
```

Observed output:

```text
PASS: per-group width 72->48; embeddings, slots, logits, loss, and gradients
match; deliberate swap fails the backfill comparison
```

The test uses a deterministic mock encoder. It verifies that:

- the default path does not enter the regrouping branch;
- the opt-in path flattens the negative slots before tokenization;
- encoded candidates are restored to their original positions;
- the contrastive loss remains unchanged when encoder outputs are independent of
  padding and group composition.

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
had finite losses. The loss difference is expected because dropout consumes a
different number of RNG values under a different forward shape; short-horizon
quality and retrieval metrics are still pending.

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
and `861.31 ms` for C. GEMM (`mm`/`addmm`) fell `141.79 ms`; attention
forward/backward fell `67.74 ms`; copy, layer norm, GELU, and dropout also fell.
Thus the saving is dominated by shorter backward GEMM/attention shapes rather
than grouping overhead.

## Previously tested operator routes

The earlier dW Python-route candidate covered 12 whitelisted shapes and was
faster in 5/6 whole-step pairs with a 5.6 ms median saving; it was not expanded
to the highest-cost non-whitelisted dW/dX shapes in round 60. The earlier
FlagGems attention candidate was rejected for the real additive mask, training
dropout 0.1, and reverse-layout limits at S=214/228; no new attention backend
was available this round. These items therefore remain separate from the
negative-length candidate and are not evidence for deploying it.
