# Negative token-length regrouping

- ID: `negative-length-regroup`
- Status: draft (not deployable)
- Owner: unassigned
- Upstream: [FLAG-OP/flag-fixes#7](https://github.com/FLAG-OP/flag-fixes/issues/7)
- Affected layer: FlagScale text-retrieval hard-negative encoding
- Backends: Thead ZW810E candidate; no hardware verification yet

Within one micro-batch, BGE-M3 currently encodes each named negative slot as a
separate fixed-size group. Long-tail candidates can therefore make every group
pay for its longest member. This fix adds an opt-in mode that tokenizes all
hard negatives once, sorts them by their real `attention_mask` length, and puts
them back into fixed-size groups before encoding. The resulting embeddings are
scattered back to the original `(query, negative slot)` positions, so the
contrastive loss sees the same pairs. The default path is unchanged.

Enable it with `FLAGSCALE_NEGATIVE_LENGTH_REGROUP=1`. Keep it unset (or set it
to `0`) for the original-order A arm. This change only changes how candidates
are grouped for forward calls; it does not alter the dataset order, loss labels,
optimizer, or gradient-accumulation boundary.

Round 60 corrected the key implementation error: each sorted group is now
cropped to its own maximum valid token length, and only right-padded masks use
the fast path. On ZW810E, corrected C reduced 30-update short-training runs from
41.0 s to 35.5 s and a 512-token complete update from 1580 ms to 1382 ms. Full
held-out retrieval metrics were neutral, while deterministic 30-update parameters
accumulated small shape-dependent differences. Broader training/evaluation and
hardware counters remain outstanding; do not enable this in production yet.

The round-70 numeric replay rebuilt the precision diagnostic for this crop
path on the original optimizer step 4: forward embeddings and cross-entropy
logits are bitwise identical to native on the archived window, and the round-71/72
revisions add the per-tensor AdamW update summary, an acceptance mode,
and formal forward-finiteness and label checks.
See
[validation](reports/validation.md#original-optimizer-step-4-numeric-replay)
for the corrected harness, the per-item verdicts, and the open strict-bound
findings. This diagnostic does not by itself close the precision review; the
fix remains draft.

## Performance answer

| workload | timing method | baseline | corrected crop | delta | evidence |
| --- | --- | ---: | ---: | ---: | --- |
| ZW810E original upstream command | `profile_step_segments.py --steps 6 --skip 4 --prof-steps 4`; no-profiler wall is median of 6 steps; `aten::` device time is 4-step total / 4 | 2,103.13 ms wall, 1,946.26 ms device | 1,553.78 ms wall, 1,408.97 ms device | wall `-549.35 ms`, device `-537.29 ms` | [upstream-equivalent summary](results/issue13_upstream_equivalent_summary.json) |
| ZW810E continuous-loader issue13 run | 3 steps per process, median of steps 2–4, then mean of 3 processes | 2,115.10 ms wall, 2,033.64 ms device | 1,562.07 ms wall, 1,480.29 ms device | wall `-553.03 ms`, device `-553.35 ms` | [issue13 summary](results/issue13_summary.json) |
| ZW810E fixed four micro-batches | one in-process warmup, then one timed complete update | 1,579.61 ms wall | 1,382.21 ms wall | `-197.39 ms` | [round-62 summary](results/summary_r62.json) |

The upstream-equivalent run does not reach the 1-second target. It remains
distinct from the original 2,549ms wall / 2,531ms device report because the
exact historical container and source tree are unavailable; the reported delta
is therefore a current-native to candidate delta, not a 2,531ms cumulative
claim.

Short-horizon training and full held-out retrieval metrics were neutral. Read
[diagnosis](reports/diagnosis.md) for the rejected routes and
[validation](reports/validation.md) for commands, scope, and quality evidence.
