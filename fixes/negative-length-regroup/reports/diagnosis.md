# Diagnosis

# Diagnosis: why negative token-length regrouping was chosen

## Original problem and cost split

The problem29 target is the original BGE-M3 retrieval training entry on
ZW810E. Its first profiler attribution showed that GEMM and attention dominated
the step; the native baseline recorded 2,033.67ms of `aten::` device time per
step and 2,122.1ms no-profiler wall in the issue13 reconstruction. GEMM and
attention were therefore the first direction, while tokenize/H2D and dataloader
overhead were too small to explain the step.

## Routes that changed the judgment

### dW routing: local gain did not become a deployable gain

The first route targeted backward GEMM. A 12-shape FlagGems dW whitelist was
numerically safe in same-state checks, but whole-step paired runs showed only a
small signal (`-9.03ms` mean, CI spanning zero). It was not expanded to other
dW/dX shapes because the whole-step evidence did not support deployment.

### SDPA: rejected for the real training input

The second route targeted attention. A FlagGems SDPA candidate was rejected
after real-shape tests found a large additive-mask error, no support for
training dropout `0.1`, and reverse-layout limitations. The native attention
backend therefore remained the baseline.

### Padding shape: the decisive A/B/C experiment

The successful route changed the work sent to GEMM/attention instead of replacing
an operator. Although the dataset length-sorts rows, each hard-negative slot is
still encoded separately, so one long candidate makes its whole slot pay for the
longest token in that slot.

* **A, native slot encoding**: `negative_1/2/3` are encoded separately.
* **B, length sort but full width**: all negatives are sorted and restored to
  their slots, but every group retains the global padded width. This is a
  negative control: fixed-512 wall time increased to `2,172.53ms` versus
  `1,579.61ms` for A.
* **C, sort and crop per group**: each sorted group is cropped to its own
  maximum valid length. In the fixed-512 workload negative padded positions fell
  from A's `32,350` to C's `23,030`, and `Σ B×L²` fell from `10,791,350` to
  `8,237,690`.

The candidate only changes grouping before the encoder. It then scatters each
embedding back to its original `(query, negative slot)` position before loss.
This preserves anchor/positive/negative association, logits/labels, optimizer
and gradient-accumulation boundaries. CPU checks capture the real
`F.cross_entropy` inputs; native and candidate paths have identical logits and
labels. A deliberate swap of two candidate embeddings changes exactly the
corresponding logits columns.

Invalid masks fall back to A. The crop fast path requires every row to contain
only 0/1 values, at least one valid token, and exact right-padded
`1...10...0` layout. Left-padded, non-binary, all-zero, NaN/Inf, and empty
layouts therefore cannot discard valid tokens.

## Result and remaining limits

The benefit is a shape/workload reduction, not a new GEMM/attention kernel. On
the upstream-equivalent issue13 run, mean wall time fell from `2,103.13ms` to
`1,553.78ms` and mean `aten::` device time from `1,946.26ms` to
`1,408.97ms`. The 95% paired wall interval is `[-596.65, -502.05]ms`.

This is single-card, fixed-container evidence. It does not prove multi-card
behavior, other retrieval adapters, other sequence distributions, or HBM/matrix
efficiency. Quality checks are neutral for this workload, but the fix remains
draft and non-deployable.

The candidate flattens all hard negatives in one micro-batch, uses the real
tokenized `attention_mask` length for a stable sort, and splits them back into
the original number and size of groups. It then scatters each encoded candidate
back to its original index. This keeps the anchor/positive/negative association
and contrastive labels unchanged while only changing the group boundaries used
for the forward calls.

The implementation deliberately falls back to the original path when the adapter
does not expose tensor tokenization features or when negative lists are not
rectangular. This keeps other retrieval model adapters and future input formats
safe.
