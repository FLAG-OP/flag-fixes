# conv1d/conv2d padding='same' tuple-stride fix

- ID: `conv-same-tuple-stride`
- Status: draft (not deployable)
- Owner: unassigned
- Upstream: none yet (flagos-ai/FlagGems PR #1985 attempted the same change and
  was closed unmerged on 2026-03-17)
- Affected layer: FlagGems vendor-agnostic `src/flag_gems/ops/conv2d.py` and
  `src/flag_gems/ops/conv1d.py` string-padding wrapper branch
- Backends: any dispatch key that uses the common conv wrappers (verified on
  PPU-ZW810E via the cuda dispatch key); no hardware verification claim

## Problem

`F.conv2d` expands int arguments to lists before the `aten.conv2d.padding`
entry, but explicitly passed single-element sequences — `stride=(1,)`,
`dilation=(2,)` — reach the wrapper as-is as `[1]` / `[2]`, and native torch
broadcasts them to both spatial dims. `nn.Conv2d.forward` also forwards its
tuple attributes (`stride=(1, 1)`, `dilation=(1, 1)`). The flag_gems
wrapper checked the raw argument:

```python
assert stride == 1, "Doesn't support any stride values other than 1 \
    in padding = 'same' mode, received stride value {stride}"
```

`(1, 1) != 1`, so every `nn.Conv2d(padding='same')` module crashed under
flag_gems even though the actual stride is unit, and any single- or
two-element sequence raised `AssertionError` or, after the round-1 fix
without length-1 handling, `ValueError: not enough values to unpack`. The
same branch then used the raw `stride`/`dilation` in the output-size
formulas, which with sequences would produce wrong sizes or a `TypeError`.
The numeric-padding path inside `Conv2d.forward` had the same
two-element-only unpacking (`F.conv2d(stride=(1,), padding=0)` also
crashed).

This is exactly the failure reported for `kakaobrain/align-base`
(x-benchmark `run_model.py`, 2026-09-01 live): the model's vision tower is
an EfficientNet whose convolutions are all built as
`nn.Conv2d(..., padding="same")`.

## Fix

Normalize `stride` and `dilation` per dimension before the string-padding
handling in `conv2d` — expanding length-1 sequences to both spatial dims,
matching aten's broadcast — assert per dimension, use the per-dimension
scalars in the output-size formulas, and pass the normalized values to
`Conv2d.apply`. `Conv2d.forward` expands length-1 stride/padding/dilation
sequences the same way for the numeric-padding path. Make the rejection
message an f-string so the actual stride value is shown. In `conv1d`, the
same assert bug is fixed against the already-normalized `stride_width`
(`nn.Conv1d` forwards `stride=(1,)`). `conv3d` already asserted per
dimension and is untouched.

A genuine `stride > 1` with `padding='same'` remains rejected — native torch
rejects it in both `nn.Conv2d` and the C++ convolution path
("padding='same' is not supported for strided convolutions"), so there is no
torch baseline to match for TF-style strided 'same' behavior.

## Verification

All on PPU-ZW810E (torch 2.11.0, triton 3.6.0), native torch as the oracle
computed and stored before `flag_gems.enable()`:

| Script | Pre-fix | Post-fix |
| --- | --- | --- |
| `tests/repro_conv2d_same_stride.py` | exit 1, AssertionError (`results/repro-prefix-2026-12-03.log`) | exit 0, max_diff=0.0 (`results/repro-postfix-2026-12-03.log`) |
| `tests/test_conv_same_padding.py` | — | 29/29 passed (`results/regression-postfix-2026-12-05.log`) |
| `tests/test_conv_callers.py` (AlignVisionModel forward) | — | exit 0, max_diff=5.78e-23 (`results/callers-postfix-2026-12-03.log`) |

The regression compares every case against a pre-enable native reference on
identical weights and inputs and reports per-case shape and max abs error:
fp32 cases are 0.0 (k=1: 1.19e-7) — including even kernels k=2/k=4,
non-square inputs, dilation 2/3, groups, and the single-element sequences
`stride=(1,)` / `dilation=(2,)` / `dilation=[2]` in both 'same' and
numeric-padding forms; bf16/fp16 deviations are one ulp of the dtype
(rounding order). Rejection parity is recorded on both
sides: stride>1 with 'same' raises under native torch and still raises
under flag_gems. The first regression revision (2026-12-03) compared
flag_gems against itself after `enable()` — a reviewer finding on PR #19;
that log is kept superseded in `results/` and is not parity evidence.

## Limits

- `hardware_status` stays unverified: the container-side x-benchmark model
  regression demanded by problem.md was not run in this environment.
- Vendor-backend conv overrides (`runtime/backend/_*/ops/conv*.py`) may
  carry the same pattern and are intentionally out of scope.
- `deployable=false`, `owner=null` until platform acceptance and maintainer
  review.
