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

`torch.nn.Conv2d(..., padding="same")` accepts stride values that are 1 in
every dimension, but its `forward` passes the module attributes to
`F.conv2d` as tuples: `stride=(1, 1)`, `dilation=(1, 1)`. The flag_gems
wrapper checked the raw argument:

```python
assert stride == 1, "Doesn't support any stride values other than 1 \
    in padding = 'same' mode, received stride value {stride}"
```

`(1, 1) != 1`, so every `nn.Conv2d(padding='same')` module crashed under
flag_gems even though the actual stride is unit. The same branch then used
the raw `stride`/`dilation` in the output-size formulas, which with tuples
would produce wrong sizes or a `TypeError`.

This is exactly the failure reported for `kakaobrain/align-base`
(x-benchmark `run_model.py`, 2026-09-01 live): the model's vision tower is
an EfficientNet whose convolutions are all built as
`nn.Conv2d(..., padding="same")`.

## Fix

Normalize `stride` and `dilation` per dimension before the string-padding
handling in `conv2d`, assert per dimension, and use the per-dimension
scalars in the output-size formulas; make the rejection message an f-string
so the actual stride value is shown. In `conv1d`, the same assert bug is
fixed against the already-normalized `stride_width` (`nn.Conv1d` forwards
`stride=(1,)`). `conv3d` already asserted per dimension and is untouched.

A genuine `stride > 1` with `padding='same'` remains rejected — native torch
rejects it in both `nn.Conv2d` and the C++ convolution path
("padding='same' is not supported for strided convolutions"), so there is no
torch baseline to match for TF-style strided 'same' behavior.

## Verification

All on PPU-ZW810E (torch 2.11.0, triton 3.6.0), native torch as the oracle
computed before `flag_gems.enable()`:

| Script | Pre-fix | Post-fix |
| --- | --- | --- |
| `tests/repro_conv2d_same_stride.py` | exit 1, AssertionError (`results/repro-prefix-2026-12-03.log`) | exit 0, max_diff=0.0 (`results/repro-postfix-2026-12-03.log`) |
| `tests/test_conv_same_padding.py` | — | 22/22 passed (`results/regression-postfix-2026-12-03.log`) |
| `tests/test_conv_callers.py` (AlignVisionModel forward) | — | exit 0, max_diff=5.78e-23 (`results/callers-postfix-2026-12-03.log`) |

The regression covers odd/even/1x1 kernels, odd input sizes, int/tuple/list
stride and dilation, groups, bias on/off, fp32/bf16/fp16, conv1d, and the
parity requirement that stride=2 (or mixed (1,2)) with 'same' still raises.

## Limits

- `hardware_status` stays unverified: the container-side x-benchmark model
  regression demanded by problem.md was not run in this environment.
- Vendor-backend conv overrides (`runtime/backend/_*/ops/conv*.py`) may
  carry the same pattern and are intentionally out of scope.
- `deployable=false`, `owner=null` until platform acceptance and maintainer
  review.
