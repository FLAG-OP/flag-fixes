# Diagnosis: `padding='same'` branch crashes on tuple stride

## Reported failure

problem.md (2026-09-01 live, x-benchmark `run_model.py --models
kakaobrain/align-base`):

```text
File ".../flag_gems/ops/conv2d.py", line 669, in conv2d
assert stride == 1, "Doesn't support any stride values other than 1 ..."
AssertionError: Doesn't support any stride values other than 1 ...
-> Failed
```

The message renders the literal `{stride}` — the assert message was never an
f-string — so the failing stride value was not visible in the log.

## Root cause

`torch.nn.Conv2d._ConvNd.__init__` converts `stride`/`dilation` with
`_pair()`, and `forward` passes those attributes to `F.conv2d` unchanged.
`padding="same"` is legal in `nn.Conv2d` as long as every stride element is 1
(`conv.py`: `if padding == "same" and any(s != 1 for s in stride): raise`).
So a perfectly ordinary `nn.Conv2d(..., padding="same")` module reaches
flag_gems's overridden `aten.conv2d` wrapper with:

- `stride = (1, 1)` — a tuple
- `dilation = (1, 1)` — a tuple
- `padding = 'same'` — a string

The wrapper's string-padding branch did:

```python
assert stride == 1, "... {stride}"
```

`(1, 1) == 1` is `False` in Python, so the assert fired for every
`nn.Conv2d(padding='same')` call regardless of the actual stride. Had the
assert been removed without further change, the branch would still have been
wrong: `stride * (ih - 1)` with a tuple is sequence repetition, so the
output-size formulas would compute garbage or raise `TypeError`.

The same assert existed in `conv1d` (`nn.Conv1d` forwards `stride=(1,)`) with
the same failure mode; `conv3d` already normalized per dimension before
asserting and was correct.

Second review round (PR #19): the entry point reaches the wrapper in two
ways. `F.conv2d` expands int arguments to lists before `aten.conv2d.padding`
(`stride=1` arrives as `[1, 1]`), but explicitly passed single-element
sequences arrive as-is (`stride=(1,)` → `[1]`, `dilation=(2,)` → `[2]`), and
native torch broadcasts them to both spatial dims. A fix that only unpacks
two-element sequences therefore still raises
`ValueError: not enough values to unpack` for those calls — confirmed on
device in both the unfixed and the round-1 tree. The numeric-padding path
inside `Conv2d.forward` had the same two-element-only unpacking. The fix
consequently expands length-1 sequences in both places and passes the
normalized per-dimension values down to `Conv2d.apply`.

## Why the caller hits it

`kakaobrain/align-base` is a dual-encoder ALIGN model; its vision tower
(transformers `AlignVisionModel`, EfficientNet family) constructs every block
convolution as `nn.Conv2d(..., padding="same")` — expansion 1x1 convs,
squeeze-excite convs, and stride-1 depthwise convs. The first forward pass of
the vision tower therefore crashed under flag_gems, before any of the model's
other operators ran.

## Chosen fix and rejected alternatives

1. **Normalize per dimension, keep the torch contract (chosen).** Move the
   tuple/list normalization that `Conv2d.forward` already performs up into
   the string-padding branch, assert per dimension, use per-dimension
   scalars in the formulas, and render the message with an f-string. Real
   `stride > 1` in 'same' mode stays rejected, matching native torch (both
   `nn.Conv2d`'s check and the C++ convolution path raise
   "padding='same' is not supported for strided convolutions"). Minimal
   diff, no semantic invention, and the fix is verifiable against a torch
   oracle.
2. **Remove the assert and support same+stride>1 with TF semantics**
   (upstream PR #1985's direction, closed unmerged 2026-03-17). Rejected:
   native torch rejects this combination everywhere, so there is no GPU
   baseline to match and the extra output-size/padding-trim behavior would
   be unverifiable in this environment. The benchmark model does not need
   it.
3. **Fix the module side** (e.g. flatten stride in the registration shim).
   Rejected: the wrapper receives the same tuples from `F.conv2d`/direct
   `torch.conv2d` callers, not only from `nn.Conv2d`, so the wrapper is the
   right place.

## Scope and known limits

- Only `src/flag_gems/ops/conv1d.py` and `src/flag_gems/ops/conv2d.py`
  change. Triton kernels, dispatch registration, autograd, and the 'valid'
  branch are untouched.
- Vendor-backend conv overrides (`runtime/backend/_*/ops/conv*.py`) may
  repeat the pattern; they are separate targets per the repository's
  backend-splitting rule.
- The pre-existing trailing-trim direction for even-sized kernels in the
  'same' branch is retained; the post-fix regression includes an even-kernel
  (k=2) case and it matches native torch, so no change was needed there for
  the verified shapes.
