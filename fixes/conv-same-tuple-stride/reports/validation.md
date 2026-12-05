# Validation

Environment: local PPU-ZW810E device (single card, `CUDA_VISIBLE_DEVICES=2`),
torch 2.11.0, triton 3.6.0, cuda dispatch key, 2026-12-03/04. The oracle in
every script is native torch, computed on the same device before
`flag_gems.enable()` registers anything. Each log records the loaded
`flag_gems.__file__` so the tested tree is unambiguous.

## Review round (PR #19, 2026-12-04)

The reviewer correctly found that the first revision of
`test_conv_same_padding.py` computed its reference after
`flag_gems.enable()`, making the comparison a self-check rather than a
parity check. The script was rewritten: modules and inputs are built once,
native references are computed and stored pre-enable, the identical calls
are rerun under flag_gems, and each case reports shape and max abs error.
The superseded 2026-12-03 log is kept unmodified in `results/` with a
warning header in `results/README.md`. The repro and caller scripts were
already correct (their oracles were computed pre-enable) and are unchanged.

## Review round 2 (PR #19, 2026-12-05)

The reviewer identified a further gap: single-element sequences reach the
wrapper as-is. `F.conv2d` expands int arguments to lists before the
`aten.conv2d.padding` entry, but an explicit `stride=(1,)` or
`dilation=(2,)` arrives as `[1]` / `[2]`, and native torch broadcasts it to
both spatial dims. The round-1 fix only handled two-element sequences, so
these calls raised `ValueError: not enough values to unpack` in both the
unfixed and round-1 trees (confirmed on device), while `stride=1` works
because the C++ layer normalizes it to `[1, 1]`. The numeric-padding path
inside `Conv2d.forward` had the same two-element-only unpacking
(`F.conv2d(stride=(1,), padding=0)` also crashed).

The fix now expands length-1 stride/dilation/padding sequences in both the
string-padding wrapper branch and `Conv2d.forward`, and passes the
normalized per-dimension values to `Conv2d.apply`. Both reviewer cases plus
numeric-path boundaries were verified against the pre-enable native oracle
(`results/regression-postfix-2026-12-05.log`, 29/29).

## Pre-fix reproduction (baseline `0d95c20928ae2002d7d51f6d2df3307eb11bd8a3`)

| Script | Tree | Result |
| --- | --- | --- |
| `tests/repro_conv2d_same_stride.py` | unfixed site-packages build | exit 1, `AssertionError: Doesn't support any stride values other than 1 in padding = 'same' mode ...` (`results/repro-prefix-2026-12-03.log`) |
| interactive `nn.Conv1d(kernel_size=3, padding='same')` forward | unfixed site-packages build | exit 1, same AssertionError (`results/conv1d-prefix-2026-12-03.log`) |

The conv2d failure matches problem.md's 2026-09-01 live container log
(`conv2d.py:669`).

## Post-fix parity (patched target tree, patch result identical to `src/` snapshot)

`tests/test_conv_same_padding.py` — exit 0, 29/29 passed
(`results/regression-postfix-2026-12-05.log`). Every case compares the
flag_gems output with the pre-enable native reference on identical weights
and inputs:

| Group | max abs error vs native |
| --- | --- |
| conv2d fp32: k=3 8x8 (reported shape), non-square 7x9, k=5, groups=2, no-bias, even kernels k=2 (8x8) and k=4 (9x9), dilation (2,2) tuple and int 3 | 0.0 (k=1 case: 1.19e-7) |
| `F.conv2d` fp32: int stride 1, tuple (1,1), list [1,1], dilation (2,2) | 0.0 |
| `F.conv2d` fp32 single-element sequences, 'same' padding: `stride=(1,)`, `dilation=(2,)`, `dilation=[2]` on a 6x6 input (the two reviewer cases are the first two) | 0.0 |
| `F.conv2d` fp32 single-element sequences, numeric padding: `stride=(1,)`, `dilation=(2,)`, `padding=(1,)` | 0.0 |
| conv1d fp32: tuple stride (1,), dilation tuple | 0.0 |
| conv2d bf16 224x224 | 1.56e-2 = 1 bf16 ulp at magnitude ~2.8 |
| conv1d bf16 | 7.81e-3 = 1 bf16 ulp at magnitude ~1-2 |
| conv2d fp16 16x16 | 1.95e-3 = 1 fp16 ulp |

Low-precision deviations are pure rounding-order effects (flag_gems
accumulates in fp32 and rounds in a different order than the native
kernel); tolerances are set to two ulp at magnitudes up to 4 while the
measured deviations stay at one ulp.

Rejection parity (recorded on both sides): `F.conv2d(..., padding='same')`
with stride 2, (2,2), (1,2) and `F.conv1d` with stride 2 — native torch
raises RuntimeError ("padding='same' is not supported for strided
convolutions") and flag_gems raises the same class of rejection after the
fix.

Caller level: `tests/test_conv_callers.py` builds `AlignVisionModel` from
`AlignVisionConfig` with random weights (the exact vision tower of
`kakaobrain/align-base`, no weights download) and compares one full forward
against the pre-enable native oracle — max_diff=5.78e-23
(`results/callers-postfix-2026-12-03.log`).

## Patch/source consistency

`git apply --check` is clean on the baseline; after `git apply`, both target
files are byte-identical to the `src/flag_gems/ops/` snapshots
(`installation_status: source-checked`). `flag-fixes check
conv-same-tuple-stride --target <pristine FlagGems 0d95c2092 tree>` passed
baseline-hash staging, and `flag-fixes verify` ran all three declared
commands through the repository tool with passed=true
(`results/verify-2026-12-05.json`, round-2 patch; round-1 record kept as
`results/verify-2026-12-04.json`; both recorded against the local
verification worktree commit, not the PR commit).

## Not covered / remaining

- The container-side x-benchmark regression demanded by problem.md
  (`run_model.py --models kakaobrain/align-base` with the full top515 model
  list and result root) was not executed in this environment; this evidence
  is local functional and parity verification only.
- `hardware_status` stays unverified; `deployable` stays false.
- Vendor-backend conv override files were not touched.
