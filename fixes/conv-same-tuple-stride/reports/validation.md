# Validation

Environment: local PPU-ZW810E device (single card, `CUDA_VISIBLE_DEVICES=2`),
torch 2.11.0, triton 3.6.0, cuda dispatch key, 2026-12-03. The oracle in
every script is native torch, computed on the same device before
`flag_gems.enable()` registers anything. Each log records the loaded
`flag_gems.__file__` so the tested tree is unambiguous.

## Pre-fix reproduction (baseline `0d95c20928ae2002d7d51f6d2df3307eb11bd8a3`)

| Script | Tree | Result |
| --- | --- | --- |
| `tests/repro_conv2d_same_stride.py` | unfixed site-packages build | exit 1, `AssertionError: Doesn't support any stride values other than 1 in padding = 'same' mode ...` (`results/repro-prefix-2026-12-03.log`) |
| interactive `nn.Conv1d(kernel_size=3, padding='same')` forward | unfixed site-packages build | exit 1, same AssertionError (`results/conv1d-prefix-2026-12-03.log`) |

The conv2d failure matches problem.md's 2026-09-01 live container log
(`conv2d.py:669`).

## Post-fix (patched target tree, patch result identical to `src/` snapshot)

| Script | Result |
| --- | --- |
| `tests/repro_conv2d_same_stride.py` | exit 0, max_diff=0.00e+00 (`results/repro-postfix-2026-12-03.log`) |
| `tests/test_conv_same_padding.py` | exit 0, 22/22 passed (`results/regression-postfix-2026-12-03.log`) |
| `tests/test_conv_callers.py` | exit 0, AlignVisionModel pooler_output max_diff=5.78e-23 (`results/callers-postfix-2026-12-03.log`) |

Regression matrix (`test_conv_same_padding.py`), all compared element-wise
against native torch (rtol 1e-3, atol 1e-3) plus exact shape checks:

- conv2d via `nn.Conv2d(padding='same')`: k=3 (the reported shape), odd
  input 7x9, k=1, k=5, even k=2, dilation tuple (2,2) and int 2, groups=2,
  bias on/off, fp32/bf16/fp16.
- conv2d via `F.conv2d(padding='same')`: int stride 1, tuple (1,1), list
  [1,1], tuple dilation (2,2).
- conv1d via `nn.Conv1d(padding='same')`: tuple stride (1,), dilation tuple,
  bf16.
- Rejection parity: `F.conv2d(..., padding='same')` with stride 2, (2,2) and
  (1,2) still raises, matching native torch's
  "padding='same' is not supported for strided convolutions".

The caller test builds `AlignVisionModel` from `AlignVisionConfig` with
random weights (the exact vision tower of `kakaobrain/align-base`, no
weights download) and compares one full forward against native torch.

## Patch/source consistency

`git apply --check` is clean on the baseline; after `git apply`, both target
files are byte-identical to the `src/flag_gems/ops/` snapshots
(`installation_status: source-checked`). `flag-fixes check
conv-same-tuple-stride --target <pristine FlagGems 0d95c2092 tree>` passed
baseline-hash staging, and `flag-fixes verify` ran all three declared
commands through the repository tool with passed=true
(`results/verify-2026-12-03.json`; recorded against the local verification
worktree commit, not the PR commit).

## Not covered / remaining

- The container-side x-benchmark regression demanded by problem.md
  (`run_model.py --models kakaobrain/align-base` with the full top515 model
  list and result root) was not executed in this environment; this evidence
  is local functional and parity verification only.
- `hardware_status` stays unverified; `deployable` stays false.
- Vendor-backend conv override files were not touched.
