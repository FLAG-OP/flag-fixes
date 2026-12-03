# Results

Small evidence logs captured on the local PPU-ZW810E device
(torch 2.11.0, triton 3.6.0, cuda dispatch key, 2026-12-03):

- `repro-prefix-2026-12-03.log` — `tests/repro_conv2d_same_stride.py`
  against the unfixed site-packages flag_gems build; exit 1 with the
  reported AssertionError.
- `repro-postfix-2026-12-03.log` — same script against the patched target
  tree; exit 0, max_diff=0.0 versus native torch.
- `regression-postfix-2026-12-03.log` — `tests/test_conv_same_padding.py`,
  22/22 passed.
- `callers-postfix-2026-12-03.log` — `tests/test_conv_callers.py`
  (AlignVisionModel), exit 0, max_diff=5.78e-23.
- `verify-2026-12-03.json` — `flag-fixes verify conv-same-tuple-stride`
  through the repository tool (all three declared commands rc=0,
  passed=true), against a locally committed verification worktree
  (source_commit `fe5d8b8...` is that local commit, not the PR commit).

Each log records the loaded `flag_gems.__file__` so the tested tree is
unambiguous. `flag-fixes check conv-same-tuple-stride` against a pristine
FlagGems `0d95c2092` target passed baseline-hash staging (both target files
matched `before_sha256`). No container-side x-benchmark run was executed in
this environment.
