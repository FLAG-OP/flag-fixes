# Results

Small evidence logs captured on the local PPU-ZW810E device
(torch 2.11.0, triton 3.6.0, cuda dispatch key, 2026-12-03/04):

- `repro-prefix-2026-12-03.log` — `tests/repro_conv2d_same_stride.py`
  against the unfixed site-packages flag_gems build; exit 1 with the
  reported AssertionError.
- `repro-postfix-2026-12-03.log` — same script against the patched target
  tree; exit 0, max_diff=0.0 versus the pre-enable native torch oracle.
- `regression-postfix-2026-12-05.log` — `tests/test_conv_same_padding.py`
  (second review round), 29/29 passed. Adds the two reviewer cases
  (`F.conv2d(..., padding='same', stride=(1,))` and
  `F.conv2d(..., padding='same', dilation=(2,))` on a 6x6 input) and the
  single-element numeric-padding boundaries (`stride=(1,)`,
  `dilation=(2,)`, `padding=(1,)`), all exact (max_abs_err=0.0) against the
  pre-enable native reference; the rest of the matrix is unchanged from the
  2026-12-04 run.
- `regression-postfix-2026-12-04.log` — `tests/test_conv_same_padding.py`
  (review-round revision), 23/23 passed. Every case compares the flag_gems
  run against a native reference computed and stored BEFORE
  `flag_gems.enable()`; per-case shape and max abs error are printed
  (fp32 <= 1.2e-7; even kernels k=2/k=4, non-square inputs, dilation 2/3
  exact; bf16/fp16 <= 1 ulp of the dtype).
- `regression-postfix-2026-12-03.log` — SUPERSEDED first revision of the
  regression run. Its "native" reference was computed after
  `flag_gems.enable()`, so both sides went through flag_gems (reviewer
  finding on PR #19, commit b13c0787). Kept unmodified for the audit
  trail; do not cite it as parity evidence.
- `callers-postfix-2026-12-03.log` — `tests/test_conv_callers.py`
  (AlignVisionModel), exit 0, max_diff=5.78e-23. The oracle in this script
  is computed pre-enable; unaffected by the review finding.
- `verify-2026-12-05.json` — `flag-fixes verify` after the second review
  round (all three declared commands rc=0, passed=true), against the
  plan-target tree patched with the updated
  `patches/conv-same-tuple-stride.patch` (sha256
  `7333754b01c44bb175a3cb2f7436c5a256111fef90295446d4d479cf6144df9e`).
  Recorded against the local verification worktree commit
  (`c98ea46...`, with the synced fix sources uncommitted in that worktree);
  not the PR commit.
- `verify-2026-12-04.json` — `flag-fixes verify conv-same-tuple-stride`
  through the repository tool after the review fix (all three declared
  commands rc=0, passed=true), against a locally committed verification
  worktree (source_commit `c98ea46...` is that local commit, not the PR
  commit).
- `verify-2026-12-03.json` — the pre-review verify run (source_commit
  `fe5d8b8...`); historical, executed with the superseded regression
  script.

Each log records the loaded `flag_gems.__file__` so the tested tree is
unambiguous. `flag-fixes check conv-same-tuple-stride` against a pristine
FlagGems `0d95c2092` target passed baseline-hash staging (both target files
matched `before_sha256`). No container-side x-benchmark run was executed in
this environment.
