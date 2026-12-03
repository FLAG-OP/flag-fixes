# Patch

`conv-same-tuple-stride.patch` targets (relative to the FlagGems source root,
baseline `0d95c20928ae2002d7d51f6d2df3307eb11bd8a3`, git describe
`v5.4.0-2-g0d95c2092`):

```text
src/flag_gems/ops/conv1d.py
src/flag_gems/ops/conv2d.py
```

The source snapshots under `src/flag_gems/ops/` are the expected post-patch
content; `git apply` of the patch on the baseline reproduces them byte for
byte (verified with `git apply --check` + `diff`).
