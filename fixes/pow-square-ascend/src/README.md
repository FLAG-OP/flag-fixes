# 可选源码快照

- `src/flag_gems/runtime/backend/_ascend/ops/pow.py.before`：patch 基线（pristine）快照，sha256 `6d919451a2abef5e9c78f95db0a8ba3dd074824bb80ec7bf88faf10a98f4db4b`，与 FlagGems 候选树 `c107b31` HEAD 及 problem30 实测文件同字节，可由上游 commit 追溯。
- `src/flag_gems/runtime/backend/_ascend/ops/pow.py`：修复后完整文件，sha256 `252098a0bac39d87f556f6ef19697c67b41106a39b7a8218efad57de6816ff77`，与 patch 应用结果逐字节一致（`flag-fixes check/plan` 暂存预演已校验，见 results/cli-check.log）。
