# 可选源码快照

- `src/flag_gems/runtime/backend/_ascend/ops/pow.py.before`：patch 基线（pristine）快照，sha256 `6d919451a2abef5e9c78f95db0a8ba3dd074824bb80ec7bf88faf10a98f4db4b`，与 FlagGems 候选树 `c107b31` HEAD 及 problem30 实测文件同字节，可由上游 commit 追溯。
- `src/flag_gems/runtime/backend/_ascend/ops/pow.py`：修复后完整文件（评审修订版：平方分支限定 float32 底数），sha256 `488c26eec6bef729bd836f26ae6618b817cbdcb397d2d2e8714c45fefe63a596`，与 patch 应用结果逐字节一致（`flag-fixes check/plan` 暂存预演与 `results/rollback-check.log` 正向应用均校验）。
