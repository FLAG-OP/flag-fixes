# 修复执行清单

| 步骤 | 状态 | 内容与完成条件 | 证据/原因 |
| --- | --- | --- | --- |
| 1 登记 | done | 稳定 ID、owner、issue、预期行为、边界 | `pointwise-cpu-scalar`；owner 待分配；来源 problem21（无上游 issue 号）；只影响 pointwise 层 CPU 0 维标量操作数路径，不改变纯设备行为。 |
| 2 基线 | done | 上游 commit、软件栈、目标文件 hash，可重建环境 | FlagGems `0d95c20928ae2002d7d51f6d2df3307eb11bd8a3`（v5.4.0-2-g0d95c2092）；`src/flag_gems/utils/pointwise_dynamic.py` before `e2c630c9…`、`src/flag_gems/ops/add.py` before `fb8c3c3b…`，见 fix.yaml targets。torch 2.11.0+v0.1.0.ppu2.1.0.oe / triton 3.5.0+gitcc5446cf / transformers 5.19.0。 |
| 3 复现 | done | 最小脚本、命令、原始错误及预期失败 | `tests/repro_cpu_scalar.py` 修复前退出码 1（sub/div/sub_ 均 ValueError Pointer argument …，与 problem21 逐字一致，`results/repro-baseline.log`）；真实链路 `tests/test_expand_mask_chain.py` 修复前退出码 1（`results/expandmask-baseline.log`）。 |
| 4 诊断 | done | 根因、方案、影响层和依赖关系 | 原生 TensorIterator cpu-scalar 规则在 flag_gems pointwise 层缺失；add.py 反方向搬移抵消修复；范围界定与已知缺口见 `reports/diagnosis.md`。 |
| 5 实现 | done | 最小 patch、基线及 patch/源码一致性 | patch 只改 `utils/pointwise_dynamic.py`（+25）与 `ops/add.py`（+16/−2）；基线上 `git apply --check` 干净，应用后与 `src/` 快照逐字节一致；patch sha256 见 fix.yaml。 |
| 6 验证 | done | 原复现、边界、回归、实际调用方；必要的性能/精度 | 三件套修复后全过（results/*-fixed.log）；FlagGems 官方回归 7619 passed / 193 skipped 无失败（`results/flaggems-regression-r3.log`）；回归用例与原生对齐口径见 fix.yaml evidence。容器 xbench e2e 未执行。 |
| 7 接入 | done | fix.yaml、安装/回滚检查、平台验收与 PR | fix.yaml 完整；`flag-fixes validate` 通过（见 PR 说明）；仍为 `draft / deployable=false`，`apply` 必须拒绝。 |
| 8 上游 | not-run | 贡献 PR、合入 commit、包含修复的发行版本 | 尚未向 FlagGems 上游发起 PR；problem21 未给出 issue 号。 |
