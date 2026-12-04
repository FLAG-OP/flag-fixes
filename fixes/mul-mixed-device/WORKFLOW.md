# 修复执行清单

| 步骤 | 状态 | 内容与完成条件 | 证据/原因 |
| --- | --- | --- | --- |
| 1 登记 | done | 稳定 ID、owner、issue、预期行为、边界 | `mul-mixed-device`；owner 待分配；problem17（xbench jina-embeddings-v2 设备不匹配）；只影响 FlagGems 通用 mul 的 `_select_device` 设备选择。 |
| 2 基线 | done | 上游 commit、软件栈、目标文件 hash，可重建环境 | FlagGems `0d95c20928ae2002d7d51f6d2df3307eb11bd8a3`（v5.4.0-2-g0d95c2092，branch 5.4.0-rc2）；`src/flag_gems/ops/mul.py` before `df1d9068fbe35596b74bad406446b39901deb6777e2439cc09bb2b6d1de0f348`。栈：PPU-ZW810E、driver 1.5.1-1d747a、torch 2.11.0+v0.1.0.ppu2.1.0.oe、triton 3.6.0。 |
| 3 复现 | done | 最小脚本、命令、原始错误及预期失败 | `tests/repro_mul_mixed_device.py`：基线 exit 1，direct `mul_broadcast_func(cpu, cuda)` 与 operator `cpu * cuda` 均复现 `Expected all tensors to be on the same device, cuda:0 and cpu`（`results/repro-before-r1.log`），与 problem17 实测 traceback 行号一致（基线 mul.py:590）。 |
| 4 诊断 | done | 根因、方案、影响层和依赖关系 | `_select_device` 返回第一个张量操作数的 device，CPU 在前时落入 aten 回退，CompositeExplicitAutograd 回退不提升多维 CPU 张量；反序本就走 Triton 提升路径。见 `reports/diagnosis.md`。 |
| 5 实现 | done | 最小 patch、基线及 patch/源码一致性 | patch 只改 `src/flag_gems/ops/mul.py::_select_device`（+3/-2 行）；after sha256 `71cab28603bae738cd38820b3b211426522168ca86ddb674c4e2d52d61edbd3f`，`src/` 快照与 patch 应用结果一致（validate 校验通过）。 |
| 6 验证 | done | 原复现、边界、回归、实际调用方；必要的性能/精度 | repro exit 0；16 项边界 3 轮全过（双向混合、6 种 dtype、0-dim、number、纯 CPU、out=、mul_）；上游 test_mul/test_multiply/test_multiply_ 共 494 passed 前后一致。见 `reports/validation.md`、`results/`。 |
| 7 接入 | done | fix.yaml、安装/回滚检查、平台验收与 PR | fix.yaml 登记 targets/patches hash；`flag-fixes validate` / `check` / `plan` 通过后提 PR；fix 保持 `draft / deployable=false`，`apply` 必须拒绝。 |
| 8 上游 | not-run | 贡献 PR、合入 commit、包含修复的发行版本 | 尚未向 FlagGems 上游发起 PR；本 fix 先落在管理仓库。 |
