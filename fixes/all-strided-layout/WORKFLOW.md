# 修复执行清单

| 步骤 | 状态 | 内容与完成条件 | 证据/原因 |
| --- | --- | --- | --- |
| 1 登记 | done | 稳定 ID、owner、issue、预期行为、边界 | `all-strided-layout`；owner 待分配；problem19 现场记录；只影响 FlagGems 无 dim `all`/`any` 入口的非连续输入。 |
| 2 基线 | done | 上游 commit、软件栈、目标文件 hash，可重建环境 | FlagGems `0d95c20928ae2002d7d51f6d2df3307eb11bd8a3`（git describe v5.4.0-2-g0d95c2092）；`src/flag_gems/ops/all.py` before `d015b94c...`、`src/flag_gems/ops/any.py` before `39ac481b...`；本机 /opt/FlagGems 为同一内容（torch 2.11.0 + triton 3.6.0，PPU-ZW810E driver 1.5.1-1d747a）。 |
| 3 复现 | done | 最小脚本、命令、原始错误及预期失败 | `tests/repro_all_strided.py` 在基线退出码 1：`m[:, -1].all()=False`（CPU/连续参照 True）、`t[:, 0].any()=False`（应 True）；矩阵 `tests/test_all_strided_layout.py` 基线 5 failed / 7 passed。原始输出在 `results/repro-baseline-2026-12-03.log`、`results/regression-baseline-2026-12-03.log`。 |
| 4 诊断 | done | 根因、方案、影响层和依赖关系 | 无 dim 入口 `all()`/`any()` 用 `inp + offset` 线性寻址，隐含连续布局；带 dim 路径走 `dim_compress`（permute 后 contiguous）不受影响；错误数据相关（同逻辑值可能碰巧对）。方案：入口非连续时 `contiguous()` 物化，与 max/mean/prod/argmax 既有模式一致。详见 `reports/diagnosis.md`。 |
| 5 实现 | done | 最小 patch、基线及 patch/源码一致性 | patch 只在两个文件各插入一段守卫，连续路径不加拷贝；`git apply --check` 干净，应用后与 `src/flag_gems/ops/{all,any}.py` 快照逐字节一致（hash 见 fix.yaml targets）。 |
| 6 验证 | done | 原复现、边界、回归、实际调用方；必要的性能/精度 | 修复树两个脚本退出码 0（repro OK、回归 12/12），上游 pytest test_all/test_any/test_is_all_true 共 332 passed；缺设备/缺依赖退出码 2 不算通过。命令与输出见 `reports/validation.md` 和 `results/`。 |
| 7 接入 | done | fix.yaml、安装/回滚检查、平台验收与 PR | `flag-fixes validate` 通过、check/plan 对基线目标 exit 0；fix 保持 `draft / deployable=false`，`apply` 必须拒绝；随本 PR 提交。 |
| 8 上游 | not-run | 贡献 PR、合入 commit、包含修复的发行版本 | 尚未向上游 FlagGems 发起 PR；后端覆写文件的同源问题待分条处理。 |
