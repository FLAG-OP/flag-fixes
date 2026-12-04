# 结果

小型日志与摘要，均由本 fix 三件套与官方回归产生，环境见
`../reports/validation.md`：

- `repro-baseline.log` / `repro-fixed.log`：最小复现修复前/后（exit 1 / 0）
- `expandmask-baseline.log` / `expandmask-fixed.log`：transformers
  `_expand_mask` 真实链路修复前/后（exit 1 / 0）
- `regression-baseline.log` / `regression-fixed.log`：22 用例回归修复前/后
  （exit 1，14 FAIL / exit 0，22 PASS）
- `flaggems-regression.log`：修复树 FlagGems 官方回归 26+18 个测试文件
  （6728+1125 passed，0 failed）
- `*-r2.log`：审阅修正提交（cea980ec 重交 31b92695 的内容）后按审阅要求
  复跑的同输入成对记录，结论与首轮一致（baseline 三件套 exit 1，fixed
  三件套 exit 0）；固定树重放方式与首轮相同。
- `verify-2026-12-04.json`：`flag-fixes verify pointwise-cpu-scalar
  --target <FlagGems 0d95c2092 修复态克隆>` 的机器可读结果（来源提交
  5a4d73b1，dirty=false，repro/e2e/regression 三条命令 rc=0 全过）。

baseline 与 fixed 日志采自同一独立克隆的干净基线（git stash）与修复态
（git stash pop），环境与命令完全一致。
