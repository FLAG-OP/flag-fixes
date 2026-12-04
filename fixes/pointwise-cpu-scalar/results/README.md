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

baseline 与 fixed 日志采自同一独立克隆的干净基线（git stash）与修复态
（git stash pop），环境与命令完全一致。
