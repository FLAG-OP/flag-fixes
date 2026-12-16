# 最小 patch

- `pow-square-ascend.patch`：基于 pristine `src/flag_gems/runtime/backend/_ascend/ops/pow.py`（before sha256 `6d919451…`）的统一 diff，仅文本修改，`git apply --check` 干净；sha256 `f3d69cffaf64a099a8dc636df80c678c9ecd86f7ee9c182a993c5fedea0fa3f9`（见 fix.yaml）。
- 生成方式：pristine 与修复后文件 `git diff --no-index`，路径为相对 FlagGems 源码根的 `src/flag_gems/runtime/backend/_ascend/ops/pow.py`。
- 正向应用与反向回滚闭环：`results/rollback-check.log`（forward → `488c26ee…`；reverse → 逐字节恢复 pristine）。
- 与 arith-5732（同文件）改动区域重叠、互斥不可叠加，说明见 [diagnosis](../reports/diagnosis.md#与-arith-5732-的基线与共存) 与 fix.yaml conflicts。
