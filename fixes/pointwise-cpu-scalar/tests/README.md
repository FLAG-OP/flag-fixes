# 验证入口

三个脚本均需设备与 `PYTHONPATH=<FlagGems 源码根>/src`（目标树），独立运行，
无 pytest 依赖：

| 脚本 | 级别 | 依赖 | 修复前预期 | 修复后预期 |
| --- | --- | --- | --- | --- |
| repro_cpu_scalar.py | repro | torch, flag_gems, 设备 | exit 1（ValueError Pointer argument ...） | exit 0 |
| test_expand_mask_chain.py | e2e 链路 | 另需 transformers 5.x | exit 1（_expand_mask 同错） | exit 0 |
| test_pointwise_cpu_scalar.py | regression | torch, flag_gems, 设备 | exit 1（14/22 FAIL） | exit 0 |

缺 flag_gems/transformers 或无设备：exit 2（skip 不算通过）。任一用例失败
exit 1。全部走 torch dispatch（与生产一致），不直接调用 kernel。
test_expand_mask_chain.py 调用 transformers 5.19.0
`AttentionMaskConverter._expand_mask`（problem21 traceback 顶帧，触发
FutureWarning 属预期）。

清单引用：fix.yaml `validation.commands`。
