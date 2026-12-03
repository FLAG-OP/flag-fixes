# 性能与精度

本修复是错误修复：原版在 `nn.Conv1d/Conv2d(padding='same')` 上直接抛
AssertionError，无法完成计算，因此没有可对照的原版耗时；按模板约定不虚构
原版性能数据。

正确性口径：同设备同输入，先在未启用 flag_gems 的 dispatch 下计算原生 torch
oracle，再 `flag_gems.enable()` 后经 flag_gems conv 路径计算，逐元素比较。
回归矩阵与结果见 `../reports/validation.md` 与 `../results/`。
