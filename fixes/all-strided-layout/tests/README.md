# 验证入口

- `repro_all_strided.py`（level: repro）：problem19 最小复现 + 修复验收；无工作目录依赖，
  需 `PYTHONPATH` 指向 FlagGems 源码根（verify 会自动设置）与一个 CUDA 兼容设备；
  修复前退出码 1，修复后 0；缺 flag_gems/设备退出码 2（skip 不算通过）。
- `test_all_strided_layout.py`（level: regression）：布局 × dtype 矩阵（列切片、stride-2、
  expand、转置、fp16/int32）+ dim 路径防回归 + 连续对照 + 空张量；修复前 5 failed，
  修复后 12/12；退出码：0 = 通过、1 = 存在 mismatch、2 = skip（缺 flag_gems 或缺
  设备，打印 `MISSING ...`，skip 不算通过）。
- `threeway_all_any.py`（level: regression）：相同步长切片输入的三方对照——native
  torch（子进程不导入 flag_gems，走 aten CUDA kernel）vs 当前 PYTHONPATH 上的
  flag_gems（enable 后走 Torch dispatch）；对未打补丁树运行即得基线臂（3 MISMATCH），
  对打补丁树运行即得修复臂（ALL MATCH）；退出码约定同上。

直接调用 kernel 通过不等于 Torch dispatch 通过：两脚本都走 `flag_gems.enable()` 后的
Torch dispatch 入口。
