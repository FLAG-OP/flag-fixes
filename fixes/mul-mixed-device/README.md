# mul 混合 CPU/加速器操作数统一按加速器设备求值（problem17）

- ID：mul-mixed-device
- 状态：draft（未具备部署资格）
- 负责人：待分配
- 上游 issue/PR：待创建
- 受影响算子、软件层、后端：FlagGems `aten::mul.Tensor` / `mul_.Tensor` /
  `mul.complex`（`src/flag_gems/ops/mul.py::_select_device`），厂商无关通用层；
  all 后端（本证据来自 thead ZW810E）
- 问题与修复后行为：见下

## 问题

x-benchmark 跑 `jinaai/jina-embeddings-v2-base-en`（FlagGems 5.4.0-rc2，
PPU-ZW810E）失败：

```
File ".../flag_gems/ops/mul.py", line 590, in mul_broadcast_func
    return torch.ops.aten.mul.Tensor.redispatch(_FALLBACK_KEYSET, a, b)
RuntimeError: Expected all tensors to be on the same device, but found at least
two devices, cuda:0 and cpu!
```

触发条件是 mul 的第一个张量操作数在 CPU 上（典型是 harness 侧的 attention
mask / pooling 输入），第二个在加速器上。反序（加速器张量在前）FlagGems 本来
就会把 CPU 操作数提升到设备上算，处理不对称。

## 修复

`_select_device(a, b)` 从"返回第一个张量操作数的 device"改为"优先返回位于
flag_gems 后端设备（`_DEVICE_NAME`）上的操作数的 device；都不在加速器上时仍
返回第一个张量操作数的 device"。这样混合输入统一走既有 Triton 路径，由
`_as_tensor` 把 CPU 操作数搬到加速器上求值；纯 CPU、number 输入、`out=` 设备
校验、复数路径的设备选择全部保持原行为。

改动 1 个函数、1 个文件；patch 与前后 SHA256 见 fix.yaml，快照在
`src/flag_gems/ops/mul.py`。

## 验证摘要

- `tests/repro_mul_mixed_device.py`：基线 exit 1（复现原错误），修复后 exit 0。
- 边界 16 项（双向混合、fp32/fp16/bf16/int/bool/complex、0-dim、number、纯
  CPU、`out=`、`mul_` 原地）连续 3 轮全过。参考值在 `flag_gems.enable()` 之前
  由 stock torch 在 CPU 上独立计算（原地用例保留未修改输入副本），每项同时
  比较数值与结果设备；基线 A/B 同脚本 7 项混合用例复现原错误（exit 1）。
- 上游回归 `tests/test_mul.py`（314 passed）、`tests/test_multiply.py` +
  `tests/test_multiply_.py`（180 passed）修复前后一致。
- xbench 整模型回归未复跑（harness 不在本机），`hardware_status=unverified`、
  `deployable=false`。

## 范围与已知限制

- 只改 `src/flag_gems/ops/mul.py`。厂商后端覆写
  `runtime/backend/_hygon/ops/mul.py`、`runtime/backend/_enflame/gcu400/ops/mul.py`
  有同源 `_select_device`，按"不同后端分条"约定另行处理。
- 混合输入会把 CPU 操作数复制到加速器（与基线反序行为一致的开销）。
- 发现但不在本修复内：本机 torch/PPU 栈（stock torch，不经 flag_gems）对
  `cuda.mul_(cpu 0-dim tensor)` 返回错误数值；flag_gems 与 stock 行为一致，
  属 torch 栈层问题。
