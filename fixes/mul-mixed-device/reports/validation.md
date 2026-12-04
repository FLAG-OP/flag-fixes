# 验证报告

环境：PPU-ZW810E（PPU-SMI 1.28，driver 1.5.1-1d747a，HGGC 13.0），
torch 2.11.0+v0.1.0.ppu2.1.0.oe，triton 3.6.0，
FlagGems 基线 `0d95c20928ae2002d7d51f6d2df3307eb11bd8a3`
（v5.4.0-2-g0d95c2092，branch 5.4.0-rc2）。日期：2026-12-03 /
2026-12-04（审阅意见补验）。

## 复现（level: repro）

`tests/repro_mul_mixed_device.py`，`PYTHONPATH={target}`（FlagGems 源码根），
`flag_gems.enable()` 后运行：

| 树 | exit | 记录 |
| --- | --- | --- |
| 基线（patch 应用前） | 1 | `results/repro-before-r1.log`：direct 与 operator 两条路径复现 `Expected all tensors to be on the same device, cuda:0 and cpu`，反序正常 |
| 修复后 | 0 | `results/repro-after-r1.log`：3 项全过，`_select_device(cpu, cuda) = cuda:0` |

## 边界与数值（level: regression）

`tests/validate_mul_mixed_device.py`，16 项断言，两阶段设计：

- **Phase 1（`flag_gems.enable()` 之前）**：全部输入用 stock torch 构建
  （加速器操作数以同值 CPU 孪生张量创建），原生参考直接在 CPU 上用 stock
  torch 计算得到并保存；原地用例额外保留未被修改的输入副本（`y0`），
  参考值由未修改输入算出。因此混合路径是对**独立 stock-torch 参照**校验，
  而非 flag_gems 两种调用方式的互相印证。
- **Phase 2（enable 之后）**：同一批输入混合设备相乘，每项同时比较
  **数值与结果设备**；每项单独捕获 RuntimeError，基线上也能完整报告 16 项
  而不是中断。

A/B 结果（同一脚本、同一输入）：

| 树 | exit | 结果 |
| --- | --- | --- |
| 基线（patch 应用前，mul.py `df1d9068…`） | 1 | `results/validate-baseline-r1.log`：7 项 CPU 在前的混合用例全部抛出原错误 `Expected all tensors to be on the same device, cuda:0 and cpu`；反序、0-dim、纯 CPU、number、out=、原地等 9 项 PASS |
| 修复后（mul.py `71cab286…`） | 0 | `results/validate-run{1,2,3}.log`：16/16 PASS，3 轮独立进程一致 |

覆盖点（修复后均对齐 Phase 1 的独立 CPU 参考值）：

- 双向混合 (cpu, cuda) / (cuda, cpu)，fp32 数值对齐，结果设备在加速器上。
- fp16 / bf16 / int64 / bool / complex64 混合乘法对齐独立 CPU 参考。
- 0-dim CPU 张量作标量：双向正常（回退路径原本就能处理，修复后走 Triton，
  数值不变）。
- number × tensor、纯 CPU × CPU：设备与数值不变。
- `torch.mul(a, b, out=cuda_out)` 混合设备仍拒绝（无 flag_gems 时 stock torch
  同样拒绝——上游 mul.out 行为，不属本 fix 修改面）。
- `cuda.mul_(cpu (1,8))` 原地：数值与设备均正确，且与未修改输入算出的参考一致。
- CPU self 的 `mul_` + CUDA other：仍报错，不静默落盘（与 aten 拒绝语义一致）。
- 形状贴近真实 embedding 的 (1,1)×(4,768) 掩码乘：数值与设备对齐。

## 上游回归（level: regression）

`python -m pytest`（FlagGems 仓库根，修复前后各跑一次）：

| 套件 | 基线 | 修复后 |
| --- | --- | --- |
| tests/test_mul.py | 314 passed | 314 passed |
| tests/test_multiply.py + tests/test_multiply_.py | 180 passed | 180 passed |

记录：`results/pytest-mul-before.log`、`results/pytest-mul-after.log`、
`results/pytest-multiply-after.log`。

## 管理仓库工具检查

- `flag-fixes --root . validate`：valid=true（含本地 8 项 fix 与 9 项 catalog 条目）。
- `flag-fixes --root . check` / `plan`（--target 基线 FlagGems 树）：exit 0，
  before/after hash 与 fix.yaml 一致。
- `python -m compileall -q fixes`：通过；管理仓库 `python -m pytest -q`：
  27 passed（需 third_party submodule 就位）。
- `flag-fixes --root . verify mul-mixed-device --target /opt/FlagGems`：
  2026-12-03 首次运行仅含 repro（results/verify-2026-12-03.json）；
  2026-12-04 按 fix.yaml 的两条声明命令（repro + regression）复跑，
  passed=true（results/verify-2026-12-04.json）。

## 未执行项（明确标记，不计为通过）

- problem17 的 xbench-ppu 容器内 `run_model.py --models
  jinaai/jina-embeddings-v2-base-en` 整模型回归：harness 与模型缓存在远端容器，
  本机无法复跑 → `hardware_status=unverified`。
- 其它厂商后端（_hygon / _enflame 同源 `_select_device`）：无设备验证。
- 性能对照：本修复是错误修复（原版无法完成计算），按模板约定不虚构原版耗时；
  混合路径新增的 H2D 拷贝与基线反序路径一致。
