# pointwise 层 CPU 0 维标量操作数自动搬移（transformers _expand_mask 崩溃修复）

- ID：pointwise-cpu-scalar
- 状态：draft（deployable=false，未完成平台验收与 owner 审核）
- 负责人：待填写
- 上游 issue/PR：未提交（problem21，无上游 issue 号）
- 受影响算子、软件层、后端：FlagGems pointwise 基础设施
  `src/flag_gems/utils/pointwise_dynamic.py`（全部 pointwise_dynamic 算子）与
  `src/flag_gems/ops/add.py`（add/add_ 自带设备调和逻辑）；本机以 cuda
  dispatch key 验证（FlagGems vendor 解析为 thead / ppu-smi）
- 问题与修复后行为：`torch.tensor(1.0, dtype=...) - device_tensor` 这类
  「显式 CPU 0 维 tensor + 设备张量」的 pointwise 运算必然抛
  `ValueError: Pointer argument (at 0) cannot be accessed from Triton
  (cpu tensor?)`（transformers 5.19.0 `_expand_mask` 第 196 行，splade-mini
  加载即触发）；修复后与原生 torch 一致，纯设备路径行为不变。

## 一句话版本

**原生 torch 按 TensorIterator cpu-scalar 规则把 0 维 CPU tensor 操作数等价
标量；flag_gems 的 pointwise 层没有这条规则，直接把 CPU 指针传给 Triton。
在 `prepare_args` 里补上这条规则：0 维 CPU tensor 与设备张量混合时自动搬到
设备侧；add.py 原有反方向搬移（把设备张量拉回主机）一并纠正。**

```
修复前: ValueError: Pointer argument (at 0) cannot be accessed from Triton (cpu tensor?)
        -> transformers/modeling_attn_mask_utils.py:196 _expand_mask
        -> flag_gems/ops/sub.py:99 sub -> pointwise_dynamic -> triton ppu driver:660
修复后: 与原生 torch 逐位一致（div/pow 为预存 1ulp 舍入差），三件套 24/24 通过
```

## 问题是怎么回事

transformers 5.19.0 `modeling_attn_mask_utils.py:196`（`_expand_mask`，已废弃
但 splade-mini/BERT 族仍走该入口，触发 FutureWarning 的正是这一行）：

```python
inverted_mask = torch.tensor(1.0, dtype=dtype) - expanded_mask
```

`torch.tensor(1.0)` **不跟设备的张量走**，default device 为 CPU 时是显式的
CPU 0 维 tensor。`cpu0 - cuda_mask` 的 dispatch key 含 CUDA，进入 flag_gems
注册的 `sub.Tensor` → `ops/sub.py:99 sub_func(A, B, alpha)`，两个操作数都按
`is_tensor=True` 处理，CPU 0 维 tensor 的 data_ptr 被当作设备指针传给 Triton：

```
ValueError: Pointer argument (at 0) cannot be accessed from Triton (cpu tensor?)
```

同链路中 `true_divide`（标题提到的另一处）与 inplace `sub_`（at 1）同型。
原生 torch 不会出错：TensorIterator 对 0 维 CPU tensor 有 cpu-scalar 规则，
等价标量参与计算。

`FLAG_GEMS_SET_DEFAULT_DEVICE=1` 成功的原因：`torch.tensor()` 跟随 default
device，标量被建在设备上，绕开了缺陷——是规避而非修复；=0（default device
保持 CPU）即复现。本修复后行为不再依赖该环境变量。

## 修了什么

1. `utils/pointwise_dynamic.py`（`prepare_args`）：0 维 CPU tensor 与非 CPU
   tensor 操作数混合时，把 CPU 0 维标量搬到非 CPU 侧设备。一次覆盖所有
   pointwise_dynamic 算子（sub/sub_/rsub/div/div_/true_divide/pow/clamp/
   where 等）。等价于已验证的成功路径形态（0 维设备张量运算正常）。
2. `ops/add.py`（`add`/`add_`）：原有 `if B.device != A.device: B =
   B.to(A.device)` 在 A 是 CPU 0 维标量时把设备张量**拉回主机**，两个指针
   都变 CPU、反而抵消基础设施规则；改为该情形把 A 搬到 B 的设备，其余设备
   不匹配行为不变。

只搬 0 维 CPU tensor（对齐原生规则）；非 0 维 CPU 张量混合设备仍报错，
不静默搬移。minimum/maximum 及比较算子入口的自带设备守卫（`assert
X.device.type == device`）是同类缺口，但属响亮失败且不在问题链路上，登记
为后续独立条目，不入本 patch。

## 验证入口

| 脚本 | 级别 | 修复前 | 修复后 |
| --- | --- | --- | --- |
| `tests/repro_cpu_scalar.py` | repro | exit 1（sub/div/sub_ 三例 ValueError） | exit 0，与原生逐位一致 |
| `tests/test_expand_mask_chain.py` | e2e 链路 | exit 1（transformers `_expand_mask` 同错） | exit 0，3 seed 逐位一致 |
| `tests/test_pointwise_cpu_scalar.py` | regression | exit 1（15/24 失败） | exit 0（24/24） |

运行方式：`PYTHONPATH=<FlagGems 源码根>/src python3 tests/<script>`（需设备）。
缺 flag_gems/transformers 或无设备退出码 2。上游官方回归：受影响面 26 个
pointwise 相关 42 个测试文件 7619 passed / 193 skipped（r3 轮，前轮 6728+1125），
无失败（`results/flaggems-regression.log`）。

## 当前结论与证据入口

- 根因、方案与范围界定：[reports/diagnosis.md](reports/diagnosis.md)
- 运行记录与环境：[reports/validation.md](reports/validation.md)
- 原始日志：[results/](results/README.md)（baseline/fixed 成对）
- 清单与安装入口：[fix.yaml](fix.yaml)

限制：本地 PPU 功能验证通过；problem.md 要求的容器侧 xbench 回归
（rasyosef/splade-mini + run_model.py + 独立 --result-root）与平台验收未
执行，`deployable=false`、`hardware_status=unverified`。
