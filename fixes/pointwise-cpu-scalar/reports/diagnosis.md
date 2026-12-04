# 诊断：pointwise 层 CPU 0 维标量操作数

## 现象（problem21）

```
FLAG_GEMS_SET_DEFAULT_DEVICE=0 →
ValueError: Pointer argument (at 0) cannot be accessed from Triton (cpu tensor?)
traceback: transformers/modeling_attn_mask_utils.py:196 _expand_mask
→ flag_gems/ops/sub.py:99 sub → pointwise_dynamic → triton/backends/ppu/driver.py:660
FLAG_GEMS_SET_DEFAULT_DEVICE=1 → Success（规避生效，算子未修）
```

## 根因链

1. transformers 5.19.0 `modeling_attn_mask_utils.py:196`：

   ```python
   inverted_mask = torch.tensor(1.0, dtype=dtype) - expanded_mask
   ```

   `torch.tensor(1.0)` 不跟随 expanded_mask 的设备（default device 为 CPU 时
   是显式 CPU 0 维 tensor）。这是 transformers 的既有写法，native torch 完全
   支持：TensorIterator 对 0 维 CPU tensor 有 cpu-scalar 规则。

2. `cpu0 - cuda_mask` 的 dispatch key 含 CUDA → flag_gems 注册的
   `sub.Tensor` → `ops/sub.py:99 sub_func(A, B, alpha)`，`is_tensor=[True,
   True]` 把 CPU 0 维 tensor 当设备张量，`data_ptr` 直接进 Triton →
   `Pointer argument (at 0) ... (cpu tensor?)`。

3. 同类形态：
   - `torch.tensor(2.0) / x`（true_divide，problem.md 标题）→ `div.Tensor` 同错；
   - `x.sub_(torch.tensor(1.0))` → at 1；
   - `torch.tensor(1.0) + x` → `ops/add.py` 更隐蔽：`B.to(A.device)` 把设备
     张量拉回主机，两指针全 CPU 后同样在驱动处失败。

4. `FLAG_GEMS_SET_DEFAULT_DEVICE=1` 成功的解释：`torch.tensor()` 跟随
   default device，`torch.tensor(1.0)` 被建在设备上，0 维设备张量运算正常。
   规避而非修复；=0 时 default device 保持 CPU 即复现。

## 修复与影响

- `utils/pointwise_dynamic.py::prepare_args`：枚举 is_tensor 参数，若同时
  存在 CPU tensor 与非 CPU tensor，把其中 **0 维** CPU tensor 搬到非 CPU 侧
  设备（`item.to(target_device)`，0 维张量成本可忽略）。位于类型提升、输出
  分配与 fast-path 判定之前，因此输出设备、promotion、kernel 指针全部一致。
  非 0 维 CPU 张量不搬：原生对该输入本就报设备错误，保持响亮失败。
- `ops/add.py::add`：混合设备且 A 为 CPU 0 维时改为 `A.to(B.device)`；其余
  （含非 0 维、cpu↔cpu 以外的设备号差异）保持原 `B.to(A.device)`。
- `ops/add.py::add_`（审阅第二轮新增）：对「A 为 CPU 0 维 self 且 B 在设备」
  不再搬移 self，改为抛出与原生一致的 RuntimeError。原因：原生 TensorIterator
  同设备检查拒绝该组合；且 dispatcher 的 ADInplaceOrView 层对 `Tensor(a!)`
  原地算子丢弃内核返回值、返回原 self —— 把 self 搬到设备计算（out0=搬移
  副本）会静默丢写，调用方 CPU 张量不更新（已实测复现）。原地语义下该组合
  唯一正确的行为是与原生一致响亮失败。

覆盖：所有 pointwise_dynamic 算子（无自带调和逻辑的 sub/sub_/rsub/div/
div_/true_divide/pow/clamp/where/... 全部生效）+ add/add_。纯设备路径只新增
参数枚举检查，kernel 选择、tile、缓存 key 均不变。

## 范围界定与已知缺口

- **不入本 patch**：minimum/maximum 及比较算子（eq/ne/gt/ge/lt/le）入口自带
  `assert X.device.type == device` 守卫或独立 `B.to(A.device)` 处理，CPU 0 维
  标量输入下响亮失败（AssertionError），不在 problem21 链路上。这类守卫
  分布在十余个文件（含 upsample 族），统一按同一规则处理属独立条目；
  `tests/test_pointwise_cpu_scalar.py` 以 NOTE 报告现状、不判失败。
- **不入本 patch（审阅第二轮登记）**：sub_/mul_/div_ 的「CPU 0 维 self +
  设备 other」原地方向仍响亮失败（Triton 指针 ValueError / NotImplementedError，
  self 不被改写、无静默错误），但异常类型与原生的同设备 RuntimeError 不同；
  如需统一可按 add_ 同一规则在后续条目处理。
- **预存舍入差**：flag_gems 的 div/pow 与原生存在 1ulp 级浮点舍入差
  （回归用例中实测 24 元素差 2 个 1ulp），与本修复无关，按容差比较。
- **直接调用 kernel 不等于 dispatch 层通过**：三件套全部走 torch dispatch
  （与生产一致），其中 expand_mask 链路走 transformers 真实 API。
- **FLAG_GEMS_SET_DEFAULT_DEVICE**：修复后行为不依赖该变量；=0（不设默认
  设备）即 problem21 原始触发条件。
