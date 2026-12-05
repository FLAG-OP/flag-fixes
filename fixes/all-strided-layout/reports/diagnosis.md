# Diagnosis: all/any 无 dim 归约按线性内存读、忽略 stride

## 原始问题

problem19（xbench-ppu，2026-09-01 live）记录：`torch.zeros(2, 60); m[:, -1] = 1`
在 `flag_gems.enable()` 下 `m[:, -1].all()` 返回 False，CPU 与
`.contiguous()` 后都是 True。harness 的
"At least one sample ends in a padding token" 判定依赖这类末列归约，
flag_gems 下给出与真实数据无关的结果。

## 复现与定位

最小复现（本机 PPU-ZW810E，基线 0d95c2092）：

```
m = torch.zeros(2, 60); m[:, -1] = 1
m[:, -1].all()          -> False   # 错，应为 True
m[:, -1].cpu().all()    -> True
m[:, -1].contiguous().all() -> True
```

三个入口的行为差异把缺陷定位于无 dim 路径：

- `t.all()`（无 dim）→ `ops/all.py::all()` → `all_kernel_1`：`inp + offset`
  线性寻址，**错误**；
- `t.all(dim=d)` → `all_dim()` → `dim_compress(inp, [d])` → permute 后
  `.contiguous()` → `all_kernel_dim`：基线上就正确；
- `t.all(dim=[...])` → `all_dims()`：同上，正确。

`any.py` 的 `any()`/`any_kernel_1` 与 `all` 逐行同构，缺陷相同：
`t = torch.zeros(60, 2); t[59, 0] = 1; t[:, 0].any()` → False（应 True）。

## 错误为什么是数据相关的

线性读的是**存储区**前 `numel` 个元素，不是逻辑张量：

- `m[:, -1]`（stride=(60,)）：逻辑值是存储偏移 0 和 60 的两个 1；线性读取
  偏移 0 和 1 的两个 0 → `all()=False`。
- `torch.ones(60, 2)[:, 1]`：逻辑全 1；线性读前 60 个元素恰好也全 1 →
  **碰巧正确**。
- `s.expand(4,2,60)`（stride-0）：逻辑全 1；线性读基张量前若干元素 → 错。

因此回归矩阵必须同时包含"错"和"碰巧对"的布局（见
`tests/test_all_strided_layout.py`），任何单一用例都可能给出假阴性。

## 方案选择

| 方案 | 结论 |
| --- | --- |
| 入口 `inp.contiguous()` 守卫 | 采用：与同仓库 `max.py:113`、`mean.py:81/332`、`prod.py:225`、`argmax.py:240` 的既有模式完全一致；连续路径零开销；改动 2 文件各 5 行。 |
| stride-aware kernel（传入 stride、按逻辑索引寻址） | 拒绝（本轮）：改动面大、需重写两个 kernel 和寻址测试；归约前一次性物化的开销与全量读同量级，正确性收益即可覆盖本缺陷。可作为后续上游优化。 |
| 在 `all_kernel_1` 里按 2-D stride 读 | 拒绝：无 dim 入口的输入维度任意（1-D 切片、N-D expand、转置），kernel 需要泛化 N-D stride，复杂度不划算。 |

`expand`（stride-0）也交给 `.contiguous()` 物化，语义与 torch 一致。

## 影响范围

- 受影响：`src/flag_gems/ops/all.py::all`、`src/flag_gems/ops/any.py::any`
  （Torch dispatch `aten::all`/`aten::any` 无 dim 重载与直接调用两条路）。
- 不受影响：`all_dim`/`all_dims`/`any_dim`/`any_dims`（dim_compress 已物化），
  连续输入（`is_contiguous()` 为真时守卫是空操作），空张量早退路径。
- 同源问题（不在本 patch 内）：`runtime/backend/_hygon`、`_ascend`、
  `_cambricon`、`_arm`、`_kunlunxin`、`_enflame/gcu300`、`_enflame/gcu400`、
  `_mthreads`、`_tsingmicro` 等后端覆写的 all/any 无 dim 入口；按"不同后端
  分条"约定待各后端单独适配。

## 验证要点

修复前后各跑一次 `tests/repro_all_strided.py`（problem19 原样会话）与
`tests/test_all_strided_layout.py`（布局 × dtype 矩阵 + dim 路径防回归 +
连续对照 + 空张量）；另在修复树上跑上游 `tests/test_all.py`、
`tests/test_any.py`、`tests/test_is_all_true.py` 证明连续路径无回归。
数据见 `reports/validation.md`。
