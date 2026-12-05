# all/any 无 dim 归约忽略 stride 的布局修复

- ID：all-strided-layout
- 状态：draft（deployable=false，未完成平台验收与 owner 审核）
- 负责人：待填写
- 上游 issue/PR：未提交（problem19 现场记录）
- 受影响算子、软件层、后端：`all` / `any` 的无 dim 入口（FlagGems 算子层
  `src/flag_gems/ops/all.py`、`src/flag_gems/ops/any.py`）；厂商无关通用文件，
  本机以 cuda dispatch key 验证（FlagGems vendor 解析为 thead / ppu-smi）
- 问题与修复后行为：非连续输入（列切片 / stride-2 视图 / expand / 转置）走
  `t.all()`、`t.any()`（不带 dim）时按线性连续内存读，返回与真实逻辑值无关的
  结果；修复后与原生 torch 一致，连续输入路径零拷贝、行为不变。

## 一句话版本

**`all()` / `any()` 的无 dim 入口用 `inp + offset` 线性寻址，隐含假设内存连续；
非连续张量（如 `m[:, -1]`）直接读错内存。入口处补 `inp.contiguous()` 守卫，
非连续时才拷贝，与同仓库 max/mean/prod/argmax 的既有模式一致。**

```
修复前: m[:, -1].all() = False   （m[:, -1] 全为 1，CPU/连续参照都是 True）
        t[:, 0].any() = False    （该列有 1，CPU 参照为 True）
修复后: 与 CPU 参照一致；repro 退出码 0，回归矩阵 12/12 通过
```

## 问题是怎么回事

无 dim 归约入口把张量当一维平铺读（`src/flag_gems/ops/all.py` 的
`all_kernel_1` / `any.py` 的 `any_kernel_1`）：

```python
offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
inp_ptrs = inp + offset        # 线性地址，隐含 stride 连续
```

`torch.zeros(2, 60)[:, -1]` 的逻辑元素地址是 `0*60` 和 `1*60`，而线性读会取
存储区前两个元素（都是 0）——返回值取决于存储区内容而不是逻辑张量，因此
同一个逻辑张量可能碰巧对、也可能错，错误是数据相关的：

| 输入（同一逻辑值） | 修复前 flag_gems | CPU 参照 |
| --- | --- | --- |
| `m[:, -1].all()`（m[:,-1] 全 1） | `False` | `True` |
| `s.expand(4,2,60).all()`（全 1，stride-0） | `False` | `True` |
| `t[:, 0].any()`（列尾有 1，stride-2） | `False` | `True` |
| 连续张量各用例 | 正确 | — |

problem19 的 harness 判定 "At least one sample ends in a padding token" 依赖
`m[:, -1].all()` 这类末列归约，flag_gems 下被误判为 False（2026-09-01 live 实测）。

带显式 dim 的 `all_dim`/`all_dims`/`any_dim`/`any_dims` 走 `dim_compress`
（permute 后 `.contiguous()`），基线上就正确——这也是缺陷只出现在无 dim
入口的原因。

## 修复思路

```diff
 def all(inp):
     logger.debug("GEMS ALL")
     n_elements = inp.numel()

     if n_elements == 0:
         return torch.tensor(True, dtype=torch.bool, device=inp.device)

+    # The kernels below address `inp` with linear offsets and therefore assume
+    # a contiguous layout; materialize strided views (slices, expands, ...)
+    # before launch, matching max/mean/prod/argmax.
+    if not inp.is_contiguous():
+        inp = inp.contiguous()
+
     block_size = triton.next_power_of_2(math.ceil(math.sqrt(n_elements)))
```

`any()` 同样处理。要点：

- 只有 `is_contiguous()` 为假才拷贝，连续路径零拷贝、逐位不变；
- 与同仓库 `max`/`mean`/`prod`/`argmax` 入口的既有 `inp.contiguous()` 完全同构，
  不引入新约定；
- `expand`（stride-0）等视图也会被物化，语义与 torch 一致。

完整 diff 见 `patches/all-strided-layout.patch`，前后文件 hash：

| 文件 | 基线 sha256 | 修复后 sha256 |
| --- | --- | --- |
| `src/flag_gems/ops/all.py` | `d015b94c112bcc9f66bdc3e4268f02b4e7ca9d5b6b407314e9f90c42ef71794a` | `cb0597a1b44ad882ce35e4535a11973a879605263ff051a267535117601d23b6` |
| `src/flag_gems/ops/any.py` | `39ac481b02d54a3aafd4d21f258c86ad7d98946b04c39373bb78e616260d0237` | `d6490dae69dea3a5e104f8b9a77346cfb8d15bb43754fed2cff9e3e091d48c6b` |

## 怎么用：单项补丁安装

前置：FlagGems 基线 `0d95c20928ae2002d7d51f6d2df3307eb11bd8a3`
（`git describe` = `v5.4.0-2-g0d95c2092`），目标文件 hash 与上表一致。
验证硬件为 PPU（ZW810E），FlagGems vendor 解析为 `thead`，设备/dispatch 标识为
`cuda`：`cuda` 只是本环境的设备标识，不代表已验证所有 CUDA 厂商后端。
本机环境与实际执行过的命令见 `reports/validation.md`。

本目录提供独立的 patch 和测试脚本，**不是独立 pip 包**。`draft` 表示验收材料
尚未完整，`deployable=false` 表示统一工具的 `apply` 暂不开放；这不妨碍在匹配
基线的测试工作树中手工应用补丁。PR 合并不会自动改变这两个状态。

```bash
MANAGER=/path/to/flag-fixes   # 本仓库根目录（含 catalog/、fixes/、src/）
TARGET=/path/to/FlagGems      # FlagGems 源码根（含 src/flag_gems/...）

# 1) 预演：确认目标仍是修复前内容，patch 能干净应用（不落盘）
PYTHONPATH="$MANAGER/src" python3 -m flag_fixes --root "$MANAGER" \
  check all-strided-layout --target "$TARGET"

# 2) 手工应用最小 patch（本修复未获部署资格，flag-fixes apply 会按设计拒绝）
git -C "$TARGET" apply "$MANAGER/fixes/all-strided-layout/patches/all-strided-layout.patch"

# 3) 验证：两个脚本都必须退出码 0；缺设备退出码 2，不算通过
PYTHONPATH="$TARGET/src" python3 "$MANAGER/fixes/all-strided-layout/tests/repro_all_strided.py"
PYTHONPATH="$TARGET/src" python3 "$MANAGER/fixes/all-strided-layout/tests/test_all_strided_layout.py"

# 或由管理工具跑（要求目标已是修复后内容；输出 JSON 见 results/）
PYTHONPATH="$MANAGER/src" python3 -m flag_fixes --root "$MANAGER" \
  verify all-strided-layout --target "$TARGET" --python python3

# 4) 撤销手工补丁
git -C "$TARGET" apply --reverse --check "$MANAGER/fixes/all-strided-layout/patches/all-strided-layout.patch" && \
  git -C "$TARGET" apply --reverse "$MANAGER/fixes/all-strided-layout/patches/all-strided-layout.patch"
```

测试和应用必须导入修改后的目标源码树（`PYTHONPATH="$TARGET/src"` 并启动新进程）；
若仍导入另一份 site-packages 中的 FlagGems，这份补丁不会生效。手工安装不创建
管理工具的备份或安装记录，不能用 `flag-fixes rollback` 撤销；第 4 步用反向 patch
只撤销这份补丁，不要在同一目标上重复执行两份安装步骤。

## 目录结构

```
├── README.md                        # 本文
├── fix.yaml                         # 清单（schema_version 1）
├── WORKFLOW.md                      # 8 步执行清单及证据
├── patches/all-strided-layout.patch # 最小 diff（两个文件各一段守卫），git apply 用
├── src/flag_gems/ops/all.py         # 修复后完整文件快照，与 patch 结果逐字节一致
├── src/flag_gems/ops/any.py         # 同上
├── tests/
│   ├── repro_all_strided.py         #   problem19 最小复现 + 修复验收（level: repro）
│   ├── test_all_strided_layout.py   #   布局 × dtype 矩阵 + dim 路径防回归（level: regression）
│   └── threeway_all_any.py          #   native torch vs flag_gems 同输入三方对照（level: regression）
├── reports/
│   ├── diagnosis.md                 #   根因、方案、影响范围
│   └── validation.md                #   环境、命令、前后结果、not-run 清单
└── results/                         # 前后原始日志
```

## 验证结果摘要

| 项目 | 修复前 | 修复后 |
| --- | --- | --- |
| `repro_all_strided.py` | exit 1：`col .all()=False`（应 True）、strided `any()=False`（应 True） | exit 0，全部与 CPU 参照一致 |
| `test_all_strided_layout.py` | 7 passed / 5 failed | 12 passed / 0 failed |
| `threeway_all_any.py`（native vs flag_gems 同输入对照） | exit 1，3 MISMATCH | exit 0，ALL MATCH |
| 上游 `tests/test_all.py` + `test_any.py` + `test_is_all_true.py` | — | 332 passed（pytest，修复树上） |
| 连续对照组 | 通过 | 通过，路径不加拷贝 |
| `flag-fixes check/plan` | — | exit 0（基线 hash、patch 应用、快照一致） |

三方对照（`tests/threeway_all_any.py`，相同步长切片输入，native 子进程不导入
flag_gems，走 aten CUDA kernel）：

| 用例 | 原生 PyTorch | 未打补丁 FlagGems | 打补丁 FlagGems |
| --- | --- | --- | --- |
| col-slice all（problem19） | True | **False** | True |
| stride-2 column any | True | **False** | True |
| stride-2 all-ones column all | True | True（存储内容巧合） | True |
| expand stride-0 all | True | **False** | True |
| transposed 2-D any | True | True（存储内容巧合） | True |

原始输出：`results/threeway-baseline-2026-12-04.log`（未打补丁树）、
`results/threeway-fixed-2026-12-04.log`（打补丁树，两份都含同一 native 参照）。

判定与覆盖边界：两个硬件脚本只有退出码 0 才算通过，缺设备/缺 flag_gems 一律
退出码 2（skip 不算通过）。普通 CI（无设备 runner）执行 `flag-fixes validate`、
`python -m pytest -q` 和本地 fix 脚本语法检查（`python -m compileall -q fixes`），
**不**执行这两个硬件脚本；语法检查通过 ≠ 入口执行通过 ≠ 硬件验证通过。

## 已知边界（不装完美）

- **平台验收未做**：`hardware_status` 保持 `unverified`，problem.md 要求的
  xbench-ppu 容器内整 benchmark 回归（/data/ppu-benchmark 环境）未在本环境执行；
  `deployable=false`、`owner=null`，`flag-fixes apply` 会按设计拒绝。
- **只改通用文件**：`runtime/backend/_hygon`、`_ascend`、`_cambricon`、`_arm`、
  `_kunlunxin`、`_enflame`（gcu300/gcu400）、`_mthreads`、`_tsingmicro` 等后端
  覆写的 all/any 存在同源线性读模式；按"不同后端分条"的约定未包含在本 patch。
- **拷贝代价**：非连续输入多一次物化拷贝。归约本身是全量读，拷贝是同量级开销；
  正确性优先，未做分段 stride-aware kernel 的性能优化（可作为后续上游改进）。
- 没有性能基准：这是正确性修复，连续路径零行为变化；`benchmarks/` 保持模板状态，
  未虚构前后耗时。
