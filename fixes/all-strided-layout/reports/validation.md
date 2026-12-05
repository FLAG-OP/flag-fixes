# Validation

## 环境

| 项 | 值 |
| --- | --- |
| 日期 | 2026-12-03 |
| 设备 | PPU-ZW810E（driver 1.5.1-1d747a），`torch.cuda.is_available()=True` |
| FlagGems 基线 | `0d95c20928ae2002d7d51f6d2df3307eb11bd8a3`（git describe `v5.4.0-2-g0d95c2092`），本机路径 /opt/FlagGems |
| python / torch / triton | 3.12.3 / 2.11.0 / 3.6.0 |
| FlagGems vendor 解析 | thead / ppu-smi，设备/dispatch 标识 `cuda` |
| 基线目标文件 hash | all.py `d015b94c112bcc9f66bdc3e4268f02b4e7ca9d5b6b407314e9f90c42ef71794a`；any.py `39ac481b02d54a3aafd4d21f258c86ad7d98946b04c39373bb78e616260d0237` |
| 修复后目标文件 hash | all.py `cb0597a1b44ad882ce35e4535a11973a879605263ff051a267535117601d23b6`；any.py `d6490dae69dea3a5e104f8b9a77346cfb8d15bb43754fed2cff9e3e091d48c6b` |

基线目标文件与 problem.md 记录的容器路径
`/data/ppu-benchmark/FlagGems/src/flag_gems/ops/all.py` 是同一份厂商无关通用文件
（all.py 自 b023ab878 之后到基线 commit 内容未变）；容器本身不可从本环境访问，
见文末 not-run 清单。

## 命令与结果（同一台设备，同一软件栈）

`TARGET_CLEAN` = 基线工作树；`TARGET_FIXED` = 应用
`patches/all-strided-layout.patch` 后的工作树（`git apply`，应用后 hash 与
`src/` 快照逐字节一致）。

```bash
# 修复前（TARGET_CLEAN）
PYTHONPATH="$TARGET_CLEAN/src" python3 tests/repro_all_strided.py        # exit 1
PYTHONPATH="$TARGET_CLEAN/src" python3 tests/test_all_strided_layout.py  # exit 1

# 修复后（TARGET_FIXED）
PYTHONPATH="$TARGET_FIXED/src" python3 tests/repro_all_strided.py        # exit 0
PYTHONPATH="$TARGET_FIXED/src" python3 tests/test_all_strided_layout.py  # exit 0
```

| 脚本 | 修复前 | 修复后 | 原始输出 |
| --- | --- | --- | --- |
| `repro_all_strided.py` | exit 1，`REPRO FAILED`（col .all()=False，strided any()=False） | exit 0，`REPRO OK` | `results/repro-baseline-2026-12-03.log` / `results/repro-fixed-2026-12-03.log` |
| `test_all_strided_layout.py` | exit 1，7 passed / 5 failed | exit 0，12 passed / 0 failed | `results/regression-baseline-2026-12-03.log` / `results/regression-fixed-2026-12-03.log` |

## 三方对照（审阅轮补充，2026-12-04）

按审阅意见用步长切片构造"逻辑视图结果 ≠ 按连续内存读结果"的输入，相同输入
分别跑三方（`tests/threeway_all_any.py`；native 臂为子进程、不导入 flag_gems，
走 aten CUDA kernel）：

| 用例 | 原生 PyTorch | 未打补丁 FlagGems | 打补丁 FlagGems |
| --- | --- | --- | --- |
| col-slice all（problem19） | True | **False** | True |
| stride-2 column any | True | **False** | True |
| stride-2 all-ones column all | True | True（存储内容巧合） | True |
| expand stride-0 all | True | **False** | True |
| transposed 2-D any | True | True（存储内容巧合） | True |

- 未打补丁树运行：exit 1，3 MISMATCH —— `results/threeway-baseline-2026-12-04.log`
- 打补丁树运行：exit 0，ALL MATCH —— `results/threeway-fixed-2026-12-04.log`
- 两份日志含同一 native 参照；"碰巧一致"的两个用例正是"错误数据相关"的佐证，
  不能作为未打补丁树正确的证据。

### 逐用例对照（来自上述日志）

| 用例 | 修复前 | 修复后 |
| --- | --- | --- |
| col-slice all（problem19 原样） | FAIL（False，应 True） | PASS |
| stride-2 column any | FAIL（False，应 True） | PASS |
| stride-2 all-ones column（基线碰巧对） | PASS | PASS |
| expand stride-0 all | FAIL（False，应 True） | PASS |
| float16 / int32 stride-2 column any | FAIL ×2 | PASS ×2 |
| transposed 2-D（基线碰巧对） | PASS | PASS |
| dim=0 / dim=1 防回归 | PASS | PASS |
| 连续对照组、空张量 | PASS | PASS |

## 上游回归（修复树）

```bash
cd /opt/FlagGems && PYTHONPATH="$TARGET_FIXED/src" \
  python3 -m pytest tests/test_all.py tests/test_any.py tests/test_is_all_true.py -q
```

结果：`332 passed, 328 warnings in 42.12s`（warnings 为上游既有的
`and/or` deprecation 提示，与本 patch 无关）。连续路径行为不变；
本 patch 不改任何 kernel 与 dim 路径。

## 管理工具验收

- `flag-fixes validate`：exit 0（schema、patch sha256、快照 hash、脚本存在性）。
- `flag-fixes check all-strided-layout --target <基线树>` / `plan`：exit 0
  （精确基线预演）。
- 缺设备/缺 flag_gems 时两个测试脚本退出码 2 并打印 `MISSING ...`
  （skip 不算通过），已在脚本内显式区分。
- `results/verify-2026-12-03.json` 与 `results/verify-2026-12-03-clean.json`
  是在本地暂存管理树（source_commit `59b956082` / `e4aa22f78`）上跑出的工具
  原始输出，先 dirty 后干净各一份，按 linear-5379 的审阅惯例原样保留、不改写
  其中 SHA；两份的 target hash 判定与两个硬件命令结果完全一致。
- 审阅轮 2（2026-12-05）：按审阅意见统一 `tests/test_all_strided_layout.py`
  跳过分支退出码并实测：缺 flag_gems（桩模块模拟 ImportError，stdout 见
  `results/skip-dep-2026-12-05.log`）与缺设备（`CUDA_VISIBLE_DEVICES=`，
  `results/skip-device-2026-12-05.log`）均打印 `MISSING ...` 且退出码 2；
  同一脚本在基线树复跑 exit 1（5 mismatch，`results/regression-baseline-2026-12-05.log`）、
  打补丁树 exit 0（12/12，`results/regression-fixed-2026-12-05.log`）。
  repro 与 threeway 两脚本原本即为此约定，未改动。
- 审阅轮（2026-12-04）：新增 `tests/threeway_all_any.py` 后在同一暂存管理树
  重跑 validate 与 verify，`results/verify-2026-12-04.json` /
  `verify-2026-12-04-clean.json` 三个命令（repro/regression/threeway）全部
  rc=0；分支提交历史见 PR 评论。
- 审阅轮 2（2026-12-05）：退出码统一后重跑 validate（exit 0）与 verify，
  `results/verify-2026-12-05.json` / `verify-2026-12-05-clean.json` 三个命令
  全部 rc=0；skip 分支实测 exit 2 不再计为通过。

## not-run 清单

- xbench-ppu 容器内（/data/ppu-benchmark 环境）的整 benchmark 回归：容器不可从
  本环境访问，未执行。
- 多卡、其它 PPU/厂商后端（含各 backend 覆写文件的 all/any）：未执行、未修改。
- 性能基准：正确性修复，连续路径零行为变化，未做（`benchmarks/` 保持模板状态）。
- `hardware_status` 维持 `unverified`；`deployable=false`，`apply` 按设计拒绝。
