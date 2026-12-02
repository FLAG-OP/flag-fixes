# reranker-last-token-logits

- ID：reranker-last-token-logits
- 状态：active（deployable=true，hardware_status=passed；2026-12-02 经维护者审核，见 fix.yaml 的 evidence；
  单卡复现、回归、dispatch、benchmark 已跑，2 卡平台形态下基线失败已自然复现，修复后带运行时开关完整跑通）
- 负责人：TruNcat3（维护人确认，2026-12-02）
- 上游 issue/PR：无（FlagScale 本地修复，尚未向上游 `wxj630/FlagScale` 提 PR；问题来源是 problem26）
- 受影响算子、软件层、后端：`Qwen3RerankerModel.forward`（FlagScale **模型适配层**，不是算子），
  文件 `flagscale/models/retrieval/qwen3_reranker.py`，目标包 flagscale @
  `89f342e690053e07dda845f1365089ec00464e09`（`feat/retrieval-flagos`；该文件到分支头 `555a7d6a` 未变）；
  代码与厂商无关，设备证据只来自 KunlunXin P800（后端 `kunlunxin`）
- 问题与修复后行为：Qwen3-Reranker-8B 在昆仑芯 P800 上以 FSDP2 + `batch_size=32` 训练时，
  每步向分配器申请一整块 **11.57 GiB** 的连续显存；显存碎片化后申请失败
  （`Tried to allocate 11.57 GiB ... 20.90 GiB free`）。这块显存是适配器让因果 LM
  对**每个位置**算出的词表 logits（64 对 × 640 token × 151,669 词表 × bf16），而适配器
  每条序列只用最后 1 行。修复后 LM head 只投影被打分的那一行：
  输出 11.57 GiB → 18.5 MiB；同一位置、同一权重，bf16（autocast 开或关）下分数与梯度与原公式
  **逐位相同**，fp32 权重下分数差 2.4e-7、梯度相对差 2.0e-4（阈值 1e-4 / 1e-3）。

## 一句话版本

**`self.backbone(**features)` 会算出整条序列的词表 logits 再只取一位；改成先跑
`self.backbone.model(...)`、取末位 hidden、再过 `self.backbone.lm_head(...)`，
那块 11.57 GiB 的申请就没了。**

```
修复前: Tried to allocate 11.57 GiB. GPU 0 has a total capacity of 96.00 GiB of which 20.63 GiB is free.
        Of the allocated memory 73.51 GiB is allocated by PyTorch ...   (results/repro-base-*.json)
修复后: 同一个碎片堆上同一步跑通，前向 + 反向峰值 +25.36 GiB          (results/repro-fixed-*.json)
```

## 问题是怎么回事

平台记录（`examples/retrieval/conf/train/qwen3_reranker_p800.yaml`）把 11.57 GiB 归因于
"lm_head 的 all-gather"，并把 P800 的 batch 从 32 降到 16 规避。对账结果是：

| 量 | 值 |
|---|---|
| 报错里的请求 | 11.57 GiB |
| 整序列 logits | 64 × 640 × 151,669 × 2 B = **11.5714 GiB**（实测 `outputs.logits` 形状） |
| lm_head 的 all-gather | 621,236,224 × 2 B = **1.157 GiB**（trainer 日志 `gathers 1185 MiB`） |
| 报错时 PyTorch 已分配 | 71.68 GiB = step 1 后常驻 61.02 GiB + 当时存活的检查点激活 |

容量并不缺（71.68 + 11.57 < 96 GiB）；失败是因为 P800 没有 expandable segments
（`expandable_segments not supported on this platform`），空闲的 20.9 GiB 拼不出一整块。
同一配置（2 卡 FSDP2、真实权重、batch 32）在本机自然复现：基线第 3 步反向报
`Tried to allocate 11.57 GiB … 20.77 GiB is free … 71.66 GiB is allocated by PyTorch`，
失败点是 lm_head 反向物化整序列 logits 的梯度。完整推理见 [诊断报告](reports/diagnosis.md)。

## 修复思路

```diff
-        outputs = self.backbone(**features, return_dict=True, **kwargs)
-        logits = outputs.logits
-        positions = ...
-        final_logits = logits[rows, positions]
+        outputs = self.backbone.model(**features, return_dict=True, **kwargs)
+        final_hidden = last_token_pool(outputs.last_hidden_state, features["attention_mask"])
+        # Call the module rather than F.linear so FSDP's hooks on lm_head run.
+        final_logits = self.backbone.lm_head(final_hidden)
```

- `last_token_pool` 是 `transformer_encoder.py` 里已有的函数（embedding 模型在用），
  取每条序列最后一个非 pad 位置，与原来的下标逐行相同。
- lm_head 在 FSDP2 下是单独分片的模块（`iter_large_leaf_modules` 的 "oversized leaf"），
  调用模块本身保证它的 all-gather / reshard hook 照常触发。
- 只动非 score-head 分支；score-head 分支、Megatron 路径、训练循环都不变。
- 代码路径与厂商无关；设备证据只来自 KunlunXin P800。

完整 diff 见 `patches/reranker-last-token-logits.patch`。目标文件 hash：

| 文件 | before sha256 | after sha256 |
| --- | --- | --- |
| `flagscale/models/retrieval/qwen3_reranker.py` | `50147024…` | `dd34c0dd…` |

## 怎么用：安装、验证与回滚

前置：FlagScale `feat/retrieval-flagos` @ `89f342e690053e07dda845f1365089ec00464e09`，
目标文件 hash 与上表一致（`flag-fixes check` 会核对修复前 hash，不一致就拒绝）。设备证据只来自
昆仑芯 P800 OAM（96 GiB）；在 P800 上跑多卡 FSDP2 需要 `XPU_EVENT_KL3_ENABLE=0`，单卡命令不需要。

2026-12-02 起本条目 `deployable=true`，统一工具的 `apply` 开放。下面这组命令在一个独立的基线工作树上
完整走过一遍——安装、验证已安装的内容、回滚、确认恢复——原始输出在
`results/install-2026-12-02.json`，逐步数字见[验证记录](reports/validation.md)的"一键安装、验证与回滚"一节。
本目录提供独立的 patch 和测试脚本，**不是独立 pip 包**。以下为参数化示例，不是某台机器的实际路径：

```bash
MANAGER=/path/to/flag-fixes     # 本仓库根目录（含 catalog/、fixes/、src/），工作树干净
TARGET=/path/to/FlagScale       # FlagScale 源码根（含 flagscale/ 包）的基线工作树
DEVICE_PYTHON=/path/to/python   # 带设备栈（torch_xmlir）与 omegaconf 的解释器
FIX=reranker-last-token-logits
FILE=flagscale/models/retrieval/qwen3_reranker.py

# 0) 核对目标仍是修复前内容
sha256sum "$TARGET/$FILE"       # 上表 before hash

# 1) 预演：核对修复前 hash 与 patch，并在临时树里应用一遍（不改目标）
PYTHONPATH="$MANAGER/src" python3 -m flag_fixes --root "$MANAGER" check $FIX --target "$TARGET"
PYTHONPATH="$MANAGER/src" python3 -m flag_fixes --root "$MANAGER" plan  $FIX --target "$TARGET"

# 2) 安装：锁定、复核 hash、备份后替换文件，返回事务 ID；状态目录在 $TARGET/.flag-fixes-state/
#    （可部署的本地 fix 要求 fix 目录已完整提交且没有未提交改动，否则工具拒绝）
PYTHONPATH="$MANAGER/src" python3 -m flag_fixes --root "$MANAGER" apply $FIX --target "$TARGET"
sha256sum "$TARGET/$FILE"       # 上表 after hash
PYTHONPATH="$MANAGER/src" python3 -m flag_fixes --root "$MANAGER" status --target "$TARGET"

# 3) 验证已安装的内容：先核对目标文件是精确的修复后内容，再跑清单声明的 7 条命令
#    （需设备、真实 checkpoint 与 T2Ranking triplet-15；缺设备或缺数据退出码 2，不算通过）
#    先选一张健康、空闲的 P800，复现测试要求单卡总显存至少 90 GiB。本次试装使用物理卡 5。
RERANKER_CARD=5
CUDA_VISIBLE_DEVICES="$RERANKER_CARD" XPU_VISIBLE_DEVICES="$RERANKER_CARD" \
RERANKER_MODEL=/path/to/Qwen3-Reranker-8B RERANKER_DATA=/path/to/triplet-15 \
PYTHONPATH="$MANAGER/src" python3 -m flag_fixes --root "$MANAGER" \
  verify $FIX --target "$TARGET" --python "$DEVICE_PYTHON"

# 4) 回滚：按事务逆序从备份恢复；目标文件被别人改过会拒绝覆盖
PYTHONPATH="$MANAGER/src" python3 -m flag_fixes --root "$MANAGER" rollback --target "$TARGET"
sha256sum "$TARGET/$FILE"       # 回到 before hash
PYTHONPATH="$MANAGER/src" python3 -m flag_fixes --root "$MANAGER" status --target "$TARGET"
```

不要对同一目标重复执行手工 `git apply` 和 `flag-fixes apply`。

### 手工路径（不生成安装记录，用于匹配基线的测试工作树）

FlagScale 仓库布局是根下 `flagscale/` 包（没有顶层 `src/`），所以 `PYTHONPATH` 指向仓库根。

```bash
# 手工应用最小 patch
git -C "$TARGET" apply "$MANAGER/fixes/reranker-last-token-logits/patches/reranker-last-token-logits.patch"
sha256sum "$TARGET/flagscale/models/retrieval/qwen3_reranker.py"   # 上表 after hash

# 单项验证：退出码 0 才算通过；缺设备时退出码 2，不算通过
# P800 上设备脚本需要与平台启动脚本相同的取值（XBLAS 否则会选到一个无法 JIT 的 bmm kernel）
export XMLIR_BMM_DISPATCH_VALUE=0
cd "$MANAGER/fixes/reranker-last-token-logits"
PYTHONPATH="$TARGET" python3 tests/test_reranker_lmhead_dispatch.py            # CPU
PYTHONPATH="$TARGET" python3 tests/test_reranker_fsdp2_step.py                 # CPU（gloo）
PYTHONPATH="$TARGET" python3 tests/repro_reranker_logits_alloc.py              # 需一张 ≥ 90 GiB 的空闲卡
PYTHONPATH="$TARGET" python3 tests/test_reranker_scores_equivalence.py         # 需设备
PYTHONPATH="$TARGET" python3 tests/bench_reranker_step.py --iters 5           # 需设备
# 端到端另需真实 checkpoint 与 T2Ranking triplet-15 parquet。launcher 只在显式设置了
# CUDA_VISIBLE_DEVICES 时把它截到 rank 数并镜像到 XPU_VISIBLE_DEVICES；默认可见时不用设，
# 直接跑（在这台机器上选卡用 CUDA_VISIBLE_DEVICES，不要只设 XPU 列表）
RERANKER_MODEL=/path/to/Qwen3-Reranker-8B RERANKER_DATA=/path/to/triplet-15 \
  PYTHONPATH="$TARGET" python3 tests/e2e_reranker_train.py \
  --nproc 1 --parallel ddp --master-dtype bf16 --batch 16 --min-steps 5 --max-grad-norm 0 --no-save

# launcher 自测（CPU，约 3 分 30 秒；与 FlagScale 树无关，六部分）：清理只作用于本作业、可见设备、
# E2E 相对路径、verify 的超时预算、设备探测的截止时间、缩短预算下的自测本身
# （后三部分会搭临时 fix 走真实的 flag-fixes verify；预算装不下的阶段自动跳过、不启动）
python3 tests/test_reranker_launchers.py

# 撤销手工补丁：先检查反向应用是否可行。手工安装没有管理工具的备份与安装记录，
# 不能用 flag-fixes rollback 撤销
git -C "$TARGET" apply --reverse --check "$MANAGER/fixes/reranker-last-token-logits/patches/reranker-last-token-logits.patch" && \
  git -C "$TARGET" apply --reverse "$MANAGER/fixes/reranker-last-token-logits/patches/reranker-last-token-logits.patch"
```
## 目录结构

```
├── README.md                          # 本文
├── fix.yaml                           # 清单（schema_version 1）
├── WORKFLOW.md                        # 8 步执行清单及证据
├── patches/reranker-last-token-logits.patch   # 最小 diff（1 文件 +15/−6），git apply 用
├── src/flagscale/models/retrieval/qwen3_reranker.py   # 修复后完整文件快照，与 patch 结果逐字节一致
├── tests/
│   ├── _reranker_common.py            #   共享工具（随机权重、桩分词器、lm_head 探针）
│   ├── _torchrun_job.py               #   launcher 共用：按作业限定的超时清理、可见设备映射
│   ├── test_reranker_lmhead_dispatch.py        #   lm_head 只收到 [rows, hidden]（level: dispatch，CPU）
│   ├── test_reranker_fsdp2_step.py + _fsdp2_worker.py   # 真实 apply_fsdp2 下的分片、钩子、梯度（level: dispatch）
│   ├── repro_reranker_logits_alloc.py          #   61 GiB 常驻 + 碎片堆上的一步（level: repro，基线必 OOM）
│   ├── test_reranker_scores_equivalence.py     #   分数与梯度对原公式，bf16 与 fp32 权重（level: regression）
│   ├── bench_reranker_step.py                  #   前后耗时与峰值显存（level: benchmark）
│   ├── e2e_reranker_train.py + _e2e_trainer_entry.py   # 原始 trainer（level: e2e，需真实权重与数据）
│   ├── test_reranker_launchers.py + _launcher_worker.py   # launcher 自测：清理作用范围、可见设备、E2E 相对路径、
│   │                                                       #   verify 超时预算（level: regression，CPU）
│   ├── _verify_budget_entry.py       #   自测用：经真实 verify 启动的替身 launcher（不单独作为入口）
│   ├── build_long_parquet.py          #   构造长文档子集（2 卡自然复现用）
│   ├── probe_p800_allocator.py        #   诊断：分配器性质（非验证命令）
│   ├── probe_xccl_timing.py           #   诊断：集合通信卡死的时序探索（非验证命令）
│   ├── probe_bkcl_collectives.py      #   诊断：只有集合通信的最小复现，复查 F-P800-1 用（非验证命令）
│   ├── tiny_compute.py                 #   诊断：最小的单卡计算检查，区分故障卡（非验证命令，2026-12-02）
│   └── fixtures/qwen3_reranker_8b_config.json   # 发布版 config.json 原文件
├── benchmarks/README.md               # 前后耗时、峰值显存与数值精度
├── reports/
│   ├── diagnosis.md                   #   根因、方案、影响范围
│   └── validation.md                  #   环境、命令、前后结果、2 卡尝试、not-run 清单
└── results/                           # 逐命令 JSON / 日志、verify 原始输出
```

## 验证结果摘要

设备数据采于本机 P800 OAM（torch 2.9.0+cu129，transformers 4.57.6）：11-26/27 首轮；11-27 审阅修订后
重跑了受影响的脚本（等价性、两个 launcher、launcher 自测）；2026-12-02 单卡复查与两卡验收。逐项见 [验证记录](reports/validation.md)
的"审阅修订"一节。逐命令的精确命令行与证据文件也都在验证记录里。

| 项目 | 修复前 | 修复后 |
| --- | --- | --- |
| `test_reranker_lmhead_dispatch.py`（CPU，25 例） | exit 1，6 例失败：lm_head 收到 `[rows, seq, hidden]` | exit 0，25/25 |
| `test_reranker_fsdp2_step.py`（真实 `apply_fsdp2`，CPU/gloo） | exit 1：lm_head 输出 `[16, 258, 151669]` | exit 0：`[16, 151669]`，分片与钩子正常 |
| `repro_reranker_logits_alloc.py`（单卡碎片堆上的一步） | exit 1：`Tried to allocate 11.57 GiB … 20.63 GiB is free` | exit 0，峰值 +25.36 GiB |
| `test_reranker_scores_equivalence.py`（真实架构，14 例） | exit 0（基线即参考） | exit 0，14/14：bf16 权重（autocast 开/关）5 例分数与梯度 max\|diff\| = 0.0；fp32 权重 2 例分数 2.4e-7、梯度相对差 2.0e-4（阈值 1e-4 / 1e-3）；比较器自检 7 例 |
| batch 32 前向 / 反向峰值 allocated（权重 15.25 GiB） | 40.80 / 54.99 GiB | 29.94 / 40.61 GiB |
| batch 32 前向 / 反向耗时 | 3.459 / 10.129 s | 3.247 / 9.760 s |
| 真实 trainer 单卡 bf16 batch 16，reserved 峰值 | 92.76 GiB | 79.64 GiB |
| 同上，5 步 loss / validation / test loss | 0.539403 / 0.461096 / 0.329392 | 日志记录精度（6 位小数）下一致 |
| launcher（`test_reranker_launchers.py`，CPU，48 项） | 修订前：超时作业会把另一组的进程一起杀掉（`--cleanup legacy`，exit 1）；verify 的外层超时先到时直接终止 launcher、留下作业进程（`--budget ignored`，exit 1）；外层超时先到时还会留下固定等 600 s 的设备探测进程、以及自测自己的对照作业；默认可见或只设 XPU 列表时 launcher `KeyError`；从别的目录传相对路径时 worker 找不到配置 | exit 0：清理只作用于本作业；三种可见设备情况都能启动 trainer；launcher 读 verify 的预算，先于预算自行超时并清理；相对路径在入口解析成绝对路径；设备探测与自测本身也遵守同一条截止时间——装不下就不启动，启动了的在截止时间前终止并回收 |
| 真实 trainer 从仓库根目录传相对的模型、数据、输出路径 | `68b79639`：exit 1、0 步（worker 找不到配置） | exit 0，5 步；配置里全是绝对路径，产物在指定目录 |
| 真实 trainer 2 卡 FSDP2、batch 32、长文档 | 第 3 步反向 OOM（与平台记录逐项吻合；2026-12-02 同日同卡复测相同） | 11-26/27 的 4 次尝试都被 F-P800-1 打断；**2026-12-02 带 `XPU_EVENT_KL3_ENABLE=0`：3 步 + validation + test 干净退出**（前两步 loss 与基线相同、第 3 步与 11-27 记录相同，日志记录精度），整个训练划分 7 步跑完两次，第 2–6 步每步峰值 allocated 84.41 GiB |
| `flag-fixes validate` / `check` / `plan` / `apply` | — | exit 0（`apply` 自 2026-12-02 起开放） |
| `flag-fixes verify`（修复树，7 个声明命令） | — | passed，7/7 rc=0（第三轮修订提交 `ce3bdfd`，`source_dirty=false`；`verify-2026-11-28-r2.json`；2026-12-02 在 `92afb27` 上重跑 7/7，数值一致；同日经 `apply` 安装后 `verify` 再 7/7，数值一致） |
| `flag-fixes` 一键安装 → 验证 → 回滚（独立基线工作树，2026-12-02，干净候选提交 `945f5cc`） | — | check / plan / apply / status / verify / rollback / status 全部 exit 0；apply 事务 `760f9ec4…`，目标文件 sha256 before → after → 回滚后回到 before；verify 7/7（512 s）；回滚后 `status` 事务为空 |

判定与覆盖边界：脚本只有退出码 0 才算通过，缺设备或缺 checkpoint/数据一律退出码 2。
普通 CI（无设备 runner）只执行 `flag-fixes validate`、`python -m pytest -q` 和本地 fix 脚本的
语法检查（`python -m compileall -q fixes`），**不**执行这些设备脚本；
语法检查通过 ≠ 入口执行通过 ≠ 硬件验证通过。全部测试由 AI 代理自动执行，没有人工复核。

## 已知边界（不装完美）

- **部署资格是维护者按归档数据审核的**：2026-12-02 维护人在 PR #14 审阅（评论 7332590264、7333071556）
  接受双卡 OOM 对照与 verify 记录为 problem26 的硬件验收，确认 owner 为 TruNcat3；`status=active`、
  `deployable=true`、`hardware_status=passed`。审阅依据归档数据，没有在 P800 上独立复跑。适用范围写在
  fix.yaml 的 notes：FlagScale `89f342e6`、昆仑芯 P800；多卡 FSDP2 需要 `XPU_EVENT_KL3_ENABLE=0`，单卡命令不需要。
- **基线失败已在平台形态下自然复现**：2 卡 FSDP2 + fp32 master + batch 32 + 真实权重，数据换成
  每对都截断到 640 的长文档子集，基线第 3 步反向在两个 rank 同时报
  `Tried to allocate 11.57 GiB … 20.77 GiB is free … 71.66 GiB is allocated by PyTorch`
  （平台记录 11.57 / 20.90 / 71.68）。
- **11-26/27 修复树在同一配置下没有一次干净退出**：本机设备侧的 kernel 卡死（已登记的 F-P800-1；2026-12-01 复查：
  驱动记为 `KL_XID_KERNEL_EXCEPTION`，单个 rank、一张卡就能复现——单卡已复现同类设备异常，跨卡通信不是
  必要条件；这些 11-26/27 的双卡超时没有驱动记录可查，具体原因仍待确认）。长文档子集上 4 次尝试：
  3 次分别停在第 2、3、1 步，第 4 次走完 3 步后停在 validation；**可比的 loss 只有前两步**（日志记录精度下与基线一致），
  基线没有 step 3 的记录。常规数据上走完 3 步 + validation 后卡在收尾的集合通信。
- **2026-12-02 两卡验收（带开关）**：卡 5、6，`XPU_EVENT_KL3_ENABLE=0`，原始记录
  `results/e2e-fsdp2-2card-*-2026-12-02.*`。同一天、同两张卡、同样带开关：基线第 3 步反向 OOM（与平台记录逐项吻合，
  前两步 loss 与显存和 11-26 记录一致）；修复树 3 步 + validation + test，exit 0（85 s），前两步 loss 与基线相同、
  第 3 步与 11-27 的记录相同（日志记录精度，6 位小数），train/val/test 0.462416/0.488784/0.514720；修复树跑完
  该子集的整个训练划分（7 步）+ validation + test 两次，逐步 loss 与显存相同，第 2–6 步每步峰值 allocated 84.41 GiB、
  reserved 峰值最高 95.02 GiB；带开关的运行期间内核日志没有新记录。
  边界：样本是一次基线、三次修复树，只在这一台节点、这一对卡上；reserved 峰值离 96 GiB 约 1 GiB；7 步的样本序列
  与 3 步不同，两者的 loss 不可比；不带开关的两卡运行仍然卡死（当天探针 0/2），开关只是用户态规避，原因与副作用
  没有查；更长训练、batch 16 / accum 2、吞吐都没测。同日的单卡复查：5 张健康卡上声明命令的数值与记录一致，
  卡 0、1、7 连 `tests/tiny_compute.py`（约 50 MiB 的矩阵乘）都跑不完，见[平台记录](../../validation/kunlunxin-p800-reranker-fsdp2/README.md)。
- **fp32 下不是逐位相同**：fp32 权重、无 autocast 时分数 max\|Δ\| = 2.4e-7、梯度相对差 2.0e-4，
  在声明的阈值（1e-4 / 1e-3）以内；差异来自 lm_head 在 `[8, 4096]` 与 `[8, seq, 4096]` 两种输入
  形状下的 fp32 舍入，具体 kernel 选择没有追踪。训练形态（bf16 权重 + bf16 autocast）是逐位相同。
- **launcher 只保证不替用户发明可见设备列表**：只设 `XPU_VISIBLE_DEVICES` 时原样透传；在本机的
  torch_xmlir 栈上这样启动的 trainer 在 import 阶段就失败（Python 侧 `device_count()` = 8、运行时侧
  只有 2 张卡），是厂商栈的行为，不在本修复范围。超时清理按作业 id 限定；launcher 自身被外部
  （不是 `flag-fixes verify`）终止时不做清理。
- **两层超时的协调只覆盖读到预算的入口**：`flag-fixes verify` 把预算放进 `FLAG_FIXES_COMMAND_TIMEOUT`，
  两个 launcher 和 launcher 自测以它为截止时间——设备探测、作业、线程等待都不越过截止时间，装不下就
  不启动。不起子进程的脚本（dispatch、repro、equivalence、bench）不读这个变量，预算到点仍会被 verify
  直接终止——它们没有需要清理的子进程。
- **平台配置的 batch 16 / GA 1 是为这次 OOM 设的**：修复后是否有余量回到 32 或 accum=2，
  需在平台 2 卡环境实测后再改配置；平台注释里"11.57 GiB 是 lm_head all-gather"的归因待更正。
- **只改了适配层一处分支**：厂商 `clip_grad_norm_` 对 bf16 梯度会物化约 35 GiB 临时张量，
  AdamW step 有 15.25 GiB 临时张量——这两项与本修复无关，只记录未修。A100 / PPU / 昇腾上的
  显存收益、评测入口 `evaluate_retrieval.py` 的推理显存均未测。
- **基线为什么在第 3 步而不是更早失败没有确认**：代码侧的根因（整序列 logits）是确认的；具体在
  哪一步触发取决于分配器的缓存历史，本机没有逐事件追踪，见 [诊断报告](reports/diagnosis.md) §3.3。
- **证据文件的来源与可追溯性**：首轮逐命令的 JSON / 日志采集时修复目录尚未提交；当时的脚本与提交
  版本逻辑相同，只多两个后来删掉的未使用辅助函数（复现脚本另有一处说明文字后来改过）。
  `results/verify-2026-11-27.json` 是干净提交 `c2aef972` 上的重跑（6 个命令）。审阅修订
  （PR #11 评论 7210838015）改了两个 launcher、等价性脚本并新增 launcher 自测，受影响的脚本全部
  重跑，记录是 `results/` 里 2026-11-27 的第二批次文件；第一轮修订后的 `flag-fixes verify`（7 个命令）
  记录在 `results/verify-2026-11-27-r2.json`。
- **第二轮复审修订（PR #11 评论 7230246671，2026-11-28）**：改了 `run_job`（读 verify 的预算）、两个 launcher、
  E2E 入口的路径处理、launcher 自测（新增两部分，27 项）和管理工具的 `verify`（多传一个环境变量，附一条测试）。
  受影响的都已重跑，记录是 `results/` 里 2026-11-28 的文件；第二轮修订后的 `flag-fixes verify` 记录在
  `results/verify-2026-11-28.json`。
- **第三轮复审修订（PR #11 评论 7240112206，2026-11-28）**：改了 `run_probe` 与截止时间的计算、两个 launcher 的设备探测、
  FSDP2 launcher 的作业日志文件名、launcher 自测（六部分）。受影响的都用最终版重跑，记录是 `results/` 里带
  `-r3-2026-11-28` 的文件；第三轮修订后的 `flag-fixes verify` 记录在 `results/verify-2026-11-28-r2.json`。
  工具原始输出含本机绝对路径，未做脱敏或改写。
- **2026-12-02 记录的来源**：两卡验收与单卡复查用的 launcher、测试脚本与提交 `92afb27` 上的相同（PR #11 合入后的
  内容，fix 目录与 `main` 一致）；`tests/tiny_compute.py` 是当天新写的诊断脚本，它的原始输出在平台记录的
  `results/card-health-2026-12-02.json` 里。全部由 AI 代理自动执行，没有人工复核。
- **一键安装记录的来源**：`results/install-2026-12-02.json` 与 `results/verify-installed-2026-12-02.json`
  来自干净候选提交 `945f5cc`（清单翻转后的第一个提交）；其后的提交只增加记录与文档。第一次试装在
  apply 之后被试装脚本自身的错误中断（工具的三步都是 exit 0），回滚并重建目标树后完整重跑，经过记在
  同一个 JSON 的 `attempt_1` 里。
