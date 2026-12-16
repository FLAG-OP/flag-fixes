# Bundle: kunlunxin-bge-perf（problem29 答复包）

**面向问题**：problem29——"gelu / cast_te / findmax1d / tensor_calc_basic /
transpose 等算子严重拖慢昆仑芯 P800 训练吞吐（BGE-M3 对 A100 kernel 2.06×），
需要进一步优化"。

本 bundle 是该问题的整体答复包：3 个 fix + 1 组运行配置，按下方顺序应用。
组合验收已完成（整步实测，见"组合证据"）——单项 fix 的独立验证见各自
`fixes/<id>/`。

> **2026-11-17 更新（issue #9）**：三个 fix + GEMM env 已在**真实 BGE-M3 入口**
> （真权重 + 官方 THUIR/T2Ranking 重建 triplet-15 + 原始 FlagScale
> `examples/retrieval/`）完成基线与消融：单卡 wall **-16.8%**（native
> 3,572.4 → all-fixes 2,972.8 ms，3 独立进程），GELU 类目 -47.3%、其余类目
> 零变化，数值轨迹跨进程逐位可复现。下表 `-15.3%` 为重建负载口径，两者不可
> 互换。详见 [validation/kunlunxin-p800-real-bge-m3](../../validation/kunlunxin-p800-real-bge-m3/README.md)。

## 组成与应用顺序

| 序 | fix ID | 目标包 | 目标文件 | 内容 |
|---|---|---|---|---|
| 1 | `gelu-kunlunxin-pow` | flag_gems | `_kunlunxin/ops/gelu.py`、`_kunlunxin/fused/gelu_and_mul.py` | gelu 家族 libdevice `pow` → 乘法 |
| 2 | `adamw-fused` | flagscale | `train/train_retrieval.py` | AdamW 按参数类型自动选 `fused=True` |
| 3 | `flaggems-selective-enable` | flagscale | `train/utils/flaggems.py` | `flaggems_include` 选择性注册（必须与 1 同装） |
| 4 | 运行 env | 运行脚本 | `XMLIR_MATMUL_FAST_MODE=1`、`XMLIR_MATMUL_FAST_TUNE=1` | GEMM fast algo（精度逐位不变） |

1 与 2/3 顺序无关；3 必须在 1 之后（include 注册的 kernel 来自打补丁的
FlagGems）。所有 fix 均 draft / deployable=false / hardware_status=unverified。

## 逐项答复记分卡（problem29 点名的 5 项）

| 原问题项 | 基线 ms/步 | 现在 | Δ | 答复 |
|---|---:|---:|---:|---|
| **gelu** | 851.8 | 501.9 | **-349.9** | ✅ **已解决**（fix 1+3）；残余在本栈 ALU 下限，tanh 可再省 ~100 ms（训练侧决策） |
| **cast_te** | ~66 | 不变 | 0 | 🔍 **根因定位**：F.linear fc_fusion 前处理税（34 µs/次，全步 ~104 ms）；厂商项 = weight-scale 缓存（潜力 ~-49 ms/步） |
| **findmax1d** | ~40 | 不变 | 0 | 🔍 同上（与 cast_te 严格成对，同一厂商请求覆盖） |
| **tensor_calc_basic** | ~166（类目） | ~166 | **-11.5**（间接受益） | ⚠️ fused AdamW 消掉逐参数 scalar kernel；主体为厂商兜底 pointwise，无自收益空间 |
| **transpose** | ~150 | 不变 | 0 | ❌ 厂商 flash/SDPA 包装内部 layout，需厂商带原生 mask 的融合 attention |

清单外新增解决：**optimizer/AdamW -27.1 ms**（fix 2）、**GEMM algo -33 ms**
（env）、**FlagGems 接入方式**（fix 3，前提条件）。

## 组合证据（整步实测，重建负载 BGE-M3，reason.md 口径）

| 配置 | wall/step（3 步中位） | Δ |
|---|---:|---:|
| 基线 | 2,665.9 ms | — |
| + fix 2 | 2,641.7 | -0.9% |
| + fix 1+3（直接 remap） | 2,313.8 | -13.2% |
| + fix 1+2+3（直接 remap，D） | 2,296.6 | -13.9% |
| **+ fix 1+2+3（FlagScale 集成路径，E）** | **2,291.0** | **-14.0%** |
| **E + env（最终推荐配置）** | **2,258.3** | **-15.3%（吞吐 +18.1%）** |

对 A100（kernel 1,419 ms）：1.86× → **1.59×**（剩余差距收敛 35.4%）。
kernel 归因逐类目对照：gelu -349.9、optimizer -27.1、elementwise -11.5、
gemm(env) -32.7，其余类目零变化——**修复只动了该动的地方**。

组合级数据：`problem29/step-experiment/`（A–F + env-E* 原始 JSON/log）。

## 已知边界与遗留

- 全部 `hardware_status=unverified`：平台整模型 x-benchmark 未跑（本机无
  runner/模型/数据）；A/B 矩阵复跑命令见 problem29/RESULT.md 第五阶段。
- 训练侧决策项：`approximate="tanh"`（gelu 再省 ~100 ms/步，bf16 输出差异
  ~1 ulp 量级，需 loss 曲线签核）。
- 厂商移交项：①fc_fusion weight 侧 amax/cast 缓存（税不缓存，每步冗余
  20 次，~49 ms/步）；②gelu/gelu_backward 做 fc_fusion activation epilogue
  （cuBLASLt EPILOGUE_GELU 先例，预估 200–300 ms/步）；③libdevice erf/exp
  质量（40 ns/元素）；④50+ XMLIR/HYDRA env 语义；⑤两个 Triton 编译器
  崩溃 bug（最小复现在 problem29/probes/）。
- 真实多卡 FSDP2：`cluster_cast_kl3`（12,399 次/步）的**单卡归因缺口已于
  2026-11-17 关闭**——真实 BGE-M3 入口单卡即出现 12,460 次/步（112.9 ms），
  见 validation/kunlunxin-p800-real-bge-m3 §C；多卡 FSDP2 本身登记**平台阻断
  F-P800-1**（XCCL all-gather 停在任意 SeqNum，7 触发 0 成功），通信分解待
  平台解决后按 `validation/kunlunxin-p800-real-bge-m3/scripts/run_fsdp2.sh` 复测。
- 边界验证遗留（PR3 四轮评审）：fp16 邻界输入（0x03FF）的 base/fixed
  dump **pending**——未打补丁 pow 路径触发 error 721 驱动异常并楔死
  设备（现场：gelu-kunlunxin-pow/results/history/），设备恢复后按
  `tests/verify_gelu_boundary.py` 流程补跑并刷新对比报告；
  当前已提交基线的 fp16 用例为 0x007F（bf16 邻界位型，对 fp16 是普通
  次正规数），patch 前后同输入对照仍有效，但不构成 fp16 邻界覆盖。

## 平台状态矩阵（PR #3 评审补充）

problem29 覆盖三个平台；**本 bundle 当前的证据只覆盖昆仑芯单卡**，
`-15.3%` 不得外推为三平台结论。昇腾/平头哥需要独立建立 fix 条目
（torch/npu 注册路径、dispatch、性能基线与数值门槛各不相同）。

| 平台 | 当前状态 | 后续动作 |
|---|---|---|
| 昆仑芯 P800/XPU3 | 2026-11-17 起有**真实 BGE-M3 入口**单卡证据（issue #9）：真权重 + 官方 T2Ranking 重建 triplet-15 + 原始 FlagScale 入口，3 独立进程消融 native 3,572.4 → all-fixes 2,972.8 ms（**-16.8%**），GELU 类目 -47.3% 且厂商 `*_highprecision_nv` kernel 全部切换、其余类目零变化；数值轨迹跨进程逐位可复现（跨配置为六步轨迹观察、形式精度验收 pending）；原始 problem29 kernel 次数口径全部重现（cluster_cast_kl3 12,460 次/步单卡复现，归因缺口关闭）；FSDP2 2 卡登记**平台阻断 F-P800-1**（XCCL all-gather 停在任意 SeqNum，7 触发 0 成功；单卡 DDP 全轮可用）。整模型平台 x-benchmark 与 owner 审核仍未完成 | 证据：[validation/kunlunxin-p800-real-bge-m3](../../validation/kunlunxin-p800-real-bge-m3/README.md)；后续：x-benchmark、owner 审核、F-P800-1 解决后 FSDP2 复测与通信分解、GELU tanh 候选（真实直方图 none 638.8 vs tanh 284.4 ms/步，待轨迹验证）与冷缓存编译停顿移交项；首轮误判的 "4.8× 变长 shape 开销" 已撤回 |
| 昇腾 910C | 2026-12-08 首轮 + 审阅修订（issue #4，PR #25，非 fix 验收）：判定"**需优化 + full-enable 训练被平台阻断（F-4 chunk 反向 / F-5 转置前向错乱）**"——FlagGems `c107b318` 全量 enable 18 项微基准 **13/18 慢于 native（3.24–6.30×，pointwise 族）**，cast/mm/sdpa/transpose 持平（0.98–1.12×）；selective 使排除项回到 native（0.90–0.99×）；归因=host enqueue 固定成本（114–131µs vs native 9–12µs）**且同形状设备执行时长显著更慢**（msprof 开启时 12.25M gelu fp32 设备 587 vs 33µs/次 = 18×、1.2M 4.75×；无 profiler 整次调用 0.268 vs 0.045ms = 5.96×，常规性能以无 profiler 表为准）；gelu 族 126 用例 v7 判据（NPU 构造布局 + stride 断言）**44 PASS/26 DIFF/56 FAIL**：36 例为**F-5 转置输入前向错乱**（输出近似乱序，sorted multiset 差 ≤4.7e-4，逐元素最大差 >4.0；F-5 仅前向（12 对同值连续/转置输入的直调梯度 sha 逐对相同而前向 sha 逐对不同）；直调双输入梯度单独判定 d/da 21/10/5、d/db 18/9/9（FAIL 属尾区精度类）；组合路径 d/db 在转置 12 例失败；两树同缺陷，最小复现在案），20 例为深负尾/饱和区精度差（绝对差 ≤4.84e-06）；**F-4（chunk 反向无 autograd 导数）阻断 full-enable 训练（单卡+2 卡）**；ZW810E 的 F-1/F-2 不复现；AdamW：**fp32/bf16 stock vs fused 在声明容差内一致**（计划参数尺度 + 逐步参数变化/一二阶矩/有限性归档）、**fp16 stock 第 1 步 inf→NaN 为平台发现**、fused fp16 有限；"bf16 fused 不可用"系旧 harness 误报已更正；336 张量 stock 49.3ms vs fused 19.8ms（2.5×，单次探针）；候选树同输入 126/126+126/126 sha 一致、p50 相对基线 −6.59%~+1.34%（有快有慢，含未改动算子 → 环境噪声，不归因代码）；2 卡 HCCL DDP whole-step 双 rank 有限/通信/sha 校验通过、FSDP2 2 卡 native 通过（HCCL 无 F-P800-1 同类阻断，范围 2 卡）；驱动逐阶段预期退出码 + 当次产物/3×30 样本/双 rank 校验 + 两个回归用例；真权重 BGE-M3 runner 本机缺失登记 pending | 证据：[validation/ascend-910c-problem29](../../validation/ascend-910c-problem29/README.md)；后续：F-5 移交 FlagGems ascend pointwise/dispatch、F-4 独立 fix、尾区逐位置归因、enqueue/斜率环节拆分、真实 BGE-M3 入口、8 卡与 FSDP2×FlagGems、`_fused_adam` triton 路由评估；fix 条目与验收另立 |
| 平头哥 ZW810E | 2026-11-12/13 首轮平台基线完成（issue #5，非 fix 验收，第三轮修订）：判定"需优化 + gems_full 训练当前被平台阻断"——FlagGems `29e14822` 全量 enable 18 项微基准 18/18 慢于 native（1.29–6.45×），归因=host 侧 per-call enqueue 固定成本 ~55–69 µs（截距拟合 60.4/70.0 vs 4.7/4.6 µs，斜率与 native 相同，环节拆分未做、非最终根因）；gelu 族 126 用例 v6 逐位置判据 72 PASS/39 DIFF/15 FAIL（15 硬失败=gelu_backward 小梯度近抵消区 gems 达 native ~2×、abs ≤1e-6；gelu_tanh fp32 平滑区 ~2.5×）；**平台阻断 F-1/F-2**（sdpa 训练形状前向挂起、matmul backward 挂起，单次触发出证，待平台恢复隔离复验）；"平台文档 13 算子 12 慢"口径与实测方向一致 | 证据：[validation/thead-zw810e-problem29](../../validation/thead-zw810e-problem29/README.md)；后续：F-1/F-2 平台恢复复验、enqueue 路径探索、gelu_backward 数值评估、厂商 kernel/融合移交项，fix 条目与验收另立 |

`adamw-fused` 的 fused 选择已按评审加入 vendor 护栏：非 KunlunXIN 平台
默认 stock（显式请求也回退并记录原因），后续平台验证完成后再加入
`_FUSED_ADAMW_VALIDATED_VENDORS` 集合。

**第六轮更新（2026-12-09，全尺寸对照修正）**：pooling/loss 对齐上游（CLS + fp32 normalize + scores/temp + CE）；逐行长度分布拟合真实批次（最长行=归档宽度）；吞吐修正为 30.0 queries/s（40 query/步）；native **1316.6 ms/步**；trim（真实分布，padding 60%→36.7%）**−13.1%**、trim+fused **−15.0%**（1118.7 ms、17.0 GB）、在线重排 −12.4%；数值对照改用独立原生参考（Δθ/梯度/矩采样切片，全部首超差位置=null），native 自身跨进程方差实测（emb 0.0、loss ≤2e-6）为容差依据；DDP 前向经 wrapper、reduce 后梯度跨 rank 一致、无广播参数一致；F-6 表述更正（autotune 试跑 grad_input mm 候选配置时遇不识别 SPLIT_K）。第五轮 −23.2%/−25.1% 系合成长度分布过平，以本轮为准（旧记录保留对照）。详见 [fullsize](../../validation/ascend-910c-problem29/fullsize/README.md)。

**第二十九轮收尾更新（2026-12-15，昇腾列最终口径）**：全尺寸五分支真实损失口径下，**昇腾选择性注册验收完成——入选 `gems_mul`**（`only_enable(["mul"])` + 原生 GELU/AdamW + 原始布局）：三种子 step-1/step-6 embedding 与 logits **逐位一致**、15 步 loss ≤2e-06（低于 native 重复运行噪声带 0.000053）、3 进程 p50 中位 **1327.1 ms = −15.2% vs 旧 selective 1565.4（−238.3 ms/步）**、+0.82% vs native 1316.3；双卡两步跨 rank 梯度/参数 sha 一致并命中 triton mul kernel；生命周期（安装/启用/回退/禁用）5/5。淘汰：gelu 前向（设备 4.4× + 前向差异）、gelu_backward（1-ulp 种子三种子 step-6 全超差）、fp32 更新精度变体（种子在反向梯度，不缩小差距）、add_mul（调用链开销 9,244 次/step → +19.2%）、sum_dim（设备 5.22×/non-inner 逐位不一致 → 整步 +15.8%/+6.7%）、gems_full（F-4 阻断）。范围限定：仅已测软件栈/形状/候选；GELU 前反向、F-4、Recall@K/MRR（待标注集）独立跟踪。证据见 [fullsize README](../../validation/ascend-910c-problem29/fullsize/README.md)（PR #25/#28 已合入）。
