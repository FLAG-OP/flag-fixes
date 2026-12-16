# 昇腾 910C Problem29 平台验证

[全尺寸训练与复现步骤](fullsize/README.md) · [当前结果汇总](../../docs/current-status.md) · [三平台矩阵](../../bundles/kunlunxin-bge-perf/README.md#platform-status) · [Issue #4](https://github.com/FLAG-OP/flag-fixes/issues/4)

## 选择性注册验证（2026-12-15）

[PR #25](https://github.com/FLAG-OP/flag-fixes/pull/25) 和 [PR #28](https://github.com/FLAG-OP/flag-fixes/pull/28) 记录了从平台基线到算子筛选的过程。全尺寸 BGE-M3 使用固定随机权重，按 trace 重建 60 个微批次，每 4 个微批次更新一次参数，共 15 步。

- **配置**。仅启用 FlagGems `mul`，保留原生 GELU、普通 AdamW 和原始布局。三轮整步 P50 的中位数为 **1327.1 ms**，相对旧 selective（1565.4 ms）每步节省 238.3 ms，相对 native（1316.3 ms）慢 0.82%。
- **数值**。三个种子的第 6 步 embedding 和 logits 均与原生逐位一致，15 步 loss 的最大绝对差为 2e-6。双卡两步的梯度归约和参数更新通过跨 rank 一致性检查。
- **范围**。全尺寸图未触发 F-4（小模型的 `chunk` 反向缺少导数）或 F-5（转置输入的 GELU 前向错误）。历史全尺寸实验在全量启用时首先遇到 F-6，矩阵乘反向调优不识别 `SPLIT_K` 参数。全量启用和有标注的检索质量仍需单独验证，部署状态不变。

## 早期平台基线（2026-12-08）

以下保留前两轮微基准、小模型实验及后续全尺寸对照。各轮数字使用当轮基线。
平台：昇腾 910C（torch_npu 报 `Ascend910_9382`，PCI Device ID `0xD803`，2 芯/板 × 8 板 16 芯，本轮单卡 + 2 卡）· 驱动 26.1.1 · 固件 9.0.0.9.220 · CANN 9.0.0（aarch64，`V100R001C10SPC001B250`）· torch 2.10.0+cpu · torch_npu 2.10.0 · flagtree triton 3.5.1（`0.6.1+ascend3.5`）
基线树：FlagGems `c107b318`（`v5.3.5-3-gc107b31`，干净工作树）· 候选树：`c107b318` + 一组未提交 fix 应用（wt 署名：gelu-5867 pow 常量、arith-5732 `_ascend/pow`、one-hot-5802、lift-fresh-5743、pointwise_dynamic；diff sha256 `6486606e…`，stat 见 `results/env_record.json`）
环境记录：`results/env_record.json` · 原始数据：`results/` · 驱动日志：`logs/`（51 阶段逐阶段 rc 记账，`logs/phase_rc.jsonl`）· 复现命令见文末

执行口径与 issue #5（平头哥 ZW810E，`validation/thead-zw810e-problem29`）一致：同一生产判定 `comparator.py`、同一 126 用例精度矩阵、同一 18 项微基准（PR3 口径 12.25M 行）、同三种接入配置（native / gems_full / gems_selective），另按 issue #4 要求增加候选树对照与 2 卡分布式整步。

**第二轮修订（回应审阅四项）**：①驱动/报告可靠性——`run_all.sh` 逐阶段校验预期退出码并聚合（`phase_lib.sh`），`check_run.py` 校验当次产物、3 进程 × 30 样本、注入/F-4 预期用例与失败原因、双 rank 汇总；两个回归用例（阶段异常退出 exit 23、少一轮 perf 样本）入库并有负例自测；`build_report.py` 缺轮/缺样本拒绝出表；②AdamW 重做——bf16 用小参数尺度产生**可表示更新**并逐步记录参数变化、一/二阶矩对照、逐步有限性，更正"bf16 fused 不可用"的错误结论（实测可用，误报来自旧 harness 的 CPU `randn(dtype=bf16)`）；③性能——`cast_to/float32` 闭包晚绑定 bug 修正（原实际执行 fp32→bf16→bf16）并断言输出 dtype 后全量重跑；慢项计数按归档复算为 **13/18（3.24–6.30×）**，候选树偏差如实下修为 **−6.59%…+1.34%（有快有慢）**（非"≤2%"）；probe5 增加**同形状设备执行时长**证据（msprof 开启的设备事件比值；无 profiler 整次调用以微基准表为准）；④精度——切片/转置**在 NPU 上构造**并在调用前记录/断言 stride（detach 保留 stride；实测 clone 会把 (2560,2) 连续化），`gelu_and_mul` 补**双输入反向对照**与直调 API 反向归档；重跑后暴露 **F-5（转置输入下 FlagGems 前向输出错乱）**，如实登记。

## 结论（第二轮口径）

**平台判定：需优化 + full-enable 训练被平台阻断（F-4 chunk 反向未实现；F-5 转置输入前向错误影响使用转置视图的路径）。适用范围：FlagGems `c107b318` / 本软件栈 / 12.25M 尺寸集 / 单卡与 2 卡 / 本轮负载；不外推。**

1. **平台专属检查（issue 点名，全部实测确认）**：dispatch key = `PrivateUse1`、vendor 探测 `DeviceDetector → ascend`（backend 描述符 `fp64_enabled=False`）；同步/计时/显存接口为 `torch.npu.synchronize` / `torch.npu.Event(enable_timing=True)` / `torch.npu.{reset_peak,max}_memory_allocated`，全部可用；**torch.profiler 的 `ProfilerActivity.NPU` 不存在，`ProfilerActivity.CUDA` 捕获不到任何 NPU 设备事件（预检实测）**——命中/发射证据走 `torch_npu.profiler`（msprof chrome trace，`scripts/npuprof.py`）。native 路径证据 = `Enqueue@aclnnGelu`，FlagGems 路径 = `Enqueue@gelu_none_kernel_rank_1`（enable 前后 + selective 均在案，`results/probe1_dispatch.json`）。注册机制：`enable()` 注册 1012 个 aten 算子（gelu 族、`_fused_adam(_)` 等），`ne_.Scalar/ne_.Tensor` 注册被跳过（PrivateUse1 上已有 python kernel，torch_npu 侧预注册）；`only_enable` 有效。
2. **性能（微基准 18 项 × 3 独立进程 × 30 样本/进程，p50 取 3 进程中位）**：gems_full **13/18 慢于 native（3.24–6.30×）**——gelu 前向/前+反向（fp32/bf16）、`gelu_and_mul`（两 kernel 6.30×、fused 3.96×）、pointwise add / mul_scalar（fp32/bf16）、findmax；**5 项持平/接近**：cast_to fp32 0.98×、cast_to bf16 0.98×、mm 1.00×、sdpa 1.01×、transpose_copy 1.12×（未走 triton 或未被替换）。selective 使**全部排除项回到 native**（0.90–0.99×），被包含的 gelu 族保持 3.1–6.0×。候选树与基线 p50 偏差为 **−6.59%…+1.34%（有快有慢；含 wt 未触及的算子同样波动）**——运行顺序/环境噪声而非代码差异（两树数值 sha 完全一致），不宣称候选树性能变化。
3. **归因（probe5，进程隔离 + 同形状设备执行时长）**：线性拟合 **gems 截距 99.6/130.4 µs vs native 15.8/12.5 µs（gelu/add），且 gems 斜率大 1.5–3.4×**（0.0097–0.0203 vs 0.0060–0.0063 ns/元素）。**设备执行时长（msprof 开启时的设备事件比值，同形状同 profiler 相对比较；绝对值为 profiler 抬高值，仅用比值）**：1.2M 行 gelu fp32 native `aclnnGelu` 6.1 µs/次 vs Gems `gelu_none_kernel_rank_1` 29.1 µs/次（4.75×）；12.25M 行 32.6 vs **587.2 µs/次（18.0×）**；add 1.2M 4.9 vs 18.1（3.67×）、12.25M 24.9 vs 96.3（3.87×）。**该 18.0× 是开启 msprof 时的设备事件比值；关闭 profiler 后 Gems 整次调用 p50 ≈268 µs（native ≈45 µs，5.96×）——常规调用性能以无 profiler 的微基准对比表为准**。设备时长证据支持"设备 kernel 本身更慢"的方向（此前仅有 event 窗口斜率）。host enqueue：native 8.8–11.8 µs/次 vs FlagGems 113.7–131.2 µs/次；直调与 aten 注册入口同一 kernel 集合（enqueue 差 ~8 µs，主体在 flag_gems 调用链）。
4. **精度（126 用例，v7 逐位置判据，oracle=CPU fp64，切片/转置在 NPU 上构造并断言 stride）**：**44 PASS / 26 DIFF / 56 FAIL（硬失败 exit 1）**。56 硬失败分两类：
   - **F-5（新发现，36 例，全部 transposed 布局）**：FlagGems 前向在列主序（stride (1,N)）输入上**输出错乱**——例 [64,128] fp32：native 转置 vs 连续 0.0，Gems 转置 vs native 最大差 4.07，而输出近似为正确值的乱序（sorted multiset 差 ≤4.7e-4）；boundary 输入下 9 例 NaN 掩码不一致、9 例 Inf 符号不一致（NaN/Inf 位置被错序）；**同一输入的 d/da 梯度正确**（28/36 行 grad 门零违例，其余为 and_mul 的 d/db 受前向错乱影响）；sliced（stride (N,2)）正确；**基线与候选树同缺陷**（与 wt fix 集无关）。最小复现：`scripts/repro_gelu_transposed.py`（两树均 "reproduced": true）、`results/probe7_platform_blockers.json` 的 F5/F5_control。
   - **尾区数值差（20 例，contig/sliced × typical/large × fp32/bf16 + gelu_tanh fp16 large）**：深负尾抵消/饱和区，绝对差 ≤4.84e-06（本轮归档），oracle 条件数极差（native 同位置相对误差也达 1.0）；与首轮同类，按事先声明的逐位置判据构成 FAIL，训练影响评估移交。
   - 26 DIFF 为记录性差异（FTZ 位型 26、±0 符号 10、grad FTZ 6、grad ±0 6）。
   - 判据与自测（与 issue #5 共用 `comparator.py`）：单元自测全过、负例 22/22、`--inject-fail` 生产入口自测污染用例判 FAIL 且 exit 1（并被 `check_run` 校验"预期用例 + 失败原因"）。
   - **`gelu_and_mul` 双输入反向（组合路径 + 直调路径分别归档，审阅第三轮 item 2）**：
     - 组合路径（enable 下 `F.gelu(a)*b`）：d/da、d/db 分别按判据对照 native + fp64 oracle；
     - **直调路径（同一 `flag_gems.gelu_and_mul(a,b)` 调用中 a、b 同时求导）**：36/36 双梯度均填充（`fused_bwd: ok`）。**梯度门槛单独判定（第四轮审阅修正：此前 `fused_*_verdict` 为前向+梯度联合判定，前向错位泄漏进梯度栏）**：直调 **d/da 21 PASS / 10 DIFF / 5 FAIL**（转置 12 例 7/3/2）、**d/db 18 PASS / 9 DIFF / 9 FAIL**（转置 12 例 6/3/3）——FAIL 为尾区精度类，**非错序**；**F-5 对直调路径同样是仅前向**：12 对同值 contig/transposed 输入的直调梯度 sha **逐对相同（12/12）**而前向输出 sha **逐对不同（12/12）**；每行 `out_verdict`/`composite_*`/`fused_*` 判定分离入库；
     - 每行记录 `paths`（组合/直调归属）、`fused_da_*`/`fused_db_*` 判定字段与两侧梯度 sha；native 控制梯度在案。
   - **stride 证据**：每行记录 `input_stride`/`input_is_contiguous` 并与 CPU 参考断言一致（contig 连续；transposed (1,N)、sliced (N,2) 非连续）；此修正正是暴露 F-5 的前提（首轮 clone() 把切片连续化，审阅指出）。
5. **候选树对照**：同一 CPU 生成输入（逐 case input sha256）下，候选树与基线 **126/126 输出 sha256 一致、126/126 梯度 sha256 一致**（F-5 错乱在树间也是确定性的）——wt fix 集在本平台对 gelu 族数值零影响；其价值是旧编译栈鲁棒性。
6. **AdamW（native 栈；vendor 白名单不变）**：重做 harness——参数 N(0,0.02)（bf16 ulp(0.02)≈7.6e-5 ≪ lr 1e-3，更新可表示）、batch-8 sum loss（梯度 O(1)，避开 fp16 反向 FTZ）。**fp32 与 bf16：stock vs fused 在声明容差内一致**（fp32 losses rel ≤2e-6、参数步长差 ≤7.4e-6、矩尺度相对差 ≤1.3e-5；bf16 losses rel ≤6.6e-3、矩 ≤8.4e-3；逐 step 参数变化与一/二阶矩对照在 `results/adamw_check.json`）。**fp16：stock 路径第 1 步更新达 inf→NaN（两套 harness 尺度均复现）为平台实现发现**；fused 保持有限并记录轨迹（对比 N/A，如实归档）。**更正首轮错误**："bf16 fused 不可用"系旧 harness 的 CPU `randn(dtype=bf16)` 误报，实测 fused bf16 可用（直接 3/3 验证 + 本轮 5 步轨迹）。性能（336 张量 BGE-M3 口径）：stock 49.3 ms/步（413 次发射，foreach 链）vs fused 19.8 ms/步（679 次发射，`aclnnApplyAdamWV2`）= **2.5×**（单次探针，不改 vendor 护栏）。
7. **小模型（固定种子 gated MLP + 2 层 attention，fp32，8 步）**：**gems_full 被 F-4 阻断**（第一步 backward `NotImplementedError: the derivative for 'chunk' is not implemented`，单卡与 2 卡一致）。native vs selective：**本轮 3 独立进程逐步 loss 逐位一致，native vs selective 逐步 loss 也逐位一致**；16/16 参数 grad sha 不同（两套 gelu kernel 数值路径不同）；命中证据 native=`aclnnGelu/GeluBackward`、selective=`gelu_none_kernel_rank_1/gelu_backward_none_kernel_rank_1`；稳态步时 native ~3.0–3.2 ms vs selective ~4.3–4.6 ms（被包含 gelu 族 3.5× 的代价）。首轮观察到的进程间 fp32 舍入级方差本轮未复现，不作确定性声明。
8. **多卡（2 卡 HCCL）**：DDP whole-step native 与 selective 各 6 步完成，**两个 rank 分别归档**（`results/probe8_*.rank{0,1}.json`）：两 rank 梯度全有限、HCCL allreduce 校验各自通过、**跨 rank 参数/梯度 sha 完全一致**（DDP 同步正确）；gems_full 2 卡同样被 F-4 阻断。FSDP2（torch 2.10 `fully_shard`，bf16 mixed）2 卡 native 全流程可跑，两 rank 有限 + allreduce 通过（sharded 参数不跨 rank 比较 sha）。与昆仑芯 F-P800-1（XCCL 卡死）对比，**本平台 HCCL 在本负载下未见同类阻断**（范围：2 卡/本轮负载）。8 卡与 FSDP2×FlagGems 未跑，登记 pending。
9. **平台阻断（probe7，单次触发、不重试）**：**F-4**——full enable 下 `torch.chunk` 反向 `NotImplementedError`；`chunk/unsafe_chunk/tensor_split/split_with_sizes_copy` 均被注册但无 autograd 导数，native 控制通过；**F-5**——转置输入前向错乱（见 §4，与控制用例、两树一致、最小复现均在案）；**ZW810E 的 F-1（sdpa 训练形状挂起）/F-2（matmul backward 挂起）在本平台不复现**（训练形状前向+反向、推理形状、matmul backward、gelu_tanh bf16 反向、gelu none fp16 前向全部 300s 内完成）。
10. **驱动/报告可靠性（本轮新增）**：51 阶段全部经 `phase_lib.sh` 按预期退出码记账并聚合；`check_run.py` 校验当次产物（mtime ≥ run_start）、每配置 3 独立进程、每 op 30 样本、cast 输出 dtype、注入自测预期用例与原因、F-4/F-5 预期失败原因与控制通过、双 rank 有限性/通信/sha、AdamW 逐 step 记录；`build_report.py` 缺轮/缺样本**拒绝出表**（exit 2）。回归用例：`test_phase_lib.sh`（exit 23 vs 预期 0 → 驱动判定失败）、`test_check_run_negative.py`（篡改 rc=23 / 删除一轮 perf / 29 样本 → 校验器必须报错，pristine 归档必须通过）。

## 微基准（p50 ms；3 独立进程取中位；每进程 30 样本；分位数=进程内统计，逐迭代样本在 `samples_ms`）

| 算子 | native p50 | gems_full p50 | full/native | selective p50 | sel/native | 候选 full p50 |
|---|---:|---:|---:|---:|---:|---:|
| cast_to/bfloat16 | 0.0559 | 0.0550 | 0.98 | 0.0550 | 0.98 | 0.0524 |
| cast_to/float32 | 0.0577 | 0.0563 | 0.98 | 0.0526 | 0.91 | 0.0540 |
| findmax/fp32 | 0.0484 | 0.2456 | 5.07 | 0.0474 | 0.98 | 0.2370 |
| gelu_and_mul/bf16 | 0.0562 | 0.3538 | 6.30 | 0.2127 | 3.78 | 0.3404 |
| gelu_and_mul_fused/bf16 | 0.0543 | 0.2148 | 3.96 | 0.2100 | 3.87 | 0.2054 |
| gelu_fwd_bwd_none/bfloat16 | 0.1661 | 0.6264 | 3.77 | 0.6264 | 3.77 | 0.6264 |
| gelu_fwd_bwd_none/float32 | 0.1672 | 0.6028 | 3.61 | 0.6027 | 3.60 | 0.6027 |
| gelu_fwd_none/bfloat16 | 0.0583 | 0.2791 | 4.79 | 0.2791 | 4.79 | 0.2791 |
| gelu_fwd_none/float32 | 0.0450 | 0.2680 | 5.96 | 0.2680 | 5.96 | 0.2680 |
| gelu_fwd_tanh/bfloat16 | 0.0571 | 0.1852 | 3.24 | 0.1774 | 3.11 | 0.1785 |
| gelu_fwd_tanh/float32 | 0.0442 | 0.1922 | 4.35 | 0.1824 | 4.13 | 0.1846 |
| mm_transposed/fp32 | 0.2565 | 0.2565 | 1.00 | 0.2565 | 1.00 | 0.2566 |
| mul_scalar/bfloat16 | 0.0445 | 0.2108 | 4.74 | 0.0410 | 0.92 | 0.1969 |
| mul_scalar/float32 | 0.0437 | 0.2054 | 4.70 | 0.0393 | 0.90 | 0.2021 |
| pointwise_add/bfloat16 | 0.0405 | 0.2048 | 5.06 | 0.0394 | 0.97 | 0.1946 |
| pointwise_add/float32 | 0.0396 | 0.2057 | 5.19 | 0.0360 | 0.91 | 0.1954 |
| sdpa_fwd/bf16 | 0.1201 | 0.1218 | 1.01 | 0.1218 | 1.01 | 0.1222 |
| transpose_copy/fp32 | 0.0530 | 0.0596 | 1.12 | 0.0528 | 1.00 | 0.0604 |

口径：`cast_to/*` 为跨 dtype 往返（fp32→bf16→fp32 / bf16→fp32→bf16，输出 dtype 断言，修正了首轮晚绑定 bug——首轮 `cast_to/float32` 实际执行为 fp32→bf16→bf16）；`gelu_fwd_bwd_none` = 前向+反向合计；`gelu_and_mul` 形状 (4096,1280)、mm `[4096,1280]@[1280,2048]ᵀ`、sdpa `[8,16,512,64]` bf16 推理；warmup 5（排除 JIT/首编译），30 次 npu-Event 同步计时；首调用冷启动单独记录（`cold_first_call_ms`）。native 进程从不 import flag_gems。候选树 p50 相对基线 −6.59%…+1.34%（有快有慢、含未改动算子）→ 环境/顺序噪声，不归因于代码。

## 归因证据（probe5，进程隔离）

| op | native 截距 | gems 截距 | native 斜率 | gems 斜率 |
|---|---:|---:|---:|---:|
| gelu fp32 | 15.8 µs | 99.6 µs | 0.0060 ns/元素 | 0.0203 ns/元素 |
| add fp32 | 12.5 µs | 130.4 µs | 0.0063 ns/元素 | 0.0097 ns/元素 |

**同形状设备执行时长（msprof，相对比较）**：

| 形状 | 算子 | native kernel（µs/次） | Gems kernel（µs/次） | 比值 |
|---|---|---|---:|---:|---:|
| 1.2M fp32 | gelu | `aclnnGelu_Gelu_Gelu` 6.1 | `gelu_none_kernel_rank_1` 29.1 | 4.75× |
| 1.2M fp32 | add | `aclnnAdd_AddAiCore_Add` 4.9 | `add_func_kernel_rank_1` 18.1 | 3.67× |
| 12.25M fp32 | gelu | `aclnnGelu_Gelu_Gelu` 32.6 | `gelu_none_kernel_rank_1` 587.2 | **18.0×（msprof 开启；无 profiler 整次调用 0.268 vs 0.045 ms = 5.96×）** |
| 12.25M fp32 | add | `aclnnAdd_AddAiCore_Add` 24.9 | `add_func_kernel_rank_1` 96.3 | 3.87× |

host enqueue：native 8.8–11.8 µs/次 vs FlagGems 113.7–131.2 µs/次（gelu/add，1.2M/12.25M）。直调 vs aten 注册入口同一 kernel 集合、enqueue 差 ~8 µs。**结论**：910C 上除调用提交固定成本（~8–10× native 截距）外，**triton kernel 的设备执行效率本身显著更低且随形状放大**（12.25M gelu 设备时长 18×）；与 ZW810E（斜率与 native 相同、纯固定成本）不同。各环节（python/libentry/triton-launch）贡献未再细分，不作为最终根因；profiler 抬高绝对值，仅用同 profiler 下的 native/Gems 比值。

## 精度矩阵判定汇总（v7，逐位置门，CPU fp64 oracle，NPU 构造布局 + stride 断言）

| 判定 | 数量 | 说明 |
|---|---:|---|
| PASS | 44 | 位级一致，或逐位置满足 `rel ≤ max(4·eps, 1.5×native同位置)` 且 FTZ 区位型一致 |
| DIFF | 26 | FTZ 区位型差（26）、±0 符号差（10）、grad FTZ（6）/grad ±0（6）——记录性接受 |
| FAIL | 56 | 36 例 transposed 布局前向错乱（**F-5**）+ 20 例深负尾/饱和区精度差（绝对值 ≤4.84e-06）；**进程 exit 1** |

候选树 vs 基树（同输入对照）：126/126 输出 sha256 一致、126/126 梯度 sha256 一致。`gelu_and_mul` 前向/梯度判定分离（`out_verdict`、组合 `composite_da/db_verdict`、直调 `fused_da/db_verdict`）：组合路径 d/da 21/9/6（gelu_backward kernel 正确）、d/db 10/8/18（18 FAIL=转置 12 受前向错乱影响 + 尾区 6）；直调路径 d/da 21/10/5、d/db 18/9/9（梯度 sha 在 12 对同值连续/转置输入上逐对相同——F-5 仅前向，直调梯度 FAIL 属尾区精度类）。

## 历史对照

第五至八轮使用全尺寸 BGE-M3 和固定随机初始化，逐步将 pooling 和 loss 与上游训练对齐。下表记录当时的配置与容差检查，最终选用的配置见[全尺寸验证结论](fullsize/README.md#结论)。

**交付**：24 层/H1024/16 头/FFN 4096/词表 250002（567.8M 参数，XLM-R 架构 = BAAI/bge-m3 配置）bf16 固定随机初态（seed 20261208，构建脚本入库、确定性复现）；输入按 kunlunxin 单卡 trace（60 micro-batch = 15 optimizer step × 4 累积，batch 10、每 query 3 负例）重建——逐分支 rows/padded_length/有效 tokens 来自归档 trace，**逐行长度分布按第六轮要求拟合真实批次（最长行=归档宽度、重尾分布，总和=有效 tokens）**，token ID 为固定合成（seed 42），全部配置同一份，逐分支 sha16 指纹在案。**pooling/loss 第六轮起与上游对齐**：CLS（`hidden[:,0]`）→ fp32 `F.normalize` → scores/temp(0.05) → CE（labels=正例槽位），复用 `flagscale/models/retrieval/bge_m3.py` 的实现口径。超参 = bge_m3.yaml（lr 2e-5、wd 0.01、clip 1.0）。计时从设备侧输入就绪起；步 1–5 预热、6–15 计窗（400 query/窗口）。

| 配置 | 命中路径 | p50 ms/步（p95） | fwd/bwd/opt | queries/s | 显存 | Δ vs native | 数值对齐（对独立原生参考） |
|---|---|---|---|---|---:|---:|---|
| native | 全部 aclnn | **1311.7**（—） | 391.8/872.8/39.9 | 30.0 | 20.09 | — | 基准；跨进程 emb 逐位一致（0.0）、loss 差 ≤5.3e-5 |
| FlagGems full enable | 首错 **F-6**：autotune 试跑 grad_input mm 候选配置时 flagtree-ascend 不识别 SPLIT_K kwarg | — | — | — | — | **阻断** | 不可运行 |
| FlagGems基线 selective (BASE_TREE) | gelu=triton，其余 aclnn | 1559.6（—） | 522.6/990.0/40.1 | 25.3 | 20.09 | **+247.9 ms（+18.9%）** | **logits max_abs 0.097 超差（first_oot=[19]）**；emb rel-L2 6.1% 超差；loss 差 ≤9.0e-3（首超差=null） |
| 候选源码 selective (CAND_TREE) | gelu=triton（pow 修改） | 1559.7 | 531.5/988.0/39.9 | 25.3 | 20.09 | +248.0 ms（+18.9%）/ vs FlagGems基线 +0.1 ms | **logits 0.097 超差**；emb 6.1% 超差；pow 修改无整步收益 |
| native + AdamW fused | aclnnApplyAdamWV2 | 1285.4（—） | 389.7/869.3/11.1 | 30.9 | 20.09 | **−26.3 ms（−2.0%）** | logits 0.034 超差；emb 2.6% 超差；loss 首超差=null |
| native + trim（预裁剪） | aclnn；负例 padding 60.0%→**36.7%** | **1146.3**（—） | 376.9/726.2/39.9 | 33.5 | 17.00 | **−165.4 ms（−12.6%）** | **loss 第 2 步超 0.01（max 0.011）**；logits 0.103 超差；emb 3.8% 超差 |
| native + trim（在线） | aclnn；合并/排序/裁剪/还原在计时窗内 | 1159.9 | — | 32.8 | 17.00 | **−151.8 ms（−11.6%）** | 同 trim 预裁剪 |
| **native + trim + fused（第八轮历史候选）** | 裁剪 + ApplyAdamWV2 | **1137.8**（—） | 381.8/724.2/11.4 | **34.3** | 17.00 | **−173.9 ms（−13.3%）** | **loss 首超差=null**；logits 0.078 超差；emb 4.5% 超差 |
| FlagGems基线 selective+trim+fused | gelu=triton + 裁剪 + ApplyAdamWV2 | 1338.1 | 509.7/839.7/11.6 | 28.5 | 17.00 | +26.4 ms（+2.0%）/ **−221.5 ms（−14.2% vs FlagGems基线）** | logits 0.076 超差；emb 6.1% 超差；loss 首超差=null |
| 候选源码 selective+trim+fused | gelu=triton（pow 修改）+ 裁剪 + ApplyAdamWV2 | 1332.3 | 502.0/826.5/11.0 | 29.0 | 17.00 | +20.6 ms（+1.6%）/ **−227.3 ms（−14.6% vs FlagGems基线）** | logits 0.076 超差；emb 6.1% 超差；loss 首超差=null |

每个可运行配置 3 独立进程；吞吐按计窗实际 query 总数（4×10×10=400）/总耗时重算（第六轮修正：40 query/步；正例 token 只计一次）。msprof 泳道单列（profiler 抬高值，仅相对比较）：gelu native 51.4k vs selective 227.8k µs/步（4.4×），gemm/attention/norm 持平。**裁剪的排序/裁剪/还原在预裁剪变体中位于计时前，在线变体位于计时内（两者均标注）**。

**数值对照方法（第六轮修正）**：所有候选对**独立原生运行**（fs_native_r1 的 final params/moments/grads 采样切片 + probe）比较 Δθ、梯度、AdamW 一/二阶矩——此前 summarize 对名称含 native 的候选自比（假零差）已修正；采样范围=4 个参数张量 flatten()[:4096]（word_embeddings/position_embeddings/layer0 attn out/layer23 intermediate）与其梯度、矩同切片；容差及依据=native 自身跨进程实测方差（emb 0.0、loss ≤2e-6、grad_norm 0.0）之上再放宽到 loss 1e-2 / 其余 2e-2；全部候选**首次超差位置=null**。硬编码的 4.125 已删除，方差由实测重复运行计算。

**F-4 缩小**：全尺寸图 dispatch census `chunk_calls=0`（roberta attention 独立 q/k/v 投影）——F-4 不阻断全尺寸步；原始失败小模型：exclude 候选（`enable(unused=["chunk","unsafe_chunk","tensor_split","split_with_sizes_copy"])`）单卡（rc 1→0）与双卡（reduce 后梯度跨 rank 一致）恢复；逐 chunk 不同上游梯度 5 用例（可整除/不可整除/部分参与/dim1/非方阵）fallback 与原生逐位一致。narrow-based monkeypatch 候选失败（narrow 同样被注册且无导数，日志归档）。
**F-5 缩小**：非方阵 [37,257] 同值连续/转置——首错逻辑坐标/stride/错位计数在案（9444 个错位位置）；**独立原生参考（无 flag_gems 子进程）**下非均匀上游梯度：连续 fwd 差 4.7e-4（尾区精度），转置 fwd 差 **3.66（F-5）**而两侧梯度差 rel 4.2e-4（**F-5 仅前向**再次确认）；显式 contiguous 后调用正确（复制成本单列）；全尺寸图 `gelu_noncontig_inputs=[]`——F-5 不影响全尺寸步。
**双卡**：早期 selective + online + fused 组合 2 卡 HCCL DDP——**前向经 DDP wrapper**（第六轮修正：此前绕过 wrapper 无同步）、保留两卡各自输入、**reduce 后梯度跨 rank 一致（opt step 前）**、**更新后无任何显式广播的参数跨 rank sha 一致**、allreduce 探针保留（`fullsize/results/fs_ddp_final.rank{0,1}.json`）。
**设备异常记录**：SPLIT_K 形状 sweep 一次向量核异常（M=4096/L=1280，错误码 507035，芯片 3）——单次触发不重试，芯片自恢复，`results/device_exception_splitk_sweep.json`。

**第八轮历史对照**中，native 为 1311.7 ms/步，原生 trim + fused 为 1137.8 ms/步，耗时降低 13.3%。后者的 loss 在容差内，但 logits 和 embedding 均超差，未通过最终精度检查。当轮 selective 比 native 慢 18.9%，selective + trim + fused 慢 1.6% 至 2.0%。全量启用时该轮首先遇到 F-6。第五轮合成输入的长度分布较平，相关收益仅保留作历史记录。

第七轮的 13 个配置及三进程对照见[归因表](fullsize/results/fullsize_table.md)。当前选择性注册配置及三种子的精度证据见[全尺寸结论](fullsize/README.md#结论)。

## 早期测试覆盖与当时待验证的项目

- ✅ 环境/dispatch/注册/命中证据：`env_record.json`、`probe1_dispatch.json`（enable 前后 + selective + 注册跳过记录）
- ✅ 三接入配置 × 两树微基准，3 独立进程 × 30 样本，cast 输出 dtype 断言
- ✅ 精度 v7（生产判定 + 注入自测预期用例/原因 + 负例 22/22 + 候选树同输入对照 + NPU stride 证据 + 双输入反向 + 逐例证据）
- ✅ AdamW 正确性（fp32/bf16 一致；fp16 stock NaN 平台发现；逐步参数变化/矩/有限性）+ 性能/发射计数
- ✅ 小模型 native/selective 对照（8 步、device 断言、命中证据、3 进程逐位一致）；gems_full 阻断出证
- ✅ 2 卡 DDP whole-step × 3 配置（双 rank 有限性/通信/sha 汇总）+ FSDP2 2 卡 native
- ✅ 平台阻断探针（单次触发）：F-4、F-5 登记；ZW810E F-1/F-2 不复现对照
- ✅ 驱动/校验器可靠性与回归用例（阶段异常退出、少一轮样本、29 样本、pristine 通过）
- ⏳ pending（拆分为后续任务，不计通过）：
  1. **F-5 转置前向错乱**：移交 FlagGems ascend pointwise/dispatch 层（最小复现 `repro_gelu_transposed.py` 两树在案）；修复后按本矩阵 transposed 行回归；该缺陷影响任何以转置视图调用 gelu 类 pointwise 的训练路径；
  2. **F-4 chunk autograd 缺失**：按仓库模板另立独立 fix 条目（注册导数或排除 chunk 族注册），修复后补 full-enable 训练复测（单卡+2 卡）；
  3. **尾区逐位置归因**（20 例，绝对差 ≤4.84e-06）：native/Gems kernel 与 fp64 oracle 逐位置对照，训练影响评估；
  4. **enqueue/斜率拆分**：Python / libentry / Triton launch / 设备执行分别测量（设备时长已证 18×，环节贡献待拆）；
  5. **真实 BGE-M3 runner**：本机无 FlagScale `examples/retrieval/` 入口、无 BGE-M3 权重与 T2Ranking 数据——按 issue 口径登记 pending；本轮以 12.25M 固定形状微基准 + 固定种子小模型为替代负载，与真实整模型的差距未量化；
  6. **8 卡/更大规模分布式、FSDP2 × FlagGems、F-4/F-5 修复后复测**；
  7. **FlagGems `_fused_adam(_)`（full enable 下 fused=True 的实际路由）性能/精度评估**；torch_npu fused fp16 可用但 stock fp16 NaN 的边界影响评估。
  8. **全尺寸后续（第五轮）**：F-6（linear_backward autotune SPLIT_K × flagtree-ascend 兼容）移交后补跑 gems_full 全尺寸对照；trim+fused 组合的 2 卡扩展与 8 卡；真实 BGE-M3 整步（预训练权重到位后）与检索质量指标补充。
- 本轮为平台基线记录，**不构成任何 fix 的硬件验收**；现有条目 `draft / deployable=false / hardware_status=unverified` 维持不变；PR3 的 `-15.3%`/`-16.8%` 仍不得外推为本平台。

## 复现命令

```bash
cd validation/ascend-910c-problem29
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export ASCEND_RT_VISIBLE_DEVICES=2          # 单卡阶段；多卡阶段脚本内用 2,3
bash scripts/run_all.sh                     # 全量驱动（51 阶段，逐阶段 rc 记账于 logs/phase_rc.jsonl）

# 单项（示例）
PYTHONPATH=/root/FlagGems/src python3 scripts/probe1_dispatch.py --out results/probe1_dispatch.json
PYTHONPATH=/root/FlagGems/src python3 scripts/accuracy_matrix.py --out results/accuracy_matrix_baseline.json --tree-label baseline
PYTHONPATH=/root/FlagGems-candidate/src python3 scripts/accuracy_matrix.py --out results/accuracy_matrix_candidate.json --tree-label candidate
PYTHONPATH=/root/FlagGems/src python3 scripts/repro_gelu_transposed.py      # F-5 最小复现（exit 0 = 复现）
PYTHONPATH=/root/FlagGems/src python3 scripts/perf_matrix.py --config gems_full --tree-label baseline --out results/perf_gems_full_baseline_r1.json
PYTHONPATH=/root/FlagGems/src python3 scripts/probe5_overhead_attribution.py
PYTHONPATH=/root/FlagGems/src python3 scripts/adamw_check.py --out results/adamw_check.json
ASCEND_RT_VISIBLE_DEVICES=2,3 PYTHONPATH=/root/FlagGems/src torchrun --nproc_per_node=2 scripts/probe8_multicard.py --config native --mode ddp --out results/probe8_ddp_native.json
python3 scripts/check_run.py --root .       # 当次产物/预期退出码/3×30 样本/双 rank/预期失败原因
bash scripts/test_phase_lib.sh              # 回归：阶段异常退出（exit 23 vs 预期 0 → 驱动失败）
python3 scripts/test_check_run_negative.py --root .   # 回归：篡改 rc / 缺一轮 / 29 样本必须被拒
python3 scripts/build_report.py             # 汇总；缺轮/缺样本拒绝出表（exit 2）
```

预期非零退出（由 `run_all.sh` 按阶段声明校验，如实记录）：`accuracy_matrix` 三跑均 exit 1（存在硬失败）；`--inject-fail` exit 1（污染用例必须 FAIL）；`probe7` exit 1（F-4/F-5 复现）；`small gems_full`（单卡与候选树）与 `probe8_ddp_gems_full` exit 1（F-4 阻断）。任何其他偏离都会使驱动 exit 1。

## 状态口径

选择性注册的全尺寸验证已完成。F-4 影响使用 `chunk` 的小模型，F-5 影响非连续转置输入，这两条路径在本次全尺寸训练中均未触发。全量启用与业务质量仍需单独验证。相关 fix 保持 `draft / deployable=false / hardware_status=unverified`。

## 修订记录

- 2026-12-08 首轮：完成 issue #4 首轮目标——得出"需优化 + full-enable 训练被 F-4 阻断"的平台结论；登记 F-4；确认 ZW810E F-1/F-2 不复现；enqueue 固定成本 + 斜率差归因；候选树同输入对照；2 卡 DDP/FSDP2 通过；真实 BGE-M3 runner 缺失登记 pending。
- 2026-12-08 第二轮首跑记录：更新后的驱动在末两阶段（`test_check_run_negative`、`check_run`）因校验器自身三处缺陷（env 版本检查要求 "ascend" 子串、F-5 控制用例缺 DONE 标记、负例 fixture 未拷贝 F-5 日志）失败，**驱动按设计 exit 1（失败聚合生效）**；修复校验器后定点重跑末六阶段（repro×2 / probe7 / test_phase_lib / 负例自测 / check_run）全部通过，`logs/run_all.log` 保留失败首跑与通过重跑的完整记录，`logs/phase_rc.jsonl` 以最新记录为准。
- 2026-12-09 第四轮修正（回应 PR #25 复审 `679cbfee`）：直调 `fused_da/db_verdict` 由"前向+梯度联合判定"改为**梯度门槛单独判定**（前向单独 `out_verdict`；组合路径同样分离）——联合判定曾让 F-5 前向错位泄漏进梯度栏。梯度-only 复算（两树一致）：直调 d/da **21/10/5**（转置 12 例 7/3/2）、d/db **18/9/9**（转置 12 例 6/3/3）；12 对同值连续/转置输入的直调梯度 sha 逐对相同（12/12）而前向 sha 逐对不同（12/12）→ **F-5 对直调路径同样是仅前向**；行判定维持 44/26/56。`paths` 前向来源更正（前向=直调 kernel；组合梯度=F.gelu(a)*b；直调梯度=同调用双输入反向）。README/平台矩阵/#4 汇总同步。
- 2026-12-08 第二轮（本文件，回应 PR #25 审阅）：驱动逐阶段预期退出码 + 聚合与两个回归用例；`check_run.py` 当次产物/3×30 样本/注入与 F-4 原因匹配/双 rank 汇总；`build_report.py` 缺轮拒绝出表；AdamW 重做（可表示更新、逐步参数变化与矩对照、有限性、更正 bf16 fused 误报、fp16 stock NaN 平台发现）；`cast_to` 晚绑定修复后全量重跑、慢项复算 13/18（3.24–6.30×）、候选偏差如实下修、probe5 补同形状设备执行时长（12.25M gelu 设备 18×）；精度矩阵 NPU 构造布局 + stride 断言 + 双输入反向，**暴露并登记 F-5（转置前向错乱）**，硬失败 30→56 如实归档；三平台矩阵与状态文档同步至第二轮口径。

---
