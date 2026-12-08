# Ascend 910C problem29 平台基线（issue #4，首轮）

日期：2026-12-08 首轮
平台：昇腾 910C（torch_npu 报 `Ascend910_9382`，PCI Device ID `0xD803`，2 芯/板 × 8 板 16 芯，本轮单卡 + 2 卡）· 驱动 26.1.1 · 固件 9.0.0.9.220 · CANN 9.0.0（aarch64，`V100R001C10SPC001B250`）· torch 2.10.0+cpu · torch_npu 2.10.0 · flagtree triton 3.5.1（`0.6.1+ascend3.5`）
基线树：FlagGems `c107b318`（`v5.3.5-3-gc107b31`，干净工作树）· 候选树：`c107b318` + 一组未提交 fix 应用（wt 署名：gelu-5867 pow 常量、arith-5732 `_ascend/pow`、one-hot-5802、lift-fresh-5743、pointwise_dynamic；diff sha256 与 stat 见 `results/env_record.json`）
环境记录：`results/env_record.json` · 原始数据：`results/`（逐迭代样本、逐例判定、注入自测）· 复现命令见文末

执行口径与 issue #5（平头哥 ZW810E，`validation/thead-zw810e-problem29`）一致：同一生产判定 `comparator.py`、同一 126 用例精度矩阵、同一 18 项微基准（PR3 口径 12.25M 行）、同三种接入配置（native / gems_full / gems_selective），另按 issue #4 要求增加候选树对照与 2 卡分布式整步。

## 结论（首轮口径）

**平台判定：需优化 + full-enable 训练当前被平台阻断（F-4 chunk 反向未实现）。适用范围：FlagGems `c107b318` / 本软件栈（CANN 9.0.0 / flagtree 3.5.1 / torch_npu 2.10.0）/ 12.25M 尺寸集 / 单卡与 2 卡 / 本轮负载；不外推。**

1. **平台专属检查（issue 点名，全部实测确认）**：dispatch key = `PrivateUse1`、vendor 探测 `DeviceDetector → ascend`（backend 描述符 `fp64_enabled=False`）；同步/计时/显存接口为 `torch.npu.synchronize` / `torch.npu.Event(enable_timing=True)` / `torch.npu.{reset_peak,max}_memory_allocated`，全部可用；**torch.profiler 的 `ProfilerActivity.NPU` 不存在，`ProfilerActivity.CUDA` 捕获不到任何 NPU 设备事件（预检实测）**——命中/发射证据必须走 `torch_npu.profiler`（msprof chrome trace，`scripts/npuprof.py`）。native 路径证据 = `Enqueue@aclnnGelu`，FlagGems 路径 = `Enqueue@gelu_none_kernel_rank_1`（enable 前后均在案，`results/probe1_dispatch.json`）。注册机制：`enable()` 注册 1012 个 aten 算子（gelu 族、`_fused_adam(_)` 等），`ne_.Scalar/ne_.Tensor` 注册被跳过（PrivateUse1 上已有 python kernel，torch_npu 侧预注册）；`only_enable` 有效（注册表替换为 gelu 族，排除项保持 native）。
2. **性能（微基准 18 项 × 3 独立进程，p50 取 3 进程中位）**：gems_full **15/18 慢于 native（3.3–6.2×）**，mm/sdpa/cast/transpose 持平（0.93–1.09×，未走 triton 或未被替换）；selective 使**全部排除项回到 native（0.89–1.08×）**，被包含的 gelu 族保持 3.2–5.6× 慢。候选树与基线全部比值差 ≤2%（无回归）。
3. **归因（probe5，进程隔离）**：线性拟合 **gems 截距 89.5/125.1 µs vs native 12.3/14.8 µs（gelu/add），且 gems 斜率大 1.6–3.3×**（0.0098–0.0204 vs 0.0061–0.0063 ns/元素）——与 ZW810E「斜率与 native 相同、纯固定成本」不同：**910C 上 triton kernel 逐元素执行本身也更慢**（固定成本与设备执行都差）。host enqueue：native 9.5–12.5 µs/次 vs FlagGems 107–127 µs/次；直调与 aten 注册入口命中同一 kernel 集合（enqueue 102.4 vs 110.6 µs，注册层 ~8 µs，主体在 flag_gems 调用链）。
4. **精度（126 用例，v6 逐位置判据，oracle=CPU fp64）**：**57 PASS / 39 DIFF / 30 FAIL（硬失败 exit 1）**。30 个硬失败全部位于 gelu 深负尾抵消/饱和区（fp32/bf16 的 large/typical × 三布局 + gelu_tanh fp16 large）：例 `gelu_none fp32 large`——oracle -8.2e-08、native -4.2e-09（自身相对误差 ~1.0）、gems -8.3e-07（相对 ~9.05）；绝对差 ≤8.2e-07（fp32）/ ≤6.5e-07（bf16）/ ≤7.2e-09（gelu_tanh fp32，gems 饱和到 -0.0）。**该区 oracle 条件数极差（native 同位置也达相对 1.0），绝对幅度小；按事先声明的逐位置判据构成 FAIL，训练影响评估列为移交项**。fp16 的 none/and_mul 因窄域提前下溢 native/gems 一致而全过（12 例 FTZ 位型 DIFF）。39 DIFF 与 ZW810E 结构相同（FTZ 位型差、±0 符号差、grad FTZ/±0）。判据实现与负例自测与 issue #5 共用：`comparator.py` 单元自测全过、`test_comparator_negative.py` 22/22、`--inject-fail` 生产入口自测污染用例判 FAIL 且 exit 1（`results/accuracy_matrix_inject.json`）。
5. **候选树数值中性（受控对照）**：同一 CPU 生成输入（逐 case input sha256 在案）下，候选树与基树 **126/126 输出 sha256 一致、90/90 梯度 sha256 一致**——wt fix 集在本平台（CANN 9.0 / flagtree 3.5，int32 pow 编译崩溃不复现）对 gelu 族数值为零影响；候选修复的价值是旧编译栈的鲁棒性，不是本栈的数值/性能变化。
6. **AdamW（native 栈探针；vendor 白名单不变）**：torch fused=True 在 910C **fp32 可用且 5 步轨迹与 stock 一致**（rel ≤1e-5）；**bf16 fused 在 torch_npu 2.10 不可用**（`TypeError: Got unsupported ScalarType BFloat16`）；fp16 stock 第 2 步起 loss NaN 发散、fused 保持有限——轨迹对比 N/A，如实记录（bf16 双方 loss 均停在 1024.0：更新量低于 bf16 ulp，两实现一致）。性能（336 张量 BGE-M3 口径）：stock 49.4 ms/步（413 次发射，foreach 链）vs fused 19.9 ms/步（679 次发射，`aclnnApplyAdamWV2`）= **2.5×**，为单次探针初步结果，不据此改 vendor 护栏。full enable 下 fused=True 会路由到 FlagGems 注册的 `_fused_adam(_)` triton kernel——其性能/精度评估为移交项。
7. **小模型（固定种子 gated MLP + 2 层 attention，fp32，8 步）**：**gems_full 被阻断（F-4，第一步 backward 即 `NotImplementedError: the derivative for 'chunk' is not implemented`），无 8 步对照**。native vs selective：逐步 loss 相对差 ≤1.14e-07（fp32 累积量级，与 ZW810E 的 ≤1.2e-07 同级）；16/16 参数 grad sha 不同（两套 gelu kernel 数值路径不同，与精度矩阵的 grad 位差一致）；profiler 命中证据 native=`aclnnGelu/GeluBackward`、selective=`gelu_none_kernel_rank_1/gelu_backward_none_kernel_rank_1`。稳态步时 native ~3.2–3.3 ms vs selective ~4.3–4.5 ms（被包含 gelu 族 3.5× 的代价）。同树 3 独立进程存在 fp32 舍入级运行间方差（r1 vs r2 ≤8.24e-08、r1 vs r3 逐位一致），**跨树 grad/loss sha 对比不具归因力**，树中性结论以第 5 条受控对照为准。
8. **多卡（2 卡 HCCL，issue 要求"有真实多卡环境时补通信/分布式整步"）**：DDP 2 卡 whole-step（forward+allreduce+AdamW）native 与 selective 各 6 步全部完成，loss 序列一致（0.102497→0.02226）、显式 allreduce 校验通过、梯度有限；**gems_full 2 卡同样被 F-4 阻断**。FSDP2（torch 2.10 `fully_shard`，bf16 mixed precision）2 卡 native 全流程可跑（loss 与 DDP 在 mixed-precision 量级一致 0.102489→0.022259）——与昆仑芯 F-P800-1（XCCL all-gather 卡死）对比，**本平台 HCCL 在本负载下未见同类阻断**（范围：2 卡/本轮负载）。8 卡整步与 FSDP2×FlagGems 未跑，登记 pending。
9. **平台阻断与对照（probe7，单次触发、不重试）**：**F-4（本轮新登记）**——full enable 下 `torch.chunk` 反向 `NotImplementedError`；`chunk/unsafe_chunk/tensor_split/split_with_sizes_copy` 均被注册但无 autograd 导数，native 控制通过，最小复现 `results/probe7_platform_blockers.json`；疑似注册机制问题（与后端无关），跨平台核对列为移交项。**ZW810E 的 F-1（sdpa 训练形状挂起）/F-2（matmul backward 挂起）在本平台不复现**（训练形状前向+反向、推理形状、matmul backward 全部在 300s 内完成）；gelu_tanh bf16 反向、gelu none fp16 前向对照亦通过。

## 微基准（p50 ms；3 独立进程取中位；分位数=进程内 30 次迭代统计；逐迭代样本在 `samples_ms`）

| 算子 | native p50 | gems_full p50 | full/native | selective p50 | sel/native | 候选 full p50 |
|---|---:|---:|---:|---:|---:|---:|
| cast_to/bfloat16 | 0.0555 | 0.0547 | 0.99 | 0.0559 | 1.01 | 0.0546 |
| cast_to/float32 | 0.0476 | 0.0462 | 0.97 | 0.0462 | 0.97 | 0.0441 |
| findmax/fp32 | 0.0418 | 0.2500 | 5.98 | 0.0449 | 1.07 | 0.2560 |
| gelu_and_mul/bf16 | 0.0563 | 0.3466 | 6.16 | 0.2190 | 3.89 | 0.3488 |
| gelu_and_mul_fused/bf16 | 0.0571 | 0.2116 | 3.71 | 0.2116 | 3.71 | 0.2096 |
| gelu_fwd_bwd_none/bfloat16 | 0.1680 | 0.6265 | 3.73 | 0.6265 | 3.73 | 0.6264 |
| gelu_fwd_bwd_none/float32 | 0.1716 | 0.6028 | 3.51 | 0.6025 | 3.51 | 0.6024 |
| gelu_fwd_none/bfloat16 | 0.0562 | 0.2791 | 4.97 | 0.2791 | 4.97 | 0.2791 |
| gelu_fwd_none/float32 | 0.0480 | 0.2680 | 5.58 | 0.2679 | 5.58 | 0.2680 |
| gelu_fwd_tanh/bfloat16 | 0.0570 | 0.1873 | 3.29 | 0.1849 | 3.24 | 0.1817 |
| gelu_fwd_tanh/float32 | 0.0466 | 0.1902 | 4.08 | 0.1894 | 4.06 | 0.1904 |
| mm_transposed/fp32 | 0.2565 | 0.2566 | 1.00 | 0.2565 | 1.00 | 0.2566 |
| mul_scalar/bfloat16 | 0.0428 | 0.2049 | 4.79 | 0.0434 | 1.01 | 0.2030 |
| mul_scalar/float32 | 0.0465 | 0.2089 | 4.49 | 0.0412 | 0.89 | 0.2079 |
| pointwise_add/bfloat16 | 0.0413 | 0.1979 | 4.79 | 0.0403 | 0.98 | 0.1976 |
| pointwise_add/float32 | 0.0410 | 0.2058 | 5.02 | 0.0389 | 0.95 | 0.2002 |
| sdpa_fwd/bf16 | 0.1208 | 0.1206 | 1.00 | 0.1204 | 1.00 | 0.1202 |
| transpose_copy/fp32 | 0.0552 | 0.0598 | 1.08 | 0.0512 | 0.93 | 0.0601 |

口径：`gelu_fwd_bwd_none` = 前向+反向合计；`cast_to/bfloat16` = bf16→fp32→bf16 往返；`gelu_and_mul` 形状 (4096,1280)、mm `[4096,1280]@[1280,2048]ᵀ`、sdpa `[8,16,512,64]` bf16 推理；warmup 5（排除 JIT/首编译），30 次 npu-Event 同步计时；首调用冷启动单独记录（`cold_first_call_ms`）。native 进程从不 import flag_gems。

## 归因证据（probe5，进程隔离）

| op | native 截距 | gems 截距 | native 斜率 | gems 斜率 |
|---|---:|---:|---:|---:|
| gelu fp32 | 14.75 µs | 89.51 µs | 0.0061 ns/元素 | 0.0204 ns/元素 |
| add fp32 | 12.26 µs | 125.10 µs | 0.0063 ns/元素 | 0.0098 ns/元素 |

host enqueue：native 9.5–12.5 µs/次 vs FlagGems 107–127 µs/次（gelu/add，1.2M/12.25M）。直调 vs aten 注册入口同一 kernel 集合、enqueue 差 ~8 µs。**与 ZW810E 的差异**：该平台拟合"斜率与 native 基本相同、慢在每调用固定成本"；910C 上斜率也大 1.6–3.3×——除调用提交成本外，triton kernel 的设备执行效率本身更低。两项均未拆分 python/libentry/triton-launch 各环节贡献，不作为最终根因结论。

## 精度矩阵判定汇总（v6，逐位置门，CPU fp64 oracle）

| 判定 | 数量 | 说明 |
|---|---:|---|
| PASS | 57 | 与 native 位级一致，或逐位置满足 `rel ≤ max(4·eps, 1.5×native同位置)` 且 FTZ 区位型一致 |
| DIFF | 39 | FTZ 区位型差（33 例）、±0 符号差（9 例）、grad FTZ（3）/grad ±0（3）——记录性接受 |
| FAIL | 30 | 逐位置门违例（深负尾抵消/饱和区，见结论 §4；top 违例四元组逐例归档）；**进程 exit 1** |

候选树 vs 基树（同输入对照）：126/126 输出 sha256 一致、90/90 梯度 sha256 一致（数值中性）。

## 覆盖与 pending

- ✅ 环境/dispatch/注册/命中证据：`env_record.json`、`probe1_dispatch.json`（enable 前后 + selective + 注册跳过记录）
- ✅ 三接入配置 × 两树微基准，3 独立进程逐迭代样本 + 错误聚合退出码
- ✅ 精度 v6（生产判定 + 注入自测 + 负例 22/22 + 候选树同输入对照 + 逐例证据）
- ✅ AdamW 正确性（fp32/bf16/fp16）+ 性能/发射计数 + 发射名证据
- ✅ 小模型 native/selective 上设备对照（8 步、device 断言、命中证据、3 进程方差记录）；gems_full 阻断出证
- ✅ 2 卡 DDP whole-step × 3 配置 + FSDP2 2 卡 native（HCCL allreduce 显式校验）
- ✅ 平台阻断探针（单次触发）：F-4 登记在案；ZW810E F-1/F-2 不复现的对照证据
- ⏳ pending（拆分为后续任务，不计通过）：
  1. **gelu 深负尾区逐位置归因**：native/Gems kernel 输出、fp64 oracle 与梯度的逐位置对照（区分 erf/tanh 实现质量与抵消放大），训练 loss/参数轨迹影响评估；
  2. **enqueue 固定成本 + 斜率差拆分**：Python / libentry / Triton launch / 设备执行分别测量（910C 斜率差是新证据，指向设备执行效率），之后再决定是否需要新的优化 fix；
  3. **F-4 chunk autograd 缺失**：按仓库模板另立独立 fix 条目（注册 autograd 导数或排除 chunk 族注册），修复后补 full-enable 训练复测；
  4. **真实 BGE-M3 runner**：本机无 FlagScale `examples/retrieval/` 入口、无 BGE-M3 权重与 T2Ranking 数据（HF 缓存仅 3 个小模型）——按 issue 口径登记 pending；本轮以固定形状 12.25M 微基准 + 固定种子小模型为替代负载，与真实整模型的差距未量化；
  5. **8 卡/更大规模分布式、FSDP2 × FlagGems 配置、F-4 修复后 full-enable 多卡复测**；
  6. **FlagGems `_fused_adam(_)`（full enable 下 fused=True 的实际路由）性能/精度评估**；torch_npu fused bf16 不可用是否阻塞训练侧决策待评估。
- 本轮为平台基线记录，**不构成任何 fix 的硬件验收**；现有条目 `draft / deployable=false / hardware_status=unverified` 维持不变；PR3 的 `-15.3%`/`-16.8%` 仍不得外推为本平台。

## 复现命令

```bash
cd validation/ascend-910c-problem29
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export ASCEND_RT_VISIBLE_DEVICES=2          # 单卡阶段；多卡阶段=2,3
bash scripts/run_all.sh                     # 全量驱动（46 阶段，逐阶段 rc 记录于 logs/run_all.log）

# 单项（示例）
PYTHONPATH=/root/FlagGems/src python3 scripts/probe1_dispatch.py --out results/probe1_dispatch.json
PYTHONPATH=/root/FlagGems/src python3 scripts/accuracy_matrix.py --out results/accuracy_matrix_baseline.json --tree-label baseline
PYTHONPATH=/root/FlagGems-candidate/src python3 scripts/accuracy_matrix.py --out results/accuracy_matrix_candidate.json --tree-label candidate
PYTHONPATH=/root/FlagGems/src python3 scripts/perf_matrix.py --config gems_full --tree-label baseline --out results/perf_gems_full_baseline_r1.json
PYTHONPATH=/root/FlagGems/src python3 scripts/probe5_overhead_attribution.py
ASCEND_RT_VISIBLE_DEVICES=2,3 PYTHONPATH=/root/FlagGems/src torchrun --nproc_per_node=2 scripts/probe8_multicard.py --config native --mode ddp --out results/probe8_ddp_native.json
python3 scripts/build_report.py             # 汇总 → results/report_summary.json + report_tables.md
```

预期非零退出（如实记录，不算 harness 失败）：`accuracy_matrix` 存在硬失败 exit 1；`--inject-fail` 自测 exit 1（污染用例必须 FAIL）；`probe7` 因 F-4 FAIL exit 1；`probe8_ddp_gems_full` 因 F-4 exit 1。

## 状态口径

**基线完成、需优化、full-enable 训练被阻断（F-4）**——不作为平台已验收或可部署结论；不据此把相关 fix 标记为 `deployable`；三平台状态矩阵更新见 `bundles/kunlunxin-bge-perf/README.md`。

## 修订记录

- 2026-12-08 首轮：完成 issue #4 首轮目标——得出"需优化 + full-enable 训练被 F-4 阻断"的平台结论；登记 F-4（chunk 反向 NotImplementedError）；确认 ZW810E F-1/F-2 不复现；host enqueue 固定成本 + triton kernel 斜率差双重归因；候选树同输入对照数值中性；2 卡 DDP/FSDP2 通过；真实 BGE-M3 runner 缺失登记 pending。

---
