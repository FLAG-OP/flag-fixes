# 昆仑芯 P800 上 Qwen3-Reranker-8B 的 2 卡 FSDP2 记录（problem26，多卡平台行为）

日期：2026-11-26/27 · 2026-12-01 复查 F-P800-1（见"复查"一节）· 2026-12-02 复查卡的状态并完成两卡验收
（见"2026-12-02 复查与两卡验收"一节）· 平台：昆仑芯 P800 OAM（8 卡节点；本验证用可见的 1、2 两张卡，每卡 96 GiB）·
目标树：FlagScale `wxj630/FlagScale@89f342e6`（`feat/retrieval-flagos`；修复树 = 基线 +
`reranker-last-token-logits` patch，前后 hash 见该 fix 的 `fix.yaml`）·
环境：`results/env_record.json`（torch 2.9.0+cu129 / transformers 4.57.6 / XPU-SMI 驱动 5.0.21.47 /
XPU-RT 5.13.0 / 分配器后端 `xpu native`）· 原始数据：[fix 的 results](../../fixes/reranker-last-token-logits/results/)
（逐次 JSON、trainer 日志、探针 JSON）· 执行者：AI 代理自动执行，没有人工复核 · 复现命令见文末。

**本记录不是任何 fix 的硬件验收。** fix 的状态、单卡证据与逐命令结果见
[fix 的验证记录](../../fixes/reranker-last-token-logits/reports/validation.md)。

## 结论（多卡口径）

- **平台记录的 OOM 已自然复现**：2 卡 FSDP2 + fp32 master + batch 32 + 真实权重，数据换成每一对都截断到
  640 的长文档子集后，基线第 3 步反向在两个 rank 同时报 `Tried to allocate 11.57 GiB … 20.77 GiB is free …
  71.66 GiB is allocated by PyTorch`（平台记录 11.57 / 20.90 / 71.68）。
- **修复树走过了那一步，但没有一次干净退出**：同一数据上第 4 次尝试 step 1–3 全部完成，随后停在
  validation。本机 2 卡主干共触发 14 次，两棵树都被集合通信卡死打断。
- **平台阻断 F-P800-1 再次触发**（[首次登记](../kunlunxin-p800-real-bge-m3/README.md) §E.3）：
  `Watchdog caught collective operation timeout`，`OpType=_ALLGATHER_BASE`，终止点 SeqNum=3/22/190/379/609，
  与 payload 大小无关。这次多了两条观察：不同树、不同数据下多次停在**相同的 SeqNum**（三次 379、
  两次 190），说明卡死点和训练循环里的特定位置有关，具体是哪个集合通信没有逐个对上；小模型上的
  时序探针显示，所有 rank 前向前有一段空闲时 3/3 不卡，单边延迟、barrier、以及把这个空闲搬进
  8B trainer 都不行。
- **2026-12-01 复查更正**：上一条里的"集合通信卡死"是症状。卡死时设备上有 kernel 启动后不结束，驱动在内核
  日志里记为 `KL_XID_KERNEL_EXCEPTION`；它**单个 rank、一张卡**就能复现，别的租户的进程在其他卡上也有
  同类记录——跨卡通信不是必要条件。11-26/27 的 14 次双卡运行中，部分出现超时或设备异常。由于缺少当时的现场和驱动记录，具体原因仍待确认。
  当天再试两卡验收 6 次，全部 0 步；当天单 rank 的卡死有一个运行时开关能缓解，两 rank 的没有。
  见"2026-12-01 复查"一节。
- **2026-12-02 两卡验收跑通（带开关）**：机器没有重启，卡 0、1、7 仍处于故障状态（连约 50 MiB 的矩阵乘都
  卡死），卡 2、3、4、5、6 正常；两 rank 的纯集合通信探针带 `XPU_EVENT_KL3_ENABLE=0` 当天 4/4 通过
  （12-01 是 0/7），不带 0/2。在卡 5、6 上、带开关、平台形态：同日同卡的基线第 3 步反向 OOM（与平台记录
  逐项吻合）；修复树 3 步 + validation + test 干净退出，整个训练划分（7 步）也跑完两次。
  见"2026-12-02 复查与两卡验收"一节。

## 与 problem26 对账

| 问题里的说法 | 对账结果 |
|---|---|
| "显存碎片化无法分配连续显存" | 属实。P800 这套 torch 构建里 expandable segments 不可用（见下节）；空闲显存零散后，11.57 GiB 的请求在设备空闲 72.84 GiB 时仍失败 |
| "导致显存爆炸" | 属实，但那块显存本来就不该申请：11.57 GiB 是适配器对每个位置都算的词表 logits，每条序列只用 1 行。修复后 LM head 单次输出 18.5 MiB |
| 平台注释："lm_head 的 all-gather 要一整块 11.57 GiB" | 不成立。all-gather 的是 lm_head 权重，621,236,224 × 2 B = 1.157 GiB（trainer 日志 `gathers 1185 MiB`）；11.57 GiB 与 `64 × 640 × 151,669 × 2 B` 逐字节相等 |
| 平台注释："vendor allocator 不支持 expandable_segments" | 属实，且能定位到构建层：`libc10_cuda.so` 里 PyTorch 用于虚拟内存管理的驱动接口（`cuMemCreate`、`cuMemAddressReserve`、`cuMemMap` 等）全部是只会断言的占位实现，几个 torch 动态库里对它们没有任何外部符号引用；`CUDAAllocatorConfig.h` 在没有 `PYTORCH_C10_DRIVER_API_SUPPORTED` 时把该选项强制关掉并告警 |

## 2 卡触发清单（主干 14 次）

| # | 树 | 权重 / 数据 | batch | 走到 | 终止方式 | 用时 |
|---|---|---|---|---|---|---:|
| 1 | 基线 | 随机 / 常规 | 32 | step 1 | watchdog，SeqNum=190 | 712 s |
| 2 | 修复 | 随机 / 常规 | 32 | step 1–2 | watchdog，SeqNum=379 | 721 s |
| 3 | 修复 | 随机 / 常规 | 16 | 0 | 设备 `kl3ChannelCheckErrors failed … A kernel exception has occurred`（status 702） | 1233 s |
| 4 | 修复 | 真实 / 常规 | 32 | step 1–3 + validation | watchdog，SeqNum=609（训练循环结束后的收尾） | 737 s |
| 5 | 基线 | 真实 / 常规 | 32 | step 1–2 | watchdog，SeqNum=379 | 724 s |
| 6 | 基线 | 真实 / 长文档 | 32 | step 1–2 | **step 3 反向 OOM**（两个 rank 同时；自然复现，干净退出） | 70 s |
| 7 | 修复 | 真实 / 长文档 | 32 | step 1 | watchdog，SeqNum=190 | 718 s |
| 8 | 修复 | 真实 / 长文档 | 32 | step 1–2 | watchdog，SeqNum=379 | 730 s |
| 9 | 修复 | 真实 / 长文档 | 32 | 0（第 1 步前向） | 900 s 内 watchdog 未触发，launcher 超时终止 | 900 s |
| 10 | 修复 | 真实 / 长文档 | 32 | **step 1–3** | 停在 validation 的首个集合通信，launcher 超时终止 | 420 s |
| 11 | 基线 | FSDP2 单元测试（4 层） | — | 跑完 | exit 1，仅 lm_head 投影判据失败（预期） | 329 s |
| 12 | 修复 | FSDP2 单元测试 | — | 第 1 步前向 | launcher 超时；SeqNum=3（块 all-gather） | 900 s |
| 13 | 修复 | FSDP2 单元测试 | — | 第 1 步前向 | watchdog，SeqNum=22（norm all-gather） | 689 s |
| 14 | 修复 | FSDP2 单元测试 | — | 跑完 | **exit 0**，两 rank 全过 | 26 s |

长文档子集：`tests/build_long_parquet.py` 从 T2Ranking `triplet-15` shard 0 选出正负样本都超过 592 token
预算的 454 行（414 / 13 / 27 落在 train / validation / test）。常规数据下前几步的 batch 较短，基线不会触发
11.57 GiB 的请求，所以自然 OOM 只在长文档上出现。

## 分配器

`tests/probe_p800_allocator.py`（[原始数据](../../fixes/reranker-last-token-logits/results/allocator-probe-2026-11-27.json)）：

| 模式 | 堆状态 | 11.57 GiB 请求 |
|---|---|---|
| A 空卡 | 设备空闲 95.97 GiB | 成功 |
| B 82 × 1 GiB，隔一块释放一块并交还设备 | 设备空闲 54.97 GiB | 成功 |
| C 同 B，空洞留在 PyTorch 缓存 | 设备空闲 13.97 GiB | 成功 |
| D 221 块（64 MiB–1 GiB）释放 2/3 并交还设备 | 设备空闲 **72.84 GiB**，PyTorch 缓存空闲 0 | **OOM**；随后 1.25 GiB 成功 |
| E 同 D，`PYTORCH_ALLOC_CONF=expandable_segments:True` | 设备空闲 72.75 GiB | **同样的 OOM**，没有告警 |
| E 同 D，`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` | 设备空闲 72.75 GiB | **同样的 OOM**，告警 `expandable_segments not supported on this platform` |

为什么不可用（`results/env_record.json` 的 `expandable_segments_build_support`）：PyTorch 的 expandable
segments 建立在 CUDA 驱动的虚拟内存管理接口上；本机构建的 `libc10_cuda.so` 里这些接口全是
"INTERNAL ASSERT FAILED … driver_api.cpp:23" 的占位实现，`libc10_cuda.so`、`libtorch_cuda.so`、
`libtorch_cpu.so` 对 `cuMemCreate` / `cuMemAddressReserve` / `cuMemMap` 等没有任何外部符号引用；
实际生效的是厂商的 `xpu native` 分配器后端。厂商运行时底层能否提供等价能力，需要厂商回答。

## 对阻断本身的探索（小样本，供运行时层参考）

| 探针 | 做法 | 结果 |
|---|---|---|
| 步骤边界主机同步 | 2 rank FSDP2 单元测试，交错 3+3 次：plain / 每次前向前与每个 optimizer step 后 `torch.cuda.synchronize()` | plain 1/3、sync 2/3 通过——不显著 |
| 主机时序（`tests/probe_xccl_timing.py`） | 2 层小模型走真实 `apply_fsdp2`，4 步，交错 3 轮 × 4 变体 | plain **0/3**（都停在第 0 步前向）、rank 1 单边睡 3 s **0/3**（停在第 0/2/3 步）、`barrier` 1/3、**两 rank 都睡 3 s 3/3 干净退出** |
| 把 3 s 空闲搬进 trainer | 修复树、长文档、batch 32，每次前向前所有 rank 睡 3 s | step 1–2 完成后仍停在第 3 步 |

原始数据：`f-p800-1-sync-ab-2026-11-27.json`、`f-p800-1-timing-probe-2026-11-27.json`（均在 fix 的 results）。
这些试验用的 harness 开关都已移除，仓库里的脚本只跑 plain 运行。

## 2026-12-01 复查：F-P800-1 是设备侧的 kernel 异常

**起因**：再次尝试两卡验收（修复树、batch 32、长文档子集、10 步），6 次全部在第一步之前卡死（卡 0、1 上
5 次，卡 5、6 上 1 次），每次都由 launcher 按作业 id 清理，无残留进程。于是不再重试，改为抓现场、做最小
复现、读内核日志。以下全部由 AI 代理自动执行，没有人工复核；原始证据在 `results/`。

### 卡死现场

用 py-spy 在卡死现场抓两个 rank 的调用栈（Python 与本地帧），同时记录 xpu-smi 与进程状态。三种形态
（`results/stacks-2026-12-01.txt`）：

| 形态 | 主机线程停在哪里 | 卡的状态 |
|---|---|---|
| A. 两 rank 训练器，FSDP 初始化阶段（卡 0,1，4 次；换了拷贝开关也一样） | 一个 rank 在 `tensor.to(device)` 里等当前流（`copy_h2d_by_memcpy → do_host2device → xpu_wait`，只搬了约 6 个块）；另一个 rank 初始化已完成，睡在前向的第一个 all-gather 里 | 前者的卡 100%、约 100 W；后者 0% |
| B. 两 rank，只有集合通信的探针（卡 0,1） | 第一个集合通信的通信器初始化 `bkcl::init_rank`：一方睡在 `net_socket_all_gather → recv` 等对端的消息；另一方在 `kl3::init_device_param → xpu_free` 里等自己的卡，还没走到发消息那一步 | 同上（卡 5,6 上抓到过角色互换的同一处） |
| C. 单 rank 训练器（一张卡，没有对端；3 次） | 两次停在第一步的反向，一次停在前向里 linear 首次创建上下文时的等待 | 该卡 100%、约 100 W |

共同点：**设备上有 kernel 启动后不结束**，主机线程只是走到下一个需要等设备的地方才停下。开着 kernel
追踪的那次（`XPUAPI_DEBUG=2`）显示，第一步反向的 `reduce_scatter`（`nranks=1`，约 369 MiB）是最后
一个被分发的调用，之后没有任何输出。此前登记的 `Watchdog caught collective operation timeout …
_ALLGATHER_BASE` 在这些现场里是等待的一方在等那个卡住的 rank，不是集合通信本身出了问题。这只对 12-01
抓到现场的卡死成立；11-26/27 的那 14 次没有现场，驱动日志也已无法回查（内核日志缓冲区只覆盖约 3–5 小时），
它们的具体原因仍待确认。

### 最小复现

`fixes/reranker-last-token-logits/tests/probe_bkcl_collectives.py`：只有 all-gather 和 reduce-scatter，
按训练器里的尺寸各做 50 轮，没有模型、FSDP 或 FlagScale。正常约 5 秒跑完；卡死即超时。

| 形态 | 不加开关 | 加 `XPU_EVENT_KL3_ENABLE=0` |
|---|---|---|
| 1 rank，1 张卡 | 2/39 跑完 | **6/6 跑完** |
| 2 rank，2 张卡 | 0/3 | 0/6 |

`XPU_EVENT_KL3_ENABLE` 是厂商导入钩子在 `import torch` 时默认设成 1 的变量。真实的单 rank FSDP2 训练器
（bf16 master，batch 16）与探针一致：不加开关 0/3，加了 2/2（各 5 步 + validation，约 42 秒，两次 loss
逐项相同）。两 rank 的形态没有任何开关管用：两轮共 30 多个厂商运行时开关（XCCL 层 5 个、BKCL 层 10 个、
设备运行时层 5 个，各取 0 和 1，见 `results/bkcl-hang-2026-12-01.json` 的 `probe_summary`）里只有两个
单次通过，各复跑 5 次都没再通过——单次通过只是约 4% 的偶然。

### 内核日志

`dmesg` 里每次卡死都对应一条驱动记录（`results/dmesg-2026-12-01.txt`）：

```
KLRM: Xid (PCI:0000:16:00): 0, pid=…, name=python3, KL_XID_KERNEL_EXCEPTION, ch=0
KLRM: [XPUW] kl3_wait_for_noc_idle() timeout, val= 0000001f mask= 00000020 reg0228= 007ff000
KLRM: [INFO] mark sess error(errno= XPUERR_KEXCEPTION), sess= 1, pid=…, comm= python3 ...
KLRM: [XPUW] cluster[8]: cl_excp_st= 20000000
KLRM: [XPUW] cluster[8]: ..reason[29] task timeout
```

即片上网络（NoC）等待空闲超时，某些 cluster 的任务超时。内核日志缓冲区只覆盖当天 17:14–22:32，这 5 小时
18 分钟里有 83 条，分布在 **8 张卡**上；驱动点名的 kernel 不固定（最多的是运行时等待时发出的
`get_cluster_clock`，另有常量填充、一次 `kl3_all_gather_raw`、注意力与矩阵乘 kernel）。其中至少 9 条
（17:14、18:01、18:25、18:36、18:58、19:37、20:04、20:08、20:28）落在代理没有运行或用的是别的卡的
时间窗里，进程名是 `python` 和 `VLLM::EngineCore`——别的租户的作业在这台节点的其他卡上也撞到了同类异常。
通过的单卡 DDP 训练和带开关通过的单 rank FSDP2 训练没有留下这类记录。

把共享设备上下文关掉（`XPU_FORCE_SHARED_DEVICE_CONTEXT=0`）后，同一个卡死不再表现为无限等待，而是在
15 秒后报 `kl3ChannelCheckErrors failed … status= 702` 和 `cudaErrorLaunchTimeout` 退出——同一个异常换了一种
上报方式，不是解法。

### 已排除的方向

| 假设 | 做法 | 结果 |
|---|---|---|
| 异步 H2D 拷贝在读刚被释放的源内存 | 单进程 600 次 64 MiB 拷贝：立刻释放 / 同步后释放 / 同步拷贝 / mmap 文件做源 | 4/4 完成 |
| 两个 rank 从同一批页缓存页面并发 DMA | 两进程两卡、同一分片、相同偏移，各 400 次（共享 ×2、私有副本 ×1） | 3/3 完成 |
| 某一张卡的个别问题 | 同一训练器换到卡 5、6 | 同样卡死 |
| 跨卡通信是卡死的必要条件 | 单 rank 训练器、单 rank 探针 | 一样卡死 |

### 对 problem26 的影响

- 修复本身和它的验证不受影响：补丁不涉及集合通信；verify 里的单卡端到端命令当天重测通过（卡 6，5 步，
  loss 与记录逐项相同）。
- **两卡完整训练的验收当天仍没有拿到结果**，继续记为 not-run，`hardware_status=unverified`。这不是重试
  次数能解决的：连两 rank 的纯集合通信都过不了第一个 all-gather。
- 需要这台节点的负责人或厂商运行时团队看内核日志。节点修复或更换后，用下面的原命令重跑即可。
- 单 rank 的缓解开关（`XPU_EVENT_KL3_ENABLE=0`）对两卡验收没有帮助，也不改变 fix 的任何结论：fix 声明的
  单卡 DDP 命令本来就不经过这处卡死。
- 2026-12-02 更正上两条：当天同一个开关下两 rank 的探针 4/4 通过，两卡验收也拿到了干净结果（见下一节）。
  12-01 为什么不行没有查清。

## 2026-12-02 复查与两卡验收

**起因**：逐张复查单卡结果时发现卡 0、1、7 上连不建进程组的等价性脚本都卡死，而卡 2、3、4、5、6 上
全部通过。以下全部由 AI 代理自动执行，没有人工复核；原始证据在 `results/`（`card-health-2026-12-02.json`、
`two-card-probe-2026-12-02.json`、`dmesg-2026-12-02.txt`，两卡训练的 JSON 与日志在
[fix 的 results](../../fixes/reranker-last-token-logits/results/)）。机器两次复查之间没有重启（开机 6 天多）。

### 卡的状态

02:02–02:49 每张卡各跑一遍（两张并行）：fix 声明的单卡端到端命令（DDP，不带开关）、等价性脚本（纯计算，
不建进程组）、单 rank FSDP2 训练器与纯集合通信探针（各带/不带开关），前后各读一次该卡的内核异常数。
09:23 再用 `fixes/reranker-last-token-logits/tests/tiny_compute.py`（两张 2048×2048 张量、300 次矩阵乘、
一次同步，约 50 MiB，60 s 上限）逐张复测：

| 卡 | 单卡端到端（声明命令） | 等价性（纯计算） | 单 rank FSDP2 / 探针，不带开关 | 单 rank FSDP2 / 探针，带开关 | `tiny_compute.py`，09:23 | 内核异常（测试窗口内） |
|---|---|---|---|---|---|---|
| 0 | 卡死 | 卡死（240 s 内没有任何输出） | 卡死 / 卡死 | 卡死 / 卡死 | 没到第一次同步 | 5 |
| 1 | 卡死 | 卡死 | 卡死 / 卡死 | 卡死 / 卡死 | 没到第一次同步 | 5 |
| 7 | 卡死 | 卡死 | 卡死 / 卡死 | 卡死 / 通过 | 没出矩阵乘循环 | 4 |
| 2、3、4、5、6 | 通过，loss 与每步显存和 11 月记录一致、各卡一致 | 通过，14 例逐例一致 | 卡死 / 卡死 | 通过 / 通过，5 张卡 loss 一致 | 0.07–0.10 s 跑完（卡 4 在 09:23 没测：别的租户的 vLLM 在用） | 各 1（来自不带开关的那次） |

- 坏卡卡死时该卡 100% 利用率、约 100 W，主机线程停在下一个等设备的地方（`tiny_compute.py` 是
  `torch.cuda.synchronize()`），每次卡死对应一条 `KL_XID_KERNEL_EXCEPTION`；好卡上只有不带开关的
  单 rank 集合通信会卡死。
- 是卡的问题不是时间点的问题：坏卡卡死的同时，并行跑的好卡都通过；卡 1、7 在 23:57 起的第一轮和 02:02 的
  第二轮都坏，卡 2、5 两轮都好。两次之间隔了 6 小时空闲，卡 0、1、7 没有自愈。
- 单卡端到端在卡 2 上于 02:40 完整跑过一次 `flag-fixes verify`（提交 `92afb27`，7/7，数值与 11-28 的记录一致）。
- 跑完后好卡上也出现过没有归属进程的显存（卡 2：7156 → 5662 MiB，约 10 分钟内缓慢下降），同一时段别的租户
  在节点上活跃，容器内无法归因。

### 两 rank 的集合通信（09:28–09:31，`probe_bkcl_collectives.py --iters 50`）

| 开关 | 卡 | 结果 |
|---|---|---|
| `XPU_EVENT_KL3_ENABLE=0` | 5,6 | 通过，两次（4.5 s） |
| `XPU_EVENT_KL3_ENABLE=0` | 3,5 | 通过，两次（3.3 / 3.4 s） |
| 不带 | 5,6 与 3,6 | 都卡死（60 s 上限），各留下一条内核异常 |

12-01 同一个开关下两 rank 是 0/7（`results/bkcl-hang-2026-12-01.json`）。当时的训练器尝试大多在卡 0、1 上，
这两张现在是故障卡；探针当时用的是哪几张卡没有记录，所以"12-01 的失败是否来自故障卡"无法确认。

### 两卡验收（卡 5、6，带开关）

配置同 11-26/27 的平台形态（2 卡 FSDP2、fp32 master、batch 32、`max_grad_norm` 1.0、真实权重、长文档子集），
只多了 `XPU_EVENT_KL3_ENABLE=0`。逐步数值与 11 月记录的并排对照在
[fix 的验证记录](../../fixes/reranker-last-token-logits/reports/validation.md)的"2026-12-02 两卡验收"一节。

| 运行 | 结果 | 用时 |
|---|---|---|
| 基线，3 步 | **step 3 反向 OOM**（两个 rank 同时）：`Tried to allocate 11.57 GiB … 20.77 GiB is free … 71.66 GiB is allocated by PyTorch`；前两步 loss 与显存和 11-26 的记录一致 | 74 s |
| 修复，3 步 | **通过**：3 步 + validation + test，exit 0；前两步 loss 与基线相同、第 3 步与 11-27 的记录相同（日志记录精度）；两个 rank 每步峰值 allocated 76.26 / 84.41 / 84.41 GiB，reserved 峰值最高 95.02 GiB | 85 s |
| 修复，整个训练划分（7 步） | **通过**两次，逐步 loss 与显存相同；第 2–6 步每步峰值 allocated 84.41 GiB，第 7 步（不完整 batch）78.39 GiB | 136–139 s |

带开关的运行期间（09:31–09:40）内核日志没有新记录。当天 09:23 之后的异常逐条对应：三张故障卡的最小计算检查
（卡 0 09:25、卡 1 09:26、卡 7 09:27）、两次不带开关的探针（卡 5、6 09:28 与 09:31，卡 3 09:31）和别的租户的
卡 4（09:26）。

### 对 problem26 的影响

- 同一天、同两张卡、同样带开关：基线在第 3 步 OOM，修复树越过这一步并跑完训练、validation、test——这是
  此前一直缺的那一环。fix 的证据、WORKFLOW 与 not-run 清单已同步；`hardware_status` 是否记为 passed
  由维护者判断（带开关、故障节点、AI 代理执行）。
- 保留条件：reserved 峰值离 96 GiB 只有约 1 GiB；样本是一次基线、三次修复树，只在这一对卡上；不带开关仍然
  卡死，开关只是用户态规避。
- 需要节点负责人处理卡 0、1、7：`tiny_compute.py` 是最小复现，正常 0.1 秒跑完，故障卡 60 秒内出不来，
  内核日志在 3–4 分钟后记一条 `KL_XID_KERNEL_EXCEPTION`。

## 其他平台观察（非本修复范围，供参考）

只设 `XPU_VISIBLE_DEVICES=1,2`、不设 `CUDA_VISIBLE_DEVICES` 时，本机 torch_xmlir 栈的 device 枚举不一致：新进程里
`torch.cuda.device_count()` 返回 8，逐卡 `torch.cuda.get_device_name(i)` 到第 3 张报
`device >= 0 && device < num_gpus INTERNAL ASSERT FAILED … device=2, num_gpus=2`——Python 侧仍按 8 张卡枚举，
运行时侧只给了 XPU 列表里的 2 张。因此这样启动的 trainer 在 import 阶段（flag_gems 注册时）就失败。
显式 `CUDA_VISIBLE_DEVICES=1,2` 或两个变量都不设时没有这个问题。记录见
[fix 的 results](../../fixes/reranker-last-token-logits/results/)（`e2e-1card-fixed-xpuonly-2026-11-27.train.log`）。

## 已知边界（不装完美）

- **样本小**：每个变体 3 次；探针结论是观察，不是根因。
- **共享节点**：卡 3、4 上始终有其他进程的负载，主机时序类探针的绝对值会受影响；卡死是否与之相关没有验证。
- **11-26/27 的干净退出只有 3 次**（#6、#11、#14），都不是"修复后完整训练"；2026-12-02 带开关的修复树
  两卡运行 3 次干净退出（3 步一次、7 步两次），见"2026-12-02 复查与两卡验收"一节。
- **自动执行**：全部由 AI 代理执行，没有人工复核；日志含本机绝对路径，未脱敏。
- 与 #10 记录的差异：那次是 BGE-M3（bf16 master / fp32 master 各试过），这次是 8B reranker + fp32 master；
  两次用的是同一台机器、同一套 torch，卡死签名一致。

## 复现命令

```bash
MANAGER=/path/to/flag-fixes
TARGET=/path/to/FlagScale            # 基线或修复后的仓库根
FIX=$MANAGER/fixes/reranker-last-token-logits
export RERANKER_MODEL=/path/to/Qwen3-Reranker-8B RERANKER_E2E_OUT=/path/to/runs
cd "$FIX"

# 长文档子集（一次）
python3 tests/build_long_parquet.py --tokenizer-model "$RERANKER_MODEL" \
    --source /path/to/triplet-15/train-00000-of-00011.parquet --out /path/to/long/train-long-00000.parquet

# 2 卡平台形态：基线在第 3 步反向 OOM；修复树不带开关会在集合通信上卡死（F-P800-1），
# 带 XPU_EVENT_KL3_ENABLE=0 在两张健康卡上跑完（2026-12-02）。--min-steps 7 跑完该子集的整个训练划分
# 选两张已确认健康且空闲的卡。当天的基线和修复版均使用物理卡 5、6。
RERANKER_CARDS=5,6
CUDA_VISIBLE_DEVICES="$RERANKER_CARDS" XPU_VISIBLE_DEVICES="$RERANKER_CARDS" \
    RERANKER_DATA=/path/to/long PYTHONPATH="$TARGET" XPU_EVENT_KL3_ENABLE=0 python3 tests/e2e_reranker_train.py \
    --nproc 2 --parallel fsdp2 --master-dtype fp32 --batch 32 --min-steps 3 --no-save --timeout 900

# 最小的单卡计算检查（2026-12-02；区分故障卡：正常约 0.1 秒，故障卡 60 秒内出不来）
for c in 0 1 2 3 4 5 6 7; do CUDA_VISIBLE_DEVICES=$c timeout 60 python3 tests/tiny_compute.py; done

# FSDP2 单元测试（2 卡）
PYTHONPATH="$TARGET" python3 tests/test_reranker_fsdp2_step.py --device cuda --nproc 2 --steps 2 --timeout 300

# 分配器探针（一张空闲卡）
python3 tests/probe_p800_allocator.py

# 集合通信的最小复现（2026-12-01 复查；正常约 5 秒，卡死即超时，用 timeout 的退出码判断）
for n in 1 2; do
  timeout 60 python3 -m torch.distributed.run --standalone --nproc_per_node=$n tests/probe_bkcl_collectives.py
done
# 缓解开关：2026-12-01 只对单 rank 有效；2026-12-02 对 2 rank 也 4/4 通过（原因未查清）
XPU_EVENT_KL3_ENABLE=0 timeout 60 python3 -m torch.distributed.run --standalone --nproc_per_node=1 \
    tests/probe_bkcl_collectives.py
# 内核日志里的设备侧异常记录
dmesg -T | grep -E "KL_XID|noc_idle|mark sess error"

# 主机时序探针
for v in plain skew aligned barrier; do
  SKEW=$v PYTHONPATH="$TARGET" timeout 150 python3 -m torch.distributed.run \
      --standalone --nproc_per_node=2 tests/probe_xccl_timing.py
done
```
