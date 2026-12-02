# 验证入口

所有脚本把**目标源码树**（FlagScale 仓库根，含 `flagscale/` 包）放在 `PYTHONPATH` 上：

```bash
export PYTHONPATH=/path/to/FlagScale          # 仓库根，不是 src/
python3 tests/<script>.py --json out.json     # 打印一行 RESULT_JSON 并写 out.json
```

FlagScale 仓库布局是根下 `flagscale/` 包（无顶层 `src/`）；`flag-fixes verify` 预置的
`PYTHONPATH=<target>/src` 不存在但无害，fix.yaml 各命令的 `env.PYTHONPATH={target}`
负责真正生效的路径。`--json` 给相对路径时按当前目录解析。

依赖：torch、transformers、omegaconf（`flagscale.models.retrieval` 的导入链）。两个
launcher（`test_reranker_fsdp2_step.py`、`e2e_reranker_train.py`）通过
`torch.distributed.run` 起子进程；e2e 另需 pyarrow/PIL 和真实资产。缺依赖或缺设备时
脚本打印 `SKIP: ...; exit 2` 并返回 **2**（跳过不算通过）。

两个 launcher 共用 `_torchrun_job.py`：

- **超时清理按作业限定**。启动前 `run_job` 生成一个随机作业 id，放进 torchrun agent 的
  环境（`RERANKER_JOB_ID`）；torchrun 把环境原样传给 worker，worker 再传给自己的子进程。
  超时后先结束 agent 的进程组，再只对"环境里带这个 id"的进程发 SIGKILL 并等它们退出；
  launcher 的 JSON 记录作业 id、被信号的进程和残留（`job_id` / `timeout_cleanup`）。
  torchrun 把每个 worker 放在独立 session 里，所以旧版只能按入口脚本路径 `pkill -f`，
  那会连带杀掉同一 checkout 下并行作业的 worker。
- **可见设备只在有显式 `CUDA_VISIBLE_DEVICES` 时处理**：多 rank 时截到前 nproc 个，并镜像到
  未设置的 `XPU_VISIBLE_DEVICES`。默认可见（两个变量都没设）或只设了 XPU 列表时原样透传。
  launcher 的 JSON 记录处理前后两个变量的值（`visible_devices`）。只设 XPU 列表在本机的
  torch_xmlir 栈上启动 trainer 会失败（Python 侧数到 8 张卡、运行时侧只有 2 张），这是厂商栈
  的行为，与 launcher 无关，记录见 `../reports/validation.md`；在这台机器上选卡用
  `CUDA_VISIBLE_DEVICES`。
- **两层超时是协调好的，截止时间只有一条**。`flag-fixes verify` 的预算到点时会直接终止 launcher，
  被终止的 launcher 没法清理自己启动的东西。所以 verify 把预算放进环境变量
  `FLAG_FIXES_COMMAND_TIMEOUT`；launcher 以"预算 − 已经花掉的时间 − 60 秒清理预留"为截止时间
  （`time_left`），之后的一切都以它为准：
  - 设备探测（`run_probe`）：截止时间已过就不启动探测；启动后最多等到截止时间，到点自己终止并回收。
    launcher 会打印 `[device-probe] pid=… wait=…` 和探测的结局，记录里能看到是否启动过探测、是哪个
    进程。
  - 作业（`run_job`）：内层超时压在截止时间之内；预算连一次启动加清理都装不下时不启动作业，launcher
    以退出码 2 结束并在记录里写 `launched: false`。
  - 两个 launcher 命令在 `fix.yaml` 里的 `timeout_seconds` 是各自 `--timeout` 默认值再加 120 秒，所以
    正常 verify 下内层超时仍等于默认值。launcher 的记录里有实际生效的 `timeout_s` 和它的来源
    `timeout_source`。
- **E2E 的路径以调用者目录为准**。`--model`、`--data`、`--out`（以及它们的环境变量默认值）在入口
  一次性解析成绝对路径，配置里只写绝对路径——worker 是在 `tests/` 下启动的，相对路径在那里会指到
  别处。`--out` 就是本次运行的目录；不给时用 `$RERANKER_E2E_OUT` 或系统临时目录下的
  `reranker-e2e/<时间戳>`。

`_reranker_common.py`、`_torchrun_job.py` 是共享工具；`_fsdp2_worker.py` /
`_e2e_trainer_entry.py` / `_launcher_worker.py` 只被 launcher 启动；`_verify_budget_entry.py`
由自测复制进一个临时 fix、经真实的 `flag-fixes verify` 启动。它们都不单独作为验证入口。

FSDP2 launcher 的 torchrun 作业日志写在 `<json 主干名>.torchrun.log`（不是 `.log`：调用者常把
launcher 的标准输出重定向到 `<主干名>.log`，作业日志不能把它截断）。

设备：昆仑芯 P800 OAM（96 GiB），torch 2.9.0+cu129（torch_xmlir shim），
transformers 4.57.6。设备命令沿用平台启动脚本的 `XMLIR_BMM_DISPATCH_VALUE=0`。

## 自包含设计

除 e2e 外的脚本都不需要 16 GB 权重：显存行为由 shape 决定，与权重取值无关。

- 架构取发布版 `config.json`（`fixtures/qwen3_reranker_8b_config.json`，即
  Qwen/Qwen3-Reranker-8B revision `77d193c7` 的原文件），权重在设备上按种子随机初始化为 bf16；
- 分词用 `_reranker_common.StubTokenizer`（每字符一个 id、右 padding、确定性），只决定 shape 与 mask；
- 数值对照在同一次运行、同一份权重上比较"适配器 forward"与"基线公式"，所以随机权重
  也是有效检验；真实权重下的对照由 e2e 提供。

## 脚本

| 脚本 | 层级 | 设备 | 覆盖 | 修复前预期 | 修复后预期 | 超时 |
| --- | --- | --- | --- | --- | --- | --- |
| `test_reranker_lmhead_dispatch.py` | dispatch | CPU | 2 层随机 Qwen3 + 真实适配器：混合/等长/截断/单条/32 行共 5 组 batch 的分数对基线公式（fp32，≤1e-4）、`lm_head` 被调用一次且输入是 `[rows, hidden]`、梯度到达 lm_head/embedding/norm/块、梯度检查点、kwargs、score-head 分支 | **exit 1**（lm_head 输入 `[rows, seq, hidden]`，6/25 例失败） | exit 0（25/25） | 900 s |
| `test_reranker_fsdp2_step.py` | dispatch | 默认 CPU（gloo、单 rank）；`--device cuda --nproc 2` 上设备 | 真实 `parallel_utils.apply_fsdp2`：lm_head 是独立分片的 FSDP 模块且带 FSDP hook；每步两个 micro-batch（先关梯度同步再同步，对应 `gradient_accumulation_steps=2`）；梯度存在且有限、optimizer 更新 lm_head 分片；分数对基线公式 | **exit 1**（lm_head 输入三维） | exit 0 | 1800 s |
| `test_reranker_scores_equivalence.py` | regression | XPU | 真实架构（36 层、词表 151,669）随机权重，bf16 与 fp32 各一套（每例记录权重 dtype 与是否 autocast）：分数对基线公式；BCE 反向后 9 个预期梯度张量（lm_head/embedding/norm/首尾块的 input norm/o_proj/down_proj）先验结构——两侧各 9 个、逐张量检查参考值/候选值/差值有限——再算相对误差；7 个 `comparator_*` 自检用例（NaN 梯度、两侧同时缺一个预期梯度等必须被拒绝） | exit 0（平凡：基线即参考） | exit 0（14 例） | 3600 s |
| `repro_reranker_logits_alloc.py` | repro | XPU（≥90 GiB 单卡） | batch 32（64 对 × 640）：part 1 记录 `lm_head` 单次输出；part 2 在"61 GiB 常驻 + 34 GiB 不等大碎片"的堆上跑一步真实 `reranker_loss` 前向+反向 | **exit 1**（`Tried to allocate 11.57 GiB`） | exit 0（同一步跑通） | 1800 s |
| `bench_reranker_step.py` | benchmark | XPU | batch 16/32、长度 640 的前向/反向耗时（墙钟与 event 中位数）与峰值显存 | exit 0（记录） | exit 0（记录，对照两份 JSON） | 3600 s |
| `e2e_reranker_train.py` | e2e | XPU | 原始 trainer `flagscale.train.train_retrieval` + 真实 checkpoint + T2Ranking `triplet-15`：逐 optimizer step 的 allocated/reserved、loss；资产来自 `--model`/`$RERANKER_MODEL`、`--data`/`$RERANKER_DATA` | 视配置（2 卡 batch 32 在本机被 F-P800-1 阻断） | 视配置 | 3600 s |
| `test_reranker_launchers.py` | regression | CPU | 两个 launcher 所依赖部分的自测，六部分（`--parts` 可选），与 FlagScale 树无关：①可见设备 7 种输入；②E2E 入口的相对路径（命令行与环境变量默认值各一例）；③两个共用同一 worker 脚本路径的 torchrun 作业——超时那组自己的 rank 与子进程在 launcher 返回时全部退出，另一组未被信号、每个 rank 在超时前后都活着并正常退出；④从真实的 `flag_fixes.cli.main` 入口给临时 fix 触发短超时（默认 75 s）——替身 launcher 自己的超时先于预算到期、清理后返回失败，verify 返回时本作业残留进程为 0，并行的对照作业正常退出；⑤真实 launcher 的副本在桩 torch（设备查询永不返回）下经真实 verify 运行——预算 30 s 时不启动探测即退出，预算 70 s 时探测启动后卡住、launcher 在截止时间终止并回收它，verify 返回时探测 PID 已退出；⑥本脚本自己的副本在 100 s 预算下运行、对照作业也卡住——在预算内报告失败、它的作业进程全部退出、独立启动的其他作业正常结束。全脚本只有一条截止时间：装不下的阶段不启动并记为跳过（退出码 2），所有作业最后按作业 id 清扫 | —（`--cleanup legacy`、`--budget ignored` 重放修订前的行为，预期 exit 1；`--control hang` 让对照作业卡住，供⑥嵌套使用） | exit 0（48 项，约 3 分 30 秒） | 1200 s |

判定口径：

- repro 的"碎片堆"是**构造**的：权重 15.25 GiB 加每参数 3 个 bf16 替身（梯度 + AdamW
  两阶矩）凑到 61.0 GiB 常驻——与真实 trainer step 1 之后实测的 61.03 GiB 相同——再把余下
  空闲显存按 5/2.5/3.75/2/4.5/3/6/2.25 GiB 铺满后释放。它不是 trainer 自然形成的碎片
  历史，只用来在同一张卡上稳定复现"大请求 + 碎片"这一组合。
- 随机初始化的模型 loss 数值本身没有意义；两棵树的 loss **在日志记录精度下一致**才是检验点。
  trainer 与 FSDP2 worker 的 loss 都只保留 6 位小数，验证脚本拿不到更高精度的值，所以凡是
  引用 loss 的地方一律说"日志记录精度下一致"；"逐位相同"只用于脚本直接比较张量的分数与
  梯度对照（`test_reranker_scores_equivalence.py` 的 bf16 各例）。
- 梯度比较先验结构再算误差：两侧都必须恰有预期的 9 个梯度张量，逐张量检查参考值、候选值
  和差值有限，然后才计算相对误差；`comparator_*` 用例确认 NaN 梯度、差值非有限、两侧同时
  缺一个预期梯度等情况会被拒绝。
- 直接调用 kernel 通过不等于端到端通过；e2e 之前先看 dispatch 与 repro。
- 本修复在模型适配层，没有算子注册，所以这里的 dispatch 不是指 Torch 的算子分派键，而是两件事：lm_head 实际收到的张量形状（前两个 dispatch 脚本），以及 FSDP2 挂在 lm_head 上的钩子是否照常触发（`test_reranker_fsdp2_step.py`）。

## 诊断脚本（不作为验证命令）

`probe_p800_allocator.py`：记录本机分配器的两条平台性质——`expandable_segments` 不被支持、
不等大空洞交还设备后 11.57 GiB 请求在数十 GiB 空闲时失败而 1.25 GiB 请求成功。它只记录
行为、不判定修复，需要一张空闲的 ≥ 90 GiB 卡，结果在 `../results/allocator-probe-*.json`。

`probe_xccl_timing.py`：对平台阻断 F-P800-1 的探索（非本修复范围）。2 层小模型走真实
`apply_fsdp2` 跑 4 步，比较 plain / 单边延迟 / 两 rank 同睡 / barrier 四种主机时序；卡死表现为
到不了 `CLEAN_EXIT`，需要从外部终止。结果在 `../results/f-p800-1-timing-probe-2026-11-27.json`。

`probe_bkcl_collectives.py`：只做 all-gather 与 reduce-scatter 的最小复现（2026-12-01 复查 F-P800-1 时写的）。没有模型、FSDP 和 FlagScale，正常约 5 秒跑完 50 轮；卡死即超时。单 rank 加 `XPU_EVENT_KL3_ENABLE=0` 能跑完；两 rank 带开关 12-01 是 0/7、12-02 是 4/4（不带 0/2），差异原因没有查清。结果在 `../../../validation/kunlunxin-p800-reranker-fsdp2/results/`。

`tiny_compute.py`：最小的单卡计算检查（2026-12-02 复查卡的状态时写的）：两张 2048×2048 张量、300 次矩阵乘、
一次同步，约 50 MiB，正常 0.1 秒跑完。用来区分故障卡——故障卡没到第一次同步或出不了循环，由 `timeout`
结束，内核日志随后记 `KL_XID_KERNEL_EXCEPTION`。校验和按设计是 0，只查活不活、不查数值。结果在
`../../../validation/kunlunxin-p800-reranker-fsdp2/results/card-health-2026-12-02.json`。

`build_long_parquet.py`：从 T2Ranking shard 0 里选出正、负样本 prompt 都超过 640 token 预算的行
（454 行），使每一对都被截断到 `max_length`——平台报错时的 padded 形状。2 卡自然复现
（`e2e_reranker_train.py --data <该 parquet>`）用它；输出是确定性的。
