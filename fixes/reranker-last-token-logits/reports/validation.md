# 验证记录：reranker-last-token-logits

设备数据于 2026-11-26/27 在本机采集，2026-12-02 复查与验收；命令、退出码与原始 JSON/日志均在 `../results/`。
平台形态（2 卡 FSDP2）的**基线失败已自然复现**；11-26/27 修复树在同一配置下被设备侧的 kernel
卡死（F-P800-1）反复打断，没有一次干净退出；**2026-12-02 带 `XPU_EVENT_KL3_ENABLE=0` 在两张健康卡上
完整跑通**（同日同卡的基线仍在第 3 步 OOM），详见"2 卡 FSDP2"一节。
`hardware_status` 自 2026-12-02 记为 `passed`：维护者按归档数据审核（PR #14 评论 7332590264、7333071556）并确认 owner；两卡记录带运行时开关、由 AI 代理执行，这些边界照旧写明。同日完成一键安装、验证与回滚（见该节）。

审阅修订（PR #11 评论 7210838015，2026-11-27）：两个 launcher、等价性脚本有改动并新增 launcher 自测，受影响的
脚本都已重跑；改动、理由与证据见文末"审阅修订"一节。

第二轮复审（PR #11 评论 7230246671，2026-11-28）：修了两处验证入口的问题——verify 与 launcher 的两层超时、
E2E 入口的相对路径——受影响的脚本、管理工具的 `verify` 及其测试都已重跑，见文末"审阅修订，第二轮"。

第三轮复审（PR #11 评论 7240112206，2026-11-28）：把外层截止时间传到底——两个 launcher 的设备探测，以及 launcher
自测里的对照作业和线程等待；受影响的都已重跑，见文末"审阅修订，第三轮"。

## 环境与源码

| 项 | 值 |
|---|---|
| 执行日期 | 首轮 2026-11-26 20:22 – 2026-11-27 08:44；第一轮审阅修订后的重跑 2026-11-27 13:50 起；第二轮 2026-11-28 07:40 起；第三轮 2026-11-28 21:40 起；2026-12-02 02:02 起（8 张卡逐张的单卡复查）、09:23 起（两卡验收）、10:55–11:03（一键安装、验证与回滚，卡 5）（本机时间） |
| 执行者 | AI 代理自动执行，没有人工复核；全部命令与原始输出都在 `../results/` |
| 机器 | KunlunXin P800 OAM ×8 节点（每卡 96 GiB），首轮用可见的 2 张卡，2026-12-02 的两卡验收用卡 5、6、一键安装后的 verify 用卡 5；同节点别的卡上有其他租户的负载（非本验证）；2026-12-02 复查时卡 0、1、7 处于故障状态（见平台记录） |
| 驱动 / 运行时 | XPU-SMI 5.0.21.47 / XPU-RT 5.13.0；分配器后端 `xpu native` |
| torch | 2.9.0+cu129（torch_xmlir shim：XMLIR dev+2026060515、XCCL 3.1.0.2；`torch.cuda.get_device_name` = "GPU"） |
| transformers | 4.57.6 |
| FlagGems / Triton | 未启用（`use_flaggems=false`），与本次验证无关 |
| FlagScale 基线 | `wxj630/FlagScale` `feat/retrieval-flagos` @ `89f342e690053e07dda845f1365089ec00464e09`（tarball 快照；目标文件 blob `e5abccd6` 与 GitHub API 一致，到分支头 `555a7d6a` 未变） |
| 目标树 | 基线 = 该 commit 的干净快照；修复 = 基线 + `patches/reranker-last-token-logits.patch`（`check`/`plan` 校验 after hash） |
| 模型（e2e） | `Qwen/Qwen3-Reranker-8B` revision `77d193c791ed757ca307ee72715aa132723da912`；5 个 safetensors 分片 sha256 与 hub LFS oid 逐一相同（`model-0000{1..5}`：`22cdfea4…`、`d2163b74…`、`a5038caa…`、`247f8553…`、`8ba41b93…`） |
| 数据（e2e） | `sentence-transformers/t2ranking` `triplet-15/train-00000-of-00011.parquet`（30,920 行，sha256 `4d92878e…`）；长文档子集由 `tests/build_long_parquet.py` 从中确定性选出 454 行（sha256 `0d3a0d41…`） |
| 环境变量 | 设备命令 `XMLIR_BMM_DISPATCH_VALUE=0`（平台 P800 启动脚本同值）；e2e 另设 `WANDB_DISABLED=true`、`HF_HUB_OFFLINE=1` |

hash（fix.yaml 记录同值）：

```
before  501470249c00c934268bd3a02bb29cad0884dd4a9336635c1d2f85a70781f7fc  flagscale/models/retrieval/qwen3_reranker.py
after   dd34c0dd0459f0469280968496ed7a42d86e46fb3feac6ada822d221ccbfcd89  flagscale/models/retrieval/qwen3_reranker.py
patch   ee7ded27c09fd2ae7b15f499ce1f14a79891ecf20b428f30fa812848197537d4  patches/reranker-last-token-logits.patch
```

依赖：torch、transformers、omegaconf（`flagscale.models.retrieval` 的导入链）；e2e 另需 pyarrow、PIL。
omegaconf 不在共享环境里，本机以 `pip install --target` 装到独立目录，并用一个解释器包装
把它喂给 `verify`；未修改共享 conda 环境。

## 命令与结果

以下命令均在 `fixes/reranker-last-token-logits/` 下执行；`<树>` 是基线或修复后的 FlagScale
仓库根（放在 `PYTHONPATH` 上），设备命令带 `XMLIR_BMM_DISPATCH_VALUE=0`。证据列的文件都在
`../results/`，基线与修复各一份。

| 项目 | 精确命令 | 判定标准 | 修复前 | 修复后 | 证据 |
| --- | --- | --- | --- | --- | --- |
| 最小复现（单卡碎片堆） | `PYTHONPATH=<树> python3 tests/repro_reranker_logits_alloc.py` | 修复前一步内 OOM；修复后同一步跑通且 lm_head 只输出 `[rows, vocab]` | exit **1**：`Tried to allocate 11.57 GiB … 20.63 GiB is free … 73.51 GiB is allocated by PyTorch` | exit **0**，峰值 +25.36 GiB | `repro-{base,fixed}-2026-11-26.{json,log}` |
| 最小复现（平台形态，2 卡） | `RERANKER_DATA=<长文档 parquet> PYTHONPATH=<树> python3 tests/e2e_reranker_train.py --nproc 2 --parallel fsdp2 --master-dtype fp32 --batch 32 --min-steps 3 --no-save` | 基线出现平台记录的报错；修复后走完 3 步 | exit 1，**step 3 反向 OOM**，与平台记录逐项吻合 | 4 次尝试：第 4 次越过基线 OOM 的第 3 步（step 1–3 走完，`training_steps_complete=true`），停在 validation，`passed=false` | `e2e-fsdp2-2card-{base,fixed}-b32-longdoc-*` |
| dispatch（CPU） | `PYTHONPATH=<树> python3 tests/test_reranker_lmhead_dispatch.py` | lm_head 只收到 `[rows, hidden]`，分数对基线公式 ≤ 1e-4，梯度到达各层 | exit **1**（6/25 例失败：lm_head 收到 `[rows, seq, hidden]`） | exit **0**（25/25） | `dispatch-{base,fixed}-2026-11-26.{json,log}` |
| dispatch（真实 FSDP2，CPU/gloo） | `PYTHONPATH=<树> python3 tests/test_reranker_fsdp2_step.py --device cpu --nproc 1 --steps 2` | lm_head 是分片的 FSDP 模块且钩子照常；每步两个 micro-batch；梯度与 optimizer 更新正常 | exit **1**（lm_head 输出 `[16, 258, 151669]`） | exit **0**（`[16, 151669]`） | `fsdp2-cpu-{base,fixed}-2026-11-26.{json,log}` |
| dispatch（真实 FSDP2，P800 ×2） | `PYTHONPATH=<树> python3 tests/test_reranker_fsdp2_step.py --device cuda --nproc 2 --steps 2` | 同上，bf16 autocast | exit **1**（328.6 s 跑完，仅 lm_head 投影判据失败） | exit **0**（26.3 s，两 rank 全过）；此前两次被 XCCL watchdog 阻断 | `fsdp2-cuda-2card-*` |
| 回归 / 边界 | `PYTHONPATH=<树> python3 tests/test_reranker_scores_equivalence.py` | 两侧各 9 个预期梯度、逐张量有限；分数在参考最大 logit 的 2 个 bf16 ulp 内，梯度相对差 ≤ 3%（bf16 权重）；fp32 权重下 1e-4 / 1e-3；7 个比较器自检用例全部按预期 | exit 0（基线即参考，平凡通过） | exit **0**（14/14：bf16 权重 5 例 max\|diff\| = 0.0；fp32 权重 2 例分数 2.4e-7、梯度相对差 2.0e-4；比较器 7 例） | `equivalence-{base,fixed}-2026-11-27.{json,log}`（审阅修订后重跑；11-26 的 5 例旧版记录保留） |
| 性能 / 精度 | `PYTHONPATH=<树> python3 tests/bench_reranker_step.py --iters 5` | 记录前后耗时与峰值显存（见 `../benchmarks/README.md`） | exit 0 | exit 0 | `bench-{base,fixed}-2026-11-26.{json,log}` |
| e2e（真实 trainer） | `RERANKER_MODEL=<checkpoint> RERANKER_DATA=<triplet-15> PYTHONPATH=<树> python3 tests/e2e_reranker_train.py --nproc 1 --parallel ddp --master-dtype bf16 --batch 16 --min-steps 5 --max-grad-norm 0 --no-save` | 两棵树都跑完 5 步；loss 一致 | exit 0 | exit 0；5 步 loss、validation、test loss 在日志记录精度（6 位小数）下一致 | `e2e-1card-{base,fixed}-2026-11-27.{json,log,train.log}` |
| launcher 自测（CPU） | `python3 tests/test_reranker_launchers.py` | 六部分：①可见设备 7 种输入；②E2E 入口从另一个目录拿到相对的 `--model` / `--data` / `--out`（命令行与环境变量默认值各一例）后，配置里全是绝对路径、在 worker 目录下可读，缺输入仍是前置条件；③两个共用同一 worker 脚本路径的 torchrun 作业（各 2 rank）：超时那组自己的 rank 与子进程在 launcher 返回时全部退出，另一组未被信号、每个 rank 在超时前后都活着并正常退出；④从真实的 `flag_fixes.cli.main` 入口给一个临时 fix 触发短超时（`--verify-budget`，默认 75 s）：命令报失败且是 launcher 自己超时后返回的，verify 返回时本作业残留进程为 0，并行的对照作业正常退出；⑤真实 launcher 的副本在桩 torch（`cuda.is_available()` 永不返回）下经真实 verify 运行：预算 30 s 时不启动探测即退出，预算 70 s 时探测启动后卡住、launcher 在截止时间终止并回收它，verify 返回时探测 PID 已退出；⑥本脚本自己的副本在 100 s 预算下运行、对照作业也卡住：在预算内报告失败，它的作业进程全部退出，独立启动的其他作业正常结束 | 修订前的三种行为：`--cleanup legacy`（另一组 60.2 s 被杀、返回码 -9，超时那组留下 2 个子进程）；`--budget ignored`（外层 25 s 终止 launcher，verify 返回时还有 5 个带作业 id 的进程）；修订前 launcher 的设备探测固定等 600 s，外层先到就把它留下（`06c684e` 的实测，见第三轮一节） | exit **0**（48/48）：④里 launcher 自己的超时 14.99 s、verify 15.4 s 返回；⑤里 30 s 的两次都在 0.1 s 返回且没有探测行，70 s 的两次探测在 10.0 s 被终止、verify 10.1 s 返回；⑥里 verify 40.6 s 返回、命令退出码 1、独立作业 52 s 正常结束 | `launcher-selftest-{scoped,legacy,budget-ignored}-r3-2026-11-28.{json,log}`（`--cleanup legacy` 3/45、`--budget ignored` 3/48 项失败，都是 exit 1，预期）；`launcher-selftest-budget220-2026-11-28.{json,log}` |
| E2E 的相对路径（真实 trainer，修复树） | 在仓库根目录：`python3 fixes/reranker-last-token-logits/tests/e2e_reranker_train.py --model <相对的 checkpoint 目录> --data <相对的 parquet 目录> --out <相对的输出目录> --nproc 1 --parallel ddp --master-dtype bf16 --batch 16 --min-steps 5 --max-grad-norm 0 --no-save` | worker 在 `tests/` 下启动后仍能读到配置、模型和数据；产物写回指定的输出目录 | `68b79639` 的 launcher：exit **1**、0 步，worker 报 `FileNotFoundError: [Errno 2] No such file or directory: '…/flags/scratch/…/config.yaml'`（配置里写的是相对路径） | exit **0**，5 步，40.6 s；配置里的 `output_dir`、`model_path` 与三个数据路径都是绝对路径，`config.yaml` / `train.log` / `memory.json.rank0` / `metrics.json` 都在指定目录 | `e2e-relpaths-{before-68b79639,after}-2026-11-28.*` |
| verify 的超时预算（真实 launcher，不经过 verify，直接给预算） | `FLAG_FIXES_COMMAND_TIMEOUT=100 python3 tests/e2e_reranker_train.py --nproc 1 --parallel ddp --master-dtype bf16 --batch 16 --min-steps 5 --max-grad-norm 0 --no-save`；另三种：e2e 预算 30 s；`FLAG_FIXES_COMMAND_TIMEOUT=75 python3 tests/test_reranker_fsdp2_step.py --device cpu --nproc 1 --steps 2`；FSDP2 预算 5 s | 预算够启动但不够跑完时，launcher 先于预算自行超时、结束自己启动的作业并报失败；预算连一次启动加清理都装不下时，在设备探测之前就退出，不创建探测进程 | —（修订前没有预算可读：verify 的外层超时到点直接终止 launcher，固定等 600 s 的探测进程被留下） | e2e 预算 100 s：探测在截止时间内启动并返回，内层超时 36.75 s，launcher 37.1 s 返回（结束 1 个真实 trainer worker），返回后带作业 id 的进程 0 个，exit 1；预算 30 s：在探测之前退出（`SKIP: … deadline has already passed … the device was not probed; exit 2`，这条路径不写 JSON）。FSDP2 预算 75 s：13.5 s 截断、exit 2；预算 5 s：不启动、exit 2 | `e2e-1card-fixed-verifybudget100-2026-11-28.{json,log}`、`e2e-1card-fixed-verifybudget30-2026-11-28.log`、`fsdp2-cpu-budget{75,5}-2026-11-28.{json,log,torchrun.log}` |
| launcher 启动路径（真实 trainer，修复树） | `env -u CUDA_VISIBLE_DEVICES -u XPU_VISIBLE_DEVICES RERANKER_MODEL=<checkpoint> RERANKER_DATA=<triplet-15> PYTHONPATH=<树> python3 tests/e2e_reranker_train.py --nproc 1 --parallel ddp --master-dtype bf16 --batch 16 --min-steps 5 --max-grad-norm 0 --no-save`；另两种环境：`CUDA_VISIBLE_DEVICES=1,2`；仅 `XPU_VISIBLE_DEVICES=1,2` | launcher 不因可见设备变量崩溃，trainer 被启动 | `c6f73493` 的 launcher：默认可见与仅 XPU 列表都是 `KeyError: 'CUDA_VISIBLE_DEVICES'`，exit 1，trainer 未启动 | 默认可见：exit 0（5 步）；显式选卡：exit 0（5 步）；仅 XPU 列表：launcher 透传并启动，trainer 在厂商栈 import 阶段失败（exit 1，0 步） | `launcher-visible-devices-before-c6f73493-2026-11-27.log`、`e2e-1card-fixed-{defaultvis,explicitvis,xpuonly}-2026-11-27.{json,log}` |
| 安装 / 回滚 | `python3 -m flag_fixes --root <本仓库> check / plan / apply / status reranker-last-token-logits --target <树>` | 基线 hash 命中、patch 可干净应用、结果与快照一致；未获部署资格时 `apply` 拒绝 | — | `check`/`plan` exit 0；`apply` exit 2（`deployable=false`）；`status` clean | 本页"工具链校验"一节 |

判定：只有退出码 0 算通过；缺设备或缺 checkpoint/数据时脚本退出码 2（跳过，不算通过）。

仅 XPU 列表那次 trainer 的失败（`e2e-1card-fixed-xpuonly-2026-11-27.train.log`）：`import torch` 之后的第一次
CUDA 调用（FlagScale 注册平台时导入 flag_gems → `torch.cuda.get_device_name()`）报
`device >= 0 && device < num_gpus INTERNAL ASSERT FAILED … device=2, num_gpus=2`。同一环境下的独立探针：
`torch.cuda.device_count()` 返回 8，逐卡 `get_device_name` 到第 3 张失败——Python 侧仍按 8 张卡枚举，运行时侧
只给了 XPU 列表里的 2 张。这是本机 torch_xmlir 栈对"只设 `XPU_VISIBLE_DEVICES`"的处理，不在本修复范围；
launcher 的责任（不崩溃、不替用户发明 CUDA 列表、如实透传）已经满足，但这一种情况**不算跑通**。

两层超时怎么配合：`flag-fixes verify` 到点时是直接终止命令进程的，被终止的 launcher 没法清理自己启动的
作业。所以 verify 把本次命令的预算（`timeout_seconds` 或 `--timeout`）放进环境变量
`FLAG_FIXES_COMMAND_TIMEOUT`；`run_job` 把 launcher 的内层超时压在"预算 − launcher 已经花掉的启动时间 −
60 s 清理预留"之内，余量不为正就不启动作业。`fix.yaml` 里两个 launcher 命令的 `timeout_seconds` 是各自
`--timeout` 默认值加 120 s，所以正常 verify 下内层超时仍等于默认值；launcher 的记录里有实际生效的
`timeout_s` 与来源 `timeout_source`。

截止时间只有一条，launcher 里的一切都以它为准（第三轮）：设备探测在截止时间已过时不启动，启动后最多等到截止时间，
到点由 launcher 自己终止并回收（`run_probe`，launcher 打印 `[device-probe] pid=…` 及结局）。launcher 自测同样保留
预算：每个阶段开工前按实际剩余时间判断装不装得下，装不下就不启动并记为跳过（脚本以退出码 2 结束）；每个作业、
每个线程等待都不越过截止时间；所有作业最后按作业 id 清扫。外层预算 220 s 时它只跑第一阶段（约 93 s）后跳过退出，
还剩 66 s（清理预留未动），无残留进程。

### 证据的采集时间与脚本版本

- 11-26 的单卡证据（dispatch、fsdp2-cpu、repro、equivalence、bench）与 11-27 的 allocator 探针采集时
  修复目录尚未提交；脚本与提交版本逻辑相同，之后只删了两个未使用的辅助函数、改了复现脚本的一处
  说明文字。
- 三份 2 卡随机权重 trainer 结果（`e2e-fsdp2-2card-*-randominit-*`）和三份 2 卡 FSDP2 测试结果
  （`fsdp2-cuda-2card-base-*`、`…-fixed-attempt{1,2}-blocked-*`）用的是入库前的脚本副本，其
  `command` 字段指向 `/tmp/opencode/fixwork/`。与提交版本的差别是：trainer launcher 后来修正了
  输出目录为空的问题并补了 loss 记录；FSDP2 测试后来把"lm_head 梯度非零"的判据改为只对拥有
  "yes"/"no" 两行的分片成立。这两处都不影响这些文件记录的事实（报错文本、显存数字、卡死签名、
  lm_head 收到的形状）。
- `verify-2026-11-27.json` 是干净提交 `c2aef972` 上的重跑（`source_dirty=false`，6/6 rc=0），对应审阅修订前的脚本。
- 审阅修订（PR #11 评论 7210838015）改了两个 launcher（超时清理按作业限定、可见设备映射）、等价性脚本（按实际
  dtype 命名、补 fp32 权重对照、梯度比较器）并新增 launcher 自测。受影响的都在修订后重跑：
  `equivalence-{base,fixed}-2026-11-27.*`、`launcher-selftest-*`、`fsdp2-cuda-2card-fixed-rerun-*`、
  `e2e-1card-fixed-{defaultvis,explicitvis,xpuonly}-*`。`repro`、`bench`、CPU dispatch 与 FSDP2 worker 的判据没有
  改动，11-26 的记录仍对应现版脚本。
- `verify-2026-11-27-r2.json` 是修订提交 `217d46f` 上的重跑（7 个命令，`source_dirty=false`），取代上一条。
  重跑时 fix 目录没有未提交改动：verify 的输出要先写到仓库之外、跑完再拷进来，否则输出文件本身会被
  `git status` 计入 dirty（第一次就把输出重定向进了 `results/`，那份 7/7 的记录带着 `source_dirty=true`，已丢弃）。
- 第二轮修订（PR #11 评论 7230246671，2026-11-28）改了 `run_job`（读 verify 的预算）、两个 launcher、E2E 入口的
  路径处理、launcher 自测（新增两部分），以及管理工具的 `verify`（多传一个环境变量，附一条测试）。受影响的
  都重跑：`launcher-selftest-*-2026-11-28.*`（27 项，取代 11-27 的 17 项记录）、`e2e-relpaths-*`、
  `e2e-1card-fixed-verifybudget*`，以及修订提交上的 `flag-fixes verify`（`verify-2026-11-28.json`）。
- `e2e-relpaths-before-68b79639-*` 是把 `68b79639` 检出到一个临时 worktree、从它的根目录用相对路径调用得到的
  原始输出（launcher 输出、worker 日志、写出的配置各一份）。
- 第三轮修订（PR #11 评论 7240112206，2026-11-28）改了 `run_probe` 与截止时间的计算（`_torchrun_job.py`）、两个
  launcher 的设备探测、FSDP2 launcher 的作业日志文件名、launcher 自测（六部分）。受影响的都用最终版重跑：
  `launcher-selftest-*-r3-2026-11-28.*`（48 项，取代第二轮的 27 项记录）、`launcher-selftest-budget220-*`、
  `e2e-1card-fixed-verifybudget*`、`fsdp2-cpu-budget*`、`e2e-relpaths-after-*`，以及修订提交上的 `flag-fixes verify`
  （`verify-2026-11-28-r2.json`）。第二轮的记录文件保留原样。
- 工具与脚本的原始输出含本机绝对路径，未做脱敏或改写。

## 关键数据

### 复现（`repro-*-2026-11-26.json`）

| 项 | 基线 | 修复 |
|---|---|---|
| part 1：`lm_head` 单次输出 | `(64, 640, 151669)` = 11.5714 GiB | `(64, 151669)` = 0.0181 GiB |
| part 1：前向峰值（超出权重） | +25.54 GiB | +14.69 GiB |
| part 2：常驻（权重 + 每参数 3 个 bf16 替身） | 61.01 GiB | 61.01 GiB |
| part 2：碎片堆 | 9 块共 34.0 GiB，最大 6.0 GiB；设备空闲 0.13 GiB | 同 |
| part 2：一步前向 + 反向 | **OutOfMemoryError**：`Tried to allocate 11.57 GiB … of which 20.63 GiB is free. Of the allocated memory 73.51 GiB is allocated by PyTorch, and 1.57 GiB is reserved by PyTorch but unallocated` | 完成，loss 0.968551，峰值 +25.36 GiB（allocated），reserved 峰值 95.58 GiB |

### 真实 trainer，单卡 bf16，真实权重，batch 16，5 步（`e2e-1card-*-2026-11-27.json`）

| step | 基线 allocated / reserved（GiB） | 修复 allocated / reserved（GiB） | window_loss（两棵树在日志记录精度下一致） |
|---|---|---|---|
| 1 | 61.019 / 77.285 | 61.024 / 77.322 | 0.627536 |
| 2 | 61.012 / 84.217 | 61.012 / 77.326 | 0.466457 |
| 3 | 61.012 / 89.334 | 61.013 / 79.641 | 0.370828 |
| 4 | 61.014 / 92.762 | 61.015 / 79.641 | 0.639762 |
| 5 | 61.021 / 87.084 | 61.019 / 79.641 | 0.592430 |

train_loss 0.539403、validation_loss 0.461096、test_loss 0.329392 两棵树在日志记录精度下一致：trainer 的 loss 行
只打印 6 位小数，JSON 里保存的就是这些日志行，没有更高精度的值可比。
每步 allocated 峰值 76.27 GiB 两棵树在记录精度（0.001 GiB）下相同——它来自厂商 AdamW 的 15.25 GiB 临时张量
（61.02 + 15.25），高于 batch 16 的反向峰值，所以差异体现在 reserved 上。

## 2 卡 FSDP2（平台形态）

配置：`--nproc 2 --parallel fsdp2 --master-dtype fp32`，梯度检查点、`max_length` 640、
`num_negatives` 1，与 `run-p800-fsdp2-2card.sh` + `qwen3_reranker.yaml` 一致；
`RERANKER_E2E_NO_SAVE=1` 跳过 32 GB 的 checkpoint 写出。

### 自然复现（长文档子集、真实权重、batch 32）

子集里每对的正、负样本 prompt 都 ≥ 592 token，全部被截断到 640——即平台报错时的 padded 形状。

逐 step 对照。两边的数字各自实测，两个 rank 相同：基线来自 `memory.json.rank*` 与 trainer 日志；修复树的几次
尝试被 XCCL 终止、没有 per-rank 记录，数字来自 trainer 日志的 `[e2e-mem]` 行。

| step | 基线：step 后 allocated / reserved，step 峰值 allocated / reserved（GiB） | 修复：同（GiB） | loss（running / window，trainer 保留 6 位小数） |
|---|---|---|---|
| 1 | 61.01 / 92.06，76.26 / 92.06 | 61.01 / 92.20，76.26 / 92.20 | 基线 0.392380 / 0.392380；修复 0.392380 / 0.392380 |
| 2 | 61.01 / 92.27，87.02 / 95.13 | 61.01 / 90.34，84.41 / 95.02 | 基线 0.377111 / 0.361841；修复 0.377111 / 0.361841 |
| 3 | **反向 OOM**：请求 11.57 GiB 时设备空闲 20.77、PyTorch 已分配 71.66、reserved 未用 2.98；没有 step 3 的 loss，也没有 step 后的显存 | 61.01 / 90.34，84.41 / 94.32；loss 0.454597 / 0.609568 | 只有修复树有记录：**修复版越过了基线的 OOM 点**；基线没有可比的 step 3 |

- 可比的 loss 只有前两步，它们在日志记录精度下一致；第 3 步只有修复树的数字，不能写成"与基线相同"。
- 基线的失败点：`Tried to allocate 11.57 GiB … of which 20.77 GiB is free. Of the allocated memory 71.66 GiB is
  allocated by PyTorch, and 2.98 GiB is reserved by PyTorch but unallocated`；traceback 落在
  `train_epoch → loss.backward() → hydrax LinearFunction.backward → linear_bwd_dgrad → fc_fusion → TensorViewState.value`，
  即 lm_head 反向对整序列 logits 梯度的物化。
- 平台记录（11.57 GiB / 20.90 GiB free / 71.68 GiB allocated）与本机基线（11.57 / 20.77 / 71.66）逐项吻合。

修复树的 4 次尝试（同一数据、同一配置）：

| 尝试 | 走到 | 终止方式 | 文件 |
|---|---|---|---|
| 第 1 次 | step 1（61.01 / 92.20 GiB） | 停在第 2 步，XCCL watchdog | `e2e-fsdp2-2card-fixed-b32-longdoc-attempt1-blocked-2026-11-26.*` |
| 第 2 次 | step 1–2（step 2 峰值 allocated 84.41 / reserved 95.02） | 停在第 3 步——基线 OOM 的那一步——XCCL watchdog | `e2e-fsdp2-2card-fixed-b32-longdoc-attempt2-blocked-2026-11-27.*` |
| 第 3 次 | 0 步：模型加载与 FSDP2 分片完成后停在第 1 步的前向，900 s 内 watchdog 也未触发 | launcher 超时终止 | `e2e-fsdp2-2card-fixed-b32-longdoc-attempt3-blocked-2026-11-27.*` |
| 第 4 次 | **step 1–3 完成**（step 3：61.01 / 90.34，峰值 84.41 / 94.32）——越过基线 OOM 点；随后停在 validation 的首个集合通信 | 420 s 后 launcher 超时终止（`training_steps_complete=true`，`passed=false`） | `e2e-fsdp2-2card-fixed-b32-longdoc-plain4-2026-11-27.*` |

### 常规数据

| 权重 | 树 | batch | 完成 | 终止位置 | 文件 |
|---|---|---|---|---|---|
| 随机 | 基线 | 32 | step 1（61.02 / 92.24 GiB） | 第 2 步，`Watchdog caught collective operation timeout: WorkXCCL(SeqNum=190, OpType=_ALLGATHER_BASE, NumelIn=2048, NumelOut=4096)` | `e2e-fsdp2-2card-base-randominit-2026-11-26.*` |
| 随机 | 修复 | 32 | step 1–2（step 2 峰值 allocated 80.28 = 61.02 + 19.26，reserved 95.19） | 第 3 步，同样 watchdog，`SeqNum=379` | `e2e-fsdp2-2card-fixed-randominit-2026-11-26.*` |
| 随机 | 修复 | 16 | 0 | 第 1 步内 `kl3ChannelCheckErrors failed … A kernel exception has occurred`（status 702），20 分钟后 `xpu_free error code=-714` | `e2e-fsdp2-2card-fixed-b16-randominit-2026-11-26.*` |
| 真实 | 修复 | 32 | step 1–3 + validation（train_loss 0.450768，validation_loss 0.512823；step 3 峰值 allocated 83.20） | 训练循环结束后的收尾集合通信，watchdog `SeqNum=609` | `e2e-fsdp2-2card-fixed-2026-11-26.*` |
| 真实 | 基线 | 32 | step 1–2（loss 在日志记录精度下与修复树一致） | 第 3 步，watchdog | `e2e-fsdp2-2card-base-2026-11-26.*` |

常规数据下 batch 长度随窗口变化，前几步较短，基线没有触发 11.57 GiB 的请求；自然 OOM 要在
长 batch 上才出现（上一节）。

### FSDP2 测试（`test_reranker_fsdp2_step.py --device cuda --nproc 2`）

4 层、8 行、2 步，真实 `apply_fsdp2` + bf16 autocast。基线 1 次尝试跑完（328.6 s，仅 lm_head
投影判据失败）；修复树 3 次尝试——前两次分别停在 `SeqNum=3`（块 all-gather）与 `SeqNum=22`
（norm all-gather）的 XCCL watchdog，第三次 26.3 s 两 rank 全过：lm_head 是 `Shard(0)` DTensor
且带 FSDP pre/post hook，输入 `[16, 4096]`、输出 `[16, 151669]`（基线 `[16, 258, 151669]`，
1.25 GB/次），分数对整序列参考 max\|Δ\| = 0.0，两 rank 的 loss 与基线树在记录精度下一致
（`[0.805798, 17.0]`，worker 只保留 6 位小数）。审阅修订后经新 launcher 在 2 卡上重跑一次：26.4 s，两 rank 全过，
exit 0（`fsdp2-cuda-2card-fixed-rerun-2026-11-27.{json,log}`）。梯度：拥有 "yes"/"no" 两行的 rank 0 上 lm_head 梯度范数 20.37，
rank 1 上为 0——lm_head 沿词表分片，只有这两行有梯度，基线同样如此。

### 阻断统计

本机 2 卡的主干触发 **14 次**（trainer 10 次：基线 3 次、修复树 7 次；FSDP2 测试 4 次：基线 1 次、
修复树 3 次）。按各自目标跑完的 3 次——基线自然 OOM（长文档）、基线 FSDP2 测试、修复树 FSDP2
测试；修复树另有 2 次走完 3 个 optimizer step（常规数据那次含 validation，长文档 plain4 那次
正好走过基线 OOM 的第 3 步）后卡住；其余 9 次被 XCCL 集合通信超时或设备异常提前终止。
两棵树都中招。终止点与 payload 大小无关（SeqNum=3/22/190/379/609，`_ALLGATHER_BASE`），
与已登记的平台阻断 **F-P800-1**（`validation/kunlunxin-p800-real-bge-m3/README.md` §E.3）同一签名。
2026-12-01 复查：当天抓到的卡死现场里，这个 watchdog 超时是等待方的症状——卡住的是一张卡上一个启动后不结束的
kernel，驱动在内核日志里记为 `KL_XID_KERNEL_EXCEPTION`；单 rank、单卡（12-02 连单卡矩阵乘）已复现同类设备异常，
即跨卡通信不是必要条件。11-26/27 的 14 次双卡运行中，部分出现超时或设备异常。由于缺少当时的现场和驱动记录，具体原因仍待确认（带开关的两 rank 探针
12-01 是 0/7、12-02 是 4/4，差异原因也没有查清）。两卡验收当天再试 6 次全部 0 步。现场、最小复现与开关扫描见
`../../../validation/kunlunxin-p800-reranker-fsdp2/README.md` 的"2026-12-01 复查"一节。
因此**"修复后 batch 32 在 2 卡 FSDP2 上完整跑通"没有拿到干净结果**；已得到的是：同一数据上
基线第 3 步 OOM，修复版越过了这一步。前两步两边都有 loss 与显存记录（loss 在日志记录精度下一致，显存各自列在
上面的逐 step 表里），第 3 步只有修复树有记录。2026-12-02 更新：带开关的两卡验收拿到了干净结果，见下一小节。

### 2026-12-02 两卡验收（带开关）

机器没有重启。当天先逐张复查 8 张卡（[平台记录](../../../validation/kunlunxin-p800-reranker-fsdp2/README.md)的
"2026-12-02 复查与两卡验收"一节）：卡 0、1、7 上连约 50 MiB 的矩阵乘（`tests/tiny_compute.py`）都卡死，
卡 2、3、4、5、6 正常；两 rank 的纯集合通信探针带 `XPU_EVENT_KL3_ENABLE=0` 4/4 通过（卡 5,6 两次、
卡 3,5 两次），不带 0/2——12-01 带开关是 0/7。下面的运行都在卡 5、6 上、带开关，配置与 11-26/27 相同
（`--nproc 2 --parallel fsdp2 --master-dtype fp32 --batch 32 --no-save`，`max_grad_norm` 1.0，长文档子集，真实权重），
按时间顺序：

| 运行 | 结果 | 用时 | 文件 |
|---|---|---|---|
| 基线，`--min-steps 3` | **step 3 反向 OOM**，exit 1：`Tried to allocate 11.57 GiB. GPU 0 has a total capacity of 96.00 GiB of which 20.77 GiB is free. Of the allocated memory 71.66 GiB is allocated by PyTorch, and 2.98 GiB is reserved by PyTorch but unallocated`（两个 rank 同时） | 74 s | `e2e-fsdp2-2card-base-b32-longdoc-2026-12-02.*` |
| 修复，`--min-steps 3` | **passed**：3 步 + validation + test，exit 0；train_loss 0.462416，validation_loss 0.488784，test_loss 0.514720 | 85 s | `e2e-fsdp2-2card-fixed-b32-longdoc-2026-12-02.*` |
| 修复，`--min-steps 12`（划分只有 7 步） | 训练器跑完 7 步 + validation + test，exit 0；launcher 因 `steps_done < min_steps` 判 `passed=false` | 139 s | `e2e-fsdp2-2card-fixed-b32-longdoc-7steps-run1-2026-12-02.*` |
| 修复，`--min-steps 7` | **passed**：7 步 + validation + test，exit 0 | 136 s | `e2e-fsdp2-2card-fixed-b32-longdoc-7steps-2026-12-02.*` |

逐步对照（loss 为 running / window，trainer 保留 6 位小数；显存为 step 后 allocated / reserved、step 峰值
allocated / reserved，单位 GiB）：

| step | 基线（11-26 与 12-02 相同，两个 rank 相同） | 修复 11-27（plain4，trainer 日志） | 修复 12-02，rank 0 | 修复 12-02，rank 1 |
|---|---|---|---|---|
| 1 | 0.392380 / 0.392380；61.01 / 92.06，76.26 / 92.06 | 0.392380 / 0.392380；61.01 / 92.20，76.26 / 92.20 | 0.392380 / 0.392380；61.01 / 92.21，76.26 / 92.21 | 0.392380 / 0.392380；61.01 / 92.18，76.26 / 92.18 |
| 2 | 0.377111 / 0.361841；61.01 / 92.27，87.02 / 95.13 | 0.377111 / 0.361841；61.01 / 90.34，84.41 / 95.02 | 0.377111 / 0.361841；61.01 / 90.34，84.41 / 95.02 | 0.377111 / 0.361841；61.01 / 90.32，84.41 / 94.99 |
| 3 | **反向 OOM**：请求 11.57 GiB 时设备空闲 20.77、PyTorch 已分配 71.66、reserved 未用 2.98 | 0.454597 / 0.609568；61.01 / 90.34，84.41 / 94.32 | 0.454597 / 0.609568；61.01 / 90.34，84.41 / 94.32 | 0.454597 / 0.609568；61.01 / 90.31，84.41 / 93.28 |

- 同日同卡的基线：前两步 loss 与显存和 11-26 的记录一致，第 3 步的报错与平台记录（11.57 / 20.90 / 71.68）逐项吻合。
- 修复树 3 步：前两步 loss 与基线相同、第 3 步与 11-27 的记录相同（日志记录精度，6 位小数）；两个 rank 的每步
  峰值 allocated 相同（76.26、84.41、84.41 GiB），rank 0 的 reserved 与 11-27 的记录相差不超过 0.01 GiB，
  rank 1 的 reserved 峰值低 0.02–1.04 GiB。
- 7 步的两次运行：逐步 loss 与显存相同（日志只有一行里的 elapsed 不同），第 2–6 步每步峰值 allocated 都是 84.41 GiB，
  第 7 步（不完整 batch）78.39 GiB，reserved 峰值最高 95.02 GiB（rank 0 第 2 步）；最终 train / validation / test loss
  0.441445 / 0.482294 / 0.515743。它的样本序列由 `max_samples = batch × min_steps` 决定，和 3 步的不同，
  两者的 loss 不可比。
- 带开关的运行期间内核日志没有新记录；当天的内核异常都落在三张故障卡的最小计算检查、两次不带开关的探针和
  别的租户的卡 4 上（平台记录 `results/dmesg-2026-12-02.txt`）。
- 样本是一次基线、三次修复树，只在这一台节点的卡 5、6 上；不带开关的两卡运行仍然卡死；开关是用户态规避，
  原因与副作用没有查。

### 一键安装、验证与回滚（2026-12-02，WORKFLOW 第 7 步）

维护者审核后（PR #14 评论 7332590264、7333071556）清单翻转为 `owner: TruNcat3`、`status: active`、
`deployable: true`、`hardware_status: passed`，提交为干净候选 `945f5cc`；工具要求可部署的本地 fix 目录已完整
提交且没有未提交改动，所以试装从这个提交出发，输出全部写在仓库外。目标是一个独立的基线工作树（FlagScale
`89f342e6` 的本地快照，0 个改动，无状态目录）；设备是一张 P800（卡 5）。原始输出在
`../results/install-2026-12-02.json`（含逐条命令、退出码、stdout 原文、目标文件 sha256、状态目录与完整 transcript）
与 `../results/verify-installed-2026-12-02.json`（verify 的 JSON 原文）。

| 顺序 | 命令（`python3 -m flag_fixes --root <manager> …`） | exit | 关键输出 |
|---|---|---|---|
| 1 | `check reranker-last-token-logits --target <TARGET>` | 0 | fixes [reranker-last-token-logits]，目标 before `501470249c…` / after `dd34c0dd…`，deployable true，hardware_status [passed] |
| 2 | `plan …`（同上） | 0 | 同上 |
| 3 | `apply …` | 0 | `state: installed`，事务 `760f9ec4b82a44f5b95fb7f325be6921`，verification not-run |
| — | 目标文件 sha256 | — | `dd34c0dd…`（= after）；状态目录：`760f9ec4…/`（备份）、`installed.json`、`lock` |
| 4 | `status --target <TARGET>` | 0 | 1 个事务，files 的 before / after / backup 与清单一致，drift []，recovery_required false |
| 5 | `verify … --target <TARGET> --python <device python>`（`CUDA_VISIBLE_DEVICES=5`） | 0（512 s） | passed，7/7 rc=0，source_commit `945f5cc`，source_dirty false；数值与 verify-2026-11-28-r2.json 一致（单卡 e2e 的 loss 与每步显存、等价性逐例、repro 行、bench 显存峰值） |
| — | 目标文件 sha256 | — | 仍为 `dd34c0dd…`；管理仓库 0 个改动 |
| 6 | `rollback --target <TARGET>` | 0 | `state: rolled-back`，事务 `760f9ec4…` |
| — | 目标文件 sha256 | — | `501470249c…`（= before） |
| 7 | `status --target <TARGET>` | 0 | transactions []，drift []，recovery_required false；目标树 `git status` 只剩 `?? .flag-fixes-state/` |

说明：
- 第一次试装（10:54）在 apply 之后中断——试装脚本的日志函数在 `set -u` 下少传了一个参数，工具的 check / plan /
  apply 都是 exit 0（事务 `b94ad7a4…`）。回滚（state rolled-back，sha256 回到 before，status 为空）、重建目标树后
  完整重跑；上表是重跑的记录，第一次的输出摘要放在 JSON 的 `attempt_1` 里。
- 回滚后状态目录保留事务的备份子目录、`installed.json`（空列表）和 `lock`，这是工具的设计（文档要求不要手工删除）。
- `verify` 里的 launcher 自测 48 项通过；单卡 e2e 仍是 DDP、bf16、batch 16、`max_grad_norm=0`（声明命令），不带运行时开关。
- 全部由 AI 代理自动执行，没有人工复核；原始输出含本机绝对路径，未脱敏。

### 对阻断本身的探索（非本修复范围，供运行时层参考）

| 探针 | 做法 | 结果 | 文件 |
|---|---|---|---|
| 步骤边界主机同步 | 2 rank FSDP2 测试，交错 3+3 次：plain / 每次前向前与每个 optimizer step 后 `torch.cuda.synchronize()` | plain 1/3、sync 2/3 通过——不显著，开关已从 harness 移除 | `f-p800-1-sync-ab-2026-11-27.json` |
| 主机时序（`tests/probe_xccl_timing.py`） | 2 层小模型走真实 `apply_fsdp2`，4 步，交错 3 轮 × 4 变体 | plain **0/3**（都停在第 0 步前向）、rank 1 单边睡 3 s **0/3**（停在第 0/2/3 步）、`barrier` 1/3、**两 rank 都睡 3 s 3/3 干净退出** | `f-p800-1-timing-probe-2026-11-27.json` |
| 把 3 s 空闲搬进 trainer | 修复树、长文档、batch 32，每次前向前所有 rank 睡 3 s（带标注的诊断运行） | step 1–2 完成后仍停在第 3 步——没有带过来 | `e2e-fsdp2-2card-fixed-b32-longdoc-idlegap-2026-11-27.train.log` |

样本都很小，只作为观察记录：小模型上"所有 rank 前向前有一段空闲"与不卡死相关，但单边延迟和
barrier 都不行，而且这个现象在 8B trainer 上没有复现出可用的规避办法。两处试验用的 harness 开关
都已移除，仓库里的脚本只跑 plain 运行。

### 分配器探针（`probe_p800_allocator.py`，`allocator-probe-*.json`）

| 模式 | 堆状态 | 11.57 GiB 请求 |
|---|---|---|
| A 空卡 | 设备空闲 95.97 GiB | 成功 |
| B 82 × 1 GiB，隔一块释放一块并交还设备 | 设备空闲 54.97 GiB，PyTorch allocated 41.00 | 成功 |
| C 同 B，空洞留在 PyTorch 缓存 | 设备空闲 13.97 GiB，缓存空闲 41 GiB | 成功 |
| D 221 块（64 MiB–1 GiB）释放 2/3 并交还设备 | 设备空闲 **72.84 GiB**，PyTorch allocated 23.12，缓存空闲 0 | **OOM**：`Tried to allocate 11.60 GiB … of which 72.84 GiB is free … 0 bytes is reserved by PyTorch but unallocated`；随后 1.25 GiB 请求成功 |
| E 同 D，子进程设 `PYTORCH_ALLOC_CONF=expandable_segments:True` | 设备空闲 72.75 GiB | **同样的 OOM**，且没有任何告警——设置被静默忽略 |
| E 同 D，子进程设 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` | 设备空闲 72.75 GiB | **同样的 OOM**，并告警 `UserWarning: expandable_segments not supported on this platform` |

结论：这张卡上一次大请求能否成功取决于空闲段的形状；PyTorch 常规的解法（expandable
segments）在两种拼写下都不生效。修复后的步骤最大单次请求在 1.25 GiB 这个量级（D 末行可满足）。

不生效的原因定位到构建层（记录在 `../../../validation/kunlunxin-p800-reranker-fsdp2/results/env_record.json`）：
PyTorch 的 expandable segments 建立在 CUDA 驱动的虚拟内存管理接口上；本机 `libc10_cuda.so` 里
`cuMemCreate`、`cuMemAddressReserve`、`cuMemMap` 等全是只会断言的占位实现，几个 torch 动态库对它们
没有任何外部符号引用，`CUDAAllocatorConfig.h` 在构建缺少 `PYTORCH_C10_DRIVER_API_SUPPORTED` 时把该
选项强制关掉并告警；实际生效的是厂商的 `xpu native` 分配器后端。

## 工具链校验

- `flag-fixes --root . validate`：valid（15 fixes = 9 external + 6 local）
- `flag-fixes --root . check reranker-last-token-logits --target <基线树>` / `plan`：exit 0
  （基线 hash 命中、`git apply --check` 干净、patch 结果与 `src/` 快照一致）
- `flag-fixes apply reranker-last-token-logits --target <树>`：exit 2 拒绝（`deployable=false`，符合预期）
- `flag-fixes status --target <基线树>`：clean；对已打补丁的树 `check` 报 `Baseline checksum differs`（exit 2）
- `flag-fixes verify reranker-last-token-logits --target <修复树>`：**passed=true，7/7 rc=0**，在第三轮修订提交 `ce3bdfd` 上
  运行（fix 目录无未提交改动，`source_dirty=false`），2026-11-28；原始输出 `../results/verify-2026-11-28-r2.json`
  （stderr 为空）。7 个声明命令（launcher 自测现在约 210 s，`timeout_seconds` 相应为 1200）：
  - reranker-lmhead-dispatch（dispatch）：rc=0
  - reranker-fsdp2-step-cpu（dispatch）：rc=0
  - reranker-launcher-selftest（regression）：rc=0
  - reranker-logits-alloc-repro（repro）：rc=0
  - reranker-scores-equivalence（regression）：rc=0
  - reranker-step-benchmark（benchmark）：rc=0
  - reranker-trainer-single-card（e2e）：rc=0
- 真实入口上的短超时（同一天，同一提交 `ce3bdfd`，同样 `source_dirty=false`）：`flag-fixes verify … --timeout 70`。每条命令拿到 70 s 的预算；dispatch
  （不起子进程）照常通过，FSDP2 CPU 测试的 launcher 把内层超时压到 8 s、自行超时并结束作业后报失败，verify 随即
  返回（`passed=false`；该命令的记录是 launcher 自己返回的 rc=2，不是外层超时），返回后没有带作业 id 的进程。
  原始输出 `../results/verify-short-timeout-2026-11-28-r2.json`，返回后按记录里的作业 id 做的进程检查在
  `../results/verify-short-timeout-2026-11-28-r2.after.txt`（为空）
- 之前的记录对应各自当时的脚本，已被上面的记录取代：`../results/verify-2026-11-27.json`（`c2aef972`，6/6）、
  `../results/verify-2026-11-27-r2.json`（`217d46f`，7/7）、`../results/verify-2026-11-28.json` 与
  `../results/verify-short-timeout-2026-11-28.*`（`11d6c2d`，7/7）
- 仓库测试 `python -m pytest -q`：26 passed, 3 subtests passed；`python -m compileall -q fixes`：exit 0

verify 只输出 JSON 测试结果，不提升 `hardware_status`；上面的设备结论仍以平台验收为准。

## 审阅修订（PR #11 评论 7210838015，2026-11-27）

审阅对象是 `c6f73493`。四项意见都成立，逐项修改如下；受影响的测试结果已并入上面对应的章节。

| # | 意见 | 修改 | 证据 |
|---|---|---|---|
| 1 | 两个 launcher 超时后按入口脚本路径 `pkill -KILL -f`，会终止同一 checkout 下并行作业的 worker | 新增 `tests/_torchrun_job.py`：启动前生成作业 id 放进 torchrun agent 的环境，worker 及其子进程继承；超时后结束 agent 的进程组，再只对环境里带该 id 的进程发 SIGKILL 并等待退出。launcher 的 JSON 记录 `job_id`、`timeout_cleanup`（被信号的进程、残留）；worker 在日志里公告自己的 pid 与作业 id。新增自测 `tests/test_reranker_launchers.py`，并声明为 verify 命令 | `launcher-selftest-scoped-2026-11-27.json`：17/17，exit 0——超时那组的 2 个 rank 与 2 个子进程在 launcher 返回时全部结束；另一组未被信号，60 s 超时时刻活着、91.9 s 正常结束。`launcher-selftest-legacy-2026-11-27.json`：旧清理方式下另一组 60.2 s 被杀（返回码 -9），超时那组留下 2 个子进程，3/14 项失败，exit 1（预期） |
| 2 | 模型始终用 bf16 权重构造，名为 `fp32_no_autocast` 的两例名不副实；梯度比较会漏过两侧同时缺梯度与 NaN 差值 | 用例按实际 dtype 命名（`bf16_weights:…` / `fp32_weights:…`），每例记录权重 dtype、是否 autocast、分数 dtype；补真正的 fp32 权重对照（分数、梯度各一例）。梯度比较器先验结构（两侧各 9 个预期梯度），再逐张量检查参考值、候选值、差值有限，最后才计算相对误差；新增 7 个 `comparator_*` 自检用例 | `equivalence-{base,fixed}-2026-11-27.json`：两棵树 14/14。修复树 bf16 权重 5 例 max\|diff\| = 0.0；fp32 权重分数 2.4e-7（阈值 1e-4）、梯度相对差 2.0e-4（阈值 1e-3）——**fp32 下不是逐位相同**，此前文档里的"fp32 下 max diff = 0.0"是 bf16 权重关 autocast 的结果。一次性并排核对（未入库）：旧比较器放过"候选含 NaN""参考含 NaN""两侧同时缺一个""差值为 NaN"四种情况，"单侧缺失"直接 KeyError；新比较器六种破坏全部拒绝 |
| 3 | `env.setdefault("XPU_VISIBLE_DEVICES", env["CUDA_VISIBLE_DEVICES"])` 在没设 CUDA 列表时 `KeyError` | 映射收进 `limit_visible_devices`：只在有显式 `CUDA_VISIBLE_DEVICES` 时截断并镜像；默认可见与仅 XPU 列表原样透传。自测覆盖 7 种输入；真实 trainer 在三种环境下各启动一次 | 修复前：`launcher-visible-devices-before-c6f73493-2026-11-27.log`（默认可见、仅 XPU 列表都是 KeyError）。修复后：`e2e-1card-fixed-defaultvis-*`、`e2e-1card-fixed-explicitvis-*` exit 0（各 5 步，loss 与首轮相同）；`e2e-1card-fixed-xpuonly-*` launcher 透传并启动，trainer 在厂商栈 import 阶段失败（见"命令与结果"里 launcher 启动路径一行之后的说明） |
| 4 | trainer 的 loss 只保存 6 位小数，不能说"逐位相同"；2 卡只有前两步有双方可比的 loss，第 3 步应写"修复版越过基线 OOM 点"并分别列两边实测的显存；`WORKFLOW.md` 里"AdamW 切碎缓存导致第 2 步失败"与实际第 3 步 OOM 冲突；缺模板第 8 行 | 凡是 loss 对照一律改为"日志记录精度下一致"（README、WORKFLOW、fix.yaml、两份报告、results 索引）；2 卡一节改为逐 step 对照表，两边显存分列；WORKFLOW 第 4 行改为"触发步次取决于分配器缓存历史，机制未逐事件确认"；补第 8 行"上游：not-run" | 本页"2 卡 FSDP2"一节；`WORKFLOW.md` 第 4、6、8 行 |

修订没有改动补丁本身（patch sha256 不变），也没有改变 `deployable=false` / `hardware_status=unverified`。

## 审阅修订，第二轮（PR #11 评论 7230246671，2026-11-28）

复审对象是 `68b79639`。两处验证入口的问题都已修，各有一条回归；回归结果已并入"命令与结果"表。

| # | 意见 | 修改 | 回归 |
|---|---|---|---|
| 1 | verify 的外层超时（FSDP2 1800 s、E2E 3600 s）与 launcher 的内层默认超时相同，外层先计时，可能提前终止 launcher，使其来不及清理；实测外层返回后仍能找到带本次作业 id 的进程 | verify 把本次命令的预算放进环境变量 `FLAG_FIXES_COMMAND_TIMEOUT`（`src/flag_fixes/cli.py` 一处改动，管理工具自己的测试加一条契约检查）；`run_job` 把内层超时压在"预算 − launcher 已花掉的启动时间 − 60 s 清理预留"之内，余量不为正就不启动作业（launcher exit 2，记录 `launched=false`）；`fix.yaml` 里两个 launcher 命令的 `timeout_seconds` 改为内层默认值加 120 s；launcher 自测在预算装不下整个自测时也直接跳过 | 自测第④部分从真实的 `flag_fixes.cli.main` 入口对一个临时 fix 触发短超时（替身 launcher 用真实 `run_job` 起一个卡住的 torchrun 作业）：预算 75 s 时 launcher 自己在 14.99 s 超时、结束 2 个 rank 与 2 个子进程后返回失败，verify 15.4 s 返回并报告命令失败，残留进程 0，并行的对照作业正常退出（27/27，exit 0）。`--budget ignored`（修订前的行为）：外层 25 s 终止 launcher，verify 返回时还有 5 个带作业 id 的进程（3/27 失败，exit 1，预期）。真实入口上另试：e2e launcher 预算 100 s 时 36.7 s 自行超时并结束真实 trainer worker；预算 30 s 时不启动；对真实 fix 跑 `verify --timeout 70`，第 2 条命令的 launcher 8 s 自行超时并报失败，verify 返回后无残留进程 |
| 2 | 从仓库根目录传相对的 `--out` / `--model` / `--data` 时，launcher 在调用者目录检查并写好配置，却切到 `tests/` 启动 worker，worker 按相对路径找不到 | 三个路径（含环境变量默认值）在入口统一解析成绝对路径，配置只含绝对路径；`--out` 仍是本次运行的目录；默认输出根从写死的本机路径改为系统临时目录 | 自测第②部分：从另一个目录传相对路径（命令行、环境变量默认值各一例），配置里的路径都是绝对路径、在 worker 目录下可读，缺输入仍是前置条件。真实 trainer 从仓库根目录传相对的模型、数据、输出路径：`68b79639` 的 launcher 失败（worker 报 `FileNotFoundError: …/flags/scratch/…/config.yaml`，0 步）；修订后 5 步、exit 0，产物在指定目录 |

修订没有改动补丁本身，也没有改变 `deployable=false` / `hardware_status=unverified`。管理工具只多了 verify 传出的这一个环境变量。

## 审阅修订，第三轮（PR #11 评论 7240112206，2026-11-28）

复审对象是 `06c684e`。两条意见都是"外层截止时间没有传到底"，已修并各有回归；回归结果已并入"命令与结果"表。

| # | 意见 | 修改 | 回归 |
|---|---|---|---|
| 1 | E2E 和 FSDP2 在进入 `run_job` 前各自启动一个固定超时 600 s 的探测子进程；外层预算很短时 launcher 被 verify 终止，探测进程留下（审阅用真实 E2E 入口和 `verify --timeout 2`、在 CPU 上模拟 `torch.cuda.is_available()` 卡住复现） | `_torchrun_job.run_probe`：截止时间已过就不启动探测；启动后最多等到截止时间，到点由 launcher 自己终止并回收；launcher 打印 `[device-probe] pid=… wait=…` 与结局。E2E 在导入 torch 之前、FSDP2 在探测之前都先看剩余时间 | 自测第⑤部分：真实 launcher 的副本（桩 torch 让设备查询永不返回）经真实 `flag_fixes.cli.main` 运行。预算 30 s：两个 launcher 都在 0.1 s 内以退出码 2 结束，输出里没有探测行；预算 70 s：探测启动（`pid=… wait=10.0s`）、卡住，10.0 s 后被 launcher 终止（`ended after 10.0s`），verify 10.1 s 返回，此时按 PID、按"带本次预算的探测进程"两种方式检查，残留都是 0。真实 e2e launcher 直接给预算 30 s 时同样在探测之前退出 |
| 2 | 自测按预估耗时做一次启动检查后删除 `FLAG_FIXES_COMMAND_TIMEOUT`：外层预算 220 s 能通过检查，但第一阶段的对照作业可等到 690 s，第二阶段的线程 `join()` 没有时限；对照作业意外卡住时外层可能先结束自测，留下独立会话里的 worker | 自测保留预算，全脚本一条截止时间：每个阶段开工前按实际剩余时间判断（装不下就不启动，记为跳过，脚本以退出码 2 结束）；每个作业的内层超时、每个线程等待都以截止时间为上限；所有作业最后按作业 id 清扫。`--control hang` 可让对照作业卡住，`--parts` 可选阶段 | 自测第⑥部分：本脚本的副本在 100 s 预算下、只跑第三部分且对照作业卡住——它在 40.6 s 内自己报告失败（退出码 1，不是外层超时），verify 返回时它的两个作业（hang、对照）残留进程都是 0，独立启动的另一个作业 52 s 正常结束。直接给自测 220 s 预算（`launcher-selftest-budget220-*`）：第三部分照常跑完，装不下的三个阶段没有被启动，脚本在还剩 66 s 时以跳过退出，无残留进程 |

顺带修掉一个会截断同名文件的问题：FSDP2 launcher 的 torchrun 作业日志原来写在 `<json 主干名>.log`，调用者把 launcher 的
标准输出重定向到同名文件时会被它截断；现在写在 `<json 主干名>.torchrun.log`。

修订没有改动补丁本身，也没有改变 `deployable=false` / `hardware_status=unverified`；管理工具这一轮没有改动。

## not-run（未验证清单，不记为通过）

| 项 | 原因 |
|---|---|
| 平台 2 卡 FSDP2 整模型验收的其余部分（不带开关的运行；batch 16 / accum 2；更长训练；吞吐） | 2026-12-02 带开关的 batch 32 验收已跑通（3 步，以及整个划分 7 步，见"2026-12-02 两卡验收"）；不带开关的两 rank 集合通信仍卡死（当天探针 0/2），其余形态没有测 |
| P800 配置回到 batch 32 或 accum=2 的余量评估 | 同上；需平台环境实测后再改 `qwen3_reranker_p800.yaml` |
| 审阅者在 P800 上独立复跑安装与验证 | 审阅依据归档数据（PR #14 评论 7333071556），未复跑；命令见 README 的"怎么用"一节 |
| A100 / PPU / 昇腾上的显存收益 | 无设备 |
| 评测入口 `evaluate_retrieval.py` 的推理显存 | 未测 |
| 只设 `XPU_VISIBLE_DEVICES`（不设 CUDA 列表）时 trainer 的启动 | 本机 torch_xmlir 栈在 import 阶段失败（Python 侧 `device_count()` = 8、运行时侧 2 张卡），是厂商栈的行为；launcher 只保证不崩溃、如实透传。未在本修复处理 |
| 厂商 `clip_grad_norm_`（bf16 梯度约 35 GiB 临时张量）与 AdamW step（15.25 GiB 临时张量） | 不在本修复范围，仅记录 |
