# 验证记录

这里存放后续平台和 bundle 的小型结构化验收摘要与证据链接。记录精确源码版本、硬件/软件环境、命令、日期、判定标准、实际结果和已知限制。

本次仓库初始化未执行 NPU/XPU 测试。三方报告仍是来源仓库的历史证据，不能改写为本仓库新验收。大日志/模型/制品使用发布附件，不提交机器绝对路径、凭据或备份。

现有记录：

- [thead-zw810e-problem29](thead-zw810e-problem29/README.md)（2026-11-12 首轮 / 2026-11-13 两轮修订，issue #5）：平头哥 PPU-ZW810E 单卡平台基线，判定"需优化 + gems_full 训练被平台阻断"（FlagGems `29e14822` 全量 enable 18/18 微基准慢于 native，归因=host 侧 per-call enqueue 固定成本；selective 有效但无有益算子）；gelu 族 126 用例 v6 逐位置判据 72 PASS/39 DIFF/15 FAIL（硬失败=gelu_backward 小梯度区超差，逐例违例四元组归档）；平台阻断 F-1/F-2（sdpa 训练形状挂起、matmul backward 挂起）登记待平台恢复；生产判定 comparator.py + 负例自测 20/20 + 注入自测 exit 1。
- [kunlunxin-p800-real-bge-m3](kunlunxin-p800-real-bge-m3/README.md)（2026-11-17/18，issue #9）：昆仑芯 P800 **真实 BGE-M3 入口**（真权重 `BAAI/bge-m3` + 官方 THUIR/T2Ranking 重建 triplet-15 + 原始 FlagScale `examples/retrieval/`，batch 10×accum 4）基线与消融：native 3,572.4 ms/步（kernel 3,240.8），GELU-only **-14.1%**（GELU 类目 1,169.7→616.0 ms，-47.3%，厂商 `*_highprecision_nv` 全部切到 FlagGems kernel）、GEMM env **-2.3%**（GEMM 类目 -139 ms；固定形状仅 M=2990 逐位一致，真实变长训练 loss 偏移约 0.43–0.50%）、glue（fc_fusion=0）**+0.6% 净负收益**复现、all-fixes **-16.8%**（kernel 2,535.3，吞吐 56.0→67.3 texts/s）；数值：native 跨进程逐位可复现；跨配置为六步轨迹观察，loss 差 0.43–1.24%、参数/梯度暂定条件未全部满足，正式精度验收 pending；无非有限值；原始 problem29 的 kernel 次数口径全部重现（cast_te 4,800、transpose_021_sdnn 1,936、cluster_cast_kl3 12,460/12,399——"单卡复现不出"的归因缺口关闭）。新发现并移交：GELU 真实直方图 none 638.8 vs tanh 284.4 ms/步（tanh 候选重新打开，待轨迹验证）、冷缓存逐 shape 编译停顿（首轮误判的 “4.8× 变长 shape 开销” 已按正确对象微测撤回）；**FSDP2 2 卡平台阻断 F-P800-1**（XCCL all-gather 停在任意 SeqNum，7 触发 0 成功，单卡 DDP 全轮可用）。全部 fix 维持 `draft / deployable=false / hardware_status=unverified`；`-16.8%` 不写"原始问题已解决"。

- [kunlunxin-p800-reranker-fsdp2](kunlunxin-p800-reranker-fsdp2/README.md)（2026-11-26/27，problem26 的多卡平台行为，非 fix 验收）：昆仑芯 P800 上 Qwen3-Reranker-8B 的 2 卡 FSDP2 记录。平台记录的 `Tried to allocate 11.57 GiB` OOM 在真实权重、batch 32、长文档子集下自然复现（第 3 步反向，11.57 / 20.77 / 71.66 与平台记录逐项吻合）；本机主干 14 次 2 卡触发里只有 3 次干净退出，修复树走过基线 OOM 的那一步但没有一次完整跑通。平台阻断 F-P800-1 再次触发（`_ALLGATHER_BASE` watchdog，多次停在相同 SeqNum），并补了两条观察：PyTorch 用于 expandable_segments 的驱动接口在这套 torch 构建里是占位实现，该选项不可用；步骤边界同步与时序两个小样本探针都没有给出可用的规避办法。**2026-12-01 复查更正**：这个阻断是设备侧的 kernel 异常（驱动记 `KL_XID_KERNEL_EXCEPTION`），单 rank、单卡就能复现，别的租户在其他卡上也有同类记录；单 rank 的卡死有一个运行时开关能缓解，两 rank 的没有；两卡验收当天再试 6 次仍是 0 步。另记一条平台观察：只设 `XPU_VISIBLE_DEVICES` 时这套 torch_xmlir 栈的 device 枚举不一致（Python 侧 8 张、运行时侧按列表给），trainer 起不来。**2026-12-02**：逐张复查发现卡 0、1、7 处于故障状态（约 50 MiB 的矩阵乘都卡死，6 小时空闲没有自愈），卡 2–6 正常；两 rank 的集合通信探针带 `XPU_EVENT_KL3_ENABLE=0` 当天 4/4 通过（12-01 是 0/7，原因未查清）；在卡 5、6 上带开关完成两卡验收：同日同卡的基线第 3 步 OOM，修复树 3 步与整个划分 7 步都干净退出。不构成任何 fix 的硬件验收。

管理工具和来源检查的现有结果见 [当前结果汇总](../docs/current-status.md)，全部文档入口见 [文档导航](../docs/index.md)。
