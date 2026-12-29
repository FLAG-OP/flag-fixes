# issue #13 回帖草稿(环境请求状态确认 + 恢复后的执行计划)

> 状态:草稿,供维护者确认后回帖。本帖不产生任何新的测量结论。

## 当前状态确认

- 兼容环境口径已按 PR #8 结项:**2,103.13 → 1,553.78 ms/步(-549.35 ms,-26.12%)**,
  证据与复现命令见
  `fixes/negative-length-regroup/README.md#reproduce-the-three-paired-timings`。
- 历史 **2,549 ms 墙钟 / 2,531 ms 设备时间** 两个口径的累计降幅仍未核实——
  只能在原始 Torch-FL 容器/节点上配对复测。本 issue 保持 open,不关闭。
- 环境需求(2026-12-02 提出)仍待响应:原始 Torch-FL 镜像 tag 或可运行节点;
  缺口清单见本 issue 2026-12-02 评论。

## 环境恢复后的执行步骤(一次会话内完成,两组各三进程)

1. 选用与历史记录同卡的空闲 ZW810E 设备,记录 `npu-smi`/驱动/SDK 版本快照。
2. 按随 fix 提交的配置和本地模型、数据绝对路径准备输入;
   `git -C <FlagScale-89f342e6-tree> rev-parse HEAD` 与入口文件 sha256 复核
   (与 `fix.yaml` 的 before 一致性对照)。
3. native 臂 ×3:`examples/retrieval/profile_step_segments.py --steps 6 --skip 4
   --prof-steps 4 --device cuda --out native_rep{i}.json`
4. crop 臂 ×3:同命令加 `FLAGSCALE_NEGATIVE_LENGTH_REGROUP=1
   FLAGSCALE_NEGATIVE_LENGTH_REGROUP_PADDING=crop`。
5. 两组输出 JSON + stdout/stderr + 退出码 + 运行时长归档到
   `fixes/negative-length-regroup/results/issue13-original/`,并在 PR 引用。
6. 对账口径:wall p50 对 2,549 ms;profiler `aten::` 设备时间合计对 2,531 ms;
   分别给出 crop 相对 native 的每步降幅,不与其它收益相加。

## 完成定义

- 原始环境内两组各 3 个独立 JSON,配对差值与 95% CI 报告;
- 历史口径的累计降幅量化结果回帖本 issue 后关闭;
- 若环境不可恢复:以本帖记录结项为"历史口径不可核实",fix 结论仍以兼容环境
  实测为准,不受影响。
