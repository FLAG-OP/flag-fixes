# ZW810E round-2 准备材料(PR #8 后续问题)

本目录是 PR #8(`issue7-zw810e-opt-round1`,merge `7eb7bd09`)结项时列出的后续工作
的准备材料。**本轮不包含任何新的设备结果**——全部条目需要在 ZW810E(平头哥 PPU)
环境执行,当前环境入口仍待恢复(见 issue #13 环境请求)。每项给出:现状(引用
main 上已合入的脚本与 JSON)、本目录新增的入口、预期产物与判定门、以及 blocked
状态。执行顺序按 PR #8 复审维持的下一轮顺序。

## 状态总表

| # | 事项 | 现状 | 本目录入口 | 状态 |
| --- | --- | --- | --- | --- |
| 1 | AdamW 稳定参考验收(fused vs fp64 闭式参考) | round-12 判定器 `adamw_stable_ref_v2.py` 已合入,近零位置门使**全部实现一致 FAIL**(`adamw_stable_ref_acceptance.json`);判定门本身待复审 | `scripts/run_round2_stage1.sh adamw-stable-ref` + 门 v3 提案(见下) | **待门复审后执行**,blocked on 环境 + 判定门评审 |
| 2 | FlagScale `build_optimizer` 集成 + 固定种子对照 | pending(无 flagscale 环境);vendor 白名单未扩 | `scripts/run_round2_stage1.sh flagscale-integration` | blocked on ZW810E + FlagScale 环境 |
| 3 | CUDA Graph 静态训练段收益 | probe8 组件级已闭环(`probe8_graph_output_verify.py`:replay 输出与 eager 逐位一致、读取当前输入);**训练段**未测 | `scripts/cuda_graph_training_segment.py`(新) | blocked on ZW810E |
| 4 | GELU tanh 残余差异(bwd 3,190 / fwd 26)+ 负尾长步训练对照 | fail_attribution v2 已覆盖全部 15 FAIL 类(根因:kernel 求和顺序在 fp32-ulp(0.5)=2⁻²⁴ 网格量化);tanh 类残余为有限精度差 | `scripts/run_round2_stage1.sh gelu-tanh-residual` | blocked on ZW810E |
| 5 | F-1/F-2 复验(full-enable training 阻断) | 2026-11-13 第二次触发仍挂起,对照通过;单次隔离触发出证、不重试 | `scripts/run_round2_stage1.sh f1f2-recheck` | blocked on ZW810E |
| 6 | 整步/多卡 | 依赖 1–5 | (由 1–5 通过后另行组织) | deferred |
| 7 | issue #13 历史 2,549 ms 墙钟 / 2,531 ms 设备时间对账 | 原始 Torch-FL 容器/节点未恢复;兼容环境口径已结项(2,103.13→1,553.78 ms/步,-26.12%) | `scripts/run_round2_stage1.sh issue13-remeasure` + `issue13-comment-draft.md` | blocked on 原始环境 |

## 各项执行说明

### 1. AdamW 稳定参考验收

现有判定器:`validation/thead-zw810e-problem29/scripts/adamw_stable_ref_v2.py`
(零参数,写 `results/adamw_stable_ref_v4.json`,非零退出 = 有 FAIL)。
声明的门:逐位置 `|impl - fp64ref| <= TAU`,fp32 的
`TAU = 8 * eps_fp32 * max(|ref(pos)|, 0.01 * tensor_scale)`。

**门 v3 提案(待审,不构成现行验收标准)**:round-12 的"近零位置超门"全部一致
FAIL,疑似 floor 取参数幅值张量尺度(`0.01 * tensor_scale`)而非**单步更新量尺度**
所致——AdamW 在小梯度/近零参数位置的期望更新量 `lr * m_hat/(sqrt(v_hat)+eps)`
可以远小于 `0.01 * max|p|`,此时 fp32 实现与 fp64 参考的逐位差落在参数尺度的
TAU 之外是有限精度的预期行为,不是实现缺陷。提案:floor 改为
`0.01 * max_step_ref_delta`(该步 fp64 参考更新量的张量级尺度),并在同一输入上
保留现行门的结果作对照输出,**两个门的 JSON 都归档**,由维护者评审后择一定为
验收门。实现改动限于 `adamw_stable_ref_v2.py` 的 TAU 计算(约 5 行),执行前需
在 PR 里过评审。

### 2. FlagScale build_optimizer 集成

步骤(环境恢复后):

1. 取 FlagScale 固定 commit `89f342e6`(与 `original_object_checklist.md` 一致)
   的工作树;`PYTHONPATH=<FlagScale-tree>`、`FLAGSCALE_DEVICE=cuda`。
2. 在 `build_optimizer` 入口将 stock AdamW 替换为 `adamw-fused` 的 fused 实现
   (集成点与补丁见 `fixes/adamw-fused/README.md` 与 `patches/`)。
3. 固定种子对照:native vs fused 各 3 独立进程 × BGE-M3 配置
   (`fixes/negative-length-regroup/tests/bge_m3_issue13_upstream.yaml`),
   记录 loss 轨迹、optimizer 段耗时、整步墙钟;JSON + 日志归档。
4. 判定:loss 轨迹相对 native 的偏差在声明容差内;optimizer 段收益单独报告,
   不与其它收益相加(不变项)。

### 3. CUDA Graph 静态训练段

新探针 `scripts/cuda_graph_training_segment.py`(PPU 专用):
静态 shape 捕获「gated-MLP + gelu + fused AdamW step」训练段,replay N 次迭代,
逐次与 eager 对照(输出 + 参数更新后状态),报告 per-iteration p50/min/max 与
eager 的差值。**组件级 12.6× 微基准不得外推**,本探针只产出训练段口径。
schema 自检:`python3 cuda_graph_training_segment.py --selftest`(无设备可跑,
只验证参数 schema 与 JSON 结构)。

### 4. GELU tanh 残余差异 + 负尾长步对照

`scripts/run_round2_stage1.sh gelu-tanh-residual` 依序跑:

1. `fail_attribution_v2.py`(现有)——预期 tanh bwd 3,190 / fwd 26 分类不变;
2. 长步训练对照(负尾输入分布,stock vs fused,≥100 步):归因完成 ≠ 修复
   完成,本轮只产出"残余差对训练轨迹的影响"证据,不重开判定门。

### 5. F-1/F-2 复验

单次隔离触发规程(与 2026-11-13 一致):sdpa flash-attention 注册路径 fp32
[1,8,128,256] 前向、matmul backward fp32 [8,128,256]@[256,512],>300s 无编译
活动记挂起;对照组(推理 bf16 / forward)必须通过;不重试,一次出证。两次
独立触发都挂起才升级为持续阻断,单次保持"与设备/驱动状态相关"口径。

### 7. issue #13 对账

见 `issue13-comment-draft.md`(可直接作为 issue 回帖底稿)。环境恢复后按
`fixes/negative-length-regroup/README.md` 的 `reproduce-the-three-paired-timings`
在原始 Torch-FL 环境重复同口径配对测量,分别对账 2,549 ms 墙钟与 2,531 ms
设备时间口径的累计降幅,再关闭 issue #13。

## 不变项(与 PR #8 结项口径一致)

- 所有相关条目维持 `draft / deployable=false / hardware_status=unverified`;
- `_FUSED_ADAMW_VALIDATED_VENDORS` 不扩;不外推昆仑芯 -15.3%;
- 局部收益不直接相加;组件级/微基准收益不外推整步;
- 归因完成 ≠ 修复完成 ≠ 验收通过;门定义变更必须先过 PR 评审再用于验收。
