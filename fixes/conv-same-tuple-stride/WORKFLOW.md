# 修复执行清单

| 步骤 | 状态 | 内容与完成条件 | 证据/原因 |
| --- | --- | --- | --- |
| 1 登记 | done | 稳定 ID、owner、issue、预期行为、边界 | `conv-same-tuple-stride`；owner 待分配；problem16（x-benchmark align-base 视觉塔崩溃）。预期行为：`nn.Conv1d/Conv2d(padding='same')` 在 stride 每维为 1（含元组/列表形式）时与原生 torch 一致正常计算，真实 stride>1 仍拒绝。边界：仅厂商无关的 conv1d.py/conv2d.py 字符串 padding 分支，不改 kernel/dispatch/autograd。 |
| 2 基线 | done | 上游 commit、软件栈、目标文件 hash，可重建环境 | FlagGems `0d95c20928ae2002d7d51f6d2df3307eb11bd8a3`（git describe `v5.4.0-2-g0d95c2092`）；`src/flag_gems/ops/conv2d.py` before `290a77432d169331d594a59696d61e6b020ed65ce0e1d1a18ece3b669ff391e7`，`src/flag_gems/ops/conv1d.py` before `f58ddbfa8a270e16afae5760be1d0eb9074dfb85cacaf5a14d1f7e64582efa8d`；torch 2.11.0 + triton 3.6.0，PPU-ZW810E。 |
| 3 复现 | done | 最小脚本、命令、原始错误及预期失败 | `tests/repro_conv2d_same_stride.py`：修复前在未修复 site-packages flag_gems 上退出码 1，`AssertionError: Doesn't support any stride values other than 1 ...`（`results/repro-prefix-2026-12-03.log`），与 problem.md 的 2026-09-01 live 报错一致（conv2d.py:669）。 |
| 4 诊断 | done | 根因、方案、影响层和依赖关系 | `nn.Conv2d` forward 传元组属性 `stride=(1,1)`/`dilation=(1,1)`，包装器 `assert stride == 1` 对元组必失败且公式用原始值；方案为按维度归一化后逐维断言。conv3d 无此缺陷；conv1d 同类断言缺陷一并修复。上游 PR #1985 曾尝试同类修改、被关闭未合入。详见 `reports/diagnosis.md`。 |
| 5 实现 | done | 最小 patch、基线及 patch/源码一致性 | patch 只改 `src/flag_gems/ops/conv1d.py`（断言一行）与 `src/flag_gems/ops/conv2d.py`（same 分支归一化）；`git apply --check` 干净，应用结果与 `src/` 快照逐字节一致（installation_status=source-checked）。 |
| 6 验证 | done | 原复现、边界、回归、实际调用方；必要的性能/精度 | 修复后 repro 退出码 0（max_diff=0）；回归 29/29——oracle 在 enable() 前计算并保存，逐用例输出形状与最大绝对误差（fp32 ≤1.2e-7，偶数核 k=2/k=4、非方形、dilation 2/3、groups、单元素序列 stride=(1,)/dilation=(2,)（第二轮审阅用例）与数值 padding 边界全部精确一致；bf16/fp16 差异为 1 ulp 舍入顺序效应）；stride>1 拒绝在原生与 flag_gems 两侧记录；AlignVisionModel caller 前向 max_diff=5.78e-23。第一版回归脚本的参照在 enable() 之后计算（PR #19 审阅意见），旧日志保留标记为 superseded。均为本地 PPU 单卡证据，见 `results/` 与 `reports/validation.md`。 |
| 7 接入 | done | fix.yaml、安装/回滚检查、平台验收与 PR | fix.yaml 记录 patch/targets 前后 SHA256 与三个验证命令；fix 保持 `draft / deployable=false`，`apply` 必须拒绝；随本 PR 提交。 |
| 8 上游 | not-run | 贡献 PR、合入 commit、包含修复的发行版本 | 尚未向 flagos-ai/FlagGems 发起 PR（PR #1985 已关闭未合入，需重新沟通方案）。 |
