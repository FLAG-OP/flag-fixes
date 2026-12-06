# 修复执行清单

每步填写 done / not-run / not-applicable；后两者解释原因并注明证据，不把未跑测试记为通过。

| 步骤 | 状态 | 内容与完成条件 | 证据/原因 |
| --- | --- | --- | --- |
| 1 登记 | done | 稳定 ID `sdpa-efficient-attention-nan`、owner 待定、来源 problem20、相关上游 issue #6959、预期行为：掩码 SDPA 与 native 一致、边界见 README | fix.yaml / README.md |
| 2 基线 | done | 上游 tag v5.4.0 = commit 6ed2f3907…（本机 wheel 版本串 5.4.0+g0d95c2092，但 attention.py 与 tag 逐字节相同，sha256 483ad9e8…）；软件栈 torch 2.11.0+v0.1.0.ppu / triton ppu / transformers 5.19.0 / PPU-ZW810E | results/summary.json |
| 3 复现 | done | 最小脚本 tests/repro_masked_tile_nan.py（内核级 A/A2/B/B2 四用例）+ problem20 级 ModernBERT e2e；基线 exit 1：A NaN 4096/4096、B maxdiff 1.466 | results/repro_baseline.log |
| 4 诊断 | done | 四个根因（全 -inf tile / V 偏移复用 K stride / bool 语义反转+低维 mask / 全 mask 行 0/0），含"batch 0 侥幸正确"等关键观察的解释 | reports/diagnosis.md |
| 5 实现 | done | 单文件 patch（5 hunk），git apply --check 干净，apply 结果与 after_source 快照逐字节一致 | results/summary.json patch_verification |
| 6 验证 | done（本机） | 原 repro exit 0（基线 5/5 用例失败含评审构造 C）；回归矩阵 33/33 PASS；评审五轮集中用例逐版 exit 1 → 修复后 exit 0；随机权重 ModernBERT e2e NaN 0/3072；真实权重 USER2-base 三版本对照：基线 3072/3072 全 NaN（症状复现）、修复后 0/3072、vs native cosine ≥0.99999994 | results/*.log |
| 7 接入 | done | fix.yaml 按 schema v1 填写（installation_status: source-checked）；安装/回滚走管理仓库统一工具，本目录无独立安装器；PR 提交本条目，四轮评审意见均已回复并推送修订 commit | fix.yaml、PR21 |
| 8 上游 | not-run | 尚未向 flagos-ai/FlagGems 贡献上游 PR；先以本仓库 draft 评审根因与修法，上游 PR 在评审后单独提交 | not-applicable at this stage |

性能对照不适用（正确性修复）：无 mask / causal 路径的 kernel 代码与基线
逐指令等价（仅新增编译期可折叠的 `tl.where` 守卫），回归矩阵中无 mask /
causal 用例与参考一致；掩码路径以数值正确性为验收口径。设备验收（平台
整模型、多卡）未执行，故 hardware_status 保持 unverified、deployable=false。
