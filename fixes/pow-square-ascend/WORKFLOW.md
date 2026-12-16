# 修复执行清单

每步填写 done / not-run / not-applicable；后两者解释原因并注明证据，不把未跑测试记为通过。

| 步骤 | 状态 | 内容与完成条件 | 证据/原因 |
| --- | --- | --- | --- |
| 1 登记 | done | 稳定 ID、owner、issue、预期行为、边界 | ID `pow-square-ascend`；issue [FLAG-OP/flag-fixes#26](https://github.com/FLAG-OP/flag-fixes/issues/26)（problem30）+ 评审意见（PR #27 comment @35df74a、issue #26 停止条件）；owner=null（待认领）；预期行为与边界（FP32 底数指数 2 逐位对齐、其余行为 sha256 逐字节不变）见 README/diagnosis |
| 2 基线 | done | 上游 commit、软件栈、目标文件 hash，可重建环境 | FlagGems 候选树 `c107b31`（v5.3.5-3-gc107b31）；CANN 9.0.0 / torch 2.10.0+cpu / torch_npu 2.10.0 / triton 3.5.1；before sha256 `6d919451…`（与 problem30 实测同字节）；加载文件 provenance 见 results/provenance-loaded-files.log |
| 3 复现 | done | 最小脚本、命令、原始错误及预期失败 | `tests/repro_pow_square.py`；before FAIL（88.4%、max 22 ULP、探针 `0x3360fff2`）、routing 命中通用 kernel；results/repro-before.log。原始封存张量未复测（无交接目录），按 issue 口径用固定反例并标注来源 |
| 4 诊断 | done | 根因、方案、影响层和依赖关系 | 根因=标量重载将指数 2 喂给 CANN `__hmf_powf`；证据=路由 profiler + TTIR/ttadapter + 行为对照；方案=包装层特化乘法（评审收窄至 float32 底数）；影响层/依赖与 arith-5732 互斥；diagnosis.md |
| 5 实现 | done | 最小 patch、基线及 patch/源码一致性 | patches/pow-square-ascend.patch（+1 kernel、float32 限定判定、包装层分支）；check/plan 暂存预演与 src/ 快照逐字节一致（results/cli-check.log）；targets 前后 hash（6d919451…→488c26ee…）记录于 fix.yaml |
| 6 验证 | done | 原复现、边界、回归、实际调用方；必要的性能/精度 | repro after PASS；回归矩阵 strict 12→0、非目标用例输出 sha256 逐字节不变、路由与原地语义入退出码；RMSNorm 调用方完整预期矩阵 16/16 逐位一致；共享判定函数离线负例 21 场景 + 设备编排 8 场景接线正确；转置专项零新增错值；TTIR/ttadapter 无 `__hmf_powf`；性能两轮各自 native；reports/validation.md |
| 7 接入 | done（部分待平台验收） | fix.yaml、安装/回滚检查、平台验收与 PR | fix.yaml 完整；validate/check/plan exit 0、apply 预期拒绝、verify 6/6 passed 且干净树 source_dirty=false（results/cli-*.log、verify-2026-12-16-clean.json）；回滚闭环 results/rollback-check.log；与 main 合并（ed284c4）解决冲突；平台 x-benchmark 与维护者审核未做 → deployable=false |
| 8 上游 | not-run | 贡献 PR、合入 commit、包含修复的发行版本 | 上游 flagos-ai/FlagGems 未提 PR；上游文件在 `0894dbf4` 后已重构（无 if 分支），需按上游当前文件另行适配 |

性能修复必须给同口径前后数据和数值精度。dispatch/e2e 按层级选择；编译器修复可使用编译复现及调用方回归，解释不适用项目。设备不足时可提交草稿。
