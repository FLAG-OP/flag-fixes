# 修复组合

这里记录按平台和任务组合的 fix、来源 commit、应用顺序、profile 和验收证据。`0.2.0rc1` 先提供源码包和验证包，组合包仍处于候选状态。

## 当前边界

- 所有 fix 都可以随源码包分发，安装器仍逐项读取 `catalog/fixes/` 和 `fixes/*/fix.yaml`。
- 只有同时满足 `deployable=true`、`hardware_status=passed` 和适用平台明确的条目，才可以进入后续 verified bundle。
- Issue #9 的两卡 FSDP2 已跑通，当前数据没有证明稳定加速，不能把该结果写成 verified 性能承诺。
- 昆仑芯、昇腾、平头哥以及 FlagOS-OP 面向的其他平台，等待平台负责人回传同口径的精度、性能和 trace 证据。

## 组合验收材料

每个组合至少需要以下内容：

1. fix ID、版本或 commit、目标平台 profile 和应用顺序。
2. 原始问题路径、修复前后端到端结果和重复测量统计。
3. 精度结果、失败样本、环境信息和原始日志位置。
4. 可回滚安装记录，以及验证包中对应文件的 SHA-256。
