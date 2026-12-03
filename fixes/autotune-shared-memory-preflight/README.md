# autotune-shared-memory-preflight

在 PPU（thead ZW810E / HGGC 13.0）上，`_attn_fwd`（FlagGems efficient
attention）的若干 autotune 配置编译产物共享内存超过设备上限（256KB），
而 PPU 的编译期不拒绝超限配置；是否会在 launch 时安全失败取决于驱动版
本 —— 旧驱动/运行时组合上超限 launch 表现为
`Triton Error [HGGC]: an illegal memory access was encountered`（x-benchmark
跑 `facebook/metaclip-2-worldwide-huge-quickgelu` 的崩溃，上游同类：
flagos-ai/FlagGems#9402）。

修复：`LibTuner._bench` 在 benchmark 每个候选配置前先用
`warmup=True` 仅编译不 launch，按编译 metadata `shared` 与设备
`max_shared_mem` 预检，超限配置直接记 inf 跳过、从不发起 launch。对
所有 LibTuner 算子（attention、mm、…）的冷启动 autotune 一并生效。

- 目标包：flag_gems @ `0d95c20928ae2002d7d51f6d2df3307eb11bd8a3`
  （5.4.0+g0d95c2092）
- 目标文件：`src/flag_gems/utils/libentry.py`
- 状态：draft / deployable=false / hardware_status=unverified
  （故障容器的旧驱动环境无法在本机逐位重建）

详见 `reports/diagnosis.md`（根因链与证据）与 `reports/validation.md`
（验证记录）；回归入口 `tests/`。
