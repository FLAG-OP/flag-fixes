# 修复执行清单

每步填写 done / not-run / not-applicable；后两者解释原因并注明证据，不把未跑测试记为通过。

| 步骤 | 状态 | 内容与完成条件 | 证据/原因 |
| --- | --- | --- | --- |
| 1 登记 | done | 稳定 ID `autotune-shared-memory-preflight`；owner null；预期行为：autotune 候选配置在 launch 前按编译 metadata 预检共享内存，超限配置跳过 | fix.yaml；本 README |
| 2 基线 | done | 上游 FlagGems `0d95c20928ae2002d7d51f6d2df3307eb11bd8a3`（5.4.0+g0d95c2092）、torch 2.11.0、Triton 3.6.0 flagtree ppu fork、ZW810E/HGGC 13.0；目标文件前后 sha256 记录在 fix.yaml，源码快照在 `src/` | fix.yaml targets；`src/flag_gems/utils/libentry.py.before` |
| 3 复现 | done（本机不崩，行为差异复现） | 原始报错来自故障容器（driver.py:660 launch 处 HGGC illegal memory access）；本机同款 PPU/driver 1.5.1 下同路径不崩，但复现了行为差异：超限配置被发起 launch 后由驱动拒绝（`Autotuning failed with out of resource: shared memory, Required: 524288`），证明超限配置确实会到达 launch 阶段 | reports/diagnosis.md §2–3；results/fixtest_before_excerpt.log（TRITON_PRINT_AUTOTUNING 日志）；30 个超限编译产物扫描 results/shared_mem_scan.json |
| 4 诊断 | done | 根因：head_dim=80 → `_attn_fwd` HEAD_DIM pad 128 + BLOCK_N=128 tile，多个 autotune 配置编译产物 shared 393216/524288/720896 字节 > 262144；PPU 编译期不拒绝；launch 期是否干净失败取决于驱动 | reports/diagnosis.md |
| 5 实现 | done | `LibTuner` 覆写 `_bench`：warmup 预编译 + metadata.shared 预检，超限记 inf 跳过；预编译失败回退原路径；patch 与基线一致 | patches/autotune-shared-memory-preflight.patch（68 行）；`src/flag_gems/utils/libentry.py` |
| 6 验证 | done（PPU 功能级；崩溃场景未在本机复现） | CPU 回归 tests/test_preflight_guard.py PASS（5 用例，无需设备）；PPU 修复后 `_attn_fwd` autotune 全流程 sdpa 输出正确且超限配置在 launch 前被跳过（results/fixtest_attn_excerpt.log）；metaclip-huge 形状冷启动 GEMM autotune、完整 MetaClip2Model fp32/bf16 全冷前向均通过。真实故障容器的旧驱动组合无法重建，未做崩溃前/后对比 | reports/validation.md |
| 7 接入 | done | fix.yaml 按 schema（本地 `flag-fixes validate` 预检通过）；deployable=false、source.kind=local；PR 提交到 FLAG-OP/flag-fixes | reports/validation.md；PR 链接见 results/ |
| 8 上游 | not-run | 尚未向 FlagGems 上游提交等价修复 | 待基线修复被验收后进行 |
