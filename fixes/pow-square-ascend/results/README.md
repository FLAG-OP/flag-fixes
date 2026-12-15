# 结果

所有产物生成于 2026-12-15，环境见 [validation.md](../reports/validation.md)：910C 单卡（8× Ascend910 64GB 之一）、CANN 9.0.0、torch 2.10.0+cpu + torch_npu 2.10.0、triton 3.5.1、FlagGems 候选树 c107b31、pow.py before `6d919451…` / after `252098a0…`。

| 文件 | 内容 |
| --- | --- |
| `repro-before.log` / `repro-after.log` | issue 固定反例复现（终版脚本）：before FAIL（231700/262144、max 22 ULP、探针 `0x3360fff2`、routing=通用 kernel）；after PASS（mismatch=0、探针 `0x33610000`、routing=平方 kernel）。含 ULP 分布 JSON |
| `regression-before.log` / `regression-results-before.json` | 64 用例回归矩阵 before：strict 10 失败、informational 19 |
| `regression-after.log` / `regression-results-after.json` | 同矩阵 after：strict 0 失败、53 PASS、11 informational（9 预存控制 + 2 transpose）；含 routing 与逐用例 diff_bytes |
| `rmsnorm-before.log` / `rmsnorm-results-before.json` | RMSNorm 调用方逐阶段对比 before：square/mean/rsqrt 偏差量化，final BF16 碰巧一致 |
| `rmsnorm-after.log` / `rmsnorm-results-after.json` | 同对比 after：4 输入四阶段全部逐位一致 |
| `bench-before.log` / `bench-results-before.json` | 稳态性能基线（native/gems 双进程 p50/p95/mean） |
| `bench-after.log` / `bench-results-after.json` | 修复后同口径性能（0.166→0.157 ms 单 op；0.335→0.312 ms RMSNorm 块） |
| `ttir-pow2-square-after.ttir` | 修复后平方 kernel 编译产物：仅 `arith.mulf`，无 `__hmf_powf` |
| `ttir-pow3-generic-after.ttir` | exp=3 kernel 编译产物：仍 `__hmf_powf`（其他指数行为保留） |
| `cli-validate.log` / `cli-check.log` / `cli-plan.log` / `cli-apply.log` | 管理工具实测（validate/check/plan exit 0；apply exit 2 预期拒绝） |
| `verify-2026-12-15.json` | flag-fixes verify：4/4 命令 rc=0，passed=true（提交前 dirty 运行） |

生成命令与工作目录见 tests/README.md；各 JSON 为脚本直接落盘产物，未手工编辑。
