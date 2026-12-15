# 结果

所有产物生成于 2026-12-15（评审修订后最终版脚本重采），环境见 [validation.md](../reports/validation.md)：910C 单卡（8× Ascend910 64GB 之一）、CANN 9.0.0、torch 2.10.0+cpu + torch_npu 2.10.0、triton 3.5.1、FlagGems 候选树 c107b31、pow.py before `6d919451…` / after `488c26ee…`；实际加载文件哈希见 `provenance-loaded-files.log`。

| 文件 | 内容 |
| --- | --- |
| `repro-before.log` / `repro-after.log` | issue 固定反例复现：before FAIL（231700/262144、max 22 ULP、探针 `0x3360fff2`、routing=通用 kernel）；after PASS（mismatch=0、探针 `0x33610000`、routing=平方 kernel）。退出码覆盖 pow 2 与 2.0、原生 sanity 门与路由判定。含 ULP 分布 JSON |
| `regression-before.log` / `regression-results-before.json` | 68 用例回归矩阵 before：strict 12 失败、informational 24，含每用例 gems/native 输出 SHA256 |
| `regression-after.log` / `regression-results-after.json` | 同矩阵 after：strict 0 失败、44 PASS、24 informational（全部 sha256 与 before 逐字节相同）；routing 覆盖 pow/pow_ × exp=2/2.0/3 |
| `rmsnorm-before.log` / `rmsnorm-results-before.json` | RMSNorm 调用方逐阶段对比 before（显式 `--record` 模式采集）：square/mean/rsqrt 偏差量化，final BF16 碰巧一致 |
| `rmsnorm-after.log` / `rmsnorm-results-after.json` | 同对比 after（默认严格判定）：4 输入四阶段全部逐位一致，exit 0 |
| `negative-after.log` | 验收反误报自检：注入 7 场景（只坏 2.0 / kernel 未命中 / stage=mean / stage=final / record 模式）全部按预期拒绝或放行 |
| `transpose-stride-analysis.json` / `transpose-stride-analysis.log` | 同逻辑值三布局专项：新增错值 0、转置 412 元素由错转对、预存 stride 缺陷量化（issue #29） |
| `bench-before.log` / `bench-results-before.json` | 稳态性能基线（两口径 wall+device、p50/p95、pow/mul/square/RMSNorm 四项） |
| `bench-after.log` / `bench-results-after.json` | 修复后同口径性能（两轮各自 native 单列） |
| `ttir-pow2-square-after.ttir` / `ttiradapter-pow2-square-after.ttadapter` | 修复后平方 kernel 编译产物：仅 `arith.mulf`，无 `__hmf_powf`（含 ttadapter 函数符号） |
| `ttir-pow3-generic-after.ttir` | exp=3 kernel 编译产物：仍 `__hmf_powf`（其他指数行为保留） |
| `rollback-check.log` | 补丁正向应用（→ after `488c26ee…` 与快照一致）与反向回滚（→ 逐字节恢复 pristine `6d919451…`）哈希闭环 |
| `provenance-loaded-files.log` | 实际加载文件哈希与环境：pow.py 两态、pointwise_dynamic.py 本地应用态（pointwise-5739）、torch/torch_npu/triton/CANN 版本、候选树未提交修复清单 |
| `cli-validate.log` / `cli-check.log` / `cli-plan.log` / `cli-apply.log` | 管理工具实测（validate/check/plan exit 0；apply exit 2 预期拒绝） |
| `verify-2026-12-15-clean.json` | flag-fixes verify：5/5 命令 rc=0，passed=true，干净树 source_dirty=false（provenance 见 JSON 内 source_commit） |

生成命令与工作目录见 tests/README.md；各 JSON 为脚本直接落盘产物，未手工编辑。
