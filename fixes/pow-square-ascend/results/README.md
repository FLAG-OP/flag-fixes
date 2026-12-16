# 结果

所有产物生成于 2026-12-15（评审修订后最终版脚本重采），环境见 [validation.md](../reports/validation.md)：910C 单卡（8× Ascend910 64GB 之一）、CANN 9.0.0、torch 2.10.0+cpu + torch_npu 2.10.0、triton 3.5.1、FlagGems 候选树 c107b31、pow.py before `6d919451…` / after `488c26ee…`；实际加载文件哈希见 `provenance-loaded-files.log`。

| 文件 | 内容 |
| --- | --- |
| `repro-before.log` / `repro-after.log` | issue 固定反例复现：before FAIL（231700/262144、max 22 ULP、探针 `0x3360fff2`、routing=通用 kernel）；after PASS（mismatch=0、探针 `0x33610000`、routing=平方 kernel）。退出码覆盖 pow 2 与 2.0、原生 sanity 门与路由判定。含 ULP 分布 JSON |
| `regression-before.log` / `regression-results-before.json` | 68 用例回归矩阵 before：strict 12 失败、informational 24，含每用例 gems/native 输出 SHA256 |
| `regression-after.log` / `regression-results-after.json` | 同矩阵 after：strict 0 失败（严格集 24/24）、44 PASS、24 informational（**22 个**输出 sha256 与 before 逐字节相同、**2 个 transpose** 哈希变化但元素级零新增错值）；routing 覆盖 pow/pow_ × exp=2/2.0/3。布局口径：slice/flip 用例经搬运/物化为连续张量（连续对照），设备端真非连续仅 transpose（单列） |
| `rmsnorm-before.log` / `rmsnorm-results-before.json` | RMSNorm 调用方逐阶段对比 before（显式 `--record` 模式采集）：square/mean/rsqrt 偏差量化，final BF16 碰巧一致 |
| `rmsnorm-after.log` / `rmsnorm-results-after.json` | 同对比 after（默认严格判定）：4 输入四阶段全部逐位一致，exit 0 |
| `negative-after.log` | 验收反误报自检（12-15 采集）：**7 场景**全过——注入编排（2.0-only：int 2 mismatch=0/max_ulp=0、float 2.0 恰 mismatch=1/max_ulp=1、失败原因仅指向 2.0；routing-missing：原因仅指向路由且数值保持逐位精确；stage=mean/final 被拒；record 模式放行）；第 8 场景 `offline-verdict-regressions` 于 12-16 verify 编排补入 |
| `harness-negative-2026-12-16.log` / `harness-offline-2026-12-16.log` | **8 个编排场景 / 21 个离线场景**原样导出自 `verify-2026-12-16-clean.json` 对应 stdout（测试提交 `38522a3`，非重采）：编排含 offline-verdict-regressions；离线含 RMSNorm 8 + repro 4 + routing 6 + in-place 3 判定负例 |
| `transpose-stride-analysis.json` / `transpose-stride-analysis.log` | 布局专项（评审第 2 轮升级：设备端构造视图 + stride 断言）：连续/转置/切片/flip 四布局 × 三树——全部布局**零新增错值**；转置修复后仍错 **261676/262144**（468 对齐、412 由错转对，预存缺陷 issue #29）；device-side slice 修复后完全正确（131072/131072）；flip 为连续副本（按连续对照报告） |
| `transpose-native.log` / `transpose-gems-before.log` / `transpose-gems-after.log` | 专项三阶段原始输出（含逐布局设备端 shape/stride/storage_offset 断言记录） |
| `bench-before.log` / `bench-results-before.json` | 稳态性能基线（两口径 wall+device、p50/p95、pow/mul/square/RMSNorm 四项） |
| `bench-after.log` / `bench-results-after.json` | 修复后同口径性能（两轮各自 native 单列） |
| `ttir-pow2-square-after.ttir` / `ttiradapter-pow2-square-after.ttadapter` | 修复后平方 kernel 编译产物：仅 `arith.mulf`，无 `__hmf_powf`（含 ttadapter 函数符号） |
| `ttir-pow3-generic-after.ttir` | exp=3 kernel 编译产物：仍 `__hmf_powf`（其他指数行为保留） |
| `rollback-check.log` | 补丁正向应用（→ after `488c26ee…` 与快照一致）与反向回滚（→ 逐字节恢复 pristine `6d919451…`）哈希闭环 |
| `provenance-loaded-files.log` | 实际加载文件哈希与环境：pow.py 两态、pointwise_dynamic.py 本地应用态（pointwise-5739）、torch/torch_npu/triton/CANN 版本、候选树未提交修复清单 |
| `cli-validate.log` / `cli-check.log` / `cli-plan.log` / `cli-apply.log` | 管理工具实测（validate/check/plan exit 0；apply exit 2 预期拒绝） |
| `verify-2026-12-16-clean.json` | flag-fixes verify：**6/6 命令** rc=0（repro/regression/rmsnorm-caller/harness-negative/harness-offline/bench），passed=true，干净树 source_dirty=false，**测试提交 `38522a3`**（provenance 见 JSON 内 source_commit） |
| `rmsnorm-results-2026-12-16.json` | RMSNorm 调用方逐阶段（12-16 找回自同轮临时输出，新格式含逐阶段 `bitwise_equal`，与 rmsnorm-caller stdout 同数据）；12-15 旧格式 `rmsnorm-results-after.json` 保留作历史，本轮结论以 verify 中 **16/16 严格判定** 为准 |

生成命令与工作目录见 tests/README.md；各 JSON 为脚本直接落盘产物，未手工编辑。
