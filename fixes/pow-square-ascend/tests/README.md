# 验证入口

判定逻辑集中在共享模块 `harness_verdict.py`（repro_verdict / rmsnorm_verdict / routing_verdict / inplace_verdict 纯函数，CPU 可回归）；设备 harness 与离线负例共用同一判定，防止设备脚本与负例漂移。

所有对比类脚本均在 **两阶段子进程隔离** 下运行（native 阶段从不 import flag_gems，避免 `only_enable` 污染全局 aten 注册导致假对照），依赖 torch/torch_npu + 910C 设备；缺设备时脚本无法运行，按 not-run 记录，不记为通过。

| 脚本 | 层级 | 修复前预期 | 修复后预期 | 超时 |
| --- | --- | --- | --- | --- |
| `repro_pow_square.py` | repro | exit 1（88.4% 偏差、max 22 ULP，复现成立）+ routing=通用 kernel | exit 0（mismatch=0、探针 `0x33610000`）+ routing=平方 kernel；退出码含 pow 2 与 2.0、原生 sanity、路由判定 | 1800s |
| `test_pow_square_regression.py` | regression | exit 1（strict 12 失败） | exit 0（strict 0，严格集 24/24；24 informational DIVERGES 为预存——22 个输出 sha256 与 before 逐字节相同、2 个 transpose 哈希变化但零新增错值） | 3600s |
| `test_pow_square_rmsnorm.py` | e2e（调用方） | exit 0 仅在 `--record` 模式（默认严格判定 exit 1） | exit 0（默认严格：四输入四阶段全部逐位一致） | 1800s |
| `test_pow_square_negative.py` | regression（harness 自检） | — | exit 0（8 场景：注入编排 + 离线判定回归，全部按预期拒绝/放行；2.0-only 场景附加断言——int 2 mismatch=0/max_ulp=0、float 2.0 mismatch=1/max_ulp=1、失败原因仅指向 2.0） | 3600s |
| `test_harness_verdict_offline.py` | regression（判定函数离线回归，CPU 无需 NPU） | — | exit 0（21 场景：RMSNorm 缺整组/两侧空/缺阶段/形状/dtype/位级、repro 仅坏 2.0 或仅坏整数 2 的原因指向、路由缺失/泄漏/空列表/走错内核、in-place 返回新对象/缺字段） | 600s |
| `bench_pow_square.py` | benchmark | exit 0（记录基线） | exit 0（记录修复后；非硬门槛） | 2400s |
| `transpose_stride_analysis.py` | 诊断（issue #29 取证 + #26 回归边界） | — | `--analyze` 报告四布局（设备端构造视图 + stride 断言）零新增错值、逐布局仍错数/修复数/输出哈希变化；转置仍错数与预存缺陷归 issue #29 | 900s |

注入/记录模式（harness 自检，不改 flag_gems）：

- `repro_pow_square.py --inject {2.0-only,routing-missing}`：观察层注入（1 ULP 扰动 / 路由观测缺失），判定层必须拒绝（exit 1）。
- `test_pow_square_rmsnorm.py --inject stage={square,mean,rsqrt,final}`：扰动 FlagGems 侧对应阶段输出（经环境变量转发到 gems 子进程），严格判定必须拒绝；`--record` 显式记录模式 exit 0（仅采集，verify 不使用）。
- `test_pow_square_negative.py`：编排上述场景断言拒绝接线正确。

环境变量：`REGRESSION_JSON` / `RMSNORM_JSON` / `BENCH_JSON` 控制 JSON 落盘路径（默认写临时目录并打印路径，避免污染 fix 目录）；`FLAG_FIXES_COMMAND_TIMEOUT` 被 driver 尊重并折算子进程预算。

运行方式（目标树应用 patch 后）：

```bash
PYTHONPATH=/path/to/FlagGems/src python3 tests/repro_pow_square.py
PYTHONPATH=/path/to/FlagGems/src python3 tests/test_pow_square_regression.py
```

或通过管理工具：`flag-fixes --root <repo> verify pow-square-ascend --target <FlagGems源码根> --python <解释器>`。

输入与数据来源：确定性合成输入（seed 30/1/2/3，BF16→FP32），issue 固定反例在展开索引 2331 嵌入原始样例 `-0.0002288818359375`；原始封存张量未使用（本机无交接目录），已在 fix.yaml notes 声明。
