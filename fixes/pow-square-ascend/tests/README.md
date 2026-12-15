# 验证入口

所有脚本均在 **两阶段子进程隔离** 下运行（native 阶段从不 import flag_gems，避免 `only_enable` 污染全局 aten 注册导致假对照），依赖 torch/torch_npu + 910C 设备，工作目录任意（driver 自管临时文件），验收判定如下；缺设备时脚本无法运行，按 not-run 记录，不记为通过。

| 脚本 | 层级 | 修复前预期 | 修复后预期 | 超时 |
| --- | --- | --- | --- | --- |
| `repro_pow_square.py` | repro | exit 1（88.4% 偏差、max 22 ULP，复现成立）+ routing 显示通用 kernel | exit 0（mismatch=0、探针 `0x33610000`）+ routing 显示平方 kernel | 1800s |
| `test_pow_square_regression.py` | regression | exit 1（strict 10 失败） | exit 0（strict 0 失败；11 例 informational DIVERGES 为预存，见 diagnosis） | 3600s |
| `test_pow_square_rmsnorm.py` | e2e（调用方） | exit 0，square/mean/rsqrt 层记录偏差 | exit 0，四阶段全部逐位一致 | 1800s |
| `bench_pow_square.py` | benchmark | exit 0（记录基线耗时） | exit 0（记录修复后耗时，非硬门槛） | 1800s |

环境变量：`REGRESSION_JSON` / `RMSNORM_JSON` / `BENCH_JSON` 控制 JSON 落盘路径（默认当前目录）；`FLAG_FIXES_COMMAND_TIMEOUT` 被 driver 尊重并折算子进程预算。

运行方式（目标树应用 patch 后）：

```bash
PYTHONPATH=/path/to/FlagGems/src python3 tests/repro_pow_square.py
PYTHONPATH=/path/to/FlagGems/src python3 tests/test_pow_square_regression.py
```

或通过管理工具：`flag-fixes --root <repo> verify pow-square-ascend --target <FlagGems源码根> --python <解释器>`。

输入与数据来源：确定性合成输入（seed 30/1/2/3，BF16→FP32），issue 固定反例在展开索引 2331 嵌入原始样例 `-0.0002288818359375`；原始封存张量未使用（本机无交接目录），已在 fix.yaml notes 声明。
