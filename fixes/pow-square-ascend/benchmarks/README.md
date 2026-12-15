# 性能与精度

精度为本 fix 的验收主口径（issue 条件 2），性能为对照记录（非硬门槛，issue 条件 3）。两轮测量**各自 native 单列**，同步 wall 与 NPU event 双口径均已归档。

## 精度

- 验收：FP32 底数 exp=2/2.0 与 native 逐位一致（NaN 容忍同分类、零符号按位比较），覆盖 fp32 主用例、特殊值（±0/NaN/Inf/1e-40/1e-38/3e38）、slice/flip 非连续、in-place。修复前 strict 12 失败 → 修复后 0。
- 特化范围收窄到 float32 底数（评审收窄）；非 FP32 底数与其他指数的 24 个 informational 用例输出 sha256 修复前后逐字节相同（`regression-results-{before,after}.json`）。
- 转置专项：新增错值 0（`transpose-stride-analysis.json`），预存缺陷独立跟踪 issue #29。
- 数据见 [results/](../results/README.md)，机制与预存缺陷归因见 [diagnosis](../reports/diagnosis.md)。

## 性能（稳态 p50，200 次同步 wall + NPU event，30 次预热；完整两轮数据见 bench-results-*.json）

| 项 | before 轮 native | before 轮 gems | after 轮 native | after 轮 gems |
| --- | ---: | ---: | ---: | ---: |
| pow(x, 2.0) 单 op（wall） | 0.0436 ms | 0.1764 ms | 0.0439 ms | 0.1472 ms |
| pow(x, 2.0) 单 op（device） | 0.0324 ms | 0.1977 ms | 0.0365 ms | 0.1767 ms |
| x*x（mul.Tensor 对照，wall） | 0.0366 ms | 0.0358 ms | 0.0390 ms | 0.0353 ms |
| torch.square（unary 参照，wall） | 0.0428 ms | 0.1499 ms | 0.0388 ms | 0.1473 ms |
| RMSNorm 块（wall） | 0.1117 ms | 0.2750 ms | 0.1298 ms | 0.2744 ms |

- 两轮 native 波动 ~16%（本机其他卡负载），跨轮对比以各自 native 为参照。
- 剩余瓶颈为标量/unary pointwise 代码生成的既有开销：square_reference（纯乘法体 unary）与 mul_reference 的差距已归档（0.147 vs 0.035 ms wall）；与 problem29 记录的平台 pointwise 慢问题同源（host enqueue 114–131µs，docs/current-status.md 2026-12-08 行），不在本 fix 范围。
