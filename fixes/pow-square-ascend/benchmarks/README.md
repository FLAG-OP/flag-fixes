# 性能与精度

精度为本 fix 的验收主口径（issue 条件 2），性能为对照记录（非硬门槛，issue 条件 3）。

## 精度

- 验收：FP32 exp=2/2.0 与 native 逐位一致（NaN 容忍同分类、零符号按位比较），覆盖 6 dtype × exp 2/2.0、控制指数、特殊值（±0/NaN/Inf/1e-40/1e-38/3e38）、slice/flip 非连续、in-place。修复前 strict 10 失败 → 修复后 0。
- 非目标指数行为保持：9 例预存偏差 diff_bytes 修复前后逐字节相同。
- 数据见 [results/](../results/README.md)，机制与预存缺陷归因见 [diagnosis](../reports/diagnosis.md)。

## 性能（稳态 p50，200 次同步计时，warmup 30）

| 项 | native | gems before | gems after | 备注 |
| --- | ---: | ---: | ---: | --- |
| pow(x, 2.0) 单 op | 0.039 ms | 0.166 ms | 0.157 ms | 平方 kernel device 时间 0.188→0.157 ms |
| x*x（mul.Tensor 对照） | 0.036 ms | 0.043 ms | 0.037 ms | tensor-tensor 代码生成，作下界参照 |
| RMSNorm 块（pow→mean→rsqrt→mul→BF16） | 0.140 ms | 0.335 ms | 0.312 ms | 仅 pow 走 FlagGems |

剩余瓶颈为标量/unary pointwise 代码生成的既有开销：上游 unary `torch.square`（纯乘法体）device ~0.145 ms、mul 0.034 ms；与 problem29 记录的平台 pointwise 慢问题同源（host enqueue 114–131µs，docs/current-status.md 2026-12-08 行），不在本 fix 范围。
