# generated tables (build_report.py)

## 性能微基准（p50 ms，3 独立进程 × 30 样本/进程，中位）

| 算子 | native | gems_full | full/native | selective | sel/native | cand_full | cand/native |
|---|---:|---:|---:|---:|---:|---:|---:|
| gelu_fwd_none/float32 | 0.045 | 0.268 | 5.96 | 0.268 | 5.96 | 0.268 | 5.96 |
| gelu_fwd_tanh/float32 | 0.0442 | 0.1922 | 4.35 | 0.1824 | 4.13 | 0.1846 | 4.18 |
| gelu_fwd_bwd_none/float32 | 0.1672 | 0.6028 | 3.61 | 0.6027 | 3.6 | 0.6027 | 3.6 |
| cast_to/float32 | 0.0577 | 0.0563 | 0.98 | 0.0526 | 0.91 | 0.054 | 0.94 |
| pointwise_add/float32 | 0.0396 | 0.2057 | 5.19 | 0.036 | 0.91 | 0.1954 | 4.93 |
| mul_scalar/float32 | 0.0437 | 0.2054 | 4.7 | 0.0393 | 0.9 | 0.2021 | 4.62 |
| gelu_fwd_none/bfloat16 | 0.0583 | 0.2791 | 4.79 | 0.2791 | 4.79 | 0.2791 | 4.79 |
| gelu_fwd_tanh/bfloat16 | 0.0571 | 0.1852 | 3.24 | 0.1774 | 3.11 | 0.1785 | 3.13 |
| gelu_fwd_bwd_none/bfloat16 | 0.1661 | 0.6264 | 3.77 | 0.6264 | 3.77 | 0.6264 | 3.77 |
| cast_to/bfloat16 | 0.0559 | 0.055 | 0.98 | 0.055 | 0.98 | 0.0524 | 0.94 |
| pointwise_add/bfloat16 | 0.0405 | 0.2048 | 5.06 | 0.0394 | 0.97 | 0.1946 | 4.8 |
| mul_scalar/bfloat16 | 0.0445 | 0.2108 | 4.74 | 0.041 | 0.92 | 0.1969 | 4.42 |
| gelu_and_mul/bf16 | 0.0562 | 0.3538 | 6.3 | 0.2127 | 3.78 | 0.3404 | 6.06 |
| gelu_and_mul_fused/bf16 | 0.0543 | 0.2148 | 3.96 | 0.21 | 3.87 | 0.2054 | 3.78 |
| findmax/fp32 | 0.0484 | 0.2456 | 5.07 | 0.0474 | 0.98 | 0.237 | 4.9 |
| mm_transposed/fp32 | 0.2565 | 0.2565 | 1.0 | 0.2565 | 1.0 | 0.2566 | 1.0 |
| transpose_copy/fp32 | 0.053 | 0.0596 | 1.12 | 0.0528 | 1.0 | 0.0604 | 1.14 |
| sdpa_fwd/bf16 | 0.1201 | 0.1218 | 1.01 | 0.1218 | 1.01 | 0.1222 | 1.02 |

- ops with full/native >= 3.0: 13/18
- ops at near parity (<=1.10x): ['cast_to/bfloat16', 'cast_to/float32', 'mm_transposed/fp32', 'sdpa_fwd/bf16']
- candidate vs baseline max ratio deviation: mul_scalar/bfloat16 6.8%