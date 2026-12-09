| 配置 | 命中路径 | p50 ms/步 | p95 | fwd/bwd/opt p50 | queries/s | 显存 GB | Δms/步 vs native | 数值对齐（loss/emb/logits/参数更新） |
|---|---|---:|---:|---|---:|---:|---:|---|
| native | 全部 aclnn（无 FlagGems） | 1316.6 | 1750.7 | 393.3/871.4/39.69 | 29.99 | 20.09 | — (—%) | （native 基准） |
| gems_full | pointwise=triton；首错 SPLIT_K(linear_backward autotune) | —（首错退出） | — | — | — | — | — | 首错：KeyError: 'Keyword argument SPLIT_K was specified but unrecognised' |
| gems_selective | gelu 族=triton，其余 aclnn | 1568.6 | 2031.3 | 521.0/992.0/39.76 | 25.32 | 20.09 | 252.0 (19.1%) | loss max_abs=0.008977 |
| native+AdamW fused | aclnnApplyAdamWV2 | 1293.5 | 1694.2 | 396.9/871.4/11.0 | 30.67 | 20.09 | -23.1 (-1.8%) | loss max_abs=0.00615 |
| native+neg-regroup(trim) | aclnn；负例按组裁剪输入 | 1144.7 | 1567.7 | 378.0/720.4/39.77 | 33.89 | 17.0 | -171.9 (-13.1%) | loss max_abs=0.011455 |
| gems_selective+AdamW fused | gelu=triton + ApplyAdamWV2 | 1534.7 | 1991.3 | 521.1/988.6/10.93 | 25.94 | 20.09 | 218.1 (16.6%) | loss max_abs=0.00986 |
| native+trim+AdamW fused | 裁剪输入 + ApplyAdamWV2 | 1118.7 | 1563.9 | 368.9/727.4/10.67 | 34.77 | 17.0 | -197.9 (-15.0%) | loss max_abs=0.008602 |
| gems_selective+trim+AdamW fused | gelu=triton + 裁剪 + ApplyAdamWV2 | 1393.2 | 1817.5 | 512.9/832.2/13.32 | 28.08 | 17.0 | 76.6 (5.8%) | loss max_abs=0.009636 |
