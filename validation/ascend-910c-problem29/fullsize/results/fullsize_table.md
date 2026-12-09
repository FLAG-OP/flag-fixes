| 配置 | 命中路径 | p50 ms/步 | p95 | fwd/bwd/opt p50 | queries/s | 显存 GB | Δms/步 vs native | 数值对齐（loss/emb/logits/参数更新） |
|---|---|---:|---:|---|---:|---:|---:|---|
| native | 全部 aclnn | 1317.8 | 1711.0 | 391.8/872.8/39.92 | 30.05 | 20.09 | — (—%) / vs FG基线 — (—%) | （native 基准） |
| native+AdamW fused | aclnnApplyAdamWV2 | 1282.0 | 1693.8 | 389.7/869.3/11.05 | 30.89 | 20.09 | -35.8 (-2.7%) / vs FG基线 -285.6 (-18.2%) | loss max_abs=0.006149 |
| native+trim(预裁剪) | aclnn；负例按组裁剪（预处理在计时前） | 1150.6 | 1636.0 | 376.9/726.2/39.92 | 33.45 | 17.0 | -167.2 (-12.7%) / vs FG基线 -417.0 (-26.6%) | loss max_abs=0.011456 |
| native+trim+AdamW fused | 裁剪 + ApplyAdamWV2 | 1131.2 | 1554.5 | 381.8/724.2/11.36 | 34.32 | 17.0 | -186.6 (-14.2%) / vs FG基线 -436.4 (-27.8%) | loss max_abs=0.008602 |
| native+trim(在线) | aclnn；合并/排序/裁剪/还原在计时窗内 | 1218.2 | 1616.0 | 426.6/737.5/41.97 | 31.89 | 17.0 | -99.6 (-7.6%) / vs FG基线 -349.4 (-22.3%) | loss max_abs=0.011457 |
| FlagGems基线 selective (BASE_TREE) | gelu=triton（BASE_TREE c107b31 干净树） | 1567.6 | 2069.0 | 522.6/990.0/40.08 | 25.26 | 20.09 | 249.8 (19.0%) / vs FG基线 0.0 (0.0%) | loss max_abs=0.008977 |
| FlagGems基线 selective+fused | gelu=triton + ApplyAdamWV2 | 1534.1 | 1996.4 | 518.7/990.4/11.22 | 25.9 | 20.09 | 216.3 (16.4%) / vs FG基线 -33.5 (-2.1%) | loss max_abs=0.00986 |
| FlagGems基线 selective+trim | gelu=triton + 预裁剪 | 1384.2 | 1868.0 | 507.3/826.6/40.16 | 28.21 | 17.0 | 66.4 (5.0%) / vs FG基线 -183.4 (-11.7%) | loss max_abs=0.014025 |
| FlagGems基线 selective+trim+fused | gelu=triton + 预裁剪 + ApplyAdamWV2 | 1378.7 | 1821.8 | 509.7/839.7/11.59 | 28.49 | 17.0 | 60.9 (4.6%) / vs FG基线 -188.9 (-12.1%) | loss max_abs=0.009636 |
| 候选源码 selective (CAND_TREE) | gelu=triton（CAND_TREE c107b31+wt diff） | 1561.5 | 2017.7 | 531.5/988.0/39.89 | 25.34 | 20.09 | 243.7 (18.5%) / vs FG基线 -6.1 (-0.4%) | loss max_abs=0.008976 |
| 候选源码 selective+fused | gelu=triton + ApplyAdamWV2 | 1543.5 | 1986.0 | 533.4/991.2/12.23 | 25.61 | 20.09 | 225.7 (17.1%) / vs FG基线 -24.1 (-1.5%) | loss max_abs=0.009859 |
| 候选源码 selective+trim | gelu=triton + 预裁剪 | 1376.8 | 1844.8 | 505.9/824.6/39.89 | 28.28 | 17.0 | 59.0 (4.5%) / vs FG基线 -190.8 (-12.2%) | loss max_abs=0.014025 |
| 候选源码 selective+trim+fused | gelu=triton + 预裁剪 + ApplyAdamWV2 | 1344.9 | 1804.1 | 502.0/826.5/10.96 | 28.97 | 17.0 | 27.1 (2.1%) / vs FG基线 -222.7 (-14.2%) | loss max_abs=0.009636 |
