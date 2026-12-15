| 配置 | 命中路径 | p50 ms/步 | p95 | fwd/bwd/opt p50 | queries/s | 显存 GB | Δms/步 vs native | 数值对齐（loss/emb/logits/参数更新） |
|---|---|---:|---:|---|---:|---:|---:|---|
| native | 全部 aclnn | 1326.6 | 1414.2 | 398.2/869.7/39.73 | 30.76 | 20.09 | — (—%) / vs FG基线 — (—%) | （native 基准） |
| native+AdamW fused | aclnnApplyAdamWV2 | 1287.8 | 1364.9 | 391.4/871.3/10.81 | 31.74 | 20.09 | -38.8 (-2.9%) / vs FG基线 -277.6 (-17.7%) | loss max_abs=0.00615 |
| native+trim(预裁剪) | aclnn；负例按组裁剪（预处理在计时前） | 1165.1 | 1260.4 | 391.9/725.8/39.8 | 34.35 | 17.0 | -161.5 (-12.2%) / vs FG基线 -400.3 (-25.6%) | loss max_abs=0.011455 |
| native+trim+AdamW fused | 裁剪 + ApplyAdamWV2 | 1134.9 | 4903.0 | 382.4/731.7/10.98 | 26.31 | 17.0 | -191.7 (-14.5%) / vs FG基线 -430.5 (-27.5%) | loss max_abs=0.008601 |
| native+trim(在线) | aclnn；合并/排序/裁剪/还原在计时窗内 | 1169.6 | 1257.6 | 388.3/727.0/41.02 | 34.4 | 17.0 | -157.0 (-11.8%) / vs FG基线 -395.8 (-25.3%) | loss max_abs=0.011456 |
| FlagGems基线 selective (BASE_TREE) | gelu=triton（BASE_TREE c107b31 干净树） | 1565.4 | 1669.9 | 521.4/987.6/39.91 | 26.09 | 20.09 | 238.8 (18.0%) / vs FG基线 0.0 (0.0%) | loss max_abs=0.008976 |
| FlagGems基线 selective+fused | gelu=triton + ApplyAdamWV2 | 1549.1 | 1670.5 | 529.9/992.3/11.68 | 26.38 | 20.09 | 222.5 (16.8%) / vs FG基线 -16.3 (-1.0%) | loss max_abs=0.009861 |
| FlagGems基线 selective+trim | gelu=triton + 预裁剪 | 1367.2 | 1482.3 | 489.6/828.1/39.81 | 29.44 | 17.0 | 40.6 (3.1%) / vs FG基线 -198.2 (-12.7%) | loss max_abs=0.013971 |
| FlagGems基线 selective+trim+fused | gelu=triton + 预裁剪 + ApplyAdamWV2 | 1337.7 | 1452.9 | 499.6/824.0/10.88 | 29.94 | 17.0 | 11.1 (0.8%) / vs FG基线 -227.7 (-14.5%) | loss max_abs=0.009636 |
| 候选源码 selective (CAND_TREE) | gelu=triton（CAND_TREE c107b31+wt diff） | 1558.5 | 1656.5 | 520.6/986.1/40.01 | 26.17 | 20.09 | 231.9 (17.5%) / vs FG基线 -6.9 (-0.4%) | loss max_abs=0.008977 |
| 候选源码 selective+fused | gelu=triton + ApplyAdamWV2 | 1536.0 | 1634.3 | 518.1/990.8/11.69 | 26.58 | 20.09 | 209.4 (15.8%) / vs FG基线 -29.4 (-1.9%) | loss max_abs=0.00986 |
| 候选源码 selective+trim | gelu=triton + 预裁剪 | 1368.1 | 1491.6 | 496.4/828.8/40.06 | 29.27 | 17.0 | 41.5 (3.1%) / vs FG基线 -197.3 (-12.6%) | loss max_abs=0.013971 |
| 候选源码 selective+trim+fused | gelu=triton + 预裁剪 + ApplyAdamWV2 | 1366.8 | 1485.7 | 516.0/829.2/12.05 | 29.35 | 17.0 | 40.2 (3.0%) / vs FG基线 -198.6 (-12.7%) | loss max_abs=0.009636 |
| FlagGems基线 selective+online |  | 1380.6 | 1502.7 | 511.2/829.7/41.09 | 28.97 | 17.0 | 54.0 (4.1%) / vs FG基线 -184.8 (-11.8%) | loss max_abs=0.013971 |
| FlagGems基线 selective+online+fused |  | 1364.6 | 1492.2 | 518.1/826.9/11.21 | 29.25 | 17.0 | 38.0 (2.9%) / vs FG基线 -200.8 (-12.8%) | loss max_abs=0.009637 |
| 候选源码 selective+online |  | 1391.9 | 1498.8 | 501.7/825.9/41.0 | 29.07 | 17.0 | 65.3 (4.9%) / vs FG基线 -173.5 (-11.1%) | loss max_abs=0.013972 |
| 候选源码 selective+online+fused |  | 1346.8 | 1469.2 | 499.2/824.2/11.0 | 29.78 | 17.0 | 20.2 (1.5%) / vs FG基线 -218.6 (-14.0%) | loss max_abs=0.009637 |
