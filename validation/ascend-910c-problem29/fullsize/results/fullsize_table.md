| 配置 | 命中路径 | p50 ms/步 | p95 | fwd/bwd/opt p50 | queries/s | 显存 GB | Δms/步 vs native | 数值对齐（loss/emb/logits/参数更新） |
|---|---|---:|---:|---|---:|---:|---:|---|
| native | 全部 aclnn | 1318.2 | 1406.1 | 390.2/871.8/40.14 | 30.93 | 20.09 | — (—%) / vs FG基线 — (—%) | （native 基准） |
| native+AdamW fused | aclnnApplyAdamWV2 | 1283.8 | 1373.4 | 390.5/869.9/10.47 | 31.74 | 20.09 | -34.4 (-2.6%) / vs FG基线 -285.5 (-18.2%) | loss max_abs=0.006151 |
| native+trim(预裁剪) | aclnn；负例按组裁剪（预处理在计时前） | 1147.2 | 1241.6 | 369.3/725.7/40.0 | 35.02 | 17.0 | -171.0 (-13.0%) / vs FG基线 -422.1 (-26.9%) | loss max_abs=0.011455 |
| native+trim+AdamW fused | 裁剪 + ApplyAdamWV2 | 1145.6 | 1228.9 | 386.2/730.5/14.0 | 35.02 | 17.0 | -172.6 (-13.1%) / vs FG基线 -423.7 (-27.0%) | loss max_abs=0.008602 |
| native+trim(在线) | aclnn；合并/排序/裁剪/还原在计时窗内 | 1196.9 | 1300.7 | 405.8/736.2/41.02 | 33.42 | 17.0 | -121.3 (-9.2%) / vs FG基线 -372.4 (-23.7%) | loss max_abs=0.011456 |
| FlagGems基线 selective (BASE_TREE) | gelu=triton（BASE_TREE c107b31 干净树） | 1569.3 | 1661.1 | 521.8/992.4/39.75 | 26.02 | 20.09 | 251.1 (19.0%) / vs FG基线 0.0 (0.0%) | loss max_abs=0.008976 |
| FlagGems基线 selective+fused | gelu=triton + ApplyAdamWV2 | 1529.8 | 1629.5 | 518.9/986.8/11.06 | 26.67 | 20.09 | 211.6 (16.1%) / vs FG基线 -39.5 (-2.5%) | loss max_abs=0.00986 |
| FlagGems基线 selective+trim | gelu=triton + 预裁剪 | 1370.8 | 1486.8 | 496.0/826.1/39.74 | 29.26 | 17.0 | 52.6 (4.0%) / vs FG基线 -198.5 (-12.6%) | loss max_abs=0.013971 |
| FlagGems基线 selective+trim+fused | gelu=triton + 预裁剪 + ApplyAdamWV2 | 1347.0 | 1481.8 | 497.8/828.4/11.5 | 29.76 | 17.0 | 28.8 (2.2%) / vs FG基线 -222.3 (-14.2%) | loss max_abs=0.009636 |
| 候选源码 selective (CAND_TREE) | gelu=triton（CAND_TREE c107b31+wt diff） | 1559.4 | 1655.9 | 514.7/985.7/40.44 | 26.23 | 20.09 | 241.2 (18.3%) / vs FG基线 -9.9 (-0.6%) | loss max_abs=0.008977 |
| 候选源码 selective+fused | gelu=triton + ApplyAdamWV2 | 1539.9 | 1634.1 | 525.1/989.5/11.32 | 26.51 | 20.09 | 221.7 (16.8%) / vs FG基线 -29.4 (-1.9%) | loss max_abs=0.00986 |
| 候选源码 selective+trim | gelu=triton + 预裁剪 | 1380.9 | 1504.6 | 501.1/829.6/39.72 | 28.95 | 17.0 | 62.7 (4.8%) / vs FG基线 -188.4 (-12.0%) | loss max_abs=0.013972 |
| 候选源码 selective+trim+fused | gelu=triton + 预裁剪 + ApplyAdamWV2 | 1374.6 | 1507.8 | 499.0/837.4/12.44 | 28.76 | 17.0 | 56.4 (4.3%) / vs FG基线 -194.7 (-12.4%) | loss max_abs=0.009635 |
