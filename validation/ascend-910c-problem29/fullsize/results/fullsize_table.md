| 配置 | 命中路径 | p50 ms/步 | p95 | fwd/bwd/opt p50 | queries/s | 显存 GB | Δms/步 vs native | 数值对齐（loss/emb/logits/参数更新） |
|---|---|---:|---:|---|---:|---:|---:|---|
| native | 全部 aclnn | 1311.7 | 1729.0 | 385.9/873.4/40.22 | 30.15 | 20.09 | — (—%) / vs FG基线 — (—%) | （native 基准） |
| native+AdamW fused | aclnnApplyAdamWV2 | 1285.4 | 1680.8 | 389.6/871.3/10.72 | 30.82 | 20.09 | -26.3 (-2.0%) / vs FG基线 -274.2 (-17.6%) | loss max_abs=0.00615; emb max_abs=0.003112815; logits max_abs=0.033805847 |
| native+trim(预裁剪) | aclnn；负例按组裁剪（预处理在计时前） | 1146.3 | 1584.0 | 371.9/724.5/39.8 | 33.82 | 17.0 | -165.4 (-12.6%) / vs FG基线 -413.3 (-26.5%) | loss max_abs=0.011455; emb max_abs=0.005362809; logits max_abs=0.103348732 |
| native+trim+AdamW fused | 裁剪 + ApplyAdamWV2 | 1137.8 | 1595.9 | 381.4/729.5/11.14 | 34.09 | 17.0 | -173.9 (-13.3%) / vs FG基线 -421.8 (-27.0%) | loss max_abs=0.008602; emb max_abs=0.005739918; logits max_abs=0.077558517 |
| native+trim(在线) | aclnn；合并/排序/裁剪/还原在计时窗内 | 1159.9 | 1591.0 | 388.7/722.0/41.12 | 33.55 | 17.0 | -151.8 (-11.6%) / vs FG基线 -399.7 (-25.6%) | loss max_abs=0.011456; emb max_abs=0.005362809; logits max_abs=0.103348732 |
| FlagGems基线 selective (BASE_TREE) | gelu=triton（BASE_TREE c107b31 干净树） | 1559.6 | 1983.5 | 520.3/986.5/39.6 | 25.57 | 20.09 | 247.9 (18.9%) / vs FG基线 0.0 (0.0%) | loss max_abs=0.008977; emb max_abs=0.006587029; logits max_abs=0.097249985 |
| FlagGems基线 selective+fused | gelu=triton + ApplyAdamWV2 | 1531.6 | 1962.4 | 515.1/988.6/11.0 | 26.04 | 20.09 | 219.9 (16.8%) / vs FG基线 -28.0 (-1.8%) | loss max_abs=0.009862; emb max_abs=0.006071816; logits max_abs=0.092395782 |
| FlagGems基线 selective+trim | gelu=triton + 预裁剪 | 1381.1 | 1845.5 | 495.6/827.4/39.97 | 28.34 | 17.0 | 69.4 (5.3%) / vs FG基线 -178.5 (-11.4%) | loss max_abs=0.014024; emb max_abs=0.006966852; logits max_abs=0.100363731 |
| FlagGems基线 selective+trim+fused | gelu=triton + 预裁剪 + ApplyAdamWV2 | 1338.1 | 1800.6 | 492.7/823.3/10.81 | 29.16 | 17.0 | 26.4 (2.0%) / vs FG基线 -221.5 (-14.2%) | loss max_abs=0.009637; emb max_abs=0.006351393; logits max_abs=0.075963974 |
| 候选源码 selective (CAND_TREE) | gelu=triton（CAND_TREE c107b31+wt diff） | 1559.7 | 2025.5 | 518.5/988.0/39.79 | 25.52 | 20.09 | 248.0 (18.9%) / vs FG基线 0.1 (0.0%) | loss max_abs=0.008977; emb max_abs=0.006587029; logits max_abs=0.097249985 |
| 候选源码 selective+fused | gelu=triton + ApplyAdamWV2 | 1536.3 | 2046.9 | 521.9/990.7/11.02 | 25.83 | 20.09 | 224.6 (17.1%) / vs FG基线 -23.3 (-1.5%) | loss max_abs=0.009861; emb max_abs=0.006071816; logits max_abs=0.092395782 |
| 候选源码 selective+trim | gelu=triton + 预裁剪 | 1367.2 | 1874.5 | 499.1/828.6/40.23 | 28.35 | 17.0 | 55.5 (4.2%) / vs FG基线 -192.4 (-12.3%) | loss max_abs=0.014024; emb max_abs=0.006966852; logits max_abs=0.100363731 |
| 候选源码 selective+trim+fused | gelu=triton + 预裁剪 + ApplyAdamWV2 | 1332.3 | 1801.5 | 492.2/825.7/10.74 | 29.18 | 17.0 | 20.6 (1.6%) / vs FG基线 -227.3 (-14.6%) | loss max_abs=0.009636; emb max_abs=0.006351393; logits max_abs=0.075963974 |
