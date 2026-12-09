| 配置 | 命中路径 | p50 ms/步 | p95 | fwd/bwd/opt p50 | queries/s | 显存 GB | Δms/步 vs native | 数值对齐（loss/emb/logits/参数更新） |
|---|---|---:|---:|---|---:|---:|---:|---|
| native | 全部 aclnn（无 FlagGems） | 1315.7 | 1403.0 | 389.8/870.9/40.83 | 7.6 | 20.09 | — (—%) | （native 基准） |
| gems_full | pointwise=triton；首错 SPLIT_K(linear_backward autotune) | —（首错退出） | — | — | — | — | — | 首错：KeyError: 'Keyword argument SPLIT_K was specified but unrecognised' |
| gems_selective | gelu 族=triton，其余 aclnn | 1561.4 | 1663.2 | 515.9/990.0/40.2 | 6.4 | 20.09 | 245.7 (18.7%) | loss max_abs=0.109375 |
| native+AdamW fused | aclnnApplyAdamWV2 | 1290.6 | 1369.9 | 395.4/871.1/10.68 | 7.7 | 20.09 | -25.1 (-1.9%) | loss max_abs=0.125; 参数更新 max_abs=0.0（word_embeddings/weight） |
| native+neg-regroup(trim) | aclnn；负例按组裁剪输入 | 1010.5 | 1087.0 | 347.2/608.3/40.02 | 9.9 | 13.36 | -305.2 (-23.2%) | loss max_abs=0.078125; 参数更新 max_abs=0.0（word_embeddings/weight） |
| gems_selective+AdamW fused | gelu=triton + ApplyAdamWV2 | 1537.9 | 1640.2 | 518.8/993.2/10.75 | 6.5 | 20.09 | 222.2 (16.9%) | loss max_abs=0.109375 |
| native+trim+AdamW fused | 裁剪输入 + ApplyAdamWV2 | 986.0 | 1080.0 | 344.2/613.9/10.69 | 10.1 | 13.36 | -329.7 (-25.1%) | loss max_abs=0.21875; 参数更新 max_abs=0.0（word_embeddings/weight） |
| gems_selective+trim+AdamW fused | gelu=triton + 裁剪 + ApplyAdamWV2 | 1167.4 | 1286.7 | 450.7/686.5/10.71 | 8.6 | 13.36 | -148.3 (-11.3%) | loss max_abs=0.171875 |
