# 2026-12-02 重建环境后的 issue #9 复核：固定权重 / optimizer replay / 六步轨迹

**状态：未完成。Issue #9 保持 open；本目录不是部署验收，也不是 problem29 已解决的声明。**

本批在重建的真实对象上重跑数值拆分。它与 2026-11-17 批次**不可直接混算**：旧批的数据集是按
THUIR/T2Ranking 发布件重建的 200,372 行制品，本批使用公开
`sentence-transformers/t2ranking` 的 `triplet-15`（11 个 parquet shard，1,155.74 MB），
且旧批使用卡 1/2，本批使用卡 5。绝对毫秒数、旧批的 -16.8% 组合收益都不能搬到本批。

## 0. 对象、环境与设备

- 模型：`/flagos-retrieval-models/bge-m3/bge-m3`，`pytorch_model.bin` sha256
  `b5e0ce3470abf5ef3831aa1bd5553b486803e83251590ab7ff35a117cf6aad38`（与历史记录一致）；
  567.8M 参数、391 个可训练张量（本批 capture 中 389 个有梯度）。
- 数据：`/flagos-retrieval-datasets/t2ranking/t2ranking/triplet-15`，11 个 shard，
  1,155.74 MB；shard 0 sha256 `4d92878e…`。`bge_m3.yaml` 的 batch 10 × accum 4。
- 源码：`FlagScale-stock` = `729ae45` tarball（`train_retrieval.py` `53a5b8a8…`、
  `flaggems.py` `cff9890b…`）；`FlagScale` = stock + selective-enable + adamw-fused
  （`7444a914…`、`725d26f9…`）；`FlagGems` = `4e08b44e`（`gelu.py` `6c53c738…`）；
  `FlagGems-fixed` = + `gelu-kunlunxin-pow`（`gelu.py` `e9c72e11…`）。
- 环境：Python 3.10.18、torch 2.9.0+cu129、flag_gems 5.0.0、transformers 4.57.6、
  datasets 4.0.0、triton 3.0.0+f69a5406、flagcx 0.13.0、P800 103.08 GB；
  完整记录见 `round-2026-12-02/env_record.json`。
- 设备：8 张卡中仅 3、4、5、6 可用。2026-12-02 的 tiny matmul 健康检查（300 次
  2048×2048 bf16 matmul，`timeout -k 5 45`）中，卡 0、1 在 `device GPU initialised` 后
  无进展，卡 2 报 `free(): corrupted unsorted chunks` 后挂起，卡 7 通过分配与首次 sync
  但在 matmul 循环内挂起；四张卡均以 SIGKILL 结束（exit 137，日志
  `logs/numerics-2026-12-02/health-card{0,1,2,7}.log`）。dmesg 同时记录
  `KL_XID_KERNEL_EXCEPTION`。本批全部单卡运行在卡 5（`CUDA_VISIBLE_DEVICES=5`）；
  双卡 collective 探针使用卡 3、4，并固定 `XPU_EVENT_KL3_ENABLE=0`（见 §5）。

## 1. 固定权重、固定输入：G/M/O 隔离（`numerics_fixed_step.py`）

同一 checkpoint、同一 token 流、同一 dropout seed（42000+batch），只做一次 forward+backward，
不更新。比较 loss、logits、三类 embedding 和 391 个参数的 clip 前/后梯度。判据
`criteria_fixed_v1.json` 在运行前固定（owner 尚未签收；下表的 PASS/FAIL 是对 v1 的判定，
不是正式验收）。7 个 micro-batch：0、1、2、3、5、23、56（覆盖短/中/满长度）。

| 配置 | loss max rel | logits l2 rel | anchors | positives | negatives | grad_pre max l2_rel | grad cos min | grad_post max l2_rel | v1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| N native | — | — | — | — | — | — | — | — | 参考 |
| M gemm | 0.019783 | 0.002970 | 0.000000 | 0.011686 | 0.011896 | 2.245704 | 0.653920 | 1.990684 | **FAIL** |
| O opt | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 1.000000 | 0.000000 | **PASS** |
| G gelu | 0.015482 | 0.003204 | 0.007719 | 0.012485 | 0.010086 | 3.375646 | 0.794582 | 2.324216 | **FAIL** |
| A all | 0.011988 | 0.003118 | 0.007719 | 0.012393 | 0.010841 | 6.432929 | 0.190956 | 3.073208 | **FAIL** |
| G+M gelu_gemm | 0.011988 | 0.003118 | 0.007719 | 0.012393 | 0.010841 | 6.432929 | 0.190956 | 3.073208 | **FAIL** |

读数：

- **O 逐位一致**：loss、logits、embedding、clip 前后梯度全部 0.000000，cosine 1.000000。
  固定权重阶段不执行 optimizer.step，所以这只证明 fused 开关没有改变前向/反向；optimizer
  自身的误差必须由 §2 的 replay 回答。
- **G/M/A/G+M 的前向在判据内**（loss 最大 1.9783%，logits 最大 0.3204%，embedding 最大
  1.2485%），但**梯度判据全部失败**：`grad_tensor_l2_rel_max` 上限 0.10，实测 2.245704–
  6.432929；flattened cosine 下限 0.99，实测 0.190956–0.794582。每个失败配置有 30 个
  batch-rule 失败：4 条梯度规则 × 7 个 batch（28）+ clip 后 small-abs 规则 × 2 个 batch（2）。
- **A 与 G+M 逐位相同**：两者都不执行 optimizer.step，fused 开关不应影响结果；两个独立
  进程给出相同数值，说明固定权重链路是确定性的，差异来自 GELU/GEMM 内核而不是随机性。
- clip 前 `grad_pre_small_abs_norm_max` 全部通过（最大 0.001551 < 0.01），所以相对误差失败
  不是小范数张量的放大；失败发生在 ||g|| ≥ 0.01 的张量上。clip 后
  `grad_post_small_abs_norm_max` 在 2 个 batch 超限（最大 0.019292 > 0.01），即裁剪后仍有
  小范数张量的绝对误差超限。

判据在 `scripts/criteria_fixed_v1.json`。仓库内 `results/numerics-2026-12-02/compare/native_vs_*.json`
是**紧凑判定件**（逐 batch 规则值 + verdicts；`"compact"` 字段注明逐张量行已省略，单个文件
60–72 KB）。验收清单声明预期 batch 集合 `{0,1,2,3,5,23,56}` 与 14 条冻结规则，并要求
`batches`/`verdicts` 一一对应、每个 batch 规则完整；缺 batch、空规则、重复索引或 batch 与
顶层规则不一致都不会判 PASS。逐张量原始张量在 `fixed/<配置>/batch_*.pt`，每个配置约
15 GiB，**没有入库**。
两条复现路径分开写：

```bash
# 1) CPU、只用仓库归档的紧凑 JSON，复算总判定（不需要原始张量）
cd validation/kunlunxin-p800-real-bge-m3
python3 scripts/numerics_accept.py --manifest results/numerics-2026-12-02/acceptance_manifest.json \
  --out /tmp/verdict.json
# exit 1 = 固定权重梯度判定 FAIL；具体 batch/rule 在 verdict 的 notes 里
```

```bash
# 2) P800：原始张量在运行机 /workspace/evidence/results-clean/numerics-2026-12-02/fixed/<配置>/batch_*.pt；
#    若已丢失，用同配置重跑（卡 5，每配置约 82–168 s）后再做逐张量比较
cd /workspace/evidence
bash run_numerics_v3.sh fixed 5 native gemm
python3 numerics_compare_fixed.py --ref results-clean/numerics-2026-12-02/fixed/native \
  --tgt results-clean/numerics-2026-12-02/fixed/gemm --criteria criteria_fixed_v1.json \
  --out /tmp/full.json          # 省略 --compact 保留逐张量行
# comparison_complete=true 且 exit 1 -> 比较已完成，梯度确实超限
# comparison_complete=false 且 exit 2 -> batch_*.pt 缺失/不可读，errors 里是 FileNotFoundError，
#                                        表示比较没有完成，不能读成“梯度超限”
```

## 2. 固定梯度 optimizer replay（`optimizer_replay.py`）

从 native 训练的前 6 步抓取**真实 clip 后梯度**、每步 lr 和 native 自己的参数/一阶/二阶矩/
step counter；把同一梯度序列交给设备上的 stock 与 fused AdamW，再与两个 CPU fp64 参考比较：
R1 = 纯 fp64 recurrence；R2 = fp64 运算、每步后把 p/m/v 舍入到 bf16（理想 bf16 存储）。
输入都先转成设备实际消费的 bf16 值。判据 `criteria_replay_v1.json` 在运行前固定。
本节数字是用修正后的差值公式重算的：分母统一取 R2 参考范数，设备与参考两侧都检查 NaN/Inf；
上一版分母取设备范数且只检查参考侧，已作废。

抓取：6 步、389/391 个张量有梯度（`backbone.pooler.dense.weight/bias` 无梯度），
capture 15.8 GiB；六步 loss 与 native 轨迹的 step mean 完全一致（1.257288、0.919495、
0.656982、0.590765、0.715167、0.812805）。设备 replay 的 stock 实现在**每一步**都与
capture 的参数摘要逐位相同（faithfulness）。

| 步 | lr | stock==capture | stock vs R2 l2_rel max | fused vs R2 l2_rel max | R2 vs R1 l2_rel max | update norm R1 / R2 |
|---:|---:|---|---:|---:|---:|---:|
| 1 | 1e-7 | true | 5.664e-09 | 2.012e-11 | 1.064e-05 | 1.736e-03 / 5.182e-05 |
| 2 | 2e-7 | true | 1.629e-07 | 5.611e-09 | 2.287e-05 | 2.477e-03 / 1.080e-04 |
| 3 | 3e-7 | true | 1.629e-07 | 2.450e-08 | 3.808e-05 | 3.064e-03 / 1.815e-04 |
| 4 | 4e-7 | true | 3.597e-07 | 2.450e-08 | 5.652e-05 | 3.580e-03 / 2.164e-04 |
| 5 | 5e-7 | true | 1.138e-06 | 3.235e-08 | 7.777e-05 | 4.083e-03 / 2.506e-04 |
| 6 | 6e-7 | true | 1.877e-06 | 4.476e-08 | 9.901e-05 | 4.561e-03 / 3.205e-04 |

读数：

- 差值统一用 **R2 参考范数**作分母；设备与参考两侧的参数、一阶矩、二阶矩都检查非有限值，
  任一 NaN/Inf 计入 `nonfinite` 并置数值字段为空；参考范数为零的张量按绝对差单独判定
  （`zero_ref_mismatch`），不会被丢弃。验收同时检查 `stock_replay_equals_capture`、逐步
  `step_counters_equal`、无梯度参数的 `state_present_param0=[False,False,True,True,True]`、
  以及非零动量续跑每一步是否复现 capture 的参数摘要。
- 判据上限 `param_l2_rel_vs_reference_max = 0.01`；stock 最大 1.877e-06、fused 最大
  4.476e-08，均远低于上限。`step_counters_equal` 六步全 true，无非有限项。
- **R2 vs R1 的 1e-5–1e-4 是 bf16 存储效应，不是实现误差**：R1 的理想更新范数到第 6 步为
  4.561e-03，而 R2 只保留 3.205e-04——绝大多数逐元素更新小于 bf16 ULP，被舍入掉。设备
  实现与 R2（实际 bf16 训练的参考）比较，因此这个差距没有被算进 stock/fused 的误差。
- fused vs R2 比 stock vs R2 更小（2e-11–4.5e-8），与 fused 内核保留 fp32 中间量、最后
  一次舍入的实现一致；两者都通过判据。
- 无梯度参数用例：stock 与 fused 都在前两步保持参数不变，第 3 步首次更新，step counter
  为 3/5，状态只在首次有梯度时创建——`no_grad_param_untouched` 通过。
- 非零动量续跑：从 capture 的第 3 步后 m/v 重启，跑第 4–6 步，stock vs fused 最大
  1.877e-06，且每一步的参数摘要都与 capture 相同（`stock_params_equal_capture` 3/3）；
  capture 只在第 3 步后保存 m/v，后续步的 native m 未抓取，因此
  `captured_native_m_equals_stock_m` 记为“未抓取”（None），不是 false。
- `optimizer_replay.py --selftest`：fp64 参考与 torch fp64 AdamW 的 param/m/v 相对差
  1.85e-18 / 1.15e-16 / 8.56e-17；None-grad 跳过语义与 torch 一致（param 2.17e-19）。

按 `criteria_replay_v1.json`：**PASS**（owner 未签收，不是正式验收）。

## 3. 六步自由训练轨迹（`numerics_trajectory.py`）

同一初始权重、同一 seed、同一 loader；每个 micro-batch 在**实际消费时**记录 query/positive/
negative 的 token ids、attention mask、顺序与 padded length 的指纹。六配置的初始参数
`74fb309b3eeac427`、24 个 micro-batch 的总指纹 `dcedb664106e6b4b` 完全一致；`optimizer_impl`
记录的是实际执行的 `fused`，不是 `auto` 字符串。同 seed 的 native 复跑（`native_r2`，独立
进程、卡 3）在 6 步上的 loss、param、grad、optimizer state 摘要与 native **逐项相同**
（噪声底为 0），最终参数逐张量比较也为 0（`trajectory/final_compare.json`）。

| 配置 | fused 实际 | loss max rel | final param l2_rel | final max_abs | 输入指纹 |
|---|---|---:|---:|---:|---|
| N native | false | — | — | — | dcedb664106e6b4b |
| M gemm | false | 0.006073 | 0.000011 | 0.000004 | 同 |
| O opt | true | 0.005214 | 0.000009 | 0.000003 | 同 |
| G gelu | false | 0.006300 | 0.000008 | 0.000004 | 同 |
| A all | true | 0.006983 | 0.000012 | 0.000004 | 同 |
| G+M gelu_gemm | false | 0.005309 | 0.000009 | 0.000004 | 同 |

**不要把 final param 的 1e-5 当作强证据**：6 步的 lr 还在 warmup（1e-7…6e-7），bf16 参数
只有约 0.04% 的元素发生变化（native step 0：208,268/567M），末步参数主要由共享初值决定。
这组数据能说明的是：六步内 loss 最大相对差 0.6983%，没有非有限项，输入完全对齐；它**不能**
说明收敛、任务质量或长期稳定性。30 步筛选、100–300 步 × 3 个配对 seed、固定验证集的
检索质量（MRR/nDCG/Recall@K）仍是 **PENDING**。

## 4. 性能（本批不构成正式整步性能验收）

固定权重与轨迹的 wall 时间只用于发现回归，不是 issue #9 要求的 3 独立进程、预热/稳态分开、
p50/p95、texts/s、tokens/s、峰值显存和 kernel 归因的正式计时。

| 配置 | fixed 7 batch 总耗时 | 轨迹 6 步总耗时 | 轨迹单步 wall |
|---|---:|---:|---|
| native | 91.6 s | 87.4 s | 3.3–4.2 s |
| gemm | 101.7 s | 88.2 s | 3.4–4.0 s |
| opt | 88.2 s | 83.7 s | 3.2–4.0 s |
| gelu | 167.8 s | **208.2 s** | step 1–4 为 **31–35 s**，step 0/5 为 3.9/8.4 s |
| all | 84.3 s | 90.0 s | 3.3–4.3 s |
| gelu_gemm | 82.6 s | 94.6 s | 3.3–4.5 s |

GELU 在本批出现明显的 shape 相关回归（固定权重 b0/b2/b56 为 12.9/12.4/11.0 s，native 同批
0.6–0.9 s；轨迹中段 31–35 s/步）。这不是“优化生效”的证据，而是候选被本批性能证据**质疑**的
证据。正式 benchmark 与是否保留 GELU 的结论仍 **PENDING**；在完成前不把旧批的 -14.1% /
-16.8% 搬到本批。

## 5. FSDP2 / 多卡：BLOCKED（F-P800-1）

`probe_xccl_collectives.py` 做 2-rank all_reduce/all_gather/reduce_scatter，
6.3M/132.7M 元素 × bf16/fp32 × 10 次迭代。2026-12-02 在卡 3、4 上、固定
`XPU_EVENT_KL3_ENABLE=0`：**120/120 per rank 完成，0 mismatch，exit 0**，97.2 s
（`results/numerics-2026-12-02/fsdp2/probe-kl3off-rank{0,1}.json`、`logs/.../probe_kl3off.log`）。
上一轮在卡 5、6 上同样 120/120；不设该开关时，卡 5、6 两次完成、0 mismatch，而卡 3、5
组合在 180 s 超时挂起——间歇性，说明开关是规避手段而不是根因修复。

设备本身也未恢复：卡 0、1、2、7 的 tiny matmul 均挂起（见 §0）。因此 FSDP2 真实训练未在
本批完成，多卡行是 **BLOCKED**，不是 PASS。

`run_fsdp2.sh` 与 `run_clean_pass.sh` 已改为立即保存并
传播真实返回码，只有日志中出现已识别平台签名（`KL_XID_KERNEL_EXCEPTION`、BKCL/XCCL
timeout/hang、F-P800-1 等）才判 BLOCKED，配置错误/缺文件/普通异常一律 FAIL。训练阶段现在
显式把 `TRAIN_CARD` 传给 trainer（`CUDA_VISIBLE_DEVICES` 不再缺失）、把 `SAMPLE_CARD` 传给
`xpu-smi`，并把真实训练日志作为 `CLASSIFY_LOG` 与包装日志一起分类。CPU 替身用例
`test_clean_pass.sh` 13/13、`run_clean_pass.sh --selftest` 6/6（真实日志中的 XCCL timeout ->
BLOCKED，配置错误 -> FAIL，配置错误优先于平台标签）通过。

## 6. 正式验收入口与退出码

`numerics_accept.py` 读取 `results/numerics-2026-12-02/acceptance_manifest.json`，对固定权重、
replay、轨迹逐项给出 PASS/FAIL/PENDING/BLOCKED，并在非 PASS 时非零退出；缺失证据、未对齐、
非有限或冻结判据不满足都不会被转成成功。当前 verdict 见
`results/numerics-2026-12-02/acceptance_verdict.json`（criteria sign-off 仍为 pending；
owner 未签收前不把任何 PASS 当作正式验收）。

本批 verdict 从**归档证据**（紧凑 compare JSON、`replay/replay.json`、`trajectory/final_compare.json`、
冻结判据）重新生成，不依赖 4.2 GiB 的 `final.pt` 或逐张量原始行：

| check | verdict | 说明 |
|---|---|---|
| `fixed:opt` | PASS | 7 batch，判据 fixed-step-v1；全部 0.000000 |
| `fixed:gemm` | FAIL | 梯度规则失败（batch 0 起） |
| `fixed:gelu` | FAIL | 梯度规则失败 |
| `fixed:all` | FAIL | 梯度规则失败 |
| `fixed:gelu_gemm` | FAIL | 梯度规则失败 |
| `replay` | PASS | 6 步；stock replay 逐步等于 capture；stock/fused vs R2 最大 1.877e-06 / 4.476e-08 |
| `trajectory` | PASS | 同 seed native 复跑摘要逐项一致；输入指纹对齐；loss 判据内 |

`overall FAIL`，`exit 1`；`criteria_signoff` 仍为 pending，因此即使全 PASS 也只到 PENDING，
不会被转成正式验收。`numerics_accept.py --selftest` 28/28（含缺失证据、未对齐、非有限、
缺 batch/空规则/重复索引/规则不一致、空/缺候选 final 记录、错误终态哈希、NaN 终态误差、
replay NaN、无 native 复跑等反例）；
`test_accept_counterexamples.py` 在归档证据的临时副本上逐项复现同样的四类终态输入。

## 7. 复现

```bash
# 单卡数值矩阵（卡 5；每配置独立进程，sidecar 绑定源码/环境/退出码）
cd /workspace/evidence
bash run_numerics_v3.sh fixed 5 native gemm opt gelu all gelu_gemm
bash run_numerics_v3.sh trajectory 5 native gemm opt gelu all gelu_gemm
bash run_numerics_v3.sh trajectory 3 native_r2          # 同 seed native 复跑（噪声底）
bash run_numerics_v3.sh replay-capture 5 native
python3 optimizer_replay.py replay \
  --capture results-clean/numerics-2026-12-02/replay-capture/native/capture.pt \
  --out results-clean/numerics-2026-12-02/replay/replay.json --compact
python3 make_acceptance_manifest.py --batch results-clean/numerics-2026-12-02
```

`run_clean_pass.sh` 的 CPU 替身规则测试不依赖设备；`--selftest` 走的是正式 pass 的同一个
`run_stage` 入口，并验证“平台签名只在真实训练日志里”仍判 BLOCKED：

```bash
bash test_clean_pass.sh          # 13 cases: pass / missing artefact / stale / config / ordinary / known block
bash run_clean_pass.sh --selftest  # 6 cases through run_stage: real-log XCCL -> BLOCKED, config -> FAIL, ...
```

## 8. 本批结论（不等同于 issue 完成）

- O（fused AdamW）在固定权重阶段逐位一致；固定梯度 replay 中 stock 逐步等于 capture，
  stock/fused 对 R2 的最大相对差 1.877e-06 / 4.476e-08（上限 0.01），无梯度参数与非零动量
  续跑用例通过。按 replay-v1 为 PASS（判据待签收）。
- G/M/A/G+M 的前向在 v1 判据内，但梯度判据失败（`l2_rel_max` 2.245704–6.432929、
  cosine 0.190956–0.794582）；这是本批最重要的未通过项，不能用六步 loss 的 0.7% 掩盖。
- 六步轨迹输入完全对齐、无非有限项、loss 最大差 0.6983%；同 seed native 复跑摘要逐项相同
  （噪声底 0），但 6 步不是收敛/质量验收。
- GELU 在本批出现 31–35 s/步，但 §10 的同 shape microbench 显示 warm GELU 反而比 native
  快（804 ms vs 918 ms），冷启动/按 shape 编译才是主要异常（新 microbatch 14–15 s）；
  旧批的 GELU 收益仍不能直接沿用，正式性能 benchmark 与最终配置选择仍 PENDING。
- FSDP2 仍被 F-P800-1 阻断；collective 在固定开关下 120/120 通过，但真实 FSDP2 未完成。
- **Issue #9 保持 open。** 下一步：30 步筛选 → 100–300 步 × 3 seed + 固定验证集质量；
  3 进程同批性能；卡恢复后的 FSDP2 最小复现到真实 BGE-M3。

## 9. 逐层前向定位（2026-12-03）

`numerics_layer_trace.py` 在卡 5 上重放同一个 micro-batch（batch 23，seed 42），对
`backbone.embeddings` 和 24 个 encoder layer 注册 forward hook，分别跑 anchor、positive、
negative_1..3 五个字段；再与 native 的同一字段逐层比较。原始 `layers.pt` 每配置约 1.9 GiB，
只留在运行目录；归档的是逐层比较 JSON 和 summary。

| 配置 | anchor 首个非零层 | positive/negative 首个非零层 | 长序列 layer 0 `l2_rel` | 最终 anchor `l2_rel` / max_abs |
|---|---|---|---|---|
| G（GELU） | layer 0（4.917e-05） | layer 0（5.4e-05–6.2e-05） | 6.165e-05 | 6.940e-03 / 9.508e-04 |
| M（GEMM FAST） | 无（全 0） | layer 0（3.7e-04–4.6e-04） | 4.464e-04 | 0 / 0 |
| A（GELU+GEMM） | layer 0（4.917e-05） | layer 0（4.489e-04–4.586e-04） | 4.489e-04 | 6.940e-03 / 9.508e-04 |

- G：GELU 位于 layer 0 的 intermediate，layer 0 输出已经不同；误差随层累积，最终 anchor
  差 6.94e-03。batch 5 的 anchor 也得到 7.53e-03，说明不是单 batch 偶然。
- M：anchor（12 token，短查询）**每一层都是 0**；positive/negative（125–512 token）从
  layer 0 起出现 3.7e-04–4.6e-04 的差异，最终 anchor 仍为 0。即 FAST GEMM 的差异是
  **shape 相关**的，短 anchor 不能代表长 passage；固定权重 loss/logits 的差异主要来自
  positive/negative。
- A 的短 anchor 由 GELU 主导，长字段由 GEMM 主导；这与固定权重矩阵中 A 与 G+M 逐位相同
  的观察一致。
- 这解释了为什么只看 anchor 或只看 loss 会低估问题：GEMM 的 anchor 前向完全一致，但
  长字段前向和 backward 梯度都已经偏离。

**确定性**：`native_full` vs `native_full_r2`、`gemm_full` vs `gemm_full_r2` 两次独立进程
的五字段逐层差异全部为 0，说明上面的差异不是 FAST autotune 的 run-to-run 噪声。

**梯度逐层**：`numerics_grad_layer_compare.py` 从 `fixed/*/batch_023.pt` 按层汇总
`grads_pre`。M/G/A 的首个非零参数梯度层都是 `-1`（embeddings），layer 0–23 全部非零；
最差张量分别为 layer 1 LayerNorm（M，1.951131）、layer 3 key bias（G，1.986979）、
layer 2 key bias（A，7.575467）。也就是说梯度偏差已经传播到全模型，不能把某一层当作
“唯一首个坏层”；逐层数据在 `layer-trace/native_vs_*_grad_layers.json`。

**layer 0 子模块**（`--modules layer0/attn`）：

- G：`attention` 和 `attention.output` 完全一致，`intermediate.dense` 也一致；首个偏离是
  `intermediate.intermediate_act_fn`（GELU 本身），positive 为 5.947e-06、negative_1 为
  3.401e-06，layer 0 输出累积到 6.165e-05。即 G 的首个偏差点就是 GELU，不是前面的 linear。
- M：首个偏离是 layer 0 的 `attention.self` Q/K/V：positive 的 query 为 0、key 3.472e-05、
  value 2.806e-05；negative_1 的 query/key/value 为 3.215e-05 / 2.585e-05 / 2.477e-05。
  随后 `attention.output.dense` 2.398e-04、`intermediate.dense` 3.728e-04、`output.dense`
  8.890e-04。单独跑 linear/QKV/bmm/SDPA 又全部逐位一致，因此剩余差异在 QKV 构造周围的
  layout/transpose 或编译器融合，具体 fusion 仍未定位。

**单算子 backward 探针**：`numerics_backward_probe.py` 用固定输入/grad_output 隔离算子：

- GELU backward（`aten::gelu_backward`）：`grad_x` 的 `l2_rel=8.625881e-06`、
  `max_abs=0.0078125`；同输入的 GELU forward 只有 `1.549150e-07`。GELU backward 本身
  有可测差异，但远小于整模型传播后的梯度差。
- GEMM FAST：1024→1024、1024→4096、4096→1024 三种 linear，以及
  `bmm[120,512,64]×[120,64,512]`、`scaled_dot_product_attention[10,12,512,64]`，
  forward 和 grad_x/grad_w/grad_q/k/v **全部逐位一致**。
- 因此 M 的长字段整模型差异不是这些独立算子（包括 fused QKV）能复现的；它出现在编译/
  融合后的整模型路径，具体是哪一个 fusion 仍需继续缩小。这个结果也避免了把 GEMM 差异
  错误归因到普通 `F.linear`/`bmm` 数值实现。

复现：

```bash
cd /workspace/evidence
# 每个配置独立进程；layers.pt 约 1.9 GiB/配置，不归档
bash -c 'CUDA_VISIBLE_DEVICES=5 PYTHONPATH=/tmp/opencode/pydeps:/workspace/FlagScale-stock \
  python3 numerics_layer_trace.py trace --label native_full --batch-index 23 \
  --flagscale-root /workspace/FlagScale-stock --out results-clean/numerics-2026-12-02/layer-trace'
python3 numerics_layer_trace.py compare \
  --ref results-clean/numerics-2026-12-02/layer-trace/native_full/layers.pt \
  --tgt results-clean/numerics-2026-12-02/layer-trace/gemm_full/layers.pt \
  --out results-clean/numerics-2026-12-02/layer-trace/native_full_vs_gemm.json
```

## 10. 单卡性能 trace（2026-12-03）

`numerics_perf_trace.py` 在卡 5、batch 23、同一输入 shape 下，为每个配置使用**独立的空
cache 目录**（`TRITON_CACHE_DIR` / `FLAGGEMS_CACHE_DIR` / `TORCH_EXTENSIONS_DIR`）跑 1 个
cold step + 3 个 warm step，并对一个 warm step 采 kernel trace（`XPU_ENABLE_PROFILER_TRACING=1`、
`XPU_CUPTI_ENABLE_DEVICE=0`）。trace JSON 38–44 MiB，只留运行目录；归档的是汇总 JSON。

| 配置 | cold step (ms) | warm 中位 (ms) | warm 设备 kernel 合计 (ms) | GELU fwd+bwd kernel (ms) |
|---|---:|---:|---:|---:|
| N native | 1090.1 | 918.1 | 847.9 | 311.4（`gelu_highprecision`） |
| M GEMM FAST | 1070.1 | 894.0 | 813.1 | 311.4（native GELU） |
| G GELU | 9214.4 | 804.3 | 700.8 | 164.1（FlagGems `gelu_none_kernel`） |
| A GELU+GEMM | 10274.8 | 761.7 | 665.2 | 164.1 |

- **warm 状态下 GELU 不慢反快**：FlagGems GELU fwd+bwd 164.1 ms，native 的
  highprecision GELU 311.4 ms；warm step 804 ms vs native 918 ms。31–35 s/步不能解释为
  GELU kernel 的稳态执行时间。
- **cold 代价是主要异常**：同一 batch 的 GELU 冷启动 9.2 s、A 10.3 s；按轨迹 step 1–4
  的新 micro-batch 索引 4、5、6、7 逐个冷启动，GELU 分别为 14.0、10.2、12.5、15.3 s，
  而同一进程 warm 后为 0.55–0.67 s。轨迹 step 0 的 batch 0–3 已在固定权重运行中编译过，
  所以 3.9 s；step 1–4 引入新 shape，出现 31–35 s；step 5 回落到 8.4 s。这个时间顺序与
  **按 shape 的 JIT 编译/autotune** 一致，而不是稳态 kernel 慢。
- M 的 warm step 894 ms vs native 918 ms（约 2.6%），cold 1.07 s vs 1.09 s；FAST GEMM 没有
  明显的编译惩罚，但固定权重梯度/长字段前向差异仍需修。
- 按 kernel 名称粗分 top-25（覆盖 90–93% device time）：native 为 GELU 311.4 ms / GEMM
  226.2 ms / cast-transpose 112.9 ms / attention 85.5 ms；GELU 为 GELU 164.1 / GEMM 226.2 /
  cast-transpose 112.9 / attention 85.5；GEMM 为 GELU 311.5 / cast-transpose 148.9 /
  GEMM 132.3 / attention 85.3；A 为 GELU 164.1 / cast-transpose 148.6 / GEMM 131.8 /
  attention 85.3。cast/transpose 占 device time 的 13–18%，是 GELU 之后的第二/第三大项；
  精确到某个 fusion 的归因仍需继续拆。
- 口径：`918.1 → 761.7 ms` 是**同一 micro-batch、预热后的 forward+backward**，不是
  optimizer step；三卡 native FSDP2 的无 CUPTI 基准约 **4.68 s/optimizer step**。
  这些数字不能直接当作端到端整步收益。
- 以上是单卡、单 batch/shape、带 profiler 的微基准；正式 3 进程整步性能和 shape bucket
  后的稳态数据仍 PENDING。

## 11. 30 步筛选首次尝试：BLOCKED（2026-12-03，已由 §12 重试替代）

在卡 5 上用 `BATCH=results-clean/numerics-2026-12-03-30step STEPS=30` 尝试
native/gemm/gelu/all 的 30 步轨迹。native 在 step 28 被 SIGKILL（rc=137），没有生成
`summary.json`；随后停掉矩阵，未继续跑 gelu/all。dmesg 同时记录多个 PCI 设备的
`KL_XID_KERNEL_EXCEPTION`（`0000:16:00`、`0000:bb:00`、`0000:03:00`），不是配置错误或
普通异常。事件后健康检查（300 次 2048×2048 bf16 matmul）在卡 3/4/5/6 均 `EXIT=0`，说明
是瞬时/整机级平台事件，但本次 30 步运行仍应记为 **BLOCKED**，不能从 partial log 推出
loss/参数结论。

证据：`results/numerics-2026-12-03-30step/blocked.json`、
`logs/numerics-2026-12-03/numerics-2026-12-03-30step.log`、
`logs/numerics-2026-12-03/trajectory_native.log`、`logs/numerics-2026-12-03/health-card*.log`。
由于固定权重精度门槛仍未通过，30 步筛选本来就只是探索性观察，不构成最终配置选择。随后在卡 6 上的重试成功，见 §12。


## 12. 30 步筛选重试与固定验证集质量（2026-12-03）

在卡 6 上重跑完整 7 配置 30 步矩阵，使用新目录
`results-clean/numerics-2026-12-03-30step-r2`，5+2 个进程全部 exit 0：

| 配置 | elapsed | 最大逐步 loss 相对差 | 最终参数 l2_rel max | max_abs |
|---|---:|---:|---:|---:|
| native | 412.7 s | — | — | — |
| native_r2 | 429.1 s | 0（摘要逐项相同） | 0 | 0 |
| gemm | 417.7 s | 0.007494 | 1.72e-04 | 4.8e-05 |
| opt | 419 s | 0.007025 | 1.80e-04 | 4.1e-05 |
| gelu | 801.8 s | 0.008415 | 1.81e-04 | 4.6e-05 |
| all | 404.4 s | 0.010792 | 1.53e-04 | 4.7e-05 |
| gelu_gemm | 421 s | 0.005310 | 1.65e-04 | 3.9e-05 |

- 五字段输入指纹 `f535fc0ce29ff199`，120 个 micro-batch；native_r2 的 30 步
  loss/param/grad 摘要逐项相同（噪声底 0）。
- `trajectory_final_compare.py` 七个终态全部 `names_equal=True`、`matches_summary=True`；
  候选最终参数 `l2_rel ≤1.81e-04`、`max_abs ≤4.8e-05`（判据 1e-2 / 1e-3）。
- `numerics_accept.py` 对本批只跑 trajectory check：**PASS**（观察值）；因为
  `criteria_signoff` 仍是 pending，overall 为 **PENDING**、exit 3，不是正式验收。
- gelu 的 801.8 s 仍包含按 shape 编译；与 §10 的 cold/warm 结论一致。

### 固定验证集质量

`numerics_retrieval_eval.py` 用训练同一套 embedding 路径，在固定 validation split 的 256 个
query 上评估；候选池为 256 个 positive + 768 个 hard negative（global 1024），同时保留
batch 内 40 候选的指标。所有 checkpoint 都用 native 评测环境加载，避免把训练配置混进评测。

| checkpoint | MRR | Recall@1 | Recall@5 | Recall@10 | nDCG@10 |
|---|---:|---:|---:|---:|---:|
| base（0 步） | 0.489326 | 0.304688 | 0.714844 | 0.863281 | 0.573374 |
| native 30 步 | 0.488885 | 0.304688 | 0.714844 | 0.859375 | 0.572072 |
| gemm 30 步 | 0.491642 | 0.304688 | 0.722656 | 0.859375 | 0.574300 |
| gelu 30 步 | 0.489329 | 0.304688 | 0.714844 | 0.859375 | 0.572313 |
| all 30 步 | 0.490761 | 0.304688 | 0.718750 | 0.859375 | 0.573579 |

30 步仍在 warmup（lr 3e-6），各配置与 base 的 MRR 差 ≤0.0024、nDCG@10 差 ≤0.0026，
只能说明评测入口可用与量级一致，不能当收敛或最终质量。100–300 步 × 3 seed 和
MRR/nDCG/Recall@K 的正式筛选仍是 PENDING。

## 13. 100 步 × 3 seed 筛选（2026-12-03）

在健康卡 3/4/5/6 上并行跑 seed 42/43/44，每个 seed 四个配置（native/gemm/gelu/all），
步数 100，输入指纹均为 `035de189d50f975e`（400 micro-batches），12 个进程全部 exit 0。

| seed | native | gemm | gelu | all |
|---|---:|---:|---:|---:|
| 42 | 1421 s | 1436 s | 1847 s | 1847 s |
| 43 | 1377 s | 1454 s | 1411 s | 1400 s |
| 44 | 1448 s | 1379 s | 1411 s | 1401 s |

逐步 loss 最大相对差（对同 seed native）：

| seed | gemm | gelu | all |
|---|---:|---:|---:|
| 42 | 0.012549 | 0.013799 | 0.009572 |
| 43 | 0.021776 | 0.024857 | 0.024510 |
| 44 | 0.010410 | 0.013256 | 0.009726 |

seed 43 的三个候选超过 2% 的 trajectory loss 阈值；seed 42/44 在阈值内。最终参数
（100 步）`l2_rel` 为 0.2052%–0.2457%，`max_abs` 为 3.0e-4–3.6e-4（判据 1e-2 / 1e-3）。
本批没有逐 seed 跑 native_r2，故 noise floor 未知，trajectory 不能按 acceptance 判 PASS；
seed 43 的 2.18%–2.49% 可能受 seed/运行噪声影响，需要 native_r2 才能区分。

### 固定验证集质量（100 步，3 seed 均值）

每个 checkpoint 都用 native 评测环境加载，global 1024 候选池：

| 配置 | MRR | R@1 | R@5 | R@10 | nDCG@10 |
|---|---:|---:|---:|---:|---:|
| native | 0.491216 | 0.304688 | 0.727865 | 0.861979 | 0.574797 |
| gemm | 0.490718 | 0.304688 | 0.725260 | 0.863281 | 0.574727 |
| gelu | 0.490840 | 0.304688 | 0.722656 | 0.863281 | 0.574748 |
| all | 0.490955 | 0.304688 | 0.727865 | 0.863281 | 0.574943 |

与 native 的 MRR 差 ≤0.0005、nDCG@10 差 ≤0.00015；100 步仍在 warmup（lr 1e-5），
质量差异在这个规模下不可区分，不能据此选最终配置。300 步扩展、每 seed native_r2、
正式 3 进程性能和 FSDP2 仍 PENDING/BLOCKED。

## 14. 300 步 seed 42（2026-12-03）

在卡 3/4/5/6 上并行跑 seed 42 的 native/gemm/gelu/all，随后跑同 seed native_r2。
5 个进程全部 exit 0，输入指纹 `3b1d68c2266f2e0e`（1200 micro-batches）：

| 配置 | elapsed | 逐步 loss 最大相对差 | 最终参数 l2_rel | max_abs |
|---|---:|---:|---:|---:|
| native | 4221 s | — | — | — |
| native_r2 | 4103 s | 0（300 步摘要逐项相同） | 0 | 0 |
| gemm | 4246 s | 0.106336 | 0.015416 | 1.648e-03 |
| gelu | 4300 s | 0.091927 | 0.014165 | 1.553e-03 |
| all | 4308 s | 0.110768 | 0.017213 | 1.711e-03 |

- native_r2 与 native 的 300 步 loss/param/grad 摘要逐项相同，噪声底为 0；上面的差异是
  候选真实偏差，不是运行噪声。
- 三个候选的逐步 loss 相对差 9.19%–11.08%，超过 trajectory 判据 2%；最终参数
  `l2_rel` 1.42%–1.72%、`max_abs` 1.55e-3–1.71e-3，超过 1e-2 / 1e-3 判据。
- `numerics_accept`：trajectory **FAIL**；overall **FAIL / exit 1**（criteria 仍 pending）。
  这是本批第一次在 300 步尺度上明确失败，不能用 100 步的“阈值内”外推。

### 300 步质量（fixed validation，global 1024）

| checkpoint | MRR | R@1 | R@5 | R@10 | nDCG@10 |
|---|---:|---:|---:|---:|---:|
| native | 0.495789 | 0.304688 | 0.738281 | 0.863281 | 0.579025 |
| gemm | 0.498028 | 0.308594 | 0.738281 | 0.859375 | 0.579490 |
| gelu | 0.496209 | 0.304688 | 0.746094 | 0.867188 | 0.580432 |
| all | 0.497207 | 0.308594 | 0.742188 | 0.859375 | 0.579067 |

300 步质量较 100 步略升（MRR +0.004–0.007），各配置与 native 差 ≤0.0022；但数值判据
先失败，质量不能替代数值验收。300 步 seed 43/44、正式 3 进程性能和 FSDP2 仍
PENDING/BLOCKED。

## 15. 300 步 seed 43（2026-12-03）

在卡 3/4/5/6 上跑 seed 43 的 native/gemm/gelu/all，随后 native_r2；5 个进程全部 exit 0，
输入指纹 `3b1d68c2266f2e0e`（1200 micro-batches）：

| 配置 | elapsed | 逐步 loss 最大相对差 | 最终参数 l2_rel | max_abs |
|---|---:|---:|---:|---:|
| native | 4290 s | — | — | — |
| native_r2 | 4240 s | 0（300 步摘要逐项相同） | 0 | 0 |
| gemm | 4322 s | 0.071909 | 0.014999 | 1.511e-03 |
| gelu | 4255 s | 0.054105 | 0.015263 | 1.490e-03 |
| all | 4216 s | 0.087274 | 0.015453 | 1.453e-03 |

- native_r2 与 native 的 300 步摘要逐项相同，噪声底 0。
- 三个候选 loss 偏差 5.41%–8.73%（>2%），最终参数 l2_rel 1.45%–1.55%（>1%）、
  max_abs 1.45e-3–1.51e-3（>1e-3）；`numerics_accept` trajectory **FAIL**，
  overall **FAIL / exit 1**。
- 与 seed 42 一致：300 步尺度上三个候选都失败，不是 seed 42 的偶发。

### 300 步 seed 43 质量（global 1024）

| checkpoint | MRR | R@1 | R@5 | R@10 | nDCG@10 |
|---|---:|---:|---:|---:|---:|
| native | 0.498853 | 0.308594 | 0.742188 | 0.855469 | 0.579202 |
| gemm | 0.498177 | 0.308594 | 0.738281 | 0.855469 | 0.578562 |
| gelu | 0.499434 | 0.308594 | 0.742188 | 0.855469 | 0.582878 |
| all | 0.495961 | 0.304688 | 0.734375 | 0.855469 | 0.576899 |

质量差异仍小（MRR 与 native 差 ≤0.0029），但数值判据先失败。300 步 seed 44、正式 3 进程
性能和 FSDP2 仍 PENDING/BLOCKED。

## 16. 300 步 seed 44 与三 seed 汇总（2026-12-04）

seed 44 的 native/gemm/gelu/all + native_r2 全部 exit 0，输入指纹
`3b1d68c2266f2e0e`（1200 micro-batches）：

| 配置 | elapsed | 逐步 loss 最大相对差 | 最终参数 l2_rel | max_abs |
|---|---:|---:|---:|---:|
| native | 4227 s | — | — | — |
| native_r2 | 4212 s | 0（300 步摘要逐项相同） | 0 | 0 |
| gemm | 4153 s | 0.174303 | 0.013446 | 1.607e-03 |
| gelu | 4132 s | 0.028650 | 0.013563 | 1.572e-03 |
| all | 4116 s | 0.054237 | 0.014389 | 1.561e-03 |

### 三 seed 300 步汇总

| seed | loss max rel (gemm/gelu/all) | final param l2_rel (gemm/gelu/all) | native_r2 |
|---|---|---|---|
| 42 | 0.106336 / 0.091927 / 0.110768 | 1.5416% / 1.4165% / 1.7213% | 摘要逐项相同 |
| 43 | 0.071909 / 0.054105 / 0.087274 | 1.4999% / 1.5263% / 1.5453% | 摘要逐项相同 |
| 44 | 0.174303 / 0.028650 / 0.054237 | 1.3446% / 1.3563% / 1.4389% | 摘要逐项相同 |

- 三个 seed 的 300 步全部在 loss 判据（2%）或参数判据（l2_rel 1%、max_abs 1e-3）上失败；
  native_r2 在每个 seed 都与 native 摘要逐项相同，噪声底为 0。
- 失败不是单 seed、单配置或运行噪声；300 步尺度上 G/M/A 都不能通过 trajectory 验收。
- 300 步质量（global 1024）：seed44 为 native MRR 0.495840、gemm 0.497429、
  gelu 0.497435、all 0.494152；三 seed 质量都与 native 接近（差 ≤0.0029），但质量不能
  替代数值判据。
- 结论：在修复 GELU 激活/GEMM QKV 数值路径之前，延长训练步数不会让这批候选通过；
  300 步筛选到此为止，不再扩展到更长训练。正式 3 进程性能和真实 FSDP2 仍
  PENDING/BLOCKED。

## 17. 3 进程 FSDP2 稳态基准（2026-12-04）

在卡 3/4/5 上用 `torch.distributed.run --nproc_per_node=3` 和 `fsdp2_profile_step.py`
跑真实 BGE-M3 FSDP2：2 个 unprofiled warmup step + 5 个 profiled optimizer step，
`XPU_EVENT_KL3_ENABLE=0`。第一次带 CUPTI 的 3 进程 profiler 在 rank0/1 报
`cuptiActivityEnable` 失败（不是 FSDP2/collective 问题），改为 `--no-profile` 后成功：

| rank | step 0–4 (ms) | warm 中位 (ms) |
|---|---:|---:|
| 0 | 4486.0 / 4668.6 / 4677.3 / 4866.6 / 4821.3 | 4677.3 |
| 1 | 4486.3 / 4668.0 / 4678.3 / 4865.8 / 4821.7 | 4678.3 |
| 2 | 4486.1 / 4669.3 / 4678.1 / 4865.8 / 4819.4 | 4678.1 |

- 进程 exit 0；三个 rank 的 step 时间一致（差异 < 2 ms），说明 3 进程集合通信/整步已经
  跑通；这是 native 配置的**同 shape 稳态 wall 时间**，不是完整 epoch 训练。
- CUPTI 的 3 进程同时 profiler 不可用，因此没有 kernel/comm 分解；已有的 2 进程
  `profile-*` 数据仍是 kernel 级分解来源。正式 3 进程 kernel 分解仍 PENDING。
- 证据：`results/fsdp2-3proc/rank{0,1,2}.json`、
  `logs/fsdp2-3proc/profile-nocupti.log`、`profile-cupti-failed.log`。

### QKV layout/fusion 归因边界

- 模型内首个偏离是 layer 0 `attention.self` 的 Q/K/V 输出：positive query 0、
  key 3.472e-05、value 2.806e-05；negative_1 三者均非零。
- 用真实 layer-0 hidden input 和实际 Q/K/V 权重做隔离 replay（§18）复现了同样的
  query 0 / key 3.472e-05 / value 2.806e-05：差异不在全图上下文，而在 `F.linear` 的
  FAST 稳态 kernel。此前“单算子全 0”是因为每个探针只调用了**第一次** `F.linear`，
  第一次调用仍是 native fallback；第二次起才切到 FAST kernel。
- 因此 QKV 的最终归因是 `XMLIR_MATMUL_FAST_MODE=1` 的稳态 GEMM kernel 数值差异，
  不是 hydrax、layout 或普通 bmm/SDPA。修复应针对 FAST kernel 的数值路径，或在不关闭
  优化的情况下做 kernel 对齐。


## 18. QKV 精确归因：FAST GEMM 第一次调用 vs 稳态（2026-12-04）

`numerics_qkv_actual_probe.py` 从 native 模型抓取 batch 23 positive 字段的真实
layer-0 hidden input `x`（10×512×1024）和 query/key/value 的实际权重/偏置，再在独立
native/GEMM 进程中用同一组张量重放 `F.linear`：

| 输出 | native vs GEMM l2_rel |
|---|---:|
| query | 0 |
| key | 3.472e-05 |
| value | 2.806e-05 |

这与模型内 layer-0 的 Q/K/V 偏差完全一致，说明不需要全图或编译器图就能复现。

**调用顺序**：把 key 放到第一次调用，结果反转——key 0、query 2.564e-05、value 2.806e-05。
说明不是权重/layout 特定。

**同一个 query 权重连续调用 4 次**（`numerics_linear_repeat_probe.py`）：

| 环境 | call 0 | call 1 | call 2 | call 3 |
|---|---:|---:|---:|---:|
| native | 0 | 0 | 0 | 0 |
| FAST_MODE=1, FAST_TUNE=1 | 0 | 2.564e-05 | 2.564e-05 | 2.564e-05 |
| FAST_MODE=1, FAST_TUNE=0 | 2.564e-05 | 2.564e-05 | 2.564e-05 | 2.564e-05 |

结论：`FAST_TUNE=1` 的第一次 linear 仍走 native fallback，第二次起切到 FAST 稳态 kernel；
`FAST_TUNE=0` 从第一次起就是 FAST kernel。模型调用顺序是 query→key→value，所以 query
恰好是“第一次调用”而精确，key/value 是后续调用而偏离。此前所有单算子探针都只调用一次，
因此误判为“单算子全 0”。这是本轮 QKV 的精确根因，也解释了为什么固定权重 M 的差异
出现在所有后续 linear/MLP 上。

## 19. 完整 FSDP2 epoch（3 rank，无 CUPTI，2026-12-04）

`run_fsdp2_epoch3.sh` 在卡 3/4/5 上跑真实 trainer 一个完整 epoch（native，
`XPU_EVENT_KL3_ENABLE=0`，`MAX_SAMPLES=600`，`world_size=3`）：

- exit 0，15 个 optimizer step，elapsed 97.7 s；
- train_loss 0.755804，validation_loss 1.272060，test_loss 1.276933；
- checkpoint 保存到 `results-clean/fsdp2-epoch3/native`（1.1 GiB，不在仓库）；
- 证据：`results/fsdp2-epoch3/metrics.json`、`config.yaml`、
  `logs/fsdp2-epoch3/native.log`、`wrapper.log`。

## 20. 逐 rank CUPTI：kernel / 通信分解（2026-12-04）

3 rank 不能同时开 CUPTI（`cuptiActivityEnable` 失败）；按 rank 单开
`XPU_CUPTI_ENABLE_DEVICE=r`，每次 3 rank 一起跑，2 个 profiled step：

| rank | wall median (ms) | all-gather (ms/step) | reduce-scatter (ms/step) | comm-like 合计 (ms/step) | 累计通信 kernel 时长 / step wall |
|---|---:|---:|---:|---:|---:|
| 0 | 11817 | 8709 | 1032 | 9756 | 82.5% |
| 1 | 7553 | 4734 | 510 | 5256 | 69.6% |
| 2 | 9546 | 6626 | 778 | 7416 | 77.7% |

- 通信项以 `kl3_all_gather_raw` 为绝对主导，`kl3_reduce_scatter_raw` 次之；表中
  69.6%–82.5% 是**累计通信 kernel 时长 / step wall**，通信和计算可以重叠，不是互斥占比。
- profiler 下
  step 变慢（7.5–11.8 s vs no-CUPTI 4.68 s），所以这里是**比例/来源分解**，不是正式
  稳态 wall。
- 日志有 `WARNING! Fallback to PCIE, because no XPULINK ring found`，说明 3 rank 的
  XCCL 回退 PCIe，通信占比高与拓扑一致；要改善需要恢复 XPULINK/驱动或换卡组合。
- 证据：`results/fsdp2-3proc-cupti/r{0,1,2}/rank*.json`、`logs/fsdp2-3proc-cupti/`。

## 21. FAST kernel 的数值修复边界（2026-12-04）

`numerics_linear_repeat_probe.py` 对同一个 query 权重连续调用，测试可用环境开关：

| 配置 | call 0 | call 1+ |
|---|---:|---:|
| native | 0 | 0 |
| FAST_MODE=1, TUNE=1 | 0 | 2.564e-05 |
| FAST_MODE=1, TUNE=0 | 2.564e-05 | 2.564e-05 |
| + FC_AUTOTUNE_BOOL=0 / 1 | 0 | 2.564e-05 |
| + ENABLE_LINEAR_FC_FUSION=0 | 0 | 2.564e-05 |
| + BMM_DISPATCH_VALUE=0 | 0 | 2.564e-05 |
| + ENABLE_XBLAS_ADDMM=0 | 1.2106 | 1.1047 |
| + ENABLE_XBLAS_ADDMM=1 | 0 | 2.564e-05 |
| FAST_MODE=0 | 0 | 0 |

- 没有运行时子开关能在保留 FAST 的情况下恢复逐位一致；`XBLAS_ADDMM=0` 反而严重破坏。
- 唯一已验证的数值修复是 `XMLIR_MATMUL_FAST_MODE=0`（回到 native GEMM）；代价是
  之前微基准的 warm step 918 ms vs FAST 894 ms，约 2.6% 的性能收益，远小于 300 步
  9%–17% 的数值失败。
- 因此建议：在 FAST kernel 完成数值对齐前，验收配置显式关闭 FAST；
  不要把 `FAST_TUNE=1` 的“第一次调用精确”当作正确性证据。

## 22. 应用 FAST_MODE=0：固定权重与 300 步验证（2026-12-04）

把验收配置 M 改为 `XMLIR_MATMUL_FAST_MODE=0`（新增 `config_gemm_fast0`），重跑：

### 固定权重 7 batch

`results/numerics-2026-12-04-fast0/fixed_compare.compact.json`：

- `comparison_complete=true`、`errors=[]`、`overall=PASS`、7 个 batch（0,1,2,3,5,23,56）；
- loss / logits / 所有梯度 `l2_rel=0.0`，flattened cosine 1.0（打印精度），无失败规则；
- batch 23 loss 0.737988 与 native 相同。

### 300 步 seed 42

在同一 `300step-s42` 批次补 `gemm_fast0`（4185 s，exit 0，输入指纹
`3b1d68c2266f2e0e`）：

- 300 步的 loss / param / grad / optimizer-state 摘要与 native **逐项相同**；
- `final.pt` 391 个参数逐张量 `torch.equal` 全 True，digest 相同；
- 300 步质量与 native 完全相同：MRR 0.495789、nDCG@10 0.579025。

### 决策

- `FAST_MODE=0` 能把 M 的数值失败完全消除，但它是**关闭优化的 workaround**，不是
  FAST kernel 修复；性能代价约 2.6%（warm 918 ms vs 894 ms），远小于 300 步 9%–17%
  的数值失败。
- 因此验收配置暂时固定为 `FAST_MODE=0`；FAST kernel 的数值对齐需要厂商/编译器侧
  修改，当前仓库不做 kernel 补丁。若后续提供对齐后的 FAST kernel，用
  `numerics_linear_repeat_probe.py` + 固定权重 7 batch + 300 步 seed42 三步复验。
- 证据：`results/numerics-2026-12-04-fast0/`、`results/numerics-2026-12-03-300step-s42/trajectory/gemm_fast0/`、
  `results/numerics-2026-12-03-quality-300step/s42_300_gemm_fast0.json`。

## 23. 关闭 FlagGems GELU：固定权重与 300 步验证（2026-12-04）

新增 `config_gelu_native`（patched FlagScale、无 FlagGems include、stock AdamW），重跑：

### 固定权重 7 batch

`results/numerics-2026-12-04-gelunative/fixed_compare.compact.json`：

- `comparison_complete=true`、`errors=[]`、`overall=PASS`，7 个 batch；
- loss / logits / 所有梯度 `l2_rel=0`，无失败规则；batch 23 loss 0.737988 与 native 相同。

### 300 步 seed 42

在同一 `300step-s42` 批次补 `gelu_native`（4218 s，exit 0）：

- 300 步 loss / param / grad / optimizer-state 摘要与 native **逐项相同**；
- `final.pt` 391 个参数逐张量 `torch.equal` 全 True；
- 质量与 native 完全相同：MRR 0.495789、nDCG@10 0.579025。

### 决策

- 关闭 FlagGems GELU（使用 native GELU）能完全消除 G 的 layer-0 数值失败，但这是
  **性能优化被关闭的 workaround**，不是 FlagGems GELU kernel 修复。
- GELU 是问题 29 的主要性能收益来源（旧批 5.8–16.5x kernel 级收益），因此不能像 FAST
  那样简单长期关闭；应将 FlagGems GELU 的数值对齐交给 kernel owner，验收配置暂时保留
  native GELU 作为数值基线。
- 若后续提供对齐后的 GELU kernel，用固定权重 7 batch + 300 步 seed42 + 质量三步复验。
- 证据：`results/numerics-2026-12-04-gelunative/`、
  `results/numerics-2026-12-03-300step-s42/trajectory/gelu_native/`、
  `results/numerics-2026-12-03-quality-300step/s42_300_gelu_native.json`。

## 24. GELU 数值对齐尝试：负结果（2026-12-04）

在 FlagGems kunlunxin `gelu_none` 中把 forward 显式升到 fp32（与 generic 实现一致），
fresh cache 后重跑单算子探针：

- GELU forward `y l2_rel=1.549150e-07`、`max_abs=1.52587890625e-05`；
- GELU backward `grad_x l2_rel=8.625881e-06`、`max_abs=0.0078125`；
- 与未打 patch 时**完全相同**。

结论：差异不是 dtype promotion，而是 vendor kernel 的 bf16 舍入/运算顺序；GELU 已在
约 1 个 bf16 ULP 内，但 24 层累积后会放大到固定权重/300 步判据之外。要在保留 FlagGems
GELU 的同时做到逐位一致，需要 FlagGems/vendor kernel owner 修改 kernel，当前仓库不做
这个 kernel 补丁。验收因此保留 native GELU（GELU include 关闭）作为数值基线。

证据：`results/numerics-2026-12-04-gelufix/attempt.json`、`gelu.json`、
`logs/numerics-2026-12-04-gelufix-*.log`。

## 25. Kernel 对齐正式 BLOCKED 与验收范围请求（2026-12-04）

`results/kernel-alignment-blocked.json` 记录了两个 kernel 的边界：

- **XMLIR FAST GEMM**：FAST kernel 是厂商二进制，环境里没有源码或可替换 API；
  第一次调用 0、稳态 `2.5641599784523124e-05`；唯一安全 control 是
  `XMLIR_MATMUL_FAST_MODE=0`。精确对齐需要 XMLIR/厂商 kernel owner。
- **FlagGems GELU**：Triton 源码可改，但 fp32 提升 patch 不改变结果
  （forward 1.549150e-07、backward 8.625881e-06）。对照 fp64 正确舍入，native GELU
  在 1,048,576 个元素中仅 2 个 sub-ULP 不一致（exact frac 0.9999980926513672，
  max_abs 5.960464477539063e-08）；要逐位对齐需要厂商/FlagGems owner 提供高精度
  erf/舍入实现。
- **Criteria**：仍 PENDING。需要 owner 明确验收范围：
  1. 接受 `native GELU + FAST_MODE=0` 的数值基线并签收 criteria；或
  2. 要求优化后的 GELU/FAST kernel 也通过固定权重 + 300 步 + 质量后才签收。
  在 owner 决定前，Issue #9 保持 open；已完成的 PASS 只是观察值。

## 26. 端到端质量判据 quality-v1（2026-12-04）

按“端到端精度区别不大即可”的方向，新增 `criteria_quality_v1.json` 和
`numerics_quality_accept.py`：固定验证集 256 queries、global 1024 候选，候选与同 seed
native 比较 retrieval 非劣性：

- MRR 下降 ≤0.005；
- nDCG@10 下降 ≤0.005；
- Recall@10 下降 ≤0.010；
- Recall@1 下降 ≤0.010。

300 步三 seed 的 9 个候选/seed 组合**全部 PASS**：

| seed | gemm dMRR / dnDCG | gelu dMRR / dnDCG | all dMRR / dnDCG |
|---|---|---|---|
| 42 | +0.002239 / +0.000466 | +0.000420 / +0.001407 | +0.001418 / +0.000042 |
| 43 | -0.000676 / -0.000640 | +0.000581 / +0.003677 | -0.002892 / -0.002302 |
| 44 | +0.001589 / +0.000279 | +0.001596 / +0.001484 | -0.001688 / -0.001294 |

- 最大负向 MRR 是 seed43/all 的 -0.002892，仍在 -0.005 内；R@10 最大负向 -0.003906，
  在 -0.010 内。
- 评测输出现在保存了按同一 query 顺序排列的 256 个 global ranks
  （`global_candidates=1024`、`query_order_sha16=32f834975853c413`），
  `quality_bootstrap.py` 用这些 ranks 做配对 bootstrap（seed 0、10000 次）：

| seed/config | dMRR [95% CI] | dnDCG@10 [95% CI] | changed queries |
|---|---|---|---:|
| 42/gemm | +0.002239 [-0.005116,+0.010127] | +0.000466 [-0.005602,+0.006946] | 21/256 |
| 42/gelu | +0.000420 [-0.006545,+0.007133] | +0.001407 [-0.004379,+0.007350] | 27/256 |
| 42/all | +0.001418 [-0.009781,+0.012497] | +0.000042 [-0.009610,+0.009801] | 39/256 |
| 43/gemm | -0.000676 [-0.006995,+0.005453] | -0.000640 [-0.005523,+0.004013] | 11/256 |
| 43/gelu | +0.000581 [-0.008064,+0.009506] | +0.003677 [-0.004149,+0.011732] | 19/256 |
| 43/all | -0.002892 [-0.012487,+0.006857] | -0.002302 [-0.009780,+0.004965] | 26/256 |
| 44/gemm | +0.001589 [-0.001451,+0.005198] | +0.000279 [-0.003487,+0.003883] | 11/256 |
| 44/gelu | +0.001596 [-0.006896,+0.010724] | +0.001484 [-0.005708,+0.009221] | 20/256 |
| 44/all | -0.001688 [-0.010217,+0.007590] | -0.001294 [-0.009182,+0.007054] | 20/256 |

- 所有区间跨 0；256 个 query 中仅 11–39 个排名发生变化。但 **9 组中有 8 组的 MRR
  95% 区间下界低于 -0.005**（仅 seed44/gemm 为 -0.001451），所以区间仍容许超过门槛的
  下降；`quality-v1` 是**固定验证集的点估计验收**，不是 95% 非劣性检验。
- `numerics_quality_accept.py` 现在从 `global_ranks` 重算 MRR / nDCG@10 / Recall@1 /
  Recall@10 / Recall@5，核对归档值并用重算值比较阈值；同时拒绝 NaN、空 seeds/configs、
  1 条 query、`loaded=null`、query/candidate 顺序哈希不一致、候选数不是 1024、
  checkpoint seed/steps/config/label/file 不匹配、缺一组证据。
- native 侧也做同样身份校验：`label == {seed}_{tag}_native`、`loaded.file` 包含
  `-{seed}/trajectory/native/final.pt`、steps/seed 匹配。把候选记录冒充 native 的实际
  输出是 `FAIL`：`label='s43_300_all', expected s43_300_native`，且
  `checkpoint file '.../trajectory/all/final.pt' is not the native record`。
- `test_quality_counterexamples.py` 实际输出（13 项）：完整 9 组 PASS；NaN/空选择/
  1 query/loaded null/顺序/候选数/seed/“改 ranks 保留旧指标”/“改 ranks 同步更新指标”/
  “同 seed native 冒充候选”/“候选冒充 native”均 FAIL；缺一组 PENDING。日志：
  `logs/numerics-2026-12-04-quality-counterexamples.log`。
- owner 于 2026-12-04 审阅后确认（“感觉差不多 提交回复吧”），`quality-v1` 记为
  owner-approved；最终 `overall PASS / exit 0`。这是**端到端质量验收**，不是 kernel
  数值修复：FAST/GELU 的逐张量/逐步严格判据仍不能通过。
- 证据：`criteria_quality_v1.json`、`numerics_quality_accept.py`、
  `results/numerics-2026-12-03-quality-300step/quality_verdict.json`、
  `logs/numerics-2026-12-04-quality-accept.log`。
