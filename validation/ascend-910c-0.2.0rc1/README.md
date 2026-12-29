# 昇腾 910C · 0.2.0rc1 三平台验收 — 本机结果(issue #31 昇腾部分)

平台:release profile `ascend910`(`platform: ascend-910-910c`,release.yaml 中
`pending_feedback`;本报告即其平台反馈证据,状态变更由发布负责人核对后另做)。
本报告按 issue #31 统一回传格式组织;所有命令与原始输出均在 `results/`。
**执行日期 2026-12-27,管理仓库固定在 tag `0.2.0rc1`(commit `b8640aea`)。**

范围说明:本机为 910C 单机 16 卡,无 C2/vLLM 环境,`ascend910-c2-vllm` 不适用
(见结论表);`reranker-last-token-logits` backend 为 kunlunxin,本平台
not-applicable;三卡物理互联结论维持 deferred。管理包安装与 validate 已完成;
**未做任何 apply/安装事务**(唯一 deployable 条目 backend 为 kunlunxin,不在本
平台适用范围),草稿条目全部按 issue 规则走隔离候选树验证,不改变
`draft / deployable=false / hardware_status=unverified` 登记。

## 1. 平台和软件环境快照

完整快照:`results/env-snapshot.json`。要点:

| 项 | 值 |
| --- | --- |
| 主机 | `npu1-27`,aarch64,kernel 5.10.0-216 (openEuler 22.03SP4) |
| 设备 | 16 × Ascend910(PCI `0xD803`,`Ascend910_9382` 世代,64GB HBM/卡),`/dev/davinci0-15` |
| 驱动/固件 | npu-smi 26.1.1,driver 26.1.1,firmware 9.0.0.9.220 |
| CANN | 9.0.0(V100R001C10SPC001B250) |
| Python / Torch | 3.11.15;torch 2.10.0+cpu;torch_npu 2.10.0 |
| Triton | flagtree 0.6.1+ascend3.5(仓库口径 "triton 3.5.1") |
| FlagGems 基线树 | `c107b318`(v5.3.5-3-gc107b31,pristine;`results/` 中 `/tmp/opencode/FlagGems-pristine` 为其本地副本,0 dirty) |
| FlagGems 候选树 | 同 HEAD + 未提交修复(gelu/one_hot/lift_fresh/pow/argmin/pointwise_dynamic),副本 `results/` 中逐文件 hash 见 `results/candidate-tree-hash-proof.json` |
| 管理仓库 | tag `0.2.0rc1`,`validate` 通过(23 fixes,1 deployable,1 hardware_verified) |

复现:`git clone --recurse-submodules … && git checkout 0.2.0rc1 && pip install -e . && flag-fixes --root . validate`(输出 `results/validate.json`)。设备侧命令统一使用
`PYTHONPATH=<tree>/src` 影蔽 + `ASCEND_RT_VISIBLE_DEVICES=<dev>` 固定单卡 +
`ASCEND_LAUNCH_BLOCKING=1`(精度轮)。

## 2. show / check / plan 记录(逐项)

`results/show/<fix>.json` ×8;pristine 树 `results/check-pristine/` 与
`results/plan-pristine/` ×8;候选树 `results/check-candidate/` ×8(全部"基线
不匹配"退出,即候选树=修复后内容的形式证明)。

适配前(0.2.0rc1 原始 pinned 状态)的 4 项失败及原因:

| 条目 | check 失败阶段 | 原因 |
| --- | --- | --- |
| gather-5746 | baseline checksum | 基线文件(453ce528…)已不存在:c107b318 已合入同内容修复(eec2d2b) |
| lift-fresh-5743 | patched checksum | patch 产出 ≠ 声明快照(署名注释行) |
| one-hot-5802 | patched checksum | 同上 |
| cann-pow-promotion | 目标未声明 | 原始 patch 为 normal diff 且无 targets |

**2026-12-27 适配后**(清单变更分支,4 个源仓库新 commit):上述 4 项与
gelu-5867 的 `check`/`plan` 全部通过,记录在
`results/post-adaptation/`(gather 用合入前基线合成树,cann-pow 用 triton 前置
态合成树)。适配本身随独立的清单变更 PR 提交(见"结论"节)。

## 3. 候选树 patch/hash 证明

`results/candidate-tree-hash-proof.json`:7 个目标文件 ×(pristine=
catalog before ✓ / candidate=catalog after ✓),两个如实标注的例外:
lift_fresh.py(+1 署名行)、lift_fresh_copy.py(−2 署名行)——行为无关,见
lift-fresh 结论;gather.py 两树相同(上游已合入)。

## 4. 精度回归与 e2e(候选树,固定单卡)

原始日志:`results/device/<fix>/<label>/<script>.log`(+`.rc`)。三进程重复
口径本轮未做(单进程 + 声明脚本自身判定);dtype/shape 矩阵在各脚本日志内。

| 条目 | before(pristine) | after(候选树) | 判读 |
| --- | --- | --- | --- |
| pointwise-5739 | repro/repro_matrix PASS;**test_red FAIL(12 用例矩阵)**、guard_sidecheck FAIL | **4/4 PASS**(repro、test_red、guard_sidecheck、repro_matrix) | 修复有效:强制 bptr 12 用例矩阵失败→全过 |
| one-hot-5802 | repro 打印缺陷复现(**inference_mode RecursionError,GEMS 触发 145 次**);test_red **rc=134 abort**;acceptance FAIL | **3/3 PASS**(含 7 场景 acceptance ALL SCENARIOS PASS) | 修复有效 |
| lift-fresh-5743 | 3 个脚本全部 **rc=134(SIGABRT,GIL/abort 级崩溃)** | **3/3 PASS**(28 用例 standalone + 13 项 gap_checks) | 修复有效:崩溃→干净通过 |
| arith-5732 | 数值 **14/14 PASS**;AST 链式 or = **3**(triton 3.2 场景 FAIL) | 数值 **14/14 PASS**;AST 链式 or = **0** | 数值两树一致;原始编译崩溃场景(triton 3.2/ascend3.2)本栈不复现,静态判据修复后满足。注意:`test_pow.py:66` 硬编码 `/root/FlagGems` 路径,AST 判据由 `results/device/arith-5732/chained-or-ast-corrected.json` 以正确路径补齐 |
| gelu-5867 | **4/4 PASS(缺陷在本栈不复现)** | 4/4 PASS | 目标缺陷(CANN pow int/constexpr 指数 KeyError 编译失败)绑定旧版 triton/CANN;CANN 9.0.0 + flagtree 0.6.1 上 before/after 数值等价,修复后全量回归通过 |
| gather-5746 | (n/a:基线已合入) | in-tree **3/3 PASS**(repro + 15 用例 standalone + rank1-6 覆盖) | 上游合入版行为验证通过;条目 patch 仅适用合入前基线 |
| pow-square-ascend | — | `flag-fixes verify` **6/6 命令 rc=0**(`results/device/pow-square-ascend/verify-2026-12-27.{json,log}`,source_commit=`b8640aea` 0.2.0rc1,source_dirty=false;含 repro/regression 68 用例/RMSNorm 调用方 16 项/harness 负例 8 场景/离线负例 21 场景/bench) | 与 2026-12-16 记录一致;平台验收层面 verified(见结论表边界) |

## 5. 最小性能对比(pristine vs 候选树)

`results/perf/<fix>/<label>/bench_perf.py.log`(+`.rc`);pow-square 的 bench 在
verify 的 `pow-square-bench` 命令内(其 JSON 含 native/gems/RMSNorm 块
p50,口径与 12-16 一致)。与 2026-12-08 平台基线轮(gems_full 13/18 慢
3.24–6.30×,host enqueue 114–131µs)相比,本轮为**逐 fix 最小口径**,不重复
18 项全矩阵。单进程单轮,数值作量级参照,不作验收门:

| 条目 | before(pristine) | after(候选树) | 判读 |
| --- | --- | --- | --- |
| gelu-5867 | gems gelu 110.6–112.0µs(native 11.9–12.2µs);int/float pow 对照差 0% | 113.2–113.9µs(native 10.5–10.6µs);int/float 差 0% | 修复后与修复前同量级(±2% 噪声),无回归 |
| one-hot-5802 | composite 5,435/562.7µs vs Triton 188.9/117.4µs;值域校验 338.8µs/次 | composite 5,654/561.8µs vs 188.2/116.9µs;校验 333.2µs/次 | 两树一致;校验成本与 README 声明相符 |
| pointwise-5739 | B 123.3µs / C 149.3µs、(4096,1)+(1,4096) 356.2µs | B 124.7µs / C 152.1µs、391.6µs | 修复对默认配置 no-op,两树同量级 |
| lift-fresh-5743 | **bench rc=1:rtKernelLaunch execution failed(缺陷复现)** | 大 (1024,1024,16) 67MB:lift_fresh 72.5µs ≈ 2.67× clone(1,851 GB/s);A 组早退开销 ~1× | 修复前 kernel launch 崩溃,修复后带宽合理、无额外开销 |
| gather-5746 | (n/a) | in-tree contiguous 80.5ms/iter(大 workload) | in-tree 行为/性能采样正常 |
| pow-square-ascend | — | bench 在 verify 内:native pow wall 0.0439 / gems 0.1472ms;RMSNorm 块 native 0.1298 / gems 0.2744ms(与 12-16 同口径) | 收益比例不作为该精度修复的验收标准(不变项) |

## 6. 失败项、边界与下一步

| 项 | 失败/缺口 | 阻塞部署? | 下一步 |
| --- | --- | --- | --- |
| arith-5732 harness | test_pow.py 硬编码绝对路径 | 否(判据已补齐) | 源仓库后续 commit 去硬编码(已记录,不阻塞本轮) |
| lift-fresh 候选树 | 与声明快照差 3 行署名注释 | 否(行为无关) | 平台侧下次重建候选树时对齐快照字节 |
| gelu-5867 / cann-pow-promotion | 目标缺陷不在本栈复现 | 否 | 条目保留,面向旧 triton/CANN 基线;`gelu-5867` 的版本边界已写入 notes |
| `ascend910-c2-vllm` | 无 C2 环境 | 不阻塞本平台 | 真实 C2 环境单独补充,不外推 |
| 全矩阵性能/整模型 x-benchmark | 本轮未做(逐 fix 最小口径) | 否 | 按 `validation/ascend-910c-problem29` 的 18 项矩阵口径另行安排 |
| FSDP2/HCCL 多卡 | 本轮未做(12-08 轮已通过 2 卡 DDP/FSDP2 native) | 否 | 部署资格审核如需多卡证据,引用 12-08 记录或复跑 |

## 7. 逐条结论(issue #31 词表)

| 条目 | 结论 | 依据 |
| --- | --- | --- |
| pow-square-ascend | **verified**(平台单 fix 口径) | verify 6/6(0.2.0rc1) + 12-16 全链路(基线 hash/精度/性能/回滚闭环);`deployable` 翻转按 issue #31 要求**另开清单变更**,不在本报告内 |
| pointwise-5739 | **verified**(候选树精度/e2e) | before→after 配对失败消失;性能见 §5 |
| one-hot-5802 | **verified**(候选树精度/e2e) | RecursionError/崩溃 → 全过 |
| lift-fresh-5743 | **verified**(候选树精度/e2e;带署名注释字节差披露) | SIGABRT → 全过 |
| arith-5732 | **verified**(数值 + 静态判据);原始崩溃场景在本栈 **not-applicable** | 14/14 数值一致 + AST 3→0 |
| gelu-5867 | **not-applicable**(目标缺陷本栈不复现)+ 修复后回归 **verified** | before/after 8/8 PASS |
| gather-5746 | **verified**(in-tree,上游已合入);条目 patch 对当前基线 **not-applicable** | 3/3 in-tree + hash 证明 |
| cann-pow-promotion | **not-applicable**(修复已逐字节集成于本机 flagtree 0.6.1+ascend3.5) | `triton/language/extra/cann/libdevice.py` 集成实现与 patch 逐字节一致;适配后 hash/patch 声明完整 |
| reranker-last-token-logits | **not-applicable**(backend=kunlunxin) | fix.yaml backends |
| ascend910-c2-vllm | **not-applicable**(无 C2 环境) | — |

"verified" 一律指**平台验收层面证据完整**(固定基线 + 精度 + 性能/回归 +
失败配对),不自动改变 catalog 的 `hardware_status`/`deployable`;这些字段变更
按仓库流程走清单变更 PR 并由维护者审核。

## 8. 配套材料

- 管理工具记录:`results/{validate.json,env-snapshot.json,show/,check-*/,plan-pristine/,post-adaptation/}`
- 设备证据:`results/device/`(精度)与 `results/perf/`(最小性能)
- 来源适配(独立清单变更 PR):4 个源仓库新 commit(onehotFIX `a7f32dad`、
  liftfreshFIX `a580c03f`、gatherFIX `45129ad2`、geluFIX `eb9e7a71`)+
  catalog/submodule/docs 同步更新,`validate` 通过
- PR #8(ZW810E)后续工作准备材料:`validation/thead-zw810e-round2/`
  (与本平台无设备依赖关系,仅同批整理)
