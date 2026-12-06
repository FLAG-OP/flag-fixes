# 结果

- `before_after_baseline.md` / `before_after_baseline.json` — **当前驱动
  （driver 1.5.1）before/after 正式软件基线对照**（同一 shape、同一候选
  配置集、同一设备上限）：before=超限配置 launch 后被驱动拒绝（8 次
  OutOfResources），after=launch 前预检跳过（0 次），best config 与前
  向结果完全一致；含缓存命中路径复跑（两个目标算子 0 次重
  benchmark；mul_scalar 调优 1 次非目标算子）。脚本带
  `--expect before|after|cachehit` 日志判据，负例/正例 CPU 验证见
  `tests/test_baseline_judge.py`（5/5）。原始日志见
  `baseline_before_run.log` / `baseline_after_run.log` /
  `baseline_after_cachehit_run.log`；带 `--expect cachehit` 判定模式
  的实跑（JUDGE VERDICT: PASS，exit 0）见
  `baseline_after_cachehit_judged.log`。
- `shared_mem_scan.json` — 全部本地 Triton 编译缓存的 shared 内存扫描摘
  要：超设备上限（262144 字节）的编译产物清单，全部为 `_attn_fwd`。
- `fixtest_after_excerpt.log` — 修复后（patched）`_attn_fwd` autotune 全
  流程日志摘录：超限配置在 launch 前被预检跳过的原始告警行。
- `fixtest_before_excerpt.log` — 修复前（unpatched site-packages）同一
  形状 autotune 日志摘录：超限配置被发起 launch、由驱动在 launch 期
  拒绝（`Autotuning failed with out of resource: shared memory`）。
- `preflight_repro_summary.json` — `tests/repro_shared_memory_preflight.py`
  的运行摘要。
- `guard_regression_rev5.log` — `tests/test_preflight_guard.py` 在复审修
  订 4-5（判定不按对象身份缓存，只缓存设备上限；补齐场景覆盖）后的
  CPU 回归日志：14/14 PASS，含同址复用超限产物被拦、不同设备上限差
  异、多 artifact 混合、legal→over-limit 与 over-limit→legal、全超限
  拒绝 launch 等用例。
- `mm_smoke_excerpt.log` — mm autotune 中 `mm_kernel_general` 超限配置
  被预检跳过的告警摘录（修复同样覆盖 #9402 的 mm 场景）。
- `regression_env.md` — 验证环境与命令记录。

原始长日志保留在验证机 /tmp（冷启动复现约数 GB 编译缓存），不在仓库保
存；本目录只保留有出处的摘录与结构化摘要。
