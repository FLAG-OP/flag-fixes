# 回归环境与命令

- 设备：PPU ZW810E（`max_shared_mem` 262144 字节），HGGC 13.0，driver 1.5.1。
- 软件栈：FlagGems 基线 `0d95c20928ae2002d7d51f6d2df3307eb11bd8a3`
  （5.4.0+g0d95c2092，`/opt/FlagGems` git 仓库），torch 2.11.0，
  Triton 3.6.0（flagtree ppu fork），transformers 5.19.0，python 3.12。
- 应用 patch：`cd /opt/FlagGems && git apply
  <fix>/patches/autotune-shared-memory-preflight.patch`
  （`src/flag_gems/utils/libentry.py`）
- 验证以 `PYTHONPATH=/opt/FlagGems/src` 使 patched 源码生效；对照运行不
  设 PYTHONPATH（用未 patch 的 site-packages）。

## 命令

```bash
# 1) CPU 回归（无需设备）
PYTHONPATH=/opt/FlagGems/src python3 tests/test_preflight_guard.py

# 2) PPU 复现/回归（故障形状；全新配置缓存强制 autotune）
CUDA_VISIBLE_DEVICES=7 TRITON_CACHE_DIR=/path/to/warm_cache \
  python3 tests/repro_shared_memory_preflight.py

# 3) 修复前对照（同形状、未 patch、TRITON_PRINT_AUTOTUNING=1）
PYTHONPATH= CUDA_VISIBLE_DEVICES=7 TRITON_PRINT_AUTOTUNING=1 \
  FLAGGEMS_CACHE_DIR=/tmp/before_ff python3 - <<'PY'
import torch, flag_gems
flag_gems.enable(); torch.set_default_device("cuda:0")
qkv = torch.randn(1, 77, 3, 16, 80)
q, k, v = (t.permute(0, 2, 1, 3) for t in (qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]))
o = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
torch.cuda.synchronize(); print("OK", tuple(o.shape))
PY

# 4) 完整模型回归（随机权重，无需下载）
CUDA_VISIBLE_DEVICES=7 CUDA_LAUNCH_BLOCKING=1 \
  FLAGGEMS_CACHE_DIR=/tmp/cold_ff TRITON_CACHE_DIR=/tmp/cold_triton \
  python3 full_model.py fp32 32
```

## 结果目录

- `shared_mem_scan.json`：编译缓存 shared 内存扫描（根因证据）。
- `fixtest_before_excerpt.log` / `fixtest_after_excerpt.log`：修复前/
  后同形状 autotune 行为摘录。
- `preflight_repro_summary.json`：PPU 回归脚本输出摘要。

## 5) 当前驱动 before/after 基线对照（复审完成目标 1-3）

```bash
# before（未 patch 基线；确认 site-packages libentry sha256 = before_sha256）
sha256sum /usr/local/lib/python3.12/site-packages/flag_gems/utils/libentry.py
env -u PYTHONPATH CUDA_VISIBLE_DEVICES=7 FLAGGEMS_CACHE_DIR=$(mktemp -d) \
  TRITON_CACHE_DIR=/path/to/warm_cache TRITON_PRINT_AUTOTUNING=1 \
  timeout 3500 python3 tests/before_after_baseline.py > baseline_before.log 2>&1

# after（patched）
PYTHONPATH=/opt/FlagGems/src CUDA_VISIBLE_DEVICES=7 FLAGGEMS_CACHE_DIR=$(mktemp -d) \
  TRITON_CACHE_DIR=/path/to/warm_cache TRITON_PRINT_AUTOTUNING=1 \
  timeout 3500 python3 tests/before_after_baseline.py > baseline_after.log 2>&1

# after 缓存命中复跑（同一 FLAGGEMS_CACHE_DIR）
PYTHONPATH=/opt/FlagGems/src CUDA_VISIBLE_DEVICES=7 FLAGGEMS_CACHE_DIR=<同 after> \
  TRITON_CACHE_DIR=/path/to/warm_cache TRITON_PRINT_AUTOTUNING=1 \
  timeout 3500 python3 tests/before_after_baseline.py > baseline_cachehit.log 2>&1
```

2026-12-05 实测（GPU7→11）：before 8 次 launch 期 OutOfResources 拒绝 /
0 预检跳过；after 0 次 / 预检跳过（告警去重 3 条）；缓存命中复跑 0 次
benchmark、前向有限；三次运行均无 illegal access。明细见
`before_after_baseline.{md,json}` 与 `baseline_*_run.log`。
注意：fp32 大 artifact 的 ppu-llc 编译可达数分钟/个，运行前脚本内置
3300s faulthandler 自保护（超时 dump 全线程栈并退出）。

判据自动判定（复审 2026-12-06）：基线脚本带 `--expect before|after|cachehit`
运行时按日志证据判定退出码（before：两目标算子各 ≥1 次 launch 期
OutOfResources 且 0 预检跳过；after：0 次 OOR 且各 ≥1 次预检跳过；
cachehit：两目标算子 0 次重 benchmark；前向超容差 attn 1e-5 / mm
1e-3 判失败）。判据已用本目录归档日志在 CPU 验证（无需设备）：

```bash
python3 tests/test_baseline_judge.py   # 9/9 PASS（含 nan 误差与 patched 标记篡改反例）
```

上表三次运行若以判定模式重放：before 采集满足 before 判据、after 满足
after 判据、cachehit 满足 cachehit 判据（`--judge-from-log` 重放验证）。
