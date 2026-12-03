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
