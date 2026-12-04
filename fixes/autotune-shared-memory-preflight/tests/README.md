# 验证入口

- `test_preflight_guard.py` — CPU 回归（无需设备；退出码：0 通过 / 1 断言失败 / 2 缺依赖 SKIP，非零以便 `verify` 正确判定）。用 stub `JITFunction.run`
  与 `triton.runtime.driver.active` 验证 `LibTuner` 预检逻辑的五个分支：
  超限配置被判定为跳过、未超限不跳过、无 shared 元数据不跳过、预编译失
  败回退原路径、`_bench` 对超限配置返回 `[inf, inf, inf]` 且不进入父类
  benchmark。运行：`python3 tests/test_preflight_guard.py`（或 pytest），
  需要可导入的 flag_gems + triton，无需 GPU。
- `repro_shared_memory_preflight.py` — PPU 复现/回归（需要一块 PPU/CUDA
  设备）。以故障形状（B=1,H=16,S=77,D=80、fp32、非连续 view、causal）跑
  FlagGems sdpa，全新 `FLAGGEMS_CACHE_DIR` 强制完整 autotune。断言：前向
  成功且有限、与 CPU 参照一致、无 illegal memory access、且预检至少跳过
  一个超限配置（修复前该断言失败：超限配置被 launch、由驱动拒绝）。冷
  Triton 缓存下约 30–60 分钟（每个 `_attn_fwd` 配置编译 1–2 分钟），热缓
  存数分钟；`TRITON_CACHE_DIR` 指向复用目录可加速。

调用层级说明：本修复位于 autotuner 层（`flag_gems/utils/libentry.py`），
高于单个 kernel、低于 Torch dispatch；CPU 回归覆盖修复逻辑分支，PPU 脚
本覆盖真实 autotune 全流程与故障形状的 dispatch 路径。kernel 自身未改
动，故不附单 kernel 数值测试；端到端（x-benchmark 整模型）证据见
`reports/validation.md`。
