# 诊断：PPU 上 MetaCLIP-2 Huge quickgelu x-benchmark 的 `Triton Error [HGGC]: an illegal memory access`

## 1. 症状与原始报错

`x-benchmark` 跑 `facebook/metaclip-2-worldwide-huge-quickgelu`（ViT-H/14，
hidden 1280、16 heads、**head_dim=80**，text 塔 seq 77）时崩溃：

```
File "/usr/local/lib/python3.12/site-packages/triton/backends/ppu/driver.py", line 660, in __call__
RuntimeError: Triton Error [HGGC]: an illegal memory access was encountered
```

环境：PPU ZW810E、HGGC 13.0、`CUDA_LAUNCH_BLOCKING=1`。栈定位于
`driver.py:660` 的 `self.launch(...)` —— 即 HGGC 运行时在**当次 kernel
launch** 失败，崩溃点就是当时启动的那个 kernel。

## 2. 定位过程（本机同款 PPU 实测）

本机同款设备（ZW810E / HGGC 13.0 / FlagGems 5.4.0+g0d95c2092 / Triton
3.6.0 flagtree ppu fork）分层复现：

1. **基础算子分步**（conv / layer_norm / addmm / quickgelu / 连续 qkv 的
   sdpa，fp32/bf16 × B=1/8/32）：全部通过，数值对照 CPU 最大偏差 fp32
   6e-07。干净输入路径无问题。
2. **真实模型路径差异项**：MetaClip2Attention 的 q/k/v 是非连续 view
   （stride 如 `(295680, 80, 3840, 1)`）；text 塔 causal。对
   连续/非连续 × causal/attn_mask × fp32/bf16 共 7 个变体逐一验证：全部
   通过（bool/-inf mask 与 CPU 参照偏差 4.8e-07）。
3. **完整 MetaClip2Model**（随机权重、全冷 `FLAGGEMS_CACHE_DIR`/
   `TRITON_CACHE_DIR`、`CUDA_LAUNCH_BLOCKING=1`）：fp32/B=32 与 bf16/B=32
   各 2 轮前向全部通过 —— 本机 driver 下**无法直接复现崩溃**。

## 3. 根因：超共享内存上限的 `_attn_fwd` autotune 配置

扫描本机全部 Triton 编译缓存（`/root/.triton` + 两个冷启动复现缓存，共
4416 个带 `shared` 字段的编译产物，见 `results/shared_mem_scan.json`），
发现 **42 个超过设备上限（262144 字节 = 256KB）的编译产物，全部是
`_attn_fwd`**：

| shared (bytes) | num_warps | 特征 |
| -------------- | --------- | ---- |
| 720896 | 8 | `_attn_fwd`，fp32，BLOCK_M=128, BLOCK_N=128 |
| 524288 | 8 | 同上（num_stages=4 / PRE_LOAD_V 变体） |
| 393216 | 8 | 同上（num_stages=3） |

产生这些配置的正是 metaclip-huge 的形状：head_dim=80 → `_attn_fwd`
HEAD_DIM pad 到 128；text 塔 KV seq 77 → BLOCK_N=128 tile；vision 塔
S=257 → BLOCK_M=128。head_dim=80 不在 flash sdpa 支持列表
(16/32/64/96/128/192/256) 内，transformers sdpa dispatch 实测走
`_scaled_dot_product_efficient_attention`，即进入 FlagGems
`flag_gems/ops/attention.py` 的 `_attn_fwd` autotune。

关键事实链：

- PPU 的 `ppu-llc` **编译期不拒绝**超共享内存的配置，超限只体现在编译
  metadata 的 `shared` 字段（同一份 metadata 在 NVIDIA 后端会在编译期
  被 `OutOfResources` 拒绝）。
- Triton 运行时在 `_init_handles` 里有 `metadata.shared > max_shared_mem`
  检查，但这发生在**首次 launch 时**（`driver.py:660` 之前）：本机
  driver 1.5.1 上该检查干净抛 `OutOfResources`，autotuner 捕获后把配置
  记为 inf 跳过（`TRITON_PRINT_AUTOTUNING=1` 实测：
  `Autotuning failed with out of resource: shared memory, Required:
  524288, Hardware limit: 262144`），所以本机不崩。
- 故障容器（同款 PPU / HGGC 13.0，上游 flagos-ai/FlagGems#9402 环境表同
  款硬件）对同样的场景报 `Triton Error [HGGC]: an illegal memory access
  was encountered` —— 即**在旧驱动/运行时组合上，超限 kernel 的 launch
  不是干净失败，而是内存破坏**。是否安全取决于驱动版本，这是一个防御
  缺口，且崩溃点（冷启动 autotune benchmark 期间）与 #9402 描述的
  “mm 冷启动 autotune 间歇 illegal memory access” 完全一致。

## 4. 修复方案

在 `flag_gems/utils/libentry.py` 的 `LibTuner`（FlagGems 所有 autotune
算子的基类，默认 autotune 与 FlagTune 两条基准路径都经过
`LibTuner._bench`）覆写 `_bench`：

- benchmark 每个候选配置前，先 `JITFunction.run(..., warmup=True)` **仅
  编译、不 launch**，读编译产物 `metadata.shared` 与
  `driver.active.utils.get_device_properties(device)["max_shared_mem"]`
  比较；
- 超限配置直接记 `[inf, inf, inf]` 跳过，**从不发起 launch**；
- 预编译本身失败则回退原路径（不改变既有异常语义）。

判定依据从“驱动 launch 时是否报错”（设备相关、驱动相关）改为“编译
metadata 与设备属性”（确定性），对 `_attn_fwd`（本问题）和
mm/mm_out（#9402）等所有 LibTuner 算子的冷启动 autotune 一并生效。

## 5. 影响层与依赖

- 只影响 `flag_gems/utils/libentry.py` 的 autotune 基准阶段；配置缓存
  命中路径（`check_disk_cache` / `ConfigCache`）与非 autotune 单配置路径
  不变。
- 预编译结果落 Triton kernel 缓存，正式 benchmark 命中缓存，额外开销
  近似为零。
