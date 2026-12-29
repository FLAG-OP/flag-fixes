# 固定来源的安装交付检查

本次初始化对 catalog 中固定 commit 进行只读检查：8 个 submodule 共 9 项 fix。初始化时 5 项 source-checked，4 项 needs-adaptation；**2026-12-27 已完成四项交付物适配（详见[下文](#需要适配的四项已完成的适配)），当前 9 项均为 source-checked**。全部 deployable=false、hardware_status=unverified；未确认任何完整软件栈版本兼容性。

检查方法：校验 submodule 指针和 patch/快照 SHA256，将声明 before_source 文件复制到临时树的 targets[].path，使用 git apply 预演，再与 after_source 的字节及 after_sha256 比较。比较不忽略注释、署名或空白，且不会修改来源仓库。

| fix | 检查状态 | 固定 commit 的 patch | 声明的修复后快照 |
| --- | --- | --- | --- |
| `arith-5732` | source-checked | [arith.patch](https://github.com/FLAG-OP/arithFIX/blob/b73fbf173e1ea1e8ac7ed08316b5f96205ef02a9/arith.patch) | [src/pow.py](https://github.com/FLAG-OP/arithFIX/blob/b73fbf173e1ea1e8ac7ed08316b5f96205ef02a9/src/pow.py), [src/argmin_spacemit.py](https://github.com/FLAG-OP/arithFIX/blob/b73fbf173e1ea1e8ac7ed08316b5f96205ef02a9/src/argmin_spacemit.py) |
| `cann-pow-promotion` | source-checked（2026-12-27 适配） | [libdevice_pow_promotion.patch](https://github.com/FLAG-OP/geluFIX/blob/eb9e7a71f2c4401270fd898fdd66e5ad6339ee60/libdevice_pow_promotion.patch) | [src/libdevice_cann.py](https://github.com/FLAG-OP/geluFIX/blob/eb9e7a71f2c4401270fd898fdd66e5ad6339ee60/src/libdevice_cann.py)（flagtree 集成版）+ [src/libdevice_cann.py.orig](https://github.com/FLAG-OP/geluFIX/blob/eb9e7a71f2c4401270fd898fdd66e5ad6339ee60/src/libdevice_cann.py.orig)（合成前置基线） |
| `copy-kunlunxin` | source-checked | [copy.patch](https://github.com/FLAG-OP/copyFIX/blob/2b348a37fc1bc67c9226eb5371fd5431659f8e83/copy.patch) | [src/copy.py](https://github.com/FLAG-OP/copyFIX/blob/2b348a37fc1bc67c9226eb5371fd5431659f8e83/src/copy.py) |
| `gather-5746` | source-checked（2026-12-27 适配） | [gather.patch](https://github.com/FLAG-OP/gatherFIX/blob/45129ad2d20a35c7610e7809915060cc256a26fa/gather.patch) | [src/gather.py](https://github.com/FLAG-OP/gatherFIX/blob/45129ad2d20a35c7610e7809915060cc256a26fa/src/gather.py)（上游 c107b318/eec2d2b 已合入同内容） |
| `gelu-5867` | source-checked（随 geluFIX 指针前移） | [gelu.patch](https://github.com/FLAG-OP/geluFIX/blob/eb9e7a71f2c4401270fd898fdd66e5ad6339ee60/gelu.patch) | [src/geglu.py](https://github.com/FLAG-OP/geluFIX/blob/eb9e7a71f2c4401270fd898fdd66e5ad6339ee60/src/geglu.py), [src/gelu_and_mul.py](https://github.com/FLAG-OP/geluFIX/blob/eb9e7a71f2c4401270fd898fdd66e5ad6339ee60/src/gelu_and_mul.py), [src/gelu.py](https://github.com/FLAG-OP/geluFIX/blob/eb9e7a71f2c4401270fd898fdd66e5ad6339ee60/src/gelu.py) |
| `lift-fresh-5743` | source-checked（2026-12-27 适配） | [lift_fresh.patch](https://github.com/FLAG-OP/liftfreshFIX/blob/a580c03fc7974fa383bba3b2155e7495f6ca2b87/lift_fresh.patch) | [src/lift_fresh.py](https://github.com/FLAG-OP/liftfreshFIX/blob/a580c03fc7974fa383bba3b2155e7495f6ca2b87/src/lift_fresh.py), [src/lift_fresh_copy.py](https://github.com/FLAG-OP/liftfreshFIX/blob/a580c03fc7974fa383bba3b2155e7495f6ca2b87/src/lift_fresh_copy.py) |
| `mm-bf16-kunlunxin` | source-checked | [mm.patch](https://github.com/FLAG-OP/mmBF16FIX/blob/09967ec546277c8175fe4d1021daeb3e3b3678cd/mm.patch) | [kernel/triton_level.py](https://github.com/FLAG-OP/mmBF16FIX/blob/09967ec546277c8175fe4d1021daeb3e3b3678cd/kernel/triton_level.py) |
| `one-hot-5802` | source-checked（2026-12-27 适配） | [one_hot.patch](https://github.com/FLAG-OP/onehotFIX/blob/a7f32dad21dff226c8c6c778f561443adac0d3c4/one_hot.patch) | [src/one_hot.py](https://github.com/FLAG-OP/onehotFIX/blob/a7f32dad21dff226c8c6c778f561443adac0d3c4/src/one_hot.py) |
| `pointwise-5739` | source-checked | [pointwise_dynamic.patch](https://github.com/FLAG-OP/pointwiseFIX/blob/a6b538daa4b61f8da5e368e92847a45ae79ba856/pointwise_dynamic.patch) | [src/pointwise_dynamic.py](https://github.com/FLAG-OP/pointwiseFIX/blob/a6b538daa4b61f8da5e368e92847a45ae79ba856/src/pointwise_dynamic.py) |

## 需要适配的四项（2026-12-27 已完成的适配）

初始化审计的四项 finding（历史记录，保留）：

- **gather-5746**：patch 应用结果相对 src/gather.py 缺少若干说明注释和署名行，after_sha256 不符。
- **lift-fresh-5743**：两份修复后快照包含 patch 中未含的署名注释，after_sha256 不符。
- **one-hot-5802**：修复后快照在多个守卫附近多出署名注释，after_sha256 不符。
- **cann-pow-promotion**：原始 libdevice_pow_promotion.patch 为 normal diff，v1 仅支持统一 diff；仍需精确目标基线、前后 hash 及可应用 patch。目标包是 Triton，不能套用 FlagGems 根路径。

前三项是来源交付物的字节不一致发现，不声称其算法错误，也不根据注释差异推断其硬件或语义等价性。

### 已完成的适配（2026-12-27）

按"在来源仓库协调 patch 和快照的一致性，取得新 commit"的处理路径完成：

- **one-hot-5802 / lift-fresh-5743 / gather-5746**：在各自源仓库（onehotFIX `a7f32dad`、liftfreshFIX `a580c03f`、gatherFIX `45129ad2`）用 git diff 从既有 pinned 前后快照对（`src/*.orig` → `src/<file>`）重制统一 diff patch；来源仓库的修复代码与快照字节均未改动，仅修复交付物一致性。应用 patch 后与声明 after_sha256 逐字节一致，`check`/`plan` 在对应 before 基线上通过（记录见 validation/ascend-910c-0.2.0rc1/results/post-adaptation/）。
- **cann-pow-promotion**：geluFIX `eb9e7a71` 将 patch 重制为统一 diff 并把目标定位到 flagtree `triton/language/extra/cann/libdevice.py` 的 `pow` 包装——本机 flagtree 0.6.1+ascend3.5 已含逐字节相同的集成实现（含原始署名注释）；声明 targets 与前后 hash（before 为集成版逆向移除 16 行提升块的合成基线 `src/libdevice_cann.py.orig`，after 与本机集成文件逐字节一致），`--target` 语义为 triton 包所在目录。因 geluFIX 为 gelu-5867 与 cann-pow-promotion 共享，gelu-5867 的固定指针一并前移到 `eb9e7a71`（其 patch/快照 hash 不变）。
- **gather-5746 补充**：修复内容已随上游 FlagGems `c107b318`（commit `eec2d2b`，stride-aware gather kernel）合入，上游合入版与本仓库快照仅差 16 行说明注释/署名；本条目 patch 适用于合入前基线（`gather.py.orig` = `453ce528…`）。

安装状态由 needs-adaptation 升为 source-checked 仅表示"指定来源的 patch/快照字节一致"已恢复，不构成设备或版本兼容性声明。submodule 指针、catalog hashes 与本文件由同一清单变更 PR 更新。

## 后续处理与限制

保持原 submodule 固定内容，不直接替来源改 patch。应在来源仓库协调 patch 和快照的一致性，取得新 commit，然后一起更新 submodule 指针、catalog hashes 和证据，经 PR 再检查。

九项 source-checked 条目仍需真实设备和目标环境验收、owner、验证入口及部署审核。本检查使用源仓库声明的原版快照，没有独立证明它们对应某一上游版本，因此 baseline_version/commit 保留 null。历史 README 测量仅为来源报告，不是本仓库复跑。

三方仓库当前未发现独立 LICENSE 文件；来源代码中的已有版权/许可声明原样保留，不据此补写或推断整仓许可证。本仓库工具的许可不覆盖三方内容，正式制品分发前需进一步确认许可。
