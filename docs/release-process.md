# 发布流程

## 当前候选版本

`0.2.0rc4` 是源码和验证候选版本。它记录当前 `flag-fixes` 主仓库、固定的第三方 submodule、修复清单、平台 profile 和验证证据，便于在昆仑芯、昇腾、平头哥以及 FlagOS-OP 使用的其他平台上复测。相较 `0.2.0rc1`，该版本包含 PR #32、PR #33、PR #35、PR #36，以及无 Git 元数据 release bundle 的完整安装闭环和字节码过滤修复。

当前候选版本不提供 `verified` 包，也不把源码包视为可直接部署包。Issue #9 的双卡 FSDP2 已经可以运行，但三组 A/B 的合计收益为 `-0.48%`，低于 `1.49%` 的基线波动，稳定加速尚未证实。三卡 `3-rank all_gather` 属当前物理拓扑/平台边界，本轮暂不作为验收前置条件。其余平台反馈和后续复验完成后，才重新评估 verified 资格。

发布状态和证据入口在 [release manifest](../releases/0.2.0rc4/release.yaml) 与 [当前结果汇总](current-status.md)。

## 包类型

| 包 | 内容 | 当前状态 |
| --- | --- | --- |
| `source` | 管理工具、模板、fix 源码、第三方 submodule 展开内容、清单、profile 和文档，不含 `validation/` | 可构建候选包 |
| `validation` | `source` 内容加已提交的验证报告、日志和结果 | 可构建候选包，体积可能较大 |
| `verified` | 只包含满足部署资格和硬件验收的组合 | 当前禁止构建 |

`source` 和 `validation` 包都不自动修改目标 FlagGems、FlagScale 或平台运行时。部署仍须按 fix 清单执行显式 `check`、`plan`、`apply`、`verify` 和 `rollback`。

## 构建和校验

在仓库根目录执行：

```bash
python tools/release/build_release.py build \
  --root . --version 0.2.0rc4 --out-dir build/flag-fixes-0.2.0rc4

python tools/release/build_release.py verify \
  build/flag-fixes-0.2.0rc4/flag-fixes-0.2.0rc4-source.tar.gz
```

构建器会检查 tracked 文件和 submodule 工作树，展开每个 submodule 的固定 commit，生成包内 `release-manifest.json` 和 `checksums.sha256`，并生成同名包外校验文件。候选 manifest 的 `source_commit` 使用 `build-time`，构建器会将实际 HEAD 写入包内 manifest，避免把包含自身的 Git 提交哈希硬编码进文件。构建结果不应依赖 GitHub 自动生成的源码压缩包，因为那类压缩包不保证包含 submodule 内容。

Python wheel 是管理 CLI 的独立制品，可使用 `python -m build` 生成。它不包含平台 fix 源码和验证证据。

## 发布门槛

1. `flag-fixes validate` 通过，且 manifest、patch hash、snapshot hash 和 submodule 指针一致。
2. source 包通过离线校验，validation 包中的报告能够回溯到明确的源码 commit、设备、驱动、输入规模、命令和结果。
3. 目标平台完成单项和组合验收，精度与性能口径分别记录。
4. 只有 `deployable=true` 且 `hardware_status=passed` 的条目可以进入未来的 verified bundle。
5. Issue #9 当前可记录为两卡功能通过、稳定收益未证实。三卡保持未测和平台边界状态，平台或互联条件变化后再单独复测。

普通 Python CI 通过不代表设备通过。旧 release 固定的 submodule 指针不随上游后续更新变化。

## 平台反馈后续工作

平台负责人需要提交设备型号、驱动和软件版本、精确命令、输入规模、随机种子、精度结果、端到端耗时、重复次数和原始日志。发布负责人将结果写回 `validation/`、平台 bundle 文档和 release manifest，再决定是否生成新的候选版本或 verified bundle。
