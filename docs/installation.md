# 安装与恢复

从 Git checkout 获取仓库时使用 `git clone --recurse-submodules`。也可以直接使用 release 的
`flag-fixes-<version>-source.tar.gz`，它已经包含固定的三方源码和本地 fix，不需要再单独下载
任何 xxFix 仓库。解压 release bundle 后直接运行 `python -m pip install -e .` 和
`flag-fixes --root . validate`，CLI 会用包内的 `release-manifest.json` 与 `checksums.sha256`
完成只读完整性校验，不要求手工重建 Git 元数据。CLI 仍需要可写的目标源码树。

`check`/`plan` 接受 fix ID 列表与 `--target`，目标是包含 `src/flag_gems/` 的 FlagGems 根目录。两个命令执行同一流程：首先检查精确的修复前文件 hash 和 patch，在临时树预演，并检查修复后 hash，不写入目标模块。目标已是修复后内容时会基线不匹配；请用 verify 验收已修改目标。草稿可用于检查，但不允许 apply。gather/lift_fresh/one_hot/cann-pow-promotion 的 patch/快照一致性已于 2026-12-27 适配完成（统一 diff + 声明 targets），预演在匹配基线上通过：gather-5746 需要合入前基线（`gather.py.orig` = 453ce528…，修复已随上游 FlagGems c107b318 合入），cann-pow-promotion 的 `--target` 为 triton 包所在目录；pointwise-5739 是通过来源一致性检查的示例，但仍未获部署资格。见 [来源审计](source-audit.md)。v1 拒绝所有共享目标文件的修复组合，即使设想有 bundle 也不放行。

`apply` 只允许可部署条目；停止使用目标环境的应用后执行。锁定、复核 hash、记录恢复日志和备份后替换文件。状态目录在目标根的 `.flag-fixes-state/`，不要手工删除其备份。`status` 只读取记录。

`rollback` 按事务逆序恢复。若目标文件已被其他人修改，会拒绝覆盖，需要先协调这些修改。安装后启动新进程；不要依赖运行中已导入模块热更新。

`verify <id> --target <root> --python <device-python> [--timeout <seconds>]` 显式运行清单声明的验证。先核对目标文件为精确修复后内容，再执行声明的命令。未声明命令或缺少设备不算通过。结果只打印 JSON，不回写安装事务的 verification 字段（仍为 not-run），也不修改目录 hardware_status；可将 stdout 保存为验收材料。验证可能需要源仓库额外的 Torch、Triton、模型等依赖，应先阅读该条目说明。`--timeout`（或清单里的 `timeout_seconds`）到点时命令被直接终止；命令从环境变量 `FLAG_FIXES_COMMAND_TIMEOUT` 得知这个预算，会启动子进程的命令应在此之前自行超时并清理，详见清单规范。

`install-and-test <id> --target <root> --python <device-python> [--timeout <seconds>]` 将 `apply`、`verify` 和清理组合为一次操作。默认在验证结束后回滚本次命令新安装的事务，验证失败也会回滚。目标已经安装同一 fix 时不会删除已有事务。需要保留本次安装时才加 `--keep-installed`。该命令只接受清单中已标记 `deployable: true` 的条目，未验证或草稿条目会在安装阶段拒绝。

```bash
flag-fixes --root . install-and-test reranker-last-token-logits \
  --target /path/to/flagscale \
  --python /path/to/device-env/bin/python
```

首版不自动发现 site-packages、不安装厂商软件栈、不提供经过硬件验收的组合包；默认导入清单处于不可部署状态。
release bundle 的管理树可以脱离 Git 运行，目标 FlagOS/FlagGems/FlagScale 源码树和厂商运行时仍需平台环境提供。

第一个走完 check → plan → apply → verify → rollback 并留下记录的本地 fix 是 [reranker-last-token-logits](../fixes/reranker-last-token-logits/README.md)（2026-12-02，记录在该 fix 的 `results/install-2026-12-02.json`）。

## 草稿、合并和单项安装的区别

`status: draft` 表示修复条目的验收材料尚未完整，`deployable: false` 表示管理工具拒绝自动安装；
这不是 GitHub 的 Draft PR 状态，也不表示补丁必然无效。条目可以先以草稿状态合入，后续补齐
负责人、兼容性和平台验证，再通过清单变更开放自动安装。PR 合并不会自动授予部署资格。

单项修复可提供手工 patch 验证路径，例如 [linear-5379 的单项安装说明](../fixes/linear-5379/README.md)。
这种方式用于匹配基线的测试工作树，不生成管理工具安装记录，回退时使用该补丁的反向应用，
不能依赖 `flag-fixes rollback`。单项目录不是独立 pip 包；算子运行仍依赖匹配的 FlagGems 和设备软件栈。
