# kunlunxin-p800 0.2.0rc1 复测（2026-12-28）

按 Issue #31 更正安装口径（comment 8153854254）的干净目录复跑：
bundle（sha256 9287ceeb… 校验）→ pip install -e . → validate → install-and-test reranker-last-token-logits（7/7 rc=0）→ 默认回滚（rolled_back=true，事务 21db3f0b…，目标文件回到 before hash 501470249c…）。

数值与 12-26 首测及 11-26 归档逐位一致（bf16 0.0 / fp32 2.384185791015625e-07 / benchmark 峰值 29.94 & 40.61 GiB）。

## bundle 安装的 git 重建配方

`tar -xzf` 解压后直接 validate 会失败（CLI git 检查需要 gitlink/子模块 HEAD，bundle 无 .git）。
`rebuild_bundle_git.py <bundle-dir>`：父仓库注册 third_party gitlinks（pin 取自 release-manifest.json）+ 8 个子模块按 pin 逐字节重建（write-tree == 远端 tree sha；commit 对象按 +0800 时区复现）。跑完后 validate 通过。

## 文件
- rebuild_bundle_git.py — 配方脚本
- env_snapshot.json — 平台/软件环境快照
- outputs/validate.out、outputs/install-and-test.out — 原始输出（含 install-and-test 完整 JSON）
