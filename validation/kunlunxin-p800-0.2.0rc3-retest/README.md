# kunlunxin-p800 0.2.0rc3 复测（2026-12-29）

按 rc3 三平台复测计划的干净复跑：rc3 包 sha256 790fa8f6… 校验 → 解压（无 .git）→ pip install -e . → validate（23/1/1，8.65s）→ install-and-test reranker-last-token-logits（事务 93689243…，7/7 rc=0）→ 默认回滚 → status 无残留（transactions=[] / drift=[]）。

数值与 rc1 两轮及 11-26 归档逐位一致（bf16 0.0 / fp32 2.384185791015625e-07 / benchmark 29.94 & 40.61 GiB）。无 Git bundle 修复生效：rebuild_bundle_git.py 配方在 rc3 不再需要。

回执：Issue #31 comment 8179546083。环境：卡 3、torch 2.9.0+cu129 / triton 3.0.0 / XPU-SMI 5.0.21.47、Python 3.10.18。
