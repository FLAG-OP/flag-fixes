# kunlunxin-p800 0.2.0rc4 复测（2026-12-29，最终 qualifying 包口径）

rc4 包 sha256 f82e9109… 校验 → 无 .git 解压 → pip install -e . → validate（23/1/1，8.85s）→ install-and-test reranker-last-token-logits（事务 b017791f…，7/7 rc=0，8m40s）→ 默认回滚 → status 无残留。

PR #36 生产验证：rc4 tarball/checksums/manifest 字节码条目均为 0。数值与 rc1/rc3 及 11-26 归档逐位一致（bf16 0.0 / fp32 2.384185791015625e-07 / benchmark 29.94 & 40.61 GiB）。

卫生项：src/flag_fixes/__init__.__version__ 仍为 0.2.0rc1（非阻断，与昇腾回执一致）。

回执：Issue #31 comment 8181599703。环境：卡 3、torch 2.9.0+cu129 / triton 3.0.0 / XPU-SMI 5.0.21.47、Python 3.10.18。
