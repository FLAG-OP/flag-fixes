# Release tools

`build_release.py` 构建可离线校验的 `source` 和 `validation` tarball。它会固定主仓库 commit、展开已初始化的第三方 submodule、写入 release manifest 和 SHA-256 校验清单。

```bash
python tools/release/build_release.py build \
  --root . --version 0.2.0rc2 --out-dir build/flag-fixes-0.2.0rc2

python tools/release/build_release.py verify \
  build/flag-fixes-0.2.0rc2/flag-fixes-0.2.0rc2-source.tar.gz
```

`--kind source` 或 `--kind validation` 可以单独构建一种包。`verified` 类型会被明确拒绝，直到 release manifest 中记录的平台反馈和硬件验收达到发布门槛。

source/validation bundle 展开后不依赖 Git 元数据。`release-manifest.json` 和 `checksums.sha256`
会被 CLI 用于只读校验，因此平台无需重建 gitlink 或 submodule HEAD，也无需再次下载 xxFix 仓库。

源码包安装后，可用管理 CLI 对已批准的单项 fix 做一次性验证。默认会在测试结束后回滚本次安装，设备验证仍依赖目标平台的 Python 和运行时。

```bash
flag-fixes --root . install-and-test reranker-last-token-logits \
  --target /path/to/flagscale \
  --python /path/to/device-env/bin/python
```
