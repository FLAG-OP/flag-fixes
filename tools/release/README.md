# Release tools

`build_release.py` 构建可离线校验的 `source` 和 `validation` tarball。它会固定主仓库 commit、展开已初始化的第三方 submodule、写入 release manifest 和 SHA-256 校验清单。

```bash
python tools/release/build_release.py build \
  --root . --version 0.2.0rc1 --out-dir build/flag-fixes-0.2.0rc1

python tools/release/build_release.py verify \
  build/flag-fixes-0.2.0rc1/flag-fixes-0.2.0rc1-source.tar.gz
```

`--kind source` 或 `--kind validation` 可以单独构建一种包。`verified` 类型会被明确拒绝，直到 release manifest 中记录的平台反馈和硬件验收达到发布门槛。
