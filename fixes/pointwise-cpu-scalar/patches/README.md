# 最小 patch

- `pointwise-cpu-scalar.patch`：在干净基线
  FlagGems `0d95c20928ae2002d7d51f6d2df3307eb11bd8a3`（v5.4.0-2-g0d95c2092）
  上 `git diff` 生成，仅含两个文本文件修改：
  - `src/flag_gems/utils/pointwise_dynamic.py`（+25）
  - `src/flag_gems/ops/add.py`（+16/−2）
- SHA256 见 `../fix.yaml` 的 `patches`；基线 `git apply --check` 干净，
  应用后内容与 `../src/` 快照逐字节一致。
