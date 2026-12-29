# 平头哥 ZW810E · 0.2.0rc4 包级回执

按 issue #31(2026-12-29 09:19 状态评论)补齐:**rc4 source 包的 sha256 校验、
无 Git 解压、`pip install -e .` 与 `validate` 记录**。候选树验证、issue13 同口径
workload、精度/性能分析等设备级材料已在
[`validation/thead-zw810e-problem29`](../thead-zw810e-problem29/)、
[`validation/thead-zw810e-round2`](../thead-zw810e-round2/) 与 PR #32 的
`thead-zw810e-round2/` 完成;本回执补齐包版本口径,不重做算子探索。

## 执行记录(2026-12-29,host: npu1-27 aarch64;包级四步与设备无关,validate 仅读目录)

| 步骤 | 命令 | 结果 |
| --- | --- | --- |
| 下载 + sha256 | `sha256sum -c flag-fixes-0.2.0rc4-source.tar.gz.sha256` | **OK**(`results/sha256-verify.txt`) |
| 无 Git 解压 | `tar -xzf … && test ! -d .git` | **通过**(`results/no-git-check.txt`) |
| 安装 | venv `pip install -e .` | flag-fixes **0.2.0rc4**(`results/install-record.txt`) |
| validate | `flag-fixes --root . validate` | **`valid=true, fixes=23, deployable=1, hardware_verified=1`,rc=0**(`results/validate.json`) |

## rc4 包对本平台 fix 集的覆盖(show 记录,`results/show-*.json`)

| fix | 登记 | 设备级材料入口 |
| --- | --- | --- |
| negative-length-regroup | draft / deployable=false | `fixes/negative-length-regroup/`(2103.13→1553.78 ms/步,-26.12%) |
| flaggems-selective-enable | draft / deployable=false | `validation/thead-zw810e-problem29/` |
| adamw-fused | draft / deployable=false | `fixes/adamw-fused/` + round2 runbook 项 1 |
| autotune-shared-memory-preflight | draft / deployable=false | `fixes/autotune-shared-memory-preflight/` |

## 边界

- 本回执只覆盖 rc4 **包级**校验;ZW810E 设备侧结论以既有材料为准,不在本机重跑。
- 两路径口径(默认 `flagos_op` 接管 vs `FLAGOS_OP_DISABLE=1` 隔离)与 issue13
  对账仍按 `thead-zw810e-round2/README.md` 待 ZW810E 环境执行;本机无 PPU,
  无法代替。
- 全部条目维持 `draft / deployable=false / hardware_status=unverified`;
  `thead-ppu-c2` 维持 pending。
