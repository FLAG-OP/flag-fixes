# 昆仑芯 P800 · 0.2.0rc4 包级回执

按 issue #31(2026-12-29 09:19 状态评论)补齐:**rc4 source 包的 sha256 校验、
无 Git 解压、安装与 validate 记录**。设备级验收(reranker-last-token-logits
`install-and-test` 7/7、默认回滚、无残留状态)已在
[`validation/kunlunxin-p800-reranker-fsdp2`](../kunlunxin-p800-reranker-fsdp2/)
完成,rc3 的 `.pyc` 阻断不影响该流程;本回执补齐包版本口径,不重做算子探索。

## 执行记录(2026-12-29,host: npu1-27 aarch64;包级四步与设备无关,validate 仅读目录)

| 步骤 | 命令 | 结果 |
| --- | --- | --- |
| 下载 + sha256 | `sha256sum -c flag-fixes-0.2.0rc4-source.tar.gz.sha256` | **OK**(`results/sha256-verify.txt`;期望值 `results/flag-fixes-0.2.0rc4-source.tar.gz.sha256`) |
| 无 Git 解压 | `tar -xzf … && test ! -d .git` | **通过**(`results/no-git-check.txt`) |
| 安装 | venv `pip install -e .` | flag-fixes **0.2.0rc4**(`results/install-record.txt`) |
| validate | `flag-fixes --root . validate` | **`valid=true, fixes=23, deployable=1, hardware_verified=1`,rc=0**(`results/validate.json`) |

## rc4 包对本平台 fix 集的覆盖(show 记录,`results/show-*.json`)

| fix | 来源 | 登记 |
| --- | --- | --- |
| reranker-last-token-logits | local | deployable=true,hardware_status=passed,kunlunxin |
| copy-kunlunxin | submodule(source-checked) | draft / deployable=false |
| mm-bf16-kunlunxin | submodule(source-checked) | draft / deployable=false |
| gelu-kunlunxin-pow | local | draft / deployable=false |

## 边界

- 本回执只覆盖 rc4 **包级**校验;P800 设备侧的精度/性能/安装事务结论以
  `kunlunxin-p800-reranker-fsdp2` 与 `kunlunxin-p800-real-bge-m3` 已有材料为准,
  不在本机重跑。
- `deployable=true` 仍仅 reranker-last-token-logits 一项;其余条目维持
  `draft / deployable=false / hardware_status=unverified`。
- `p800-kunlunxin-gems5`、C2、三卡互联维持 release manifest 的
  pending/deferred 状态。
