# 四项 needs-adaptation 适配验证记录(2026-12-27)

`check`/`plan` 在适配后清单上的预演记录(show 记录见 ascend-910c-0.2.0rc1
验收包;此目录仅承载清单变更的直接证据)。

| 条目 | check/plan 目标树 | 结果 |
| --- | --- | --- |
| one-hot-5802 | pristine c107b318(before 基线) | PASS / PASS |
| lift-fresh-5743 | pristine c107b318 | PASS / PASS |
| gather-5746 | 合成合入前基线(pristine + gather.py.orig 453ce528…) | PASS / PASS |
| cann-pow-promotion | triton 前置态合成树(before=6c1fcf95…) | PASS / PASS |
| gelu-5867 | pristine(随 geluFIX 指针前移到 eb9e7a71) | PASS / PASS |
| pow-square-ascend / pointwise-5739 / arith-5732 | pristine(未动,复确认) | PASS |

patch 重制方法与逐字节验证说明见 docs/source-audit.md
"需要适配的四项(2026-12-27 已完成的适配)"。
