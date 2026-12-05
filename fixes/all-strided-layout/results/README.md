# 结果

`*-baseline-2026-12-03.log` / `*-fixed-2026-12-03.log` 是 2026-12-03 在 PPU-ZW810E、
FlagGems 0d95c2092 工作树（干净 / 应用 patch）上两脚本的原始 stdout（含退出码记录于
reports/validation.md）。

`threeway-baseline-2026-12-04.log` / `threeway-fixed-2026-12-04.log` 是 2026-12-04
审阅轮补充的三方对照原始输出（native torch vs 未打补丁/打补丁 FlagGems，同一组
步长切片输入）。

`skip-dep-2026-12-05.log` / `skip-device-2026-12-05.log` 是 2026-12-05 审阅轮 2
统一退出码后的 skip 分支实测输出（模拟缺 flag_gems / `CUDA_VISIBLE_DEVICES=`，
均退出码 2）；`regression-baseline-2026-12-05.log`（exit 1，5 mismatch）与
`regression-fixed-2026-12-05.log`（exit 0，12/12）是同一脚本在基线/打补丁树上
的复跑。

`verify-2026-12-04.json` / `verify-2026-12-04-clean.json` 是审阅轮补充的管理工具
verify 输出（先 dirty 后干净各一份），三个命令 repro/regression/threeway 全部
rc=0；`verify-2026-12-05.json` / `verify-2026-12-05-clean.json` 是退出码统一后
的重跑，结果相同。

环境、命令与判定标准见 reports/validation.md。

