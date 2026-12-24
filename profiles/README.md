# 环境 profile

profile 用于描述设备、驱动、PyTorch、FlagGems、Triton、厂商运行时和测试命令。当前 release manifest 预登记 FlagOS-OP 使用的目标平台，实际兼容性仍以对应平台的 validation 证据为准。

| profile | 平台边界 | 当前状态 |
| --- | --- | --- |
| `ascend910` | 昇腾 910/910C | 等待当前候选版本复验 |
| `ascend910-c2-vllm` | 昇腾 910C、vLLM C2 | 等待环境反馈 |
| `p800-kunlunxin` | 昆仑芯 P800 | 已有 fix 级别证据，组合发布仍待确认 |
| `p800-kunlunxin-gems5` | 昆仑芯 P800、Gems5 | 等待当前候选版本复验 |
| `thead-ppu` | 平头哥 PPU/ZW810E | 已有 problem29 历史证据，组合发布仍待确认 |
| `thead-ppu-c2` | 平头哥 PPU C2 | 等待环境反馈 |
| `mlu590` | 寒武纪 MLU590 | 等待环境反馈 |
| `cambricon` | 寒武纪运行时兼容环境 | 等待环境反馈 |

profile 不是部署授权。平台负责人完成复验后，应补充设备序列、驱动版本、软件栈、命令、随机种子、输入规模、结果和日志路径。
