# 昇腾 910C · 0.2.0rc3 release 包复测(issue #31 rc3 复测计划的昇腾部分)

按 issue #31 2026-12-29 复测计划执行:三平台统一使用 **0.2.0rc3 source 包**
(无 Git 元数据),不再下载任何 xxFix 仓库。执行日期 2026-12-29,
机器同 rc1 轮(16 × Ascend910,PCI 0xD803)。

## 1. 统一步骤结果

| 步骤 | 结果 |
| --- | --- |
| `curl` 下载 source 包 + sha256 | `sha256sum -c` **OK**(记录于 `results/env-snapshot.json`) |
| 解包 `test ! -d .git` | **通过**(无 Git 元数据;submodule 内容已展开) |
| `pip install -e .`(独立 venv `/tmp/opencode/venv-rc3`) | 成功 |
| `flag-fixes --root . validate` | **`{"valid": true, "fixes": 23, "deployable": 1, "hardware_verified": 1}`,rc=0**(`results/validate/validate.json`) |

## 2. show / check / plan(rc3 catalog,含 PR #33 适配)

**8/8 条目全部通过**(rc1 时 4 项 needs-adaptation 失败,适配合入后 rc3 catalog
全为 source-checked;gather 在合入前基线合成树、cann-pow 在 triton 前置态合成树
上验证)。记录:`results/{show,check,plan}/<fix>.{json,rc}`。

| 条目 | check 目标树 | check/plan |
| --- | --- | --- |
| pow-square-ascend / gelu-5867 / pointwise-5739 / arith-5732 / one-hot-5802 / lift-fresh-5743 | pristine c107b318 | PASS / PASS |
| gather-5746 | 合成合入前基线(gather.py.orig 453ce528…) | PASS / PASS |
| cann-pow-promotion | triton 前置态(libdevice.py @ 6c1fcf95) | PASS / PASS |

## 3. before/after 精度回归(候选树,固定单卡,PYTHONPATH 影蔽)

原始日志 `results/device/<fix>/<label>/`。**与 rc1 轮结果逐项同型**(树与脚本
未变,rc3 只改了 patch 交付物形态):

| 条目 | before(pristine) | after(候选树) |
| --- | --- | --- |
| pointwise-5739 | test_red FAIL + guard FAIL | **4/4 PASS** |
| one-hot-5802 | RecursionError 复现 + rc=134 | **3/3 PASS** |
| lift-fresh-5743 | **3× rc=134(SIGABRT)** | **3/3 PASS** |
| arith-5732 | 数值 14/14;AST 链式 or=3(harness 硬编码路径,`results/device/arith-5732/chained-or-ast-corrected.json` 补齐:corrected before=3/after=0) | 数值 14/14;AST=0 |
| gelu-5867 | 4/4 PASS(缺陷本栈不复现) | 4/4 PASS |
| gather-5746 | (已合入) | in-tree 3/3 PASS |
| pow-square-ascend | — | verify **6/6 rc=0**(见 §6,修复 bundle 阻断后取得) |

## 4. 候选树性能对比

`results/perf/`:gelu 两树同量级(~110→113µs,int/float pow 对照差 0%);one-hot
校验成本 333µs 级一致;pointwise no-op 确认;**lift-fresh before `rc=1`
(rtKernelLaunch 执行失败复现)**、after 72.5µs 级正常;gather contiguous
81.1ms/iter。均与 rc1 轮一致。

## 5. 目标文件与候选树 hash 校验

`results/candidate-tree-hash-proof.json`:与 rc1 轮同内容重生成——7 目标文件
pristine=before ✓ / candidate=after ✓;两处如实标注(lift_fresh ±3 行署名注释、
gather 上游已合入)。

## 6. 版本记录 + rc3 复测发现

**版本**(完整 `results/env-snapshot.json`):driver 26.1.1 / CANN 9.0.0 /
torch 2.10.0+cpu / torch_npu 2.10.0 / flagtree 0.6.1+ascend3.5 / FlagOS-OP
checkout `f0ac606` + platform-tests 0.17.0rc2 包在案;本机**无 flagos_op 系统
接管**(验证走隔离路径口径)。

### 发现:rc3 bundle 携带字节码导致完整性校验自我崩溃(P0,已修复 PR #36)

- rc3 包把 gatherFIX 仓库提交的 `__pycache__/gather.cpython-311.pyc` 打进了
  tarball/checksums/manifest;CPython 首次 import 即重写该文件 → **之后所有
  CLI 调用失败**:`Release bundle checksum mismatch`(复现记录
  `results/device/pow-square-ascend/verify-2026-12-29.log`,verify 启动即 rc=2)。
- 这是 bundle 一键安装闭环的**功能性阻断**,三平台通用,不限于本机。
- **修复:PR #36**(`fix/bundle-bytecode`,36 passed)——校验跳过字节码条目
  (现有 rc3 包打补丁即可继续用)、打包排除字节码(rc4 起根治)、真实文件篡改
  仍被拒。
- **本报告的 verify 在修复后的工具下完成**(`--root` 指向 rc3 树、工具代码来自
  PR #36 分支;rc3 树本身字节未动,除被 import 重写的 .pyc——该文件已不被视为
  provenance)。verify 结果:`results/device/pow-square-ascend/verify-2026-12-29-postfix.log`。

## 7. 结论(issue #31 词表)

| 项 | 结论 |
| --- | --- |
| rc3 管理包安装 + validate(无 Git) | **verified**(`valid=true, 23/1/1`) |
| 8 条目 show/check/plan | **verified**(8/8 PASS) |
| before/after 精度回归 | **verified**(与 rc1 轮同型,配对证据成立) |
| 候选树性能对比 | **verified**(最小口径,无回归) |
| hash 校验 | **verified** |
| pow-square-ascend verify 6 命令 | **verified**(PR #36 工具下 6/6 rc=0) |
| rc3 bundle 字节码缺陷 | **blocked→fixed**(PR #36;建议 rc4 打包重生成 + 合并本修复) |
| ZW810E 两路径 / 昆仑芯 install-and-test / C2 | 本机不适用,由对应平台复测补齐 |

不变项:全部条目仍 `draft / deployable=false / hardware_status=unverified`;
候选树通过不提升部署资格;910C 结果不外推 C2/vLLM。
