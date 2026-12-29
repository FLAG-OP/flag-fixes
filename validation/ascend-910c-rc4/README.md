# 昇腾 910C · 0.2.0rc4 release 包复测(最终 qualifying 包口径)

rc3 复测发现的 bundle 字节码 P0 阻断已由 **PR #36** 修复并合入,**0.2.0rc4**
为修复后的发布包。本轮在 910C 本机(16 × Ascend910,PCI 0xD803)对 **rc4**
重跑完整复测;与 rc3 轮不同,**全部 CLI 步骤均使用 rc4 包自带的工具代码,无任何
外部补丁**。执行日期 2026-12-29。

## 1. 统一步骤(全部通过)

| 步骤 | 结果 |
| --- | --- |
| 下载 + `sha256sum -c` | **OK**(包 SHA256 见 `results/env-snapshot.json`) |
| 解包 `test ! -d .git` | **通过** |
| venv `pip install -e .`(flag-fixes 0.2.0rc4) | 成功 |
| `flag-fixes --root . validate` | **`{"valid": true, "fixes": 23, "deployable": 1, "hardware_verified": 1}`,rc=0** |

**打包排除验证(生产产物)**:rc4 的 tarball、`checksums.sha256`、
`release-manifest.json` 中**均无任何 `__pycache__`/`*.pyc` 条目**(rc3 缺陷的
修复在产物层面生效;后续 import 产生的未跟踪字节码不影响校验)。

## 2. 管理矩阵:show/check/plan ×8 全 PASS

与 rc3 轮同基线口径:6 项对 pristine c107b318,gather-5746 对合成合入前基线
(453ce528…),cann-pow-promotion 对 triton 前置态(6c1fcf95)。
记录:`results/{show,check,plan}/`。

## 3. 设备配对验证(与 rc1/rc3 轮形态一致)

| 条目 | before(pristine) | after(候选树) |
| --- | --- | --- |
| pointwise-5739 | test_red FAIL + guard FAIL | **4/4 PASS** |
| one-hot-5802 | rc=134 + acceptance FAIL | **3/3 PASS** |
| lift-fresh-5743 | **3× rc=134(SIGABRT)** | **3/3 PASS** |
| arith-5732 | 数值 14/14;AST 链式 or=3(补正记录 `results/device/arith-5732/chained-or-ast-corrected.json`:before=3/after=0) | 数值 14/14;AST=0 |
| gelu-5867 | 4/4 PASS(缺陷本栈不复现) | 4/4 PASS |
| gather-5746 | (上游已合入) | in-tree 3/3 PASS |
| pow-square-ascend | — | **`flag-fixes verify` 6/6 rc=0**(rc4 自带工具,`source_commit=b8b68cf`,source_dirty=false;`results/device/pow-square-ascend/verify-2026-12-29.{json,log}`) |

## 4. 候选树性能对比

`results/perf/`:各条目与 rc1/rc3 轮同型,无回归;lift-fresh before
rtKernelLaunch 崩溃复现、after 正常;gather contiguous 81ms/iter 量级。

## 5. hash 校验与版本

- `results/candidate-tree-hash-proof.json`:同 rc3 轮(7 目标文件 before/after
  逐字节对应 + 两处署名注释字节差如实标注 + gather 上游已合入)。
- 版本(`results/env-snapshot.json`):driver 26.1.1 / CANN 9.0.0 /
  torch 2.10.0+cpu / torch_npu 2.10.0 / flagtree 0.6.1+ascend3.5 /
  FlagOS-OP `f0ac606` + platform-tests 0.17.0rc2;无 flagos_op 系统接管
  (隔离路径口径)。

## 6. 卫生发现(非阻断)

`src/flag_fixes/__init__.py.__version__` 仍为 `"0.2.0rc1"`,历次发版仅升
pyproject.toml;建议后续发版从 `importlib.metadata.version("flag-fixes")`
派生或同步升版(已记入 env-snapshot)。

## 7. 结论

| 项 | 结论 |
| --- | --- |
| rc4 管理包安装 + validate(无 Git、无补丁工具) | **verified** |
| 打包字节码排除(rc3 P0 修复的生产验证) | **verified** |
| 8 条目 show/check/plan | **verified** |
| before/after 精度回归 + 候选树性能 + hash 校验 | **verified** |
| pow-square-ascend verify(rc4 工具) | **verified** |

**910C 上 rc4 无遗留阻断**;结合 rc3 轮的 PR #36 修复与本轮生产验证,rc4 具备
作为三平台最终 qualifying 包的昇腾侧结论。全部条目维持
`draft / deployable=false / hardware_status=unverified`;910C 不外推 C2/vLLM;
ZW810E 两路径与昆仑芯 install-and-test 由对应平台补齐。
