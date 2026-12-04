# 结果

- `repro-before-r1.log` / `repro-after-r1.log`：tests/repro_mul_mixed_device.py
  在基线 0d95c2092（patch 前）与修复后各跑一次的完整输出；exit 1 / 0。
- `validate-baseline-r1.log` / `validate-run{1,2,3}.log`：
  tests/validate_mul_mixed_device.py 的 A/B 与复跑。脚本两阶段：Phase 1 在
  flag_gems.enable() 之前用 stock torch 对同值输入在 CPU 上算独立参考
  （原地用例保留未修改输入副本），Phase 2 混合设备求值后逐项比较数值与结果
  设备。基线（patch 前）7 项 CPU 在前的混合用例抛原错误、其余 9 项 PASS，
  exit 1；修复后 16/16 PASS、3 轮独立进程 exit 0。
- `pytest-mul-before.log`：基线树上 tests/test_mul.py 的 pytest 摘要（314 passed）。
- `pytest-mul-after.log`：修复后 tests/test_mul.py（314 passed）。
- `pytest-multiply-after.log`：修复后 tests/test_multiply.py +
  tests/test_multiply_.py（180 passed）。
- `verify-2026-12-03.json`：`flag-fixes --root . verify mul-mixed-device
  --target /opt/FlagGems --python python3` 于本分支提交
  15c0251cb04f3156949176cbfe592402c781ae55（干净树）的输出，仅含当时已声明的
  repro 一条命令，passed=true。
- `verify-2026-12-04.json`：同一命令于审阅修订提交（干净树）复跑，按 fix.yaml
  两条声明命令（mul-mixed-device-repro + mul-mixed-device-boundary）执行，
  passed=true；仅证明声明命令通过，不提升 hardware_status。

环境：PPU-ZW810E（PPU-SMI 1.28，driver 1.5.1-1d747a，HGGC 13.0），
torch 2.11.0+v0.1.0.ppu2.1.0.oe，triton 3.6.0，2026-12-03 / 2026-12-04。
