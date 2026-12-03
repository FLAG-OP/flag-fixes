# 结果

- `repro-before-r1.log` / `repro-after-r1.log`：tests/repro_mul_mixed_device.py
  在基线 0d95c2092（patch 前）与修复后各跑一次的完整输出；exit 1 / 0。
- `validate-run{1,2,3}.log`：tests/validate_mul_mixed_device.py 三个独立进程，
  16 项断言全 PASS，exit 0。
- `pytest-mul-before.log`：基线树上 tests/test_mul.py 的 pytest 摘要（314 passed）。
- `pytest-mul-after.log`：修复后 tests/test_mul.py（314 passed）。
- `pytest-multiply-after.log`：修复后 tests/test_multiply.py +
  tests/test_multiply_.py（180 passed）。
- `verify-2026-12-03.json`：`flag-fixes --root . verify mul-mixed-device
  --target /opt/FlagGems --python python3` 于本分支提交
  15c0251cb04f3156949176cbfe592402c781ae55（干净树）的输出，passed=true；
  仅证明声明命令（repro）通过，不提升 hardware_status。

环境：PPU-ZW810E（PPU-SMI 1.28，driver 1.5.1-1d747a，HGGC 13.0），
torch 2.11.0+v0.1.0.ppu2.1.0.oe，triton 3.6.0，2026-12-03。
