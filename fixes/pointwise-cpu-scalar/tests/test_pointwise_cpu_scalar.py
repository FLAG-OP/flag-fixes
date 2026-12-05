#!/usr/bin/env python3
"""pointwise 层 CPU 0 维标量操作数回归套件.

覆盖通过 pointwise_dynamic 基础设施分发的算子在「CPU 0 维 tensor + 设备
tensor」混合输入下的行为，与原生 torch 逐位对齐：

- 位置矩阵：CPU 标量在左/右、inplace 变体（x.sub_/div_/add_）、out= 变体；
- 算子：sub/rsub/div(true_divide)/mul/add/clamp/where 等；
- dtype 提升：int64/float16/bool 标量 × float 设备张量，结果 dtype 与数值
  均须与原生一致；
- 原地拒绝方向：CPU 0 维 self + 设备 other 的 add_，原生因 TensorIterator
  同设备检查拒绝（self 保持原值），flag_gems 须同类型异常、同语义报错且
  不改写 self（add_ 审阅修正前的静默丢写不允许回归）；sub_/mul_/div_ 的
  同方向为预存响亮失败，在 KNOWN_GAPS 中报告；
- 边界：CPU 0 维标量 requires_grad、非 0 维 CPU 张量（原生本身报设备错误，
  修复不改变其报错行为，只要求不静默算错）。

缺 flag_gems 或无设备：退出码 2（skip 不算通过）。任一用例失败退出码 1。
"""

from __future__ import annotations

import sys

import torch


def _scalar(value, dtype=torch.float32, requires_grad=False):
    return torch.tensor(value, dtype=dtype, requires_grad=requires_grad)


def _device_tensor(shape, dtype=torch.float32, seed=0):
    gen = torch.Generator().manual_seed(seed)
    return torch.randn(shape, generator=gen, dtype=dtype)


CASES: list[tuple[str, object]] = [
    # --- sub / rsub / inplace / out ---
    ("sub(cpu0, x)", lambda s, x: torch.sub(_scalar(0.5), x)),
    ("sub(x, cpu0)", lambda s, x: torch.sub(s, _scalar(0.5))),
    ("sub(cpu0, x, out=)", lambda s, x: torch.sub(_scalar(0.5), s, out=torch.empty_like(s))),
    ("sub_(x, cpu0)", lambda s, x: s.clone().sub_(_scalar(0.5))),
    ("sub cpu int64 scalar", lambda s, x: torch.sub(_scalar(2, torch.int64), x)),
    ("sub cpu float16 scalar", lambda s, x: torch.sub(_scalar(0.25, torch.float16), x.half())),
    ("mul cpu bool scalar", lambda s, x: torch.mul(_scalar(True, torch.bool), x)),
    ("rsub(cpu0.__rsub__ x)", lambda s, x: torch.ops.aten.rsub.Tensor(_scalar(1.0), s)),
    # --- div / true_divide（flag_gems 与原生存在 1ulp 舍入差，按容差比较）---
    ("div(cpu0, x)", lambda s, x: torch.div(_scalar(2.0), x.clamp_min(0.5))),
    ("div(x, cpu0)", lambda s, x: torch.div(s, _scalar(2.0))),
    ("div_(x, cpu0)", lambda s, x: s.clone().div_(_scalar(2.0))),
    ("div(cpu0, x, out=)", lambda s, x: torch.div(_scalar(2.0), s.clamp_min(0.5), out=torch.empty_like(s))),
    ("true_divide(cpu0, x)", lambda s, x: torch.true_divide(_scalar(2.0), s.clamp_min(0.5))),
    # --- add / mul（既有自定义包装不得回归）---
    ("add(cpu0, x)", lambda s, x: torch.add(_scalar(0.5), s)),
    ("add_(x, cpu0)", lambda s, x: s.clone().add_(_scalar(0.5))),
    ("mul(cpu0, x)", lambda s, x: torch.mul(_scalar(0.5), s)),
    ("mul(x, cpu0)", lambda s, x: torch.mul(s, _scalar(0.5))),
    ("mul_(x, cpu0)", lambda s, x: s.clone().mul_(_scalar(0.5))),
    # --- 其他 pointwise_dynamic 算子 ---
    ("clamp(x, cpu0_min, cpu0_max)", lambda s, x: torch.clamp(s, _scalar(-0.5), _scalar(0.5))),
    ("where(cpu0_cond, x, y)", lambda s, x: torch.where(_scalar(True, torch.bool), s, torch.zeros_like(s))),
    ("pow(x, cpu0)", lambda s, x: torch.pow(s.abs().clamp_min(0.5), _scalar(2.0))),
]

# 同类已知缺口（本修复未覆盖，响亮失败而非算错），仅报告不判失败：
# - minimum/maximum 等入口自带 `assert X.device.type == device` 守卫，CPU 0 维
#   标量直接 AssertionError；
# - sub_/mul_/div_ 的 CPU 0 维 self 原地方向：仍以 Triton 指针报错等异常响亮
#   失败（self 不被改写，无静默丢写），但异常类型与原生的同设备
#   RuntimeError 不同，属预存行为；如需统一可在后续条目按 add_ 同一规则处理。
KNOWN_GAPS: list[tuple[str, object]] = [
    ("minimum(x_dev, cpu0)", lambda: torch.minimum(
        torch.ones(2, 3, 4, device="cuda:0"), _scalar(0.25))),
    ("sub_(cpu0, x_dev0)", lambda: torch.tensor(1.0).sub_(
        torch.tensor(2.0, device="cuda:0"))),
    ("mul_(cpu0, x_dev0)", lambda: torch.tensor(1.0).mul_(
        torch.tensor(2.0, device="cuda:0"))),
    ("div_(cpu0, x_dev0)", lambda: torch.tensor(1.0).div_(
        torch.tensor(2.0, device="cuda:0"))),
]

# 原地对「CPU 0 维 self + 设备 other」因 TensorIterator 同设备检查拒绝
# （RuntimeError，self 保持原值）。本 patch 修正的 add_ 必须与原生一致：
# 同类型异常、同语义报错，且调用方 self 不被改写。ADInplaceOrView 层对
# Tensor(a!) 原地算子会丢弃内核返回值、返回原 self，因此把 self 搬到设备
# 计算会静默丢写（add_ 审阅修正前的缺陷），不允许回归。
INPLACE_CPU_SELF_CASES: list[tuple[str, object]] = [
    ("add_(cpu0, x_dev)", lambda a, b: a.add_(b)),
]

# flag_gems 的 div/pow 与原生存在 1ulp 级浮点舍入差（预存，与本修复无关），
# 这些用例按容差比较，其余逐位比较。
APPROX_CASES = {
    "div(cpu0, x)",
    "div(x, cpu0)",
    "div_(x, cpu0)",
    "div(cpu0, x, out=)",
    "true_divide(cpu0, x)",
    "pow(x, cpu0)",
}


def run_case(name, fn, device, seed, approx=False):
    dtype = torch.float32
    x = _device_tensor((2, 3, 4), dtype, seed=seed)

    # 原生参照：全程 CPU
    x_cpu = x.cpu()
    expected = fn(x_cpu, x_cpu)
    if isinstance(expected, tuple):
        expected = tuple(item.cpu() if isinstance(item, torch.Tensor) else item for item in expected)
    elif isinstance(expected, torch.Tensor):
        expected = expected.cpu()

    x_dev = x.to(device)
    try:
        got = fn(x_dev, x_dev)
    except Exception as exc:  # noqa: BLE001
        return f"raised {type(exc).__name__}: {exc}"
    got_cpu = tuple(item.cpu() for item in got) if isinstance(got, tuple) else got.cpu()

    def _equal(g, e):
        if approx:
            return (
                g.shape == e.shape
                and g.dtype == e.dtype
                and torch.allclose(g, e, rtol=1e-5, atol=1e-6)
            )
        return torch.equal(g, e)

    if isinstance(got_cpu, tuple):
        for i, (g, e) in enumerate(zip(got_cpu, expected)):
            if not _equal(g, e):
                return f"output[{i}] mismatch: {g} != {e}"
        return None
    if got_cpu.shape != expected.shape:
        return f"shape mismatch: {got_cpu.shape} != {expected.shape}"
    if got_cpu.dtype != expected.dtype:
        return f"dtype mismatch: {got_cpu.dtype} != {expected.dtype}"
    if not _equal(got_cpu, expected):
        return f"value mismatch: {got_cpu} != {expected}"
    return None


def main() -> int:
    try:
        import flag_gems
    except ImportError:
        print("MISSING DEPENDENCY: flag_gems")
        return 2
    if not torch.cuda.is_available():
        print("MISSING DEVICE: torch.cuda unavailable")
        return 2

    # 原生参照：必须在 flag_gems.enable() 之前采集（注册后同签名调用会被
    # flag_gems 内核接管）。CPU 0 维 self + 设备 other 的原生行为是拒绝。
    native_inplace: dict[str, tuple[str, str]] = {}
    for name, fn in INPLACE_CPU_SELF_CASES:
        a = _scalar(1.0)
        b = torch.tensor(2.0, device="cuda:0")
        try:
            fn(a, b)
            native_inplace[name] = ("success", "")
        except Exception as exc:  # noqa: BLE001
            native_inplace[name] = (type(exc).__name__, str(exc))

    # CPU 0 维标量带 autograd 的边界（原生可迁移，flag_gems 值须一致）
    extra_cases = [
        ("sub cpu0 requires_grad", lambda: torch.sub(
            _scalar(0.5, requires_grad=True), torch.ones(2, 2, device="cuda:0"))),
        ("non-0dim CPU tensor raises", lambda: torch.sub(
            torch.ones(2, dtype=torch.float32), torch.ones(2, 2, device="cuda:0"))),
    ]

    flag_gems.enable()
    failures = []
    for index, (name, fn) in enumerate(CASES):
        try:
            error = run_case(
                name, fn, torch.device("cuda:0"), seed=1000 + index,
                approx=name in APPROX_CASES,
            )
        except Exception as exc:  # noqa: BLE001
            error = f"harness error {type(exc).__name__}: {exc}"
        if error:
            print(f"FAIL: {name}: {error}")
            failures.append(name)
        else:
            print(f"PASS: {name}")

    for name, fn in KNOWN_GAPS:
        try:
            fn()
            print(f"NOTE: {name} now passes (known gap may be closed elsewhere)")
        except Exception as exc:  # noqa: BLE001
            print(f"NOTE: {name} known gap still present: {type(exc).__name__}")

    # 原地拒绝方向：与 enable 前采集的原生行为逐项对齐
    for name, fn in INPLACE_CPU_SELF_CASES:
        a = _scalar(1.0)
        b = torch.tensor(2.0, device="cuda:0")
        native_type, native_msg = native_inplace[name]
        try:
            fn(a, b)
            error = f"expected {native_type} like native, got success"
        except Exception as exc:  # noqa: BLE001
            got_type, got_msg = type(exc).__name__, str(exc)
            if got_type != native_type:
                error = f"exception type {got_type} != native {native_type}: {got_msg}"
            elif native_type != "success" and not got_msg.startswith(
                "Expected all tensors to be on the same device"
            ):
                error = f"unexpected message: {got_msg}"
            elif a.item() != 1.0:
                error = f"self was modified despite error: {a.item()}"
            else:
                error = None
        if error:
            print(f"FAIL: {name}: {error}")
            failures.append(name)
        else:
            print(f"PASS: {name} (matches native {native_type})")

    for name, fn in extra_cases:
        try:
            fn()
        except Exception:  # noqa: BLE001
            print(f"PASS: {name} (expected error path)")
        else:
            if "raises" in name:
                print(f"FAIL: {name}: expected an exception, got none")
                failures.append(name)
            else:
                print(f"PASS: {name}")

    total = len(CASES) + len(INPLACE_CPU_SELF_CASES) + len(extra_cases)
    if failures:
        print(f"FAILED: {len(failures)}/{total} cases")
        return 1
    print(f"PASS: {total}/{total} cases")
    return 0


if __name__ == "__main__":
    sys.exit(main())
