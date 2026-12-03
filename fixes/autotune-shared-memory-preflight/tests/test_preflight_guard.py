"""CPU regression for the LibTuner shared-memory preflight guard.

Verifies that ``LibTuner._exceeds_device_shared_memory``:
  * returns True (skip the config) when the warmup-compiled kernel needs
    more shared memory than the device reports,
  * returns False when the kernel fits,
  * returns False (fall back to the normal benchmark path) when the
    pre-compile itself fails,
and that ``LibTuner._bench`` maps the skip verdict to ``[inf, inf, inf]``
without calling the parent benchmark path.

No PPU/CUDA device is required: ``JITFunction.run`` and
``triton.runtime.driver.active`` are replaced by stubs for the duration of
each case. Run from anywhere: ``python3 tests/test_preflight_guard.py`` or
``pytest tests/test_preflight_guard.py``.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path

try:
    import triton
    import triton.language as tl
except Exception as exc:  # pragma: no cover - environment without triton
    print(f"SKIP: triton unavailable: {exc}")
    sys.exit(0)

try:
    import importlib

    # `flag_gems.utils` re-exports the name `libentry` as the decorator
    # function, so resolve the module explicitly.
    libentry = importlib.import_module("flag_gems.utils.libentry")
except Exception as exc:  # pragma: no cover - environment without flag_gems
    print(f"SKIP: flag_gems unavailable: {exc}")
    sys.exit(0)


@triton.jit
def _guard_probe_kernel(x_ptr, BLOCK: tl.constexpr):
    pass


class _FakeKernel:
    def __init__(self, shared: int):
        self.metadata = types.SimpleNamespace(shared=shared)


class _FakeActive:
    def __init__(self, max_shared: int):
        self._max_shared = max_shared
        self.utils = self

    def get_current_device(self):
        return 0

    def get_device_properties(self, device):
        return {"max_shared_mem": self._max_shared}


def _fake_self(behavior):
    """Build a duck-typed ``self`` for the unbound LibTuner method.

    ``behavior(shared_probe_result)`` is installed as the JITFunction's
    ``run`` so each case controls what the warmup compile returns/raises.
    """

    def run(*args, **kwargs):
        assert kwargs.get("warmup") is True, "preflight must compile with warmup=True"
        assert "grid" in kwargs, "preflight must pass grid through"
        return behavior()

    _guard_probe_kernel.run = run
    return types.SimpleNamespace(
        fn=_guard_probe_kernel,
        base_fn=types.SimpleNamespace(__name__="_guard_probe_kernel"),
    )


def _with_fake_driver(max_shared, fn):
    from triton.runtime import driver as triton_driver

    saved = triton_driver.active
    triton_driver.set_active(_FakeActive(max_shared))
    try:
        return fn()
    finally:
        triton_driver.set_active(saved)


def _config():
    return triton.Config({}, num_warps=4, num_stages=2)


_META = {"grid": (1,), "warmup": False}


def test_over_limit_config_is_skipped():
    def behavior():
        return _FakeKernel(shared=524288)

    verdict = _with_fake_driver(
        262144, lambda: libentry.LibTuner._exceeds_device_shared_memory(
            _fake_self(behavior), (), _config(), _META
        )
    )
    assert verdict is True, "over-limit config must be reported as skip"
    print("PASS over-limit config reported for skipping")


def test_fitting_config_passes():
    def behavior():
        return _FakeKernel(shared=131072)

    verdict = _with_fake_driver(
        262144, lambda: libentry.LibTuner._exceeds_device_shared_memory(
            _fake_self(behavior), (), _config(), _META
        )
    )
    assert verdict is False, "fitting config must not be skipped"
    print("PASS fitting config not skipped")


def test_missing_shared_metadata_passes():
    def behavior():
        return _FakeKernel(shared=0)

    verdict = _with_fake_driver(
        262144, lambda: libentry.LibTuner._exceeds_device_shared_memory(
            _fake_self(behavior), (), _config(), _META
        )
    )
    assert verdict is False, "kernel without shared usage must not be skipped"
    print("PASS kernel without shared usage not skipped")


def test_precompile_failure_falls_back():
    def behavior():
        raise RuntimeError("synthetic compile failure")

    verdict = _with_fake_driver(
        262144, lambda: libentry.LibTuner._exceeds_device_shared_memory(
            _fake_self(behavior), (), _config(), _META
        )
    )
    assert verdict is False, "pre-compile failure must fall back to normal path"
    print("PASS pre-compile failure falls back to normal benchmark path")


def test_bench_returns_inf_for_over_limit():
    def behavior():
        return _FakeKernel(shared=393216)

    self_stub = _fake_self(behavior)
    # Bind the real methods onto the stub so the unbound _bench sees a
    # duck-typed self; the parent benchmark must never be reached.
    self_stub._exceeds_device_shared_memory = types.MethodType(
        libentry.LibTuner._exceeds_device_shared_memory, self_stub
    )

    def _parent_bench(*args, **kwargs):  # pragma: no cover - must not run
        raise AssertionError("parent benchmark ran for an over-limit config")

    real_bench = libentry.LibTuner._bench
    saved_parent = libentry.LibTuner.__mro__[1]._bench
    libentry.LibTuner.__mro__[1]._bench = staticmethod(_parent_bench)
    try:
        result = _with_fake_driver(
            262144,
            lambda: real_bench(self_stub, (), config=_config(), **_META),
        )
    finally:
        libentry.LibTuner.__mro__[1]._bench = saved_parent
    assert result == [float("inf")] * 3, f"over-limit config must score inf, got {result}"
    print("PASS _bench returns inf without launching for over-limit config")


def main() -> int:
    test_over_limit_config_is_skipped()
    test_fitting_config_passes()
    test_missing_shared_metadata_passes()
    test_precompile_failure_falls_back()
    test_bench_returns_inf_for_over_limit()
    print("ALL PREFLIGHT GUARD TESTS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
