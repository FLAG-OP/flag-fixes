"""CPU regression for the LibTuner shared-memory preflight fix.

Covers, without requiring a PPU/CUDA device:

* the preflight guard itself (`LibTuner._exceeds_device_shared_memory`):
  over-limit configs are reported for skipping, fitting configs pass,
  pre-compile failures fall back to the normal benchmark path, and verdicts
  are cached per (config, argument-signature);
* `_bench` maps a skip verdict to `[inf, inf, inf]` without entering the
  parent benchmark path;
* review follow-up 1, via the real `LibTuner.run` with stubbed verdicts and
  a stubbed kernel:
  - when EVERY candidate is over-limit, the selection raises a clear
    RuntimeError, the best-config cache is NOT written and the kernel is
    never launched (zero `fn.run` calls);
  - when one candidate is legal among over-limit ones, the legal candidate
    is the only one benchmarked and the one used for the final launch.

Missing dependencies are a distinguishable nonzero exit (review follow-up
2: the repository `verify` judges by exit code), not a silent pass.

Run: ``python3 tests/test_preflight_guard.py`` (or pytest).
Exit codes: 0 pass, 1 assertion failure, 2 skip (missing dependency).
"""

from __future__ import annotations

import os
import sys
import tempfile
import types
from pathlib import Path

# Isolate the persistent config/benchmark caches of this run.
os.environ["FLAGGEMS_CACHE_DIR"] = tempfile.mkdtemp(prefix="flaggems_guard_")

try:
    import importlib

    import triton
    import triton.language as tl
except Exception as exc:  # environment without triton
    print(f"SKIP: triton unavailable: {exc}")
    sys.exit(2)

try:
    # `flag_gems.utils` re-exports the name `libentry` as the decorator
    # function, so resolve the module explicitly.
    libentry = importlib.import_module("flag_gems.utils.libentry")
except Exception as exc:  # environment without flag_gems
    print(f"SKIP: flag_gems unavailable: {exc}")
    sys.exit(2)

LibTuner = libentry.LibTuner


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


def _with_fake_driver(max_shared, fn):
    from triton.runtime import driver as triton_driver

    saved = triton_driver.active
    triton_driver.set_active(_FakeActive(max_shared))
    try:
        return fn()
    finally:
        triton_driver.set_active(saved)


def _config(block: int) -> "triton.Config":
    return triton.Config({"BLOCK": block}, num_warps=4, num_stages=2)


_META = {"grid": (1,), "warmup": False}


def _fake_self(behavior, shared_probe=None):
    """Duck-typed `self` for the unbound LibTuner methods.

    `behavior()` is installed as the JITFunction's `run` so each case
    controls what the warmup compile returns/raises.
    """

    def run(*args, **kwargs):
        assert kwargs.get("warmup") is True, "preflight must compile with warmup=True"
        assert "grid" in kwargs, "preflight must pass grid through"
        return behavior()

    probe = getattr(_fake_self, "_probe_kernel", None)
    if probe is None:

        @triton.jit
        def _probe_kernel(x_ptr, BLOCK: tl.constexpr):
            pass

        _fake_self._probe_kernel = probe = _probe_kernel
    probe.run = run
    stub = types.SimpleNamespace(
        fn=probe,
        base_fn=types.SimpleNamespace(__name__="_probe_kernel"),
    )
    # Bind the real preflight helper so the unbound methods see a complete
    # duck-typed self.
    stub._exceeds_device_shared_memory = types.MethodType(
        LibTuner._exceeds_device_shared_memory, stub
    )
    if shared_probe is not None:
        stub._shared_probe = shared_probe
    return stub


def test_over_limit_config_is_skipped():
    def behavior():
        return _FakeKernel(shared=524288)

    verdict = _with_fake_driver(
        262144, lambda: LibTuner._exceeds_device_shared_memory(
            _fake_self(behavior), (), _config(128), _META
        )
    )
    assert verdict is True, "over-limit config must be reported as skip"
    print("PASS over-limit config reported for skipping")


def test_fitting_config_passes():
    def behavior():
        return _FakeKernel(shared=131072)

    verdict = _with_fake_driver(
        262144, lambda: LibTuner._exceeds_device_shared_memory(
            _fake_self(behavior), (), _config(128), _META
        )
    )
    assert verdict is False, "fitting config must not be skipped"
    print("PASS fitting config not skipped")


def test_missing_shared_metadata_passes():
    def behavior():
        return _FakeKernel(shared=0)

    verdict = _with_fake_driver(
        262144, lambda: LibTuner._exceeds_device_shared_memory(
            _fake_self(behavior), (), _config(128), _META
        )
    )
    assert verdict is False, "kernel without shared usage must not be skipped"
    print("PASS kernel without shared usage not skipped")


def test_precompile_failure_falls_back():
    def behavior():
        raise RuntimeError("synthetic compile failure")

    verdict = _with_fake_driver(
        262144, lambda: LibTuner._exceeds_device_shared_memory(
            _fake_self(behavior), (), _config(128), _META
        )
    )
    assert verdict is False, "pre-compile failure must fall back to normal path"
    print("PASS pre-compile failure falls back to normal benchmark path")


def test_address_reuse_artifact_is_rechecked():
    """A freed artifact's address must not carry a stale verdict (follow-up 4).

    Review counterexample: a fitting artifact is preflighted, freed, and a
    new over-limit artifact is compiled reusing the same object address.
    An id-keyed verdict cache would let the new artifact inherit the old
    "fits" decision.  The implementation must therefore never key verdicts
    on object identity: only the per-device limit is cached, and every
    preflight re-reads the live artifact's ``metadata.shared``.
    Deterministically simulated by mutating one artifact's ``shared``
    (identical object address, different binary).
    """
    import logging as _logging

    records: list[str] = []

    class _Collector(_logging.Handler):
        def emit(self, record):
            records.append(record.getMessage())

    collector = _Collector()
    _logging.getLogger().addHandler(collector)
    try:
        # One object, reused address; the "binary" behind it changes.
        artifact = _FakeKernel(shared=131072)  # fits at first

        stub = _fake_self(lambda: artifact)
        x = types.SimpleNamespace(dtype="float32", shape=(4, 8))

        def check():
            return _with_fake_driver(
                262144,
                lambda: LibTuner._exceeds_device_shared_memory(
                    stub, (x,), _config(128), _META
                ),
            )

        first = check()
        assert first is False, "fitting artifact must pass preflight"

        # Free the old artifact and compile a new one at the same address
        # (same object) that now needs 512 KiB shared memory.
        artifact.metadata.shared = 524288
        second = check()
        assert second is True, (
            "a new over-limit artifact reusing a freed artifact's address "
            "must be rechecked and blocked, not inherit the stale verdict"
        )

        # The device limit (a stable property) is queried once per device;
        # the verdict itself is recomputed from live metadata each time.
        assert getattr(stub, "_device_shared_limits", {}).get(0) == 262144
        assert not hasattr(stub, "_preflight_verdicts"), (
            "verdicts must not be cached per compiled artifact identity"
        )
        # Log dedupe keys on (shared, device), never on artifact identity.
        skips = [m for m in records if "Skip autotuning config" in m]
        assert len(skips) == 1, f"one warning per distinct shared size, got {len(skips)}"
        print("PASS freed artifact's address reused: new over-limit artifact rechecked and blocked")
    finally:
        _logging.getLogger().removeHandler(collector)


def test_device_limit_queried_once_per_device():
    """The per-device limit is cached; verdicts are not."""
    calls = []

    class _CountingActive(_FakeActive):
        def get_device_properties(self, device):
            calls.append(1)
            return super().get_device_properties(device)

    from triton.runtime import driver as triton_driver

    saved = triton_driver.active
    triton_driver.set_active(_CountingActive(262144))
    try:
        artifact = _FakeKernel(shared=131072)
        stub = _fake_self(lambda: artifact)
        x = types.SimpleNamespace(dtype="float32", shape=(4, 8))
        check = lambda: LibTuner._exceeds_device_shared_memory(
            stub, (x,), _config(128), _META
        )
        assert check() is False and check() is False
        assert len(calls) == 1, (
            f"device limit must be cached per device, queried {len(calls)} times"
        )
        artifact.metadata.shared = 524288
        assert check() is True, "verdict must track the live artifact's metadata"
        assert len(calls) == 1, "limit must not be re-queried for the same device"
        print("PASS device limit cached per device, verdict recomputed per artifact")
    finally:
        triton_driver.set_active(saved)


def test_different_device_limits_same_artifact():
    """Same artifact, devices with different limits (review follow-up 5).

    The verdict must follow the CURRENT device's limit: one device with
    256 KiB rejects the artifact while another with 1 MiB accepts it, and
    the per-device cached limits never bleed into each other.
    """
    from triton.runtime import driver as triton_driver

    class _DeviceActive:
        def __init__(self, index, max_shared):
            self._index = index
            self._max_shared = max_shared
            self.utils = self

        def get_current_device(self):
            return self._index

        def get_device_properties(self, device):
            return {"max_shared_mem": self._max_shared}

    saved = triton_driver.active
    try:
        artifact = _FakeKernel(shared=524288)  # 512 KiB
        stub = _fake_self(lambda: artifact)
        x = types.SimpleNamespace(dtype="float32", shape=(4, 8))
        check = lambda: LibTuner._exceeds_device_shared_memory(
            stub, (x,), _config(128), _META
        )

        triton_driver.set_active(_DeviceActive(0, 262144))
        assert check() is True, "artifact over device 0's 256 KiB limit must be blocked"
        triton_driver.set_active(_DeviceActive(1, 1048576))
        assert check() is False, "same artifact fits device 1's 1 MiB limit"
        triton_driver.set_active(_DeviceActive(0, 262144))
        assert check() is True, "back on device 0 the artifact must be blocked again"

        limits = getattr(stub, "_device_shared_limits", {})
        assert limits.get(0) == 262144 and limits.get(1) == 1048576, (
            f"limits must be cached per device separately, got {limits}"
        )
        assert not hasattr(stub, "_preflight_verdicts"), (
            "verdicts must not be cached across devices"
        )
        print("PASS same artifact judged per current device limit (0: blocked, 1: fits)")
    finally:
        triton_driver.set_active(saved)


def test_multi_artifact_mixed_candidates_run_level():
    """Mixed multi-artifact candidates at run level (review follow-up 5).

    Three candidate configs, three distinct compiled artifacts (over-limit,
    legal, over-limit): only the legal one is benchmarked and used for the
    final launch; the over-limit ones are skipped before any launch.
    Uses the REAL preflight with per-config fake artifacts.
    """
    try:
        import torch  # noqa: F401
    except Exception as exc:
        print(f"SKIP: torch unavailable: {exc}")
        sys.exit(2)
    x = _tensor()
    probe = getattr(_build_tuner, "_run_probe_kernel", None)
    if probe is None:

        @triton.jit
        def _mixed_probe_kernel(x_ptr, BLOCK: tl.constexpr):
            pass

        _build_tuner._run_probe_kernel = probe = _mixed_probe_kernel
    launches = []
    artifacts = {
        128: _FakeKernel(shared=524288),  # over-limit
        64: _FakeKernel(shared=131072),   # legal
        96: _FakeKernel(shared=393216),   # over-limit
    }

    def compile_then_launch(*args, **kwargs):
        if kwargs.get("warmup"):
            return artifacts[kwargs["BLOCK"]]
        launches.append(kwargs["BLOCK"])
        return None

    probe.run = compile_then_launch

    def do_bench(kernel_call, quantiles):
        kernel_call()
        return 1.0

    tuner = _build_tuner(
        [_config(128), _config(64), _config(96)], do_bench=do_bench
    )

    _with_fake_driver(262144, lambda: tuner.run(x, grid=(1,), warmup=False))
    assert launches == [64, 64], (
        f"only the legal config may be benchmarked and finally launched, "
        f"got {launches}"
    )
    config_key = _config_key_of(tuner, x)
    assert config_key in tuner.cache, "legal config must be persisted as best config"
    print("PASS mixed multi-artifact candidates: over-limit skipped pre-launch, legal one used")


def test_bench_returns_inf_for_over_limit():
    def behavior():
        return _FakeKernel(shared=393216)

    self_stub = _fake_self(behavior)
    # Bind the real methods onto the stub so the unbound _bench sees a
    # duck-typed self; the parent benchmark must never be reached.
    self_stub._exceeds_device_shared_memory = types.MethodType(
        LibTuner._exceeds_device_shared_memory, self_stub
    )

    def _parent_bench(*args, **kwargs):  # pragma: no cover - must not run
        raise AssertionError("parent benchmark ran for an over-limit config")

    real_bench = LibTuner._bench
    saved_parent = LibTuner.__mro__[1]._bench
    LibTuner.__mro__[1]._bench = staticmethod(_parent_bench)
    try:
        result = _with_fake_driver(
            262144,
            lambda: real_bench(self_stub, (), config=_config(128), **_META),
        )
    finally:
        LibTuner.__mro__[1]._bench = saved_parent
    assert result == [float("inf")] * 3, f"over-limit config must score inf, got {result}"
    print("PASS _bench returns inf without launching for over-limit config")


# ---------------------------------------------------------------------------
# Review follow-up 1: run()-level behavior with stubbed verdicts/kernel.
# ---------------------------------------------------------------------------


def _build_tuner(configs, do_bench):
    """Construct a real LibTuner around a trivial JIT kernel."""
    probe = getattr(_build_tuner, "_run_probe_kernel", None)
    if probe is None:

        @triton.jit
        def _run_probe_kernel(x_ptr, BLOCK: tl.constexpr):
            pass

        _build_tuner._run_probe_kernel = probe = _run_probe_kernel

    policy_cls = LibTuner.get("default")
    tuner = policy_cls(
        probe,
        probe.arg_names,
        configs,
        ["x_ptr"],
        None,
        None,
        do_bench=do_bench,
        strategy="default",
    )
    return tuner


class _CountingKernel:
    """Stub kernel: counts every run (bench or final launch)."""

    def __init__(self):
        self.launches = []

    def run(self, *args, **kwargs):
        self.launches.append(dict(kwargs))
        return None


def _verdict_stub(verdict_by_block):
    def verdict(args, config, meta):
        return verdict_by_block[config.kwargs["BLOCK"]]

    return verdict


def _run_tuner(tuner, x):
    return tuner.run(x, grid=(1,), warmup=False)


def _config_key_of(tuner, x):
    all_args = {"x_ptr": x, "grid": (1,), "warmup": False}
    _args = {k: v for k, v in all_args.items() if k in tuner.arg_names}
    return tuner.get_key(_args)


def _tensor():
    import torch  # local import: only needed for the run-level tests

    return torch.randn(8, 8)


def test_all_candidates_over_limit_never_launches_or_caches():
    try:
        import torch  # noqa: F401
    except Exception as exc:
        print(f"SKIP: torch unavailable: {exc}")
        sys.exit(2)
    x = _tensor()
    kernel = _CountingKernel()
    tuner = _build_tuner([_config(128), _config(64)], do_bench=None)
    tuner.fn = kernel
    tuner._exceeds_device_shared_memory = _verdict_stub({128: True, 64: True})

    raised = None
    try:
        _run_tuner(tuner, x)
    except RuntimeError as exc:
        raised = exc
    assert raised is not None, (
        f"all-over-limit selection must raise a clear error, got {raised!r}"
    )
    assert "shared-memory preflight" in str(raised), str(raised)
    assert kernel.launches == [], (
        f"kernel must never be launched when all candidates are over-limit, "
        f"got {len(kernel.launches)} launches"
    )
    config_key = _config_key_of(tuner, x)
    assert config_key not in tuner.cache, (
        "best-config cache must not be written when all candidates are over-limit"
    )
    print("PASS all candidates over-limit: clear error, zero launches, no best-config write")


def test_legal_candidate_among_over_limit_is_used_for_final_launch():
    try:
        import torch  # noqa: F401
    except Exception as exc:
        print(f"SKIP: torch unavailable: {exc}")
        sys.exit(2)
    x = _tensor()
    kernel = _CountingKernel()

    def do_bench(kernel_call, quantiles):
        kernel_call()
        return 1.0

    tuner = _build_tuner([_config(128), _config(64)], do_bench=do_bench)
    tuner.fn = kernel
    tuner._exceeds_device_shared_memory = _verdict_stub({128: True, 64: False})

    _run_tuner(tuner, x)
    assert len(kernel.launches) == 2, (
        f"expected one bench launch + one final launch, got {len(kernel.launches)}"
    )
    final = kernel.launches[-1]
    assert final.get("BLOCK") == 64, (
        f"final launch must use the only legal candidate, got BLOCK={final.get('BLOCK')}"
    )
    config_key = _config_key_of(tuner, x)
    assert config_key in tuner.cache, "legal candidate must be persisted as best config"
    print("PASS legal candidate among over-limit ones: benchmarked and used for the final launch")


# ---------------------------------------------------------------------------
# Review follow-up 3: the verdict cache must follow the compile
# specialization, not the autotune config.  Same tuner, same config, only a
# call-time constexpr (TILE) changes the specialization:
#   legal -> over-limit: the second call must be blocked (no launch);
#   over-limit -> legal: the second call must run.
# Uses the REAL `_exceeds_device_shared_memory` with a stubbed driver and a
# real JITFunction whose warmup compile returns one fake artifact per
# specialization (mirroring triton's kernel_cache object identity).
# ---------------------------------------------------------------------------


def _specialization_probe():
    probe = getattr(_specialization_probe, "_kernel", None)
    if probe is None:

        @triton.jit
        def _spec_kernel(x_ptr, TILE: tl.constexpr, BLOCK: tl.constexpr):
            pass

        _specialization_probe._kernel = probe = _spec_kernel
    return probe


_ARTIFACTS = {1: 131072, 2: 524288}  # TILE -> compiled shared memory bytes
_LIMIT = 262144


def _install_spec_compile(probe, warmups):
    """Simulate triton's kernel_cache: one stable artifact per TILE."""

    def run(*args, **kwargs):
        if kwargs.get("warmup"):
            tile = kwargs["TILE"]
            warmups.append(tile)
            return _FakeKernel(shared=_ARTIFACTS[tile])
        return None

    probe.run = run


def test_legal_then_over_limit_second_call_is_blocked():
    try:
        import torch  # noqa: F401
    except Exception as exc:
        print(f"SKIP: torch unavailable: {exc}")
        sys.exit(2)
    x = _tensor()
    probe = _specialization_probe()
    warmups, launches = [], []

    def counting_run(*args, **kwargs):
        if kwargs.get("warmup"):
            warmups.append(kwargs["TILE"])
            return _FakeKernel(shared=_ARTIFACTS[kwargs["TILE"]])
        launches.append(kwargs["TILE"])
        return None

    probe.run = counting_run

    def fresh_tuner():
        tuner = LibTuner.get("default")(
            probe,
            probe.arg_names,
            [_config(64)],  # single config: run() takes the non-benchmark path
            ["x_ptr"],
            None,
            None,
            strategy="default",
        )
        return tuner

    def run(tuner, tile):
        return _with_fake_driver(
            _LIMIT, lambda: tuner.run(x, grid=(1,), warmup=False, TILE=tile)
        )

    # legal -> over-limit: the over-limit call must be blocked.
    tuner = fresh_tuner()
    run(tuner, 1)
    assert launches == [1], f"legal specialization must launch, got {launches}"
    raised = None
    try:
        run(tuner, 2)
    except RuntimeError as exc:
        raised = exc
    assert raised is not None and "shared-memory preflight" in str(raised), (
        f"over-limit specialization must be blocked, got {raised!r}"
    )
    assert launches == [1], (
        f"second (over-limit) call must not launch, got {launches}"
    )
    print("PASS legal->over-limit on one tuner/config: second call blocked without launch")

    # over-limit -> legal: the legal call must run (fresh tuner, fresh verdicts,
    # same probe kernel cache semantics).
    tuner_b = fresh_tuner()
    raised_b = None
    try:
        run(tuner_b, 2)
    except RuntimeError as exc:
        raised_b = exc
    assert raised_b is not None, "over-limit specialization must be blocked"
    assert launches == [1], f"over-limit first call must not launch, got {launches}"
    run(tuner_b, 1)
    assert launches == [1, 1], (
        f"legal specialization after an over-limit one must launch, got {launches}"
    )
    print("PASS over-limit->legal on one tuner/config: second call runs")


# ---------------------------------------------------------------------------
# Review follow-up 4: after the kernel cache is cleared and the old artifact
# freed, a freshly compiled over-limit artifact can reuse the freed object's
# address.  The run-level flow must recheck it and block the final launch.
# Simulated deterministically: the probe's compile returns one artifact that
# fits, then (after "cache cleared / freed") the SAME object with an
# over-limit binary — identical id, different shared-memory requirement.
# ---------------------------------------------------------------------------


def test_freed_artifact_address_reused_run_level_blocked():
    try:
        import torch  # noqa: F401
    except Exception as exc:
        print(f"SKIP: torch unavailable: {exc}")
        sys.exit(2)
    x = _tensor()
    probe = _specialization_probe()
    launches = []
    # One artifact object: the "freed then reallocated at the same address"
    # scenario.  Its binary starts fitting (128 KiB), then goes over limit.
    artifact = _FakeKernel(shared=131072)

    def compile_then_launch(*args, **kwargs):
        if kwargs.get("warmup"):
            return artifact
        launches.append(kwargs["TILE"])
        return None

    probe.run = compile_then_launch

    tuner = LibTuner.get("default")(
        probe,
        probe.arg_names,
        [_config(64)],  # single config: run() takes the non-benchmark path
        ["x_ptr"],
        None,
        None,
        strategy="default",
    )

    def run():
        return _with_fake_driver(
            262144, lambda: tuner.run(x, grid=(1,), warmup=False, TILE=1)
        )

    # First call: fitting artifact -> normal launch.
    run()
    assert launches == [1], f"fitting artifact must launch, got {launches}"

    # Kernel cache cleared, old artifact freed; the new over-limit artifact
    # is compiled into the same object address.
    artifact.metadata.shared = 524288

    # Second call: stale id-keyed caching would pass; the live recheck must
    # block before launch.
    raised = None
    try:
        run()
    except RuntimeError as exc:
        raised = exc
    assert raised is not None and "shared-memory preflight" in str(raised), (
        f"reallocated over-limit artifact must be blocked, got {raised!r}"
    )
    assert launches == [1], (
        f"second call must not launch after the artifact became over-limit, "
        f"got {launches}"
    )
    print("PASS freed artifact address reused at run level: new over-limit artifact blocked, zero launches")


def main() -> int:
    test_over_limit_config_is_skipped()
    test_fitting_config_passes()
    test_missing_shared_metadata_passes()
    test_precompile_failure_falls_back()
    test_address_reuse_artifact_is_rechecked()
    test_device_limit_queried_once_per_device()
    test_different_device_limits_same_artifact()
    test_multi_artifact_mixed_candidates_run_level()
    test_bench_returns_inf_for_over_limit()
    test_all_candidates_over_limit_never_launches_or_caches()
    test_legal_candidate_among_over_limit_is_used_for_final_launch()
    test_legal_then_over_limit_second_call_is_blocked()
    test_freed_artifact_address_reused_run_level_blocked()
    print("ALL PREFLIGHT GUARD TESTS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
