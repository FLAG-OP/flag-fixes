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


def test_verdict_cached_per_compiled_kernel():
    """Verdicts key on compiled-kernel identity (review follow-up 3).

    The warmup lookup runs per check (it is what identifies the compiled
    artifact), but the skip decision is made and cached once per artifact:
    the same compiled artifact (same compile specialization) logs the skip
    once and reuses its verdict; a different artifact — e.g. produced by
    different call-time constexpr values — is decided fresh.
    """
    import logging as _logging

    records: list[str] = []

    class _Collector(_logging.Handler):
        def emit(self, record):
            records.append(record.getMessage())

    collector = _Collector()
    _logging.getLogger().addHandler(collector)
    try:
        artifact = _FakeKernel(shared=524288)
        compile_calls = []

        def same_behavior():
            compile_calls.append(1)
            return artifact  # kernel cache: same specialization -> same object

        stub = _fake_self(same_behavior)
        x = types.SimpleNamespace(dtype="float32", shape=(4, 8))

        def check():
            return _with_fake_driver(
                262144,
                lambda: LibTuner._exceeds_device_shared_memory(
                    stub, (x,), _config(128), _META
                ),
            )

        first = check()
        second = check()
        assert first is True and second is True
        skips = [m for m in records if "Skip autotuning config" in m]
        assert len(skips) == 1, (
            f"same compiled artifact must decide once, got {len(skips)} decisions"
        )
        assert len(stub._preflight_verdicts) == 1, "one artifact, one verdict entry"

        def fresh_behavior():
            # A different specialization compiles to a different object.
            return _FakeKernel(shared=524288)

        stub2 = _fake_self(fresh_behavior)

        def check2():
            return _with_fake_driver(
                262144,
                lambda: LibTuner._exceeds_device_shared_memory(
                    stub2, (x,), _config(128), _META
                ),
            )

        check2()
        check2()
        assert len(stub2._preflight_verdicts) == 2, (
            "different compiled artifacts must be decided fresh, one verdict each "
            f"(got {len(stub2._preflight_verdicts)})"
        )
        print("PASS verdict cached per compiled-kernel identity, fresh per new artifact")
    finally:
        _logging.getLogger().removeHandler(collector)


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


def main() -> int:
    test_over_limit_config_is_skipped()
    test_fitting_config_passes()
    test_missing_shared_metadata_passes()
    test_precompile_failure_falls_back()
    test_verdict_cached_per_compiled_kernel()
    test_bench_returns_inf_for_over_limit()
    test_all_candidates_over_limit_never_launches_or_caches()
    test_legal_candidate_among_over_limit_is_used_for_final_launch()
    test_legal_then_over_limit_second_call_is_blocked()
    print("ALL PREFLIGHT GUARD TESTS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
