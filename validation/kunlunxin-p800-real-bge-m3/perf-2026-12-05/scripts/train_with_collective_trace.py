#!/usr/bin/env python3
"""Run the original retrieval trainer with per-rank collective tracing.

This wrapper does not change the training path.  It installs a JSONL trace
around the two all-gather entry points that FSDP2 uses on this vendor build:

* ``ProcessGroup*.allgather_into_tensor_coalesced`` (the coalesced shim), and
* ``torch.distributed._functional_collectives.all_gather_tensor`` (DTensor).

Each record carries rank/seq/numel/dtype/enter/done time plus a compact Python
stack, so the first rank-to-rank divergence (different tensor/order, or a rank
that does not enter the next collective) is visible without a profiler.

Env:
  FLAGSCALE_COLLECTIVE_TRACE_DIR   output directory (required to trace)
  FLAGSCALE_COLLECTIVE_TRACE_STACK 1 to include a 12-frame stack (default 1)
"""
from __future__ import annotations

import json
import os
import time
import traceback

import torch


TRACE_DIR = os.environ.get("FLAGSCALE_COLLECTIVE_TRACE_DIR", "")
TRACE_STACK = os.environ.get("FLAGSCALE_COLLECTIVE_TRACE_STACK", "1") not in {"0", "false", "no"}
_RANK = int(os.environ.get("RANK", "0"))
_WORLD = int(os.environ.get("WORLD_SIZE", "1"))
_SEQ = 0
_PATH = None


def _path() -> str | None:
    global _PATH
    if not TRACE_DIR:
        return None
    if _PATH is None:
        os.makedirs(TRACE_DIR, exist_ok=True)
        _PATH = os.path.join(TRACE_DIR, f"rank{_RANK}.jsonl")
    return _PATH


def _stack() -> list[str]:
    if not TRACE_STACK:
        return []
    frames = traceback.extract_stack(limit=18)[:-2]
    out = []
    for frame in frames:
        out.append(f"{os.path.basename(frame.filename)}:{frame.lineno}:{frame.name}")
    return out


def _record(event: str, seq: int, t: float, **fields) -> None:
    path = _path()
    if path is None:
        return
    rec = {"event": event, "rank": _RANK, "world": _WORLD, "seq": seq, "t": round(t, 6)}
    rec.update(fields)
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, separators=(",", ":")) + "\n")


def _describe(tensor) -> dict:
    return {
        "shape": list(tensor.shape),
        "numel": int(tensor.numel()),
        "dtype": str(tensor.dtype),
        "device": str(tensor.device),
        "contiguous": bool(tensor.is_contiguous()),
    }


def _log_device() -> None:
    path = _path()
    if path is None:
        return
    info = {"cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES")}
    try:
        info["torch_cuda_current_device"] = int(torch.cuda.current_device())
        props = torch.cuda.get_device_properties(torch.cuda.current_device())
        info["device_name"] = props.name
        info["pci_bus_id"] = getattr(props, "pci_bus_id", None)
        info["total_memory"] = int(props.total_memory)
    except Exception as exc:  # pragma: no cover - vendor dependent
        info["device_error"] = f"{type(exc).__name__}: {exc}"
    _record("init", 0, time.time(), **info)


def _wrap_dist_collectives() -> None:
    """Trace the collectives FSDP2 actually calls on this torch build.

    The installed FSDP2 uses ``dist.all_gather_into_tensor`` via its
    ``DefaultAllGather``/``ProcessGroupAllocAllGather`` objects and
    ``dist.reduce_scatter_tensor`` for gradients.  The older ``funcol`` and
    ``allgather_into_tensor_coalesced`` shims are not on the training path, so
    patching only those misses the first divergence.
    """
    import torch.distributed as dist

    def make_wrapper(orig, op_name):
        def wrapped(*args, **kwargs):
            global _SEQ
            _SEQ += 1
            seq = _SEQ
            t0 = time.time()
            try:
                output = kwargs.get("output", args[0] if len(args) > 0 else None)
                input_tensor = kwargs.get("input", args[1] if len(args) > 1 else None)
                group = kwargs.get("group", args[2] if len(args) > 2 else None)
                async_op = kwargs.get("async_op", args[3] if len(args) > 3 else False)
            except Exception:
                output = input_tensor = group = None
                async_op = None
            fields = {
                "kind": f"dist.{op_name}",
                "op": op_name,
                "async_op": bool(async_op) if async_op is not None else None,
                "in": _describe(input_tensor) if torch.is_tensor(input_tensor) else None,
                "out": _describe(output) if torch.is_tensor(output) else None,
                "group_size": int(group.size()) if hasattr(group, "size") else None,
                "stack": _stack(),
            }
            _record("enter", seq, t0, **fields)
            result = orig(*args, **kwargs)
            _record(
                "done", seq, time.time(),
                kind=f"dist.{op_name}",
                op=op_name,
                duration_s=round(time.time() - t0, 6),
                in_numel=fields["in"]["numel"] if fields["in"] else None,
                out_numel=fields["out"]["numel"] if fields["out"] else None,
            )
            return result

        return wrapped

    for name in ("all_gather_into_tensor", "reduce_scatter_tensor"):
        orig = getattr(dist, name, None)
        if callable(orig) and not getattr(orig, "__flagscale_traced__", False):
            wrapped = make_wrapper(orig, name)
            wrapped.__flagscale_traced__ = True
            setattr(dist, name, wrapped)


def install_trace() -> None:
    if not TRACE_DIR:
        return
    _log_device()
    _wrap_dist_collectives()

    import flagscale.train.utils.parallel as parallel

    original_install = parallel.install_coalesced_allgather_shim

    def install_and_wrap(log=lambda msg: None):
        installed = original_install(log=log)
        # Wrap the coalesced per-tensor shim on whichever process-group class
        # got patched.  One FSDP2 call can carry several (out, in) pairs.
        for cls_name in ("ProcessGroupXCCL", "ProcessGroupNCCL", "ProcessGroupHCCL", "ProcessGroupGloo"):
            cls = getattr(torch.distributed, cls_name, None)
            if cls is None:
                try:
                    from torch._C import _distributed_c10d as _c10d

                    cls = getattr(_c10d, cls_name, None)
                except Exception:
                    cls = None
            if cls is None:
                continue
            method = getattr(cls, "allgather_into_tensor_coalesced", None)
            if method is None or getattr(method, "__flagscale_traced__", False):
                continue

            def make_wrapper(orig, name):
                def wrapped(self, output_tensors, input_tensors, opts=None):
                    global _SEQ
                    _SEQ += 1
                    seq = _SEQ
                    pairs = []
                    t0 = time.time()
                    try:
                        for idx, (out, inp) in enumerate(zip(output_tensors, input_tensors)):
                            pairs.append(
                                {
                                    "idx": idx,
                                    "in": _describe(inp),
                                    "out": _describe(out),
                                    "group_size": int(self.size()),
                                }
                            )
                    except Exception as exc:  # pragma: no cover
                        pairs.append({"describe_error": f"{type(exc).__name__}: {exc}"})
                    _record(
                        "enter", seq, t0,
                        kind=f"{name}.allgather_into_tensor_coalesced",
                        op="_ALLGATHER_BASE",
                        pairs=pairs,
                        stack=_stack(),
                    )
                    works = orig(self, output_tensors, input_tensors, opts)
                    _record(
                        "done", seq, time.time(),
                        kind=f"{name}.allgather_into_tensor_coalesced",
                        op="_ALLGATHER_BASE",
                        duration_s=round(time.time() - t0, 6),
                        pairs=pairs,
                    )
                    return works
                return wrapped

            setattr(cls, "allgather_into_tensor_coalesced", make_wrapper(method, cls_name))
        return installed

    parallel.install_coalesced_allgather_shim = install_and_wrap

    # Wrap the funcol fallback after the original shim installs it.  Importing
    # here is safe: torch is already loaded, and the shim only assigns a
    # Python function.
    import torch.distributed._functional_collectives as funcol

    original_install(log=lambda msg: print(f"[collective-trace] {msg}", flush=True))

    original_funcol = funcol.all_gather_tensor

    def traced_all_gather_tensor(tensor, gather_dim, group, tag=""):
        global _SEQ
        _SEQ += 1
        seq = _SEQ
        t0 = time.time()
        try:
            pg = parallel._process_group_classes()
            group_size = None
            for cls in pg:
                pass
            if isinstance(group, torch.distributed.ProcessGroup):
                group_size = int(group.size())
            else:
                getter = getattr(group, "get_group", None)
                if callable(getter):
                    group_size = int(getter().size())
        except Exception:
            group_size = None
        fields = {
            "kind": "funcol.all_gather_tensor",
            "op": "_ALLGATHER_BASE",
            "in": _describe(tensor),
            "gather_dim": int(gather_dim),
            "group_size": group_size,
            "stack": _stack(),
        }
        _record("enter", seq, t0, **fields)
        out = original_funcol(tensor, gather_dim, group, tag)
        _record(
            "done", seq, time.time(),
            kind="funcol.all_gather_tensor",
            op="_ALLGATHER_BASE",
            duration_s=round(time.time() - t0, 6),
            in_shape=fields["in"]["shape"],
            out_shape=list(out.shape) if torch.is_tensor(out) else None,
        )
        return out

    funcol.all_gather_tensor = traced_all_gather_tensor


def main() -> None:
    install_trace()
    timeout_s = int(os.environ.get("FLAGSCALE_PG_TIMEOUT_SEC", "0") or "0")
    if timeout_s > 0:
        import torch.distributed as dist
        from datetime import timedelta

        original = dist.init_process_group

        def init_with_timeout(*args, **kwargs):
            kwargs.setdefault("timeout", timedelta(seconds=timeout_s))
            return original(*args, **kwargs)

        dist.init_process_group = init_with_timeout
    from flagscale.train import train_retrieval

    train_retrieval.main()


if __name__ == "__main__":
    main()
