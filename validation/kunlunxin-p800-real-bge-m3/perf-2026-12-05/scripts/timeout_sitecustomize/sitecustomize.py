"""Infra-only diagnostics for the 3-card first-step probe.

- Prints the requested process-group timeout (the trainer source is unchanged).
- Optionally dumps all thread stacks every FLAGSCALE_FAULT_SEC seconds, so a
  first-step hang shows whether each rank is in compile, fwd/bwd, or a
  collective.  It does not change the model, data, loss, optimizer, or math.
"""
import datetime
import faulthandler
import os

import torch.distributed as dist

_orig = dist.init_process_group


def _patched(*args, **kwargs):
    print(
        "[pg-timeout] init_process_group "
        f"kwargs={kwargs} TORCH_XCCL_HEARTBEAT_TIMEOUT_SEC="
        f"{os.environ.get('TORCH_XCCL_HEARTBEAT_TIMEOUT_SEC')} "
        f"TORCH_XCCL_WAIT_TIMEOUT_DUMP_MILSEC="
        f"{os.environ.get('TORCH_XCCL_WAIT_TIMEOUT_DUMP_MILSEC')}",
        flush=True,
    )
    kwargs.setdefault("timeout", datetime.timedelta(minutes=30))
    return _orig(*args, **kwargs)


dist.init_process_group = _patched

_fault_log = os.environ.get("FLAGSCALE_FAULT_LOG")
if _fault_log:
    os.makedirs(os.path.dirname(os.path.abspath(_fault_log)), exist_ok=True)
    _f = open(_fault_log, "a")
    faulthandler.dump_traceback_later(
        int(os.environ.get("FLAGSCALE_FAULT_SEC", "60")), repeat=True, file=_f
    )
    print(f"[faulthandler] {_fault_log}", flush=True)
