"""Infra-only: raise the XCCL process-group timeout for the 3-card first-step compile.

The trainer entry uses the default 600 s watchdog.  The fixed GELU + FAST first
step can spend longer than that compiling/tuning on one rank while the others
wait in an all-gather, which is a watchdog timeout rather than a deadlock.
This does not change the model, data, loss, optimizer, or math.
"""
import datetime
import torch.distributed as dist

_orig = dist.init_process_group


def _patched(*args, **kwargs):
    kwargs.setdefault("timeout", datetime.timedelta(minutes=30))
    return _orig(*args, **kwargs)


dist.init_process_group = _patched
