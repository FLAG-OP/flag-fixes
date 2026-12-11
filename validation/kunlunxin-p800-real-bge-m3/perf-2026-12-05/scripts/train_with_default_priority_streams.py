#!/usr/bin/env python3
"""Diagnostic: FSDP2 separate streams with default (not high) priority.

Hypothesis: the XCCL event-queue all-gather hang is a race specific to
high-priority streams.  Keep FSDP2's separate copy-in/all-gather/reduce-scatter
streams and its event waits (so the vendor event path stays enabled), but
create those streams with priority 0 instead of -1.
"""
from __future__ import annotations

import os
from datetime import timedelta

import torch.distributed as dist
import torch.distributed.fsdp._fully_shard._fsdp_param_group as fsdp_pg


def main() -> None:
    original_lazy_init = fsdp_pg.FSDPCommContext.lazy_init

    def lazy_init_default_priority(self, device):
        original_lazy_init(self, device)
        self.all_gather_copy_in_stream = self.device_handle.Stream(priority=0)
        self.all_gather_stream = self.device_handle.Stream(priority=0)
        self.reduce_scatter_stream = self.device_handle.Stream(priority=0)

    fsdp_pg.FSDPCommContext.lazy_init = lazy_init_default_priority

    timeout_s = int(os.environ.get("FLAGSCALE_PG_TIMEOUT_SEC", "0") or "0")
    if timeout_s > 0:
        original = dist.init_process_group

        def init_with_timeout(*args, **kwargs):
            kwargs.setdefault("timeout", timedelta(seconds=timeout_s))
            return original(*args, **kwargs)

        dist.init_process_group = init_with_timeout

    from flagscale.train import train_retrieval

    train_retrieval.main()


if __name__ == "__main__":
    main()
