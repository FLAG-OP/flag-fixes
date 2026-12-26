#!/usr/bin/env python3
"""Diagnostic: put FSDP2 copy-in on the all-gather side stream.

The failing trace showed rank 2 returning from the all-gather but not
entering the next collective.  FSDP2 copies
the sharded inputs on ``all_gather_copy_in_stream`` and then makes
``all_gather_stream`` wait for it before the collective.  If that cross-stream
event is unreliable on XCCL, running copy-in on the all-gather stream removes
the dependency while keeping the all-gather overlapped with main-stream
compute (unlike the full single-stream variant).
"""
from __future__ import annotations

import torch.distributed.fsdp._fully_shard._fsdp_param_group as fsdp_pg


def main() -> None:
    original_lazy_init = fsdp_pg.FSDPCommContext.lazy_init

    def lazy_init_copyin_on_allgather(self, device):
        original_lazy_init(self, device)
        # Same side stream for copy-in and the collective; leave the
        # reduce-scatter stream and the main stream untouched.
        self.all_gather_copy_in_stream = self.all_gather_stream

    fsdp_pg.FSDPCommContext.lazy_init = lazy_init_copyin_on_allgather
    from flagscale.train import train_retrieval

    train_retrieval.main()


if __name__ == "__main__":
    main()
