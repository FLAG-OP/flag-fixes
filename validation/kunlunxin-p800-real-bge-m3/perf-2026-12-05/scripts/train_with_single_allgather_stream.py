#!/usr/bin/env python3
"""Diagnostic: serialize only FSDP2 all-gather, keep reduce-scatter overlap.

The failing trace showed only the all-gather path (rank 2 returned from
``_allgather_base`` but did not enter the next collective); reduce-scatter
was not implicated.  This variant replaces
the copy-in/all-gather streams with the current stream but leaves the
reduce-scatter stream alone, to quantify the cost of the narrower fix.
"""
from __future__ import annotations

import torch.distributed.fsdp._fully_shard._fsdp_param_group as fsdp_pg


def main() -> None:
    original_lazy_init = fsdp_pg.FSDPCommContext.lazy_init

    def lazy_init_single_allgather_stream(self, device):
        original_lazy_init(self, device)
        current = self.device_handle.current_stream()
        self.all_gather_copy_in_stream = current
        self.all_gather_stream = current

    fsdp_pg.FSDPCommContext.lazy_init = lazy_init_single_allgather_stream
    from flagscale.train import train_retrieval

    train_retrieval.main()


if __name__ == "__main__":
    main()
