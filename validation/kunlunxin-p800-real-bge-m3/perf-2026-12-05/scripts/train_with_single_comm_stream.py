#!/usr/bin/env python3
"""Diagnostic: run the original trainer with FSDP2 communication on one stream.

On this P800/XCCL build FSDP2's implicit prefetch uses separate copy-in and
all-gather streams plus events.  A trace of a failing combo run showed rank 2
entering the same ``_allgather_base`` (4,204,892 elements) as ranks 0/1 but
returning but not entering the next collective while ranks 0/1 proceeded.  This
wrapper serializes FSDP2's all-gather/reduce-scatter onto the current stream so
the collective and its input/output lifetime are ordered explicitly.

No env flag: this script is the diagnostic variant.  Compare against the
unmodified entry under the same cards/input/timeout.
"""
from __future__ import annotations

import torch.distributed.fsdp._fully_shard._fsdp_param_group as fsdp_pg


def main() -> None:
    original_lazy_init = fsdp_pg.FSDPCommContext.lazy_init

    def lazy_init_single_stream(self, device):
        original_lazy_init(self, device)
        current = self.device_handle.current_stream()
        # Reuse the current stream for copy-in, all-gather and reduce-scatter.
        # The FSDP2 wait/event calls remain valid (waiting on the same stream
        # is a no-op), but no collective can outlive the stream that produced
        # its input buffer.
        self.all_gather_copy_in_stream = current
        self.all_gather_stream = current
        self.reduce_scatter_stream = current

    fsdp_pg.FSDPCommContext.lazy_init = lazy_init_single_stream
    from flagscale.train import train_retrieval

    train_retrieval.main()


if __name__ == "__main__":
    main()
