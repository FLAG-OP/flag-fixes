#!/usr/bin/env python3
"""Input-trace run with the FSDP2 single-stream correctness workaround."""
from __future__ import annotations

import torch.distributed.fsdp._fully_shard._fsdp_param_group as fsdp_pg
import train_with_input_trace as trace


def main() -> None:
    original_lazy_init = fsdp_pg.FSDPCommContext.lazy_init

    def lazy_init_single_stream(self, device):
        original_lazy_init(self, device)
        current = self.device_handle.current_stream()
        self.all_gather_copy_in_stream = current
        self.all_gather_stream = current
        self.reduce_scatter_stream = current

    fsdp_pg.FSDPCommContext.lazy_init = lazy_init_single_stream
    trace.main()


if __name__ == "__main__":
    main()
