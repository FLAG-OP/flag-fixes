#!/usr/bin/env python3
"""Run the original retrieval trainer with a short process-group timeout.

Diagnostic only: allows a hanging collective to fail in ~60 s instead of the
vendor default 600 s.  No training-path change.
"""
from __future__ import annotations

import os
from datetime import timedelta

import torch.distributed as dist


def main() -> None:
    timeout_s = int(os.environ.get("FLAGSCALE_PG_TIMEOUT_SEC", "60"))
    original = dist.init_process_group

    def init_with_timeout(*args, **kwargs):
        kwargs.setdefault("timeout", timedelta(seconds=timeout_s))
        return original(*args, **kwargs)

    dist.init_process_group = init_with_timeout
    from flagscale.train import train_retrieval

    train_retrieval.main()


if __name__ == "__main__":
    main()
