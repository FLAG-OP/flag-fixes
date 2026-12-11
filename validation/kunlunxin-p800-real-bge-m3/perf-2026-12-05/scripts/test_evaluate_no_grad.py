#!/usr/bin/env python3
"""CPU regression: evaluate_epoch must stay under torch.no_grad().

Run with the FlagScale tree on PYTHONPATH.  This catches the phase-sync patch
mistake where @torch.no_grad() landed on the helper instead of evaluate_epoch.
"""
from __future__ import annotations

import contextlib
import sys
from unittest import mock

import torch

import flagscale.train.train_retrieval as tr


def main() -> int:
    seen = {}

    def fake_loss(model, processor, task, batch, device, temperature):
        seen["grad_enabled"] = torch.is_grad_enabled()
        return torch.tensor(1.0)

    with mock.patch.object(tr, "loss_for_batch", fake_loss), \
         mock.patch.object(tr, "autocast_context", lambda *a, **k: contextlib.nullcontext()), \
         mock.patch.object(tr, "reduce_metrics", lambda total, count, device: total / count):
        value = tr.evaluate_epoch(
            torch.nn.Linear(1, 1), None, "task", [None], torch.device("cpu"), 0.05, "bf16"
        )

    if seen.get("grad_enabled") is not False:
        print(f"FAIL: evaluate loss ran with grad_enabled={seen.get('grad_enabled')}")
        return 1
    if value != 1.0:
        print(f"FAIL: unexpected value {value}")
        return 1
    print("PASS: evaluate_epoch ran under torch.no_grad(), value=1.0")
    return 0


if __name__ == "__main__":
    sys.exit(main())
