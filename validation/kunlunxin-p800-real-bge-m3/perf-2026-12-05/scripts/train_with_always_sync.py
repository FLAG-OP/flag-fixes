#!/usr/bin/env python3
"""Run the real trainer with FSDP2 gradient-sync skipping disabled.

`train_epoch` normally wraps non-window-end micro-batches in
`parallel_utils.gradient_sync_disabled(model)` to skip the gradient
reduce-scatter until the accumulation window ends.  This entrypoint replaces
that context with `nullcontext` so every micro-batch syncs gradients.  The
model, data, loss, optimizer, accumulation and math are unchanged; only the
communication schedule is conservative.  Used to test whether the 3-card
first-step collective timeout is caused by that switch.
"""
import argparse
import contextlib

from omegaconf import OmegaConf

import flagscale.train.train_retrieval as tr

ap = argparse.ArgumentParser()
ap.add_argument("--config-file", required=True)
a = ap.parse_args()
tr.parallel_utils.gradient_sync_disabled = lambda model: contextlib.nullcontext()
print("[always-sync] gradient_sync_disabled -> nullcontext", flush=True)
tr.train(OmegaConf.load(a.config_file))
