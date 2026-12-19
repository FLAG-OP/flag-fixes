#!/usr/bin/env python3
"""Short switch verification for strict_safe_host.

  --mode windows : CPU tiny model exercising the shared train_epoch/LossWindow
                   logic: ordinary window, tail window, NaN/Inf injection in
                   first and tail micro-batches (optimizer.step must not run).
  --mode masks   : real BGE-M3 forward on device with fast-mask enabled:
                   alternating all-ones/padded masks, marker-free fallback
                   path, exception flag clearing, pinned-H2D/event counters.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import resource
import sys
import time
from types import SimpleNamespace

import torch
import torch.nn as nn


def _windows_mode() -> int:
    sys.path.insert(0, "/workspace/evidence")
    from flagscale.train import train_retrieval as tr

    class TinyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.w = nn.Parameter(torch.tensor(1.0, dtype=torch.float32))

    class FakeLoader:
        def __init__(self, n):
            self.batches = [{"coef": 0.5 + 0.03 * i} for i in range(n)]
            self.dataset = SimpleNamespace()

        def __iter__(self):
            for i, b in enumerate(self.batches):
                yield {"coef": b["coef"], "idx": i}

    def run_case(n_micro: int, defer: bool, inject_at=None, inject_val=None):
        model = TinyModel()
        opt = torch.optim.SGD([model.w], lr=0.1)
        updates = {"n": 0}
        orig_step = opt.step
        def counted_step(*args, **kwargs):
            updates["n"] += 1
            return orig_step(*args, **kwargs)
        opt.step = counted_step
        counter = {"i": 0}
        def fake_loss(model_, processor, task, batch, device, temperature):
            i = counter["i"]
            counter["i"] += 1
            loss = model_.w * float(batch["coef"])
            if inject_at is not None and i == inject_at and inject_val is not None:
                return loss + torch.tensor(inject_val, dtype=loss.dtype, device=loss.device)
            return loss
        tr.loss_for_batch = fake_loss
        tr._DEFER_LOSS_SYNC = bool(defer)
        tr._STRICT_STATS = True
        tr._LOSS_WINDOW_STATS.update({"defer_enabled": bool(defer), "strict_stats": True,
                                      "micro_batches": 0, "flushes": 0, "flushed_values": 0})
        err = None
        avg = None
        try:
            avg = tr.train_epoch(
                model, None, FakeLoader(n_micro), 1, "embedding", torch.device("cpu"),
                0.05, opt, [model.w], 4, 0.0, "fp32", 0,
                wandb_run=None, step_state=None, lr_scheduler=None, warmup_steps=0,
            )
        except FloatingPointError as exc:
            err = str(exc)
        return {
            "n_micro": n_micro, "defer": bool(defer), "inject_at": inject_at,
            "inject_val": None if inject_val is None else str(inject_val),
            "error": err, "returned_loss": avg, "updates": updates["n"],
            "param": float(model.w.detach().item()),
            "window_stats": tr.defer_loss_stats(),
        }

    out = {"mode": "windows", "switches": {
        "env_FLAGSCALE_DEFER_LOSS_SYNC": os.environ.get("FLAGSCALE_DEFER_LOSS_SYNC"),
        "parsed_module_defer": bool(tr._DEFER_LOSS_SYNC),
        "strict_stats": bool(tr._STRICT_STATS),
    }, "cases": []}
    ok = True
    for n in (8, 10):
        off = run_case(n, defer=False)
        on = run_case(n, defer=True)
        same = (
            off["error"] is None and on["error"] is None
            and off["returned_loss"] == on["returned_loss"]
            and off["updates"] == on["updates"]
            and off["param"] == on["param"]
        )
        expected_updates = 2 if n == 8 else 3
        good = same and off["updates"] == expected_updates
        ok &= good
        out["cases"].append({"case": f"normal_{n}", "ok": good, "off": off, "on": on,
                             "expected_updates": expected_updates})
    for inject_at, label in ((0, "first_micro"), (9, "tail_micro")):
        for val_name, val in (("nan", float("nan")), ("inf", float("inf"))):
            for defer in (False, True):
                r = run_case(10, defer=defer, inject_at=inject_at, inject_val=val)
                expected_updates = 0 if inject_at == 0 else 2
                good = r["error"] is not None and r["updates"] == expected_updates
                ok &= good
                out["cases"].append({"case": f"inject_{label}_{val_name}_{'defer' if defer else 'off'}",
                                     "ok": good, "expected_updates": expected_updates, **r})
    out["ok"] = ok
    print(json.dumps(out, indent=1, default=str))
    return 0 if ok else 1


def _masks_mode() -> int:
    sys.path.insert(0, "/workspace/evidence")
    from bge_numerics_common import setup, build
    from flagscale.models.retrieval import unwrap_model
    import flagscale.models.retrieval.transformer_encoder as te
    import flagscale.train.losses.retrieval as loss_mod

    dev, _, _ = setup("/workspace/FlagScale", "cuda", None, 42)
    B = build("/workspace/FlagScale/examples/retrieval/conf/train/bge_m3.yaml", dev, 60)
    model = B["model"]
    base = unwrap_model(model)
    base.eval()
    tok = base.tokenizer
    texts_all = ["hello world"] * 4
    texts_pad = ["hi", "a much longer sentence with quite a few more words in it", "middle length text here", "x y z"]
    feats_by_kind = {}
    for kind, texts in (("all_ones", texts_all), ("padding", texts_pad)):
        feats = base.prepare_embedding_inputs(texts)
        mask = feats["attention_mask"]
        nz = int((mask == 0).sum().item())
        if kind == "all_ones" and nz != 0:
            raise SystemExit("fixture all_ones unexpectedly has padding")
        if kind == "padding" and nz == 0:
            raise SystemExit("fixture padding unexpectedly has no padding")
        feats_by_kind[kind] = feats

    outputs = {}
    matches = {}
    with torch.no_grad():
        for cycle in range(2):
            for kind in ("all_ones", "padding"):
                feats = feats_by_kind[kind]
                moved_fast = loss_mod.move_features(feats, dev)
                out_fast = base(moved_fast)["sentence_embedding"]
                plain = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in feats.items()}
                out_fallback = base(plain)["sentence_embedding"]
                torch.cuda.synchronize()
                if kind not in matches:
                    matches[kind] = bool(torch.equal(out_fast, out_fallback))
                    outputs[kind] = {"shape": list(out_fast.shape), "fast_vs_fallback_equal": matches[kind]}
                matches[kind] = matches[kind] and bool(torch.equal(out_fast, out_fallback))
                outputs[f"{kind}_cycle{cycle}"] = {
                    "fast_rows0": [round(float(x), 6) for x in out_fast[0, :4].float().cpu()],
                    "fallback_rows0": [round(float(x), 6) for x in out_fallback[0, :4].float().cpu()],
                    "equal": bool(torch.equal(out_fast, out_fallback)),
                }

        # Exception-path check: pending mask flag must be cleared and next call works.
        orig_forward = base.backbone.forward
        def boom(*args, **kwargs):
            raise RuntimeError("injected backbone failure")
        base.backbone.forward = boom
        raised = False
        moved = loss_mod.move_features(feats_by_kind["padding"], dev)
        try:
            base(moved)
        except RuntimeError as exc:
            raised = "injected backbone failure" in str(exc)
        finally:
            base.backbone.forward = orig_forward
        pending_after_exception = te._PENDING_MASK_ALL_ONES
        after = base(loss_mod.move_features(feats_by_kind["padding"], dev))["sentence_embedding"]
        recovered = bool(torch.equal(after, base({k: (v.to(dev) if torch.is_tensor(v) else v)
                                                   for k, v in feats_by_kind["padding"].items()})["sentence_embedding"]))
        torch.cuda.synchronize()

    stats = te.fast_attn_mask_stats()
    pinned = loss_mod.pinned_h2d_stats()
    result = {
        "mode": "masks",
        "switches": {
            "FLAGSCALE_FAST_ATTN_MASK": os.environ.get("FLAGSCALE_FAST_ATTN_MASK"),
            "FLAGSCALE_PINNED_H2D": os.environ.get("FLAGSCALE_PINNED_H2D"),
            "parsed_fastmask": bool(te._FAST_ATTN_MASK),
            "parsed_pinned": bool(loss_mod._PINNED_H2D),
            "strict_stats": bool(te._STRICT_STATS and loss_mod._STRICT_STATS),
        },
        "mask_fixtures": {k: {"padded_tokens": int((v["attention_mask"] == 0).sum().item()),
                              "padded_length": int(v["input_ids"].shape[1])}
                          for k, v in feats_by_kind.items()},
        "outputs": outputs,
        "fast_vs_fallback_equal": matches,
        "exception_path": {"raised": raised, "pending_after_exception": pending_after_exception,
                           "recovered_after_exception_equal": recovered},
        "fast_attn_mask_stats": stats,
        "pinned_h2d_stats": pinned,
        "host_rss_peak_kb": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
        "device_memory_peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 3),
    }
    ok = (
        all(matches.values())
        and stats["all_ones"] >= 2 and stats["padding"] >= 2 and stats["fallback"] >= 2
        and raised and pending_after_exception is None and recovered
        and pinned["enabled"] and pinned["h2d_copies"] > 0 and pinned["event_releases"] > 0
    )
    result["ok"] = bool(ok)
    print(json.dumps(result, indent=1))
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["windows", "masks"], required=True)
    a = ap.parse_args()
    return _windows_mode() if a.mode == "windows" else _masks_mode()


if __name__ == "__main__":
    raise SystemExit(main())
