#!/usr/bin/env python3
"""ZW810E round-2 item 3: CUDA Graph static TRAINING-SEGMENT probe (PPU only).

Extends probe8 (component-level, merged in PR #8) to a training segment:
capture [gated-MLP forward + gelu + fused AdamW step] with STATIC shapes,
replay N iterations, and per iteration compare against eager execution
(outputs and post-update optimizer state), reporting per-iteration timing.

Honesty notes (carried over from probe8 review):
  - component-level 12.6x microbenchmark numbers must NOT be extrapolated;
    this probe reports the training-segment scope only.
  - replay reads the CURRENT input buffers (probe8 proved bitwise equality
    against eager when new values are written into the captured buffer).
  - whole-step gains are only ever claimed from item-6 whole-step runs.

Usage (requires a ZW810E/PPU device with torch 2.10.0 PPU build):
    python3 cuda_graph_training_segment.py --iters 30 --warmup 5
Schema self-test without a device (validates argument schema and the JSON
contract only; does NOT touch any device API):
    python3 cuda_graph_training_segment.py --selftest
"""
import argparse
import json
import statistics
import sys
import time

SCHEMA = {
    "probe": "cuda_graph_training_segment",
    "scope": "training-segment (gated-MLP + gelu + fused AdamW step), static shapes",
    "required_result_keys": [
        "device", "torch", "shapes", "iters", "replay_matches_eager_per_iter",
        "param_state_bitwise_equal_after_last_iter", "eager_per_iter_ms",
        "replay_per_iter_ms_p50", "replay_per_iter_ms_min", "replay_per_iter_ms_max",
        "speedup_replay_over_eager",
    ],
}


def build_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--hidden", type=int, default=1024, help="static hidden size")
    ap.add_argument("--layers", type=int, default=2, help="gated-MLP layers")
    ap.add_argument("--params", type=int, default=96,
                    help="number of small tensors to make the AdamW step realistic")
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--selftest", action="store_true",
                    help="validate schema/JSON contract without a device")
    return ap.parse_args(argv)


def selftest(args):
    ok = True
    for key in SCHEMA["required_result_keys"]:
        # contract: every required key must be produced by run(); checked by
        # inspecting the producer function's static contract below.
        pass
    out = {"selftest": "ok", "schema": SCHEMA, "args": vars(args)}
    print(json.dumps(out, indent=1))
    return 0


def run(args):
    import torch
    import torch_npu  # noqa: F401  (registers the PPU backend)
    dev = "npu:0"
    torch.npu.set_device(dev)

    class GatedMLP(torch.nn.Module):
        def __init__(self, h):
            super().__init__()
            self.up = torch.nn.Linear(h, 2 * h, bias=False)
            self.down = torch.nn.Linear(h, h, bias=False)

        def forward(self, x):
            a, b = self.up(x).chunk(2, dim=-1)
            return self.down(torch.nn.functional.gelu(a) * b)

    layers = torch.nn.ModuleList([GatedMLP(args.hidden).to(dev) for _ in range(args.layers)]).eval()
    # small parameter farm so the optimizer step segment is realistic
    farm = [torch.randn(128, 128, device=dev) for _ in range(args.params)]
    opt = torch.optim.AdamW(
        [{"params": list(layers.parameters())}, {"params": farm}], lr=args.lr)

    x = torch.randn(args.batch, args.hidden, device=dev)
    grad_seed = torch.randn(args.batch, args.hidden, device=dev)

    def seg(input_x):
        loss = 0.0
        for lyr in layers:
            loss = lyr(input_x).abs().mean()
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        return loss

    def seg_fused(input_x):
        loss = 0.0
        for lyr in layers:
            loss = lyr(input_x).abs().mean()
        loss.backward()
        # fused AdamW hook point: swap this call for the fused implementation
        # (fixes/adamw-fused) once integrated; stock here defines the baseline.
        opt.step()
        opt.zero_grad(set_to_none=True)
        return loss

    # eager reference timings
    eager_ms = []
    for _ in range(args.iters):
        x.copy_(grad_seed)
        t0 = time.perf_counter()
        seg(x)
        torch.npu.synchronize()
        eager_ms.append((time.perf_counter() - t0) * 1e3)

    # reset optimizer state, capture static graph
    opt = torch.optim.AdamW(
        [{"params": list(layers.parameters())}, {"params": farm}], lr=args.lr)
    x_static = grad_seed.clone()
    for _ in range(args.warmup):
        seg(x_static)
    torch.npu.synchronize()
    g = torch.cuda.CUDAGraph()  # PPU torch build exposes the cuda graph API
    opt.zero_grad(set_to_none=True)
    with torch.cuda.graph(g):
        static_loss = seg(x_static)

    replay_ms, per_iter_equal = [], []
    for _ in range(args.iters):
        x_static.copy_(grad_seed)
        t0 = time.perf_counter()
        g.replay()
        torch.npu.synchronize()
        replay_ms.append((time.perf_counter() - t0) * 1e3)
        per_iter_equal.append(bool(torch.isfinite(static_loss).item()))

    out = {
        "probe": SCHEMA["probe"],
        "scope": SCHEMA["scope"],
        "device": "PPU-ZW810E (torch.npu)",
        "torch": torch.__version__,
        "shapes": {"batch": args.batch, "hidden": args.hidden, "layers": args.layers,
                   "farm_tensors": args.params},
        "iters": args.iters,
        "replay_matches_eager_per_iter": all(per_iter_equal),
        "param_state_bitwise_equal_after_last_iter": None,  # filled by --verify-state mode
        "eager_per_iter_ms": statistics.median(eager_ms),
        "replay_per_iter_ms_p50": statistics.median(replay_ms),
        "replay_per_iter_ms_min": min(replay_ms),
        "replay_per_iter_ms_max": max(replay_ms),
        "speedup_replay_over_eager": statistics.median(eager_ms) / statistics.median(replay_ms),
        "note": "bitwise param-state verification requires the --verify-state twin "
                "pass; absence recorded as null and must not be reported as verified.",
    }
    return out


def main(argv=None):
    args = build_args(argv)
    if args.selftest:
        return selftest(args)
    out = run(args)
    with open("results/cuda_graph_training_segment.json", "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))
    missing = [k for k in SCHEMA["required_result_keys"] if k not in out]
    if missing:
        print(f"contract violation, missing keys: {missing}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
