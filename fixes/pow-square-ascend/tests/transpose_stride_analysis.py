# Transposed-input analysis for pow-square-ascend (issue #26 stop-condition 4
# and review round 1 evidence item: "先确认是否引入新错值").
#
# For the same logical values in three stride layouts (contiguous, transpose
# view, flip view), collects native pow(x, 2), FlagGems pow(x, 2) on the
# pristine tree (generic powf path) and on the patched tree (square fast
# path), then answers:
#   a) how many elements each tree matches native (per layout)
#   b) NEW-error count: elements correct on the pristine tree but wrong on the
#      patched tree (regressions introduced by the fix)
#   c) fixed count: wrong -> correct
#   d) both-wrong-but-changed count (pre-existing wrongness, value changed)
#   e) FlagGems cross-stride consistency: patched-tree transposed/flip output
#      vs patched-tree contiguous output of the same logical values
#
# Phases must run on matching trees:
#   PYTHONPATH=<pristine src> python3 transpose_stride_analysis.py --phase gems-before <dir>
#   PYTHONPATH=<patched src>  python3 transpose_stride_analysis.py --phase gems-after  <dir>
#   python3 transpose_stride_analysis.py --analyze <dir>   # compares + writes JSON

import json
import os
import sys

import torch
import torch_npu  # noqa: F401

LAYOUTS = ("contiguous", "transpose", "flip")


def make_inputs():
    rng = torch.Generator().manual_seed(30)
    x = (torch.randn((1, 256, 1024), generator=rng) / 64).bfloat16().float()
    x.flatten()[2331] = -0.0002288818359375
    base = x.reshape(1, 256, 1024)
    views = {
        "contiguous": base,
        "transpose": base.transpose(1, 2),
        "flip": base.flip(-1),
    }
    return base, views


def collect(tag, dump_dir):
    # native pass: no flag_gems; gems pass: only pow_tensor_scalar registered
    if tag != "native":
        import flag_gems

        flag_gems.only_enable(include=["pow_tensor_scalar"])
    base, views = make_inputs()
    out = {}
    for label, v in views.items():
        dv = v.to("npu")
        y = torch.pow(dv, 2).cpu().contiguous()
        out[label] = y
    torch.save(out, os.path.join(dump_dir, f"pow2-{tag}.pt"))
    print(f"collected {tag}: " + ", ".join(f"{k}={v.shape}" for k, v in out.items()))
    return 0


def analyze(dump_dir):
    native = torch.load(os.path.join(dump_dir, "pow2-native.pt"), weights_only=False)
    before = torch.load(os.path.join(dump_dir, "pow2-gems-before.pt"), weights_only=False)
    after = torch.load(os.path.join(dump_dir, "pow2-gems-after.pt"), weights_only=False)
    report = {}
    for label in LAYOUTS:
        n = native[label].reshape(-1)
        b = before[label].reshape(-1)
        a = after[label].reshape(-1)
        nb = n.view(torch.int32).to(torch.int64)
        bb = b.view(torch.int32).to(torch.int64)
        ab = a.view(torch.int32).to(torch.int64)
        before_ok = bb == nb
        after_ok = ab == nb
        report[label] = {
            "elements": int(n.numel()),
            "before_match_native": int(before_ok.sum()),
            "after_match_native": int(after_ok.sum()),
            "new_errors_before_ok_after_wrong": int((before_ok & ~after_ok).sum()),
            "fixed_before_wrong_after_ok": int((~before_ok & after_ok).sum()),
            "both_wrong_value_changed": int((~before_ok & ~after_ok & (ab != bb)).sum()),
            "both_wrong_value_same": int((~before_ok & ~after_ok & (ab == bb)).sum()),
            "max_ulp_before": int((bb - nb).abs().max()),
            "max_ulp_after": int((ab - nb).abs().max()),
        }
    # cross-stride consistency on the patched tree
    consistency = {}
    for label in ("transpose", "flip"):
        # flip is a permutation: compare via the same permutation applied to the
        # contiguous output; transpose is a pure view swap.
        if label == "transpose":
            ref = after["contiguous"].transpose(1, 2).cpu().contiguous()
            same = bool(torch.equal(after[label], ref))
            diff = int((after[label].view(torch.uint8) != ref.view(torch.uint8)).sum())
        else:
            base, _ = make_inputs()
            perm = base.flip(-1).to("npu")
            # element mapping: flip output[i] = contiguous_output[flip_index]
            ref = after["contiguous"].flip(-1).cpu().contiguous()
            same = bool(torch.equal(after[label], ref))
            diff = int((after[label].view(torch.uint8) != ref.view(torch.uint8)).sum())
        consistency[label] = {"matches_contiguous_permuted": same, "diff_bytes": diff}
    result = {"layouts": report, "cross_stride_consistency_patched": consistency}
    print(json.dumps(result, indent=2))
    with open(os.path.join(dump_dir, "transpose-stride-analysis.json"), "w") as f:
        json.dump(result, f, indent=2)
    return 0


def main():
    if len(sys.argv) >= 4 and sys.argv[1] == "--phase":
        return collect(sys.argv[2], sys.argv[3])
    if len(sys.argv) >= 3 and sys.argv[1] == "--analyze":
        return analyze(sys.argv[2])
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main())
