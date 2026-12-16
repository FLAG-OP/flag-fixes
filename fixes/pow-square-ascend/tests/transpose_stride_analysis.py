# Transposed-input analysis for pow-square-ascend (issue #26 stop-condition 4
# and review round 1+2 evidence items).
#
# Answers two SEPARATE questions about the same logical values across layouts
# (review round 2: keep "zero new errors" and "output unchanged" distinct):
#   1. regression boundary (#26): does the square fast path introduce NEW wrong
#      values on any layout? (pristine-gems vs patched-gems element-wise)
#   2. pre-existing defect scope (#29): how wrong is each layout after the
#      fix, and which layouts are genuinely non-contiguous on device?
#
# Layouts are built ON DEVICE from a contiguous device base (issue #29
# protocol): transpose and stride-slice stay non-contiguous on device
# (asserted); flip() materializes a contiguous copy, so it is reported as a
# contiguous-reference comparison, NOT as a non-contiguous view test.
# Device-side shape/stride/storage_offset are asserted and recorded for every
# layout.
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

LAYOUTS = ("contiguous", "transpose", "slice", "flip")


def make_device_views():
    rng = torch.Generator().manual_seed(30)
    x = (torch.randn((1, 256, 1024), generator=rng) / 64).bfloat16().float()
    x.flatten()[2331] = -0.0002288818359375
    base = x.reshape(1, 256, 1024).to("npu")  # contiguous on device
    views = {
        "contiguous": base,
        "transpose": base.transpose(1, 2),  # non-contiguous on device
        "slice": base[:, ::2, :],  # non-contiguous on device
        "flip": base.flip(-1),  # flip materializes: contiguous copy
    }
    layouts = {}
    for label, v in views.items():
        rec = {
            "shape": list(v.shape),
            "stride": list(v.stride()),
            "storage_offset": v.storage_offset(),
            "is_contiguous": v.is_contiguous(),
        }
        layouts[label] = {"tensor": v, "layout": rec}
    assert not layouts["transpose"]["layout"]["is_contiguous"], "transpose must stay non-contiguous on device"
    assert not layouts["slice"]["layout"]["is_contiguous"], "slice must stay non-contiguous on device"
    assert layouts["contiguous"]["layout"]["is_contiguous"]
    return layouts


def collect(tag, dump_dir):
    if tag != "native":
        import flag_gems

        flag_gems.only_enable(include=["pow_tensor_scalar"])
    layouts = make_device_views()
    out = {}
    meta = {}
    for label, item in layouts.items():
        y = torch.pow(item["tensor"], 2).cpu().contiguous()
        out[label] = y
        meta[label] = item["layout"]
        print(f"{tag}/{label}: layout={item['layout']}")
    torch.save(out, os.path.join(dump_dir, f"pow2-{tag}.pt"))
    with open(os.path.join(dump_dir, f"layouts-{tag}.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"collected {tag}: " + ", ".join(f"{k}={v.shape}" for k, v in out.items()))
    return 0


def analyze(dump_dir):
    native = torch.load(os.path.join(dump_dir, "pow2-native.pt"), weights_only=False)
    before = torch.load(os.path.join(dump_dir, "pow2-gems-before.pt"), weights_only=False)
    after = torch.load(os.path.join(dump_dir, "pow2-gems-after.pt"), weights_only=False)
    layouts_meta = json.load(open(os.path.join(dump_dir, "layouts-native.json")))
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
            "device_layout": layouts_meta[label],
            "elements": int(n.numel()),
            "before_match_native": int(before_ok.sum()),
            "after_match_native": int(after_ok.sum()),
            "after_still_wrong": int((~after_ok).sum()),
            "new_errors_before_ok_after_wrong": int((before_ok & ~after_ok).sum()),
            "fixed_before_wrong_after_ok": int((~before_ok & after_ok).sum()),
            "both_wrong_value_changed": int((~before_ok & ~after_ok & (ab != bb)).sum()),
            "both_wrong_value_same": int((~before_ok & ~after_ok & (ab == bb)).sum()),
            "max_ulp_before": int((bb - nb).abs().max()),
            "max_ulp_after": int((ab - nb).abs().max()),
            "output_unchanged_before_after": bool(
                (b.view(torch.uint8) == a.view(torch.uint8)).all()
            ),
        }
    result = {
        "layouts": report,
        "notes": {
            "zero_new_errors": all(report[l]["new_errors_before_ok_after_wrong"] == 0 for l in LAYOUTS),
            "output_unchanged": {l: report[l]["output_unchanged_before_after"] for l in LAYOUTS},
            "flip_is_contiguous_copy": layouts_meta["flip"]["is_contiguous"],
            "genuine_noncontiguous_on_device": ["transpose", "slice"],
            "boundary": (
                "zero-new-errors answers the #26 regression boundary; the still-wrong counts of the "
                "genuinely non-contiguous layouts (transpose/slice) belong to the pre-existing defect "
                "tracked in issue #29 and are NOT fixed by pow-square-ascend"
            ),
        },
    }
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
