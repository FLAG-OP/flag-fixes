#!/usr/bin/env python3
"""Regression test: all()/any() must honor logical layout, not raw storage.

Run with the FlagGems source root on PYTHONPATH (the fix.yaml command sets
PYTHONPATH={target}). Cases compare the flag_gems result for strided views
against the CPU reference of the same logical tensor.

Exit codes: 0 = pass, 1 = mismatch, 2 = skip (missing flag_gems or no device).
A skip is printed explicitly and must never be counted as a device pass;
callers treat a nonzero-but-2 exit as "not executed".
"""

import sys

import torch

try:
    import flag_gems
except ImportError:
    print("MISSING DEPENDENCY: flag_gems not importable (set PYTHONPATH to the FlagGems source root)")
    sys.exit(2)


def main():
    if not torch.cuda.is_available():
        print("MISSING DEVICE: no CUDA-compatible device visible; strided Triton paths need one")
        return 2

    flag_gems.enable()
    torch.set_default_device("cuda:0")

    cases = []

    def case(name, build):
        t = build()
        got_all = bool(t.all())
        got_any = bool(t.any())
        ref = t.cpu()
        want_all = bool(ref.all())
        want_any = bool(ref.any())
        ok = got_all == want_all and got_any == want_any
        cases.append(
            (name, ok, f"all={got_all} (want {want_all}), any={got_any} (want {want_any})")
        )

    # problem19 minimal repro: last-column slice, one True per row.
    m = torch.zeros(2, 60)
    m[:, -1] = 1
    case("col-slice all (problem19)", lambda: m[:, -1])

    # 1-D view with element stride 2, single True at the far end.
    t = torch.zeros(60, 2)
    t[59, 0] = 1
    case("stride-2 column", lambda: t[:, 0])

    # All-ones strided column must not pick up neighbouring zeros.
    w = torch.ones(60, 2)[:, 1]
    case("stride-2 all-ones column", lambda: w)

    # Expanded (stride-0) view.
    s = torch.ones(2, 60)
    case("expand stride-0", lambda: s.expand(4, 2, 60))

    # Transposed 2-D view with mixed values.
    q = torch.arange(120, device="cuda:0").reshape(60, 2) % 3
    case("transposed 2-D", lambda: q.t())

    # Non-fp32 strided input.
    h = torch.zeros(30, 2, dtype=torch.float16)
    h[29, 0] = 1.0
    case("float16 stride-2 column", lambda: h[:, 0])
    b = torch.zeros(30, 2, dtype=torch.int32)
    b[29, 0] = 1
    case("int32 stride-2 column", lambda: b[:, 0])

    # dim paths must keep working on strided inputs (dim_compress already
    # materializes; guard against regressions in both directions).
    case("dim=0 on column slice", lambda: m[:, -1].all(dim=0).reshape(()))
    row_all = m.all(dim=1)
    want_row_all = m.cpu().all(dim=1)
    cases.append(
        (
            "dim=1 on contiguous rows",
            torch.equal(row_all, want_row_all),
            f"all(dim=1)={row_all.tolist()} (want {want_row_all.tolist()})",
        )
    )

    # Contiguous inputs keep working.
    case("contiguous 2-D", lambda: torch.zeros(3, 5))
    c = torch.ones(3, 5)
    c[2, 2] = 0
    case("contiguous with zero", lambda: c)

    # Empty tensor keeps the early return.
    case("empty", lambda: torch.zeros(0, 4))

    failures = [c for c in cases if not c[1]]
    for name, ok, detail in cases:
        print(f"{'PASS' if ok else 'FAIL'} {name}: {detail}")
    if failures:
        print(f"{len(failures)} mismatch(es)")
        return 1
    print("ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
