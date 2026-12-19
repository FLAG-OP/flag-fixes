#!/usr/bin/env python3
"""Regression test: explicit cast classification and broadcast separation."""
import argparse
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from summarize_linear_groups import CAST_RE, BROADCAST_RE, TRANSPOSE_RE


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                    "..", "results", "layout-trace-2026-12-15", "linear_groups.json"))
    a = ap.parse_args()
    d = json.load(open(a.input))
    total_cast = total_bcast = 0.0
    for name, g in d["groups"].items():
        rows = g["rows"]
        cast = [r for r in rows if CAST_RE.search(r["name"])]
        bcast = [r for r in rows if BROADCAST_RE.search(r["name"])]
        total_cast += sum(r["device_us"] for r in cast)
        total_bcast += sum(r["device_us"] for r in bcast)
        for r in cast:
            assert "broadcast" not in r["name"].lower(), (name, r["name"])
        for r in bcast:
            assert "broadcast" in r["name"].lower(), (name, r["name"])
    assert abs(total_cast - 161.1) < 0.2, total_cast
    assert abs(total_bcast - 59.4) < 0.2, total_bcast
    q = d["groups"]["qkv:query"]
    assert abs(q["cast_us"] - 20.8) < 0.2 and abs(q["broadcast_us"] - 8.3) < 0.2
    f = d["groups"]["ffn:intermediate.dense"]
    assert abs(f["cast_us"] - 20.6) < 0.2 and abs(f["broadcast_us"] - 34.0) < 0.2
    print("linear groups classification test passed: cast_us=161.1 broadcast_us=59.4")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
