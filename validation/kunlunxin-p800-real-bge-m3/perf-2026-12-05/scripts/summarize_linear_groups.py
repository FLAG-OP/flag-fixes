#!/usr/bin/env python3
"""Offline recompute of cast/broadcast totals from linear_groups.json rows."""
import argparse
import json
import re

CAST_RE = re.compile(r"cast_te|cluster_cast", re.I)
BROADCAST_RE = re.compile(r"broadcast", re.I)
TRANSPOSE_RE = re.compile(r"transpose", re.I)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    d = json.load(open(a.input))
    tot_cast = tot_bcast = 0.0
    for name, g in d["groups"].items():
        rows = g.get("rows", [])
        cast = [r for r in rows if CAST_RE.search(r["name"])]
        bcast = [r for r in rows if BROADCAST_RE.search(r["name"])]
        trans = [r for r in rows if TRANSPOSE_RE.search(r["name"])]
        g["cast_calls"] = sum(r["calls"] for r in cast)
        g["cast_us"] = round(sum(r["device_us"] for r in cast), 1)
        g["broadcast_calls"] = sum(r["calls"] for r in bcast)
        g["broadcast_us"] = round(sum(r["device_us"] for r in bcast), 1)
        g["transpose_calls"] = sum(r["calls"] for r in trans)
        g["transpose_us"] = round(sum(r["device_us"] for r in trans), 1)
        tot_cast += g["cast_us"]
        tot_bcast += g["broadcast_us"]
    d["totals"] = {"cast_us": round(tot_cast, 1), "broadcast_us": round(tot_bcast, 1)}
    json.dump(d, open(a.out, "w"), indent=1)
    print("cast_us", round(tot_cast, 1), "broadcast_us", round(tot_bcast, 1))
    for name, g in d["groups"].items():
        print(name, "cast", g["cast_calls"], g["cast_us"], "broadcast", g["broadcast_calls"], g["broadcast_us"])


if __name__ == "__main__":
    main()
