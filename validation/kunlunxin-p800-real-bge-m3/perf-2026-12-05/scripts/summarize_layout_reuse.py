#!/usr/bin/env python3
"""Rebuild layout reuse summary from an archived records.jsonl offline."""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from probe_layout_reuse import summarize_records


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    records = [json.loads(line) for line in open(a.records) if line.strip()]
    summary, dup, qkv = summarize_records(records)
    json.dump(summary, open(a.out, "w"), indent=1)
    print(f"records={summary['records']} qkv_groups={summary['same_layer_qkv_call_count']} dup_groups={len(dup)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
