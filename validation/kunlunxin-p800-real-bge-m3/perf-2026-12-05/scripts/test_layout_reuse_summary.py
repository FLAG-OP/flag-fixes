#!/usr/bin/env python3
"""Offline regression test for archived layout records and summary."""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from probe_layout_reuse import summarize_records


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                      "..", "results", "layout-trace-2026-12-15", "records.jsonl"))
    ap.add_argument("--summary", default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                      "..", "results", "layout-trace-2026-12-15", "reuse-summary.json"))
    a = ap.parse_args()
    records = [json.loads(line) for line in open(a.records) if line.strip()]
    summary, dup, qkv = summarize_records(records)
    assert summary["records"] == 9078, summary["records"]
    assert summary["same_layer_qkv_call_count"] == 120, summary["same_layer_qkv_call_count"]
    assert len(summary["same_layer_qkv_groups"]) == 120
    for g in summary["same_layer_qkv_groups"]:
        assert g["count"] == 3, g
        assert g["target_dtype"] in ("torch.bfloat16", "bfloat16"), g
        # check the group has one query, one key and one value record
        mods = set()
        for r in records:
            if r.get("attention_call") == g["attention_call"] and r["module"].startswith(g["module"] + "."):
                mods.add(r["module"].rsplit(".", 1)[-1])
        assert {"query", "key", "value"} <= mods, (g, mods)
    # no group with same source_seq+version may contain multiple shapes
    by_source = {}
    for g in summary["same_layer_qkv_groups"]:
        by_source.setdefault((g["module"], g["source_seq"], g["version"]), set()).add(tuple(g["shape"]))
    assert all(len(v) == 1 for v in by_source.values()), by_source
    archived = json.load(open(a.summary))
    normalized = json.loads(json.dumps(summary))
    assert archived["records"] == normalized["records"]
    assert archived["same_layer_qkv_call_count"] == normalized["same_layer_qkv_call_count"]
    assert archived["same_layer_qkv_groups"] == normalized["same_layer_qkv_groups"]
    print("layout reuse summary test passed: records=9078 qkv_groups=120 (count=3 each)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
