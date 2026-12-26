#!/usr/bin/env python3
"""Trace layout/cast/copy ops with module, phase, storage identity and version.

Unlike probe_layout_ops.py, this records the input/output storage id, offset,
version, shape, stride, dtype and target dtype, so repeated conversions of the
same unmodified tensor can be grouped.  Full records go to JSONL; the summary
keeps the top groups.
"""
import argparse
import json
import weakref
from collections import Counter, defaultdict

import torch
from torch.utils._python_dispatch import TorchDispatchMode


OPS = ("transpose", "to_copy", "copy_", "contiguous", "clone", "view")


def desc(t):
    return {
        "shape": list(t.shape),
        "stride": list(t.stride()),
        "dtype": str(t.dtype),
        "device": str(t.device),
        "storage": int(t.untyped_storage().data_ptr()),
        "id": id(t),
        "offset": int(t.storage_offset()),
        "version": int(t._version),
    }


class LayoutReuseTrace(TorchDispatchMode):
    def __init__(self, model):
        super().__init__()
        self.model = model
        self.stack = []
        self.phase = "forward"
        self.records = []
        self.handles = []
        self.refs = {}
        self.next_seq = 0
        self.attention_call = 0
        self.current_attention_call = None
        for name, module in model.named_modules():
            if not name:
                continue
            self.handles.append(module.register_forward_pre_hook(self._pre(name)))
            self.handles.append(module.register_forward_hook(self._post(name)))

    def source_seq(self, t):
        key = id(t)
        entry = self.refs.get(key)
        if entry is not None and entry[0]() is t:
            return entry[1]
        self.next_seq += 1
        self.refs[key] = (weakref.ref(t), self.next_seq)
        return self.next_seq

    def _pre(self, name):
        def hook(_m, _inp):
            self.stack.append(name)
            if name.endswith("attention.self"):
                self.attention_call += 1
                self.current_attention_call = self.attention_call
        return hook

    def _post(self, name):
        def hook(_m, _inp, _out):
            if self.stack and self.stack[-1] == name:
                self.stack.pop()
            elif name in self.stack:
                self.stack.remove(name)
            if name.endswith("attention.self"):
                self.current_attention_call = None
        return hook

    def close(self):
        for h in self.handles:
            h.remove()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        name = str(func)
        if any(k in name for k in OPS):
            kwargs = kwargs or {}
            ins, outs = [], []
            def visit(v, bucket):
                if isinstance(v, torch.Tensor):
                    bucket.append(v)
                elif isinstance(v, (list, tuple)):
                    for x in v:
                        visit(x, bucket)
            for v in args:
                visit(v, ins)
            for v in kwargs.values():
                visit(v, ins)
            out = func(*args, **kwargs)
            visit(out, outs)
            rec = {
                "op": name, "phase": self.phase,
                "module": self.stack[-1] if self.stack else "",
                "input": [dict(desc(t), source_seq=self.source_seq(t)) for t in ins[:3]],
                "output": [dict(desc(t), source_seq=self.source_seq(t)) for t in outs[:3]],
                "attention_call": self.current_attention_call,
                "target_dtype": str(kwargs.get("dtype")) if "dtype" in kwargs else None,
                "target_device": str(kwargs.get("device")) if "device" in kwargs else None,
            }
            self.records.append(rec)
            return out
        return func(*args, **kwargs)


def summarize_records(records):
    def parent_attention(module):
        for suffix in (".query", ".key", ".value"):
            if module.endswith(suffix):
                return module[: -len(suffix)]
        return module

    def key_for_copy(r):
        i = r["input"][0] if r["input"] else {}
        return (r.get("attention_call"), parent_attention(r["module"]), r["op"],
                i.get("source_seq"), i.get("version"), tuple(i.get("shape") or []),
                tuple(i.get("stride") or []), i.get("dtype"), r.get("target_dtype"),
                r.get("target_device"))
    groups = defaultdict(list)
    for r in records:
        if "to_copy" in r["op"] or "copy_" in r["op"] or "clone" in r["op"]:
            groups[key_for_copy(r)].append(r)
    dup = []
    for k, v in groups.items():
        if len(v) > 1 and k[2].startswith("aten._to_copy"):
            dup.append({"count": len(v), "key": k})
    dup.sort(key=lambda x: -x["count"])
    qkv = []
    for k, v in groups.items():
        if k[0] is None or not k[1] or k[1].endswith(("query", "key", "value")):
            continue
        modules = {r["module"].rsplit(".", 1)[-1] for r in v}
        if {"query", "key", "value"} <= modules:
            qkv.append({"attention_call": k[0], "module": k[1], "source_seq": k[3],
                        "version": k[4], "shape": k[5], "target_dtype": k[8],
                        "count": len(v)})
    qkv_calls = len({(x["attention_call"], x["module"]) for x in qkv})
    qkv.sort(key=lambda x: (x["attention_call"] or 0))
    top = Counter()
    for r in records:
        top[(r["phase"], r["op"], r["module"], r.get("target_dtype"))] += 1
    summary = {
        "records": len(records),
        "top": [{"count": c, "phase": p, "op": o, "module": m, "target_dtype": d}
                for (p, o, m, d), c in top.most_common(40)],
        "duplicate_to_copy_groups": dup[:40],
        "same_layer_qkv_groups": qkv[:120],
        "same_layer_qkv_call_count": qkv_calls,
        "note": "source_seq is assigned per live Python object (weakref) within this process; version distinguishes in-place modification; attention_call increments per XLMRobertaSdpaSelfAttention.forward",
    }
    return summary, dup, qkv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--initial", default="/workspace/evidence/results-clean/step0-same-tree-2026-12-10/initial.pt")
    ap.add_argument("--tree", default="/workspace/FlagScale")
    ap.add_argument("--out", default="/workspace/evidence/results-clean/layout-reuse-2026-12-15")
    ap.add_argument("--config", default=None)
    a = ap.parse_args()
    import os
    import sys
    tree = os.path.abspath(a.tree)
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    if tree not in sys.path:
        sys.path.insert(0, tree)
    import flagscale
    fs_file = os.path.abspath(flagscale.__file__)
    if not fs_file.startswith(tree + os.sep):
        raise SystemExit(f"flagscale imported from {fs_file}, expected under {tree}")
    from bge_numerics_common import build, setup, forward_with_capture
    from flagscale.train.train_retrieval import autocast_context

    os.makedirs(a.out, exist_ok=True)
    dev, _p, _g = setup(tree, "cuda", None, 42)
    init = torch.load(a.initial, map_location="cpu", weights_only=False)
    conf = os.path.abspath(a.config or os.path.join(tree, "examples/retrieval/conf/train/bge_m3.yaml"))
    B = build(conf, dev)
    cfg, model, named = B["cfg"], B["model"], B["named"]
    for n, p in named:
        p.data.copy_(init["state_dict"][n].to(device=dev, dtype=p.dtype))
    torch.set_rng_state(init["rng_cpu"]); torch.cuda.set_rng_state_all(init["rng_cuda"])
    model.train()
    base = model
    trace = LayoutReuseTrace(base)
    batch = init["batches"][0]
    with trace:
        trace.phase = "forward"
        with autocast_context(dev, str(cfg.model.get("torch_dtype", "bf16"))):
            out = forward_with_capture(model, batch, dev, float(cfg.temperature))
        trace.phase = "backward"
        out["loss"].backward()
    trace.close()

    records = trace.records
    with open(os.path.join(a.out, "records.jsonl"), "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")

    summary, dup, qkv = summarize_records(records)
    json.dump(summary, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    print("records", len(records), "duplicate _to_copy groups", len(dup))
    for g in dup[:20]:
        print("dup", g["count"], g["key"][1], g["key"][8], "->", g["key"][9],
              "shape", g["key"][6], "storage", g["key"][4], "version", g["key"][5])
    print("saved", a.out)


if __name__ == "__main__":
    main()
