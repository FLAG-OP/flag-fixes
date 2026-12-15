"""Build the fixed full-size training inputs from the archived kunlunxin
single-card input trace (issue #4 round-5 acceptance).

The trace (60 micro-batches = 15 optimizer steps x 4 accumulation, batch 10,
triplet-15: anchor / positive / negative_1..3) provides per-branch ROWS and
PADDED_LENGTH plus the branch VALID token counts. Per-row length splits are
not in the trace, so they are generated deterministically (seeded) to sum to
the branch token count — SYNTHETIC inputs, same fixed tensors reused by every
config (native / FlagGems / candidates), fingerprinted per branch.

Also derives the negative-length regroup variant (重排并按组裁剪, mirroring
fixes/negative-length-regroup): the 30 negative rows of a micro-batch are
sorted by valid length, split into groups of 10, each group padded to its own
max — query/slot mapping and labels preserved.

Run: python3 make_inputs.py --trace assets/input_trace_rank0.jsonl --out assets/inputs.pt
"""
import argparse
import hashlib
import json
from pathlib import Path

import torch
import torch.nn.functional as F

VOCAB = 250002
PAD_ID = 1
IDS_MIN = 4  # skip special tokens 0..3
NEG_GROUPS = 3  # 30 negative rows -> 3 groups of 10 (mirror branch structure)


def sha16(t):
    return hashlib.sha256(t.contiguous().numpy().tobytes()).hexdigest()[:16]


def gen_branch(rng, rows, padded_len, tokens):
    """right-padded ids+mask with per-row valid lengths summing to tokens.

    Round-6 review: the old even-split+jitter generator capped the longest row
    near tokens/rows, which does NOT match the real batches (e.g. micro 0
    negative_3: width 454, 1495 valid tokens -> real rows run up to 454 with a
    heavy tail). New generator: seeded right-skewed draws, longest row scaled
    to the archived padded width, remainder scaled to the archived token sum
    (clamped to [1, padded_len], deficit redistributed)."""
    raw = [float(torch.rand(1, generator=rng)) ** 2 for _ in range(rows)]  # right-skewed
    raw_sum = sum(raw) or 1.0
    lens = [max(1, round(r / raw_sum * tokens)) for r in raw]
    # scale the longest row to the archived width
    imax = max(range(rows), key=lambda i: lens[i])
    lens[imax] = padded_len
    # fit the sum: scale the non-max rows, clamped
    rest = tokens - lens[imax]
    rs = sum(lens[i] for i in range(rows) if i != imax) or 1.0
    for i in range(rows):
        if i != imax:
            lens[i] = min(padded_len, max(1, round(lens[i] / rs * rest)))
    # redistribute any deficit/surplus deterministically
    diff = tokens - sum(lens)
    i = 0
    guard = 0
    while diff != 0 and guard < 10000:
        j = i % rows
        if j == imax:
            i += 1; guard += 1; continue
        if diff > 0 and lens[j] < padded_len:
            lens[j] += 1; diff -= 1
        elif diff < 0 and lens[j] > 1:
            lens[j] -= 1; diff += 1
        i += 1; guard += 1
    mask = torch.zeros(rows, padded_len, dtype=torch.int64)
    ids = torch.full((rows, padded_len), PAD_ID, dtype=torch.int64)
    for i, L in enumerate(lens):
        mask[i, :L] = 1
        ids[i, :L] = torch.randint(IDS_MIN, VOCAB, (L,), generator=rng)
    return ids, mask, lens


def regroup_trim(neg_ids, neg_mask):
    """30 negative rows (branches padded to a common width first, mask-0 fill
    for the shorter branches) sorted by valid length -> groups of 10, each
    group trimmed to its own max VALID length (rows keep mask=1 region intact,
    so pooled embeddings and the production-order score mapping are unchanged).
    Returns list of (ids, mask, idx) where idx maps group rows back to the
    original 0..29 slot (labels/loss mapping preserved)."""
    lens = neg_mask.sum(dim=1)
    order = torch.argsort(lens, descending=True).tolist()
    out = []
    for gi in range(NEG_GROUPS):
        idx = sorted(order[gi * 10:(gi + 1) * 10])  # keep original relative order inside group
        gmax = max(int(lens[i]) for i in idx)
        gids = torch.stack([neg_ids[i, :gmax] for i in idx])
        gmask = torch.stack([neg_mask[i, :gmax] for i in idx])
        out.append((gids, gmask, idx))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace", default="assets/input_trace_rank0.jsonl")
    ap.add_argument("--out", default="assets/inputs.pt")
    ap.add_argument("--seed", type=int, default=42)  # FlagScale bge_m3.yaml seed
    args = ap.parse_args()

    trace = [json.loads(l) for l in open(args.trace)]
    steps = sorted({r["optimizer_step"] for r in trace})
    print(f"trace: {len(trace)} micro-batches, optimizer steps {min(steps)}..{max(steps)}")

    rng = torch.Generator().manual_seed(args.seed)
    micro_batches = {}
    fp = []
    for rec in trace:
        mb = rec["micro_in_step"] + (rec["optimizer_step"] - 1) * 4
        branches = {}
        for name, f in rec["fields"].items():
            ids, mask, lens = gen_branch(rng, f["rows"], f["padded_length"], f["tokens"])
            assert int(mask.sum()) == f["tokens"], (name, int(mask.sum()), f["tokens"])
            assert mask.shape[1] == f["padded_length"]
            branches[name] = {"ids": ids, "mask": mask, "valid_lens": lens, "rows": f["rows"],
                              "padded_len": f["padded_length"], "tokens": f["tokens"],
                              "ids_sha16": sha16(ids), "mask_sha16": sha16(mask)}
        # negative regroup variant (per micro-batch, over the 3 negative branches)
        # common width for the 30 negative rows (mask-0 fill for shorter branches)
        neg_L = max(branches[k]["padded_len"] for k in ("negative_1", "negative_2", "negative_3"))
        neg_ids = torch.cat([branches[k]["ids"] for k in ("negative_1", "negative_2", "negative_3")], dim=1 if False else 0) if False else torch.cat([
            F.pad(branches[k]["ids"], (0, neg_L - branches[k]["padded_len"]), value=PAD_ID) for k in ("negative_1", "negative_2", "negative_3")])
        neg_mask = torch.cat([
            F.pad(branches[k]["mask"], (0, neg_L - branches[k]["padded_len"]), value=0) for k in ("negative_1", "negative_2", "negative_3")])
        groups = regroup_trim(neg_ids, neg_mask)
        pad_base = sum(b["rows"] * b["padded_len"] for k, b in branches.items() if k.startswith("negative"))
        pad_trim = sum(m.shape[0] * m.shape[1] for _, m, _ in groups)
        valid_neg = sum(b["tokens"] for k, b in branches.items() if k.startswith("negative"))
        micro_batches[mb] = {"branches": branches, "neg_groups": groups,
                             "neg_pad_base": pad_base, "neg_pad_trim": pad_trim,
                             "neg_valid": valid_neg}
        fp.append({"micro": mb, "optimizer_step": rec["optimizer_step"],
                   "tokens": rec["tokens"],
                   **{k: {"ids": v["ids_sha16"], "mask": v["mask_sha16"], "tokens": v["tokens"],
                          "padded_len": v["padded_len"]} for k, v in branches.items()}})

    torch.save({"seed": args.seed, "micro_batches": micro_batches,
                "trace_source": "validation/kunlunxin-p800-real-bge-m3 perf-2026-12-05 rank0_input.jsonl (c0f19ab8)",
                "note": "per-branch rows/padded_length/valid-tokens from the archived trace; per-row length split and token IDS are SYNTHETIC and fixed (seed %d); every config reuses the same tensors" % args.seed},
               args.out)
    Path(args.out).with_suffix(".fingerprints.json").write_text(json.dumps(fp, indent=1))
    # padding ratio for the regroup decision
    tot_base = sum(m["neg_pad_base"] for m in micro_batches.values())
    tot_trim = sum(m["neg_pad_trim"] for m in micro_batches.values())
    tot_valid = sum(m["neg_valid"] for m in micro_batches.values())
    # per-group trimmed widths (round-6: record the group max distribution)
    gwidths = []
    for mb in sorted(micro_batches):
        for gi, gm, _ in micro_batches[mb]["neg_groups"]:
            gwidths.append(gm.shape[1])
    print(json.dumps({"micro_batches": len(micro_batches),
                      "neg_padding_ratio_base": round(1 - tot_valid / tot_base, 4),
                      "neg_padding_ratio_trim": round(1 - tot_valid / tot_trim, 4),
                      "neg_padded_tokens_base": tot_base, "neg_padded_tokens_trim": tot_trim,
                      "group_width_max": max(gwidths), "group_width_p50": sorted(gwidths)[len(gwidths)//2],
                      "note": "longest row of each branch now matches the archived width (round-6)"}, indent=1))


if __name__ == "__main__":
    main()
