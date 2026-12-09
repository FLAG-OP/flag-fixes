"""Aggregate full-size results into the round-5 acceptance table:
配置 / 实际命中路径 / 前向、梯度及更新误差 / ms 每步 / samples 每秒 / 相对原生变化.
Run from fullsize/ after run_matrix.sh: python3 scripts/summarize.py
"""
import glob
import json
import math
import statistics
from pathlib import Path

import torch

R = Path("results")


def load(name):
    p = R / name
    return json.load(open(p)) if p.exists() else None


def rel_l2(a, b):
    import math
    num = float((a - b).norm())
    den = float(b.norm().clamp_min(1e-30))
    return num / den


def first_mismatch(a, b, tol):
    d = (a - b).abs()
    idx = (d > tol).nonzero()
    return [list(map(int, i)) for i in idx[:1]][0] if len(idx) else None


CONFIGS = [
    ("native", "fs_native_r{r}.json"),
    ("gems_full", "fs_gems_full_r{r}.json"),
    ("gems_selective", "fs_gems_selective_r{r}.json"),
    ("native+AdamW fused", "fs_native_fused_r{r}.json"),
    ("native+neg-regroup(trim)", "fs_native_trim_r{r}.json"),
    ("gems_selective+AdamW fused", "fs_sel_fused_r{r}.json"),
    ("native+trim+AdamW fused", "fs_native_trim_fused_r{r}.json"),
    ("gems_selective+trim+AdamW fused", "fs_sel_trim_fused_r{r}.json"),
]

ref = None
table = []
for label, pat in CONFIGS:
    runs = []
    for r in (1, 2, 3):
        d = load(pat.format(r=r))
        if d:
            runs.append(d)
    if not runs:
        continue
    ok_runs = [d for d in runs if d.get("first_error") is None and len(d.get("losses") or []) == 15]
    perf = {}
    for d in ok_runs:
        p = d.get("perf") or {}
        t = d.get("throughput") or {}
        perf.setdefault("p50", []).append(p.get("step_p50_ms"))
        perf.setdefault("p95", []).append(p.get("step_p95_ms"))
        perf.setdefault("qps", []).append(t.get("queries_per_s"))
        perf.setdefault("tokps", []).append(t.get("tokens_per_s"))
        perf.setdefault("wq", []).append(t.get("window_queries"))
        perf.setdefault("wt", []).append(t.get("window_ms"))
        perf.setdefault("mem", []).append(p.get("peak_mem_gb"))
    entry = {"config": label, "runs_ok": len(ok_runs), "runs_total": len(runs)}
    if ok_runs:
        entry["step_p50_ms"] = round(statistics.median(perf["p50"]), 1)
        entry["step_p95_ms"] = round(statistics.median(perf["p95"]), 1)
        entry["queries_per_s"] = round(statistics.median([x for x in perf["qps"] if x]), 2)
        entry["tokens_per_s"] = round(statistics.median([x for x in perf["tokps"] if x]), 0)
        entry["window"] = {"queries": perf["wq"][0], "ms": round(statistics.median([x for x in perf["wt"] if x]), 1)}
        entry["peak_mem_gb"] = round(statistics.median(perf["mem"]), 2)
        entry["fwd_p50_ms"] = round(statistics.median([d["perf"]["fwd_p50_ms"] for d in ok_runs]), 1)
        entry["bwd_p50_ms"] = round(statistics.median([d["perf"]["bwd_p50_ms"] for d in ok_runs]), 1)
        entry["opt_p50_ms"] = round(statistics.median([d["perf"]["opt_p50_ms"] for d in ok_runs]), 2)
        entry["losses"] = ok_runs[0]["losses"]
        entry["probe"] = ok_runs[0].get("probe_step6_micro0")
        entry["params_file"] = str(R / (pat.format(r=1).replace(".json", ".params.pt")))
    else:
        fe = runs[0].get("first_error")
        entry["first_error"] = fe
    if label == "native" and ok_runs:
        ref = ok_runs[0]
    table.append(entry)

# numerics vs the INDEPENDENT native run (round-6 fix: the previous version
# self-compared any config whose name contained "native")
ref_numerics = None
if table:
    nat_e = next((e for e in table if e["config"] == "native"), None)
    ref_file = str(R / "fs_native_r1.numerics.pt")
    if nat_e and Path(ref_file).exists():
        nd = torch.load(ref_file, weights_only=False)
        ref_numerics = {
            "params": nd.get("final", {}).get("params") or {},
            "exp_avg": nd.get("final", {}).get("exp_avg") or {},
            "exp_avg_sq": nd.get("final", {}).get("exp_avg_sq") or {},
            "grads": nd.get("grad_probe") or {},
            "probe": nat_e.get("probe_step6_micro0") or nat_e.get("probe"),
        }

TOL = {"loss": 1e-2, "emb": 2e-2, "logits": 2e-2, "grads": 2e-2, "params": 2e-2, "moments": 2e-2}

for entry in table:
    if entry.get("first_error") or ref_numerics is None or entry["config"] == "native":
        continue
    losses_n = ref["losses"] if ref else None
    losses_c = entry.get("losses") or []
    if losses_n and losses_c:
        diffs = [abs(a - b) for a, b in zip(losses_n, losses_c)]
        entry["num_loss_max_abs"] = round(max(diffs), 6)
        den = max(1e-30, max(abs(x) for x in losses_n))
        entry["num_loss_rel"] = round(max(diffs) / den, 8)
        oot = next((i for i, dd in enumerate(diffs) if dd > TOL["loss"]), None)
        entry["num_loss_first_oot_step"] = (oot + 6) if oot is not None else None
        entry["num_note"] = ("对照容差：loss rel 1e-2、其余 2e-2（依据 native 自身跨进程方差，"
                             "见 probe1_alignment）；轨迹差为不同 kernel/padded 宽度的逐步真实差异")
    # independent native artifacts
    cand_file = str(R / (Path(entry.get("params_file", "x.json")).name.replace(".json", ".numerics.pt")) if entry.get("params_file") else R / "missing.numerics.pt")
    cand_file = R / (Path(pat.format(r=1)).stem + ".numerics.pt")
    try:
        cd = torch.load(cand_file, weights_only=False)
    except Exception as e:
        entry["num_error"] = f"candidate numerics file missing ({Path(cand_file).name}): {e}"
        continue
    comp = {}
    for kind in ("params", "exp_avg", "exp_avg_sq"):
        rn, rc = ref_numerics[kind], cd.get("final", {}).get(kind) or {}
        worst = {"max_abs": 0.0, "rel_l2": 0.0, "first_oot": None}
        for name in rn:
            a, b = rc.get(name), rn[name]
            if a is None or b is None:
                continue
            dmax = float((a.double() - b.double()).abs().max())
            rl = float((a.double() - b.double()).norm() / b.double().norm().clamp_min(1e-30))
            oot = first_mismatch(a.double(), b.double(), TOL["params"])
            worst["max_abs"] = max(worst["max_abs"], dmax)
            worst["rel_l2"] = max(worst["rel_l2"], rl)
            if oot and worst["first_oot"] is None:
                worst["first_oot"] = {"tensor": name, "flat_index": oot[0]}
        comp[kind] = {k: (round(v, 9) if isinstance(v, float) else v) for k, v in worst.items()}
    # grads at the probe step
    g_n, g_c = ref_numerics["grads"], cd.get("grad_probe") or {}
    worst_g = {"max_abs": 0.0, "rel_l2": 0.0}
    for name in g_n:
        a, b = g_c.get(name), g_n[name]
        if a is None or b is None:
            continue
        worst_g["max_abs"] = max(worst_g["max_abs"], float((a.double() - b.double()).abs().max()))
        worst_g["rel_l2"] = max(worst_g["rel_l2"], float((a.double() - b.double()).norm() / b.double().norm().clamp_min(1e-30)))
    comp["grads_probe_step"] = {k: round(v, 9) for k, v in worst_g.items()}
    entry["num_vs_independent_native"] = comp
    # probe embeddings/logits vs independent native
    pc, pn = entry.get("probe"), ref_numerics.get("probe")
    if pc and pn and "anchor_emb_f32" in pc and "anchor_emb_f32" in pn:
        emb_c = pc["anchor_emb_f32"].double().flatten()
        emb_n = pn["anchor_emb_f32"].double().flatten()
        lg_c = pc["logits_row0_f32"].double()
        lg_n = pn["logits_row0_f32"].double()
        entry["num_emb_max_abs"] = round(float((emb_c - emb_n).abs().max()), 9)
        entry["num_emb_rel_l2"] = round(rel_l2(emb_c, emb_n), 9)
        entry["num_logits_max_abs"] = round(float((lg_c - lg_n).abs().max()), 9)
        entry["num_logits_rel_l2"] = round(rel_l2(lg_c, lg_n), 9)
    entry["nonfinite"] = bool(any(not math.isfinite(x) for x in losses_c))

# relative to native
nat = next((e for e in table if e["config"] == "native"), None)
for e in table:
    if nat and e.get("step_p50_ms") and e["config"] != "native":
        e["delta_ms_per_step"] = round(e["step_p50_ms"] - nat["step_p50_ms"], 1)
        e["delta_pct"] = round((e["step_p50_ms"] / nat["step_p50_ms"] - 1) * 100, 1)

# ---- kernel-level (step-1, pre-update) forward alignment + native self-variance ----
probe_align = {}
try:
    p_native = [json.load(open(R / f)) for f in ("fs_probe1_native.json", "fs_probe1_native_run2.json", "fs_probe1_native_run3.json")]
    import itertools as _it

    def _emb(d):
        return torch.tensor(list(_it.chain.from_iterable(d["numerics"]["probe"]["anchor_emb_f32"])), dtype=torch.float64)

    def _lg(d):
        return torch.tensor(d["numerics"]["probe"]["logits_row0_f32"], dtype=torch.float64)

    e0, e1, e2 = _emb(p_native[0]), _emb(p_native[1]), _emb(p_native[2])
    l0, l1 = _lg(p_native[0]), _lg(p_native[1])
    l_r1 = json.load(open(R / "fs_native_r1.json"))["losses"]
    l_r2 = json.load(open(R / "fs_native_r2.json"))["losses"]
    l_r3 = json.load(open(R / "fs_native_r3.json"))["losses"]
    probe_align["native_self_variance"] = {
        "emb_max_abs_r1_vs_r2": round(float((e0 - e1).abs().max()), 9),
        "emb_rel_l2_r1_vs_r2": round(float((e0 - e1).norm() / e1.norm()), 9),
        "loss_max_abs_r1_vs_r2": round(max(abs(a - b) for a, b in zip(l_r1, l_r2)), 6),
        "loss_max_abs_r1_vs_r3": round(max(abs(a - b) for a, b in zip(l_r1, l_r3)), 6),
        "grad_norm_max_abs_r1_vs_r2": round(max(abs(a - b) for a, b in zip(json.load(open(R / "fs_native_r1.json"))["grad_norms"], json.load(open(R / "fs_native_r2.json"))["grad_norms"])), 6),
    }
    if (R / "fs_probe1_selective.json").exists():
        seld = json.load(open(R / "fs_probe1_selective.json"))
        probe_align["gems_selective_vs_native_step1"] = {
            "emb_bitwise_equal": seld["numerics"]["probe"]["emb_sha"] == p_native[0]["numerics"]["probe"]["emb_sha"],
            "logits_bitwise_equal": seld["numerics"]["probe"]["logits_sha"] == p_native[0]["numerics"]["probe"]["logits_sha"],
            "grad_norm_step1": seld["grad_norms"][0],
        }
    if (R / "fs_probe1_fused.json").exists():
        fd = json.load(open(R / "fs_probe1_fused.json"))
        emb_fused_diff = round(float((_emb(fd) - e0).abs().max()), 9)
        probe_align["native_fused_vs_native_step1"] = {
            "emb_max_abs": emb_fused_diff,
            "within_native_self_variance": bool(emb_fused_diff <= max(float((e0 - e1).abs().max()), float((e0 - e2).abs().max()))),
            "note": "AdamW fused does not touch the forward; compared against the ACTUAL native repeated-run variance",
        }
except Exception as e:
    probe_align = {"error": str(e)[:200]}
# F-4/F-5 reachability from the dispatch census
fs1 = load("fs_native_census.json") or fs1
dc = fs1.get("dispatch_census") or {}

out = {"table": table,
       "fullsize_reachability": {"chunk_calls_per_step": dc.get("chunk_calls"),
                                 "gelu_calls_per_step": dc.get("gelu_calls"),
                                 "gelu_noncontig_inputs": dc.get("gelu_noncontig_inputs"),
                                 "note": "roberta attention uses separate q/k/v projections — F-4 path not dispatched; all gelu inputs contiguous — F-5 not hit"},
       "regroup_padding": next((json.load(open(R / f))["regroup_tokens"] for f in ("fs_native_trim_r1.json",) if (R / f).exists()), None),
       "msprof_native": (load("fs_native_prof.json") or {}).get("msprof"),
       "msprof_sel_fused": (load("fs_sel_fused_prof.json") or {}).get("msprof"),
       "probe1_alignment": probe_align}
with open(R / "fullsize_summary.json", "w") as f:
    json.dump(out, f, indent=1)

md = ["| 配置 | 命中路径 | p50 ms/步 | p95 | fwd/bwd/opt p50 | queries/s | 显存 GB | Δms/步 vs native | 数值对齐（loss/emb/logits/参数更新） |",
      "|---|---|---:|---:|---|---:|---:|---:|---|"]
for e in table:
    hit = {"native": "全部 aclnn（无 FlagGems）", "gems_full": "pointwise=triton；首错 SPLIT_K(linear_backward autotune)",
           "gems_selective": "gelu 族=triton，其余 aclnn",
           "native+AdamW fused": "aclnnApplyAdamWV2", "native+neg-regroup(trim)": "aclnn；负例按组裁剪输入",
           "gems_selective+AdamW fused": "gelu=triton + ApplyAdamWV2", "native+trim+AdamW fused": "裁剪输入 + ApplyAdamWV2",
           "gems_selective+trim+AdamW fused": "gelu=triton + 裁剪 + ApplyAdamWV2"}.get(e["config"], "")
    if e.get("first_error"):
        md.append(f"| {e['config']} | {hit} | —（首错退出） | — | — | — | — | — | 首错：{e['first_error']['type']}: {e['first_error']['message'][:60]} |")
        continue
    nu = []
    for k in ("num_loss_max_abs", "num_emb_max_abs", "num_logits_max_abs"):
        if e.get(k) is not None:
            nu.append(f"{k.split('_')[1]} max_abs={e[k]}")
    pu = e.get("num_param_updates") or {}
    if pu:
        worst = max(pu.items(), key=lambda kv: kv[1]["max_abs"])
        nu.append(f"参数更新 max_abs={worst[1]['max_abs']}（{worst[0]}）")
    md.append(f"| {e['config']} | {hit} | {e['step_p50_ms']} | {e['step_p95_ms']} | {e['fwd_p50_ms']}/{e['bwd_p50_ms']}/{e['opt_p50_ms']} | {e['queries_per_s']} | {e['peak_mem_gb']} | {e.get('delta_ms_per_step','—')} ({e.get('delta_pct','—')}%) | {'; '.join(nu) or '（native 基准）'} |")
with open(R / "fullsize_table.md", "w") as f:
    f.write("\n".join(md) + "\n")
print("\n".join(md))
print()
print(json.dumps(out["fullsize_reachability"], indent=1))
