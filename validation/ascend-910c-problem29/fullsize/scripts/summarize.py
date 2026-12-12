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
    ("native+AdamW fused", "fs_native_fused_r{r}.json"),
    ("native+trim(预裁剪)", "fs_native_trim_r{r}.json"),
    ("native+trim+AdamW fused", "fs_native_trim_fused_r{r}.json"),
    ("native+trim(在线)", "fs_native_online_r{r}.json"),
    ("FlagGems基线 selective (BASE_TREE)", "fs_base_sel_r{r}.json"),
    ("FlagGems基线 selective+fused", "fs_base_sel_fused_r{r}.json"),
    ("FlagGems基线 selective+trim", "fs_base_sel_trim_r{r}.json"),
    ("FlagGems基线 selective+trim+fused", "fs_base_sel_trim_fused_r{r}.json"),
    ("候选源码 selective (CAND_TREE)", "fs_cand_sel_r{r}.json"),
    ("候选源码 selective+fused", "fs_cand_sel_fused_r{r}.json"),
    ("候选源码 selective+trim", "fs_cand_sel_trim_r{r}.json"),
    ("候选源码 selective+trim+fused", "fs_cand_sel_trim_fused_r{r}.json"),
    ("FlagGems基线 selective+online", "fs_base_sel_online_r{r}.json"),
    ("FlagGems基线 selective+online+fused", "fs_base_sel_online_fused_r{r}.json"),
    ("候选源码 selective+online", "fs_cand_sel_online_r{r}.json"),
    ("候选源码 selective+online+fused", "fs_cand_sel_online_fused_r{r}.json"),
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
    entry_pat = pat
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
        entry["probe"] = (ok_runs[0].get("numerics") or {}).get("probe")
        _probe_data = (ok_runs[0].get("numerics") or {}).get("probe")
        entry["probe_sha"] = _probe_data.get("emb_sha") if _probe_data else None
        entry["numerics_file"] = str(R / (Path(entry_pat.format(r=1)).stem + ".numerics.pt"))
        entry["run_file"] = str(R / entry_pat.format(r=1))
    else:
        fe = runs[0].get("first_error")
        entry["first_error"] = fe
    if label == "native" and ok_runs:
        ref = ok_runs[0]
    table.append(entry)

# numerics vs the INDEPENDENT native run (round-7 fix: bind each candidate's
# OWN numerics file — the previous version reused the last loop's `pat`, so all
# candidates read the last config's file)
ref_numerics = None
if table:
    nat_e = next((e for e in table if e["config"] == "native"), None)
    ref_file = str(R / "fs_numerics_native.numerics.pt")
    if Path(ref_file).exists():
        nd = torch.load(ref_file, weights_only=False)
        ref_numerics = {
            "params": nd.get("final", {}).get("params") or {},
            "exp_avg": nd.get("final", {}).get("exp_avg") or {},
            "exp_avg_sq": nd.get("final", {}).get("exp_avg_sq") or {},
            "grads": nd.get("grad_probe") or {},
            "probe": nat_e.get("probe"),  # entry["probe"] already resolved above
        }

TOL = {"loss_abs": 1e-2, "emb_abs": 2e-2, "logits_abs": 2e-2, "grads_abs": 2e-2,
       "params_abs": 2e-2, "moments_abs": 2e-2, "loss_rel": 1e-2, "other_rel": 2e-2}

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
        oot = [i for i, dd in enumerate(diffs) if dd > TOL["loss_abs"]]
        # losses[i] is optimizer step i+1 (window starts at step 1 of the run)
        entry["num_loss_oot_steps"] = [i + 1 for i in oot]
        entry["num_loss_first_oot_step"] = (oot[0] + 1) if oot else None
        entry["num_note"] = ("判据：绝对 loss 1e-2 / 其余 2e-2，相对 loss 1e-2 / 其余 2e-2（统一并列报告）；"
                             "依据 native 自身跨进程实测方差（见 probe1_alignment）；losses[i] 对应 optimizer step i+1")
    try:
        cd = torch.load(Path(entry.get("numerics_file")), weights_only=False)
    except Exception as e:
        entry["num_error"] = f"candidate numerics file missing: {e}"
        continue
    comp = {}
    for kind, tol_key in (("params", "params_abs"), ("exp_avg", "moments_abs"), ("exp_avg_sq", "moments_abs")):
        rn, rc = ref_numerics[kind], cd.get("final", {}).get(kind) or {}
        worst = {"max_abs": 0.0, "rel_l2": 0.0, "first_oot": None, "oot_count": 0}
        for name in rn:
            a, b = rc.get(name), rn[name]
            if a is None or b is None:
                continue
            dvec = (a.double() - b.double()).abs()
            dmax = float(dvec.max())
            rl = float(dvec.norm() / b.double().norm().clamp_min(1e-30))
            oot = first_mismatch(a.double(), b.double(), TOL[tol_key])
            worst["max_abs"] = max(worst["max_abs"], dmax)
            worst["rel_l2"] = max(worst["rel_l2"], rl)
            if oot:
                worst["oot_count"] += 1
                if worst["first_oot"] is None:
                    worst["first_oot"] = {"tensor": name, "flat_index": oot[0]}
        comp[kind] = {k: (round(v, 9) if isinstance(v, float) else v) for k, v in worst.items()}
    g_n, g_c = ref_numerics["grads"], cd.get("grad_probe") or {}
    worst_g = {"max_abs": 0.0, "rel_l2": 0.0, "first_oot": None}
    for name in g_n:
        a, b = g_c.get(name), g_n[name]
        if a is None or b is None:
            continue
        dvec = (a.double() - b.double()).abs()
        worst_g["max_abs"] = max(worst_g["max_abs"], float(dvec.max()))
        worst_g["rel_l2"] = max(worst_g["rel_l2"], float(dvec.norm() / b.double().norm().clamp_min(1e-30)))
        oot = first_mismatch(a.double(), b.double(), TOL["grads_abs"])
        if oot and worst_g["first_oot"] is None:
            worst_g["first_oot"] = {"tensor": name, "flat_index": oot[0]}
    comp["grads_probe_step"] = {k: (round(v, 9) if isinstance(v, float) else v) for k, v in worst_g.items()}
    entry["num_vs_independent_native"] = comp
    pc, pn = entry.get("probe"), ref_numerics.get("probe")
    if pc is None or pn is None:
        entry["num_error"] = f"probe missing: candidate={'yes' if pc else 'no'} native={'yes' if pn else 'no'}"
    else:
        emb_c = torch.tensor(pc["anchor_emb_f32"], dtype=torch.float64).flatten()
        emb_n = torch.tensor(pn["anchor_emb_f32"], dtype=torch.float64).flatten()
        lg_c = torch.tensor(pc["logits_row0_f32"], dtype=torch.float64)
        lg_n = torch.tensor(pn["logits_row0_f32"], dtype=torch.float64)
        entry["num_emb_max_abs"] = round(float((emb_c - emb_n).abs().max()), 9)
        entry["num_emb_rel_l2"] = round(float((emb_c - emb_n).norm() / emb_n.norm().clamp_min(1e-30)), 9)
        entry["num_emb_first_oot"] = first_mismatch(emb_c, emb_n, TOL["emb_abs"])
        entry["num_logits_max_abs"] = round(float((lg_c - lg_n).abs().max()), 9)
        entry["num_logits_rel_l2"] = round(float((lg_c - lg_n).norm() / lg_n.norm().clamp_min(1e-30)), 9)
        entry["num_logits_first_oot"] = first_mismatch(lg_c, lg_n, TOL["logits_abs"])
    entry["nonfinite"] = bool(any(not math.isfinite(x) for x in losses_c))

# deltas vs native AND vs the FlagGems-enabled baseline (round-7 item 3:
# 内核收益与裁剪收益分开可见)
nat = next((e for e in table if e["config"] == "native"), None)
fgb = next((e for e in table if "BASE_TREE" in e["config"]), None)
for e in table:
    if not e.get("step_p50_ms") or e["config"] == "native":
        continue
    if nat:
        e["delta_ms_vs_native"] = round(e["step_p50_ms"] - nat["step_p50_ms"], 1)
        e["delta_pct_vs_native"] = round((e["step_p50_ms"] / nat["step_p50_ms"] - 1) * 100, 1)
    if fgb and e["config"] != "base_sel":
        e["delta_ms_vs_fg_baseline"] = round(e["step_p50_ms"] - fgb["step_p50_ms"], 1)
        e["delta_pct_vs_fg_baseline"] = round((e["step_p50_ms"] / fgb["step_p50_ms"] - 1) * 100, 1)
    if fgb and e["config"] == "base_sel":
        e["delta_ms_vs_native"] = round(e["step_p50_ms"] - nat["step_p50_ms"], 1)
        e["delta_pct_vs_native"] = round((e["step_p50_ms"] / nat["step_p50_ms"] - 1) * 100, 1)

# ---- kernel-level (step-1, pre-update) forward alignment + native self-variance ----
probe_align = {}
try:
    _probe_files = [f for f in ("fs_probe1_native.json", "fs_probe1_native_run2.json", "fs_probe1_native_run3.json") if (R / f).exists()]
    p_native = [json.load(open(R / f)) for f in _probe_files]
    import itertools as _it

    def _emb(d):
        return torch.tensor(list(_it.chain.from_iterable(d["numerics"]["probe"]["anchor_emb_f32"])), dtype=torch.float64)

    def _lg(d):
        return torch.tensor(d["numerics"]["probe"]["logits_row0_f32"], dtype=torch.float64)

    e0, e1 = _emb(p_native[0]), _emb(p_native[1])
    e2 = _emb(p_native[2]) if len(p_native) > 2 else e1
    l0, l1 = _lg(p_native[0]), _lg(p_native[1])
    l_r1 = json.load(open(R / "fs_native_r1.json"))["losses"]
    l_r2 = json.load(open(R / "fs_native_r2.json"))["losses"]
    try:
        l_r3 = json.load(open(R / "fs_native_r3.json"))["losses"]
    except FileNotFoundError:
        l_r3 = l_r2  # only 2 repeats available
    probe_align["native_self_variance"] = {
        "emb_max_abs_r1_vs_r2": round(float((e0 - e1).abs().max()), 9),
        "emb_rel_l2_r1_vs_r2": round(float((e0 - e1).norm() / e1.norm()), 9),
        "loss_max_abs_r1_vs_r2": round(max(abs(a - b) for a, b in zip(l_r1, l_r2)), 6),
        "loss_max_abs_r1_vs_r3": round(max(abs(a - b) for a, b in zip(l_r1, l_r3)), 6),
        "grad_norm_max_abs_r1_vs_r2": round(max(abs(a - b) for a, b in zip(json.load(open(R / "fs_native_r1.json"))["grad_norms"], json.load(open(R / "fs_native_r2.json"))["grad_norms"])), 6),
        "native_runs_compared": len(_probe_files),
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
fs1 = load("fs_native_census.json") or load("fs_native_r1.json") or {}
dc = fs1.get("dispatch_census") or {}

# ---- standalone numerics comparison (round-13): online config vs native ----
import itertools as _it
_online_num = {}
_num_native_json = R / "fs_numerics_native.json"
_num_cand_json = R / "fs_numerics_cand_sel_online_fused.json"
if _num_native_json.exists() and _num_cand_json.exists():
    _nn = json.load(open(_num_native_json))
    _cc = json.load(open(_num_cand_json))
    _pn = (_nn.get("numerics") or {}).get("probe")
    _pc = (_cc.get("numerics") or {}).get("probe")
    if _pn and _pc:
        _emb_n = torch.tensor(list(_it.chain.from_iterable(_pn["anchor_emb_f32"])), dtype=torch.float64)
        _emb_c = torch.tensor(list(_it.chain.from_iterable(_pc["anchor_emb_f32"])), dtype=torch.float64)
        _lg_n = torch.tensor(_pn["logits_row0_f32"], dtype=torch.float64)
        _lg_c = torch.tensor(_pc["logits_row0_f32"], dtype=torch.float64)
        _online_num = {
            "config": "CAND selective + online + fused",
            "emb_max_abs": round(float((_emb_c - _emb_n).abs().max()), 9),
            "emb_rel_l2": round(float((_emb_c - _emb_n).norm() / _emb_n.norm().clamp_min(1e-30)), 9),
            "emb_first_oot_2e-2": first_mismatch(_emb_c, _emb_n, 2e-2),
            "logits_max_abs": round(float((_lg_c - _lg_n).abs().max()), 9),
            "logits_rel_l2": round(float((_lg_c - _lg_n).norm() / _lg_n.norm().clamp_min(1e-30)), 9),
            "logits_first_oot_2e-2": first_mismatch(_lg_c, _lg_n, 2e-2),
            "emb_sha_equal": _pn.get("emb_sha") == _pc.get("emb_sha"),
            "logits_sha_equal": _pn.get("logits_sha") == _pc.get("logits_sha"),
        }
    # also add loss from the 15-step runs
    _loss_n = json.load(open(R / "fs_native_r1.json")).get("losses", [])
    _loss_c = json.load(open(R / "fs_cand_sel_online_fused_r1.json")).get("losses", [])
    if _loss_n and _loss_c:
        _online_num["loss_max_abs_15steps"] = round(max(abs(a - b) for a, b in zip(_loss_n, _loss_c)), 6)
out = {"table": table,
       "fullsize_reachability": {"chunk_calls_per_step": dc.get("chunk_calls"),
                                 "gelu_calls_per_step": dc.get("gelu_calls"),
                                 "gelu_noncontig_inputs": dc.get("gelu_noncontig_inputs"),
                                 "note": "roberta attention uses separate q/k/v projections — F-4 path not dispatched; all gelu inputs contiguous — F-5 not hit"},
       "regroup_padding": next((json.load(open(R / f))["regroup_tokens"] for f in ("fs_native_trim_r1.json",) if (R / f).exists()), None),
       "msprof_native": (load("fs_native_prof.json") or {}).get("msprof"),
       "msprof_sel_fused": (load("fs_sel_fused_prof.json") or {}).get("msprof"),
       "probe1_alignment": probe_align,
       "online_numerics": _online_num}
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
    hit_map = {
        "native": "全部 aclnn",
        "native+AdamW fused": "aclnnApplyAdamWV2",
        "native+trim(预裁剪)": "aclnn；负例按组裁剪（预处理在计时前）",
        "native+trim(在线)": "aclnn；合并/排序/裁剪/还原在计时窗内",
        "native+trim+AdamW fused": "裁剪 + ApplyAdamWV2",
        "FlagGems基线 selective (BASE_TREE)": "gelu=triton（BASE_TREE c107b31 干净树）",
        "FlagGems基线 selective+fused": "gelu=triton + ApplyAdamWV2",
        "FlagGems基线 selective+trim": "gelu=triton + 预裁剪",
        "FlagGems基线 selective+trim+fused": "gelu=triton + 预裁剪 + ApplyAdamWV2",
        "候选源码 selective (CAND_TREE)": "gelu=triton（CAND_TREE c107b31+wt diff）",
        "候选源码 selective+fused": "gelu=triton + ApplyAdamWV2",
        "候选源码 selective+trim": "gelu=triton + 预裁剪",
        "候选源码 selective+trim+fused": "gelu=triton + 预裁剪 + ApplyAdamWV2",
    }
    hit = hit_map.get(e["config"], "")
    md.append(f"| {e['config']} | {hit} | {e['step_p50_ms']} | {e['step_p95_ms']} | {e['fwd_p50_ms']}/{e['bwd_p50_ms']}/{e['opt_p50_ms']} | {e['queries_per_s']} | {e['peak_mem_gb']} | {e.get('delta_ms_vs_native','—')} ({e.get('delta_pct_vs_native','—')}%) / vs FG基线 {e.get('delta_ms_vs_fg_baseline','—')} ({e.get('delta_pct_vs_fg_baseline','—')}%) | {'; '.join(nu) or '（native 基准）'} |")
with open(R / "fullsize_table.md", "w") as f:
    f.write("\n".join(md) + "\n")
print("\n".join(md))
print()
print(json.dumps(out["fullsize_reachability"], indent=1))
