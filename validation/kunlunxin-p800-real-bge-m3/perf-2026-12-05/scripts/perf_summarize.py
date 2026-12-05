#!/usr/bin/env python3
"""Summarize the performance suite: per-run medians, p50/p95, samples/s, variance, deltas."""
import argparse, json, os, statistics, glob

def pct(v,q):
    s=sorted(v); return s[min(len(s)-1,max(0,int(round((len(s)-1)*q))))]

def load(p):
    return json.load(open(p))

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--root",required=True); ap.add_argument("--out",required=True)
    a=ap.parse_args()
    single={}; three={}
    for cfg in ("native","gemm","gelu","glue","opt","all","gelu_fixed","all_fixed"):
        runs=[]
        for p in sorted(glob.glob(f"{a.root}/single/{cfg}/run*.json")):
            d=load(p); runs.append(d)
        if runs:
            per=[{"median_ms":d["median_ms"],"samples_per_s":d["samples_per_s"],"cold_ms":d["cold_ms"]} for d in runs]
            steady=[x for d in runs for x in d["steady_ms"]]
            single[cfg]={"runs":per,"n_runs":len(runs),
                         "median_ms_median":statistics.median([x["median_ms"] for x in per]),
                         "median_ms_min":min(x["median_ms"] for x in per),"median_ms_max":max(x["median_ms"] for x in per),
                         "p50_ms":pct(steady,.5),"p95_ms":pct(steady,.95),
                         "samples_per_s_median":statistics.median([x["samples_per_s"] for x in per]),
                         "cold_ms_median":statistics.median([x["cold_ms"] for x in per]),
                         "optimizer_fused":runs[0]["optimizer_impl"]["fused"],"gems":runs[0].get("gems_enabled")}
    for cfg in ("native","all"):
        runs=[]
        for rd in sorted(glob.glob(f"{a.root}/fsdp2-3proc/{cfg}/r*")):
            p=os.path.join(rd,"rank0.json")
            if os.path.exists(p):
                d=load(p); r1=load(os.path.join(rd,"rank1.json")); r2=load(os.path.join(rd,"rank2.json"))
                d["rank_medians"]=[d["wall_ms_median"],r1["wall_ms_median"],r2["wall_ms_median"]]
                runs.append(d)
        if runs:
            per=[{"median_ms":d["wall_ms_median"],"samples_per_s":d["samples_per_s"],"cold_ms":d["cold_ms"],"rank_medians":d["rank_medians"]} for d in runs]
            steady=[x for d in runs for x in d["wall_ms_per_step"]]
            three[cfg]={"runs":per,"n_runs":len(runs),
                        "median_ms_median":statistics.median([x["median_ms"] for x in per]),
                        "median_ms_min":min(x["median_ms"] for x in per),"median_ms_max":max(x["median_ms"] for x in per),
                        "p50_ms":pct(steady,.5),"p95_ms":pct(steady,.95),
                        "samples_per_s_median":statistics.median([x["samples_per_s"] for x in per]),
                        "cold_ms_median":statistics.median([x["cold_ms"] for x in per]),
                        "optimizer_fused":runs[0]["optimizer_impl"]["fused"]}
    def add_delta(d,base):
        b=d[base]["median_ms_median"]
        for cfg,v in d.items():
            v["time_vs_native_pct"]=(v["median_ms_median"]/b-1)*100
            v["throughput_vs_native_pct"]=(v["samples_per_s_median"]/d[base]["samples_per_s_median"]-1)*100
    if "native" in single: add_delta(single,"native")
    if "native" in three: add_delta(three,"native")
    out={"root":a.root,"single_card":single,"three_card_fsdp2":three}
    json.dump(out,open(a.out,"w"),indent=1)
    print("single card:")
    for c,v in single.items():
        print(f"  {c:<7} median {v['median_ms_median']:.1f} ms (runs {v['median_ms_min']:.1f}-{v['median_ms_max']:.1f}) p95 {v['p95_ms']:.1f} samples/s {v['samples_per_s_median']:.2f} time vs native {v.get('time_vs_native_pct',0):+.1f}%")
    print("3-card FSDP2:")
    for c,v in three.items():
        print(f"  {c:<7} median {v['median_ms_median']:.1f} ms (runs {v['median_ms_min']:.1f}-{v['median_ms_max']:.1f}) p95 {v['p95_ms']:.1f} samples/s {v['samples_per_s_median']:.2f} time vs native {v.get('time_vs_native_pct',0):+.1f}%")
    print("saved",a.out)
if __name__=="__main__": main()
