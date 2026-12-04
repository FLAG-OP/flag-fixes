#!/usr/bin/env python3
"""End-to-end retrieval non-inferiority check for issue #9.

Compares each candidate's fixed-validation metrics against the same-seed native checkpoint using
the declared margins. This is the relaxed, end-to-end acceptance path; it deliberately does not
look at per-step loss or per-tensor gradients.

    python3 numerics_quality_accept.py --quality-dir results-clean/numerics-2026-12-03-quality-300step \
        --criteria criteria_quality_v1.json --seeds s42,s43,s44 --configs gemm,gelu,all --out verdict.json
"""
from __future__ import annotations
import argparse, json, os, sys

def load(path):
    if not os.path.exists(path): return None, f"missing {path}"
    try: return json.load(open(path)), None
    except Exception as e: return None, f"unreadable {path}: {e}"

def main():
    ap=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quality-dir",required=True); ap.add_argument("--criteria",required=True)
    ap.add_argument("--seeds",default="s42,s43,s44"); ap.add_argument("--configs",default="gemm,gelu,all")
    ap.add_argument("--tag",default="300"); ap.add_argument("--out",required=True)
    a=ap.parse_args()
    crit=json.load(open(a.criteria)); rules=crit["rules"]
    checks=[]; failures=[]
    for seed in [x.strip() for x in a.seeds.split(",") if x.strip()]:
        npath=os.path.join(a.quality_dir,f"{seed}_{a.tag}_native.json")
        nd,err=load(npath)
        if nd is None:
            checks.append({"seed":seed,"config":"native","verdict":"PENDING","notes":[err]}); failures.append(err); continue
        ng=nd["global_metrics"]
        for cfg in [x.strip() for x in a.configs.split(",") if x.strip()]:
            cpath=os.path.join(a.quality_dir,f"{seed}_{a.tag}_{cfg}.json")
            cd,err=load(cpath)
            if cd is None:
                checks.append({"seed":seed,"config":cfg,"verdict":"PENDING","notes":[err]}); failures.append(err); continue
            cg=cd["global_metrics"]; notes=[]; bad=False
            deltas={}
            for key,rule in (("mrr","mrr_delta_min"),("ndcg@10","ndcg10_delta_min"),("recall@10","recall10_delta_min"),("recall@1","recall1_delta_min")):
                d=float(cg[key])-float(ng[key]); deltas[key]=d
                if d < float(rules[rule]["min"]):
                    bad=True; notes.append(f"{key} delta {d:+.6f} below {rules[rule]['min']}")
            checks.append({"seed":seed,"config":cfg,"verdict":"FAIL" if bad else "PASS","deltas":deltas,"notes":notes})
            if bad: failures.append(f"{seed}/{cfg}")
    overall="FAIL" if failures else ("PASS" if crit.get("signoff")=="owner-signed-off" else "PENDING")
    out={"criteria":crit["version"],"checks":checks,"overall":overall,"failures":failures,"exit":{"PASS":0,"FAIL":1}.get(overall,3)}
    json.dump(out,open(a.out,"w"),indent=1)
    for c in checks:
        ds=c.get("deltas",{}); extra=", ".join(f"{k} {v:+.6f}" for k,v in ds.items())
        print(f"{c['verdict']:<8} {c['seed']}/{c['config']:<6} {extra} {'; '.join(c['notes'])[:120]}")
    print(f"overall {overall} (criteria {crit['version']}); exit {out['exit']}")
    return out["exit"]
if __name__=="__main__": raise SystemExit(main())
