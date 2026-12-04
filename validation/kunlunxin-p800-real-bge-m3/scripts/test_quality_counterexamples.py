#!/usr/bin/env python3
"""Counterexamples for the strict end-to-end quality acceptance entry."""
import copy, json, os, shutil, tempfile
import numerics_quality_accept as Q

HERE = os.path.dirname(os.path.abspath(__file__))
CRIT = json.load(open(os.path.join(HERE, "criteria_quality_v1.json")))
SEEDS = ["s42", "s43", "s44"]


def main():
    src = "/workspace/evidence/results-clean/numerics-2026-12-03-quality-300step"
    ok = True

    def expect(name, got, want):
        nonlocal ok
        good = got == want
        ok &= good
        print(f"  {'ok  ' if good else 'FAIL'} {name:<58} {got}")

    with tempfile.TemporaryDirectory() as tmp:
        work = os.path.join(tmp, "q"); os.makedirs(work)
        for s in SEEDS:
            for c in ("native", "gemm", "gelu", "all"):
                shutil.copy(os.path.join(src, f"{s}_300_{c}.json"), work)
        base = Q.judge(work, CRIT, SEEDS, ["gemm", "gelu", "all"], "300")
        expect("complete 9-group archive", base["overall"], "PASS")

        def mutated(seed="s42", cfg="gemm", **changes):
            p = os.path.join(work, f"{seed}_300_{cfg}.json")
            d = json.load(open(p)); d.update(changes); json.dump(d, open(p, "w"), indent=1, allow_nan=True)
            return p

        mutated(global_metrics={**json.load(open(os.path.join(work, "s42_300_gemm.json")))["global_metrics"], "mrr": float("nan")})
        expect("NaN candidate MRR", Q.judge(work, CRIT, SEEDS, ["gemm", "gelu", "all"], "300")["overall"], "FAIL")
        shutil.copy(os.path.join(src, "s42_300_gemm.json"), work)

        expect("empty seeds/configs", Q.judge(work, CRIT, [""], [], "300")["overall"], "FAIL")
        mutated(queries=1, global_ranks=[1])
        expect("one-query record", Q.judge(work, CRIT, SEEDS, ["gemm", "gelu", "all"], "300")["overall"], "FAIL")
        shutil.copy(os.path.join(src, "s42_300_gemm.json"), work)

        mutated(loaded=None)
        expect("loaded=null", Q.judge(work, CRIT, SEEDS, ["gemm", "gelu", "all"], "300")["overall"], "FAIL")
        shutil.copy(os.path.join(src, "s42_300_gemm.json"), work)

        mutated(query_order_sha16="deadbeef")
        expect("query order mismatch", Q.judge(work, CRIT, SEEDS, ["gemm", "gelu", "all"], "300")["overall"], "FAIL")
        shutil.copy(os.path.join(src, "s42_300_gemm.json"), work)

        mutated(global_candidates=100)
        expect("candidate count mismatch", Q.judge(work, CRIT, SEEDS, ["gemm", "gelu", "all"], "300")["overall"], "FAIL")
        shutil.copy(os.path.join(src, "s42_300_gemm.json"), work)

        d = json.load(open(os.path.join(work, "s42_300_gemm.json"))); d["loaded"]["seed"] = 99
        json.dump(d, open(os.path.join(work, "s42_300_gemm.json"), "w"), indent=1)
        expect("checkpoint seed mismatch", Q.judge(work, CRIT, SEEDS, ["gemm", "gelu", "all"], "300")["overall"], "FAIL")
        shutil.copy(os.path.join(src, "s42_300_gemm.json"), work)

        p43 = os.path.join(work, "s43_300_all.json")
        d = json.load(open(p43)); ranks = list(d["global_ranks"])
        changed = 0
        for i, r in enumerate(ranks):
            if r == 1 and changed < 3:
                ranks[i] = 2; changed += 1
            elif r == 4 and changed < 9:
                ranks[i] = 2; changed += 1
        d["global_ranks"] = ranks
        json.dump(d, open(p43, "w"), indent=1)
        expect("ranks changed, archived metrics unchanged", Q.judge(work, CRIT, SEEDS, ["gemm", "gelu", "all"], "300")["overall"], "FAIL")
        d["global_metrics"] = Q.metrics_from_ranks(ranks)
        json.dump(d, open(p43, "w"), indent=1)
        expect("ranks changed, metrics updated from ranks", Q.judge(work, CRIT, SEEDS, ["gemm", "gelu", "all"], "300")["overall"], "FAIL")
        shutil.copy(os.path.join(src, "s43_300_all.json"), work)

        shutil.copy(os.path.join(work, "s43_300_native.json"), os.path.join(work, "s43_300_all.json"))
        expect("candidate replaced by same-seed native record", Q.judge(work, CRIT, SEEDS, ["gemm", "gelu", "all"], "300")["overall"], "FAIL")
        shutil.copy(os.path.join(src, "s43_300_all.json"), work)

        shutil.copy(os.path.join(work, "s43_300_all.json"), os.path.join(work, "s43_300_native.json"))
        expect("native replaced by same-seed candidate record", Q.judge(work, CRIT, SEEDS, ["gemm", "gelu", "all"], "300")["overall"], "FAIL")
        shutil.copy(os.path.join(src, "s43_300_native.json"), work)

        os.rename(os.path.join(work, "s43_300_gelu.json"), os.path.join(tmp, "missing.json"))
        expect("missing one candidate group", Q.judge(work, CRIT, SEEDS, ["gemm", "gelu", "all"], "300")["overall"], "PENDING")

    print("quality counterexamples", "OK" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
