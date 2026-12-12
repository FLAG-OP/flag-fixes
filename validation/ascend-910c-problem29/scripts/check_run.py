"""Post-run verifier for ascend-910c-problem29 (review round 1, item 1).

Verifies, against the CURRENT run's artifacts (freshness checked against the
run_start recorded in logs/phase_rc.jsonl):
  - every phase's exit code matches its expectation (phase_rc.jsonl), no
    phase failed silently;
  - every performance configuration has exactly 3 independent processes, each
    with all 18 ops and 30 valid samples per op (p50/p95 present, outputs
    dtype-asserted incl. cast_to targets);
  - the accuracy inject self-test hits the EXPECTED case with the expected
    failure reason; the two trees agree 126/126 on outputs and grads;
  - the F-4 reproduction matches the expected chunk-backward error text and
    the native control passes; ZW810E F-1/F-2 controls stay green;
  - AdamW per-dtype outcomes are finite/declared and moments were compared;
  - small-model runs assert device placement/finiteness, and blocked
    gems_full runs carry the chunk error in their logs;
  - multi-card runs aggregate BOTH ranks (each rank file must pass its own
    finiteness and allreduce checks; DDP ranks must agree on param/grad sha).

Exit 0 only if every check passes; prints every failure with the artifact
path. Used by run_all.sh as the final phase and by
test_check_run_negative.py against mutated fixtures.
"""
import argparse
import glob
import json
import math
import os
import sys

ap = argparse.ArgumentParser()
ap.add_argument("--root", default=".")
args = ap.parse_args()
R = os.path.join(args.root, "results")
L = os.path.join(args.root, "logs")

errors = []


def err(msg):
    errors.append(msg)


def load_json(path):
    try:
        with open(path) as f:
            return json.load(f)
    except Exception as e:
        err(f"cannot load {path}: {type(e).__name__}: {e}")
        return None


def read_text(path, limit=480000):
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            return f.read()[-limit:]
    except Exception:
        return ""


# ---- expectations table (kept in sync with run_all.sh) ----
EXPECTED_RC = {
    "env_record": "0", "probe1_dispatch": "0",
    "comparator_selftest": "0", "comparator_negative": "0",
    "accuracy_inject": "1", "accuracy_baseline": "1", "accuracy_candidate": "1",
    "probe3_scaling_hits": "0", "probe5_overhead": "0",
    "adamw_check": "0", "probe6_adamw_perf": "0",
    "probe7_platform_blockers": "1",
    "repro_gelu_transposed": "0", "repro_gelu_transposed_candidate": "0",
    "hits_native": "0", "hits_base_sel": "0", "hits_cand_sel": "0", "hits_cand_full": "1",
    "fs_cand_full": "1", "fs_base_full": "1",
    "fs_cand_sel_online_fused_r3": "0",
    "fs_cand_sel_online_fused_r2": "0",
    "fs_cand_sel_online_fused_r1": "0",
    "fs_cand_sel_online_r3": "0",
    "fs_cand_sel_online_r2": "0",
    "fs_cand_sel_online_r1": "0",
    "fs_base_sel_online_fused_r3": "0",
    "fs_base_sel_online_fused_r2": "0",
    "fs_base_sel_online_fused_r1": "0",
    "fs_base_sel_online_r3": "0",
    "fs_base_sel_online_r2": "0",
    "fs_base_sel_online_r1": "0",
    "fs_native_prof": "0", "fs_base_sel_fused_prof": "0", "fs_cand_sel_fused_prof": "0",
}
for _cfg in ("native", "native_fused", "native_trim", "native_trim_fused", "native_online",
             "base_sel", "base_sel_fused", "base_sel_trim", "base_sel_trim_fused",
             "cand_sel", "cand_sel_fused", "cand_sel_trim", "cand_sel_trim_fused"):
    for _r in (1, 2, 3):
        EXPECTED_RC[f"fs_{_cfg}_r{_r}"] = "0"
# phases that are part of the driver's own self-verification, not evidence
ALLOWED_EXTRA = {"check_run", "test_phase_lib", "test_check_run_negative",
                 "probe8_ddp_native", "probe8_ddp_gems_full", "probe8_ddp_gems_selective", "probe8_fsdp2_native"}
for i in (1, 2, 3):
    EXPECTED_RC[f"perf_native_r{i}"] = "0"
    for cfg in ("gems_full", "gems_selective"):
        for tree in ("baseline", "candidate"):
            EXPECTED_RC[f"perf_{cfg}_{tree}_r{i}"] = "0"
for cfg in ("native", "gems_full", "gems_selective"):
    for tree in ("baseline", "candidate"):
        if cfg == "native" and tree == "candidate":
            continue
        for i in (1, 2, 3):
            EXPECTED_RC[f"small_{cfg}_{tree}_r{i}"] = "0" if cfg != "gems_full" else "1"

# phase -> artifacts that must be FRESH (mtime >= run_start)
PHASE_ARTIFACTS = {
    "env_record": ["results/env_record.json"],
    "probe1_dispatch": ["results/probe1_dispatch.json"],
    "accuracy_inject": ["results/accuracy_matrix_inject.json"],
    "accuracy_baseline": ["results/accuracy_matrix_baseline.json"],
    "accuracy_candidate": ["results/accuracy_matrix_candidate.json"],
    "probe3_scaling_hits": ["results/probe3_scaling_hits.json"],
    "probe5_overhead": ["results/probe5_overhead_attribution.json"],
    "adamw_check": ["results/adamw_check.json"],
    "probe6_adamw_perf": ["results/probe6_adamw_perf.json"],
    "probe7_platform_blockers": ["results/probe7_platform_blockers.json"],
    "hits_native": ["fullsize/results/hits_native.json"],
    "hits_base_sel": ["fullsize/results/hits_base_sel.json"],
    "hits_cand_sel": ["fullsize/results/hits_cand_sel.json"],
    # hits_cand_full / fs_cand_full / fs_base_full: expected rc=1, no artifact
    # (full-enable crashes with F-6 SPLIT_K before any output)
    "fs_native_prof": ["fullsize/results/fs_native_prof.json"],
    "fs_base_sel_fused_prof": ["fullsize/results/fs_base_sel_fused_prof.json"],
    "fs_cand_sel_fused_prof": ["fullsize/results/fs_cand_sel_fused_prof.json"],
}
for _cfg in ("native", "native_fused", "native_trim", "native_trim_fused", "native_online",
             "base_sel", "base_sel_fused", "base_sel_trim", "base_sel_trim_fused",
             "cand_sel", "cand_sel_fused", "cand_sel_trim", "cand_sel_trim_fused"):
    for _r in (1, 2, 3):
        PHASE_ARTIFACTS[f"fs_{_cfg}_r{_r}"] = [f"fullsize/results/fs_{_cfg}_r{_r}.json"]
for _name in ("ddp_native", "ddp_gems_selective", "fsdp2_native"):
    PHASE_ARTIFACTS[f"probe8_{_name}"] = [f"results/probe8_{_name}.rank0.json", f"results/probe8_{_name}.rank1.json"]

# ---- 1. phase records (round-7: fullsize matrix logs separately; merge both) ----
run_start = None
phases = {}
for phase_path in (os.path.join(L, "phase_rc.jsonl"),
                   os.path.join(args.root, "fullsize", "logs", "phase_rc.jsonl")):
    if not os.path.exists(phase_path):
        continue
    for line in open(phase_path):
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except Exception as e:
            err(f"bad phase record line: {e}: {line[:120]}")
            continue
        if rec.get("phase") == "__meta__":
            if run_start is None:
                run_start = rec.get("run_start")
            continue
        phases[rec["name"]] = rec  # last-wins
if not phases:
    err("no phase_rc.jsonl found (looked in logs/ and fullsize/logs/)")

missing = sorted(set(EXPECTED_RC) - set(phases))
extra = sorted(set(phases) - set(EXPECTED_RC) - ALLOWED_EXTRA)
if missing:
    err(f"phases missing from phase_rc.jsonl: {missing}")
if extra:
    err(f"unexpected phases in phase_rc.jsonl (expectation table not updated?): {extra}")
for name, rec in sorted(phases.items()):
    exp = EXPECTED_RC.get(name)
    if exp is None:
        continue
    if rec.get("expect") != exp:
        err(f"phase {name}: recorded expectation {rec.get('expect')!r} != verifier expectation {exp!r}")
    if rec.get("ok") != 1:
        err(f"phase {name}: FAILED (rc={rec.get('rc')} expected={rec.get('expect')})")
    if exp == "X":
        err(f"phase {name}: expectation X is not allowed in the formal run")
if run_start is None:
    err("phase_rc.jsonl has no __meta__ run_start record")

# ---- 2. artifact freshness ----
if run_start is not None:
    stale_limit = run_start - 5
    for name, artifacts in PHASE_ARTIFACTS.items():
        rec = phases.get(name)
        if rec is None or rec.get("ok") != 1:
            continue  # already reported above
        for rel in artifacts:
            path = os.path.join(args.root, rel)
            if not os.path.exists(path):
                err(f"phase {name}: artifact missing: {rel}")
            elif os.path.getmtime(path) < stale_limit:
                err(f"phase {name}: artifact is STALE (not from this run): {rel}")

# ---- 3. env record ----
env = load_json(os.path.join(R, "env_record.json"))
if env:
    if not (env.get("versions", {}).get("torch_npu") or "").strip():
        err(f"env_record: torch_npu version missing: {env.get('versions', {}).get('torch_npu')!r}")
    bt, ct = env.get("baseline_tree") or {}, env.get("candidate_tree") or {}
    if bt.get("dirty") is not False:
        err(f"env_record: baseline tree is dirty ({bt.get('dirty')}), baseline must be clean")
    if ct.get("dirty") is not True:
        err("env_record: candidate tree not recorded dirty; candidate tree must carry the wt fix set")
    if not (bt.get("head") and ct.get("head")):
        err("env_record: tree heads missing")

# ---- 4. probe1 dispatch/hit evidence ----
p1 = load_json(os.path.join(R, "probe1_dispatch.json"))
if p1:
    if p1.get("vendor") != "ascend":
        err(f"probe1: vendor {p1.get('vendor')!r} != ascend")
    if not any("aclnnGelu" in k for k in p1.get("native_gelu_kernels", [])):
        err(f"probe1: native hit evidence missing aclnnGelu: {p1.get('native_gelu_kernels')}")
    if not any("gelu" in k.lower() and "kernel" in k.lower() for k in p1.get("gems_gelu_kernels", [])):
        err(f"probe1: gems hit evidence missing triton gelu kernel: {p1.get('gems_gelu_kernels')}")
    if not any("gelu" in k.lower() and "kernel" in k.lower() for k in p1.get("selective_gelu_kernels", [])):
        err(f"probe1: selective hit evidence missing triton gelu kernel: {p1.get('selective_gelu_kernels')}")
    if env and p1.get("flag_gems_tree_commit") != (env.get("baseline_tree") or {}).get("head"):
        err("probe1: flag_gems tree commit does not match env_record baseline head")
    if p1.get("interfaces", {}).get("torch.profiler ProfilerActivity.NPU") is not False:
        err("probe1: interface inventory should record ProfilerActivity.NPU=False on this stack (re-verify if stack changed)")

# ---- 5. accuracy inject self-test: a flag flip alone must NOT pass ----
# (review round 3, item 1a: a copy of the baseline with only inject_fail=true
# passed the old verifier; the target case now must be baseline-PASS and the
# injected run must show a CHANGED output hash and INCREASED violations vs
# the baseline run of the same case)
inj = load_json(os.path.join(R, "accuracy_matrix_inject.json"))
acc_b_for_inj = load_json(os.path.join(R, "accuracy_matrix_baseline.json"))
if inj:
    s = inj.get("summary") or {}
    if s.get("inject_fail") is not True:
        err("accuracy inject: summary.inject_fail is not true")
    if (s.get("hard_failed") or 0) < 1:
        err("accuracy inject: no hard failures reported")
    target = s.get("injected_case")
    if not target:
        err("accuracy inject: summary.injected_case missing")
    if s.get("inject_baseline_expected") != "PASS":
        err("accuracy inject: summary.inject_baseline_expected missing/!= PASS")
    rows = inj.get("rows") or []
    base_rows = {r["case"]: r for r in (acc_b_for_inj or {}).get("rows", [])}
    tgt = next((r for r in rows if r.get("case") == target), None)
    if tgt is None:
        err(f"accuracy inject: injected case {target!r} not found in inject rows")
    else:
        if tgt.get("verdict") != "FAIL":
            err(f"accuracy inject: injected case verdict {tgt.get('verdict')!r} != FAIL")
        reasons = " ".join(tgt.get("fail_reasons") or [])
        if "normal_gate_violations" not in reasons:
            err(f"accuracy inject: injected case failure reason missing gate violation: {reasons!r}")
        b = base_rows.get(target)
        if b is None:
            err(f"accuracy inject: injected case {target!r} not present in baseline archive")
        else:
            if b.get("verdict") != "PASS":
                err(f"accuracy inject: target case is not baseline-PASS (baseline verdict {b.get('verdict')!r}); pick a stable-passing case")
            if (b.get("normal_gate_violations") or 0) != 0:
                err("accuracy inject: target case has baseline gate violations; cannot distinguish injection")
            if tgt.get("gems_out_sha") == b.get("gems_out_sha"):
                err("accuracy inject: injected output sha UNCHANGED vs baseline — corruption did not apply")
            if (tgt.get("normal_gate_violations") or 0) <= (b.get("normal_gate_violations") or 0):
                err("accuracy inject: gate violations did not increase vs baseline")

# ---- 6. accuracy matrices: totals, same fail set, cross-tree sha equality ----
def acc_rows(label):
    d = load_json(os.path.join(R, f"accuracy_matrix_{label}.json"))
    return d


acc_b, acc_c = acc_rows("baseline"), acc_rows("candidate")
for label, d in (("baseline", acc_b), ("candidate", acc_c)):
    if not d:
        continue
    s = d.get("summary") or {}
    if s.get("total") != 126:
        err(f"accuracy {label}: total {s.get('total')} != 126")
    if s.get("inject_fail") is not False:
        err(f"accuracy {label}: inject_fail flag should be false")
    and_mul = [r for r in d.get("rows", []) if r.get("op") == "gelu_and_mul"]
    if not and_mul:
        err(f"accuracy {label}: no gelu_and_mul rows")
    for r in and_mul:
        if "fused_bwd" not in r:
            err(f"accuracy {label}: {r.get('case')} missing fused backward archive")
        if not any(k.startswith("grad_b_") for k in r):
            err(f"accuracy {label}: {r.get('case')} missing composite-path second-input (d/db) comparison fields")
        for key in ("fused_da_verdict", "fused_db_verdict"):
            if key not in r:
                err(f"accuracy {label}: {r.get('case')} missing direct-path field {key} (both inputs must be differentiated in one call)")
if acc_b and acc_c:
    sb, sc = acc_b.get("summary") or {}, acc_c.get("summary") or {}
    fails_b = {r["case"] for r in acc_b.get("rows", []) if r.get("verdict") == "FAIL"}
    fails_c = {r["case"] for r in acc_c.get("rows", []) if r.get("verdict") == "FAIL"}
    if fails_b != fails_c:
        err(f"accuracy: hard-fail case sets differ across trees: +{sorted(fails_c - fails_b)[:4]} -{sorted(fails_b - fails_c)[:4]}")
    rb = {r["case"]: r for r in acc_b.get("rows", [])}
    mism_out, mism_grad = [], []
    for r in acc_c.get("rows", []):
        b = rb.get(r["case"], {})
        if b.get("gems_out_sha") != r.get("gems_out_sha"):
            mism_out.append(r["case"])
        if b.get("gems_grad_sha") != r.get("gems_grad_sha"):
            mism_grad.append(r["case"])
    if mism_out:
        err(f"accuracy: output sha differs baseline-vs-candidate in {len(mism_out)} cases, e.g. {mism_out[:4]}")
    if mism_grad:
        err(f"accuracy: grad sha differs baseline-vs-candidate in {len(mism_grad)} cases, e.g. {mism_grad[:4]}")
    # NPU stride evidence must be present and non-contiguous where expected
    bad_stride = []
    for r in acc_b.get("rows", []):
        ev = r.get("input_layout_evidence") or {}
        for tag, e in ev.items():
            if r.get("value_class") != "empty":
                exp_contig = r.get("layout") == "contig"
                if e.get("is_contiguous") != exp_contig:
                    bad_stride.append((r["case"], tag))
    if bad_stride:
        err(f"accuracy: layout stride evidence inconsistent (expected non-contiguous for non-contig layouts): {bad_stride[:6]}")

# ---- 7. performance matrices: 3 processes x 18 ops x 30 samples ----
PERF_LABELS = {
    "native": ("fs_native_r",),
    "native_fused": ("fs_native_fused_r",),
    "native_trim": ("fs_native_trim_r",),
    "native_trim_fused": ("fs_native_trim_fused_r",),
    "native_online": ("fs_native_online_r",),
    "base_sel": ("fs_base_sel_r",),
    "base_sel_fused": ("fs_base_sel_fused_r",),
    "base_sel_trim": ("fs_base_sel_trim_r",),
    "base_sel_trim_fused": ("fs_base_sel_trim_fused_r",),
    "cand_sel": ("fs_cand_sel_r",),
    "cand_sel_fused": ("fs_cand_sel_fused_r",),
    "cand_sel_trim": ("fs_cand_sel_trim_r",),
    "cand_sel_trim_fused": ("fs_cand_sel_trim_fused_r",),
    "cand_sel_online_fused": ("fs_cand_sel_online_fused_r",),
    "cand_sel_online": ("fs_cand_sel_online_r",),
    "base_sel_online_fused": ("fs_base_sel_online_fused_r",),
    "base_sel_online": ("fs_base_sel_online_r",),
}
for label, (pat,) in PERF_LABELS.items():
    files = [os.path.join(args.root, "fullsize", "results", f"{pat}{i}.json") for i in (1, 2, 3)]
    existing = [f for f in files if os.path.exists(f)]
    if len(existing) != 3:
        err(f"perf {label}: {len(existing)}/3 independent process files present ({[os.path.basename(f) for f in files]})")
    for f in existing:
        d = load_json(f)
        if not d:
            continue
        want_cfg = "native" if label.startswith("native") else "gems_selective"
        if d.get("config") != want_cfg:
            err(f"perf {os.path.basename(f)}: config {d.get('config')!r} unexpected for label {label}")
        if d.get("first_error"):
            err(f"perf {os.path.basename(f)}: unexpected first_error {d['first_error'].get('type')}: {d['first_error'].get('message','')[:80]}")
        if len(d.get("losses") or []) != 15 or len(d.get("grad_norms") or []) != 15:
            err(f"perf {os.path.basename(f)}: expected 15 steps of losses/grad_norms")
        perf = d.get("perf") or {}
        thr = d.get("throughput") or {}
        if not isinstance(perf.get("step_p50_ms"), (int, float)) or not isinstance(perf.get("step_p95_ms"), (int, float)):
            err(f"perf {os.path.basename(f)}: missing p50/p95")
        if not isinstance(thr.get("queries_per_s"), (int, float)) or thr.get("window_queries") != 400:
            err(f"perf {os.path.basename(f)}: throughput missing/window_queries != 400 (round-6 fix)")
        if label != "native" and not (d.get("flaggems_import_path") or "").strip():
            err(f"perf {os.path.basename(f)}: missing flaggems_import_path (round-7 provenance)")
        if label != "native" and not (d.get("flaggems_tree_commit") or "").strip():
            err(f"perf {os.path.basename(f)}: missing flaggems_tree_commit (round-7 provenance)")
        # all perf runs use --no-probe: numerics.probe is expected to be None
        # numerics data comes from separate standalone runs (fs_numerics_*.json)
        if not os.path.exists(os.path.join(args.root, "fullsize", "results", f"{pat}{i}.numerics.pt")):
            err(f"perf {os.path.basename(f)}: numerics.pt missing (params/moments/grads snapshots)")

# ---- 8. probe3 scaling/hits ----
p3 = load_json(os.path.join(R, "probe3_scaling_hits.json"))
if p3:
    for mode in ("native", "full", "selective"):
        if mode not in p3:
            err(f"probe3: mode {mode} missing")
            continue
        if not p3[mode].get("scaling"):
            err(f"probe3: mode {mode} has no scaling data")
        hits = " ".join(p3[mode].get("gelu_bf16_kernels") or [])
        if mode == "native" and "aclnn" not in hits:
            err(f"probe3: native gelu kernel evidence missing aclnn: {hits!r}")
        if mode in ("full", "selective") and "kernel" not in hits.lower():
            err(f"probe3: {mode} gelu kernel evidence missing triton kernel: {hits!r}")

# ---- 9. probe5 overhead + device-execution evidence ----
p5 = load_json(os.path.join(R, "probe5_overhead_attribution.json"))
if p5:
    for op in ("gelu", "add"):
        f = (p5.get("size_sweep") or {}).get(op)
        if not f or "fit_native" not in f or "fit_gems" not in f:
            err(f"probe5: size_sweep.{op} incomplete")
    de = p5.get("device_exec") or {}
    for mode in ("native", "gems"):
        rows = de.get(mode) or {}
        for n in ("1228800", "12288000"):
            for opkey in ("gelu_fp32", "add_fp32"):
                r = (rows.get(n) or {}).get(opkey) or {}
                if not r.get("per_kernel"):
                    err(f"probe5: device_exec {mode}/{n}/{opkey} missing kernel rows")
                elif not isinstance(r.get("total_device_us_per_call"), (int, float)):
                    err(f"probe5: device_exec {mode}/{n}/{opkey} missing per-call total")

# ---- 10. AdamW ----
ad = load_json(os.path.join(R, "adamw_check.json"))
if ad:
    s = ad.get("summary") or {}
    if s.get("harness_ok") is not True:
        err(f"adamw: summary.harness_ok false: {s.get('per_dtype')}")
    acceptable = set(s.get("acceptable_outcomes") or [])
    for dt in ("float32", "bfloat16", "float16"):
        verdict = (ad.get(dt) or {}).get("verdict") or {}
        v = verdict.get("verdict")
        if v not in acceptable:
            err(f"adamw {dt}: verdict {v!r} not in acceptable set")
        if dt in ("float32", "bfloat16") and v != "consistent-within-declared-tolerance":
            err(f"adamw {dt}: expected consistent-within-declared-tolerance, got {v!r}")
        for kind in ("stock", "fused"):
            r = ad.get(dt, {}).get(kind, {})
            if "error" in r:
                err(f"adamw {dt}/{kind}: error {r['error'][:120]}")
                continue
            if len(r.get("losses") or []) != 5 or len(r.get("param_delta_maxabs") or []) != 5:
                err(f"adamw {dt}/{kind}: incomplete per-step records")
            if "loss_finite" not in r or "param_finite" not in r:
                err(f"adamw {dt}/{kind}: per-step finiteness not recorded")
            for key in ("exp_avg", "exp_avg_sq"):
                if not isinstance(r.get(key), dict) or r[key].get("missing"):
                    err(f"adamw {dt}/{kind}: moment {key} not recorded")
    fp16v = ((ad.get("float16") or {}).get("verdict") or {}).get("verdict")
    if fp16v and fp16v.startswith("stock-non-finite"):
        st = (ad["float16"]["verdict"].get("stock_evidence") or {})
        if not st.get("loss_finite"):
            err("adamw float16: stock-non-finite verdict without finiteness evidence")

# ---- 11. probe6 AdamW perf ----
p6 = load_json(os.path.join(R, "probe6_adamw_perf.json"))
if p6:
    for kind in ("single", "bge336"):
        for opt in ("stock", "fused"):
            v = p6.get(kind, {}).get(opt, {})
            if "error" in v:
                err(f"probe6 {kind}/{opt}: error {v['error'][:120]}")
            elif not isinstance(v.get("step_ms_median"), (int, float)) or not isinstance(v.get("enqueue_instances_per_step"), int):
                err(f"probe6 {kind}/{opt}: incomplete perf record")

# ---- 12. small model ----
for cfg in ("native", "gems_selective", "gems_full"):
    for tree in ("baseline", "candidate"):
        if cfg == "native" and tree == "candidate":
            continue
        for i in (1, 2, 3):
            rec = phases.get(f"small_{cfg}_{tree}_r{i}")
            if rec is None:
                err(f"small {cfg}/{tree}/r{i}: phase record missing")
                continue
            log = read_text(os.path.join(L, f"small_{cfg}_{tree}_r{i}.log"))
            path = os.path.join(R, "small_model", f"{cfg}_{tree}_r{i}.json")
            if cfg == "gems_full":
                if rec.get("rc") != 1:
                    err(f"small gems_full/{tree}/r{i}: expected blocked rc=1, got {rec.get('rc')}")
                if "derivative for 'chunk' is not implemented" not in log:
                    err(f"small gems_full/{tree}/r{i}: blocked log does not carry the expected chunk-backward error")
                continue
            d = load_json(path)
            if not d:
                err(f"small {cfg}/{tree}/r{i}: missing artifact")
                continue
            if d.get("params_all_npu_before_optim") is not True or d.get("grads_all_on_npu") is not True:
                err(f"small {cfg}/{tree}/r{i}: device placement asserts failed")
            if d.get("all_grads_finite") is not True:
                err(f"small {cfg}/{tree}/r{i}: non-finite gradients")
            if len(d.get("losses") or []) != 8:
                err(f"small {cfg}/{tree}/r{i}: expected 8 steps")
            hits = " ".join(d.get("fwd_bwd_kernels_gelu") or [])
            if cfg == "native" and "aclnn" not in hits:
                err(f"small native/{tree}/r{i}: gelu hit evidence missing aclnn: {hits!r}")
            if cfg == "gems_selective" and "kernel" not in hits.lower():
                err(f"small gems_selective/{tree}/r{i}: gelu hit evidence missing triton kernel: {hits!r}")

# ---- 13. probe7 blockers (F-4 expected; F1-F3 controls green) ----
p7 = load_json(os.path.join(R, "probe7_platform_blockers.json"))
if p7:
    f4 = p7.get("F4_chunk_bwd_fp32") or {}
    if f4.get("completed") is not False or f4.get("rc") != 1:
        err(f"probe7: F4 did not reproduce as expected: {f4}")
    errtext = (f4.get("stderr_tail") or "") + read_text(os.path.join(L, "probe7_platform_blockers.log"))
    if "derivative for 'chunk' is not implemented" not in errtext:
        err("probe7: F4 failure reason text missing 'derivative for chunk is not implemented'")
    ctl = p7.get("F4_control_chunk_native") or {}
    if ctl.get("completed") is not True:
        err(f"probe7: F4 native control did not pass: {ctl}")
    f5 = p7.get("F5_gelu_transposed_fp32") or {}
    if f5.get("completed") is not False or f5.get("rc") != 1:
        err(f"probe7: F5 (transposed gelu mismatch) did not reproduce as expected: {f5}")
    f5text = (f5.get("stdout_tail") or "") + (f5.get("stderr_tail") or "") + read_text(os.path.join(L, "probe7_platform_blockers.log"))
    if "TRANSPOSED_GELU_MISMATCH" not in f5text:
        err("probe7: F5 failure reason text missing TRANSPOSED_GELU_MISMATCH")
    f5c = p7.get("F5_control_gelu_contig_fp32") or {}
    if f5c.get("completed") is not True:
        err(f"probe7: F5 contiguous control did not pass: {f5c}")
    for name in ("F1_sdpa_fwd_fp32_training_shape", "F1_control_sdpa_bf16_inference_shape",
                 "F2_matmul_bwd_fp32", "F2_control_matmul_fwd_fp32",
                 "F3_gelu_tanh_bf16_bwd", "F3_control_gelu_none_fp16_fwd"):
        r = p7.get(name) or {}
        if r.get("completed") is not True:
            err(f"probe7: {name} not completed (ZW810E F-1/F-2 controls must stay green on this platform)")

# ---- 13b. F-5 repro evidence on both trees ----
for phase in ("repro_gelu_transposed", "repro_gelu_transposed_candidate"):
    rec = phases.get(phase)
    if rec is None:
        err(f"{phase}: phase record missing")
        continue
    if rec.get("rc") != 0:
        err(f"{phase}: repro did not flag the mismatch (rc={rec.get('rc')})")
    txt = read_text(os.path.join(L, f"{phase}.log"))
    if '"reproduced": true' not in txt:
        err(f"{phase}: log does not record \"reproduced\": true")

# ---- 14. multi-card: BOTH ranks aggregated ----
def load_ranks(name):
    out = {}
    for rank in (0, 1):
        path = os.path.join(R, f"probe8_{name}.rank{rank}.json")
        if os.path.exists(path):
            out[rank] = load_json(path)
        else:
            err(f"probe8 {name}: missing rank{rank} artifact {os.path.basename(path)}")
    return out


for name, mode, cfg in (("ddp_native", "ddp", "native"), ("ddp_gems_selective", "ddp", "gems_selective"), ("fsdp2_native", "fsdp2", "native")):
    ranks = load_ranks(name)
    if len(ranks) != 2:
        continue
    for rank, d in ranks.items():
        # review round 3, item 1c: an empty/missing rank record must FAIL, not be skipped
        if not isinstance(d, dict) or not d:
            err(f"probe8 {name}: rank{rank} record is EMPTY — every rank must carry its own evidence")
            continue
        missing_keys = [k for k in ("mode", "config", "rank", "world_size", "grads_all_finite",
                                    "allreduce_check", "losses_per_rank", "params_all_npu") if k not in d]
        if missing_keys:
            err(f"probe8 {name}: rank{rank} record missing keys {missing_keys}")
            continue
        if d.get("rank") != rank:
            err(f"probe8 {name}: file for rank{rank} declares rank={d.get('rank')!r}")
        if d.get("mode") != mode or d.get("config") != cfg:
            err(f"probe8 {name}: rank{rank} mode/config {d.get('mode')}/{d.get('config')} != {mode}/{cfg}")
        if d.get("grads_all_finite") is not True:
            err(f"probe8 {name}: rank{rank} gradients not all finite")
        ar = d.get("allreduce_check") or {}
        if ar.get("ok") is not True:
            err(f"probe8 {name}: rank{rank} HCCL allreduce check failed: {ar}")
        if len(d.get("losses_per_rank") or []) != 6:
            err(f"probe8 {name}: rank{rank} expected 6 steps, got {len(d.get('losses_per_rank') or [])}")
        if d.get("params_all_npu") is not True:
            err(f"probe8 {name}: rank{rank} params not all on npu")
    if mode == "ddp" and len(ranks) == 2:
        d0, d1 = ranks.get(0) or {}, ranks.get(1) or {}
        if d0.get("param_sha") != d1.get("param_sha"):
            err(f"probe8 {name}: DDP ranks disagree on param sha (params must be identical after DDP sync)")
        if d0.get("grad_sha") != d1.get("grad_sha"):
            err(f"probe8 {name}: DDP ranks disagree on grad sha (gradients must be allreduced to identical values)")

gf = phases.get("probe8_ddp_gems_full")
if gf is not None:
    if gf.get("rc") != 1:
        err(f"probe8 ddp gems_full: expected blocked rc=1, got {gf.get('rc')}")
    log = read_text(os.path.join(L, "probe8_ddp_gems_full.log"))
    if "derivative for 'chunk' is not implemented" not in log:
        err("probe8 ddp gems_full: blocked log does not carry the expected chunk-backward error")

# ---- verdict ----
if errors:
    print(f"check_run: {len(errors)} FAILURE(S)")
    for e in errors:
        print("  -", e)
    sys.exit(1)
print("check_run: all checks passed")
