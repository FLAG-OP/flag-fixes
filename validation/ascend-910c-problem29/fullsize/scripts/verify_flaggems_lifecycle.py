"""FlagGems lifecycle verification for the 910C selective-registration baseline
(issue #4 closing item: 安装、启用、回退、禁用 FlagGems 的验证记录).

Phases (each `--phase` runs standalone; `--phase all` orchestrates subprocesses,
merges results into results/flaggems_lifecycle.json, and EXITS NON-ZERO if any
check fails — round-28 fix; previously exit code was always 0):

  enabled   — module-level only_enable(["mul"]): mul.Tensor must dispatch to the
              FlagGems triton kernel (Enqueue@mul_*_kernel, no Enqueue@aclnnMul)
  fallback  — scoped `use_gems(include=["mul"])`: INSIDE the context mul hits
              triton; AFTER exit (lib._destroy()) mul falls back to aclnn native
  disabled  — never registered: mul stays aclnn native

Offline selftest (--phase selftest, no NPU): feeds synthetic result dicts to
the shared validator covering all-pass / enable-miss / fallback-leak / missing-
field scenarios and asserts the exit-code semantics and missing-field naming.

Run: ASCEND_RT_VISIBLE_DEVICES=2 PYTHONPATH=/root/FlagGems/src \
     python3 scripts/verify_flaggems_lifecycle.py --phase all
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

# nested-field contract: every listed field must EXIST and be a real bool
# (round-29 fix: missing inner values previously slipped through as "not hit"
# via `not ...get()`, and a null section raised AttributeError)
BOOL_FIELDS = {
    "enabled": ["mul_triton_hit", "mul_aclnn_hit"],
    "fallback.inside": ["mul_triton_hit"],
    "fallback.after": ["mul_aclnn_hit", "mul_triton_hit"],
    "disabled": ["mul_triton_hit", "mul_aclnn_hit"],
}
REQUIRED_SECTIONS = {
    "enabled": None,
    "fallback": None,
    "fallback.inside": "fallback",
    "fallback.after": "fallback",
    "disabled": None,
    "install": ["flaggems_version", "tree_commit", "method"],
}

_MISSING = object()


def _resolve(results, dotted):
    cur = results
    for part in dotted.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return _MISSING
        cur = cur[part]
    return cur


def validate(results):
    """Pure validator (CPU-only, offline-testable). Never raises on bad input.

    Returns (checks, problems, all_pass): problems are {"path", "reason"}
    entries preserving the FULL field path; all_pass is False when any check
    fails OR any structural problem exists. Callers must exit non-zero in that
    case and report the paths.
    """
    problems = []
    for sec, sub in REQUIRED_SECTIONS.items():
        v = _resolve(results, sec)
        if v is _MISSING:
            problems.append({"path": sec, "reason": "missing-section"})
            continue
        if not isinstance(v, dict):
            problems.append({"path": sec, "reason": f"not-an-object ({type(v).__name__})"})
            continue
        if sec == "install":
            for f in sub:
                fv = _resolve(results, f"{sec}.{f}")
                if fv is _MISSING:
                    problems.append({"path": f"{sec}.{f}", "reason": "missing-field"})
                elif not isinstance(fv, str) or not fv:
                    problems.append({"path": f"{sec}.{f}", "reason": f"not-a-nonempty-string ({type(fv).__name__})"})
    for dotted, fields in BOOL_FIELDS.items():
        if _resolve(results, dotted) is not _MISSING and not isinstance(_resolve(results, dotted), dict):
            continue  # section-level problem already recorded
        for f in fields:
            fv = _resolve(results, f"{dotted}.{f}")
            if fv is _MISSING:
                problems.append({"path": f"{dotted}.{f}", "reason": "missing-field"})
            elif not isinstance(fv, bool):
                problems.append({"path": f"{dotted}.{f}", "reason": f"not-a-bool ({type(fv).__name__})"})

    def _b(dotted):
        v = _resolve(results, dotted)
        return v if isinstance(v, bool) else False

    checks = {
        "enabled_mul_triton_hit": _b("enabled.mul_triton_hit"),
        "enabled_mul_not_aclnn": not _b("enabled.mul_aclnn_hit"),
        "fallback_inside_triton_hit": _b("fallback.inside.mul_triton_hit"),
        "fallback_after_aclnn_restored": _b("fallback.after.mul_aclnn_hit") and not _b("fallback.after.mul_triton_hit"),
        "disabled_aclnn_only": _b("disabled.mul_aclnn_hit") and not _b("disabled.mul_triton_hit"),
    }
    all_pass = all(checks.values()) and not problems
    return checks, problems, all_pass


def _probe(tag):
    import torch  # noqa: F401

    import torch_npu  # noqa: F401

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "scripts"))
    import npuprof

    a = torch.randn(1024, 1024, device="npu", dtype=torch.bfloat16)
    b = torch.randn(1024, 1024, device="npu", dtype=torch.bfloat16)
    ks = npuprof.profile_kernels(lambda: (a * b, a + b), iters=1, warmup=1)
    return {
        "tag": tag,
        "mul_enqueue": sorted({n for n in ks["enqueue_names"] if "mul" in n.lower()}),
        "add_enqueue": sorted({n for n in ks["enqueue_names"] if "add" in n.lower()}),
        "mul_triton_hit": any("kernel" in n.lower() and "aclnn" not in n.lower()
                              for n in ks["enqueue_names"] if "mul" in n.lower()),
        "mul_aclnn_hit": any(n.startswith("Enqueue@aclnn") and "mul" in n.lower()
                             for n in ks["enqueue_names"]),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True, choices=["enabled", "fallback", "disabled", "all", "selftest"])
    ap.add_argument("--out", default="results/flaggems_lifecycle.json")
    args = ap.parse_args()

    if args.phase == "selftest":
        # offline regression of the validator + exit-code semantics (no NPU)
        base = {"enabled": {"mul_triton_hit": True, "mul_aclnn_hit": False},
                "fallback": {"inside": {"mul_triton_hit": True}, "after": {"mul_aclnn_hit": True, "mul_triton_hit": False}},
                "disabled": {"mul_triton_hit": False, "mul_aclnn_hit": True},
                "install": {"flaggems_version": "x", "tree_commit": "y", "method": "PYTHONPATH source import"}}
        base = {"enabled": {"mul_triton_hit": True, "mul_aclnn_hit": False},
                "fallback": {"inside": {"mul_triton_hit": True}, "after": {"mul_aclnn_hit": True, "mul_triton_hit": False}},
                "disabled": {"mul_triton_hit": False, "mul_aclnn_hit": True},
                "install": {"flaggems_version": "x", "tree_commit": "y", "method": "PYTHONPATH source import"}}

        def _del(d, path):
            cur = d
            parts = path.split(".")
            for part in parts[:-1]:
                cur = cur[part]
            del cur[parts[-1]]
            return d

        # reviewer repro: archived JSON minus one nested bool must FAIL
        arch = json.loads(json.dumps(base))
        _del(arch, "fallback.after.mul_triton_hit")
        # reviewer repro: null section must FAIL (previously AttributeError)
        nullsec = json.loads(json.dumps(base))
        nullsec["fallback"]["after"] = None
        scenarios = {
            "all_pass": (dict(base), 0, []),
            "enable_miss": ({**base, "enabled": {"mul_triton_hit": False, "mul_aclnn_hit": False}}, 1,
                            [{"path": "checks", "reason": "failed-check:enabled_mul_triton_hit"}]),
            "fallback_leak": ({**base, "fallback": {"inside": {"mul_triton_hit": True},
                                                    "after": {"mul_aclnn_hit": False, "mul_triton_hit": True}}}, 1,
                              [{"path": "checks", "reason": "failed-check:fallback_after_aclnn_restored"}]),
            "missing_inner_field": (_del(json.loads(json.dumps(base)), "fallback.after.mul_triton_hit"), 1,
                                    [{"path": "fallback.after.mul_triton_hit", "reason": "missing-field"}]),
            "null_section": (nullsec, 1,
                             [{"path": "fallback.after", "reason": "not-an-object (NoneType)"}]),
            "wrong_type": ({**base, "enabled": {"mul_triton_hit": "yes", "mul_aclnn_hit": False}}, 1,
                           [{"path": "enabled.mul_triton_hit", "reason": "not-a-bool (str)"}]),
        }
        ok = True
        for name, (results, want_code, want_problems) in scenarios.items():
            checks, problems, all_pass = validate(results)
            if not all_pass and not problems:
                problems = [{"path": "checks", "reason": "failed-check:" +
                            ",".join(k for k, v in checks.items() if not v)}]
            got_code = 0 if all_pass else 1
            problem_ok = problems == want_problems
            verdict = "PASS" if (got_code == want_code and problem_ok and all_pass == (want_code == 0)) else "FAIL"
            if verdict == "FAIL":
                ok = False
            print(f"selftest {name}: exit={got_code} (want {want_code}) problems={json.dumps(problems)} -> {verdict}")
        print(f"selftest {'ALL PASS' if ok else 'FAILED'}")
        sys.exit(0 if ok else 1)

    if args.phase == "all":
        results = {}
        for ph in ("enabled", "fallback", "disabled"):
            r = subprocess.run(
                [sys.executable, str(Path(__file__).resolve()), "--phase", ph],
                capture_output=True, text=True, check=True)
            results[ph] = json.loads(r.stdout.strip().splitlines()[-1])
        import flag_gems
        tree = str(Path(flag_gems.__file__).resolve().parents[2])
        commit = (subprocess.run(["git", "-C", tree, "rev-parse", "HEAD"],
                                 capture_output=True, text=True).stdout or "").strip()
        results["install"] = {
            "method": "PYTHONPATH source import verification (no pip install)",
            "flaggems_version": flag_gems.__version__,
            "import_path": flag_gems.__file__,
            "tree_commit": commit,
        }
        checks, missing, all_pass = validate(results)
        results["checks"] = checks
        results["missing_fields"] = missing
        results["all_checks_pass"] = all_pass
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(results, indent=1))
        print(json.dumps({"checks": checks, "missing_fields": missing, "all_checks_pass": all_pass}, indent=1))
        sys.exit(0 if all_pass else 1)

    # single device phases
    import torch
    import torch_npu  # noqa: F401

    torch.npu.set_device("npu")
    if args.phase == "enabled":
        import flag_gems
        flag_gems.only_enable(include=["mul"])
        out = _probe("enabled")
    elif args.phase == "fallback":
        import flag_gems
        with flag_gems.use_gems(include=["mul"]):
            torch.npu.synchronize()
            out = {"inside": _probe("inside_use_gems")}
        torch.npu.synchronize()
        out["after"] = _probe("after_exit")
    else:  # disabled
        out = _probe("disabled")
    print(json.dumps(out))


if __name__ == "__main__":
    main()
