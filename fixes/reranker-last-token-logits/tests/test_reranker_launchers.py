#!/usr/bin/env python3
"""Launcher self-test: what the two launchers rely on, checked on the CPU.

The two launchers (``e2e_reranker_train.py``, ``test_reranker_fsdp2_step.py``) share
``_torchrun_job.py`` and are run by ``flag-fixes verify``.  This script exercises those pieces
on their own, in six parts (``--parts`` selects them, default all):

1. visible-devices -- ``limit_visible_devices`` with the default visibility, an explicit CUDA
   list (kept, cut to the rank count, XPU already set) and an XPU-only list.

2. e2e-paths -- ``e2e_reranker_train.prepare`` is called from one directory with relative
   ``--model`` / ``--data`` / ``--out`` (command line and environment defaults).  The worker
   is started in ``tests/``, so every path that goes into the config has to be absolute and
   readable from there, and the config has to be in the directory the caller named.

3. cleanup-scope -- two torchrun jobs started from one worker script path, the situation of a
   baseline and a patched run going in parallel from one checkout:

       hang    ``--nproc`` ranks that record their pid, start one child each and never
               return; the job hits the launcher timeout (``--hang-timeout``)
       normal  ``--nproc`` ranks that record their pid, sleep ``--hang-timeout`` +
               ``--margin`` seconds and exit 0 (``--control hang``: never return instead)

   Passing means: the hang ranks and their children are all gone when the hang launcher
   returns, no normal rank was signalled, and the normal job exits 0 with every rank having
   started before and finished after the hang job's timeout.

   ``--cleanup legacy`` starts the same two jobs with the cleanup the launchers had before
   (``pkill -KILL -f <worker script>``).  It is expected to FAIL: the normal job's ranks are
   killed by the hang job's cleanup.  It signals by script path, so run it only when nothing
   else from this checkout is running.

4. verify-budget -- ``flag-fixes verify`` kills a command when its budget ends, and a launcher
   killed that way cannot end the job it started.  verify passes the budget in
   ``FLAG_FIXES_COMMAND_TIMEOUT`` and ``run_job`` keeps its timeout inside it.  Checked from
   the real entry (``flag_fixes.cli.main``) with a short ``--timeout`` (``--verify-budget``) on
   a temporary fix whose declared command is a stand-in launcher (``_verify_budget_entry.py``:
   the real ``run_job``, a torchrun job that never returns, ``--timeout 600``).  Passing
   means: verify reports the command as failed because the launcher's own timeout fired --
   not because verify killed it -- no process of that job is left when verify returns, and a
   control job started alongside is untouched and exits normally.
   ``--budget ignored`` makes the stand-in ignore the budget, as the launchers did before
   they read it.  Expected to FAIL.

5. probe-deadline -- the real launchers' device probe under the real verify entry.  A copy of
   each launcher is the command of a temporary fix, with a stub ``torch`` whose
   ``cuda.is_available()`` never returns first on PYTHONPATH.  With a budget too short to hold
   a run (30 s) the launcher has to exit before it starts a probe.  With 70 s it starts the
   probe, the probe hangs, and the launcher has to end and reap it before its deadline.
   Read off the verify record: whether a probe was started (the launcher prints its pid), the
   command's exit code, that verify got back before the budget, and -- by pid and by
   environment -- that no probe is left when verify returns.

6. self-under-budget -- this script itself as a verify command, with a shortened budget and a
   control job that hangs (``--parts cleanup-scope --control hang``).  It has to report the
   failure inside the budget, leave no process of its own jobs when verify returns, and leave
   an independent job started alongside untouched.

One deadline holds for the whole script.  Under ``flag-fixes verify`` it keeps the budget, and
every stage, job and thread wait is bounded by what is left of it (minus the cleanup reserve);
a stage that cannot fit in what is left is not started and reported as such.  Nothing is
waited for past the deadline, and every job the script started is swept by its job id at the
end, whatever the outcome.

Exit 0  every check passes
Exit 1  a check failed (the expected outcome with ``--cleanup legacy`` or ``--budget ignored``)
Exit 2  precondition missing, or stages did not fit in verify's budget -- SKIP
"""
from __future__ import annotations

import argparse
import contextlib
import importlib.util
import io
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
STARTED = time.time()  # the clock for flag-fixes verify's time budget starts here
sys.path.insert(0, str(HERE))
from _torchrun_job import (  # noqa: E402
    BUDGET_ENV, DEVICE_PROBE, JOB_ID_ENV, RESERVE_S, job_processes, limit_visible_devices, new_job_id,
    processes_with, run_job, terminate_job, time_left,
)

EXIT_PASS, EXIT_FAIL, EXIT_SKIP = 0, 1, 2
WORKER = HERE / "_launcher_worker.py"
PARTS = ("visible-devices", "e2e-paths", "cleanup-scope", "verify-budget", "probe-deadline", "self-under-budget")
NEEDS_FLAG_FIXES = ("verify-budget", "probe-deadline", "self-under-budget")
# what a stage keeps after its jobs for reading the records and reporting
STAGE_RESERVE_S = 10.0
# kept after a nested verify returns: it returns by its budget at the latest
NESTED_RESERVE_S = 10.0
# torchrun needs about two seconds to start the ranks; a shorter hang proves nothing
MIN_HANG_S = 5.0
# part 4: the stand-in's run must leave this much after start-up and the cleanup reserve
MIN_RUN_S = 8.0
# part 6: the nested copy of this script runs the hang job with these and a hanging control job
SELF_HANG_S, SELF_MARGIN_S = 15.0, 5.0
VISIBLE_CASES = [
    # name, environment given to the launcher, ranks, expected environment afterwards
    ("default_visibility_two_ranks", {}, 2, {}),
    ("default_visibility_single_rank", {}, 1, {}),
    ("explicit_two_cards_two_ranks", {"CUDA_VISIBLE_DEVICES": "1,2"}, 2,
     {"CUDA_VISIBLE_DEVICES": "1,2", "XPU_VISIBLE_DEVICES": "1,2"}),
    ("explicit_three_cards_two_ranks_cut_to_two", {"CUDA_VISIBLE_DEVICES": "1,2,3"}, 2,
     {"CUDA_VISIBLE_DEVICES": "1,2", "XPU_VISIBLE_DEVICES": "1,2"}),
    ("explicit_two_cards_single_rank_kept", {"CUDA_VISIBLE_DEVICES": "1,2"}, 1,
     {"CUDA_VISIBLE_DEVICES": "1,2", "XPU_VISIBLE_DEVICES": "1,2"}),
    ("explicit_list_with_xpu_already_set", {"CUDA_VISIBLE_DEVICES": "1,2", "XPU_VISIBLE_DEVICES": "5"}, 2,
     {"CUDA_VISIBLE_DEVICES": "1,2", "XPU_VISIBLE_DEVICES": "5"}),
    ("xpu_list_only", {"XPU_VISIBLE_DEVICES": "1,2"}, 2, {"XPU_VISIBLE_DEVICES": "1,2"}),
]
# A torch that answers only the device probe -- by never answering.  The FSDP2 launcher
# imports torch.distributed._composable.fsdp before it probes, so those exist as empty shells.
STUB_TORCH = '''"""A torch that answers only the device probe -- by never answering."""
import time


class _Cuda:
    @staticmethod
    def is_available():
        time.sleep(86400)


cuda = _Cuda()
'''
STUB_SUBMODULES = {
    "torch/distributed/__init__.py": "",
    "torch/distributed/_composable/__init__.py": "",
    "torch/distributed/_composable/fsdp/__init__.py": (
        "def fully_shard(*args, **kwargs):\n    raise RuntimeError(\"stub torch: no FSDP\")\n"),
}


def find_repo():
    """The flag-fixes checkout this script's flag_fixes and catalog come from."""
    given = os.environ.get("FLAG_FIXES_ROOT")
    if given:
        return Path(given).resolve()
    for candidate in (HERE, *HERE.parents):
        if (candidate / "catalog/schemas/fix.schema.json").is_file():
            return candidate
    return None


REPO = find_repo()


def remaining():
    """Seconds until this script's own deadline (verify's budget minus the cleanup reserve); None without one."""
    return time_left(STARTED)


def torchrun_command(mode: str, nproc: int, stamps: Path, seconds: float | None = None) -> list[str]:
    command = [sys.executable, "-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={nproc}",
               str(WORKER), "--mode", mode, "--stamps", str(stamps)]
    if seconds is not None:
        command += ["--seconds", str(seconds)]
    return command


def read_stamps(directory: Path, kind: str, nproc: int) -> list[dict | None]:
    """Per-rank ``start`` / ``done`` records; ``None`` for a rank that did not write one."""
    rows = []
    for rank in range(nproc):
        path = directory / f"rank{rank}.{kind}"
        rows.append(json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None)
    return rows


def pid_alive(pid: int) -> bool:
    return Path(f"/proc/{pid}").exists()


def wait_until_gone(job_id: str, pids: set[int], limit: float = 10.0) -> list[dict]:
    """Wait up to ``limit`` seconds for ``pids`` to leave the job, then return what is left."""
    deadline = time.monotonic() + limit
    while True:
        left = job_processes(job_id)
        if not (pids & {item["pid"] for item in left}) or time.monotonic() >= deadline:
            return left
        time.sleep(0.2)


def wait_for(thread: threading.Thread, extra: float = 30.0) -> bool:
    """Join a thread, never past this script's deadline plus the cleanup a job may still need."""
    left = remaining()
    thread.join(timeout=None if left is None else max(0.0, left + extra))
    return not thread.is_alive()


def mini_fix(room: Path, ident: str, scripts: dict[str, str], command: dict) -> tuple[Path, Path]:
    """A temporary flag-fixes checkout holding one local fix whose only command is ``command``.

    ``scripts`` maps a name under the fix's ``tests/`` to a file of this directory, copied
    unchanged.  Returns ``(root, target)`` for ``flag_fixes.cli.main``.
    """
    import yaml

    from flag_fixes import catalog

    root = room / "manager"
    source = root / "fixes" / ident
    (source / "tests").mkdir(parents=True)
    (root / "catalog/fixes").mkdir(parents=True)
    shutil.copytree(REPO / "catalog/schemas", root / "catalog/schemas")
    for name, origin in scripts.items():
        shutil.copyfile(HERE / origin, source / "tests" / name)
    target = room / "target"
    (target / "pkg").mkdir(parents=True)
    (target / "pkg/fixed.py").write_text("fixed\n", encoding="utf-8")
    manifest = yaml.safe_load((REPO / "templates/fix/fix.yaml").read_text())
    manifest.update(id=ident, title=ident)
    manifest["source"]["path"] = f"fixes/{ident}"
    manifest["targets"] = [{"path": "pkg/fixed.py", "before_sha256": "0" * 64,
                            "after_sha256": catalog.sha256(target / "pkg/fixed.py")}]
    manifest["validation"]["commands"] = [command]
    (source / "fix.yaml").write_text(yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8")
    return root, target


def run_verify(root: Path, target: Path, ident: str, budget: float) -> tuple[int | None, dict, float]:
    """``flag-fixes verify`` through its real entry on a temporary fix: exit code, report, seconds."""
    from flag_fixes import cli

    buffer = io.StringIO()
    started = time.time()
    with contextlib.redirect_stdout(buffer):
        code = cli.main(["--root", str(root), "verify", ident, "--target", str(target),
                         "--python", sys.executable, "--timeout", str(int(budget))])
    elapsed = time.time() - started
    try:
        report = json.loads(buffer.getvalue())
    except ValueError:
        report = {"unparsed": buffer.getvalue()[-2000:]}
    return code, report, elapsed


def command_record(report: dict) -> dict:
    return report["results"][0] if isinstance(report.get("results"), list) and report["results"] else {}


def result_json_of(entry: dict, prefix: str = "RESULT_JSON ") -> dict:
    for line in (entry.get("stdout") or "").splitlines():
        if line.startswith(prefix):
            try:
                return json.loads(line[len(prefix):])
            except ValueError:
                return {}
    return {}


def run_legacy_job(command: list[str], env: dict, log_path: Path, timeout: float, job_id: str) -> dict:
    """The launch path as it was before the fix, cleanup by entry-point name included.

    The line after the group kill is the cleanup the launchers had (E2E and FSDP2 entry
    alike): remove the workers by the path of their entry script.  The wait is still bounded
    by this script's deadline, so that the emulation cannot outlive verify either.
    """
    left = remaining()
    if left is not None:
        timeout = min(timeout, left)
    if timeout <= 0:
        return {"job_id": job_id, "launched": False, "timed_out": False, "cleanup": None, "returncode": None}
    env = dict(env)
    env[JOB_ID_ENV] = job_id
    result = {"job_id": job_id, "launched": True, "started_at": time.time(), "timed_out": False, "cleanup": None}
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=env, cwd=str(HERE),
                                   start_new_session=True)
        try:
            result["returncode"] = process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            result["timed_out"] = True
            os.killpg(process.pid, signal.SIGKILL)
            result["returncode"] = process.wait()
            subprocess.run(["pkill", "-KILL", "-f", str(WORKER)], capture_output=True)
            result["cleanup"] = {"mode": "legacy", "command": f"pkill -KILL -f {WORKER}", "signalled": None}
    result["elapsed_s"] = round(time.time() - result["started_at"], 1)
    return result


def visible_devices(record) -> None:
    """1. Pure function, no process started."""
    for name, given_env, nproc, expected in VISIBLE_CASES:
        env = dict(given_env)
        mapping = limit_visible_devices(env, nproc)
        record(f"visible_devices:{name}", env == expected, given=given_env, expected=expected, actual=env,
               action=mapping["action"])


def e2e_paths(record, workdir: Path) -> None:
    """2. Relative --model / --data / --out given from one directory, read back from the worker's directory."""
    import yaml

    import e2e_reranker_train as e2e

    caller = workdir / "caller"
    (caller / "model").mkdir(parents=True)
    (caller / "model" / "config.json").write_text("{}", encoding="utf-8")
    (caller / "data").mkdir()
    (caller / "data" / "train.parquet").write_bytes(b"")
    cases = [
        ("cli_arguments", {}, ["--model", "model", "--data", "data", "--out", "out"], caller / "out"),
        ("environment_defaults", {"RERANKER_MODEL": "model", "RERANKER_DATA": "data", "RERANKER_E2E_OUT": "runs"},
         [], caller / "runs"),
    ]
    saved = {key: os.environ.get(key) for _, env, _, _ in cases for key in env}
    previous = os.getcwd()
    try:
        os.chdir(caller)
        for name, env, argv, named_out in cases:
            for key, value in env.items():
                os.environ[key] = value
            try:
                args = e2e.parse_args(argv)
                prepared = e2e.prepare(args)
            finally:
                for key in env:
                    os.environ.pop(key, None)
            if not isinstance(prepared, tuple):
                record(f"e2e_paths:{name}", False, reason=prepared)
                continue
            out, config_path, config = prepared
            train = config["train"]
            paths = {"model": train["model"]["model_path"], "data": train["data"]["path"],
                     "validation": train["data"]["validation_path"], "test": train["data"]["test_path"],
                     "output_dir": train["output_dir"]}
            # absolute, all inside the directory the caller was in, config inside the named output directory
            absolute_and_named = (
                all(Path(p).is_absolute() and Path(p).resolve().is_relative_to(caller.resolve())
                    for p in paths.values())
                and config_path.resolve().is_relative_to(named_out.resolve()) and out == args.out)
            # the worker is started with cwd=tests/: everything must be readable from there
            os.chdir(e2e.HERE)
            try:
                readable = (yaml.safe_load(config_path.read_text(encoding="utf-8")) == config
                            and (Path(paths["model"]) / "config.json").is_file()
                            and bool(list(Path(paths["data"]).glob("*.parquet")))
                            and Path(paths["output_dir"]).is_dir())
            finally:
                os.chdir(caller)
            record(f"e2e_paths:{name}", absolute_and_named and readable, given=dict(env, argv=argv),
                   paths=paths, config=str(config_path), absolute_and_in_named_directory=absolute_and_named,
                   readable_from_worker_directory=readable)
        reason = e2e.prepare(e2e.parse_args(["--model", "no-such-model", "--data", "data", "--out", "out"]))
        record("e2e_paths:missing_input_is_a_precondition", isinstance(reason, str) and "checkpoint" in reason,
               reason=reason)
    finally:
        os.chdir(previous)
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def cleanup_scope(record, args, base_env: dict, stamps: dict, logs: dict, jobs: dict) -> dict:
    """3. Two jobs from one worker script path; the hang job's timeout cleanup must touch only its own job."""
    if not fits(record, "cleanup_scope", MIN_HANG_S + args.margin + STAGE_RESERVE_S):
        return {}
    left = remaining()
    hang_timeout = args.hang_timeout if left is None else min(args.hang_timeout, left - args.margin - STAGE_RESERVE_S)
    sleep_seconds = hang_timeout + args.margin
    ids = {"hang": f"selftest-hang-{new_job_id()}", "normal": f"selftest-normal-{new_job_id()}"}
    jobs.update(ids)
    commands = {"hang": torchrun_command("hang", args.nproc, stamps["hang"]),
                "normal": torchrun_command(args.control, args.nproc, stamps["normal"], sleep_seconds)}
    timeouts = {"hang": hang_timeout, "normal": sleep_seconds + 600}
    started: dict = {}

    def launch(key: str) -> None:
        try:
            if args.cleanup == "scoped":
                started[key] = run_job(commands[key], base_env, logs[key], timeouts[key], cwd=str(HERE),
                                       job_id=ids[key], started_at=STARTED)
                started[key]["processes_after_return"] = job_processes(ids[key])
            else:
                started[key] = run_legacy_job(commands[key], base_env, logs[key], timeouts[key], ids[key])
                if started[key]["launched"]:
                    pids = {row["pid"] for row in read_stamps(stamps[key], "start", args.nproc) if row}
                    # the legacy cleanup signals and returns; give the signalled ranks a moment to exit
                    started[key]["processes_after_return"] = wait_until_gone(ids[key], pids)
        except Exception as error:  # surfaced as a failed check below
            started[key] = {"job_id": ids[key], "error": f"{type(error).__name__}: {error}"}

    hang_thread = threading.Thread(target=launch, args=("hang",), daemon=True)
    hang_thread.start()
    launch("normal")
    if not wait_for(hang_thread):
        record("hang_job:launcher_returned", False, note="the thread running the hang job did not return")
    hang, normal = started.get("hang", {}), started.get("normal", {})
    timeout_at = hang.get("started_at", time.time()) + hang_timeout

    hang_starts = read_stamps(stamps["hang"], "start", args.nproc)
    normal_starts = read_stamps(stamps["normal"], "start", args.nproc)
    normal_dones = read_stamps(stamps["normal"], "done", args.nproc)
    hang_pids = {row["pid"] for row in hang_starts if row}
    child_pids = {row["child_pid"] for row in hang_starts if row and row.get("child_pid")}
    normal_pids = {row["pid"] for row in normal_starts if row}

    record("hang_job:timed_out", hang.get("timed_out") is True,
           error=hang.get("error"), returncode=hang.get("returncode"))
    record("hang_job:ranks_started_before_timeout",
           all(row is not None and row["time"] < timeout_at for row in hang_starts),
           timeout_at=timeout_at, start_time=[row["time"] if row else None for row in hang_starts],
           note="if false, torchrun start-up exceeded the hang timeout and nothing was running at the timeout")
    record("hang_job:ranks_carry_job_id",
           all(row is not None and row.get("job_id") == ids["hang"] for row in hang_starts),
           job_id=ids["hang"])
    record("hang_job:fully_gone_when_launcher_returns", hang.get("processes_after_return") == [],
           processes_after_return=hang.get("processes_after_return"), cleanup=hang.get("cleanup"))

    if args.cleanup == "scoped":
        signalled = {item["pid"] for item in (hang.get("cleanup") or {}).get("signalled", [])}
        record("hang_job:cleanup_covered_ranks_and_children", (hang_pids | child_pids) <= signalled,
               ranks=sorted(hang_pids), children=sorted(child_pids), signalled=sorted(signalled))
        record("normal_job:not_signalled", not (normal_pids & signalled),
               normal_ranks=sorted(normal_pids), signalled=sorted(signalled))
        record("normal_job:no_timeout_cleanup", normal.get("cleanup") is None and normal.get("timed_out") is False,
               error=normal.get("error"))

    record("normal_job:ranks_started_before_hang_timeout",
           all(row is not None and row["time"] < timeout_at for row in normal_starts),
           timeout_at=timeout_at, start_time=[row["time"] if row else None for row in normal_starts])
    record("normal_job:ranks_alive_at_hang_timeout",
           all(row is not None and row["time"] > timeout_at for row in normal_dones),
           done_time=[row["time"] if row else None for row in normal_dones],
           note="a rank that wrote its done record after the timeout was alive at the timeout")
    record("normal_job:exits_zero",
           normal.get("returncode") == 0 and all(row is not None for row in normal_dones),
           returncode=normal.get("returncode"), timed_out=normal.get("timed_out"), error=normal.get("error"))
    return {"hang_timeout_s": hang_timeout, "timeout_at": timeout_at, "hang_job": hang, "normal_job": normal,
            "hang_ranks": hang_starts, "normal_ranks": normal_starts, "normal_done": normal_dones}


def verify_budget(record, args, base_env: dict, workdir: Path, jobs: dict) -> dict:
    """4. flag-fixes verify, with a short --timeout, on a stand-in launcher that starts a job through run_job."""
    # the nested verify returns by its budget at the latest
    least = 25.0 if args.budget == "ignored" else MIN_RUN_S + RESERVE_S
    if not fits(record, "verify_budget", least + NESTED_RESERVE_S):
        return {}
    left = remaining()
    budget = 25.0 if args.budget == "ignored" else (
        args.verify_budget if left is None else min(args.verify_budget, left - NESTED_RESERVE_S))
    room = workdir / "verify"
    stamps, job_file = room / "job", room / "job-id.json"
    command = {
        "name": "budget-probe", "script": "tests/entry.py", "level": "regression", "timeout_seconds": 600,
        "args": ["--helper-dir", str(HERE), "--worker", str(WORKER), "--stamps", str(stamps),
                 "--job-file", str(job_file)],
    }
    if args.budget == "ignored":
        command["args"] += ["--budget", "ignored"]
    root, target = mini_fix(room, "budget-probe", {"entry.py": "_verify_budget_entry.py"}, command)

    # the control job has to be alive when the stand-in's job is ended and finish after verify returns
    sleep_seconds = max(40.0, budget - 35.0)
    control_id = f"selftest-control-{new_job_id()}"
    jobs["verify-control"] = control_id
    control_stamps = room / "control"
    control: dict = {}

    def run_control() -> None:
        control.update(run_job(torchrun_command("sleep", 2, control_stamps, sleep_seconds), base_env,
                               room / "control.log", sleep_seconds + 600, cwd=str(HERE), job_id=control_id,
                               started_at=STARTED))

    thread = threading.Thread(target=run_control, daemon=True)
    thread.start()
    code, report, elapsed = run_verify(root, target, "budget-probe", budget)
    filed = json.loads(job_file.read_text(encoding="utf-8")) if job_file.is_file() else {}
    # the moment verify is back: is anything left of the job the stand-in started?
    left = job_processes(filed["job_id"]) if filed else None
    control_returned = wait_for(thread)
    entry = command_record(report)
    launcher = result_json_of(entry)
    jobs["verify-stand-in"] = filed.get("job_id")

    # when the stand-in's own timeout ended its job: from its record if it returned, otherwise
    # (killed by verify) the moment verify's budget ran out
    ended_at = ((launcher.get("started_at") or filed.get("filed_at") or time.time())
                + launcher.get("timeout_s", budget)) if filed else time.time()
    job_starts = read_stamps(stamps, "start", 2)
    control_starts = read_stamps(control_stamps, "start", 2)
    control_dones = read_stamps(control_stamps, "done", 2)

    record("verify_budget:entry_produced_a_report", code == 1 and bool(entry), exit_code=code,
           report_keys=sorted(report) if isinstance(report, dict) else None)
    record("verify_budget:command_reported_failed", entry.get("passed") is False and report.get("passed") is False,
           returncode=entry.get("returncode"), error=entry.get("error"))
    record("verify_budget:launcher_returned_by_itself",
           entry.get("error") != "timeout" and entry.get("returncode") == 1
           and launcher.get("launched") is True and launcher.get("timed_out") is True,
           returncode=entry.get("returncode"), error=entry.get("error"),
           launcher_timeout_s=launcher.get("timeout_s"), launcher_timeout_source=launcher.get("timeout_source"),
           note="false means verify killed the launcher on its own timeout before the launcher could end its job")
    record("verify_budget:launcher_finished_inside_the_budget",
           launcher.get("timeout_s") is not None and launcher["timeout_s"] + RESERVE_S <= budget
           and elapsed < budget,
           budget_s=budget, launcher_timeout_s=launcher.get("timeout_s"), reserve_s=RESERVE_S,
           verify_returned_after_s=round(elapsed, 1))
    record("verify_budget:job_was_running_when_its_timeout_fired",
           all(row is not None and row["time"] < ended_at for row in job_starts),
           start_time=[row["time"] if row else None for row in job_starts], ended_at=ended_at)
    record("verify_budget:no_process_left_when_verify_returns", left == [], job_id=filed.get("job_id"),
           processes_left=left)
    record("verify_budget:control_job_unaffected",
           control_returned and control.get("returncode") == 0 and control.get("timed_out") is False
           and all(row is not None and row["time"] < ended_at for row in control_starts)
           and all(row is not None and row["time"] > ended_at for row in control_dones),
           returncode=control.get("returncode"), launcher_returned=control_returned,
           start_time=[row["time"] if row else None for row in control_starts],
           done_time=[row["time"] if row else None for row in control_dones], ended_at=ended_at)
    return {
        "budget_s": budget, "budget_mode": args.budget, "job_id": filed.get("job_id"),
        "control_job_id": control_id, "verify_exit_code": code, "verify_returned_after_s": round(elapsed, 1),
        "verify_report": report, "launcher": launcher, "job_ranks": job_starts,
        "processes_left_when_verify_returned": left, "control": control,
        "control_ranks": control_starts, "control_done": control_dones,
    }


def probe_deadline(record, base_env: dict, workdir: Path) -> dict:
    """5. The real launchers' device probe inside the launcher's deadline, through the real verify entry."""
    # every nested verify returns by its budget at the latest
    budgets = (("budget_too_short", 30.0), ("probe_hangs", 70.0))
    if not fits(record, "probe_deadline", sum(b for _, b in budgets) + NESTED_RESERVE_S):
        return {}
    room = workdir / "probe"
    stub = room / "stub"
    (stub / "torch").mkdir(parents=True)
    (stub / "torch/__init__.py").write_text(STUB_TORCH, encoding="utf-8")
    for name, text in STUB_SUBMODULES.items():
        (stub / name).parent.mkdir(parents=True, exist_ok=True)
        (stub / name).write_text(text, encoding="utf-8")
    model, data = room / "model", room / "data"  # only checked for existence before the probe
    (model / "config.json").parent.mkdir(parents=True)
    (model / "config.json").write_text("{}", encoding="utf-8")
    data.mkdir()
    (data / "train.parquet").write_bytes(b"")
    launchers = {
        "e2e": ("e2e_reranker_train.py", ["--model", str(model), "--data", str(data),
                                          "--out", str(room / "out-e2e"), "--nproc", "1", "--no-save"]),
        "fsdp2": ("test_reranker_fsdp2_step.py", ["--device", "cuda", "--nproc", "1", "--steps", "2"]),
    }
    outcome: dict = {}
    for name, (script, extra) in launchers.items():
        outcome[name] = {}
        for case, budget in budgets:
            ident = f"probe-{name}"
            command = {"name": ident, "script": f"tests/{script}", "level": "regression", "timeout_seconds": 600,
                       "args": extra, "env": {"PYTHONPATH": str(stub)}}
            # the launcher as committed, with the helper it imports: run unchanged
            root, target = mini_fix(room / f"{name}-{case}", ident,
                                    {script: script, "_torchrun_job.py": "_torchrun_job.py"}, command)
            code, report, elapsed = run_verify(root, target, ident, budget)
            entry = command_record(report)
            probe_lines = [line for line in (entry.get("stdout") or "").splitlines()
                           if line.startswith("[device-probe]")]
            pids = sorted({int(m.group(1)) for line in probe_lines for m in [re.search(r"pid=(\d+)", line)] if m})
            # probes are processes of this run's budget whose command line is the probe: none may be left
            leftover = processes_with(BUDGET_ENV, str(int(budget)), DEVICE_PROBE)
            prefix = f"probe_deadline:{name}:{case}"
            record(f"{prefix}:command_returned_by_itself",
                   code == 1 and entry.get("passed") is False and entry.get("error") != "timeout"
                   and entry.get("returncode") is not None,
                   exit_code=entry.get("returncode"), error=entry.get("error"))
            record(f"{prefix}:returned_before_the_budget", elapsed < budget, budget_s=budget,
                   verify_returned_after_s=round(elapsed, 1))
            record(f"{prefix}:no_probe_left_when_verify_returns",
                   leftover == [] and not any(pid_alive(pid) for pid in pids),
                   probe_pids=pids, processes_left=leftover)
            if case == "budget_too_short":
                record(f"{prefix}:no_probe_started", not probe_lines and entry.get("returncode") == 2,
                       probe_lines=probe_lines, exit_code=entry.get("returncode"),
                       last_line=[line for line in (entry.get("stdout") or "").splitlines() if line.strip()][-1:])
            else:
                ended = [line for pid in pids[:1] for line in probe_lines if f"pid={pid} ended after" in line]
                record(f"{prefix}:probe_started_then_ended_by_the_launcher",
                       len(pids) == 1 and bool(ended) and entry.get("returncode") == 2,
                       probe_lines=probe_lines, exit_code=entry.get("returncode"))
            for pid in pids:  # should be gone already; a regression must not leave it behind either
                if pid_alive(pid):
                    try:
                        os.kill(pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
            outcome[name][case] = {
                "budget_s": budget, "exit_code": entry.get("returncode"), "error": entry.get("error"),
                "verify_exit_code": code, "verify_returned_after_s": round(elapsed, 1), "probe_lines": probe_lines,
                "probe_pids": pids, "processes_left_when_verify_returned": leftover,
            }
    return outcome


def self_under_budget(record, args, base_env: dict, workdir: Path, jobs: dict) -> dict:
    """6. This script as a verify command, with a shortened budget and a control job that hangs."""
    least = SELF_HANG_S + SELF_MARGIN_S + STAGE_RESERVE_S + RESERVE_S
    left = remaining()
    budget = args.self_budget if left is None else min(args.self_budget, left - NESTED_RESERVE_S)
    if budget < least:
        record("self_under_budget:fits_in_the_budget", False, needs_s=least, budget_s=budget,
               note="not started: the budget cannot hold the nested run and its cleanup")
        return {}
    if not fits(record, "self_under_budget", budget + NESTED_RESERVE_S):
        return {}
    room = workdir / "self"
    nested_json = room / "nested.json"
    command = {
        "name": "selftest", "script": "tests/selftest.py", "level": "regression", "timeout_seconds": 600,
        "args": ["--parts", "cleanup-scope", "--control", "hang", "--hang-timeout", str(SELF_HANG_S),
                 "--margin", str(SELF_MARGIN_S), "--json", str(nested_json)],
        "env": {"FLAG_FIXES_ROOT": str(REPO)},
    }
    root, target = mini_fix(room, "selftest", {"selftest.py": Path(__file__).name,
                                               "_torchrun_job.py": "_torchrun_job.py",
                                               "_launcher_worker.py": "_launcher_worker.py"}, command)

    # started here, outside verify: whatever happens to the command, this job must end normally
    independent_id = f"selftest-independent-{new_job_id()}"
    jobs["independent"] = independent_id
    independent_stamps = room / "independent"
    independent: dict = {}

    def run_independent() -> None:
        independent.update(run_job(torchrun_command("sleep", 2, independent_stamps, 50.0), base_env,
                                   room / "independent.log", 700.0, cwd=str(HERE), job_id=independent_id,
                                   started_at=STARTED))

    thread = threading.Thread(target=run_independent, daemon=True)
    thread.start()
    code, report, elapsed = run_verify(root, target, "selftest", budget)
    returned_at = time.time()
    # the moment verify is back: nothing of the nested run's jobs may be left
    nested = json.loads(nested_json.read_text(encoding="utf-8")) if nested_json.is_file() else {}
    nested_jobs = {key: value for key, value in (nested.get("jobs") or {}).items() if value}
    left = {key: job_processes(value) for key, value in nested_jobs.items()}
    independent_returned = wait_for(thread)
    entry = command_record(report)
    independent_starts = read_stamps(independent_stamps, "start", 2)
    independent_dones = read_stamps(independent_stamps, "done", 2)

    record("self_under_budget:nested_report_exists", bool(nested) and bool(nested_jobs), nested_keys=sorted(nested))
    record("self_under_budget:command_reported_failure_within_the_budget",
           code == 1 and entry.get("passed") is False and entry.get("error") != "timeout"
           and entry.get("returncode") == 1 and elapsed < budget,
           exit_code=entry.get("returncode"), error=entry.get("error"), budget_s=budget,
           verify_returned_after_s=round(elapsed, 1))
    nested_normal = (nested.get("cleanup_scope") or {}).get("normal_job") or {}
    record("self_under_budget:hanging_control_detected",
           nested.get("passed") is False and "normal_job:exits_zero" in (nested.get("failed") or [])
           and nested_normal.get("timed_out") is True,
           failed=nested.get("failed"), normal_returncode=nested_normal.get("returncode"),
           normal_elapsed_s=nested_normal.get("elapsed_s"),
           note="the nested copy had to end its hanging control job itself and report it")
    record("self_under_budget:no_process_left_when_verify_returns",
           bool(nested_jobs) and all(not value for value in left.values()),
           jobs=nested_jobs, processes_left=left)
    record("self_under_budget:independent_job_unaffected",
           independent_returned and independent.get("returncode") == 0 and independent.get("timed_out") is False
           and all(row is not None and row["time"] < returned_at for row in independent_starts)
           and all(row is not None and row["time"] > returned_at for row in independent_dones),
           returncode=independent.get("returncode"), launcher_returned=independent_returned,
           start_time=[row["time"] if row else None for row in independent_starts],
           done_time=[row["time"] if row else None for row in independent_dones], verify_returned_at=returned_at,
           note="the ranks have to be alive at verify_returned_at and finish after it")
    for job_id in nested_jobs.values():  # a regression must not leave the nested jobs behind either
        jobs[f"nested:{job_id}"] = job_id
    return {
        "budget_s": budget, "verify_exit_code": code, "verify_returned_after_s": round(elapsed, 1),
        "command": {"exit_code": entry.get("returncode"), "error": entry.get("error")},
        "nested_failed": nested.get("failed"), "nested_jobs": nested_jobs, "processes_left_when_verify_returned": left,
        "independent": {"job_id": independent_id, "returncode": independent.get("returncode"),
                        "timed_out": independent.get("timed_out"), "elapsed_s": independent.get("elapsed_s")},
    }


def fits(record, name: str, needs: float) -> bool:
    """Whether a stage that takes ``needs`` seconds still fits before this script's deadline."""
    left = remaining()
    if left is None or left >= needs:
        return True
    record(f"{name}:fits_in_the_budget", False, needs_s=needs, remaining_s=round(left, 1),
           note="not started: flag-fixes verify's budget cannot hold this stage, so nothing was started for it")
    return False


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--parts", default=",".join(PARTS),
                        help="comma-separated subset of: " + ", ".join(PARTS))
    parser.add_argument("--cleanup", choices=["scoped", "legacy"], default="scoped")
    parser.add_argument("--budget", choices=["honoured", "ignored"], default="honoured",
                        help="how the stand-in launcher of the verify-budget part treats verify's time budget")
    parser.add_argument("--control", choices=["sleep", "hang"], default="sleep",
                        help="the second job of the cleanup-scope part: exit normally, or never return")
    parser.add_argument("--nproc", type=int, default=2, help="ranks per job (default 2)")
    parser.add_argument("--hang-timeout", type=float, default=60.0,
                        help="launcher timeout of the hang job; must exceed the torchrun start-up")
    parser.add_argument("--margin", type=float, default=30.0,
                        help="the normal ranks sleep this long past the hang job's timeout")
    parser.add_argument("--verify-budget", type=float, default=75.0,
                        help="--timeout given to flag-fixes verify in the verify-budget part")
    parser.add_argument("--self-budget", type=float, default=100.0,
                        help="--timeout given to flag-fixes verify in the self-under-budget part")
    parser.add_argument("--json", default=None)
    args = parser.parse_args()
    parts = [part for part in args.parts.split(",") if part]
    unknown = [part for part in parts if part not in PARTS]
    if unknown:
        parser.error(f"unknown parts: {unknown}")

    if importlib.util.find_spec("torch.distributed.run") is None:
        print("SKIP: torch.distributed.run not importable; exit 2")
        return EXIT_SKIP
    if args.cleanup == "legacy" and shutil.which("pkill") is None:
        print("SKIP: --cleanup legacy needs pkill; exit 2")
        return EXIT_SKIP
    if any(part in NEEDS_FLAG_FIXES for part in parts):
        # the real verify entry: flag_fixes from this checkout
        if REPO is None or not (REPO / "src/flag_fixes").is_dir():
            print(f"SKIP: no flag-fixes checkout found for this script ({HERE}); set FLAG_FIXES_ROOT; exit 2")
            return EXIT_SKIP
        if str(REPO / "src") not in sys.path:
            sys.path.insert(0, str(REPO / "src"))
        try:
            import yaml  # noqa: F401  (the temporary manifests need it)

            from flag_fixes import cli  # noqa: F401
        except Exception as error:
            print(f"SKIP: flag_fixes / yaml not importable from {REPO} ({type(error).__name__}: {error}); exit 2")
            return EXIT_SKIP
    # nothing here touches a device; the budget (if flag-fixes verify set one) stays: every job
    # and every wait below is bounded by it
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

    given = Path(args.json) if args.json else None
    if given is None:
        given = Path(os.environ.get("RERANKER_TEST_OUT") or tempfile.mkdtemp(prefix="reranker-launchers-")) \
            / "launcher-selftest.json"
    out = given.resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    stem = out.with_suffix("") if out.suffix == ".json" else out  # side files: <stem>.hang.log ...
    stamps = {key: out.parent / f"{stem.name}.{key}" for key in ("hang", "normal")}
    logs = {key: out.parent / f"{stem.name}.{key}.log" for key in ("hang", "normal")}
    for directory in stamps.values():
        shutil.rmtree(directory, ignore_errors=True)
        directory.mkdir(parents=True)

    results: list[dict] = []

    def record(case: str, ok, **detail) -> bool:
        results.append({"case": case, "pass": bool(ok), **detail})
        return bool(ok)

    base_env = dict(os.environ)
    for key in ("CUDA_VISIBLE_DEVICES", "XPU_VISIBLE_DEVICES", JOB_ID_ENV):
        base_env.pop(key, None)
    base_env["CUDA_VISIBLE_DEVICES"] = ""  # CPU jobs: no device is touched either way

    jobs: dict[str, str] = {}
    detail: dict = {"cleanup_scope": {}, "verify_budget": {}, "probe_deadline": {}, "self_under_budget": {}}
    try:
        with tempfile.TemporaryDirectory(prefix="reranker-launcher-selftest-") as scratch:
            workdir = Path(scratch)
            if "visible-devices" in parts:
                visible_devices(record)
            if "e2e-paths" in parts:
                e2e_paths(record, workdir / "e2e-paths")
            # every job the stages start carries a job id that ends up in ``jobs``: the sweep below ends
            # whatever is left of them, whatever the outcome
            if "cleanup-scope" in parts:
                detail["cleanup_scope"] = cleanup_scope(record, args, base_env, stamps, logs, jobs)
            if "verify-budget" in parts:
                detail["verify_budget"] = verify_budget(record, args, base_env, workdir, jobs)
            if "probe-deadline" in parts:
                detail["probe_deadline"] = probe_deadline(record, base_env, workdir)
            if "self-under-budget" in parts:
                detail["self_under_budget"] = self_under_budget(record, args, base_env, workdir, jobs)
    finally:
        sweep = {key: terminate_job(job_id, grace=10.0) for key, job_id in jobs.items() if job_id}

    by_case = {item["case"]: item["pass"] for item in results}
    scope = detail["cleanup_scope"]
    legacy_reproduced = (
        args.cleanup == "legacy" and "cleanup-scope" in parts
        and by_case.get("normal_job:exits_zero") is False
        and by_case.get("normal_job:ranks_started_before_hang_timeout", False)
    )
    budget_part = detail["verify_budget"]
    budget_reproduced = (
        args.budget == "ignored" and "verify-budget" in parts
        and by_case.get("verify_budget:launcher_returned_by_itself") is False
        and by_case.get("verify_budget:no_process_left_when_verify_returns") is False
        and by_case.get("verify_budget:control_job_unaffected", False)
    )
    failed = [item for item in results if not item["pass"]]
    not_fitting = [item["case"] for item in failed if item["case"].endswith(":fits_in_the_budget")]
    summary = {
        "passed": not failed, "parts": parts, "cleanup": args.cleanup, "budget": args.budget, "control": args.control,
        "nproc": args.nproc, "hang_timeout_s": args.hang_timeout, "margin_s": args.margin,
        "verify_budget_s": args.verify_budget, "self_budget_s": args.self_budget,
        "time_budget_s": os.environ.get(BUDGET_ENV), "time_left_at_end_s": None if remaining() is None else round(remaining(), 1),
        "legacy_defect_reproduced": legacy_reproduced, "budget_defect_reproduced": budget_reproduced,
        "stages_not_fitting_the_budget": not_fitting,
        "cases": len(results), "failed": [item["case"] for item in failed], "results": results,
        "cleanup_scope": scope, "verify_budget": budget_part,
        "probe_deadline": detail["probe_deadline"], "self_under_budget": detail["self_under_budget"],
        "jobs": jobs, "final_sweep": sweep,
        "log": {key: str(path) for key, path in logs.items()},
    }
    print("RESULT_JSON " + json.dumps(summary, ensure_ascii=False, default=str))
    out.write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    for item in failed:
        print(f"FAIL {item['case']}: "
              f"{json.dumps({k: v for k, v in item.items() if k not in ('case', 'pass')}, default=str)[:700]}")
    if not_fitting and len(not_fitting) == len(failed):
        print(f"SKIP: {len(not_fitting)} of {len(results)} checks could not run inside flag-fixes verify's budget "
              f"({', '.join(not_fitting)}); nothing was started for them; exit 2")
        return EXIT_SKIP
    if failed:
        expected = []
        if legacy_reproduced:
            expected.append("--cleanup legacy")
        if budget_reproduced:
            expected.append("--budget ignored")
        print(f"launcher self-test FAILED: {len(failed)}/{len(results)} checks; exit 1"
              + (f" -- this is the expected outcome for {' and '.join(expected)}" if expected else ""))
        return EXIT_FAIL
    print(f"launcher self-test OK: {len(results)} checks passed; exit 0")
    return EXIT_PASS


if __name__ == "__main__":
    raise SystemExit(main())
