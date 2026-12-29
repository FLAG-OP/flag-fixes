from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
VERSION = "0.2.0rc4"
SCRIPT = ROOT / "tools/release/build_release.py"


def run_release(*args: str):
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
    )


def test_source_bundle_builds_and_verifies(tmp_path):
    output = tmp_path / "release"
    built = run_release(
        "build", "--root", str(ROOT), "--version", VERSION, "--out-dir", str(output), "--kind", "source"
    )
    assert built.returncode == 0, built.stderr
    archive = output / f"flag-fixes-{VERSION}-source.tar.gz"
    assert archive.is_file()

    verified = run_release("verify", str(archive))
    assert verified.returncode == 0, verified.stderr
    assert '"valid": true' in verified.stdout

    listing = subprocess.run(
        ["tar", "-tzf", str(archive)], cwd=ROOT, text=True, capture_output=True, check=True
    ).stdout.splitlines()
    assert any(path.endswith("/third_party/geluFIX/gelu.patch") for path in listing)
    assert any(path.endswith("/release-manifest.json") for path in listing)
    assert not any("/validation/" in path for path in listing)
    # Bytecode is derivative content: gatherFIX ships a committed
    # src/__pycache__/*.pyc which must not enter the bundle (0.2.0rc3
    # re-test finding — an included .pyc is rewritten on first import and
    # breaks the shipped checksum provenance).
    assert not any("__pycache__/" in path or path.endswith(".pyc") for path in listing)
    manifest_text = subprocess.run(
        ["tar", "-xzf", str(archive), "-O",
         f"flag-fixes-{VERSION}-source/release-manifest.json"],
        cwd=ROOT, text=True, capture_output=True, check=True,
    ).stdout
    manifest = json.loads(manifest_text)
    assert not any(
        "__pycache__/" in item["path"] or item["path"].endswith(".pyc")
        for item in manifest["files"]
    )


def test_verified_bundle_is_rejected(tmp_path):
    result = run_release(
        "build", "--root", str(ROOT), "--version", VERSION, "--out-dir", str(tmp_path), "--kind", "verified"
    )
    assert result.returncode == 2
    assert "verified" in result.stderr
