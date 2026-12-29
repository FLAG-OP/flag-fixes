#!/usr/bin/env python3
"""Build and verify deterministic flag-fixes source and validation bundles."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
from typing import Iterable
import yaml


class ReleaseError(RuntimeError):
    pass


def run(root: Path, *args: str, cwd: Path | None = None) -> str:
    result = subprocess.run(
        ["git", *args], cwd=cwd or root, text=True, capture_output=True, check=False
    )
    if result.returncode:
        raise ReleaseError(f"git {' '.join(args)} failed: {result.stderr.strip()}")
    return result.stdout


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def clean_tracked_tree(root: Path) -> None:
    status = run(root, "status", "--porcelain", "--untracked-files=all")
    dirty = [line for line in status.splitlines() if line and not line.startswith("?? ")]
    if dirty:
        raise ReleaseError(
            "tracked worktree changes would make the bundle ambiguous:\n" + "\n".join(dirty)
        )


def git_files(root: Path) -> list[str]:
    return [item for item in run(root, "ls-files", "-z").split("\0") if item]


def _is_bytecode_path(relative: str) -> bool:
    return "__pycache__/" in relative or relative.endswith(".pyc")


def submodule_paths(root: Path) -> list[str]:
    paths = []
    for record in run(root, "ls-files", "--stage", "-z").split("\0"):
        if not record:
            continue
        metadata, path = record.split("\t", 1)
        if metadata.split()[0] == "160000":
            paths.append(path)
    return paths


def package_files(root: Path, kind: str, version: str) -> tuple[list[str], dict[str, str]]:
    if kind not in {"source", "validation"}:
        raise ReleaseError("verified bundles are disabled until platform validation converges")
    submodules = submodule_paths(root)
    gitlinks = set(submodules)
    paths = [
        path for path in git_files(root)
        if path not in gitlinks
        and not path.startswith("build/")
        and not path.startswith("dist/")
        and (kind == "validation" or not path.startswith("validation/"))
    ]
    explicit = [
        f"releases/{version}/release.yaml",
        "tools/release/README.md",
        "tools/release/build_release.py",
    ]
    for path in explicit:
        if (root / path).is_file() and path not in paths:
            paths.append(path)
    pins: dict[str, str] = {}
    for module in submodules:
        module_root = root / module
        if not module_root.is_dir():
            raise ReleaseError(f"submodule is not initialized: {module}")
        if run(root, "status", "--porcelain", "--untracked-files=all", cwd=module_root):
            raise ReleaseError(f"submodule worktree is dirty: {module}")
        pins[module] = run(root, "rev-parse", "HEAD", cwd=module_root).strip()
        for relative in run(root, "ls-files", "-z", cwd=module_root).split("\0"):
            if relative:
                paths.append(f"{module}/{relative}")
    # Bytecode must never enter a bundle: it is derivative content and CPython
    # rewrites it on import (mtime embedded), which would break the bundle's
    # checksum provenance on first use of the shipped verification scripts.
    paths = [path for path in paths if not _is_bytecode_path(path)]
    return sorted(set(paths)), pins


def source_for_path(root: Path, relative: str) -> Path:
    path = root / relative
    if not path.is_file() or path.is_symlink():
        raise ReleaseError(f"bundle member is missing or symlinked: {relative}")
    return path


def copy_members(root: Path, package_root: Path, paths: Iterable[str]) -> list[str]:
    copied = []
    for relative in paths:
        source = source_for_path(root, relative)
        destination = package_root / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        copied.append(relative)
    return sorted(copied)


def catalog_summary(root: Path) -> dict[str, object]:
    sys.path.insert(0, str(root / "src"))
    from flag_fixes import catalog

    result = catalog.validate(root)
    if not result.get("valid"):
        raise ReleaseError(f"catalog validation failed: {result}")
    manifests = catalog.load_catalog(root)
    deployable = [
        manifest["id"]
        for manifest in manifests.values()
        if manifest.get("deployable")
        and manifest.get("validation", {}).get("hardware_status") == "passed"
    ]
    return {
        "total_indexed": len(manifests),
        "deployable_and_hardware_passed": len(deployable),
        "verified_fix_ids": sorted(deployable),
        "validation": result,
    }


def load_release_yaml(root: Path, version: str) -> dict[str, object]:
    path = root / f"releases/{version}/release.yaml"
    if not path.is_file():
        raise ReleaseError(f"release manifest not found: {path}")
    manifest = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or manifest.get("release_id") != version:
        raise ReleaseError(f"release manifest release_id does not match {version}")
    actual = run(root, "rev-parse", "HEAD").strip()
    declared = manifest.get("source_commit")
    if declared not in {"build-time", "auto", actual}:
        raise ReleaseError(
            f"release manifest source_commit {declared} does not match HEAD {actual}"
        )
    manifest["source_commit"] = actual
    return manifest


def write_json(path: Path, payload: object) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def build_archive(package_root: Path, archive: Path) -> None:
    archive.parent.mkdir(parents=True, exist_ok=True)
    with archive.open("wb") as raw:
        import gzip

        with gzip.GzipFile(fileobj=raw, mode="wb", filename="", mtime=0) as compressed:
            with tarfile.open(fileobj=compressed, mode="w") as tar:
                for path in sorted(package_root.rglob("*")):
                    if not path.is_file():
                        continue
                    relative = path.relative_to(package_root.parent).as_posix()
                    info = tarfile.TarInfo(relative)
                    info.size = path.stat().st_size
                    info.mode = 0o755 if os.access(path, os.X_OK) else 0o644
                    info.mtime = 0
                    info.uid = info.gid = 0
                    info.uname = info.gname = ""
                    with path.open("rb") as stream:
                        tar.addfile(info, stream)


def build_one(root: Path, version: str, kind: str, out_dir: Path) -> Path:
    clean_tracked_tree(root)
    release_yaml = load_release_yaml(root, version)
    files, pins = package_files(root, kind, version)
    summary = catalog_summary(root)
    archive_name = f"flag-fixes-{version}-{kind}.tar.gz"
    out_dir.mkdir(parents=True, exist_ok=True)
    archive = out_dir / archive_name
    with tempfile.TemporaryDirectory(prefix="flag-fixes-release-") as temporary:
        package_root = Path(temporary) / f"flag-fixes-{version}-{kind}"
        package_root.mkdir()
        copied = copy_members(root, package_root, files)
        payload = [
            {"path": path, "sha256": sha256(package_root / path), "size": (package_root / path).stat().st_size}
            for path in copied
        ]
        embedded = {
            "release": release_yaml,
            "kind": kind,
            "source_commit": release_yaml["source_commit"],
            "submodules": pins,
            "fix_summary": summary,
            "files": payload,
        }
        write_json(package_root / "release-manifest.json", embedded)
        checksum_paths = copied + ["release-manifest.json"]
        checksums = "".join(f"{sha256(package_root / path)}  {path}\n" for path in checksum_paths)
        (package_root / "checksums.sha256").write_text(checksums, encoding="utf-8")
        build_archive(package_root, archive)
    sidecar = archive.with_name(archive.name + ".sha256")
    sidecar.write_text(f"{sha256(archive)}  {archive.name}\n", encoding="utf-8")
    return archive


def verify_archive(archive: Path) -> dict[str, object]:
    if not archive.is_file():
        raise ReleaseError(f"archive not found: {archive}")
    with tarfile.open(archive, "r:gz") as tar:
        members = {member.name: member for member in tar.getmembers() if member.isfile()}
        manifests = [name for name in members if name.endswith("/release-manifest.json")]
        checksum_files = [name for name in members if name.endswith("/checksums.sha256")]
        if len(manifests) != 1 or len(checksum_files) != 1:
            raise ReleaseError("archive must contain one release-manifest.json and one checksums.sha256")
        manifest = json.loads(tar.extractfile(members[manifests[0]]).read())
        prefix = manifests[0].rsplit("/", 1)[0]
        for item in manifest["files"]:
            path = f"{prefix}/{item['path']}"
            if path not in members:
                raise ReleaseError(f"manifest file is missing from archive: {item['path']}")
            data = tar.extractfile(members[path]).read()
            if hashlib.sha256(data).hexdigest() != item["sha256"]:
                raise ReleaseError(f"manifest hash mismatch: {item['path']}")
        checksum_text = tar.extractfile(members[checksum_files[0]]).read().decode("utf-8")
        for line in checksum_text.splitlines():
            expected, relative = line.split("  ", 1)
            path = f"{prefix}/{relative}"
            if path not in members:
                raise ReleaseError(f"checksum file is missing from archive: {relative}")
            actual = hashlib.sha256(tar.extractfile(members[path]).read()).hexdigest()
            if actual != expected:
                raise ReleaseError(f"checksum mismatch: {relative}")
    return {"valid": True, "archive": str(archive), "kind": manifest["kind"], "files": len(manifest["files"])}


def parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    build = sub.add_parser("build")
    build.add_argument("--root", default=".")
    build.add_argument("--version", required=True)
    build.add_argument("--out-dir", required=True)
    build.add_argument("--kind", choices=("source", "validation"), action="append")
    verify = sub.add_parser("verify")
    verify.add_argument("archive")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        if args.command == "verify":
            result = verify_archive(Path(args.archive).expanduser().resolve())
        else:
            root = Path(args.root).expanduser().resolve()
            kinds = args.kind or ["source", "validation"]
            result = {
                "release": args.version,
                "artifacts": [
                    str(build_one(root, args.version, kind, Path(args.out_dir).expanduser().resolve()))
                    for kind in kinds
                ],
            }
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    except (OSError, ReleaseError, ValueError, yaml.YAMLError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
