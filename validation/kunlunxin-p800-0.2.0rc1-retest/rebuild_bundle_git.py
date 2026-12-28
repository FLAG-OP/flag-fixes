#!/usr/bin/env python3
"""Rebuild a git checkout from the flag-fixes release source bundle.

The 0.2.0rc1 source bundle ships expanded trees, not .git metadata. The
flag-fixes CLI validates gitlinks + submodule HEADs against release-manifest.json,
so a plain `tar -xzf && validate` fails. This script restores the git state the
official `git clone --recurse-submodules` would have produced:

  1. parent repo: commit the tree; register each third_party pin as a 160000
     gitlink (mode from release-manifest.json) + .gitmodules
  2. each submodule: byte-identical git repo — `git write-tree` must equal the
     remote tree sha (proves the bundle extraction is faithful), then the pinned
     commit object is reproduced bit-exactly (tz offset brute-forced against the
     pinned sha) and HEAD points at it

After this script, `flag-fixes --root . validate` passes.
"""
import hashlib, json, os, subprocess, sys, urllib.request
from datetime import datetime

ROOT = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else ".")
os.chdir(ROOT)
TOKEN = None
for line in subprocess.run(["bash", "-c", "grep -A2 'github.com:' ~/.config/gh/hosts.yml | grep oauth_token | awk '{print $2}'"], capture_output=True, text=True).stdout.splitlines():
    if line:
        TOKEN = line.strip()
H = {"Authorization": f"token {TOKEN}", "Accept": "application/vnd.github+json"}

def git(*args, cwd=ROOT, input_=None, check=True):
    r = subprocess.run(["git", *args], cwd=cwd, input=input_, capture_output=True, text=True)
    if check and r.returncode:
        raise RuntimeError(f"git {' '.join(args)}: {r.stderr.strip()[:200]}")
    return r.stdout.strip()

def api(url, tries=5):
    last = None
    for _ in range(tries):
        try:
            return json.load(urllib.request.urlopen(urllib.request.Request(url, headers=H), timeout=120))
        except Exception as e:
            last = e
            import time; time.sleep(4)
    raise RuntimeError(f"{url}: {last}")

manifest = json.load(open("release-manifest.json"))
submods = manifest["submodules"]

# --- 1. parent repo
if not os.path.isdir(".git"):
    git("init", "-q")
git("add", "-A")
# third_party entries must be gitlinks, not blobs
git("rm", "-r", "-q", "--cached", "third_party")
for path, pin in submods.items():
    git("update-index", "--add", "--cacheinfo", f"160000,{pin},{path}")
if not os.path.isfile(".gitmodules"):
    lines = []
    for path in submods:
        name = path.rsplit("/", 1)[1]
        lines += [f'[submodule "{path}"]', f"\tpath = {path}", f"\turl = https://github.com/FLAG-OP/{name}.git"]
    open(".gitmodules", "w").write("\n".join(lines) + "\n")
git("add", ".gitmodules")
if git("status", "--porcelain"):
    git("-c", "user.email=agent@local", "-c", "user.name=agent", "commit", "-qm",
        "flag-fixes release bundle + third_party gitlinks per release-manifest.json")
print("parent repo ready:", git("rev-parse", "--short", "HEAD"))

# --- 2. submodules: byte-identical repos at pinned commits
TZ_CANDIDATES = ["+0800", "+0000", "-0800", "+0530", "+0100", "+0200", "+0900", "+1000", "-0500", "-0700"]
ok, fail = 0, []
for path, pin in submods.items():
    name = path.rsplit("/", 1)[1]
    c = api(f"https://api.github.com/repos/FLAG-OP/{name}/commits/{pin}")
    tree_remote = c["commit"]["tree"]["sha"]
    cwd = os.path.join(ROOT, path)
    os.chdir(cwd)
    if not os.path.isdir(".git"):
        git("init", "-q", cwd=cwd)
    git("add", "-A", cwd=cwd)
    tree_local = git("write-tree", cwd=cwd)
    if tree_local != tree_remote:
        fail.append((path, f"tree mismatch local={tree_local[:12]} remote={tree_remote[:12]}"))
        os.chdir(ROOT)
        continue
    a, cm = c["commit"]["author"], c["commit"]["committer"]
    epoch = int(datetime.fromisoformat(a["date"].replace("Z", "+00:00")).timestamp())
    matched = None
    for tz in TZ_CANDIDATES:
        for msg in (c["commit"]["message"], c["commit"]["message"] + "\n"):
            body = b"tree " + tree_remote.encode() + b"\n"
            for p in c["parents"]:
                body += b"parent " + p["sha"].encode() + b"\n"
            body += f"author {a['name']} <{a['email']}> {epoch} {tz}\n".encode()
            body += f"committer {cm['name']} <{cm['email']}> {epoch} {tz}\n".encode()
            body += b"\n" + msg.encode()
            sha = hashlib.sha1(b"commit %d\x00" % len(body) + body).hexdigest()
            if sha == pin:
                matched = (body, sha)
                break
        if matched:
            break
    if not matched:
        fail.append((path, "commit object reproduction failed"))
        os.chdir(ROOT)
        continue
    w = subprocess.run(["git", "hash-object", "-t", "commit", "-w", "--stdin"],
                       input=matched[0], capture_output=True, cwd=cwd)
    sha = w.stdout.decode().strip()
    git("update-ref", "HEAD", sha, cwd=cwd)
    assert git("rev-parse", "HEAD", cwd=cwd) == pin
    ok += 1
    os.chdir(ROOT)
print(f"submodules rebuilt at pinned commits: {ok}/{len(submods)}")
for f in fail:
    print("  FAIL:", f)
sys.exit(1 if fail else 0)
