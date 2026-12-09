#!/usr/bin/env python3
"""Regression check on real repos: cache a fixed random sample of S2 tarballs
once, then scan them from disk and compare outputs between code versions.
Complements toolkit/tests (small hand-written fixtures) when a change is meant
to leave results unchanged, e.g. a refactor:

    python -m toolkit.analysis.oracle fetch <repo_root> <tarball_dir> [n=150]   # needs GITHUB_TOKEN
    python -m toolkit.analysis.oracle scan  <repo_root> <tarball_dir> before.json  # inside nix-shell
    ... change the code ...
    python -m toolkit.analysis.oracle scan  <repo_root> <tarball_dir> after.json
    python -m toolkit.analysis.oracle diff  before.json after.json             # exit 1 if any repo differs

Keep the tarball directory outside the repo. Tarballs are untrusted data: they
are only read as bytes and parsed by the scanner (nothing is extracted to disk
or executed).
"""
import json
import os
import random
import sys
import time
from pathlib import Path


def _toolkit(repo_root):
    sys.path.insert(0, str(Path(repo_root).resolve()))
    from toolkit.src import scan_api, github_fetcher, js_ast
    from toolkit.src.detector import PatternDetector
    return scan_api, github_fetcher, js_ast, PatternDetector


def fetch(repo_root, tar_dir, n=150):
    scan_api, gh, _, _ = _toolkit(repo_root)
    repos = json.load(open(Path(repo_root) / "dataset/s2_agentic_apps.json"))
    repos = repos["repos"] if isinstance(repos, dict) else repos
    sample = random.Random(20261205).sample(repos, n)
    tar_dir = Path(tar_dir)
    tar_dir.mkdir(parents=True, exist_ok=True)
    client = gh.GitHubClient(os.environ["GITHUB_TOKEN"])
    for i, r in enumerate(sample):
        name = r["name"]
        path = tar_dir / (name.replace("/", "__") + ".tgz")
        if path.exists():
            continue
        owner, _, repo = name.partition("/")
        data, err = scan_api.fetch_tarball_bytes(client, owner, repo)
        if data is None:
            print(f"  skip {name}: {err}", file=sys.stderr)
            continue
        path.write_bytes(data)
        print(f"  [{i + 1}/{n}] {name} {len(data) // 1024} KiB", file=sys.stderr)


def scan(repo_root, tar_dir, out):
    scan_api, _, js_ast, PatternDetector = _toolkit(repo_root)
    assert js_ast.AVAILABLE, "run inside nix-shell"
    detector = PatternDetector(patterns_path=scan_api._DEFAULT_PATTERNS_PATH)
    results = {}
    t0 = time.time()
    for path in sorted(Path(tar_dir).glob("*.tgz")):
        results[path.stem] = scan_api.scan_tarball(detector, path.read_bytes())
    Path(out).write_text(json.dumps(results, sort_keys=True, default=sorted))
    print(f"scanned {len(results)} repos in {time.time() - t0:.0f}s -> {out}", file=sys.stderr)


def diff(a, b):
    A, B = json.load(open(a)), json.load(open(b))
    bad = sorted(k for k in A.keys() | B.keys() if A.get(k) != B.get(k))
    print(f"{len(A)} vs {len(B)} repos, {len(bad)} differ")
    for k in bad[:20]:
        sa, sb = (A.get(k) or {}).get("radar_summary", {}), (B.get(k) or {}).get("radar_summary", {})
        ch = {f: (sa.get(f), sb.get(f)) for f in sa.keys() | sb.keys()
              if f.startswith("n_") and sa.get(f) != sb.get(f)}
        print(f"  {k}: {ch or 'evidence-only change'}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    cmd, *args = sys.argv[1:]
    {"fetch": lambda: fetch(args[0], args[1], *(int(x) for x in args[2:])),
     "scan": lambda: scan(*args), "diff": lambda: diff(*args)}[cmd]()
