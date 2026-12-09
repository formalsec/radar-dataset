#!/usr/bin/env python3
"""When was each file holding an agent, tool, skill or RAG store (or a RAG
read/write) added to its repo?

    python -m toolkit.analysis.fetch_file_dates <scan.json[.gz]> <file_dates.json> <clone_dir> [workers=8]
    python -m toolkit.analysis.fetch_file_dates annotate <scan.json[.gz]> <file_dates.json> <out.json[.gz]>

For every scanned repo with at least one of those elements, makes a partial
clone (`--filter=blob:none --no-checkout`: commits and trees only, no file
contents, nothing checked out or run) into <clone_dir>, reads the history
once and deletes the clone. A file's date is the author date of the earliest
commit that added it; an exact rename (same content, new path) keeps the date
of the original path. Only the files named in the scan's evidence are kept.

Output: {"owner/repo": {"path": "2024-05-01T12:00:00+00:00" | null, ...}, ...}.
null means the path is not in the history (deleted from the default branch
since the scan). Repos whose clone failed are recorded under "_failed".
The output is rewritten after every repo, and repos already in it with all
their files are skipped, so an interrupted run can be resumed.

`annotate` copies the dates into the scan: every entry of the evidence lists
below gets `added_at`, the date its file was added (null when unknown), so the
dataset carries them and the charts need no clone.

Keep <clone_dir> outside the repo. The clones are untrusted data: they are
only read with `git log` (hooks disabled, lazy fetching disabled).
"""
import gzip
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor

from toolkit.src.incremental_json import repair_and_load

EVIDENCE = ("agent_evidence", "custom_agent_evidence", "store_evidence", "skill_evidence",
            "rag_interaction_evidence", "tool_definition_sites", "tool_interaction_evidence")

# no hooks, no prompts, and never fetch a missing blob (rename detection is
# exact-only, by object id, so it does not need any)
_GIT = ["git", "-c", "core.hooksPath=/dev/null", "-c", "protocol.file.allow=never"]
_ENV = {**os.environ, "GIT_TERMINAL_PROMPT": "0", "GIT_NO_LAZY_FETCH": "1"}


def evidence_files(record):
    summary = record.get("radar_summary") or {}
    return {e["file"] for key in EVIDENCE for e in summary.get(key) or [] if e.get("file")}


def add_dates(records, dates):
    """Set `added_at` on every evidence entry of the scanned records, from
    {repo: {path: iso | null}}. Returns (dated, undated) entry counts."""
    dated = undated = 0
    for r in records:
        repo = dates.get(r.get("repo_name")) or {}
        for key in EVIDENCE:
            for e in (r.get("radar_summary") or {}).get(key) or []:
                e["added_at"] = repo.get(e.get("file"))
                dated += e["added_at"] is not None
                undated += e["added_at"] is None
    return dated, undated


def annotate(scan, dates_path, out_path):
    records = repair_and_load(scan)
    dated, undated = add_dates(records, json.load(open(dates_path)))
    opener = gzip.open if out_path.endswith(".gz") else open
    with opener(out_path, "wt", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False)
    print(f"added_at set on {dated + undated:,} entries ({undated:,} without a date) -> {out_path}",
          file=sys.stderr)


def file_dates(url, clone_dir):
    """path -> earliest add date (ISO), over the whole history of HEAD."""
    with tempfile.TemporaryDirectory(dir=clone_dir) as tmp:
        subprocess.run(_GIT + ["clone", "--quiet", "--filter=blob:none", "--no-checkout",
                               url + ".git", tmp],
                       check=True, env=_ENV, capture_output=True, timeout=1800)
        log = subprocess.run(
            _GIT + ["-C", tmp, "log", "--reverse", "--format=%x00%aI", "--name-status",
                    "-M100%", "--diff-filter=AR", "--no-color"],
            check=True, env=_ENV, capture_output=True, timeout=1800).stdout.decode("utf-8", "replace")
    dates = {}
    when = None
    for line in log.splitlines():
        if line.startswith("\0"):
            when = line[1:]
            continue
        parts = line.split("\t")
        if parts[0] == "A" and len(parts) == 2:
            path, first = parts[1], when
        elif parts[0].startswith("R") and len(parts) == 3:
            path, first = parts[2], dates.get(parts[1], when)
        else:
            continue
        if path not in dates or first < dates[path]:
            dates[path] = first
    return dates


def main():
    if sys.argv[1] == "annotate":
        annotate(*sys.argv[2:5])
        return
    scan, out_path, clone_dir = sys.argv[1], sys.argv[2], sys.argv[3]
    workers = int(sys.argv[4]) if len(sys.argv) > 4 else 8
    os.makedirs(clone_dir, exist_ok=True)
    todo = [(r["repo_name"], r["repo_url"], evidence_files(r))
            for r in repair_and_load(scan) if r.get("status") == "scanned"]
    todo = [t for t in todo if t[2]]
    out = json.load(open(out_path)) if os.path.exists(out_path) else {}
    out.setdefault("_failed", {})
    todo = [t for t in todo if not t[2] <= set(out.get(t[0]) or ())]  # new, or files missing
    lock = threading.Lock()
    done = [0]

    def one(item):
        name, url, files = item
        try:
            dates = file_dates(url, clone_dir)
            result, error = {f: dates.get(f) for f in sorted(files)}, None
        except subprocess.CalledProcessError as e:
            result, error = None, (e.stderr or b"").decode("utf-8", "replace").strip()[-300:]
        except subprocess.TimeoutExpired:
            result, error = None, "timeout"
        with lock:
            if result is None:
                out["_failed"][name] = error
            else:
                out[name] = result
                out["_failed"].pop(name, None)
            done[0] += 1
            tmp = out_path + ".tmp"
            with open(tmp, "w") as f:
                json.dump(out, f)
            os.replace(tmp, out_path)
            missing = sum(v is None for v in (result or {}).values())
            print(f"[{done[0]}/{len(todo)}] {name}: "
                  f"{error or f'{len(result)} files, {missing} not in history'}", file=sys.stderr)

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(one, todo))
    shutil.rmtree(clone_dir, ignore_errors=True) if not os.listdir(clone_dir) else None


if __name__ == "__main__":
    main()
