"""
scan_api.py (extended)

Same as before, plus repo-level aggregation of the new per-file fields from
the detector (toolkit/src/detector/): named_stores, store_agent_links, write_sites, read_sites.
Produces shared_across_agents, rag_writers, rag_readers, unsanitized_writes --
the RADAR paper's Structure/RAG metadata fields -- as repo-summary output.

Each repo is analysed in two passes: the first finds every store and agent,
the second re-analyses the files that import one of them from another file
(see _collect_exports), so a write, read, call or `Agent(memory=kb)` link
made in a different file from the creation is attributed to that specific
store/agent.

KNOWN LIMITATIONS (disclosed, not hidden):
  - Cross-file resolution is ONE hop through a direct named import
    (`from util import client`, `import { kb } from "./store"`). A store
    that reaches its user through a function parameter, a return value, a
    re-export (`export * from`), a default export or a tsconfig path alias
    is still not linked, and shared_across_agents / rag_writers /
    rag_readers under-count in exactly those situations.
  - Aliased imports (`from chromadb import Client as ChromaClient`) are not
    resolved back to their canonical constructor name, so both agent and
    store detection can miss aliased constructor calls. Same root cause as
    the framework-attribution tie noted in CompiledCategory's docstring --
    both need import-statement-based resolution to fully close.
  - Two frameworks sharing an IDENTICAL bare pattern (e.g. Agno and CrewAI
    both listing "Agent(") cannot be disambiguated by pattern specificity
    alone; this is a tie that import-based resolution would also fix.
"""

import argparse
import gc
import io
import os
import re
import sys
import tarfile
import time
from pathlib import Path

from . import js_ast
from .github_fetcher import GitHubClient, GITHUB_API, _parse_owner_repo
from .incremental_json import IncrementalJSONArrayWriter, already_processed_keys
from .detector import PatternDetector, EXTENSION_LANGUAGE_MAP
from .skills import skill_finding
from .repo_summary import _store_id, merge_file_results, other_findings, python_module_keys, summarize
from .util import RunMetadata, timestamped_results_path, utc_now_iso


_PACKAGE_DIR = Path(__file__).parent
_DEFAULT_PATTERNS_PATH = _PACKAGE_DIR / "data" / "patterns_verified.json"
_DEFAULT_RESULTS_DIR = _PACKAGE_DIR.parent / "output" / "scan_results"

EXCLUDED_DIR_NAMES = {
    ".git", "node_modules", "__pycache__", ".venv", "venv", "env",
    "dist", "build", ".next", ".turbo", "site-packages", ".mypy_cache",
    ".pytest_cache", "coverage", ".tox", "vendor", "test", "tests", "evals",
    "examples", "example", "demo", "demos", "tutorial", "tutorials",
    "showcase", "cookbook",
    # test suites and fixtures under other names (Jest's __tests__ /
    # __mocks__, end-to-end suites, benchmark harnesses)
    "__tests__", "__mocks__", "__fixtures__", "fixtures", "e2e",
    "benchmark", "benchmarks",
}
RELEVANT_EXTENSIONS = set(EXTENSION_LANGUAGE_MAP.keys())

# Test files colocated next to source (not inside test/tests dirs) -- confirmed a major over-count source, e.g. getpaseo/paseo's agent-manager.test.ts alone contributed 180 of its 609 detected "agents".
EXCLUDED_FILENAME_RE = re.compile(
    r"\.(?:test|spec)\.[cm]?[jt]sx?$|(?:^|/)test_[^/]+\.py$|_test\.py$", re.IGNORECASE
)


def fetch_tarball_bytes(client, owner, repo, ref="HEAD"):
    resp = client._get(f"{GITHUB_API}/repos/{owner}/{repo}/tarball/{ref}")
    if resp is None or resp.status_code != 200:
        code = resp.status_code if resp is not None else "no response"
        return None, f"tarball fetch failed ({code})"
    return resp.content, None


def iter_tarball_source_files(tar_bytes):
    with tarfile.open(fileobj=io.BytesIO(tar_bytes), mode="r:gz") as tar:
        members = tar.getmembers()
        if not members:
            return
        top = members[0].name.split("/")[0]
        for member in members:
            if not member.isfile():
                continue
            name = member.name
            if not name.startswith(top + "/"):
                continue
            rel = name[len(top) + 1:]
            if not rel:
                continue
            if any(part in EXCLUDED_DIR_NAMES for part in rel.split("/")):
                continue
            if EXCLUDED_FILENAME_RE.search(rel):
                continue

            suffix = Path(rel).suffix.lower()
            is_relevant = suffix in RELEVANT_EXTENSIONS
            if not is_relevant and Path(rel).name == "SKILL.md":
                f = tar.extractfile(member)
                text = f.read().decode("utf-8", errors="replace") if f is not None else None
                yield rel, text, member.size, False  # read for skills.skill_finding, not analysed
                continue
            if not is_relevant:
                yield rel, None, member.size, False
                continue

            f = tar.extractfile(member)
            if f is None:
                yield rel, None, member.size, True
                continue
            try:
                raw = f.read()
            except Exception:
                yield rel, None, member.size, True
                continue
            text = raw.decode("utf-8", errors="replace")
            yield rel, text, member.size, True


def _collect_exports(results):
    """
    First-pass output -> the external_exports table analyze_source takes:
    {"stores": {module: {var: framework}}, "agents": {...},
     "store_ids": {module: {var: "file:line:col"}}}.

    `module` is each dotted path the file can be imported as (Python) or its
    repo-relative path (JS/TS). Built from store_vars/agent_vars, so a
    handle (`kb = client.get_collection(..)`) is importable like the store
    itself. Only a plain variable can be imported by name, so `self.kb` /
    `this.kb` are not exported. When two files could both be the `store` in
    `from store import kb`, that name is dropped rather than guessed.
    """
    exports = {"stores": {}, "agents": {}, "store_ids": {}}
    owner, ambiguous = {}, set()

    def put(kind, module, var, value, rel):
        if owner.setdefault((kind, module, var), rel) != rel:
            ambiguous.add((module, var))
        exports[kind].setdefault(module, {}).setdefault(var, value)

    for rel, result in results.items():
        modules = python_module_keys(rel) if result.language == "python" else {rel}
        for module in modules:
            for var, (framework, ref) in result.store_vars.items():
                if "." not in var and ref is not None:
                    put("stores", module, var, framework, rel)
                    put("store_ids", module, var, _store_id(rel, ref), rel)
            for var, framework in result.agent_vars.items():
                if "." not in var:
                    put("agents", module, var, framework, rel)
    for module, var in ambiguous:
        for table in exports.values():
            table.get(module, {}).pop(var, None)
    return {kind: {m: v for m, v in table.items() if v} for kind, table in exports.items()}


def _export_import_hint(exports):
    """Cheap text prefilter for the second pass: a regex matching an import
    line that could name an exporting module, so only those files are
    analysed twice. None when nothing is exported."""
    python_names, js_names = set(), set()
    for table in (exports["stores"], exports["agents"]):
        for module in table:
            if "/" in module or Path(module).suffix:
                stem = Path(module).stem
                js_names.add(Path(module).parent.name if stem == "index" else stem)
            else:
                python_names.add(module.rpartition(".")[2])
    parts = []
    if python_names:
        names = "|".join(sorted(map(re.escape, python_names)))
        parts.append(rf"^[ \t]*(?:from|import)[ \t][^\n]*\b(?:{names})\b")
    if js_names:
        names = "|".join(sorted(map(re.escape, js_names - {""})))
        parts.append(rf"""['"]\.{{1,2}}/[^'"\n]*(?:{names})""")
    return re.compile("|".join(parts), re.MULTILINE) if parts else None


def scan_tarball(detector, tar_bytes):
    """Analyse every source file of one repo tarball, in two passes, and
    combine the per-file results into the repo-level radar_summary
    (repo_summary.py).

    Pass 1 analyses every file. Pass 2 re-analyses only the files that
    import a store or agent another file created (_collect_exports), so a
    write, read or call made in a different file from the creation is
    attributed to that specific store/agent.
    """
    total_files = 0
    skill_findings = []
    results = {}  # rel -> FileResult, in tarball order

    # Supply local JS/TS modules for tools passed through imported factories.
    javascript_sources = {
        rel: text for rel, text, size, relevant in iter_tarball_source_files(tar_bytes)
        if relevant and text is not None and size <= detector.max_file_size_bytes
        and EXTENSION_LANGUAGE_MAP.get(Path(rel).suffix.lower()) == "javascript"
    }
    seen_skill_files = set()
    for rel, text, size_bytes, is_relevant in iter_tarball_source_files(tar_bytes):
        total_files += 1
        if (Path(rel).name == "SKILL.md" and rel not in seen_skill_files
                and size_bytes <= detector.max_file_size_bytes):
            seen_skill_files.add(rel)
            skill_findings.append(skill_finding(rel, text))
        if not is_relevant or text is None:
            continue

        result = detector.analyze_source(text, rel, size_bytes=size_bytes,
                                         javascript_sources=javascript_sources)
        if result.skipped_reason:
            continue
        results[rel] = result

    # Second pass: files importing a store/agent another file created.
    exports = _collect_exports(results)
    hint = _export_import_hint(exports)
    if hint is not None:
        for rel, text, size_bytes, is_relevant in iter_tarball_source_files(tar_bytes):
            if rel in results and text is not None and hint.search(text):
                results[rel] = detector.analyze_source(
                    text, rel, size_bytes=size_bytes,
                    javascript_sources=javascript_sources, external_exports=exports)

    repo = merge_file_results(results, skill_findings)
    radar_summary = summarize(repo)
    return {
        "total_files": total_files,
        "files_scanned": len(results),
        "files_with_parse_errors": repo.files_with_parse_errors,
        "radar_summary": radar_summary,
        # everything else is already in radar_summary's evidence lists
        "other_findings": other_findings(repo),
        # consumed by build_output_record, not meant as final output:
        # framework_comparison reads off the findings (single attribution,
        # already deduplicated) rather than raw pattern-match counts
        "_detected_frameworks": sorted({f["framework"] for f in repo.findings if f.get("framework")}),
        "_imported_frameworks": sorted(repo.imported_frameworks),
        "_framework_call_counts": repo.framework_call_counts,
    }


def build_output_record(entry, scan_result, status, error=None):
    declared = {f["name"] for f in entry.get("frameworks", [])}
    detected = set(scan_result.pop("_detected_frameworks", [])) if scan_result else set()
    imported = set(scan_result.pop("_imported_frameworks", [])) if scan_result else set()
    call_counts = scan_result.pop("_framework_call_counts", {}) if scan_result else {}
    record = {
        "repo_name": entry.get("name"),
        "repo_url": entry.get("url"),
        "stars": entry.get("stars"),
        "declared_frameworks": sorted(declared),
        "status": status,
        "error": error,
        "scanned_at": utc_now_iso(),
    }
    if scan_result:
        # radar_summary goes right after the identifying fields above, so
        # it's the first thing visible when you open a repo's record --
        # everything else (raw per-file data, full site lists) is bulkier
        # and more useful for drilling in later, not for a first glance.
        record["radar_summary"] = scan_result.pop("radar_summary", None)
        record.update(scan_result)
        record["framework_comparison"] = {
            "agrees": sorted(declared & detected),
            "declared_only": sorted(declared - detected),
            "detected_only": sorted(detected - declared),
        }
        # Stricter version of the crawler's dependency filter: declaring or
        # importing a framework is not enough, application code (tests,
        # examples and vendored directories are never scanned) has to call
        # something imported from it. `instantiated` is exactly that: at
        # least one call, decorator or subclass whose name traces back to
        # an import of the framework's package.
        instantiated = set(call_counts)
        record["framework_usage"] = {
            "instantiated": sorted(instantiated),
            "imported_only": sorted(imported - instantiated),
            "declared_only": sorted(declared - imported - instantiated),
            "call_counts": dict(sorted(call_counts.items())),
            "passes_instantiation_filter": bool(instantiated),
        }
    return record


def require_js_parser(allow_no_js=False):
    """Stop before scanning when tree-sitter is missing (plain python3 outside nix-shell)."""
    if js_ast.AVAILABLE:
        return
    msg = (f"tree-sitter is not available ({js_ast.IMPORT_ERROR}), so every "
           ".js/.ts/.tsx file would be skipped without an error. Run inside "
           "nix-shell, or pass --allow-no-js to scan Python only.")
    if not allow_no_js:
        raise SystemExit(f"error: {msg}")
    print(f"warning: {msg}", file=sys.stderr)


def run(repos_json_path, out_path, patterns_path, token, max_file_size_bytes, limit, gc_every,
        allow_no_js=False):
    import json
    require_js_parser(allow_no_js)
    token = token or os.environ.get("GITHUB_TOKEN")
    if not token:
        raise SystemExit("No GitHub token found. Set GITHUB_TOKEN or pass --token.")

    corpus = json.loads(Path(repos_json_path).read_text(encoding="utf-8"))
    repos = corpus["repos"] if isinstance(corpus, dict) and "repos" in corpus else corpus
    if limit:
        repos = repos[:limit]

    client = GitHubClient(token)
    detector = PatternDetector(patterns_path=patterns_path, max_file_size_bytes=max_file_size_bytes)
    meta = RunMetadata(out_path, source="api", patterns_path=patterns_path,
                        repos_json_path=repos_json_path)

    done = already_processed_keys(out_path, key="repo_name")
    if done:
        print(f"Resuming: {len(done)} repos already in {out_path}, skipping those.")
        writer = IncrementalJSONArrayWriter.resume(out_path)
    else:
        writer = IncrementalJSONArrayWriter(out_path, mode="w")

    start = time.time()
    n_total = len(repos)
    n_scanned = n_failed = n_skipped_existing = 0

    try:
        for i, entry in enumerate(repos, 1):
            name = entry.get("name")
            if not name or name in done:
                n_skipped_existing += 1
                continue

            parsed = _parse_owner_repo(name)
            if parsed is None:
                writer.write(build_output_record(entry, None, status="failed",
                                                  error="could not parse owner/repo"))
                n_failed += 1
                print(f"[{i}/{n_total}] BAD NAME     {name}")
                continue
            owner, repo = parsed

            tar_bytes, err = fetch_tarball_bytes(client, owner, repo)
            if err:
                writer.write(build_output_record(entry, None, status="failed", error=err))
                n_failed += 1
                print(f"[{i}/{n_total}] FETCH FAILED {name}: {err}")
                continue

            try:
                scan_result = scan_tarball(detector, tar_bytes)
            except tarfile.TarError as e:
                writer.write(build_output_record(entry, None, status="failed",
                                                  error=f"tarball extract failed: {e}"))
                n_failed += 1
                print(f"[{i}/{n_total}] BAD TARBALL  {name}: {e}")
                continue
            finally:
                del tar_bytes

            record = build_output_record(entry, scan_result, status="scanned")
            writer.write(record)
            n_scanned += 1
            summary = record["radar_summary"]
            print(f"[{i}/{n_total}] scanned      {name:45s} "
                  f"files={scan_result['files_scanned']:5d}  agents={summary['n_agents']:3d}  "
                  f"tools={summary['n_tools']:3d}  stores={summary['n_stores']:3d}")
            del record
            del scan_result

            if i % gc_every == 0:
                gc.collect()
    except KeyboardInterrupt:
        print("\nInterrupted -- closing output file cleanly so it stays valid JSON. "
              "Re-run the same command to resume.")
    finally:
        writer.close()

    elapsed = time.time() - start
    counts = {"scanned": n_scanned, "failed": n_failed,
              "skipped_already_done": n_skipped_existing, "elapsed_seconds": round(elapsed, 1)}
    meta.finish(counts)
    print(f"\nDone in {elapsed:.1f}s. scanned={n_scanned} failed={n_failed} "
          f"skipped(already done)={n_skipped_existing}")
    print(f"Wrote {out_path}")
    print(f"Wrote {meta.path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("repos_json", help="your corpus JSON (metadata + repos[] with frameworks)")
    ap.add_argument("out_json", nargs="?", default=None,
                     help="output path (default: toolkit/output/scan_results/pattern_scan_results_<UTC timestamp>.json)")
    ap.add_argument("--patterns", default=str(_DEFAULT_PATTERNS_PATH))
    ap.add_argument("--token", default=None, help="GitHub PAT (else reads GITHUB_TOKEN env var)")
    ap.add_argument("--max-file-size", type=int, default=2 * 1024 * 1024)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--gc-every", type=int, default=25)
    ap.add_argument("--allow-no-js", action="store_true",
                    help="scan even when tree-sitter is missing (JS/TS files are then skipped)")
    args = ap.parse_args()

    out_json = args.out_json or str(timestamped_results_path(_DEFAULT_RESULTS_DIR))

    run(args.repos_json, out_json, args.patterns, args.token,
        args.max_file_size, args.limit, args.gc_every, args.allow_no_js)


if __name__ == "__main__":
    main()
