"""
aggregate.py

Reads a scan_api.py output file (a JSON array of per-repo records, possibly
still being written to) and reports n_agents/n_tools/n_skills per repo plus
totals across the corpus. Uses incremental_json.repair_and_load so it also
works on a scan that's still in progress -- any trailing partial record is
dropped rather than crashing the load.

This is the counting step of the pipeline. --repos restricts it to the
repositories that survived the earlier filters, and the CSV (one row per
repo) plus the totals JSON (corpus totals and the per-count distributions)
are what the charts are built from.

Run with:
    python -m toolkit.src.aggregate toolkit/output/scan_results/full_corpus_scan.json
    python -m toolkit.src.aggregate <scan.json> --repos <surviving repos> --require-instantiation
"""

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

from .incremental_json import repair_and_load
from .repo_summary import SKILL_ORIGINS
from .util import utc_now_compact

COUNT_FIELDS = ("n_agents", "n_custom_agents", "n_tools", "n_skills", "n_stores",
                "n_rag_interactions", "n_tool_definitions", "n_tool_interactions")
# Per-repo counts for RAG and tools, on top of the original columns.
RAG_TOOL_FIELDS = ("n_rag_writes", "n_rag_reads", "n_rag_interactions", "n_tool_definitions",
                   "n_tool_interactions", "n_tool_bindings", "n_tool_invocations", "n_mcp_tool_calls")
SKILL_FIELDS = ("repo_name", "name", "origin", "file", "sha256", "n_repos_same_content",
                "n_copies_same_content", "n_repos_same_name", "unique", "added_at")
ELEMENT_FIELDS = ("repo_name", "element", "name", "framework", "backend", "package", "module",
                  "pattern", "file", "line", "line_content", "params", "store", "added_at")


def iter_elements(record):
    """One row per identified RAG/tool element of a scanned repo, with the
    evidence kept for every count: line of code, file, package, framework,
    pattern and parameters (a JSON array). element is one of rag_store,
    rag_write, rag_read, tool_definition, tool_bind_agent, tool_bind_model,
    tool_invoke, tool_mcp_call."""
    rs = record["radar_summary"]

    def row(element, e, **extra):
        return {"repo_name": record.get("repo_name"), "element": element, "name": e.get("name"),
                "framework": e.get("framework"), "backend": e.get("backend"),
                "package": e.get("package"), "module": e.get("module"), "pattern": e.get("matched"),
                "file": e.get("file"), "line": e.get("line"), "line_content": e.get("line_content"),
                "params": json.dumps(e.get("params") or [], ensure_ascii=False),
                "store": e.get("store"), "added_at": e.get("added_at"), **extra}

    for s in rs.get("store_evidence", []):
        yield row("rag_store", {**s, "name": s.get("variable"), "store": s.get("id")})
    for e in rs.get("rag_interaction_evidence", []):
        yield row(f"rag_{e['kind']}", e)
    for e in rs.get("tool_definition_sites", []):
        yield row("tool_definition", e)
    for e in rs.get("tool_interaction_evidence", []):
        yield row(f"tool_{e['kind']}", {**e, "name": ", ".join(e.get("tools") or []) or e.get("name")})


class SkillIndex:
    """Across the counted repos: which repos (and how many copies) have each
    skill content (sha256 of the normalized SKILL.md), and which repos have
    a skill with each name (case-insensitive)."""

    def __init__(self, records):
        self.repos_by_content = {}
        self.copies_by_content = Counter()
        self.repos_by_name = {}
        for record in records:
            for e in record["radar_summary"].get("skill_evidence") or []:
                self.repos_by_content.setdefault(e.get("sha256"), set()).add(record["repo_name"])
                self.copies_by_content[e.get("sha256")] += 1
                if e.get("name"):
                    self.repos_by_name.setdefault(e["name"].lower(), set()).add(record["repo_name"])

    def is_unique(self, e):
        """The content appears in no other repository (copies inside the same
        repo, e.g. .claude/skills and .agents/skills, don't count)."""
        return len(self.repos_by_content.get(e.get("sha256"), ())) == 1


def skill_rows(records, index):
    """One row per skill (SKILL.md), with how widely its content and its name
    are shared across the counted repos."""
    for record in records:
        for e in record["radar_summary"].get("skill_evidence") or []:
            sha = e.get("sha256")
            yield {"repo_name": record["repo_name"], "name": e.get("name"), "origin": e.get("origin"),
                   "file": e.get("file"), "sha256": sha,
                   "n_repos_same_content": len(index.repos_by_content.get(sha, ())),
                   "n_copies_same_content": index.copies_by_content[sha],
                   "n_repos_same_name": len(index.repos_by_name.get((e.get("name") or "").lower(), ())),
                   "unique": index.is_unique(e), "added_at": e.get("added_at")}


def skill_totals(records, index):
    skills = [e for r in records for e in r["radar_summary"].get("skill_evidence") or []]
    shared = sorted(((len(repos), sha) for sha, repos in index.repos_by_content.items() if len(repos) > 1),
                    reverse=True)
    names = {}
    for e in skills:
        names.setdefault(e.get("sha256"), Counter())[e.get("name")] += 1
    return {
        **{f"total_n_skills_{origin}": sum(1 for e in skills if e.get("origin") == origin)
           for origin in SKILL_ORIGINS},
        "total_n_distinct_skill_contents": len(index.repos_by_content),
        "total_n_skills_unique": sum(1 for e in skills if index.is_unique(e)),
        "total_n_skills_shared": sum(1 for e in skills if not index.is_unique(e)),
        "n_skill_contents_shared": len(shared),
        "most_shared_skills": [{"name": names[sha].most_common(1)[0][0], "sha256": sha, "n_repos": n}
                               for n, sha in shared[:25]],
    }


def api_catalogue(records):
    """element -> framework -> pattern -> {occurrences, repos}: which API of
    each framework is used to create / interact with RAG stores and tools."""
    cat, repos = {}, {}
    for record in records:
        for e in iter_elements(record):
            key = (e["element"], e["framework"] or "unattributed", e["pattern"] or "?")
            slot = cat.setdefault(key[0], {}).setdefault(key[1], {}).setdefault(key[2], {"occurrences": 0, "repos": 0})
            slot["occurrences"] += 1
            repos.setdefault(key, set()).add(record.get("repo_name"))
    for (element, framework, pattern), names in repos.items():
        cat[element][framework][pattern]["repos"] = len(names)
    return {element: {framework: dict(sorted(patterns.items(), key=lambda kv: -kv[1]["occurrences"]))
                      for framework, patterns in sorted(by_fw.items())}
            for element, by_fw in sorted(cat.items())}


def _repo_key(value):
    """`https://github.com/Owner/Repo(.git)` or `Owner/Repo` -> "owner/repo"."""
    value = (value or "").strip().rstrip("/").removesuffix(".git")
    return "/".join(value.split("/")[-2:]).lower()


def load_repo_filter(path):
    """
    The repositories to keep, as a set of "owner/repo" keys. Accepts what
    the earlier pipeline steps write:
      - a text file with one URL or owner/repo per line
      - a JSON list of URLs, or of objects with a url/name field
      - a manifest ({"repos": [...]}, e.g. dataset/all_repos.json)
      - a classifier output ({"results": [{"url", "classification"}]}),
        of which only the entries classified "app" are kept
    """
    text = Path(path).read_text(encoding="utf-8")
    if not path.endswith(".json"):
        return {_repo_key(line) for line in text.splitlines() if line.strip()}
    data = json.loads(text)
    if isinstance(data, dict):
        data = data.get("results") or data.get("repos") or data.get("urls") or []
    keep = set()
    for entry in data:
        if isinstance(entry, str):
            keep.add(_repo_key(entry))
        elif entry.get("classification", "app") == "app":
            keep.add(_repo_key(entry.get("url") or entry.get("repo_url")
                               or entry.get("name") or entry.get("repo_name")))
    return keep - {""}


def parse_args():
    output_timestamp = utc_now_compact()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scan_json", help="output file from scan_api.py")
    ap.add_argument("--csv", default=f"toolkit/output/aggregate_results/out_{output_timestamp}.csv",
                    help="write per-repo counts to this CSV path (default: timestamped file in toolkit/output/aggregate_results)")
    ap.add_argument("--totals-json", default=f"toolkit/output/aggregate_results/app_corpus_totals_{output_timestamp}.json",
                    help="write corpus-wide totals to this JSON path (default: timestamped file in toolkit/output/aggregate_results)")
    ap.add_argument("--elements-csv", default=f"toolkit/output/aggregate_results/elements_{output_timestamp}.csv",
                    help="write one row per identified RAG/tool element with its evidence (see iter_elements)")
    ap.add_argument("--api-json", default=f"toolkit/output/aggregate_results/api_catalogue_{output_timestamp}.json",
                    help="write, per element type and framework, the APIs (patterns) used and in how many repos")
    ap.add_argument("--skills-csv", default=f"toolkit/output/aggregate_results/skills_{output_timestamp}.csv",
                    help="write one row per skill (SKILL.md) with its origin and how many repos share it")
    ap.add_argument("--top", type=int, default=20, help="how many repos to print, ranked by n_agents (default 20)")
    ap.add_argument("--repos", default=None,
                    help="only count repositories listed in this file: a URL list, a manifest, or a "
                         "classifier output (its \"app\" entries). See load_repo_filter.")
    ap.add_argument("--require-instantiation", action="store_true",
                    help="only count repositories whose code actually calls a tracked framework "
                         "(framework_usage.passes_instantiation_filter), not just imports or declares one")
    return ap.parse_args()


def select_records(records, repos_path=None, require_instantiation=False):
    """Apply --repos and --require-instantiation -> (records kept, number
    dropped for not instantiating a framework)."""
    if repos_path:
        keep = load_repo_filter(repos_path)
        n_before = len(records)
        records = [r for r in records if _repo_key(r.get("repo_url") or r.get("repo_name")) in keep]
        print(f"--repos: {len(records)} of {n_before} records are in {repos_path} ({len(keep)} listed)")
    n_not_instantiating = 0
    if require_instantiation:
        # Every scanned record, not just one: a scan resumed from an older
        # file mixes records with and without the field, and the ones
        # without would silently be dropped as "not instantiating".
        missing = [r for r in records if r.get("status") == "scanned" and "framework_usage" not in r]
        if missing:
            raise SystemExit(f"--require-instantiation: {len(missing)} scanned records have no framework_usage "
                             f"(e.g. {missing[0].get('repo_name')}); re-run scan_api on them first.")
        dropped = [r for r in records if r.get("status") == "scanned"
                   and not r.get("framework_usage", {}).get("passes_instantiation_filter")]
        n_not_instantiating = len(dropped)
        dropped_ids = {id(r) for r in dropped}
        records = [r for r in records if id(r) not in dropped_ids]
        print(f"--require-instantiation: dropped {n_not_instantiating} repos that never call a tracked framework")
    return records, n_not_instantiating


REPO_FIELDS = ("repo_name", "repo_url", "stars", "n_agents", "n_custom_agents", "n_tools", "n_skills",
               *(f"n_skills_{origin}" for origin in SKILL_ORIGINS), "n_distinct_skills", "n_skills_unique",
               "n_tool_definition_markers", "has_rag", "n_stores", *RAG_TOOL_FIELDS,
               "passes_instantiation_filter")


def repo_rows(scanned, skill_index=None):
    """One row per scanned repo (the per-repo CSV), most agents first."""
    skill_index = skill_index or SkillIndex(scanned)
    rows = []
    for r in scanned:
        rs = r["radar_summary"]
        rows.append({
            "repo_name": r.get("repo_name"),
            "repo_url": r.get("repo_url"),
            "stars": r.get("stars"),
            "n_agents": rs.get("n_agents", 0),
            "n_custom_agents": rs.get("n_custom_agents", 0),
            "n_tools": rs.get("n_tools", 0),
            "n_skills": rs.get("n_skills", 0),
            **{f"n_skills_{origin}": rs.get(f"n_skills_{origin}", 0) for origin in SKILL_ORIGINS},
            "n_distinct_skills": rs.get("n_distinct_skills", 0),
            "n_skills_unique": sum(1 for e in rs.get("skill_evidence") or [] if skill_index.is_unique(e)),
            "n_tool_definition_markers": rs.get("n_tool_definition_markers", 0),
            "has_rag": rs.get("has_rag", False),
            "n_stores": rs.get("n_stores", 0),
            **{field: rs.get(field, 0) for field in RAG_TOOL_FIELDS},
            "passes_instantiation_filter": r.get("framework_usage", {}).get("passes_instantiation_filter"),
        })
    rows.sort(key=lambda x: x["n_agents"], reverse=True)
    return rows


def corpus_totals(rows, *, n_in_file, n_counted, n_not_instantiating, n_failed, skills=None):
    """The totals JSON: corpus totals plus, per count, how many repos have each value."""
    return {
        "repos_in_file": n_in_file,
        "repos_counted": n_counted,
        "repos_dropped_not_instantiating": n_not_instantiating,
        "repos_scanned": len(rows),
        "repos_failed": n_failed,
        "total_n_agents": sum(x["n_agents"] for x in rows),
        "total_n_custom_agents": sum(x["n_custom_agents"] for x in rows),
        "total_n_tools": sum(x["n_tools"] for x in rows),
        "total_n_skills": sum(x["n_skills"] for x in rows),
        **(skills or {}),
        "repos_with_at_least_1_agent": sum(1 for x in rows if x["n_agents"] > 0),
        "repos_with_at_least_1_tool": sum(1 for x in rows if x["n_tools"] > 0),
        "repos_with_at_least_1_skill": sum(1 for x in rows if x["n_skills"] > 0),
        "repos_with_rag": sum(1 for x in rows if x["has_rag"]),
        "total_n_stores": sum(x["n_stores"] for x in rows),
        **{f"total_{field}": sum(x[field] for x in rows) for field in RAG_TOOL_FIELDS},
        "repos_with_rag_interactions": sum(1 for x in rows if x["n_rag_interactions"]),
        "repos_with_tool_definitions": sum(1 for x in rows if x["n_tool_definitions"]),
        "repos_with_tool_interactions": sum(1 for x in rows if x["n_tool_interactions"]),
        # value -> number of repos with that value, for histograms
        "distributions": {
            field: {str(value): n for value, n in sorted(Counter(x[field] for x in rows).items())}
            for field in COUNT_FIELDS
        },
    }


def print_report(rows, totals, failed, top):
    print(f"Records counted: {totals['repos_counted']}  (scanned={len(rows)}, failed={len(failed)})\n")

    print(f"{'repo_name':<50} {'stars':>8} {'n_agents':>9} {'n_custom':>9} {'n_tools':>8} {'n_skills':>8} {'has_rag':>8}")
    for x in rows[:top]:
        print(f"{x['repo_name']:<50} {x['stars'] or 0:>8} {x['n_agents']:>9} "
              f"{x['n_custom_agents']:>9} {x['n_tools']:>8} {x['n_skills']:>8} {str(x['has_rag']):>8}")
    if len(rows) > top:
        print(f"... ({len(rows) - top} more repos, use --top to see more or --csv for the full table)")

    print("\n--- Corpus totals ---")
    print(f"repos scanned:                {len(rows)}")
    print(f"repos failed:                 {len(failed)}")
    print(f"total n_agents:               {totals['total_n_agents']}")
    print(f"total n_custom_agents:        {totals['total_n_custom_agents']}")
    print(f"total n_tools:                {totals['total_n_tools']}")
    print(f"total n_skills:               {totals['total_n_skills']}")
    if "total_n_skills_unique" in totals:
        print(f"  by origin:                  " + ", ".join(
            f"{o} {totals[f'total_n_skills_{o}']}" for o in SKILL_ORIGINS))
        print(f"  unique / shared:            {totals['total_n_skills_unique']} / {totals['total_n_skills_shared']}")
    print(f"repos with >=1 agent:         {totals['repos_with_at_least_1_agent']}")
    print(f"repos with >=1 tool:          {totals['repos_with_at_least_1_tool']}")
    print(f"repos with >=1 skill:         {totals['repos_with_at_least_1_skill']}")
    print(f"repos with RAG/memory store:  {totals['repos_with_rag']}")

    if failed:
        print(f"\n--- Failed repos ({len(failed)}) ---")
        for r in failed:
            print(f"  {r.get('repo_name')}: {r.get('error')}")


def write_csv(path, fieldnames, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        n = 0
        for row in rows:
            writer.writerow(row)
            n += 1
    return n


def write_json(path, data, **kwargs):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, **kwargs)


def main():
    args = parse_args()
    records = repair_and_load(args.scan_json)
    n_in_file = len(records)
    records, n_not_instantiating = select_records(records, args.repos, args.require_instantiation)
    scanned = [r for r in records if r.get("status") == "scanned" and r.get("radar_summary")]
    failed = [r for r in records if r.get("status") != "scanned"]

    skill_index = SkillIndex(scanned)
    rows = repo_rows(scanned, skill_index)
    totals = corpus_totals(rows, n_in_file=n_in_file, n_counted=len(records),
                           n_not_instantiating=n_not_instantiating, n_failed=len(failed),
                           skills=skill_totals(scanned, skill_index))
    print_report(rows, totals, failed, args.top)

    if args.csv:
        write_csv(args.csv, REPO_FIELDS, rows)
        print(f"\nWrote per-repo CSV to {args.csv}")
    if args.totals_json:
        write_json(args.totals_json, totals)
        print(f"Wrote corpus totals to {args.totals_json}")
    if args.elements_csv:
        n = write_csv(args.elements_csv, ELEMENT_FIELDS, (e for r in scanned for e in iter_elements(r)))
        print(f"Wrote {n} RAG/tool elements to {args.elements_csv}")
    if args.skills_csv:
        n = write_csv(args.skills_csv, SKILL_FIELDS, skill_rows(scanned, skill_index))
        print(f"Wrote {n} skills to {args.skills_csv}")
    if args.api_json:
        write_json(args.api_json, api_catalogue(scanned), ensure_ascii=False)
        print(f"Wrote the API catalogue to {args.api_json}")

if __name__ == "__main__":
    sys.exit(main())
