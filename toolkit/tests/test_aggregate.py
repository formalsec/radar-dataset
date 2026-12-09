"""
Tests for aggregate.py, the step that turns a scan into the per-repo CSV,
the element CSV, the API catalogue and the corpus totals the paper uses.

The input is three hand-written scan records (a scanned repo with RAG and
tools, a scanned repo that never calls a framework, a failed repo), so every
expected number below can be checked by reading the records.

    python -m unittest discover -s toolkit/tests -t .
"""

import contextlib
import csv
import gzip
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

from toolkit.src import aggregate


def _site(file, line, matched, framework, **extra):
    return {"name": extra.pop("name", None), "framework": framework, "file": file, "line": line,
            "line_content": f"<line {line}>", "package": extra.pop("package", None),
            "module": None, "matched": matched, "params": extra.pop("params", []), **extra}


RAG_REPO = {
    "repo_name": "acme/rag-app", "repo_url": "https://github.com/acme/rag-app", "stars": 50,
    "status": "scanned",
    "framework_usage": {"passes_instantiation_filter": True},
    "radar_summary": {
        "n_agents": 2, "n_custom_agents": 0, "n_tools": 3, "n_skills": 1,
        "n_tool_definition_markers": 0, "has_rag": True, "n_stores": 1,
        "n_rag_writes": 1, "n_rag_reads": 2, "n_rag_interactions": 3,
        "n_tool_definitions": 2, "n_tool_interactions": 2, "n_tool_bindings": 1,
        "n_tool_invocations": 1, "n_mcp_tool_calls": 0,
        "store_evidence": [{**_site("store.py", 3, "Chroma(", "LangChain", package="langchain_community"),
                            "variable": "kb", "id": "store.py:3:5", "backend": "Chroma"}],
        "rag_interaction_evidence": [
            _site("store.py", 9, ".add_documents(", "LangChain", kind="write", store="store.py:3:5"),
            _site("agent.py", 4, ".similarity_search(", "LangChain", kind="read", store="store.py:3:5"),
            _site("agent.py", 7, ".similarity_search(", "LangChain", kind="read", store="store.py:3:5"),
        ],
        "tool_definition_sites": [
            _site("tools.py", 2, "@tool", "LangChain", name="search", params=["query: str"]),
            _site("tools.py", 8, "@tool", "LangChain", name="calc"),
        ],
        "tool_interaction_evidence": [
            _site("agent.py", 12, "create_react_agent(", "LangGraph", kind="bind_agent", tools=["search", "calc"]),
            _site("agent.py", 15, ".invoke(", "LangChain", kind="invoke", tools=["search"]),
        ],
    },
}

IMPORT_ONLY_REPO = {
    "repo_name": "acme/imports-only", "repo_url": "https://github.com/acme/imports-only", "stars": 5,
    "status": "scanned",
    "framework_usage": {"passes_instantiation_filter": False},
    "radar_summary": {"n_agents": 0, "n_custom_agents": 1, "n_tools": 0, "n_skills": 0, "has_rag": False},
}

FAILED_REPO = {"repo_name": "acme/gone", "repo_url": "https://github.com/acme/gone",
               "status": "error", "error": "404"}

RECORDS = [IMPORT_ONLY_REPO, FAILED_REPO, RAG_REPO]


def quiet(fn, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*args, **kwargs)


class RepoFilterTest(unittest.TestCase):
    def test_repo_key_normalises_urls_and_names(self):
        for value in ("https://github.com/Acme/Rag-App", "https://github.com/acme/rag-app.git/",
                      "acme/RAG-APP"):
            self.assertEqual(aggregate._repo_key(value), "acme/rag-app")

    def test_load_repo_filter_formats(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            (tmp / "list.txt").write_text("https://github.com/acme/rag-app\n\nacme/gone\n")
            (tmp / "manifest.json").write_text(json.dumps({"repos": [{"name": "acme/rag-app"}]}))
            (tmp / "classified.json").write_text(json.dumps({"results": [
                {"url": "https://github.com/acme/rag-app", "classification": "app"},
                {"url": "https://github.com/acme/gone", "classification": "library"},
            ]}))
            self.assertEqual(aggregate.load_repo_filter(str(tmp / "list.txt")), {"acme/rag-app", "acme/gone"})
            self.assertEqual(aggregate.load_repo_filter(str(tmp / "manifest.json")), {"acme/rag-app"})
            # only the "app" entries of a classifier output are kept
            self.assertEqual(aggregate.load_repo_filter(str(tmp / "classified.json")), {"acme/rag-app"})

    def test_require_instantiation_drops_only_scanned_non_instantiating(self):
        kept, dropped = quiet(aggregate.select_records, RECORDS, None, True)
        self.assertEqual(dropped, 1)
        self.assertEqual([r["repo_name"] for r in kept], ["acme/gone", "acme/rag-app"])

    def test_require_instantiation_refuses_records_without_the_field(self):
        old = {**RAG_REPO}
        del old["framework_usage"]
        with self.assertRaises(SystemExit):
            quiet(aggregate.select_records, [old], None, True)


class CountsTest(unittest.TestCase):
    def setUp(self):
        self.scanned = [r for r in RECORDS if r.get("status") == "scanned"]
        self.rows = aggregate.repo_rows(self.scanned)

    def test_rows_sorted_by_agents_with_missing_counts_as_zero(self):
        self.assertEqual([r["repo_name"] for r in self.rows], ["acme/rag-app", "acme/imports-only"])
        self.assertEqual(self.rows[1]["n_stores"], 0)
        self.assertEqual(self.rows[1]["n_rag_writes"], 0)
        self.assertEqual(set(self.rows[0]), set(aggregate.REPO_FIELDS))

    def test_totals_and_distributions(self):
        totals = aggregate.corpus_totals(self.rows, n_in_file=3, n_counted=3,
                                         n_not_instantiating=0, n_failed=1)
        self.assertEqual(totals["repos_scanned"], 2)
        self.assertEqual(totals["total_n_agents"], 2)
        self.assertEqual(totals["total_n_custom_agents"], 1)
        self.assertEqual(totals["repos_with_at_least_1_agent"], 1)
        self.assertEqual(totals["repos_with_rag"], 1)
        self.assertEqual(totals["total_n_rag_reads"], 2)
        self.assertEqual(totals["repos_with_tool_interactions"], 1)
        self.assertEqual(totals["distributions"]["n_agents"], {"0": 1, "2": 1})
        self.assertEqual(set(totals["distributions"]), set(aggregate.COUNT_FIELDS))


def _skill(name, sha, origin="project"):
    return {"name": name, "sha256": sha, "origin": origin, "file": f"skills/{name}/SKILL.md"}


SKILL_REPOS = [
    {"repo_name": "a/one", "radar_summary": {"skill_evidence": [
        _skill("pdf", "s1"), _skill("pdf", "s1", "coding_assistant"), _skill("mine", "s2")]}},
    {"repo_name": "b/two", "radar_summary": {"skill_evidence": [_skill("pdf", "s1"), _skill("PDF", "s3")]}},
]


class SkillsTest(unittest.TestCase):
    def setUp(self):
        self.index = aggregate.SkillIndex(SKILL_REPOS)

    def test_rows_count_repos_sharing_content_and_name(self):
        rows = list(aggregate.skill_rows(SKILL_REPOS, self.index))
        self.assertEqual(set(rows[0]), set(aggregate.SKILL_FIELDS))
        by = {(r["repo_name"], r["sha256"]): r for r in rows}
        self.assertEqual(by[("a/one", "s1")]["n_repos_same_content"], 2)
        self.assertEqual(by[("a/one", "s1")]["n_copies_same_content"], 3)
        self.assertEqual(by[("a/one", "s1")]["n_repos_same_name"], 2)  # "pdf" and "PDF"
        self.assertFalse(by[("a/one", "s1")]["unique"])
        self.assertTrue(by[("a/one", "s2")]["unique"])
        self.assertTrue(by[("b/two", "s3")]["unique"])  # same name, different content

    def test_totals(self):
        t = aggregate.skill_totals(SKILL_REPOS, self.index)
        self.assertEqual(t["total_n_skills_project"], 4)
        self.assertEqual(t["total_n_skills_coding_assistant"], 1)
        self.assertEqual(t["total_n_distinct_skill_contents"], 3)
        self.assertEqual(t["total_n_skills_unique"], 2)
        self.assertEqual(t["total_n_skills_shared"], 3)
        self.assertEqual(t["most_shared_skills"], [{"name": "pdf", "sha256": "s1", "n_repos": 2}])


class ElementsTest(unittest.TestCase):
    def test_one_row_per_element(self):
        rows = list(aggregate.iter_elements(RAG_REPO))
        self.assertEqual([r["element"] for r in rows], [
            "rag_store", "rag_write", "rag_read", "rag_read",
            "tool_definition", "tool_definition", "tool_bind_agent", "tool_invoke"])
        store = rows[0]
        self.assertEqual((store["name"], store["store"], store["backend"]), ("kb", "store.py:3:5", "Chroma"))
        self.assertEqual(rows[4]["params"], '["query: str"]')  # params are a JSON array
        self.assertEqual(rows[6]["name"], "search, calc")     # a binding names every tool bound
        for row in rows:
            self.assertEqual(set(row), set(aggregate.ELEMENT_FIELDS))

    def test_api_catalogue_counts_occurrences_and_repos(self):
        other = {"repo_name": "acme/other", "radar_summary": {"rag_interaction_evidence": [
            _site("x.py", 1, ".similarity_search(", "LangChain", kind="read")]}}
        cat = aggregate.api_catalogue([RAG_REPO, other])
        self.assertEqual(cat["rag_read"]["LangChain"][".similarity_search("], {"occurrences": 3, "repos": 2})
        self.assertEqual(cat["tool_definition"]["LangChain"]["@tool"], {"occurrences": 2, "repos": 1})


class CommandLineTest(unittest.TestCase):
    def test_main_writes_all_four_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            scan = tmp / "scan.json"
            scan.write_text(json.dumps(RECORDS))
            out = {name: tmp / name for name in ("repos.csv", "totals.json", "elements.csv", "api.json")}
            argv = ["aggregate", str(scan), "--require-instantiation",
                    "--csv", str(out["repos.csv"]), "--totals-json", str(out["totals.json"]),
                    "--elements-csv", str(out["elements.csv"]), "--api-json", str(out["api.json"])]
            old_argv, sys.argv = sys.argv, argv
            try:
                quiet(aggregate.main)
            finally:
                sys.argv = old_argv

            with open(out["repos.csv"], newline="") as f:
                repos = list(csv.DictReader(f))
            self.assertEqual([r["repo_name"] for r in repos], ["acme/rag-app"])
            totals = json.loads(out["totals.json"].read_text())
            self.assertEqual((totals["repos_in_file"], totals["repos_counted"],
                              totals["repos_dropped_not_instantiating"], totals["repos_failed"]), (3, 2, 1, 1))
            with open(out["elements.csv"], newline="") as f:
                self.assertEqual(len(list(csv.DictReader(f))), 8)
            self.assertIn("tool_bind_agent", json.loads(out["api.json"].read_text()))

    def test_reads_a_gzipped_scan(self):
        with tempfile.TemporaryDirectory() as tmp:
            scan = Path(tmp) / "scan.json.gz"
            with gzip.open(scan, "wt", encoding="utf-8") as f:
                json.dump(RECORDS, f)
            self.assertEqual(aggregate.repair_and_load(str(scan)), RECORDS)


if __name__ == "__main__":
    unittest.main()
