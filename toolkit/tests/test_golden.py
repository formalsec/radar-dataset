"""
Golden regression test for the scanner.

Each directory under fixtures/ is a tiny fake repository. The test packs it
into an in-memory tarball (the same shape GitHub's tarball endpoint returns),
runs scan_api.scan_tarball on it and compares the result with
golden/<fixture>.json. Any change in what the scanner detects, or in the
evidence it records, shows up as a diff.

Run from the project root, inside nix-shell (the JS/TS fixtures need
tree-sitter, and the test fails instead of skipping when it is missing):

    python -m unittest discover -s toolkit/tests -t .

When a change in the output is intended, regenerate the golden files and
review the diff before committing:

    UPDATE_GOLDEN=1 python -m unittest discover -s toolkit/tests -t .
    git diff toolkit/tests/golden
"""

import difflib
import io
import json
import os
import tarfile
import unittest
from pathlib import Path

from toolkit.src import js_ast
from toolkit.src.detector import PatternDetector
from toolkit.src.scan_api import _DEFAULT_PATTERNS_PATH, scan_tarball

HERE = Path(__file__).resolve().parent
FIXTURES = HERE / "fixtures"
GOLDEN = HERE / "golden"
UPDATE = os.environ.get("UPDATE_GOLDEN") == "1"


def make_tarball(repo_dir):
    """Pack repo_dir like GitHub does: one top-level `<owner>-<repo>-<sha>/` dir."""
    buf = io.BytesIO()
    top = f"fixture-{repo_dir.name}-0000000"
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for path in sorted(p for p in repo_dir.rglob("*") if p.is_file()):
            data = path.read_bytes()
            info = tarfile.TarInfo(f"{top}/{path.relative_to(repo_dir).as_posix()}")
            info.size = len(data)
            info.mtime = 0
            tar.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def to_json(result):
    return json.dumps(result, indent=1, sort_keys=True, default=sorted) + "\n"


class GoldenScanTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.detector = PatternDetector(patterns_path=_DEFAULT_PATTERNS_PATH)

    def test_tree_sitter_available(self):
        self.assertTrue(
            js_ast.AVAILABLE,
            "tree-sitter is not importable, so every JS/TS file would be skipped. "
            "Run the tests inside nix-shell.",
        )

    def test_fixtures_match_golden(self):
        fixtures = sorted(p for p in FIXTURES.iterdir() if p.is_dir())
        self.assertTrue(fixtures, "no fixtures found")
        if UPDATE:
            GOLDEN.mkdir(exist_ok=True)
        for repo_dir in fixtures:
            with self.subTest(fixture=repo_dir.name):
                actual = to_json(scan_tarball(self.detector, make_tarball(repo_dir)))
                golden_path = GOLDEN / f"{repo_dir.name}.json"
                if UPDATE:
                    golden_path.write_text(actual, encoding="utf-8")
                    continue
                self.assertTrue(golden_path.exists(),
                                f"missing {golden_path.name}; run with UPDATE_GOLDEN=1")
                expected = golden_path.read_text(encoding="utf-8")
                if actual != expected:
                    diff = "".join(difflib.unified_diff(
                        expected.splitlines(keepends=True), actual.splitlines(keepends=True),
                        fromfile=f"golden/{golden_path.name}", tofile="actual", n=2))
                    self.fail(f"scan output changed for {repo_dir.name}:\n{diff[:6000]}")


if __name__ == "__main__":
    unittest.main()
