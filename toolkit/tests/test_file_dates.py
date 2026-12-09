import unittest

from toolkit.analysis.fetch_file_dates import add_dates, evidence_files


RECORD = {
    "repo_name": "o/r",
    "radar_summary": {
        "agent_evidence": [{"file": "a.py"}],
        "skill_evidence": [{"file": ".claude/skills/x/SKILL.md"}],
        "rag_interaction_evidence": [{"file": "gone.py"}],
        "tool_definition_sites": [{"file": "a.py"}],
    },
}


class AddDatesTest(unittest.TestCase):
    def test_every_evidence_entry_gets_its_file_date(self):
        record = {**RECORD, "radar_summary": {k: [dict(e) for e in v] for k, v in RECORD["radar_summary"].items()}}
        dates = {"o/r": {"a.py": "2025-03-01T10:00:00+00:00",
                         ".claude/skills/x/SKILL.md": "2026-01-02T00:00:00+00:00", "gone.py": None}}
        self.assertEqual(add_dates([record], dates), (3, 1))
        rs = record["radar_summary"]
        self.assertEqual(rs["agent_evidence"][0]["added_at"], "2025-03-01T10:00:00+00:00")
        self.assertEqual(rs["tool_definition_sites"][0]["added_at"], "2025-03-01T10:00:00+00:00")
        self.assertEqual(rs["skill_evidence"][0]["added_at"], "2026-01-02T00:00:00+00:00")
        self.assertIsNone(rs["rag_interaction_evidence"][0]["added_at"])

    def test_unknown_repo_gets_null_dates(self):
        record = {"repo_name": "x/y", "radar_summary": {"agent_evidence": [{"file": "a.py"}]}}
        self.assertEqual(add_dates([record], {}), (0, 1))
        self.assertIsNone(record["radar_summary"]["agent_evidence"][0]["added_at"])

    def test_evidence_files_include_rag_interactions(self):
        self.assertEqual(evidence_files(RECORD), {"a.py", ".claude/skills/x/SKILL.md", "gone.py"})


if __name__ == "__main__":
    unittest.main()
