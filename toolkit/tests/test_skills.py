"""skills.py: origin, name and content hash of a SKILL.md."""
import unittest

from toolkit.src.skills import skill_finding, skill_name, skill_origin


class SkillsTest(unittest.TestCase):
    def test_origin(self):
        self.assertEqual(skill_origin(".claude/skills/x/SKILL.md"), "coding_assistant")
        self.assertEqual(skill_origin("app/.agents/skills/x/SKILL.md"), "coding_assistant")
        self.assertEqual(skill_origin("docs/skills/x/SKILL.md"), "docs")
        self.assertEqual(skill_origin("Website/skills/x/SKILL.md"), "docs")
        self.assertEqual(skill_origin("skills/x/SKILL.md"), "project")
        self.assertEqual(skill_origin("SKILL.md"), "project")

    def test_name_from_front_matter_then_folder(self):
        self.assertEqual(skill_name("skills/x/SKILL.md", "---\nname: 'pdf'\n---\nbody"), "pdf")
        self.assertEqual(skill_name("skills/x/SKILL.md", "# no front matter"), "x")
        self.assertEqual(skill_name("skills/audit/1.0.0/SKILL.md", ""), "audit")
        self.assertEqual(skill_name("skills/audit/v2/SKILL.md", "---\nname:\n---\n"), "audit")
        self.assertIsNone(skill_name("SKILL.md", ""))

    def test_same_content_same_hash(self):
        a = skill_finding("a/SKILL.md", "---\nname: x\n---\nbody\n")
        b = skill_finding("b/SKILL.md", "---\r\nname: x\r\n---\r\nbody   \r\n\r\n")
        c = skill_finding("c/SKILL.md", "---\nname: x\n---\nother body\n")
        self.assertEqual(a["sha256"], b["sha256"])
        self.assertNotEqual(a["sha256"], c["sha256"])
        self.assertEqual(b["name"], "x")  # front matter read after normalizing CRLF


if __name__ == "__main__":
    unittest.main()
