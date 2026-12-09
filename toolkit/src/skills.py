"""SKILL.md files: the skill's name, where it comes from (origin), and a hash
of its content, so identical copies can be found across repositories
(aggregate.skill_rows). Terms in patterns/terms/skills.toml."""

import hashlib
import re

from .detector.terms import SKILLS

DOCS_DIRS = frozenset(SKILLS["docs_dirs"])
_VERSION_DIR_RE = re.compile(SKILLS["version_dir_regex"])
_FRONT_MATTER_RE = re.compile(r"\A---[ \t]*\n(.*?)\n---[ \t]*(?:\n|\Z)", re.S)
_NAME_RE = re.compile(r"^name[ \t]*:[ \t]*(.+?)[ \t]*$", re.M)


def skill_origin(rel):
    """coding_assistant (under a hidden directory), docs, or project."""
    dirs = rel.split("/")[:-1]
    if any(d.startswith(".") for d in dirs):
        return "coding_assistant"
    if any(d.lower() in DOCS_DIRS for d in dirs):
        return "docs"
    return "project"


def normalize(text):
    """Line endings, trailing spaces and surrounding blank lines don't make
    two copies of a skill different."""
    lines = [line.rstrip() for line in text.replace("\r\n", "\n").replace("\r", "\n").split("\n")]
    return "\n".join(lines).strip("\n")


def skill_name(rel, text):
    """The front matter's `name:`, else the skill's folder (skipping a
    version folder such as `1.0.0/`)."""
    match = _FRONT_MATTER_RE.match(text or "")
    if match:
        name = _NAME_RE.search(match.group(1))
        if name and name.group(1).strip("'\""):
            return name.group(1).strip("'\"")
    dirs = rel.split("/")[:-1]
    while dirs and _VERSION_DIR_RE.match(dirs[-1]):
        dirs.pop()
    return dirs[-1] if dirs else None


def skill_finding(rel, text):
    text = normalize(text if text is not None else "")
    return {
        "type": "skill", "name": skill_name(rel, text), "origin": skill_origin(rel),
        "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "framework": None, "matched": "SKILL.md", "source": "file", "file": rel, "line": 1,
    }
