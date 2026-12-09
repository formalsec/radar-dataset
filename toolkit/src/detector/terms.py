"""Detection term lists, loaded from toolkit/src/patterns/terms/*.toml.

The CALL patterns (`Agent(`, `.add_documents(`, `@tool`, ...) are in
patterns/*.md and go through pattern_index; the lists around them -- which
framework an import belongs to, store/retriever/tool method names, LLM SDK
clients, taint keywords -- are in patterns/terms/. Each module that uses a
list loads it from here into a constant with the same name as before, with a
comment pointing at the TOML file.
"""

import tomllib
from pathlib import Path

TERMS_DIR = Path(__file__).resolve().parent.parent / "patterns" / "terms"


def _load(name):
    with open(TERMS_DIR / f"{name}.toml", "rb") as f:
        return tomllib.load(f)


FRAMEWORKS = _load("frameworks")
AGENTS = _load("agents")
LLM_CLIENTS = _load("llm_clients")
RAG = _load("rag")
TOOLS = _load("tools")
SKILLS = _load("skills")
