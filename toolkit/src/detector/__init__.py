"""Per-file detection of agents, RAG and tools. See toolkit/ARCHITECTURE.md.

    detector.py       PatternDetector.analyze_source(): one file in, FileResult out
    python/           Python files:   analysis.py (walk + order of the steps),
                      agents.py, rag.py, tools.py, llm_clients.py (the rules),
                      syntax.py (AST helpers, no rules)
    javascript/       JS/TS files:    same shape, plus tool_registries.py
                      (MCP/WebMCP registrations) and values.py (name -> value)
    shared/           rules both languages use: agents.py, rag.py, tools.py
    frameworks.py     which framework an import belongs to
    patterns.py       Patterns (every category, loaded once) and matching a call
    results.py        FileResult / Reduction / build_findings
    markers.py        unconfirmed regex markers (never counted)
"""

from .detector import PatternDetector
from .frameworks import DEFAULT_MAX_FILE_SIZE_BYTES, EXTENSION_LANGUAGE_MAP, MODULE_TO_FRAMEWORK
from .patterns import CompiledCategory, Patterns
from .results import FileResult

__all__ = ["PatternDetector", "FileResult", "CompiledCategory", "Patterns", "EXTENSION_LANGUAGE_MAP",
           "DEFAULT_MAX_FILE_SIZE_BYTES", "MODULE_TO_FRAMEWORK"]
