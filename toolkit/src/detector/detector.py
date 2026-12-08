"""PatternDetector: entry point for one file -- picks the language analysis
and builds the FileResult (and its flat findings list, results.py)."""

from pathlib import Path

from .. import js_ast
from .frameworks import DEFAULT_MAX_FILE_SIZE_BYTES, EXTENSION_LANGUAGE_MAP
from .javascript.analysis import analyze_javascript
from .markers import detect_agent_markers, detect_tool_definition_markers, detect_tool_use_markers
from .patterns import Patterns
from .python.analysis import analyze_python
from .results import FileResult, build_findings
from .shared.agents import group_custom_agents


class PatternDetector:
    def __init__(self, patterns_path="patterns_verified.json",
                 max_file_size_bytes=DEFAULT_MAX_FILE_SIZE_BYTES):
        self.patterns = Patterns.load(patterns_path)
        self.max_file_size_bytes = max_file_size_bytes

    def _reduce_javascript(self, source, filename, source_lines, javascript_sources, external_exports):
        """JS/TS -> Reduction: the tree-sitter analysis, plus the regex markers."""
        r = analyze_javascript(source, filename, self.patterns, javascript_sources, external_exports)
        r.tool_use_markers = detect_tool_use_markers(source_lines)
        r.agent_markers = detect_agent_markers(source_lines)
        return r

    def analyze_source(self, source, filename, size_bytes=None, external_exports=None,
                       javascript_sources=None):
        """
        external_exports: optional {"stores": {module: {var: framework}},
        "agents": {module: {var: framework}}, "store_ids": {module: {var:
        "file:line:col"}}} collected from a FIRST pass over the repo, letting
        this file resolve a store OR agent it imported from another file
        (`from store import kb`, `from agents import researcher`,
        `import { kb } from "./store"`) -- without it, a write/read/call
        performed in a different file from where the object was created is
        invisible, which systematically under-counts rag_writers,
        rag_readers and agent calls in modular codebases. `module` is a
        dotted path for Python and a repo-relative file path for JS/TS.
        See scan_api._collect_exports for how it's built.
        """
        language = EXTENSION_LANGUAGE_MAP.get(Path(filename).suffix.lower())
        if language is None:
            return FileResult(language=None, skipped_reason="unsupported extension")
        if size_bytes is not None and size_bytes > self.max_file_size_bytes:
            return FileResult(language=language, skipped_reason=f"file too large ({size_bytes} bytes)")
        if language != "python" and not js_ast.AVAILABLE:
            # only reachable with scan_api --allow-no-js
            return FileResult(language=language, skipped_reason="tree-sitter not available")

        source_lines = source.splitlines()
        if language == "python":
            r = analyze_python(source, self.patterns, external_exports=external_exports)
        else:
            r = self._reduce_javascript(source, filename, source_lines,
                                        javascript_sources, external_exports)

        result = FileResult(
            language=language, parse_error=r.parse_error,
            named_agents=r.named_agents, named_stores=r.named_stores,
            store_agent_links=r.store_agent_links, tainted_writes=r.tainted_writes,
            write_sites=r.write_sites, read_sites=r.read_sites, call_sites=r.call_sites,
            imports=r.imports, llm_tool_calls=r.llm_tool_calls,
            tool_use_markers=r.tool_use_markers, agent_markers=r.agent_markers,
            tool_definition_markers=detect_tool_definition_markers(source_lines),
            custom_agents=group_custom_agents(r.llm_tool_calls),
            confirmed_tool_definitions=r.confirmed_tool_definitions,
            framework_uses=r.framework_uses, store_vars=r.store_vars, agent_vars=r.agent_vars,
            tool_interactions=r.tool_interactions,
        )
        result.findings = build_findings(result, source_lines)
        return result
