"""Unconfirmed tier: line-regex markers for hand-rolled agent/tool conventions. Never counted as agents or tools."""

import re


# Marker patterns: plain line-based regex, NOT AST-verified like the rest
# of this file. These catch custom, repo-specific conventions that have no
# framework import to confirm them against -- so they're reported as
# located observations (file + line, framework: null), never counted into
# any confirmed metric.
_TOOL_USE_MARKER_PATTERN = re.compile(
    r"tool_registry|ToolRegistry\(|register_tool\(|get_tool_definitions\(|"
    r"handle_function_call\(|discover_builtin_tools\("
)


# Agent markers: a repo building its own agent abstraction rather than
# using a tracked framework's constructor. Word-boundary gated and
# case-insensitive on "agent" so it catches AIAgent/BaseAgent/agent_loop/
# run_agent etc. without firing on unrelated substrings ("management",
# "agenda"). Deliberately broad -- this is the "something agent-shaped is
# here" signal for repos like NousResearch/hermes-agent whose entire
# agent implementation is hand-rolled and therefore invisible to
# framework-based detection.
_AGENT_MARKER_PATTERN = re.compile(
    r"\bclass\s+\w*Agent\w*\b"           # class AIAgent, class BaseAgent
    r"|\bdef\s+\w*agent\w*\s*\("          # def run_agent(, def build_agent(
    r"|(?<![\w.])agents?\s*="             # agent = ..., agents = ... (bare only)
    r"|\bself\.agents?\s*="               # self.agent = ...
    r"|\bagent_loop\b|\brun_conversation\s*\(",
    re.IGNORECASE,
)


# NB the `(?<![\w.])` guard on the assignment case: without it, this fired
# on `user_agent = "Mozilla/5.0"` (an HTTP header, nothing to do with AI
# agents) -- confirmed by testing. The paper's own Section III-B makes the
# same point: "agent" appears in many unrelated contexts (user agents,
# build agents), which is exactly why framework-based detection is the
# primary signal and these markers are only a secondary, unconfirmed one.

_TOOL_DEFINITION_MARKER_PATTERN = re.compile(
    r"@tool\b|@function_tool\b|@agent\.tool\b|@agent\.tool_plain\b|"
    r"@mcp\.tool\b|@server\.call_tool\b|@server\.list_tools\b|"
    r"@controller\.action\b|"
    r"\bBaseTool\b|\bFunctionTool\s*\(|\bQueryEngineTool\s*\(|"
    r"\bStructuredTool\.from_function\s*\(|"
    r"\bnew\s+DynamicStructuredTool\s*\(|\bnew\s+DynamicTool\s*\(|"
    r"\bcreateTool\s*\(|\buseCopilotAction\s*\(|"
    r"\bregisterTool\s*\(|\bserver\.tool\s*\(|"
    r"\bserver\.setRequestHandler\s*\(\s*ListToolsRequestSchema|"
    r"\bserver\.setRequestHandler\s*\(\s*CallToolRequestSchema"
)


def _scan_line_markers(source_lines, pattern):
    """Plain per-line regex scan -> [{line, matched}]. One hit per line
    (the first match), so a single line can't flood the output."""
    hits = []
    for idx, text in enumerate(source_lines, start=1):
        m = pattern.search(text)
        if m:
            hits.append({"line": idx, "matched": m.group(0).strip()})
    return hits


def detect_tool_use_markers(source_lines):
    return _scan_line_markers(source_lines, _TOOL_USE_MARKER_PATTERN)


def detect_agent_markers(source_lines):
    return _scan_line_markers(source_lines, _AGENT_MARKER_PATTERN)


def detect_tool_definition_markers(source_lines):
    return _scan_line_markers(source_lines, _TOOL_DEFINITION_MARKER_PATTERN)
