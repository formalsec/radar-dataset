"""Result types (FileResult, Reduction) and evidence-field helpers."""

from dataclasses import dataclass, field


@dataclass
class FileResult:
    language: str | None
    parse_error: str | None = None
    skipped_reason: str | None = None
    named_agents: list = field(default_factory=list)
    named_stores: list = field(default_factory=list)
    store_agent_links: list = field(default_factory=list)
    tainted_writes: list = field(default_factory=list)
    write_sites: list = field(default_factory=list)
    read_sites: list = field(default_factory=list)
    call_sites: list = field(default_factory=list)
    findings: list = field(default_factory=list)  # everything above, merged into one flat list
    imports: list = field(default_factory=list)  # every import in the file + resolved framework, if any
    llm_tool_calls: list = field(default_factory=list)  # Option A: confirmed OpenAI/Anthropic tools= calls
    tool_use_markers: list = field(default_factory=list)  # custom tool-registration markers (line-located)
    agent_markers: list = field(default_factory=list)  # custom agent-abstraction markers (line-located)
    tool_definition_markers: list = field(default_factory=list)  # Unconfirmed definition markers
    custom_agents: list = field(default_factory=list)  # confirmed hand-rolled agents, see group_custom_agents
    confirmed_tool_definitions: list = field(default_factory=list)  # Confirmed Python tool definitions
    # framework -> {imported module: n}, one per call/decorator/base class
    # whose own name traces back to an import of that framework. This is
    # "the framework is actually used", as opposed to `imports` ("it is
    # imported"); scan_api's framework_usage is built from the two.
    framework_uses: dict = field(default_factory=dict)
    # Every variable that holds a store or agent in this file, handles and
    # aliases included: store_vars[var] = (framework, creation (line, col)
    # or "file:line:col" id), agent_vars[var] = framework. What another file can
    # import by name -- see scan_api._collect_exports.
    store_vars: dict = field(default_factory=dict)
    agent_vars: dict = field(default_factory=dict)
    # Code that USES a tool rather than defining it: a tool invoked directly
    # (`search.invoke(...)`) or an MCP tool called through a client
    # (`session.call_tool(...)`). Binding tools to an agent is recorded on
    # the agent / tool_use findings themselves (tools_bound / tool_names).
    tool_interactions: list = field(default_factory=list)


@dataclass
class Reduction:
    """What a reducer (py_reduce / js_reduce) finds in one file. The detector
    copies these fields into the FileResult; see FileResult for meanings."""
    parse_error: str | None = None
    named_agents: list = field(default_factory=list)
    named_stores: list = field(default_factory=list)
    store_agent_links: list = field(default_factory=list)
    write_sites: list = field(default_factory=list)
    read_sites: list = field(default_factory=list)
    call_sites: list = field(default_factory=list)
    imports: list = field(default_factory=list)
    llm_tool_calls: list = field(default_factory=list)
    tool_use_markers: list = field(default_factory=list)
    agent_markers: list = field(default_factory=list)
    confirmed_tool_definitions: list = field(default_factory=list)
    framework_uses: dict = field(default_factory=dict)
    store_vars: dict = field(default_factory=dict)
    agent_vars: dict = field(default_factory=dict)
    tool_interactions: list = field(default_factory=list)

    @property
    def tainted_writes(self):
        return [w for w in self.write_sites if w["unsanitized"]]


# Evidence attached to every store, read, write, tool definition and tool
# interaction: the import the call resolves to (package = the top-level
# installable name, module = the full import path) and the call's
# arguments as source text, one entry per argument, clipped so a long
# literal can't bloat the output.
_PARAM_MAX_CHARS = 200


def clip_param(text):
    text = " ".join((text or "").split())
    return text if len(text) <= _PARAM_MAX_CHARS else text[:_PARAM_MAX_CHARS - 3] + "..."


def build_findings(result, source_lines):
    """FileResult -> its flat `findings` list: one entry per agent, store,
    call, write, read, tool use, marker, tool definition, tool interaction
    and custom agent, all with the same keys (type, name, framework,
    matched, line, line_content), sorted by line. Meant for reading a file's
    results by eye against the source; radar_summary is computed from the
    structured lists, not from this."""
    def line_content(lineno):
        return source_lines[lineno - 1].strip() if 0 < lineno <= len(source_lines) else None

    def evidence(item):
        """package / module / params, the same three keys everywhere."""
        return {"package": item.get("package"), "module": item.get("module"),
                "params": item.get("params") or []}

    findings = []
    for a in result.named_agents:
        findings.append({
            "type": "agent", "name": a["name"], "framework": a["framework"],
            "matched": a.get("matched_call"), "line": a["line"],
            "line_content": line_content(a["line"]), "tools_bound": a.get("tools_bound"),
            **evidence(a),
        })
    for s in result.named_stores:
        findings.append({
            "type": "store", "name": s["variable"], "framework": s["framework"],
            "matched": s.get("matched_call"), "line": s["line"],
            "line_content": line_content(s["line"]), **evidence(s),
        })
    for c in result.call_sites:
        findings.append({
            "type": "call", "name": c["variable"], "framework": c.get("framework"),
            "matched": f".{c['method']}(", "line": c["line"],
        })
    for w in result.write_sites:
        findings.append({
            "type": "write", "name": w["variable"], "framework": w.get("framework"),
            "matched": f".{w['method']}(", "line": w["line"],
            "unsanitized": w.get("unsanitized"), "store": w.get("store"),
            "line_content": line_content(w["line"]),
            # package/module are the STORE's; repo_summary fills them in from the store
            "package": None, "module": None, "params": w.get("params") or [],
        })
    for r in result.read_sites:
        findings.append({
            "type": "read", "name": r["variable"], "framework": r.get("framework"),
            "matched": f".{r['method']}(", "line": r["line"], "store": r.get("store"),
            "line_content": line_content(r["line"]),
            "package": None, "module": None, "params": r.get("params") or [],
        })
    # tool_use, from two sources:
    #   1. confirmed: tools= handed to a real OpenAI/Anthropic client
    #   2. marker: a custom tool-registration convention (no framework
    #      import to confirm it against -- framework stays null)
    for t in result.llm_tool_calls:
        findings.append({
            "type": "tool_use", "name": t["variable"], "framework": t["framework"],
            "matched": t.get("matched_call") or "tools=", "line": t["line"],
            "line_content": line_content(t["line"]), "tool_names": t.get("tool_names"),
            **evidence(t),
        })
    for m in result.tool_use_markers:
        findings.append({
            "type": "tool_use", "name": None, "framework": None,
            "matched": m["matched"], "line": m["line"],
            "line_content": line_content(m["line"]),
        })
    # agent_marker: a hand-rolled agent abstraction, located but never
    # confirmed -- framework stays null and it does NOT feed n_agents.
    for m in result.agent_markers:
        findings.append({
            "type": "agent_marker", "name": None, "framework": None,
            "matched": m["matched"], "line": m["line"],
            "line_content": line_content(m["line"]),
        })
    for m in result.tool_definition_markers:
        findings.append({
            "type": "tool_definition", "name": None, "framework": None,
            "matched": m["matched"], "line": m["line"],
            "line_content": line_content(m["line"]),
        })
    for t in result.confirmed_tool_definitions:
        findings.append({
            "type": "confirmed_tool_definition", "name": t["name"], "framework": t["framework"],
            "matched": t.get("matched_call"), "line": t["line"],
            "line_content": line_content(t["line"]), **evidence(t),
        })
    for t in result.tool_interactions:
        findings.append({
            "type": "tool_interaction", "kind": t["kind"], "name": t.get("tool"),
            "framework": t["framework"], "matched": t["matched_call"], "line": t["line"],
            "line_content": line_content(t["line"]), "variable": t["variable"], **evidence(t),
        })
    # custom_agent: a hand-rolled agent, confirmed only by real tool-calling
    # evidence (llm_tool_calls) and counted as n_custom_agents, not n_agents.
    for c in result.custom_agents:
        findings.append({
            "type": "custom_agent", "name": c["variable"], "framework": c["framework"],
            "matched": c.get("matched_call"), "line": c["line"],
            "line_content": line_content(c["line"]), "tool_names": c.get("tool_names"),
        })
    findings.sort(key=lambda f: f["line"])
    return findings
