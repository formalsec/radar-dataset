"""Repo-level results: merge one repo's per-file FileResults and compute
its radar_summary (the counts in the paper).

    merge_file_results()   per-file results -> RepoResults (one list per kind,
                           store ids made repo-wide)
    summarize()            RepoResults -> radar_summary, from:
        agents_summary()       n_agents, n_custom_agents and their evidence
        tools_summary()        n_tools, definitions, bindings, invocations, MCP calls
        skills_summary()       SKILL.md files
        rag_summary()          stores, writes, reads, which agents use which store
"""

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

# `llm.bind_tools([...])` is how a LangChain/LangGraph agent hands tools to its
# model; see _drop_framework_bind_tools.
_BIND_TOOLS_FRAMEWORKS = {"LangChain", "LangGraph"}
_BIND_TOOLS_SUFFIXES = ("bind_tools(", "bindTools(")


def _store_id(rel, ref):
    """A store instance's repo-wide id. `ref` is what the detector attaches
    to a site: the creation's (line, col) in this file, or already a
    "file:line:col" id for a store imported from another file. The column
    keeps two stores created on one line apart."""
    if ref is None or isinstance(ref, str):
        return ref
    return f"{rel}:{ref[0]}:{ref[1]}"


def python_module_keys(rel):
    """Every dotted path a Python file can be imported as: `src/app/store.py`
    -> {"store", "app.store", "src.app.store"}. All suffixes, because the
    import root (src layout, a package subdirectory, a relative import whose
    dots ast drops) isn't knowable from the file alone."""
    parts = list(Path(rel).with_suffix("").parts)
    if parts and parts[-1] == "__init__":
        parts.pop()
    return {".".join(parts[i:]) for i in range(len(parts))}


def _is_local_python_import(canonical, local_modules):
    """`from agents import researcher` in a repo with its own agents/
    package is not the OpenAI Agents SDK. `canonical` is module.Symbol or a
    bare module."""
    return canonical in local_modules or canonical.rpartition(".")[0] in local_modules


@dataclass
class RepoResults:
    """Everything the files of one repo produced, merged."""
    findings: list = field(default_factory=list)          # every finding, with its "file"
    agents: list = field(default_factory=list)            # named agents: name, framework, tools_bound
    custom_agents: list = field(default_factory=list)     # hand-rolled agents, with their "file"
    stores: dict = field(default_factory=dict)            # "file:line:col" -> one entry per store instance
    store_agent_links: list = field(default_factory=list)
    write_sites: list = field(default_factory=list)
    read_sites: list = field(default_factory=list)
    imported_frameworks: set = field(default_factory=set)
    framework_call_counts: dict = field(default_factory=dict)
    files_with_parse_errors: int = 0


def merge_file_results(results, skill_findings):
    """results: rel -> FileResult (in tarball order). skill_findings come
    first in `findings`, as the scan found them before analysing files."""
    repo = RepoResults(findings=list(skill_findings))
    local_python_modules = {
        module for rel, result in results.items() if result.language == "python"
        for module in python_module_keys(rel)
    }
    for rel, result in results.items():
        # A parse error (e.g. unresolved git-conflict markers) does NOT skip
        # a file, it just leaves it with empty findings; counted separately.
        if result.parse_error:
            repo.files_with_parse_errors += 1
        is_python = result.language == "python"

        for f in result.findings:
            f = {**f, "file": rel}
            if "store" in f:
                f["store"] = _store_id(rel, f["store"])
            repo.findings.append(f)

        for a in result.named_agents:
            repo.agents.append({"name": a["name"], "framework": a["framework"],
                                "tools_bound": a["tools_bound"]})
        for c in result.custom_agents:
            repo.custom_agents.append({**c, "file": rel})
        for s in result.named_stores:
            sid = _store_id(rel, (s["line"], s["col"]))
            line_content = next((f.get("line_content") for f in result.findings
                                 if f["type"] == "store" and f["line"] == s["line"]), None)
            repo.stores[sid] = {
                "id": sid, "variable": s["variable"], "framework": s["framework"],
                "backend": s.get("backend") or s["framework"],
                "file": rel, "line": s["line"], "line_content": line_content,
                "package": s.get("package"), "module": s.get("module"),
                "matched": s.get("matched_call"), "params": s.get("params") or [],
                "n_writes": 0, "n_reads": 0, "agents": set(),
            }
        for link in result.store_agent_links:
            repo.store_agent_links.append({**link, "store_id": _store_id(rel, link.get("store_ref"))})
        for w in result.write_sites:
            repo.write_sites.append({**w, "store_id": _store_id(rel, w.get("store"))})
        for r in result.read_sites:
            repo.read_sites.append({**r, "store_id": _store_id(rel, r.get("store"))})

        for imp in result.imports:
            if imp["framework"] and not (is_python and _is_local_python_import(imp["canonical"], local_python_modules)):
                repo.imported_frameworks.add(imp["framework"])
        for framework, by_module in result.framework_uses.items():
            n = sum(count for module, count in by_module.items()
                    if not (is_python and _is_local_python_import(module, local_python_modules)))
            if n:
                repo.framework_call_counts[framework] = repo.framework_call_counts.get(framework, 0) + n

    repo.findings.sort(key=lambda f: (f["file"], f["line"]))
    # A write/read carries the package of the STORE it targets, which may
    # have been created in a file processed after it.
    for f in repo.findings:
        if f["type"] in ("write", "read") and f.get("store") in repo.stores:
            f["package"] = repo.stores[f["store"]]["package"]
            f["module"] = repo.stores[f["store"]]["module"]
    return repo


def _drop_framework_bind_tools(repo):
    """`llm.bind_tools([...])` is how a LangChain/LangGraph agent hands tools
    to its model (typically inside a StateGraph node), so in a repo that
    already has an agent from one of those frameworks it is part of that
    agent, not a second hand-rolled one. The binding itself still counts as
    a tool interaction (bind_model, from the tool_use findings)."""
    has_langchain_agent = any(a["framework"] in _BIND_TOOLS_FRAMEWORKS for a in repo.agents)

    def part_of_framework_agent(matched):
        return has_langchain_agent and (matched or "").endswith(_BIND_TOOLS_SUFFIXES)

    repo.custom_agents = [c for c in repo.custom_agents
                          if not part_of_framework_agent(c.get("matched_call"))]
    repo.findings = [f for f in repo.findings
                     if not (f["type"] == "custom_agent" and part_of_framework_agent(f.get("matched")))]


def _element(f, **extra):
    """One identified element with the evidence kept for every count:
    line of code, file, package, framework, pattern and parameters."""
    return {"name": f.get("name"), "framework": f.get("framework"),
            "file": f["file"], "line": f["line"], "line_content": f.get("line_content"),
            "package": f.get("package"), "module": f.get("module"),
            "matched": f.get("matched"), "params": f.get("params") or [], **extra}


def agents_summary(repo):
    """n_agents counts every confirmed agent-creation call site, not unique
    names -- deduping by name repo-wide collapsed distinct agents in
    different files that share a local variable name.

    n_custom_agents: hand-rolled agents (no tracked framework) confirmed only
    via real tool-calling evidence. Not guaranteed disjoint from n_agents
    (e.g. a raw `client.chat.completions.create(tools=...)` inside a
    framework agent's own code), so n_agents + n_custom_agents is a ceiling,
    not a verified total. A repo with BOTH a LangGraph agent and a separate
    hand-rolled bind_tools loop under-counts that loop."""
    findings = repo.findings
    agent_evidence = [_element(f, tools_bound=f.get("tools_bound") or [])
                      for f in findings if f["type"] == "agent"]
    custom_agent_evidence = [
        {"name": f["name"], "framework": f["framework"], "matched": f["matched"],
         "file": f["file"], "line": f["line"], "line_content": f.get("line_content"),
         "tool_names": f.get("tool_names")}
        for f in findings if f["type"] == "custom_agent"
    ]
    return {
        "n_agents": len(repo.agents),
        "agent_evidence": agent_evidence,
        "n_custom_agents": len(repo.custom_agents),
        "custom_agent_evidence": custom_agent_evidence,
        "has_confirmed_llm_tool_calling": len(repo.custom_agents) > 0,
        "llm_tool_names": sorted({
            name for c in repo.custom_agents for name in (c.get("tool_names") or [])
            if not name.startswith("...")
        }),
    }


def tools_summary(repo):
    """n_tools: distinct tool names bound to an agent or a model, or
    confirmed as defined. Interactions: tools bound to an agent or a model
    at construction (`Agent(tools=[...])`, `.bind_tools([...])`,
    `create(tools=...)`), tools invoked directly, and MCP tools called
    through a client."""
    findings = repo.findings
    tool_definition_sites = [_element(f) for f in findings if f["type"] == "confirmed_tool_definition"]
    tool_interaction_evidence = [
        _element(f, kind="bind_agent", tools=f["tools_bound"])
        for f in findings if f["type"] == "agent" and f.get("tools_bound")
    ] + [
        _element(f, kind="bind_model", tools=f.get("tool_names") or [])
        for f in findings if f["type"] == "tool_use" and f.get("framework")
    ] + [
        _element(f, kind=f["kind"], tools=[f["name"]] if f.get("name") else [], variable=f.get("variable"))
        for f in findings if f["type"] == "tool_interaction"
    ]
    tool_definition_evidence = [
        {"file": f["file"], "line": f["line"], "matched": f["matched"],
         "line_content": f.get("line_content")}
        for f in findings if f["type"] == "tool_definition"
    ]

    # distinct names: bound to an agent, bound to a model (every confirmed
    # binding, including the bind_tools calls not counted as custom
    # agents), or confirmed as defined. A `...name` entry is a list whose
    # tools could not be resolved (a parameter, `await loadTools()`): it
    # keeps the binding in the evidence, but is not a tool.
    named_definitions = [d["name"] for d in tool_definition_sites if d["name"]]
    tool_names = {name for a in repo.agents for name in a.get("tools_bound", [])}
    tool_names.update(name for f in findings if f["type"] == "tool_use" and f.get("framework")
                      for name in (f.get("tool_names") or []))
    tool_names = {name for name in tool_names if not name.startswith("...")}
    tool_names.update(named_definitions)
    return {
        "n_tools": len(tool_names),
        "n_confirmed_tool_definitions": len(named_definitions),
        "n_tool_definition_markers": len(tool_definition_evidence),
        "tool_definition_evidence": tool_definition_evidence,
        # every confirmed definition SITE (n_confirmed_tool_definitions only
        # counts the named ones), and every interaction with a tool
        "n_tool_definitions": len(tool_definition_sites),
        "tool_definition_sites": tool_definition_sites,
        "n_tool_interactions": len(tool_interaction_evidence),
        "n_tool_bindings": sum(1 for t in tool_interaction_evidence if t["kind"].startswith("bind")),
        "n_tool_invocations": sum(1 for t in tool_interaction_evidence if t["kind"] == "invoke"),
        "n_mcp_tool_calls": sum(1 for t in tool_interaction_evidence if t["kind"] == "mcp_call"),
        "tool_interaction_evidence": tool_interaction_evidence,
    }


SKILL_ORIGINS = ("project", "coding_assistant", "docs")


def skills_summary(repo):
    """One skill per eligible SKILL.md path, including mirrored copies.
    n_skills_<origin> split them by origin (skills.skill_origin), and
    n_distinct_skills counts distinct contents (a skill mirrored in
    .claude/skills and .agents/skills is one). Whether a skill also appears
    in other repositories is a corpus-level question: aggregate.skill_rows."""
    skill_evidence = [f for f in repo.findings if f["type"] == "skill"]
    origins = Counter(f.get("origin") for f in skill_evidence)
    return {"n_skills": len(skill_evidence),
            **{f"n_skills_{origin}": origins[origin] for origin in SKILL_ORIGINS},
            "n_distinct_skills": len({f.get("sha256") for f in skill_evidence}),
            "skill_evidence": skill_evidence}


def rag_summary(repo):
    """Keyed by store INSTANCE (its "file:line:col" id), not by variable
    name: two unrelated `kb` variables in different files are two stores,
    and one store imported into three files is still one."""
    stores, write_sites, read_sites = repo.stores, repo.write_sites, repo.read_sites
    for link in repo.store_agent_links:
        if link["store_id"] in stores and link["agent"]:
            stores[link["store_id"]]["agents"].add(link["agent"])
    for sites, counter in ((write_sites, "n_writes"), (read_sites, "n_reads")):
        for site in sites:
            if site["store_id"] in stores:
                stores[site["store_id"]][counter] += 1

    # A store that is written but never read is a log/sink rather than
    # retrieval memory; `role` keeps the two apart.
    store_evidence = [{
        **s, "agents": sorted(s["agents"]),
        "role": ("read_write" if s["n_writes"] and s["n_reads"] else
                 "write_only" if s["n_writes"] else "read_only" if s["n_reads"] else "unused"),
    } for s in stores.values()]
    rag_interaction_evidence = [
        _element(f, kind=f["type"], store=f.get("store"), unsanitized=f.get("unsanitized"))
        for f in repo.findings if f["type"] in ("write", "read")
    ]
    return {
        "has_rag": len(stores) > 0,
        "n_stores": len(stores),
        "store_evidence": store_evidence,
        "store_frameworks": sorted({s["framework"] for s in stores.values()}),
        "store_backends": sorted({s["backend"] for s in stores.values()}),
        "n_stores_written": sum(1 for s in stores.values() if s["n_writes"]),
        "n_stores_read": sum(1 for s in stores.values() if s["n_reads"]),
        "n_rag_writes": len(write_sites),
        "n_rag_reads": len(read_sites),
        "n_rag_interactions": len(write_sites) + len(read_sites),
        "rag_interaction_evidence": rag_interaction_evidence,
        "rag_write_frameworks": sorted({w["framework"] for w in write_sites}),
        "rag_read_frameworks": sorted({r["framework"] for r in read_sites}),
        "shared_across_agents": any(len(s["agents"]) >= 2 for s in stores.values()),
        "rag_writers": sorted({agent for s in stores.values() if s["n_writes"] for agent in s["agents"]}),
        "rag_readers": sorted({agent for s in stores.values() if s["n_reads"] for agent in s["agents"]}),
        "unsanitized_writes": any(w["unsanitized"] for w in write_sites),
    }


# The findings radar_summary does not already list (scan_api writes them as
# the record's `other_findings`): calls on agents, and the unconfirmed
# markers -- custom tool registrations and hand-rolled agent abstractions.
def other_findings(repo):
    return [f for f in repo.findings
            if f["type"] in ("call", "agent_marker") or (f["type"] == "tool_use" and not f.get("framework"))]


def summarize(repo):
    """RepoResults -> radar_summary. Drops the bind_tools calls that belong
    to a framework agent first (this also removes them from repo.findings)."""
    _drop_framework_bind_tools(repo)
    return {**agents_summary(repo), **tools_summary(repo),
            **skills_summary(repo), **rag_summary(repo)}
