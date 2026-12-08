"""Agent rules used by both languages: name keywords, grouping hand-rolled agents."""

from ..terms import AGENTS


NAME_KWARGS = tuple(AGENTS["name_kwargs"])  # patterns/terms/agents.toml


def group_custom_agents(llm_tool_calls):
    """
    Collapses per-CALL llm_tool_calls entries into one entry per distinct
    (client variable) -- a hand-rolled agent that loops and calls
    `.create(tools=...)` many times must count as ONE agent, not one per
    call. Mirrors how named_agents already counts one entry per creation
    site rather than per later `.run()` call.
    """
    agents_by_var = {}
    ordered = []
    for t in llm_tool_calls:
        var = t["variable"]
        entry = agents_by_var.get(var)
        if entry is None:
            entry = {
                "variable": var, "framework": t["framework"], "line": t["line"],
                "matched_call": t.get("matched_call"), "tool_names": set(),
            }
            agents_by_var[var] = entry
            ordered.append(entry)
        if t.get("tool_names"):
            entry["tool_names"].update(t["tool_names"])
    for entry in ordered:
        entry["tool_names"] = sorted(entry["tool_names"]) if entry["tool_names"] else None
    return ordered
