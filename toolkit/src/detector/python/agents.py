"""Agents in Python: creations, executors/wrappers around them, calls on agents."""

import ast

from ..patterns import (
    match_constructor_text,
)
from .syntax import (
    callee_simple_name,
    call_params,
    import_source,
    resolve_identity,
    walk_with_function_context,
    wrapping_call_framework,
)
from .tools import (
    extract_tools_bound,
)
from ..shared.agents import (
    NAME_KWARGS,
)
from ..terms import AGENTS


_NON_AGENT_COMPILE_MODULES = set(AGENTS["python"]["non_agent_compile_modules"])  # patterns/terms/agents.toml


def _is_non_agent_compile_call(func_node, import_aliases):
    """True when `func_node` -- the callee expression of an agent_creation
    candidate call -- contains a `<module>.compile(` on a module in
    _NON_AGENT_COMPILE_MODULES anywhere in it, e.g. `re.compile(...)`.

    Needed because the generic "Graph Compile" agent_creation pattern is a
    bare `\\.compile\\s*\\(` matched against the callee's full unparsed
    text (call_text), meant for LangGraph's `workflow.compile()` but
    textually indistinguishable from any other object's `.compile(`
    method -- including one nested inside a larger expression, e.g.
    `re.compile(...).match(` or `self._app.action(re.compile(...))(`,
    where the OUTER call is `.match(`/`self._app.action(...)(` but the
    substring match still fires because `match_constructor_text` searches
    the whole call_text, not just the outermost identifier. Walking the
    same func_node subtree here (instead of only its outermost attribute)
    mirrors that substring behavior so the exclusion actually cancels it.

    Confirmed as a real, severe false-positive source by testing against
    NousResearch/hermes-agent: 903 of 909 "agents" detected there were
    plain `re.compile(...)` calls, plus 2 more from the nested shapes
    above. Not specific to that repo -- any Python file that imports `re`
    and calls `re.compile()` (nearly all of them) hits this.
    """
    for node in ast.walk(func_node):
        if not (isinstance(node, ast.Attribute) and node.attr == "compile"):
            continue
        base = node.value
        if not isinstance(base, ast.Name):
            continue
        canonical = import_aliases.get(base.id, base.id)
        if canonical.split(".")[0] in _NON_AGENT_COMPILE_MODULES:
            return True
    return False


def _extract_name_kwarg(call_node):
    for kw in call_node.keywords:
        if kw.arg in NAME_KWARGS and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
            return kw.value.value
    return None


def _wrapped_agent_argument(call_node, var_name, prelim_framework_by_var):
    """`executor = AgentExecutor(agent=agent, tools=[...])` after
    `agent = create_tool_calling_agent(...)`: an executor/runner built
    around an agent that is ALREADY a known creation in this file is that
    same agent, not a second one. Returns the wrapped agent's variable, or
    None. Only the `agent=` keyword counts -- a positional argument is too
    ambiguous to tell apart from an LLM or a tool list."""
    for kw in call_node.keywords:
        if kw.arg == "agent" and isinstance(kw.value, ast.Name):
            inner = kw.value.id
            if inner != var_name and inner in prelim_framework_by_var:
                return inner
    return None


class PythonAgents:
    """Agent creations, executors/wrappers around them, and calls on agents (Python).

    Mixed into PythonFileAnalysis; reads and writes its state (see
    PythonFileAnalysis.__init__)."""

    def _match_agent_creation(self, node, func_ctx, callee, call_text, canonical_text, call_frameworks):
        framework = None
        if self.agent_creation is not None:
            framework = match_constructor_text(call_text, self.agent_creation, call_frameworks)
            if framework is None and canonical_text:
                framework = match_constructor_text(canonical_text, self.agent_creation, call_frameworks)
            if framework is not None and _is_non_agent_compile_call(callee, self.import_aliases):
                framework = None
        if framework is None and isinstance(callee, ast.Name):
            framework = self.extra_agent_classes.get(callee.id)
        if framework is None:
            return False
        self.pending_agent_calls[id(node)] = {
            "framework": framework,
            "name": _extract_name_kwarg(node),
            "line": node.lineno,
            "tools_bound": extract_tools_bound(
                node, self.assigns_by_func_and_name, func_ctx, callee_name=callee_simple_name(callee),
                import_aliases=self.import_aliases,
            ),
            "call_node": node,
            "matched_call": call_text,  # e.g. "SolidAssistantAgent(" -- so you can eyeball-confirm the match
            "params": call_params(node),
            **dict(zip(("package", "module"), import_source(callee, self.import_aliases))),
        }
        return True

    def resolve_agents(self):
        """Named agents, falling back to the assigned variable when there is
        no name=/role=/id= keyword."""
        prelim = self._prelim_framework_by_var(self.pending_agent_calls)
        tools_from_wrappers = {}  # wrapped agent variable -> tools bound on its executor
        for call_id, entry in self.pending_agent_calls.items():
            var_name = self.assign_target_for_call.get(call_id)
            if entry["name"] is None:
                entry["name"] = var_name
            self.agent_var_by_call_id[call_id] = var_name
            wrapped_framework = wrapping_call_framework(entry["call_node"], var_name, prelim)
            if wrapped_framework is not None:
                if var_name:
                    self.agent_framework_by_var[var_name] = wrapped_framework
                continue  # same agent as the receiver -- don't count a second one
            inner_agent = _wrapped_agent_argument(entry["call_node"], var_name, prelim)
            if inner_agent is not None:
                if var_name:
                    self.agent_framework_by_var[var_name] = prelim[inner_agent]
                tools_from_wrappers.setdefault(inner_agent, []).extend(entry["tools_bound"] or [])
                continue  # executor around an agent already counted
            if var_name:
                self.agent_framework_by_var[var_name] = entry["framework"]
            self.named_agents.append({
                "name": entry["name"], "framework": entry["framework"],
                "line": entry["line"], "tools_bound": entry["tools_bound"],
                "matched_call": entry["matched_call"],
                "package": entry["package"], "module": entry["module"], "params": entry["params"],
                # The ASSIGNMENT TARGET, kept apart from "name" (which prefers
                # a name=/role=/id= keyword for display): only the variable
                # can be imported by another file, so cross-file exports key
                # on it (`researcher = Crew(role="analyst")` is `researcher`).
                "variable": var_name,
            })
        # Tools handed to an executor belong to the agent it wraps.
        for agent in self.named_agents:
            extra = tools_from_wrappers.get(agent["variable"])
            if extra:
                agent["tools_bound"] = list(dict.fromkeys((agent["tools_bound"] or []) + extra))

    def call_sites(self):
        """agent_calls verbs (`.invoke(`, `.kickoff(`, ...) on a known agent."""
        sites = []
        if self.agent_calls is None:
            return sites
        for node, _func_ctx in walk_with_function_context(self.tree):
            if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
                continue
            method_text = f".{node.func.attr}("
            if match_constructor_text(method_text, self.agent_calls, require_confirmation=False) is None:
                continue
            receiver = resolve_identity(node.func)
            framework = self.agent_framework_by_var.get(receiver)
            if framework is None:
                continue
            sites.append({
                "line": node.lineno, "variable": receiver, "method": node.func.attr,
                "framework": framework,
            })
        return sites
