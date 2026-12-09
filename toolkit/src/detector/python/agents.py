"""Agents in Python: creations, executors/wrappers around them, calls on agents."""

import ast
import re
from functools import cached_property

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


_GRAPH_CLASSES = tuple(AGENTS["python"]["graph_classes"])  # patterns/terms/agents.toml
_GRAPH_BUILDER_METHODS = set(AGENTS["python"]["graph_builder_methods"])  # patterns/terms/agents.toml


_GRAPH_PACKAGE_PREFIX = AGENTS["python"]["graph_package_prefix"]  # patterns/terms/agents.toml
_COMPILE_CALL_RE = re.compile(r"compile\s*\(")  # also `re_compile(`, `x.compile().with_config(`


def _root_name(node):
    while isinstance(node, ast.Attribute):
        node = node.value
    return node.id if isinstance(node, ast.Name) else None


def _is_graph_class_call(node):
    func = node.func
    name = func.attr if isinstance(func, ast.Attribute) else func.id if isinstance(func, ast.Name) else ""
    return name.endswith(_GRAPH_CLASSES)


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

    @cached_property
    def graph_vars(self):
        """Variables holding a LangGraph graph: assigned a StateGraph /
        MessageGraph, or a builder method (`.add_node(`) was called on them."""
        graph_vars = set()
        for node in ast.walk(self.tree):
            if isinstance(node, (ast.Assign, ast.AnnAssign)) and isinstance(node.value, ast.Call) \
                    and _is_graph_class_call(node.value):
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                graph_vars.update(resolve_identity(t) for t in targets)
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) \
                    and node.func.attr in _GRAPH_BUILDER_METHODS:
                graph_vars.add(resolve_identity(node.func.value))
        graph_vars.discard(None)
        return graph_vars

    @cached_property
    def _imports_langgraph(self):
        """The file imports a LangGraph package (langgraph, langgraph_supervisor, ...)."""
        return any(module.split(".")[0].startswith(_GRAPH_PACKAGE_PREFIX)
                   for module in self.import_aliases.values())

    def _is_graph_compile(self, callee):
        """`x.compile()` where `x` is a graph (graph_vars) or a builder chain
        (`builder.add_node(...).compile()`). A `.compile(` nested inside a
        larger callee (`re.compile(p).match(`) is not, and neither is a chain
        that starts at `StateGraph(...)`: that call is already the agent.
        In a file that imports LangGraph, `x.compile()` / `self.x.compile()`
        on a variable that is not an imported module (`re`, `torch`) is a
        graph built in another function or module; `self.compile()` is the
        class's own method, whose graph is counted inside it."""
        if not (isinstance(callee, ast.Attribute) and callee.attr == "compile"):
            return False
        node = callee.value
        if resolve_identity(node) in self.graph_vars:
            return True
        if self._imports_langgraph and isinstance(node, (ast.Name, ast.Attribute)) \
                and _root_name(node) not in self.import_aliases \
                and not (isinstance(node, ast.Name) and node.id in ("self", "cls")):
            return True  # a graph built elsewhere (`self.workflow = setup_graph()`)
        builder = False
        while isinstance(node, (ast.Call, ast.Attribute)):
            if isinstance(node, ast.Call):
                if _is_graph_class_call(node):
                    return False
                node = node.func
            else:
                builder = builder or node.attr in _GRAPH_BUILDER_METHODS
                node = node.value
        return builder

    def _match_agent_creation(self, node, func_ctx, callee, call_text, canonical_text, call_frameworks):
        framework = None
        if self.agent_creation is not None:
            framework = match_constructor_text(call_text, self.agent_creation, call_frameworks)
            if framework is None and canonical_text:
                framework = match_constructor_text(canonical_text, self.agent_creation, call_frameworks)
            if framework in ("LangGraph", "Graph Compile") \
                    and any(_COMPILE_CALL_RE.search(t) for t in (call_text, canonical_text) if t) \
                    and not self._is_graph_compile(callee):
                framework = None  # `.compile(` on something that is not a graph (re, torch, SQL, ...)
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
