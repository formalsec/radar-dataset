"""Agents in JS/TS (tree-sitter): creations, executors around them, calls on agents."""

from functools import cached_property

from ... import js_ast
from .agent_tables import (
    UNDICI_AGENT_OPTION_KEYS,
)
from .syntax import (
    js_callee_text,
    identity,
    object_property,
    options_object,
)
from ..patterns import (
    match_constructor_text,
)
from ..shared.agents import (
    NAME_KWARGS,
)
from ..terms import AGENTS


def name_option(call_node):
    obj = options_object(call_node)
    for kwarg in NAME_KWARGS:
        value = js_ast.string_value(object_property(obj, kwarg))
        if value:
            return value
    return None


def js_wrapped_framework(callee, var_name, prelim_framework_by_var, pending):
    """JS counterpart of wrapping_call_framework: `app = graph.compile()`
    after `graph = new StateGraph()` is the same agent, not a second one.
    Also covers the builder chain `new StateGraph(S).addNode(..).compile()`,
    very common in JS, where the receiver is the creation call itself --
    returned as (framework, key of that creation) so the caller can hand
    the chain's variable down to it."""
    callee = js_ast.unwrap(callee)
    if callee is None or callee.type != "member_expression":
        return None
    node = js_ast.unwrap(callee.child_by_field_name("object"))
    while node is not None:
        entry = pending.get(js_ast.key(node))
        if entry is not None:
            return entry["framework"], js_ast.key(node)
        if node.type == "call_expression":
            node = js_ast.unwrap(node.child_by_field_name("function"))
        elif node.type == "member_expression":
            node = js_ast.unwrap(node.child_by_field_name("object"))
        else:
            break
    receiver = identity(callee)
    if receiver is None or receiver == var_name or receiver not in prelim_framework_by_var:
        return None
    return prelim_framework_by_var[receiver], None


# ---------------------------------------------------------------------- #
# JS/TS: tree-sitter reduction (parsing/imports live in js_ast.py).
# Mirrors analyze_python: named_agents, named_stores and imports with the
# same per-identifier import confirmation, then call/write/read sites and
# store links attributed through the variable they are made on, the same
# one-hop taint check on writes, and cross-file stores/agents via
# external_exports.
# ---------------------------------------------------------------------- #

_JS_HTTP_AGENT_MODULES = set(AGENTS["javascript"]["http_agent_modules"])  # patterns/terms/agents.toml
_JS_CUSTOM_AGENT_KEYS = set(AGENTS["javascript"]["custom_agent_keys"])  # patterns/terms/agents.toml


def _js_is_custom_agent(call_node, callee, aliases):
    """An unresolved `new Agent({...})` configured like an LLM agent (a
    local class, or a package we don't track). As in the old token
    detector, HTTP-client Agents (undici/http) are excluded by import and
    by their connection options."""
    if js_ast.text(callee) != "Agent":
        return False
    binding = aliases.get("Agent")
    if binding is not None and binding.module in _JS_HTTP_AGENT_MODULES:
        return False
    obj = options_object(call_node)
    if obj is not None and any(object_property(obj, k) is not None for k in UNDICI_AGENT_OPTION_KEYS):
        return False
    args = call_node.child_by_field_name("arguments")
    idents = {js_ast.text(n) for n in js_ast.walk(args) if n.type in (
        "identifier", "property_identifier", "shorthand_property_identifier")}
    return bool(idents & _JS_CUSTOM_AGENT_KEYS)


_JS_GRAPH_BUILDER_METHODS = set(AGENTS["javascript"]["graph_builder_methods"])  # patterns/terms/agents.toml


def _js_is_graph_compile(callee, graph_vars):
    """`x.compile()` only counts as an agent graph when `x` is one: a
    variable a StateGraph was assigned to or `.addNode(` was called on, or
    a builder chain (`new StateGraph(S).addNode(..).compile()`). Any other
    `.compile(` in the same file is a template/regex/schema compiler."""
    callee = js_ast.unwrap(callee)
    if callee is None or callee.type != "member_expression":
        return False
    if identity(callee) in graph_vars:
        return True
    node = js_ast.unwrap(callee.child_by_field_name("object"))
    while node is not None:
        if node.type == "member_expression":
            if js_ast.text(node.child_by_field_name("property")) in _JS_GRAPH_BUILDER_METHODS:
                return True
            node = js_ast.unwrap(node.child_by_field_name("object"))
        elif node.type in ("call_expression", "new_expression"):
            func = node.child_by_field_name("function" if node.type == "call_expression" else "constructor")
            if js_callee_text(func).endswith("StateGraph"):
                return True
            node = js_ast.unwrap(func)
        else:
            break
    return False


class JavaScriptAgents:
    """Agent creations, executors around them, and calls on agents (JS/TS).

    Mixed into JavaScriptFileAnalysis; reads and writes its state (see
    JavaScriptFileAnalysis.__init__)."""

    @cached_property
    def _imports_graph(self):
        """The file imports LangGraph, or some `StateGraph` (a project's own
        graph runtime). Without either, `.addNode(` / `.compile(` belong to
        something else (MathJax, a DOM tree, ...)."""
        return any("langgraph" in (binding.module or "") or name.endswith("StateGraph")
                   for name, binding in self.aliases.items())

    def _match_agent_creation(self, call):
        framework = call.binding[0]
        agent_framework = (self._match(self.agent_creation, "agent_creation", framework, call.call_text,
                                       call.canonical_text) if self.agent_creation else None)
        if agent_framework == "MCP SDK":
            agent_framework = None  # new McpServer( is a tool server, not an agent
        if agent_framework == "Graph Compile" and not (
                self._imports_graph and _js_is_graph_compile(call.callee, self.graph_vars)):
            agent_framework = None  # `.compile(` on something that isn't a graph (regex, templates, ...)
        if agent_framework is None and call.is_new and _js_is_custom_agent(call.node, call.callee, self.aliases):
            agent_framework = "Custom"
        if agent_framework is None:
            return False
        self.pending_agents[js_ast.key(call.node)] = {**self._creation_evidence(call), "framework": agent_framework}
        return True

    def agent_tools(self, var_name, call_node):
        """Tools of an agent, plus those of any executor built around it."""
        tools = list(self._tools_bound(call_node) or [])
        for wrapper in self.executor_wrappers.get(var_name, ()) if var_name else ():
            tools += self._tools_bound(wrapper) or []
        return list(dict.fromkeys(tools))

    def call_sites(self):
        """agent_calls verbs (`.invoke(`, `.generate(`, ...) on a known agent."""
        sites = []
        for node, callee, method in self.method_calls():
            receiver = identity(callee)
            framework = self.agent_framework_by_var.get(receiver)
            if framework is not None and self.imported_here(callee) and match_constructor_text(
                    f".{method}(", self.agent_calls, require_confirmation=False) is not None:
                sites.append({
                    "line": js_ast.line(node), "variable": receiver, "method": method,
                    "framework": framework,
                })
        return sites
