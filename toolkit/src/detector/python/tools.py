"""Tools in Python: definitions, tools bound to agents, invocations, MCP calls."""

import ast

from ..frameworks import (
    resolve_module_framework,
)
from ..patterns import (
    match_constructor_text,
)
from .syntax import (
    canonical_call_text,
    dict_value_for_key,
    extract_simple_target_name,
    frameworks_for_call_identifier,
    call_params,
    function_params,
    import_source,
    var_import_source,
    resolve_expr_text,
    resolve_identity,
    resolve_variable_aliases,
)
from ..shared.tools import (
    MCP_CALL_TOOL_METHODS,
    TOOL_INVOKE_METHODS,
)
from ..terms import TOOLS


_PY_MCP_CLIENT_MODULES = TOOLS["python"]["mcp_client_modules"]  # patterns/terms/tools.toml


def _tool_element_identifier(elt, import_aliases=None):
    """Best-effort identifier for one element of a `tools=[...]` list: a bare
    name (`search_tool`) or a tool-factory call (`get_search_ddg_tool()`) --
    the latter is the dominant real shape for repos that build each Tool via
    a small wrapper function, confirmed in naotaka1128/web_bowsing_agent's
    `tools = [get_search_ddg_tool(), get_fetch_page_tool()]`."""
    if isinstance(elt, ast.Name):
        return elt.id
    if isinstance(elt, ast.Attribute):
        return elt.attr
    if isinstance(elt, ast.Call):
        canonical = canonical_call_text(elt.func, import_aliases or {}) or ""
        if canonical.startswith("camel.toolkits.") and canonical.endswith(".FunctionTool("):
            wrapped = elt.args[0] if elt.args else next(
                (kw.value for kw in elt.keywords if kw.arg == "func"), None)
            return _tool_element_identifier(wrapped, import_aliases)
        func = elt.func
        if isinstance(func, ast.Name):
            return func.id
        if isinstance(func, ast.Attribute):
            return func.attr
    return None


_POSITIONAL_TOOLS_ARG_INDEX = TOOLS["python"]["positional_tools_arg_index"]  # patterns/terms/tools.toml


def _resolve_tools_value(value, assigns_by_func_and_name, func_ctx, import_aliases=None):
    """Resolve a local tool list or tuple through one assignment."""
    if isinstance(value, ast.Name) and assigns_by_func_and_name is not None:
        value = assigns_by_func_and_name.get((func_ctx, value.id), value)
    if isinstance(value, (ast.List, ast.Tuple)):
        return [name for name in (_tool_element_identifier(e, import_aliases) for e in value.elts) if name]
    return None


def extract_tools_bound(call_node, assigns_by_func_and_name=None, func_ctx=None, callee_name=None,
                         import_aliases=None):
    """Extract tools from keywords, literal kwargs, or known positional arguments."""
    for kw in call_node.keywords:
        if kw.arg == "tools":
            names = _resolve_tools_value(kw.value, assigns_by_func_and_name, func_ctx, import_aliases)
            if names is not None:
                return names
        elif kw.arg is None:
            source = kw.value
            if isinstance(source, ast.Name) and assigns_by_func_and_name is not None:
                source = assigns_by_func_and_name.get((func_ctx, source.id))
            names = _resolve_tools_value(dict_value_for_key(source, "tools"),
                                          assigns_by_func_and_name, func_ctx, import_aliases)
            if names is not None:
                return names

    idx = _POSITIONAL_TOOLS_ARG_INDEX.get(callee_name)
    if idx is not None and len(call_node.args) > idx:
        names = _resolve_tools_value(call_node.args[idx], assigns_by_func_and_name, func_ctx, import_aliases)
        if names is not None:
            return names
    return []


def extract_bind_tools_names(call_node):
    """`model.bind_tools([search_tool, calc_tool])` -> ["search_tool", "calc_tool"].
    Same shape as extract_tools_bound, but bind_tools takes tools as the
    first positional argument, not a tools= keyword."""
    if not call_node.args or not isinstance(call_node.args[0], (ast.List, ast.Tuple)):
        return None
    names = [elt.id for elt in call_node.args[0].elts if isinstance(elt, ast.Name)]
    return names or None


def find_starred_tools_value(call_node, assigns_by_func_and_name, func_ctx):
    """`.create(**api_kwargs)` where `api_kwargs` was built (in this same
    function) as a Dict literal containing a "tools" key -- the dominant
    real shape SDK-wrapper code uses instead of a literal `tools=` keyword
    at the call site itself (confirmed real via NousResearch/hermes-agent's
    `api_kwargs = {..., "tools": self.tools}; client.create(**api_kwargs)`).
    One-hop, same-function lookback -- same idea and same limits as the
    taint-source lookback above, not real dataflow propagation."""
    for kw in call_node.keywords:
        if kw.arg is not None or not isinstance(kw.value, ast.Name):
            continue
        source = assigns_by_func_and_name.get((func_ctx, kw.value.id))
        value = dict_value_for_key(source, "tools")
        if value is not None:
            return value
    return None


class PythonTools:
    """Tool definitions (decorators, BaseTool subclasses, factory calls) and tool invocations / MCP calls (Python).

    Mixed into PythonFileAnalysis; reads and writes its state (see
    PythonFileAnalysis.__init__)."""

    def _match_tool_definition_call(self, node, callee, call_text, canonical_text, call_frameworks):
        if self.tool_definition is None:
            return
        framework = match_constructor_text(call_text, self.tool_definition, call_frameworks)
        if framework is None and canonical_text:
            framework = match_constructor_text(canonical_text, self.tool_definition, call_frameworks)
        if framework is None:
            return
        first_arg = node.args[0] if node.args else None
        self.pending_tool_def_calls[id(node)] = {
            "framework": framework,
            # `register_function(get_weather, ...)` / `FunctionTool(get_weather)`:
            # the wrapped function names the tool when nothing is assigned
            "first_arg": first_arg.id if isinstance(first_arg, ast.Name) else None,
            "line": node.lineno,
            "matched_call": call_text,
            "params": call_params(node),
            **dict(zip(("package", "module"), import_source(callee, self.import_aliases))),
        }

    def _match_tool_decorator(self, node, dec):
        """`@tool`, `@function_tool`, `@mcp.tool()`, `@agent.tool`, ..."""
        dec_func = dec.func if isinstance(dec, ast.Call) else dec
        dec_frameworks = frameworks_for_call_identifier(dec_func, self.import_aliases)
        var_fw = None
        if (not dec_frameworks and isinstance(dec_func, ast.Attribute)
                and isinstance(dec_func.value, ast.Name)):
            # `@assistant.register_for_llm(...)`: the receiver is a variable,
            # confirmed by the import of what created it
            # (`assistant = AssistantAgent(...)` from autogen).
            _, var_module = var_import_source(
                dec_func.value.id, self.assigns_by_func_and_name, self.import_aliases)
            var_fw = resolve_module_framework(var_module) if var_module else None
            if var_fw:
                dec_frameworks = {var_fw}
        dec_text = f"@{resolve_expr_text(dec_func)}"
        dec_fw = match_constructor_text(dec_text, self.tool_definition, dec_frameworks)
        if dec_fw is None and var_fw:
            # Patterns name the receiver the docs use (`@agent.tool`); with
            # the receiver confirmed, the method alone decides.
            suffix = f".{dec_func.attr}"
            if any(label == var_fw and pattern.startswith("@") and pattern.endswith(suffix)
                   for pattern, label, _regex, _generic in self.tool_definition._ranked):
                dec_fw = var_fw
        if dec_fw is None:
            canonical_dec = canonical_call_text(dec_func, self.import_aliases)
            if canonical_dec:
                dec_fw = match_constructor_text(
                    f"@{canonical_dec[:-1]}", self.tool_definition, dec_frameworks,
                )
        if dec_fw is None:
            return
        package, module = import_source(dec_func, self.import_aliases)
        if package is None:
            root = dec_func
            while isinstance(root, ast.Attribute):
                root = root.value
            if isinstance(root, ast.Name):
                package, module = var_import_source(
                    root.id, self.assigns_by_func_and_name, self.import_aliases)
        self.confirmed_tool_definitions.append({
            "framework": dec_fw, "name": node.name,
            "line": getattr(dec, "lineno", node.lineno),
            "matched_call": dec_text,
            "package": package, "module": module,
            "params": function_params(node),
        })
        self.tool_class_or_function[node.name] = (dec_fw, package, module)

    def _match_tool_subclass(self, node):
        """`class X(BaseTool): name = "x"` -- base confirmed by import."""
        tool_name = next((
            stmt.value.value for stmt in node.body
            if isinstance(stmt, (ast.Assign, ast.AnnAssign))
            and any(isinstance(t, ast.Name) and t.id == "name"
                    for t in (stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target]))
            and isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str)
        ), None)
        for base in node.bases if tool_name else []:
            base_text = resolve_expr_text(base)
            base_fw = match_constructor_text(
                base_text, self.tool_definition,
                frameworks_for_call_identifier(base, self.import_aliases),
            )
            if base_fw is None:
                continue
            package, module = import_source(base, self.import_aliases)
            run = next((stmt for stmt in node.body if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef))
                        and stmt.name in ("_run", "_arun")), None)
            self.confirmed_tool_definitions.append({
                "framework": base_fw, "name": tool_name,
                "line": node.lineno, "matched_call": base_text,
                "package": package, "module": module,
                "params": function_params(run),
            })
            self.tool_class_or_function[node.name] = (base_fw, package, module)
            break

    def add_tool_definitions_from_calls(self):
        for call_id, entry in self.pending_tool_def_calls.items():
            self.confirmed_tool_definitions.append({
                "framework": entry["framework"],
                "name": self.assign_target_for_call.get(call_id) or entry["first_arg"],
                "line": entry["line"],
                "matched_call": entry["matched_call"],
                "package": entry["package"], "module": entry["module"], "params": entry["params"],
            })

    def tool_interactions(self):
        """A confirmed tool invoked directly (`search.invoke(...)`), or an MCP
        tool called through a client (`session.call_tool("name", ...)`).
        Tool variables are decorated functions, variables a tool-definition
        call is assigned to, and instances of a BaseTool-style subclass
        defined here; aliases are followed."""
        tool_source_by_var = dict(self.tool_class_or_function)
        for call_id, entry in self.pending_tool_def_calls.items():
            var_name = self.assign_target_for_call.get(call_id)
            if var_name:
                tool_source_by_var[var_name] = (entry["framework"], entry["package"], entry["module"])
        for node in ast.walk(self.tree):
            if (isinstance(node, ast.Assign) and isinstance(node.value, ast.Call)
                    and isinstance(node.value.func, ast.Name)
                    and node.value.func.id in self.tool_class_or_function):
                var_name = extract_simple_target_name(node.targets)
                if var_name:
                    tool_source_by_var[var_name] = self.tool_class_or_function[node.value.func.id]
        resolve_variable_aliases(self.tree, tool_source_by_var)
        mcp_client_source = next((
            (_PY_MCP_CLIENT_MODULES[c.split(".")[0]], c.split(".")[0], c.rpartition(".")[0] or c)
            for c in self.import_aliases.values() if c.split(".")[0] in _PY_MCP_CLIENT_MODULES
        ), None)

        interactions = []
        for node in ast.walk(self.tree):
            if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
                continue
            method = node.func.attr
            receiver = resolve_identity(node.func)
            if method in TOOL_INVOKE_METHODS and receiver in tool_source_by_var:
                kind, (framework, package, module) = "invoke", tool_source_by_var[receiver]
            elif method in MCP_CALL_TOOL_METHODS and mcp_client_source is not None:
                kind, (framework, package, module) = "mcp_call", mcp_client_source
            else:
                continue
            first = node.args[0] if node.args else None
            interactions.append({
                "kind": kind, "line": node.lineno, "variable": receiver, "method": method,
                "framework": framework, "package": package, "module": module,
                "matched_call": f".{method}(", "params": call_params(node),
                # mcp_call: the tool's name when it is a literal
                "tool": first.value if kind == "mcp_call" and isinstance(first, ast.Constant) and isinstance(first.value, str)
                        else (receiver if kind == "invoke" else None),
            })
        return interactions
