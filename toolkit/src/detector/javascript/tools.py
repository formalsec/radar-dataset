"""Tools in JS/TS: factory definitions, tools bound to agents/models, invocations, MCP calls."""

from functools import cached_property

from ... import js_ast
from .syntax import (
    assign_target,
    call_params,
    callee_binding,
    identity,
    import_source,
    object_property,
    options_object,
    package_name,
)
from .tool_registries import (
    mcp_server_tool_definitions,
    registry_tool_definitions,
    webmcp_tool_definitions,
)
from .values import FileIndex, elements, first_argument
from ..shared.tools import (
    MCP_CALL_TOOL_METHODS,
    TOOL_INVOKE_METHODS,
)
from ..terms import TOOLS


_JS_TOOL_FACTORIES = {fw: set(names) for fw, names in TOOLS["javascript"]["tool_factories"].items()}  # patterns/terms/tools.toml


def _js_tool_name(call_node):
    """A JS tool's name: a `name`/`id` option in any object argument (LangChain
    puts it second: `tool(fn, { name })`), else the variable it is assigned
    to, else its key in a `tools: { weather: tool({...}) }` object."""
    args = call_node.child_by_field_name("arguments")
    for arg in (args.named_children if args is not None else []):
        arg = js_ast.unwrap(arg)
        if arg is not None and arg.type == "object":
            for kwarg in ("name", "id"):
                value = js_ast.string_value(object_property(arg, kwarg))
                if value:
                    return value
    target = assign_target(call_node)
    if target:
        return target
    parent = call_node.parent
    while parent is not None and parent.type in js_ast._TRANSPARENT:
        parent = parent.parent
    if parent is not None and parent.type == "pair":
        k = parent.child_by_field_name("key")
        return js_ast.string_value(k) if k.type == "string" else js_ast.text(k)
    return None


def _is_tool_factory(node, index):
    """Is this call / `new` an import-confirmed tool factory (_JS_TOOL_FACTORIES)?"""
    callee = node.child_by_field_name("function" if node.type == "call_expression" else "constructor")
    framework, export = callee_binding(callee, index.aliases, index.shadows)
    return framework is not None and export in _JS_TOOL_FACTORIES.get(framework, ())


UNRESOLVED_LIST_PREFIX = "..."


def bound_tools(node, index, sources, seen=frozenset(), as_list=True):
    """Tool names an agent's `tools:` value statically evaluates to: array and
    object literals (an object maps names to tools, `{ search: searchTool }`),
    spreads, a tool factory call (named like its definition: its `name`/`id`
    option, else the variable it is assigned to), `new X({ name })`, a
    variable (followed to its declaration, or one import hop to another repo
    file) and the list a local function returns. A variable that is never
    declared, or whose value can't be resolved, is taken as the tool's name
    where one tool is expected (an array element, an object value); where a
    list is expected (the `tools:` value itself, a spread) it is recorded as
    `...name`, a list whose tools are unknown, which keeps the binding but is
    not counted as a tool (repo_summary.py). as_list: is `node` in such a
    list position? This counts statically supplied tools, not the ones
    active in one run."""
    node = js_ast.unwrap(node)
    if node is None:
        return []
    kind = node.type
    if kind == "array":
        return [n for e in elements(node) for n in bound_tools(e, index, sources, seen, as_list=False)]
    if kind == "spread_element":
        return bound_tools(node.named_children[0], index, sources, seen, as_list=True)
    if kind == "object":
        names = []
        for prop in elements(node):
            if prop.type == "pair":
                names.extend(bound_tools(prop.child_by_field_name("value"), index, sources, seen, as_list=False))
            elif prop.type in ("shorthand_property_identifier", "spread_element"):
                names.extend(bound_tools(prop, index, sources, seen, as_list=prop.type == "spread_element"))
        return names
    if kind in ("call_expression", "new_expression") and _is_tool_factory(node, index):
        name = _js_tool_name(node)
        return [name] if name else []
    if kind == "new_expression":
        options = js_ast.unwrap(first_argument(node))
        name = (js_ast.string_value(object_property(options, "name"))
                if options is not None and options.type == "object" else None)
        return [name] if name else []
    if kind in ("identifier", "shorthand_property_identifier"):
        return _bound_name(js_ast.text(node), index, sources, seen, is_call=False, as_list=as_list)
    if kind == "call_expression":
        callee = js_ast.unwrap(node.child_by_field_name("function"))
        if callee is not None and callee.type == "identifier":
            return _bound_name(js_ast.text(callee), index, sources, seen, is_call=True, as_list=as_list)
    return []


def _bound_name(name, index, sources, seen, is_call, as_list):
    """A variable (or, is_call, a function called) in a `tools:` value."""
    unresolved = [UNRESOLVED_LIST_PREFIX + name if as_list else name]
    key = (index.path, name)
    if key in seen:
        return []
    seen = seen | {key}
    candidates = [(d.start_byte, "value", d) for d in index.declarations.get(name, [])]
    if is_call:
        candidates += [(f.start_byte, "function", f) for f in index.functions.get(name, [])]
    position = index.import_position(name)
    if position is not None:
        candidates.append((position, "import", None))
    for _, kind, node in sorted(candidates, key=lambda c: c[0]):
        if kind == "import":
            target = index.relative_import(name, sources)
            if target is None:
                continue
            other, export = target
            # one hop only: the imported file's own imports are not followed
            return _bound_name(export, other, {}, seen, is_call, as_list)
        value = node if kind == "function" else js_ast.unwrap(node.child_by_field_name("value"))
        if not is_call:
            # a list built at runtime (`await loadTools()`, `[]` filled by
            # .push) or a tool from a custom factory: see bound_tools
            return bound_tools(value, index, sources, seen, as_list) or unresolved
        if value is None or value.type not in ("function_declaration", "generator_function_declaration",
                                                "arrow_function", "function_expression", "function"):
            return []
        return [n for r in _returned_lists(value) for n in bound_tools(r, index, sources, seen)]
    return [] if is_call else unresolved


def _returned_lists(function_node):
    """Array literals a function returns directly (`return [a, b]`, `() => [a, b]`)."""
    body = function_node.child_by_field_name("body")
    if body is None:
        return []
    if body.type != "statement_block":
        values = [body]
    else:
        values = [next(iter(elements(s)), None) for s in elements(body) if s.type == "return_statement"]
    return [v for v in map(js_ast.unwrap, values) if v is not None and v.type == "array"]


class JavaScriptTools:
    """Tool definitions (factories, MCP/WebMCP/registries) and tool invocations / MCP calls (JS/TS).

    Mixed into JavaScriptFileAnalysis; reads and writes its state (see
    JavaScriptFileAnalysis.__init__)."""

    @cached_property
    def file_index(self):
        """This file's declarations and imports (values.py), built on first use."""
        return FileIndex(self.filename, self.root, self.aliases, self.shadows)

    def bind_tools_calls(self):
        """`model.bindTools([...])` / `.bind_tools(...)`: LangChain's API for
        handing tools to a model outside its packaged agent constructors.
        Same fields as the Python ones (llm_clients.py): the model variable,
        the import it was created from, and the tools. Tools are read only
        from a list -- an array literal or a variable declared as one, as in
        Python -- and resolved like an agent's `tools:`, so they carry the
        names of their definitions; anything else (`bindTools(tools)` with a
        parameter, an options object) records no names."""
        calls = []
        for node, callee, method in self.method_calls():
            if method not in ("bindTools", "bind_tools"):
                continue
            obj = js_ast.unwrap(callee.child_by_field_name("object"))
            receiver = identity(obj)
            if obj is not None and obj.type in ("call_expression", "new_expression"):
                # `new ChatOpenAI({...}).bindTools([...])`
                package, module = import_source(
                    obj.child_by_field_name("function" if obj.type == "call_expression" else "constructor"),
                    self.aliases, self.shadows)
            else:
                package, module = self._creation_import(receiver)
            tools = self._bound_list(first_argument(node))
            calls.append({
                "line": js_ast.line(node), "variable": receiver, "framework": "LangChain",
                "matched_call": f"{js_ast.text(callee)}(", "tool_names": tools or None,
                "package": package, "module": module, "params": call_params(node),
            })
        return calls

    def _bound_list(self, node):
        node = js_ast.unwrap(node)
        if node is not None and node.type == "identifier":
            declared = self.file_index.declarations.get(js_ast.text(node), [])
            node = js_ast.unwrap(declared[0].child_by_field_name("value")) if declared else None
        if node is None or node.type != "array":
            return []
        return bound_tools(node, self.file_index, self.javascript_sources or {})

    def _creation_import(self, variable):
        """(package, module) of the call / `new` a variable was created by
        (`const llm = new ChatOpenAI()` -> @langchain/openai), else (None, None)."""
        for declarator in self.file_index.declarations.get(variable or "", []):
            value = js_ast.unwrap(declarator.child_by_field_name("value"))
            if value is not None and value.type in ("call_expression", "new_expression"):
                callee = value.child_by_field_name("function" if value.type == "call_expression" else "constructor")
                return import_source(callee, self.aliases, self.shadows)
        return None, None

    def _tools_bound(self, call_node):
        value = object_property(options_object(call_node), "tools")
        if value is None:
            return []
        return bound_tools(value, self.file_index, self.javascript_sources or {})

    # ------------------------------------------------------------------ #
    # 4. tool definitions
    # ------------------------------------------------------------------ #

    def tool_definitions(self):
        """Import-confirmed tool factories (_JS_TOOL_FACTORIES), plus the
        WebMCP, MCP registry and MCP server definitions (tool_registries.py)."""
        creation_keys = set(self.pending_agents) | set(self.pending_stores)
        definitions = []
        for node, callee, callee_text, is_new in self.calls:
            if js_ast.key(node) in creation_keys:
                continue
            framework, export = callee_binding(callee, self.aliases, self.shadows)
            if framework is None or export not in _JS_TOOL_FACTORIES.get(framework, ()):
                continue
            package, module = import_source(callee, self.aliases, self.shadows)
            definitions.append({
                "name": _js_tool_name(node), "framework": framework, "line": js_ast.line(node),
                "matched_call": f"{'new ' if is_new else ''}{export}(",
                "package": package, "module": module, "params": call_params(node),
            })
            target = assign_target(node)
            if target:
                self.tool_source_by_var[target] = (framework, package, module)
        self.mcp_module = next((b.module for b in self.aliases.values()
                                if (b.module or "").startswith("@modelcontextprotocol/")), None)
        sources = self.javascript_sources or {}
        registered = (webmcp_tool_definitions(self.file_index, self.source, sources)
                      + registry_tool_definitions(self.file_index, self.source, sources)
                      + mcp_server_tool_definitions(self.file_index, self.source))
        seen_definitions = {(d["line"], d["name"]) for d in definitions}
        for d in registered:
            if (d["line"], d["name"]) in seen_definitions:
                continue
            call = d.pop("call")
            module = self.mcp_module if d.get("framework") == "MCP SDK" else None
            definitions.append({
                **d, "package": package_name(module), "module": module,
                "params": call_params(call) if call is not None else [],
            })
        definitions.sort(key=lambda d: d["line"])
        return definitions

    def tool_interactions(self):
        interactions = []
        for node, callee, method in self.method_calls():
            interaction = self._tool_interaction(node, callee, method, identity(callee))
            if interaction is not None:
                interactions.append(interaction)
        return interactions

    def _tool_interaction(self, node, callee, method, receiver):
        """A confirmed tool invoked directly, or an MCP client's callTool."""
        if (method in TOOL_INVOKE_METHODS and receiver in self.tool_source_by_var
                and self.imported_here(callee)):
            kind, (framework, package, module) = "invoke", self.tool_source_by_var[receiver]
            tool = receiver
        elif method in MCP_CALL_TOOL_METHODS and self.mcp_module is not None:
            kind, framework = "mcp_call", "MCP SDK"
            package, module = package_name(self.mcp_module), self.mcp_module
            args = node.child_by_field_name("arguments")
            first = js_ast.unwrap(args.named_children[0]) if args is not None and args.named_children else None
            tool = js_ast.string_value(first if first is None or first.type != "object"
                                       else object_property(first, "name"))
        else:
            return None
        return {
            "kind": kind, "line": js_ast.line(node), "variable": receiver, "method": method,
            "framework": framework, "package": package, "module": module,
            "matched_call": f".{method}(", "params": call_params(node), "tool": tool,
        }
