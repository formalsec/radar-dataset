"""Tool definitions in JS/TS that are not a factory call: MCP server
registrations (`server.tool("name", ...)`), plain-object tool registries
served by an MCP handler, and WebMCP `provider.registerTool(tool)`.

Covers two shapes neither the tool factories in tools.py nor the regex markers
(unconfirmed, never counted) can see:
  1. A plain-object MCP tool registry (`{ name, description, inputSchema }`
     objects assembled into an array via imports/spreads) that is actually
     served through an MCP tools/list or dispatch handler, following the
     catalog's imports -- object shape alone is NOT enough; the handler must
     reference it.
  2. A tool object passed to WebMCP's `provider.registerTool(tool, ...)`,
     whose `name` may be a string literal or a member expression referring
     to an imported name constant (`WEBMCP_SPA_TOOL.openCountryBrief`).
"""

import re

from ... import js_ast
from .syntax import code_lines, object_property
from .values import elements, first_argument
from ..terms import TOOLS


_TOOL_SCHEMA_KEYS = set(TOOLS["javascript"]["tool_schema_keys"])  # patterns/terms/tools.toml
_TOOL_SHAPE_KEYS = set(TOOLS["javascript"]["tool_shape_extra_keys"]) | _TOOL_SCHEMA_KEYS  # patterns/terms/tools.toml
_MCP_SERVER_TOOL_METHODS = set(TOOLS["javascript"]["mcp_server_tool_methods"])  # patterns/terms/tools.toml

_MCP_DISPATCH_MARKER_RE = re.compile(
    r"['\"]tools/list['\"]|\b(?:ListToolsRequestSchema|CallToolRequestSchema)\b"
)
_WEBMCP_REGISTER_TOOL_RE = re.compile(r"\bregisterTool\s*\(")

# Naming convention for an assembled MCP tool CATALOG specifically --
# TOOL_REGISTRY, TOOLS_REGISTRY, a bare TOOLS, or anything ending in
# `_REGISTRY`. Deliberately does NOT match `CACHE_TOOLS`/`RPC_TOOLS`-style
# per-category arrays (a bare `*_TOOLS` suffix): those are reached anyway,
# via this same identifier's spread resolution once the enclosing registry
# is found, and independently treating each of THEM as its own entry point
# double-counts every tool once per sub-array's own file, confirmed against
# WorldMonitor's actual layout.
_TOOL_REGISTRY_NAME_RE = re.compile(r"(?:[A-Z][A-Z0-9]*_)*REGISTRY|TOOLS")

# Nodes delimited by `{ }`: a binding is visible where its enclosing braces
# also enclose the use.
_BRACE_TYPES = {"statement_block", "class_body", "object", "object_pattern", "switch_body",
                "object_type", "interface_body", "enum_body", "named_imports", "export_clause",
                "jsx_expression"}
_MAX_TRACE_DEPTH = 12


def _hit(name, framework, node, matched_call, call=None):
    return {"name": name, "framework": framework, "line": js_ast.line(node),
            "matched_call": matched_call, "call": call}


def _first_leaf(node):
    """The expression's first token, e.g. `TOOLS` in `TOOLS.map(...)`."""
    while node is not None and node.child_count:
        node = node.children[0]
    return node


def _projection_base(node):
    """What a chain of calls / member accesses starts from: `TOOLS` in
    `TOOLS.filter(f).map(g)`, the array in `[...A].map(g)`."""
    while node is not None and node.type in ("call_expression", "member_expression", "subscript_expression"):
        node = js_ast.unwrap(node.child_by_field_name("function" if node.type == "call_expression" else "object"))
    return node


def _member_call(node, methods):
    """`x.<method>(...)` -> the method's property node, else None."""
    if node.type != "call_expression":
        return None
    callee = node.child_by_field_name("function")
    if callee is None or callee.type != "member_expression":
        return None
    prop = callee.child_by_field_name("property")
    return prop if prop is not None and js_ast.text(prop) in methods else None


# ---------------------------------------------------------------------- #
# Registry values: arrays of tool-shaped objects, through declarations,
# spreads and relative imports (every hop, unlike the `tools:` of an agent)
# ---------------------------------------------------------------------- #

def _default_lookup(index, name, sources):
    """The first declaration or relative named import of `name` in the file."""
    candidates = [(d.start_byte, d) for d in index.declarations.get(name, [])]
    position = index.import_position(name)
    if position is not None:
        candidates.append((position, None))
    for _, declarator in sorted(candidates, key=lambda c: c[0]):
        if declarator is not None:
            return "value", declarator.child_by_field_name("value"), index
        target = index.relative_import(name, sources)
        if target is not None:
            return "import", target[1], target[0]
    return None


def registry_names(node, index, sources, seen=frozenset(), literal=False, lookup=None):
    """Tool names a registry value evaluates to: array literals, `...spread`
    of another array (same file or imported, any number of hops) and
    tool-shaped object literals. With literal=True, `node` is a tool's
    `name` value instead: a string, or a constant / `CONST.member` holding
    one. Unresolved names give nothing, never a guess."""
    node = js_ast.unwrap(node)
    if node is None:
        return []
    kind = node.type
    if literal:
        if kind == "string":
            return [js_ast.string_value(node)]
        if kind == "identifier":
            return _registry_name(js_ast.text(node), index, sources, seen, True, None, lookup)
        if kind == "member_expression":
            obj = js_ast.unwrap(node.child_by_field_name("object"))
            prop = node.child_by_field_name("property")
            if obj is not None and obj.type == "identifier" and prop is not None:
                return _registry_name(js_ast.text(obj), index, sources, seen, True,
                                      js_ast.text(prop), lookup)
        return []
    if kind == "array":
        return [n for e in elements(node) for n in registry_names(e, index, sources, seen, lookup=lookup)]
    if kind == "spread_element":
        return registry_names(node.named_children[0], index, sources, seen, lookup=lookup)
    if kind == "object":
        name = tool_object_name(node, index, sources, seen, lookup)
        return [name] if name else []
    # projections: `TOOLS.map(...)`, `[...A, ...B].map(withSession)`, `TOOLS.filter(...)`
    base = _projection_base(node)
    if base is None:
        return []
    if base.type == "identifier":
        return _registry_name(js_ast.text(base), index, sources, seen, False, None, lookup)
    if base.type != node.type:
        return registry_names(base, index, sources, seen, lookup=lookup)
    return []


def _registry_name(name, index, sources, seen, literal, member, lookup):
    key = (index.path, name)
    if key in seen:
        return []
    seen = seen | {key}
    found = (lookup or _default_lookup)(index, name, sources)
    if found is None:
        return []
    kind, value, where = found
    if where is not index:
        lookup = None  # another file: its own declarations, all visible
    if kind == "import":
        return _registry_name(value, where, sources, seen, literal, member, lookup)
    if literal:
        value = js_ast.unwrap(value)
        if (value is not None and value.type == "call_expression"
                and js_ast.text(value.child_by_field_name("function")) == "Object.freeze"):
            value = js_ast.unwrap(first_argument(value))
        if member is not None:
            if value is None or value.type != "object":
                return []
            value = object_property(value, member)
    return registry_names(value, where, sources, seen, literal, lookup)


def tool_object_name(obj, index, sources, seen=frozenset(), lookup=None):
    """The statically known `name` of a tool-shaped object literal (`name`
    plus a schema / description / execute key), else None."""
    keys, name_value = set(), None
    for prop in elements(obj):
        if prop.type == "pair":
            k = prop.child_by_field_name("key")
            key = js_ast.string_value(k) if k.type == "string" else js_ast.text(k)
            keys.add(key)
            if key == "name":
                name_value = prop.child_by_field_name("value")
        elif prop.type == "shorthand_property_identifier":
            keys.add(js_ast.text(prop))
    if "name" not in keys or not (keys & _TOOL_SHAPE_KEYS) or name_value is None:
        return None
    names = registry_names(name_value, index, sources, seen, literal=True, lookup=lookup)
    return names[0] if names else None


# ---------------------------------------------------------------------- #
# The three detectors
# ---------------------------------------------------------------------- #

def mcp_server_tool_definitions(index, source):
    """MCP SDK `server.tool("name", ...)` / `server.registerTool("name", ...)`
    in a file importing an MCP SDK module, with a literal name or a
    same-file `const` string."""
    if "@modelcontextprotocol/" not in source:
        return []
    imports_mcp = False
    constants = {}
    calls = []
    for node in js_ast.walk(index.root):
        if node.type in ("import_statement", "export_statement"):
            module = js_ast.string_value(node.child_by_field_name("source"))
            imports_mcp |= (module or "").startswith("@modelcontextprotocol/")
        elif node.type == "call_expression":
            callee = node.child_by_field_name("function")
            if callee is not None and js_ast.text(callee) == "require":
                module = js_ast.string_value(first_argument(node))
                imports_mcp |= (module or "").startswith("@modelcontextprotocol/")
            prop = _member_call(node, _MCP_SERVER_TOOL_METHODS)
            if prop is not None:
                calls.append((node, prop))
        elif (node.type == "lexical_declaration"
              and js_ast.text(node.children[0]) == "const"):
            for declarator in elements(node):
                name = declarator.child_by_field_name("name")
                value = js_ast.string_value(declarator.child_by_field_name("value"))
                if name is not None and value is not None:
                    constants.setdefault(js_ast.text(name), value)
    if not imports_mcp:
        return []
    hits, seen_names = [], set()
    for node, prop in calls:
        first = js_ast.unwrap(first_argument(node))
        if first is None:
            continue
        name = js_ast.string_value(first)
        if name is None and first.type == "identifier":
            name = constants.get(js_ast.text(first))
        if name and name not in seen_names:
            seen_names.add(name)
            hits.append(_hit(name, "MCP SDK", prop, f"{js_ast.text(prop)}(", node))
    return hits


def registry_tool_definitions(index, source, sources):
    """The catalog an MCP tools/list or dispatch handler serves (`tools:
    TOOL_REGISTRY`, `tools: TOOLS.map(...)`), or a named registry used in a
    lookup (`TOOL_REGISTRY.find(...)`), resolved to its tools' names. Markers
    in comments, and registries nothing serves, establish nothing."""
    if not _MCP_DISPATCH_MARKER_RE.search("\n".join(code_lines(source, index.root))):
        return []
    hits, seen_names = [], set()
    for node in js_ast.walk(index.root):
        entry = None
        if node.type == "pair":
            k = node.child_by_field_name("key")
            if k is not None and k.type == "property_identifier" and js_ast.text(k) == "tools":
                head = _first_leaf(node.child_by_field_name("value"))
                if head is not None and head.type == "identifier":
                    entry = head
        elif _member_call(node, {"find"}) is not None:
            obj = node.child_by_field_name("function").child_by_field_name("object")
            if obj.type == "identifier" and _TOOL_REGISTRY_NAME_RE.fullmatch(js_ast.text(obj)):
                entry = obj
        if entry is None:
            continue
        for name in registry_names(entry, index, sources):
            if name not in seen_names:
                seen_names.add(name)
                hits.append(_hit(name, "MCP SDK", entry, js_ast.text(entry)))
    return hits


def webmcp_tool_definitions(index, source, sources):
    """Tool objects passed to `.registerTool(tool)`, traced through local
    bindings, named factory functions, function parameters, `.map`/`.forEach`
    callbacks and for-of loops (at most 12 hops). Same-named bindings in
    different scopes are kept apart; anything computed gives nothing."""
    if not _WEBMCP_REGISTER_TOOL_RE.search(source):
        return []
    hits, seen_names = [], set()
    tracer = _Tracer(index, sources)
    for node in js_ast.walk(index.root):
        prop = _member_call(node, {"registerTool"})
        if prop is None:
            continue
        for name in tracer.trace(first_argument(node), prop):
            if name and name not in seen_names:
                seen_names.add(name)
                # registerTool is shared by WebMCP, Pi, OpenClaw and others;
                # the method name confirms no particular framework.
                hits.append(_hit(name, None, prop, "registerTool(", node))
    return hits


# ---------------------------------------------------------------------- #
# WebMCP: following a registered value back to the object literal
# ---------------------------------------------------------------------- #

def _braces(node):
    """Keys of the `{ }` nodes enclosing `node`, outermost first."""
    out = []
    parent = node.parent
    while parent is not None:
        if parent.type in _BRACE_TYPES:
            out.append(js_ast.key(parent))
        parent = parent.parent
    return tuple(reversed(out))


def _visible(binding, use):
    scope = _braces(binding)
    return _braces(use)[:len(scope)] == scope


def _parameter_names(function_node):
    """First identifier of each parameter (`(a, b = 1, {c})` -> a, b, None)."""
    params = function_node.child_by_field_name("parameters")
    names = []
    for p in elements(params) if params is not None else []:
        p = p.child_by_field_name("pattern") or p
        if p.type == "assignment_pattern":
            p = p.child_by_field_name("left")
        names.append(js_ast.text(p) if p is not None and p.type == "identifier" else None)
    return names


def _within(node, outer):
    return outer.start_byte <= node.start_byte and node.end_byte <= outer.end_byte


class _Tracer:
    def __init__(self, index, sources):
        self.index, self.sources = index, sources
        self.function_calls = {}  # function name -> call nodes `name(...)`
        for node in js_ast.walk(index.root):
            if node.type == "call_expression":
                callee = node.child_by_field_name("function")
                if callee is not None and callee.type == "identifier":
                    self.function_calls.setdefault(js_ast.text(callee), []).append(node)

    def visible_lookup(self, pos):
        """Lookup restricted to the declarations visible before `pos`, then the imports."""
        index = self.index

        def lookup(where, name, sources):
            if where is not index:
                return _default_lookup(where, name, sources)
            for d in index.declarations.get(name, []):
                if d.start_byte < pos.start_byte and _visible(d, pos):
                    return "value", d.child_by_field_name("value"), index
            target = index.relative_import(name, sources)
            return ("import", target[1], target[0]) if target is not None else None
        return lookup

    def trace(self, expr, pos, seen=frozenset(), depth=0):
        expr = js_ast.unwrap(expr)
        if expr is None or depth >= _MAX_TRACE_DEPTH:
            return []
        key = (js_ast.key(expr), js_ast.key(pos))
        if key in seen:
            return []
        seen = seen | {key}

        def follow(value, where):
            return self.trace(value, where, seen, depth + 1)

        if expr.type in ("array", "object"):
            return registry_names(expr, self.index, self.sources, lookup=self.visible_lookup(pos))
        if expr.type == "call_expression":
            callee = js_ast.unwrap(expr.child_by_field_name("function"))
            if callee is None or callee.type != "identifier":
                return []
            candidates = [f for f in self.index.functions.get(js_ast.text(callee), [])
                          if _visible(f, pos)]
            if len(candidates) != 1:
                return []
            # Only direct returns from the factory body, not nested callbacks.
            body = candidates[0].child_by_field_name("body")
            return [n for stmt in elements(body) if stmt.type == "return_statement"
                    for n in follow(next(iter(elements(stmt)), None), stmt)]
        if expr.type != "identifier":
            return []
        name = js_ast.text(expr)

        # a callback / loop variable: follow the collection it iterates
        for anc in _ancestors(pos):
            collection = _iterated_collection(anc, name, pos)
            if collection is not None:
                return follow(collection, anc)

        owner = next((a for a in _ancestors(pos) if a.type in ("function_declaration",
                                                              "generator_function_declaration")
                      and _within(pos, a.child_by_field_name("body"))), None)
        params = _parameter_names(owner) if owner is not None else []
        candidates = [d for d in self.index.declarations.get(name, [])
                      if d.start_byte < pos.start_byte and _visible(d, pos)
                      and (name not in params or _within(d, owner.child_by_field_name("body")))]
        if candidates:
            d = max(candidates, key=lambda d: (len(_braces(d)), d.start_byte))
            value = d.child_by_field_name("value")
            return follow(value, value)
        if name in params:
            # a parameter: follow the argument at every call of its function
            param_index = params.index(name)
            owner_name = owner.child_by_field_name("name")
            names = []
            for call in self.function_calls.get(js_ast.text(owner_name), []):
                if not _visible(owner_name, call):
                    continue
                args = elements(call.child_by_field_name("arguments"))
                if param_index < len(args):
                    names.extend(follow(args[param_index], call))
            return names
        return []


def _ancestors(node):
    node = node.parent
    while node is not None:
        yield node
        node = node.parent


def _iterated_collection(node, name, pos):
    """The collection `name` iterates when `node` is `coll.map((name) => ...)` /
    `coll.forEach(...)` (pos in the callback body) or `for (const name of coll)`."""
    if node.type == "arrow_function":
        params = node.child_by_field_name("parameters")
        body = node.child_by_field_name("body")
        call = node.parent.parent if node.parent is not None else None
        if (params is None or body is None or not _within(pos, body) or call is None
                or _parameter_names(node)[:1] != [name] or node.parent.type != "arguments"
                or first_argument(call) is None or js_ast.key(first_argument(call)) != js_ast.key(node)
                or _member_call(call, {"map", "forEach"}) is None):
            return None
        collection = call.child_by_field_name("function").child_by_field_name("object")
        return collection if collection.type == "identifier" else None
    if node.type == "for_in_statement":
        left, body = node.child_by_field_name("left"), node.child_by_field_name("body")
        kind = node.child_by_field_name("kind")
        operator = node.child_by_field_name("operator")
        if (left is not None and left.type == "identifier" and js_ast.text(left) == name
                and kind is not None and js_ast.text(kind) == "const"
                and operator is not None and js_ast.text(operator) == "of"
                and body is not None and body.type == "statement_block" and _within(pos, body)):
            return node.child_by_field_name("right")
    return None
