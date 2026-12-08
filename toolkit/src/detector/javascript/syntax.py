"""Generic JS/TS tree-sitter helpers (callee text, identity, imports, params). No detection rules."""

import posixpath

from ... import js_ast
from .agent_tables import (
    AGENT_EXPORTS,
)
from ..results import (
    clip_param,
)


def js_callee_text(node):
    """`a.b.c` for an identifier/member chain; anything else in the chain
    becomes `_`, so argument text never leaks into pattern matching."""
    node = js_ast.unwrap(node)
    if node is None:
        return "_"
    if node.type in ("identifier", "this", "super"):
        return js_ast.text(node)
    if node.type == "member_expression":
        prop = node.child_by_field_name("property")
        return f"{js_callee_text(node.child_by_field_name('object'))}.{js_ast.text(prop)}"
    return "_"


def identity(node):
    """JS counterpart of resolve_identity: `kb` -> "kb", `this.kb.x` ->
    "this.kb", `client.chat.completions` -> "client"."""
    node = js_ast.unwrap(node)
    chain = []
    while node is not None and node.type == "member_expression":
        chain.append(js_ast.text(node.child_by_field_name("property")))
        node = js_ast.unwrap(node.child_by_field_name("object"))
    if node is None:
        return None
    if node.type == "this" and chain:
        return f"this.{chain[-1]}"
    if node.type == "identifier":
        return js_ast.text(node)
    return None


def root_identifier(node):
    """The identifier an `a.b().c` chain starts from, or None (`this`, a
    literal, a parenthesised expression)."""
    node = js_ast.unwrap(node)
    while node is not None and node.type in ("member_expression", "call_expression"):
        node = js_ast.unwrap(node.child_by_field_name(
            "object" if node.type == "member_expression" else "function"))
    return node if node is not None and node.type == "identifier" else None


def callee_binding(callee, aliases, shadows):
    """-> (framework or None, export name or None) for the import THIS
    callee traces back to -- the JS equivalent of
    frameworks_for_call_identifier. `Agent(` resolves through its own
    import; `ns.Agent(` through the namespace import of `ns`."""
    callee = js_ast.unwrap(callee)
    if callee is None:
        return None, None
    if callee.type == "identifier":
        binding = js_ast.visible_binding(callee, aliases, shadows)
        if binding is None:
            return None, None
        export = binding.export if binding.export not in (None, "default") else js_ast.text(callee)
    elif callee.type == "member_expression":
        root = js_ast.unwrap(callee.child_by_field_name("object"))
        while root is not None and root.type == "member_expression":
            root = js_ast.unwrap(root.child_by_field_name("object"))
        if root is None or root.type != "identifier":
            return None, None
        binding = js_ast.visible_binding(root, aliases, shadows)
        if binding is None:
            return None, None
        export = js_ast.text(callee.child_by_field_name("property"))
    else:
        return None, None
    framework = js_ast.package_framework(binding.module)
    # Ordinary function names (query, agentLoop, ...) only count when they
    # are the SDK's actual agent entry points, not any other export.
    if framework in AGENT_EXPORTS and export not in AGENT_EXPORTS[framework]:
        return None, export
    return framework, export


def assign_target(call_node):
    """The variable a creation is bound to: `const a = new X()`,
    `this.a = new X()`, class field `a = new X()` (-> "this.a"). A creation
    at the head of a builder chain is bound to whatever the whole chain is
    assigned to: `const g = new StateGraph(S).addNode(..).addEdge(..)`."""
    def chained(child, parent):
        return ((parent.type == "member_expression"
                 and js_ast.key(parent.child_by_field_name("object")) == js_ast.key(child))
                or (parent.type == "call_expression"
                    and js_ast.key(parent.child_by_field_name("function")) == js_ast.key(child)))

    child, parent = call_node, call_node.parent
    while parent is not None and (parent.type in js_ast._TRANSPARENT or chained(child, parent)):
        child, parent = parent, parent.parent
    if parent is None:
        return None
    if parent.type == "variable_declarator" and js_ast.key(parent.child_by_field_name("value")) == js_ast.key(child):
        name = parent.child_by_field_name("name")
        return js_ast.text(name) if name is not None and name.type == "identifier" else None
    if parent.type == "assignment_expression" and js_ast.key(parent.child_by_field_name("right")) == js_ast.key(child):
        return identity(parent.child_by_field_name("left"))
    if parent.type in ("public_field_definition", "field_definition"):
        name = parent.child_by_field_name("name") or parent.child_by_field_name("property")
        return f"this.{js_ast.text(name)}" if name is not None else None
    return None


def options_object(call_node):
    args = call_node.child_by_field_name("arguments")
    if args is None or not args.named_children:
        return None
    first = js_ast.unwrap(args.named_children[0])
    return first if first is not None and first.type == "object" else None


def object_property(obj, name):
    """Value node of `name: value` or `{ name }` shorthand in an object literal."""
    if obj is None:
        return None
    for prop in obj.named_children:
        if prop.type == "pair":
            k = prop.child_by_field_name("key")
            key_text = js_ast.string_value(k) if k.type == "string" else js_ast.text(k)
            if key_text == name:
                return prop.child_by_field_name("value")
        elif prop.type == "shorthand_property_identifier" and js_ast.text(prop) == name:
            return prop
    return None


def package_name(module):
    """`@langchain/community/vectorstores/chroma` -> `@langchain/community`,
    `chromadb/dist` -> `chromadb`; relative paths stay as they are."""
    if not module or module.startswith("."):
        return module
    parts = module.removeprefix("node:").split("/")
    return "/".join(parts[:2]) if parts[0].startswith("@") else parts[0]


def import_source(callee, aliases, shadows):
    """-> (package, module) for the import a callee traces back to."""
    ident = root_identifier(callee)
    binding = js_ast.visible_binding(ident, aliases, shadows) if ident is not None else None
    if binding is None or not binding.module:
        return None, None
    return package_name(binding.module), binding.module


def call_params(call_node):
    """The call's arguments as source text, one entry each (see
    _PARAM_MAX_CHARS)."""
    args = call_node.child_by_field_name("arguments")
    if args is None:
        return []
    return [clip_param(js_ast.text(a)) for a in args.named_children if a.type != "comment"]


def local_module_paths(filename, module):
    """Repo paths a relative import specifier can resolve to, in the order
    _js_tools tries them."""
    target = posixpath.normpath(posixpath.join(posixpath.dirname(filename), module))
    stem = posixpath.splitext(target)[0]
    exts = (".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs", ".mts", ".cts")
    return ([target] + [stem + e for e in exts] + [target + e for e in exts]
            + [f"{target}/index{e}" for e in exts])


def enclosing_function(node):
    node = node.parent
    while node is not None and node.type not in js_ast._FUNCTION_TYPES:
        node = node.parent
    return js_ast.key(node) if node is not None else None


def code_lines(source, root):
    """The file's lines with every comment blanked out, for the sanitizer check."""
    data = bytearray(source.encode("utf-8"))
    for node in js_ast.walk(root):
        if node.type == "comment":
            for i in range(node.start_byte, node.end_byte):
                if data[i] != 0x0A:
                    data[i] = 0x20
    return [line.rstrip("\r") for line in data.decode("utf-8", "replace").split("\n")]
