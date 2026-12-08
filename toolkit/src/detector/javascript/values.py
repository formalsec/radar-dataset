"""Following a JS/TS name to its value (tree-sitter): the declarations,
function declarations and named imports of a file, and the other repo file a
relative import points to. Used by tools.py (the `tools:` of an agent) and
tool_registries.py (MCP / WebMCP tool registries). No detection rules."""

from functools import lru_cache

from ... import js_ast
from .syntax import local_module_paths


def elements(node):
    """The named children of an array / object / argument list, minus comments."""
    return [c for c in node.named_children if c.type != "comment"]


def first_argument(call_node):
    args = call_node.child_by_field_name("arguments")
    rest = elements(args) if args is not None else []
    return rest[0] if rest else None


class FileIndex:
    """One parsed file: where each name is declared, and what it imports."""

    def __init__(self, path, root, aliases=None, shadows=None):
        self.path, self.root = path, root
        self.aliases = aliases if aliases is not None else js_ast.build_import_aliases(root)
        self._shadows = shadows
        self.declarations = {}  # name -> [variable_declarator with a value], in document order
        self.functions = {}     # name -> [function_declaration], in document order
        for node in js_ast.walk(root):
            if node.type == "variable_declarator":
                name = node.child_by_field_name("name")
                if (name is not None and name.type == "identifier"
                        and node.child_by_field_name("value") is not None):
                    self.declarations.setdefault(js_ast.text(name), []).append(node)
            elif node.type in ("function_declaration", "generator_function_declaration"):
                name = node.child_by_field_name("name")
                if name is not None:
                    self.functions.setdefault(js_ast.text(name), []).append(node)

    @property
    def shadows(self):
        if self._shadows is None:
            self._shadows = js_ast.build_shadows(self.root, self.aliases)
        return self._shadows

    def relative_import(self, name, sources):
        """(file the named import `name` comes from, the name it has there), or
        None when `name` is not imported by name from a repo file."""
        binding = self.aliases.get(name)
        if (binding is None or binding.export in (None, "default") or not sources
                or not (binding.module or "").startswith(".")):
            return None
        for path in local_module_paths(self.path, binding.module):
            if path in sources:
                return parsed(path, sources[path]), binding.export
        return None

    def import_position(self, name):
        binding = self.aliases.get(name)
        return binding.node_key[0] if binding is not None else None


@lru_cache(maxsize=256)
def parsed(path, source):
    """Another repo file, parsed once per scan (keyed by its text)."""
    root, _ = js_ast.parse(source, path)
    return FileIndex(path, root)
