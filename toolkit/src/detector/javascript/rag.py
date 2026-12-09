"""RAG in JS/TS: stores, writes, reads, retrievers, store-agent links, write taint."""

import re

from ... import js_ast
from .agents import (
    name_option,
)
from .syntax import (
    code_lines,
    call_params,
    enclosing_function,
    identity,
    object_property,
    options_object,
)
from ..patterns import (
    match_constructor_text,
)
from ..shared.rag import (
    SANITIZER_KEYWORDS,
    TAINT_SOURCE_MARKERS,
    RETRIEVER_INVOKE_METHODS,
    RETRIEVER_METHODS,
    STORE_HANDLE_METHODS,
    STORE_HANDLE_NAMESPACE_METHODS,
    STORE_LINK_KWARGS,
    has_sanitizer_nearby,
    integration_store,
    store_at,
)
from ..terms import RAG


_JS_TAINT_SOURCE_MARKERS = TAINT_SOURCE_MARKERS + RAG["javascript"]["extra_taint_source_markers"]  # patterns/terms/rag.toml
_JS_SANITIZER_KEYWORDS = SANITIZER_KEYWORDS + RAG["javascript"]["extra_sanitizer_keywords"]  # patterns/terms/rag.toml
# package -> validation-call regexes that count only where it is imported
_JS_VALIDATOR_IMPORTS = {pkg: [re.compile(p) for p in patterns]
                         for pkg, patterns in RAG["javascript"]["validator_imports"].items()}  # patterns/terms/rag.toml



def is_store_handle_accessor(callee):
    """JS counterpart of _is_store_handle_accessor."""
    callee = js_ast.unwrap(callee)
    if callee is None or callee.type != "member_expression":
        return False
    method = js_ast.text(callee.child_by_field_name("property"))
    if method in STORE_HANDLE_METHODS:
        return True
    obj = js_ast.unwrap(callee.child_by_field_name("object"))
    return (obj is not None and obj.type == "member_expression"
            and method in STORE_HANDLE_NAMESPACE_METHODS.get(
                js_ast.text(obj.child_by_field_name("property")), ()))


def store_receiver(callee):
    """JS counterpart of _resolve_store_receiver: `pc.index("x").upsert(`
    is a write on `pc`."""
    callee = js_ast.unwrap(callee)
    if callee is None or callee.type != "member_expression":
        return None
    node = js_ast.unwrap(callee.child_by_field_name("object"))
    while node is not None and node.type == "call_expression":
        func = node.child_by_field_name("function")
        if not is_store_handle_accessor(func):
            return None
        node = js_ast.unwrap(js_ast.unwrap(func).child_by_field_name("object"))
    return identity(node)


def _js_integration_store(callee, aliases, shadows):
    """JS counterpart of _py_integration_store: `new MemoryVectorStore(..)`,
    `Chroma.fromDocuments(..)` from @langchain/community/vectorstores/chroma."""
    callee = js_ast.unwrap(callee)
    method = None
    if callee is not None and callee.type == "member_expression":
        method = js_ast.text(callee.child_by_field_name("property"))
        callee = js_ast.unwrap(callee.child_by_field_name("object"))
    if callee is None or callee.type != "identifier":
        return None
    binding = js_ast.visible_binding(callee, aliases, shadows)
    if binding is None or not binding.module:
        return None
    class_name = binding.export if binding.export not in (None, "default") else js_ast.text(callee)
    return integration_store(binding.module, class_name, method, js_ast.package_framework(binding.module))


def _js_write_taint(call_node, assigns_by_func_and_name):
    """JS counterpart of _is_write_argument_tainted. The dominant JS shape
    is an options object (`collection.add({ documents: [doc], ids })`), so
    objects and arrays are unwrapped two levels deep. Same one-hop,
    same-function lookback, same caveat: a keyword heuristic, not dataflow."""
    args = call_node.child_by_field_name("arguments")
    if args is None or not args.named_children:
        return False, None
    def flatten(node, depth):
        node = js_ast.unwrap(node)
        if node is None:
            return []
        if depth and node.type == "array":
            return [n for e in node.named_children for n in flatten(e, depth - 1)]
        if depth and node.type == "object":
            return [n for c in node.named_children
                    for n in flatten(c.child_by_field_name("value") if c.type == "pair" else c, depth - 1)]
        return [node]

    # two levels: `{ documents: [doc] }` and `[{ id, values: doc }]`
    flat = flatten(args.named_children[0], 2)
    func_ctx = enclosing_function(call_node)
    markers = [m.replace("_", "") for m in _JS_TAINT_SOURCE_MARKERS]
    for candidate in flat:
        if candidate.type in ("identifier", "shorthand_property_identifier"):
            source_node = assigns_by_func_and_name.get((func_ctx, js_ast.text(candidate)))
            source_text = js_ast.text(source_node if source_node is not None else candidate)
        else:
            source_text = js_ast.text(candidate)
        lowered = source_text.lower().replace("_", "")
        for marker, original in zip(markers, _JS_TAINT_SOURCE_MARKERS):
            if marker in lowered:
                return True, original
    return False, None


class JavaScriptRag:
    """Store creations, writes, reads, retrievers and store-agent links (JS/TS).

    Mixed into JavaScriptFileAnalysis; reads and writes its state (see
    JavaScriptFileAnalysis.__init__)."""

    def _match_store_creation(self, call):
        framework = call.binding[0]
        store_frameworks = set(self.rag_creation.frameworks) if self.rag_creation else set()
        store_framework = (self._match(self.rag_creation, "rag_creation", framework, call.call_text,
                                       call.canonical_text) if self.rag_creation else None)
        # Generic store labels ("Generic Client" = any `Client(`) are only
        # trusted in JS when the callee comes from a tracked store package:
        # `new Client()` is pg/discord/MCP far more often than a vector DB.
        if (store_framework is not None and store_framework not in store_frameworks
                and store_framework != "Zep JS" and framework not in store_frameworks):
            store_framework = None
        backend = store_framework
        if store_framework is None or store_framework not in store_frameworks:
            integration = _js_integration_store(call.callee, self.aliases, self.shadows)
            if integration is not None:
                store_framework, backend = integration
        if store_framework is not None:
            self.pending_stores[js_ast.key(call.node)] = {
                **self._creation_evidence(call), "framework": store_framework, "backend": backend}

    # ------------------------------------------------------------------ #
    # 7. sites
    # ------------------------------------------------------------------ #

    def store_at(self, variable, line):
        return store_at(variable, line, self.store_framework_by_var,
                         self.store_ref_by_var, self.store_history)

    def store_agent_links(self):
        """`new Agent({ memory: kb })` / `{ retriever }`."""
        links = []
        for var_name, e in self.kept_agents:
            obj = options_object(e["node"])
            for kwarg in STORE_LINK_KWARGS:
                value = js_ast.unwrap(object_property(obj, kwarg))
                if value is None:
                    continue
                linked = js_ast.text(value) if value.type == "shorthand_property_identifier" else identity(value)
                if linked in self.store_framework_by_var and self.imported_here(value):
                    links.append({
                        "store": linked,
                        "store_ref": self.store_at(linked, e["line"])[1],
                        "agent": name_option(e["node"]) or var_name, "line": e["line"],
                    })
                    break
        return links

    def _sanitizer_context(self):
        """(comment-free lines, validator regexes for the packages this file
        imports), computed once and only when a tainted write needs them."""
        if self._sanitizer_cache is None:
            modules = {b.module for b in self.aliases.values()}
            patterns = [p for pkg, ps in _JS_VALIDATOR_IMPORTS.items()
                        if any(m == pkg or m.startswith(pkg + "/") for m in modules) for p in ps]
            self._sanitizer_cache = (code_lines(self.source, self.root), patterns)
        return self._sanitizer_cache

    def rag_sites(self):
        """-> (write_sites, read_sites): calls on a known store."""
        write_sites, read_sites = [], []
        for node, callee, method in self.method_calls():
            receiver = store_receiver(callee)
            store_framework, store_ref = self.store_at(receiver, js_ast.line(node))
            if store_framework is None or not self.imported_here(callee):
                continue
            is_handle = is_store_handle_accessor(callee)
            write = self._write_site(node, method, receiver, store_framework, store_ref, is_handle)
            if write is not None:
                write_sites.append(write)
            read = self._read_site(node, callee, method, receiver, store_framework, store_ref, is_handle)
            if read is not None:
                read_sites.append(read)
        return write_sites, read_sites

    def _write_site(self, node, method, receiver, store_framework, store_ref, is_handle):
        if is_handle or match_constructor_text(
                f".{method}(", self.rag_writes, require_confirmation=False) is None:
            return None
        tainted, taint_source = _js_write_taint(node, self.assigns_by_func_and_name)
        sanitized_nearby = False
        if tainted:
            code_lines, validators = self._sanitizer_context()
            sanitized_nearby = has_sanitizer_nearby(code_lines, js_ast.line(node),
                                                    keywords=_JS_SANITIZER_KEYWORDS, patterns=validators)
        return {
            "line": js_ast.line(node), "variable": receiver, "method": method,
            "framework": store_framework, "store": store_ref, "params": call_params(node),
            "tainted": tainted, "taint_source": taint_source,
            "sanitizer_nearby": sanitized_nearby,
            "unsanitized": tainted and not sanitized_nearby,
        }

    def _read_site(self, node, callee, method, receiver, store_framework, store_ref, is_handle):
        obj = js_ast.unwrap(callee.child_by_field_name("object"))
        is_retriever_chain = (obj is not None and obj.type == "call_expression"
                              and (f := obj.child_by_field_name("function")) is not None
                              and js_ast.unwrap(f).type == "member_expression"
                              and js_ast.text(js_ast.unwrap(f).child_by_field_name("property")) in RETRIEVER_METHODS)
        is_retriever_read = method in RETRIEVER_INVOKE_METHODS and (
            receiver in self.retriever_vars or is_retriever_chain)
        is_read_pattern = match_constructor_text(
            f".{method}(", self.rag_reads, require_confirmation=False) is not None
        if not ((is_read_pattern and (not is_handle or method in STORE_HANDLE_METHODS)) or is_retriever_read):
            return None
        return {
            "line": js_ast.line(node), "variable": receiver, "method": method,
            "framework": store_framework, "store": store_ref, "params": call_params(node),
        }
