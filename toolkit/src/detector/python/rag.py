"""RAG in Python: stores, writes, reads, retrievers, store-agent links, write taint."""

import ast
import io
import tokenize
from functools import cached_property

from ..frameworks import (
    resolve_module_framework,
)
from ..patterns import (
    match_constructor_text,
)
from .syntax import (
    canonical_call_text,
    first_call_argument,
    call_params,
    import_source,
    resolve_expr_text,
    resolve_identity,
    resolve_variable_aliases,
    walk_with_function_context,
    wrapping_call_framework,
)
from ..shared.rag import (
    TAINT_SOURCE_MARKERS,
    RETRIEVER_INVOKE_METHODS,
    RETRIEVER_METHODS,
    STORE_HANDLE_METHODS,
    STORE_HANDLE_NAMESPACE_METHODS,
    KNOWLEDGE_MODULES,
    KNOWLEDGE_STORE_KWARGS,
    STORE_LINK_KWARGS,
    has_sanitizer_nearby,
    integration_store,
    store_at,
)


def _is_store_handle_accessor(func_node):
    """`<x>.get_collection(`, `<x>.Index(`, `<x>.collections.get(` -- see
    STORE_HANDLE_METHODS."""
    if not isinstance(func_node, ast.Attribute):
        return False
    if func_node.attr in STORE_HANDLE_METHODS:
        return True
    return (isinstance(func_node.value, ast.Attribute)
            and func_node.attr in STORE_HANDLE_NAMESPACE_METHODS.get(func_node.value.attr, ()))


def _resolve_store_receiver(func_node):
    """resolve_identity for the receiver of `recv.method(...)`, seeing
    through chained handle accessors: `client.get_collection("x").add(` is
    a write on `client`."""
    node = func_node.value
    while True:
        if isinstance(node, ast.Await):
            node = node.value
        elif isinstance(node, ast.Call) and _is_store_handle_accessor(node.func):
            node = node.func.value
        else:
            break
    return resolve_identity(node)


def resolve_store_handles(tree, *store_dicts):
    """`collection = client.get_collection("x")`: `collection` inherits
    whatever `client` resolved to. Same fixed-point shape as
    resolve_variable_aliases, for handle accessors instead of bare names."""
    changed = True
    while changed:
        changed = False
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign):
                if len(node.targets) != 1:
                    continue
                target_node, value_node = node.targets[0], node.value
            elif isinstance(node, ast.AnnAssign):
                target_node, value_node = node.target, node.value
            else:
                continue
            if isinstance(value_node, ast.Await):
                value_node = value_node.value
            if not (isinstance(value_node, ast.Call) and _is_store_handle_accessor(value_node.func)):
                continue
            target = resolve_identity(target_node)
            source_var = _resolve_store_receiver(value_node.func)
            if target is None or source_var is None or target == source_var:
                continue
            for d in store_dicts:
                if source_var in d and target not in d:
                    d[target] = d[source_var]
                    changed = True


def _py_integration_store(callee, import_aliases):
    canonical = canonical_call_text(callee, import_aliases)
    if not canonical:
        return None
    parts = canonical[:-1].split(".")
    method = None
    if len(parts) >= 2 and not parts[-1][:1].isupper():
        method, parts = parts[-1], parts[:-1]
    if len(parts) < 2:
        return None
    module, class_name = ".".join(parts[:-1]), parts[-1]
    return integration_store(module, class_name, method, resolve_module_framework(module))




def _is_write_argument_tainted(call_node, assigns_by_func_and_name, func_ctx):
    """One-hop taint check on a rag_writes call's first argument, unwrapping
    one level of list/tuple (since `.add(documents=[x])` is the dominant
    real shape). NOT real dataflow propagation -- see module docstring."""
    arg_node = first_call_argument(call_node)
    if arg_node is None:
        return False, None

    candidates = arg_node.elts if isinstance(arg_node, (ast.List, ast.Tuple)) else [arg_node]
    for candidate in candidates:
        if isinstance(candidate, ast.Name):
            source_expr = assigns_by_func_and_name.get((func_ctx, candidate.id))
            source_text = resolve_expr_text(source_expr) if source_expr is not None else candidate.id
        else:
            source_text = resolve_expr_text(candidate)
        lowered = source_text.lower()
        for marker in TAINT_SOURCE_MARKERS:
            if marker in lowered:
                return True, marker
    return False, None


class PythonRag:
    """Store creations, writes, reads, retrievers and store-agent links (Python).

    Mixed into PythonFileAnalysis; reads and writes its state (see
    PythonFileAnalysis.__init__)."""

    @cached_property
    def code_lines(self):
        """source_lines with comments blanked out, for the sanitizer check.
        Computed only when a tainted write needs it."""
        lines = list(self.source_lines)
        try:
            tokens = tokenize.generate_tokens(io.StringIO("\n".join(lines) + "\n").readline)
            for tok in tokens:
                if tok.type == tokenize.COMMENT and tok.start[0] <= len(lines):
                    row, col = tok.start
                    lines[row - 1] = lines[row - 1][:col]
        except (tokenize.TokenError, SyntaxError):
            return self.source_lines
        return lines

    def _match_store_creation(self, node, callee, call_text, canonical_text, call_frameworks):
        store_framework = None
        if self.rag_creation is not None:
            store_framework = match_constructor_text(call_text, self.rag_creation, call_frameworks)
            if store_framework is None and canonical_text:
                store_framework = match_constructor_text(canonical_text, self.rag_creation, call_frameworks)
        # "Generic Client" is any `Client(`: only a store when the name comes
        # from a tracked store package (chromadb.HttpClient is Chroma), same
        # rule as the JS pass. Otherwise it is genai.Client(), httpx.Client()...
        if store_framework == "Generic Client":
            tracked = call_frameworks & set(self.rag_creation.frameworks)
            store_framework = sorted(tracked)[0] if tracked else None
        if store_framework is None and isinstance(callee, ast.Name):
            store_framework = self.extra_store_classes.get(callee.id)
        backend = store_framework
        if store_framework is None or store_framework not in self.rag_creation.frameworks:
            integration = _py_integration_store(callee, self.import_aliases)
            if integration is not None:
                store_framework, backend = integration
        if store_framework is None:
            return
        self.pending_store_calls[id(node)] = {
            "framework": store_framework, "backend": backend,
            "line": node.lineno,
            "col": node.col_offset + 1,
            "call_node": node,
            "matched_call": call_text,
            "params": call_params(node),
            **dict(zip(("package", "module"), import_source(callee, self.import_aliases))),
        }

    def resolve_stores(self):
        prelim = self._prelim_framework_by_var(self.pending_store_calls)
        wrapped_store_receivers = {}
        for call_id, entry in self.pending_store_calls.items():
            var_name = self.assign_target_for_call.get(call_id)
            wrapped_framework = wrapping_call_framework(entry["call_node"], var_name, prelim)
            if wrapped_framework is not None:
                if var_name:
                    self.store_framework_by_var[var_name] = wrapped_framework
                    wrapped_store_receivers[var_name] = resolve_identity(entry["call_node"].func)
                continue  # same store as the receiver -- don't count a second one
            if var_name:
                self.store_framework_by_var[var_name] = entry["framework"]
                self.store_ref_by_var[var_name] = (entry["line"], entry["col"])
                self.store_history.setdefault(var_name, []).append(
                    ((entry["line"], entry["col"]), entry["framework"]))
            self.named_stores.append({
                "variable": var_name, "framework": entry["framework"], "backend": entry["backend"],
                "line": entry["line"], "col": entry["col"], "matched_call": entry["matched_call"],
                "package": entry["package"], "module": entry["module"], "params": entry["params"],
            })
        for var_name, receiver in wrapped_store_receivers.items():
            if receiver in self.store_ref_by_var:
                self.store_ref_by_var.setdefault(var_name, self.store_ref_by_var[receiver])
        self._resolve_knowledge_bases()

    def _store_value(self, node, line):
        """(framework, ref) of the store an expression is: a store variable
        (`kb`, `self.kb`), a store created right there (`PgVector(...)`), or a
        knowledge base wrapping either. None otherwise."""
        if isinstance(node, ast.Call):
            entry = self.pending_store_calls.get(id(node))
            if entry is not None:
                return entry["framework"], (entry["line"], entry["col"])
            return self._knowledge_store(node)
        variable = resolve_identity(node)
        if variable is None:
            return None
        framework, ref = self.store_at(variable, line)
        return (framework, ref) if framework is not None else None

    def _knowledge_store(self, call_node):
        """`Knowledge(vector_db=db)` / `PDFUrlKnowledgeBase(vector_db=PgVector(...))`
        from an Agno knowledge module -> (framework, ref) of the store it wraps."""
        canonical = canonical_call_text(call_node.func, self.import_aliases) or ""
        if not canonical.startswith(tuple(m + "." for m in KNOWLEDGE_MODULES)):
            return None
        for kw in call_node.keywords:
            if kw.arg in KNOWLEDGE_STORE_KWARGS:
                return self._store_value(kw.value, call_node.lineno)
        return None

    def _resolve_knowledge_bases(self):
        """`kb = Knowledge(vector_db=...)`: `kb` holds the wrapped store, like a
        handle (`collection = client.get_collection()`)."""
        for node in ast.walk(self.tree):
            if not isinstance(node, ast.Call):
                continue
            var_name = self.assign_target_for_call.get(id(node))
            if not var_name or var_name in self.store_framework_by_var:
                continue
            store = self._knowledge_store(node)
            if store is not None and store[1] is not None:
                framework, ref = store
                self.store_framework_by_var[var_name] = framework
                self.store_ref_by_var[var_name] = ref
                self.store_history.setdefault(var_name, []).append((ref, framework))

    # ------------------------------------------------------------------ #
    # 7. sites
    # ------------------------------------------------------------------ #

    def store_at(self, variable, line):
        return store_at(variable, line, self.store_framework_by_var,
                         self.store_ref_by_var, self.store_history)

    def store_agent_links(self):
        """`Agent(memory=kb)` / `Agent(knowledge=self.kb)` where the value is a
        known store (local or imported) or a handle on one, or a store / Agno
        knowledge base created right there. Runs after the handle pass:
        `Agent(retriever=r)` with `r = kb.as_retriever()` links the agent to `kb`."""
        links = []
        for call_id, entry in self.pending_agent_calls.items():
            for kw in entry["call_node"].keywords:
                if kw.arg not in STORE_LINK_KWARGS:
                    continue
                store = self._store_value(kw.value, entry["line"])
                if store is None:
                    continue
                links.append({
                    "store": resolve_identity(kw.value) if not isinstance(kw.value, ast.Call) else None,
                    "store_ref": store[1],
                    "agent": entry["name"] or self.agent_var_by_call_id.get(call_id),
                    "line": entry["line"],
                })
                break
        return links

    def write_sites(self):
        """rag_writes calls whose receiver is a CONFIRMED store. Verbs like
        `.add(` are generic, so a call on anything that is not a known store
        is not recorded at all."""
        sites = []
        if self.rag_writes is None:
            return sites
        for node, func_ctx in walk_with_function_context(self.tree):
            if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
                continue
            method_text = f".{node.func.attr}("
            if match_constructor_text(method_text, self.rag_writes, require_confirmation=False) is None:
                continue
            receiver = _resolve_store_receiver(node.func)
            framework, store_ref = self.store_at(receiver, node.lineno)
            if framework is None or _is_store_handle_accessor(node.func):
                continue
            tainted, taint_source = _is_write_argument_tainted(node, self.assigns_by_func_and_name, func_ctx)
            sanitized_nearby = has_sanitizer_nearby(self.code_lines, node.lineno) if tainted else False
            sites.append({
                "line": node.lineno, "variable": receiver, "method": node.func.attr,
                "framework": framework, "store": store_ref, "params": call_params(node),
                "tainted": tainted, "taint_source": taint_source,
                "sanitizer_nearby": sanitized_nearby,
                "unsanitized": tainted and not sanitized_nearby,
            })
        return sites

    def retriever_variables(self):
        """Variables holding a retriever / query engine (`r = kb.as_retriever()`),
        so `r.invoke(q)` later reads from `kb`. Aliases are followed."""
        retriever_vars = {}
        for node in ast.walk(self.tree):
            if isinstance(node, ast.Assign) and len(node.targets) == 1:
                target_node, value_node = node.targets[0], node.value
            elif isinstance(node, ast.AnnAssign) and node.value is not None:
                target_node, value_node = node.target, node.value
            else:
                continue
            value_node = value_node.value if isinstance(value_node, ast.Await) else value_node
            if (isinstance(value_node, ast.Call) and isinstance(value_node.func, ast.Attribute)
                    and value_node.func.attr in RETRIEVER_METHODS):
                target = resolve_identity(target_node)
                if target:
                    retriever_vars[target] = True
        resolve_variable_aliases(self.tree, retriever_vars)
        return retriever_vars

    @staticmethod
    def _is_retriever_chain(func_node):
        """`kb.as_retriever().invoke(` -- the receiver is a retriever call."""
        recv = func_node.value
        recv = recv.value if isinstance(recv, ast.Await) else recv
        return (isinstance(recv, ast.Call) and isinstance(recv.func, ast.Attribute)
                and recv.func.attr in RETRIEVER_METHODS)

    def read_sites(self, retriever_vars):
        """Same confirmed-store-only rule as write_sites, plus reads through
        a retriever variable or chain."""
        sites = []
        if self.rag_reads is None:
            return sites
        for node, _func_ctx in walk_with_function_context(self.tree):
            if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
                continue
            method = node.func.attr
            receiver = _resolve_store_receiver(node.func)
            is_read_pattern = match_constructor_text(f".{method}(", self.rag_reads,
                                                      require_confirmation=False) is not None
            is_retriever_read = method in RETRIEVER_INVOKE_METHODS and (
                receiver in retriever_vars or self._is_retriever_chain(node.func))
            if not (is_read_pattern or is_retriever_read):
                continue
            framework, store_ref = self.store_at(receiver, node.lineno)
            # `.as_retriever(` is both a handle accessor and a read pattern
            # (wiring a retriever IS the read); `collections.get(` is not.
            if framework is None or (is_read_pattern and _is_store_handle_accessor(node.func)
                                     and method not in STORE_HANDLE_METHODS):
                continue
            sites.append({
                "line": node.lineno, "variable": receiver, "method": method,
                "framework": framework, "store": store_ref, "params": call_params(node),
            })
        return sites
