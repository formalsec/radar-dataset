"""JavaScriptFileAnalysis: the walk over one JS/TS file and the ORDER of the steps.
The steps themselves are the mixins in agents.py, rag.py and tools.py."""

from dataclasses import dataclass

from ... import js_ast
from .agents import (
    JavaScriptAgents,
    name_option,
    js_wrapped_framework,
)
from .rag import (
    JavaScriptRag,
    is_store_handle_accessor,
    store_receiver,
)
from .syntax import (
    assign_target,
    call_params,
    callee_binding,
    js_callee_text,
    enclosing_function,
    identity,
    import_source,
    local_module_paths,
    object_property,
    options_object,
    root_identifier,
)
from .tools import (
    JavaScriptTools,
)
from ..patterns import (
    match_constructor_text,
)
from ..results import (
    Reduction,
)
from ..shared.rag import (
    RETRIEVER_METHODS,
)


@dataclass
class _JsCall:
    """One call or `new` expression, as the creation matchers see it."""
    node: object
    callee: object
    is_new: bool
    call_text: str                # `new Agent(` / `createReactAgent(`
    binding: tuple                # (framework, export name) of the callee's import
    canonical_text: str | None = None  # same call written with the export name


def analyze_javascript(source, filename, patterns, javascript_sources=None,
                           external_exports=None):
    """-> Reduction (the regex markers are filled by the detector)."""
    analysis = JavaScriptFileAnalysis(source, filename, patterns, javascript_sources, external_exports)
    return analysis.run()


class JavaScriptFileAnalysis(JavaScriptAgents, JavaScriptRag, JavaScriptTools):
    """State and steps of the analysis of one JS/TS file.

    This class holds the state (__init__), the walk (collect), the wrapper
    resolution shared by agents and stores (resolve) and the order of the
    steps (run). The steps themselves come from the mixins: JavaScriptAgents
    (agents.py), JavaScriptRag (rag.py),
    JavaScriptTools (tools.py)."""

    def __init__(self, source, filename, patterns, javascript_sources, external_exports):
        self.source = source
        self.filename = filename
        # the pattern categories, by name (patterns.py: Patterns)
        self.agent_creation = patterns.agent_creation
        self.rag_creation = patterns.rag_creation
        self.rag_writes = patterns.rag_writes
        self.rag_reads = patterns.rag_reads
        self.agent_calls = patterns.agent_calls
        self.framework_languages = patterns.framework_languages
        self.javascript_sources = javascript_sources
        self.external_exports = external_exports

        self.root, self.parse_error = js_ast.parse(source, filename)
        self.aliases = js_ast.build_import_aliases(self.root)
        self.shadows = js_ast.build_shadows(self.root, self.aliases)

        self.framework_uses = {}        # framework -> module -> number of uses
        self.calls = []                 # (node, callee, callee_text, is_new) for every call / `new`
        self.graph_vars = set()         # variables holding a LangGraph StateGraph
        self.pending_agents = {}        # node key -> agent creation entry
        self.pending_stores = {}        # node key -> store creation entry
        # wrapped agent variable -> executor call nodes built around it
        # (`new AgentExecutor({ agent, tools })`), whose tools belong to it
        self.executor_wrappers = {}
        self.tool_source_by_var = {}    # tool variable -> (framework, package, module)
        self.external_names = set()     # names resolved through a cross-file import
        self.assigns_by_func_and_name = {}
        self.retriever_vars = {}
        self._sanitizer_cache = None    # see rag.py: _sanitizer_context

    def run(self):
        self.collect()               # here: every call / `new`, framework uses
        self.classify_creations()    # here, calling _match_agent_creation (agents.py)
                                     # and _match_store_creation (rag.py)
        # creations -> named agents and stores, minus wrappers (here: resolve)
        self.kept_agents, self.agent_framework_by_var, _, _ = self.resolve(self.pending_agents, agent_option=True)
        (kept_stores, self.store_framework_by_var,
         self.store_ref_by_var, self.store_history) = self.resolve(self.pending_stores)
        named_agents = [{
            "name": name_option(e["node"]) or var_name, "framework": e["framework"],
            "line": e["line"], "tools_bound": self.agent_tools(var_name, e["node"]),
            "matched_call": e["matched_call"], "variable": var_name,
            "package": e["package"], "module": e["module"], "params": e["params"],
        } for var_name, e in self.kept_agents]
        named_stores = [{
            "variable": var_name, "framework": e["framework"], "line": e["line"],
            "col": e["col"], "matched_call": e["matched_call"], "backend": e["backend"],
            "package": e["package"], "module": e["module"], "params": e["params"],
        } for var_name, e in kept_stores]
        tool_definitions = self.tool_definitions()  # tools.py
        self.resolve_cross_file_imports()                                 # here
        self.resolve_aliases()                                            # here: `const b = a`, handles, retrievers
        store_agent_links = self.store_agent_links()                      # rag.py
        write_sites, read_sites = self.rag_sites()                        # rag.py
        tool_interactions = self.tool_interactions()                      # tools.py
        call_sites = self.call_sites()                                    # agents.py

        return Reduction(
            parse_error=self.parse_error,
            named_agents=named_agents, named_stores=named_stores,
            imports=self.imports_summary(), store_agent_links=store_agent_links,
            write_sites=write_sites, read_sites=read_sites, call_sites=call_sites,
            framework_uses=self.framework_uses,
            store_vars={var: (fw, self.store_ref_by_var.get(var))
                        for var, fw in self.store_framework_by_var.items()},
            agent_vars=self.agent_framework_by_var,
            confirmed_tool_definitions=tool_definitions, tool_interactions=tool_interactions,
            llm_tool_calls=self.bind_tools_calls(),                       # tools.py
        )

    # ------------------------------------------------------------------ #
    # 1. collect
    # ------------------------------------------------------------------ #

    def _record_use(self, ident):
        """Count a call/`new`/JSX element whose root name is an import of a
        tracked package -- see FileResult.framework_uses."""
        ident = root_identifier(ident)
        if ident is None:
            return
        binding = js_ast.visible_binding(ident, self.aliases, self.shadows)
        framework = js_ast.package_framework(binding.module) if binding else None
        if framework:
            by_module = self.framework_uses.setdefault(framework, {})
            by_module[binding.module] = by_module.get(binding.module, 0) + 1

    def collect(self):
        for node in js_ast.walk(self.root):
            if node.type == "call_expression":
                callee, is_new = node.child_by_field_name("function"), False
                if callee is None or callee.type == "import" or js_ast.text(callee) == "require":
                    continue
            elif node.type == "new_expression":
                callee, is_new = node.child_by_field_name("constructor"), True
            elif node.type in ("jsx_opening_element", "jsx_self_closing_element"):
                self._record_use(js_ast.unwrap(node.child_by_field_name("name")))  # <CopilotKit ...>
                continue
            elif node.type == "class_heritage":
                # `class X extends Base` -- JS puts the expression right here,
                # TS wraps it in an extends_clause (implements_clause is types).
                for child in node.named_children:
                    bases = (child.children_by_field_name("value") if child.type == "extends_clause"
                             else [] if child.type == "implements_clause" else [child])
                    for base in bases:
                        if base.type != "call_expression":  # a mixin call is already counted as a call
                            self._record_use(base)
                continue
            elif node.type == "decorator":
                expr = node.named_children[0] if node.named_children else None
                if expr is not None and expr.type != "call_expression":
                    self._record_use(expr)
                continue
            else:
                continue
            self._record_use(js_ast.unwrap(callee))
            callee_text = js_callee_text(callee)
            if callee_text.endswith("StateGraph"):
                self.graph_vars.add(assign_target(node))
            elif callee_text.endswith(".addNode"):
                self.graph_vars.add(identity(callee))
            self.calls.append((node, callee, callee_text, is_new))
        self.graph_vars.discard(None)

    # ------------------------------------------------------------------ #
    # 2. creations
    # ------------------------------------------------------------------ #

    def _allowed(self, framework, category):
        langs = self.framework_languages.get(category, {}).get(framework)
        return framework is not None and (langs is None or "javascript" in langs)

    def _match(self, category, cat_name, framework, call_text, canonical_text):
        confirmed = {framework} if self._allowed(framework, cat_name) else set()
        label = match_constructor_text(call_text, category, confirmed)
        if label is None and canonical_text:
            label = match_constructor_text(canonical_text, category, confirmed)
        return label

    def classify_creations(self):
        """Each call is an agent creation, a store creation or neither; an
        agent is checked first and a call is never both."""
        for node, callee, callee_text, is_new in self.calls:
            prefix = "new " if is_new else ""
            call = _JsCall(
                node=node, callee=callee, is_new=is_new, call_text=f"{prefix}{callee_text}(",
                binding=callee_binding(callee, self.aliases, self.shadows),
            )
            export = call.binding[1]
            call.canonical_text = f"{prefix}{export}(" if export and export != callee_text else None
            if self._match_agent_creation(call):
                continue
            self._match_store_creation(call)

    def _creation_evidence(self, call):
        return {
            "node": call.node, "callee": call.callee, "line": js_ast.line(call.node),
            "col": call.node.start_point[1] + 1, "matched_call": call.call_text,
            "params": call_params(call.node),
            **dict(zip(("package", "module"), import_source(call.callee, self.aliases, self.shadows))),
        }

    # ------------------------------------------------------------------ #
    # 3. resolve
    # ------------------------------------------------------------------ #

    def resolve(self, pending, agent_option=False):
        """Assignment targets + wrap filtering, as in py_reduce. Returns the
        kept creations, and variable -> framework, variable -> creation
        (line, col) and the per-variable creation history, for every
        variable holding one of these objects, wrapped ones included
        (`app = graph.compile()` is still the agent). With agent_option, a
        creation whose `agent:` option is an agent already created in this
        file wraps that agent (JS counterpart of _wrapped_agent_argument)."""
        targets = {k: assign_target(e["node"]) for k, e in pending.items()}
        prelim = {targets[k]: e["framework"] for k, e in pending.items() if targets[k]}
        wrapped = {}
        for k, e in pending.items():
            hit = js_wrapped_framework(e["callee"], targets[k], prelim, pending)
            if hit is None and agent_option:
                option = js_ast.unwrap(object_property(options_object(e["node"]), "agent"))
                inner_var = (js_ast.text(option) if option is not None and option.type in
                             ("identifier", "shorthand_property_identifier") else None)
                if inner_var and inner_var != targets[k] and inner_var in prelim:
                    self.executor_wrappers.setdefault(inner_var, []).append(e["node"])
                    if targets[k]:
                        prelim.setdefault(targets[k], prelim[inner_var])
                    wrapped[k] = (prelim[inner_var], None)
                    continue
            if hit is None:
                continue
            wrapped[k] = hit  # same object as its receiver -- don't count a second one
            _, inner = hit
            if inner is not None and targets[inner] is None:
                targets[inner] = targets[k]  # `const app = new StateGraph(S)...compile()`
        kept = [(targets[k], e) for k, e in pending.items() if k not in wrapped]
        framework_by_var = {var: e["framework"] for var, e in kept if var}
        line_by_var = {var: (e["line"], e["col"]) for var, e in kept if var}
        history = {}
        for var, e in kept:
            if var:
                history.setdefault(var, []).append(((e["line"], e["col"]), e["framework"]))
        for k, (framework, inner) in wrapped.items():
            var = targets[k]
            if not var:
                continue
            framework_by_var.setdefault(var, framework)
            receiver = targets[inner] if inner is not None else identity(pending[k]["callee"])
            if receiver in line_by_var:
                line_by_var.setdefault(var, line_by_var[receiver])
        return sorted(kept, key=lambda item: (item[1]["line"], item[1]["col"])), framework_by_var, line_by_var, history

    # ------------------------------------------------------------------ #
    # 5-6. cross-file imports and aliases
    # ------------------------------------------------------------------ #

    def resolve_cross_file_imports(self):
        """A store/agent created in another module and imported here by name
        through a relative import. Same evidence rule as Python -- a real
        import in THIS file of a variable the first pass saw that module
        create -- and a local creation always wins. A re-declaration only
        hides the import inside its own scope (`function f(kb) {..}`), which
        is checked per use with imported_here()."""
        if not self.external_exports:
            return
        redeclared_at_top = self.shadows.get(js_ast.key(self.root), ())
        for local, binding in self.aliases.items():
            if (binding.export in (None, "default") or local in redeclared_at_top
                    or not (binding.module or "").startswith(".")):
                continue
            for path in local_module_paths(self.filename, binding.module):
                agent_fw = (self.external_exports.get("agents") or {}).get(path, {}).get(binding.export)
                store_fw = (self.external_exports.get("stores") or {}).get(path, {}).get(binding.export)
                if agent_fw and local not in self.agent_framework_by_var:
                    self.agent_framework_by_var[local] = agent_fw
                    self.external_names.add(local)
                if store_fw and local not in self.store_framework_by_var:
                    self.store_framework_by_var[local] = store_fw
                    self.external_names.add(local)
                    store_id = (self.external_exports.get("store_ids") or {}).get(path, {}).get(binding.export)
                    if store_id:
                        self.store_ref_by_var[local] = store_id
                if agent_fw or store_fw:
                    break

    def imported_here(self, expr):
        """False when `expr` starts from a name that IS an imported
        store/agent at file level but is re-declared in the scope of this
        use (a parameter or local of the same name)."""
        ident = js_ast.unwrap(expr)
        if ident is not None and ident.type != "shorthand_property_identifier":
            ident = root_identifier(ident)
        return (ident is None or js_ast.text(ident) not in self.external_names
                or js_ast.visible_binding(ident, self.aliases, self.shadows) is not None)

    def _bindings(self):
        """(target, value) for every `const x = ...`, `x = ...` and class
        field, also recorded per enclosing function for the taint check."""
        bindings = []
        for node in js_ast.walk(self.root):
            if node.type == "variable_declarator":
                name, value = node.child_by_field_name("name"), node.child_by_field_name("value")
                target = js_ast.text(name) if name is not None and name.type == "identifier" else None
            elif node.type == "assignment_expression":
                target, value = identity(node.child_by_field_name("left")), node.child_by_field_name("right")
            elif node.type in ("public_field_definition", "field_definition"):
                name = node.child_by_field_name("name") or node.child_by_field_name("property")
                target, value = (f"this.{js_ast.text(name)}" if name is not None else None), node.child_by_field_name("value")
            else:
                continue
            value = js_ast.unwrap(value)
            if target is None or value is None:
                continue
            self.assigns_by_func_and_name[(enclosing_function(node), target)] = value
            bindings.append((target, value))
        return bindings

    def resolve_aliases(self):
        """Aliases (`const worker = kb`) and store handles (`const col = await
        client.getOrCreateCollection(..)`), to a fixed point as in Python.
        Retriever variables (`const r = kb.asRetriever()`) are found first so
        `r.invoke(q)` later reads from `kb`."""
        bindings = self._bindings()
        for target, value in bindings:
            if (value.type == "call_expression"
                    and (fn := value.child_by_field_name("function")) is not None
                    and js_ast.unwrap(fn).type == "member_expression"
                    and js_ast.text(js_ast.unwrap(fn).child_by_field_name("property")) in RETRIEVER_METHODS):
                self.retriever_vars[target] = True
        changed = True
        while changed:
            changed = False
            for target, value in bindings:
                if value.type in ("identifier", "member_expression"):
                    source_var, tables = identity(value), (
                        self.store_framework_by_var, self.store_ref_by_var, self.agent_framework_by_var,
                        self.tool_source_by_var, self.retriever_vars)
                    # only a whole `x` / `this.x`, not a property read off one
                    if source_var is None or js_ast.text(value) != source_var:
                        continue
                elif value.type == "call_expression" and is_store_handle_accessor(value.child_by_field_name("function")):
                    source_var = store_receiver(value.child_by_field_name("function"))
                    tables = (self.store_framework_by_var, self.store_ref_by_var)
                else:
                    continue
                if source_var is None or source_var == target or not self.imported_here(value):
                    continue
                for table in tables:
                    if source_var in table and target not in table:
                        table[target] = table[source_var]
                        changed = True

    def method_calls(self):
        """(node, callee, method) for every `x.method(...)` call that is not
        itself an agent/store creation. The rag, tool and agent-call passes
        all work on these: role by method name, framework by the variable the
        call is made on -- which is what keeps one `kb.add(...)` from
        counting for every framework that lists `.add(`."""
        creation_keys = set(self.pending_agents) | set(self.pending_stores)
        for node, callee, callee_text, is_new in self.calls:
            callee = js_ast.unwrap(callee)
            if is_new or callee is None or callee.type != "member_expression" or js_ast.key(node) in creation_keys:
                continue
            yield node, callee, js_ast.text(callee.child_by_field_name("property"))

    def imports_summary(self):
        """Same rule as Python: list a file's imports only if it imports at
        least one tracked framework."""
        all_imports = [{
            "local_name": local,
            "canonical": f"{b.module}.{b.export}" if b.export else b.module,
            "framework": js_ast.package_framework(b.module),
        } for local, b in sorted(self.aliases.items())]
        return all_imports if any(i["framework"] for i in all_imports) else []
