"""PythonFileAnalysis: the walk over one Python file and the ORDER of the steps.
The steps themselves are the mixins in agents.py, rag.py, tools.py and llm_clients.py."""

import ast
import warnings

from ..frameworks import (
    resolve_module_framework,
)
from ..markers import (
    detect_agent_markers,
    detect_tool_use_markers,
)
from .agents import (
    PythonAgents,
)
from .llm_clients import (
    PythonLlmClients,
    build_llm_client_factory_functions,
    build_llm_client_wrapper_classes,
    build_llm_env_var_classes,
)
from .rag import (
    PythonRag,
    resolve_store_handles,
)
from .syntax import (
    _build_import_aliases,
    build_subclass_extensions,
    canonical_call_text,
    extract_simple_target_name,
    frameworks_for_call_identifier,
    resolve_identity,
    resolve_variable_aliases,
    unwrap_subscript_callee,
    usage_framework,
    walk_with_function_context,
)
from .tools import (
    PythonTools,
)
from ..results import (
    Reduction,
)
from ..terms import AGENTS


_CLAUDE_SDK_PACKAGES = set(AGENTS["python"]["claude_sdk_packages"])  # patterns/terms/agents.toml


def analyze_python(source, patterns, external_exports=None):
    """-> Reduction. A file that does not parse gives an empty Reduction
    with parse_error set."""
    try:
        # the scanned code's own warnings (`"\d"`, an invalid escape, is a
        # SyntaxWarning) say nothing about the scan and would flood the log
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            tree = ast.parse(source)
    except (SyntaxError, ValueError) as e:
        return Reduction(parse_error=f"{type(e).__name__}: {e}")
    except RecursionError as e:
        return Reduction(parse_error=f"RecursionError: {e}")
    return PythonFileAnalysis(tree, source, patterns, external_exports).run()


class PythonFileAnalysis(PythonAgents, PythonRag, PythonTools, PythonLlmClients):
    """State and steps of the analysis of one parsed Python file.

    This class holds the state (__init__), the single walk (collect) and the
    order of the steps (run). The steps themselves come from the mixins:
    PythonAgents (agents.py), PythonRag (rag.py),
    PythonTools (tools.py), PythonLlmClients (llm_clients.py)."""

    def __init__(self, tree, source, patterns, external_exports):
        self.tree = tree
        self.source_lines = source.splitlines()
        # the pattern categories, by name (patterns.py: Patterns)
        self.agent_creation = patterns.agent_creation
        self.rag_creation = patterns.rag_creation
        self.rag_writes = patterns.rag_writes
        self.rag_reads = patterns.rag_reads
        self.agent_calls = patterns.agent_calls
        self.tool_definition = patterns.tool_definition
        self.external_exports = external_exports

        # -- filled by collect() --
        self.pending_agent_calls = {}       # id(call) -> agent creation entry
        self.pending_store_calls = {}       # id(call) -> store creation entry
        self.pending_llm_clients = {}       # id(call) -> LLM SDK client creation
        self.pending_tool_def_calls = {}    # id(call) -> tool definition by call (`FunctionTool(...)`)
        self.confirmed_tool_definitions = []
        # decorated tool function / BaseTool subclass name -> (framework, package, module)
        self.tool_class_or_function = {}
        self.assign_target_for_call = {}    # id(call) -> variable it is assigned to
        self.assigns_by_func_and_name = {}  # (func_ctx, var_name) -> most recent Assign.value node
        self.framework_uses = {}            # framework -> module -> number of uses

        # -- filled by the resolve_* steps --
        self.named_agents = []
        self.agent_var_by_call_id = {}
        self.agent_framework_by_var = {}    # variable -> framework, for call/write/read attribution
        self.named_stores = []
        # variable -> single resolved framework, so a shared verb like `.add(`
        # is attributed to the store it is actually called on
        self.store_framework_by_var = {}
        # variable -> WHICH store: the creation's (line, column) in this file,
        # or a "file:line:col" id for a store imported from another file
        self.store_ref_by_var = {}
        self.store_history = {}             # variable -> [((line, col), framework)], for reassignment
        self.llm_client_framework_by_var = {}
        self.llm_client_source_by_var = {}

    def run(self):
        self.prepare()                          # here: import aliases, local subclasses, LLM client helpers
        self.collect()                          # here: ONE walk; each call goes to the _match_* of
                                                #       agents.py, rag.py, tools.py and llm_clients.py
        self.resolve_agents()                   # agents.py
        self.resolve_stores()                   # rag.py
        self.add_tool_definitions_from_calls()  # tools.py
        self.resolve_cross_file_imports()       # here: stores/agents imported from another file
        self.resolve_llm_clients()              # llm_clients.py
        self.resolve_aliases()                  # here: `b = a`, store handles

        # The order of the keyword arguments below is the order the steps run.
        return Reduction(
            named_agents=self.named_agents, named_stores=self.named_stores,
            store_agent_links=self.store_agent_links(),                 # rag.py
            write_sites=self.write_sites(),                             # rag.py
            llm_tool_calls=self.llm_tool_calls(),                       # llm_clients.py
            tool_use_markers=detect_tool_use_markers(self.source_lines),
            agent_markers=detect_agent_markers(self.source_lines),
            tool_interactions=self.tool_interactions(),                 # tools.py
            read_sites=self.read_sites(self.retriever_variables()),     # rag.py
            call_sites=self.call_sites(),                               # agents.py
            imports=self.imports_summary(),
            confirmed_tool_definitions=self.confirmed_tool_definitions,
            framework_uses=self.framework_uses,
            store_vars={var: (fw, self.store_ref_by_var.get(var))
                        for var, fw in self.store_framework_by_var.items()},
            agent_vars=dict(self.agent_framework_by_var),
        )

    # ------------------------------------------------------------------ #
    # 1. prepare
    # ------------------------------------------------------------------ #

    def prepare(self):
        tree = self.tree
        self.import_aliases = _build_import_aliases(tree)
        self._drop_shadowed_sdk_aliases()
        self.extra_agent_classes, self.extra_store_classes = build_subclass_extensions(
            tree, self.agent_creation, self.rag_creation, self.import_aliases
        )
        self.llm_client_factory_functions = build_llm_client_factory_functions(tree, self.import_aliases)
        self.llm_client_wrapper_classes = build_llm_client_wrapper_classes(tree, self.import_aliases)
        self.llm_env_var_classes = build_llm_env_var_classes(tree)

    def _drop_shadowed_sdk_aliases(self):
        """The Claude Agent SDK's `query()` name is especially common: forget
        the import when the name is redefined or reassigned anywhere in the
        file (same conservative file-wide policy as the JS SDK pass)."""
        sdk_aliases = {name for name, canonical in self.import_aliases.items()
                       if canonical.split(".")[0] in _CLAUDE_SDK_PACKAGES}
        for node in ast.walk(self.tree):
            shadow = None
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                shadow = node.name
            elif isinstance(node, ast.arg):
                shadow = node.arg
            elif isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
                shadow = node.id
            elif isinstance(node, ast.Attribute) and isinstance(node.ctx, (ast.Store, ast.Del)):
                if isinstance(node.value, ast.Name):
                    shadow = node.value.id
            if shadow in sdk_aliases:
                self.import_aliases.pop(shadow, None)

    # ------------------------------------------------------------------ #
    # 2. collect: the single walk
    # ------------------------------------------------------------------ #

    def collect(self):
        """Calls and decorators -> pending creations, plus every simple
        assignment so later steps can look up a variable's most recent value. Order matters: a decorator is resolved
        against the assignments seen before it."""
        for node, func_ctx in walk_with_function_context(self.tree):
            if isinstance(node, ast.Call):
                self._visit_call(node, func_ctx)
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                self._visit_definition(node)
            elif isinstance(node, ast.Assign):
                self._record_assignment(extract_simple_target_name(node.targets), node.value, func_ctx)
            elif isinstance(node, ast.AnnAssign) and node.value is not None:
                # `x: T = expr` -- a single `.target` instead of `.targets`
                self._record_assignment(resolve_identity(node.target), node.value, func_ctx)

    def _record_use(self, func_node):
        framework, module = usage_framework(func_node, self.import_aliases)
        if framework:
            by_module = self.framework_uses.setdefault(framework, {})
            by_module[module] = by_module.get(module, 0) + 1

    def _record_assignment(self, var_name, value, func_ctx):
        if var_name is None:
            return
        if isinstance(value, ast.Call):
            self.assign_target_for_call[id(value)] = var_name
        self.assigns_by_func_and_name[(func_ctx, var_name)] = value

    def _visit_call(self, node, func_ctx):
        callee = unwrap_subscript_callee(node.func)
        try:
            func_repr = ast.unparse(callee)
        except Exception:
            return
        call_text = f"{func_repr}("
        self._record_use(callee)

        # Framework confirmation is scoped to THIS call's identifier, not to
        # "the framework is imported somewhere in this file": a local
        # `class Workflow` in a file that also imports Agno is not Agno.
        call_frameworks = frameworks_for_call_identifier(callee, self.import_aliases)
        # Fully-qualified form via the file's own imports, so a renamed
        # import still matches a pattern written in qualified form.
        canonical_text = canonical_call_text(callee, self.import_aliases)

        # Agents are checked first and a call is either an agent or a store:
        # import resolution alone cannot tell VectorStoreIndex (a LlamaIndex
        # STORE) from ReActAgent (a LlamaIndex AGENT).
        if self._match_agent_creation(node, func_ctx, callee, call_text, canonical_text, call_frameworks):
            return
        self._match_store_creation(node, callee, call_text, canonical_text, call_frameworks)
        self._match_tool_definition_call(node, callee, call_text, canonical_text, call_frameworks)
        self._match_llm_client(node, callee, call_frameworks)

    def _visit_definition(self, node):
        is_function = isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        for dec in node.decorator_list:
            try:
                ast.unparse(dec)
            except Exception:
                continue  # an expression ast cannot print back is skipped, as for calls
            if not isinstance(dec, ast.Call):  # a decorator call is already counted as a Call
                self._record_use(dec)
            if self.tool_definition is not None and is_function:
                self._match_tool_decorator(node, dec)
        if isinstance(node, ast.ClassDef):
            for base in node.bases:
                self._record_use(base)
            if self.tool_definition is not None:
                self._match_tool_subclass(node)

    # ------------------------------------------------------------------ #
    # 3-4. creations -> named agents and stores
    # ------------------------------------------------------------------ #

    def _prelim_framework_by_var(self, pending):
        """Variable -> framework BEFORE wrap filtering, so a wrapping call can
        look up what its receiver already resolved to."""
        return {self.assign_target_for_call[cid]: e["framework"]
                for cid, e in pending.items() if self.assign_target_for_call.get(cid)}

    # ------------------------------------------------------------------ #
    # 5-6. cross-file imports, LLM clients, aliases
    # ------------------------------------------------------------------ #

    def resolve_cross_file_imports(self):
        """A store or agent created in another file of the repo and imported
        here (`from store import kb`) resolves, so `kb.add(...)` counts.

        The name must come from a real import in THIS file of a variable that
        module was seen exporting as a confirmed store/agent (scan_api's first
        pass). A name defined locally always wins, and a name rebound after
        the import (`kb = SomethingElse()`) is no longer trusted."""
        if not self.external_exports:
            return
        locally_reassigned = set()
        for node in ast.walk(self.tree):
            if isinstance(node, ast.Assign):
                for t in node.targets:
                    ident = resolve_identity(t)
                    if ident:
                        locally_reassigned.add(ident)
            elif isinstance(node, ast.AnnAssign):
                ident = resolve_identity(node.target)
                if ident:
                    locally_reassigned.add(ident)

        for kind, table in (("stores", self.store_framework_by_var), ("agents", self.agent_framework_by_var)):
            exports_for_kind = self.external_exports.get(kind) or {}
            if not exports_for_kind:
                continue
            for local_name, canonical in self.import_aliases.items():
                if local_name in table:
                    continue  # this file defines it itself -- local always wins
                if local_name in locally_reassigned:
                    continue  # rebound locally after import -- no longer provably the same object
                if "." not in canonical:
                    continue
                module_path, _, imported_name = canonical.rpartition(".")
                framework = exports_for_kind.get(module_path, {}).get(imported_name)
                if framework:
                    table.setdefault(local_name, framework)
                    store_id = (self.external_exports.get("store_ids") or {}).get(module_path, {}).get(imported_name)
                    if kind == "stores" and store_id:
                        self.store_ref_by_var.setdefault(local_name, store_id)

    def resolve_aliases(self):
        """`worker = kb` makes `worker` a store too (multi-hop, any order),
        then store handles (`collection = client.get_collection(...)`), then
        aliases once more so `c = collection` also resolves. File-wide, not
        per function, like the tables themselves."""
        resolve_variable_aliases(self.tree, self.store_framework_by_var, self.store_ref_by_var,
                                  self.agent_framework_by_var, self.llm_client_framework_by_var)
        resolve_store_handles(self.tree, self.store_framework_by_var, self.store_ref_by_var)
        resolve_variable_aliases(self.tree, self.store_framework_by_var, self.store_ref_by_var)

    def imports_summary(self):
        """Every import of the file, but only when at least one of them is a
        tracked framework (otherwise the list is just noise)."""
        all_imports = []
        has_tracked_framework = False
        for local_name, canonical in sorted(self.import_aliases.items()):
            framework = resolve_module_framework(canonical)
            if framework:
                has_tracked_framework = True
            all_imports.append({"local_name": local_name, "canonical": canonical, "framework": framework})
        return all_imports if has_tracked_framework else []
