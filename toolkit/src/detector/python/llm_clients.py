"""Hand-rolled agents in Python: LLM SDK clients (OpenAI, Anthropic, ...) and the tools
handed to a model (`llm.bind_tools`, `client.chat.completions.create(tools=...)`)."""

import ast

from .syntax import (
    callee_simple_name,
    canonical_call_text,
    frameworks_for_call_identifier,
    call_params,
    import_source,
    var_import_source,
    resolve_expr_text,
    resolve_identity,
    walk_with_function_context,
)
from .tools import (
    extract_bind_tools_names,
    find_starred_tools_value,
)
from ..terms import LLM_CLIENTS


LLM_CLIENT_CONSTRUCTORS = LLM_CLIENTS["constructors"]  # patterns/terms/llm_clients.toml
LLM_TOOL_CALL_METHODS = set(LLM_CLIENTS["tool_call_methods"])  # patterns/terms/llm_clients.toml
LLM_ENV_VAR_PROVIDERS = LLM_CLIENTS["env_var_providers"]  # patterns/terms/llm_clients.toml


def _env_var_provider(node):
    """Recognize the key of an actual environment lookup, not nearby strings."""
    key = None
    if isinstance(node, ast.Call):
        path = resolve_expr_text(node.func)
        if path in {"os.getenv", "os.environ.get", "environ.get"} and node.args:
            key = node.args[0]
    elif isinstance(node, ast.Subscript):
        if resolve_expr_text(node.value) in {"os.environ", "environ"}:
            key = node.slice
    if isinstance(key, ast.Constant) and isinstance(key.value, str):
        return LLM_ENV_VAR_PROVIDERS.get(key.value)
    return None


def _call_references_llm_env_var(call_node):
    for arg in list(call_node.args) + [kw.value for kw in call_node.keywords]:
        for node in ast.walk(arg):
            provider = _env_var_provider(node)
            if provider:
                return provider
    return None


def _llm_constructor_name(func, import_aliases):
    canonical = canonical_call_text(func, import_aliases)
    return canonical[:-1].rsplit(".", 1)[-1] if canonical else callee_simple_name(func)


def build_llm_client_factory_functions(tree, import_aliases):
    """
    Detects `def f(...): ... return OpenAI(...)` (or AsyncOpenAI/Anthropic/
    AsyncAnthropic) defined in THIS file -- single-hop, same idea as
    build_subclass_extensions -- so `self.client = self._init_client(...)`
    still resolves to the real SDK framework even though the constructor
    call itself lives in a different function's body than the assignment.
    Confirmed necessary by testing against NousResearch/hermes-agent, whose
    client is built through exactly this indirection; without it, the
    client variable never registers, so a later confirmed `tools=` call on
    it goes completely undetected.
    """
    factories = {}
    for fn in ast.walk(tree):
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        for stmt in ast.walk(fn):
            if not (isinstance(stmt, ast.Return) and isinstance(stmt.value, ast.Call)):
                continue
            call = stmt.value
            name = _llm_constructor_name(call.func, import_aliases)
            if name not in LLM_CLIENT_CONSTRUCTORS:
                continue
            call_frameworks = frameworks_for_call_identifier(call.func, import_aliases)
            if LLM_CLIENT_CONSTRUCTORS[name] in call_frameworks:
                factories[fn.name] = LLM_CLIENT_CONSTRUCTORS[name]
                break
    return factories


def build_llm_client_wrapper_classes(tree, import_aliases):
    """Map local wrapper classes whose ``__init__`` creates an SDK client.

    This is deliberately limited to one hop and to the constructor body: a
    local class is only treated as an LLM client when its own initialization
    contains a confirmed SDK constructor.  That lets callers use a wrapper
    object through an SDK-shaped interface without promoting arbitrary
    ``*Client``/``*Agent`` classes to LLM clients.
    """
    wrappers = {}
    for cls in ast.walk(tree):
        if not isinstance(cls, ast.ClassDef):
            continue
        init = next(
            (node for node in cls.body
             if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
             and node.name == "__init__"),
            None,
        )
        if init is None:
            continue
        for node in ast.walk(init):
            if not isinstance(node, ast.Call):
                continue
            name = _llm_constructor_name(node.func, import_aliases)
            framework = LLM_CLIENT_CONSTRUCTORS.get(name)
            if framework is None:
                continue
            if framework in frameworks_for_call_identifier(node.func, import_aliases):
                wrappers[cls.name] = framework
                break
    return wrappers


def build_llm_env_var_classes(tree):
    """Map local classes with provider-key lookups to candidate providers."""
    providers = {}
    for cls in ast.walk(tree):
        if not isinstance(cls, ast.ClassDef):
            continue
        for node in ast.walk(cls):
            provider = _env_var_provider(node)
            if provider:
                providers[cls.name] = provider
                break
    return providers


def _extract_literal_tool_names(tools_node):
    """
    Best-effort: if `tools=` is a literal list/tuple, pull out every dict's
    'name' key value found anywhere within it -- handles both OpenAI's
    nested {"function": {"name": ...}} and Anthropic's flat {"name": ...}
    schemas with the same simple walk, since it just looks for a "name"
    key at any depth rather than assuming one specific shape.

    Returns None (not an empty list) when tools_node isn't a literal list
    at all -- e.g. `tools=get_tool_definitions()` (a real, confirmed
    Hermes-agent pattern). None means "tool-calling is confirmed, but the
    specific names can't be extracted without evaluating a function call,
    which this project deliberately doesn't do" -- distinguishing "found
    nothing" from "found something but couldn't see inside it" instead of
    conflating the two into a bare empty list.
    """
    if not isinstance(tools_node, (ast.List, ast.Tuple)):
        return None
    names = []
    for elt in tools_node.elts:
        for node in ast.walk(elt):
            if isinstance(node, ast.Dict):
                for k, v in zip(node.keys, node.values):
                    if (isinstance(k, ast.Constant) and k.value == "name"
                            and isinstance(v, ast.Constant) and isinstance(v.value, str)):
                        names.append(v.value)
    return names


class PythonLlmClients:
    """LLM SDK clients and the tools handed to a model (`llm.bind_tools`, `create(tools=...)`) -- the evidence for hand-rolled agents (Python).

    Mixed into PythonFileAnalysis; reads and writes its state (see
    PythonFileAnalysis.__init__)."""

    def _match_llm_client(self, node, callee, call_frameworks):
        """An LLM SDK client (OpenAI, Anthropic, ...): a later
        `.chat.completions.create(tools=...)` on it is real tool-calling
        evidence for a hand-rolled agent."""
        name = _llm_constructor_name(callee, self.import_aliases)
        if name in LLM_CLIENT_CONSTRUCTORS and LLM_CLIENT_CONSTRUCTORS[name] in call_frameworks:
            self.pending_llm_clients[id(node)] = {
                "framework": LLM_CLIENT_CONSTRUCTORS[name],
                "line": node.lineno,
                "source": import_source(callee, self.import_aliases),
            }
        elif name in self.llm_client_factory_functions:
            self.pending_llm_clients[id(node)] = {
                "framework": self.llm_client_factory_functions[name],
                "line": node.lineno,
            }
        elif name in self.llm_client_wrapper_classes:
            self.pending_llm_clients[id(node)] = {
                "framework": self.llm_client_wrapper_classes[name],
                "line": node.lineno,
            }
        else:
            # Fallback evidence; request paths are checked in llm_tool_calls.
            env_provider = _call_references_llm_env_var(node)
            if env_provider is None and isinstance(callee, ast.Name):
                env_provider = self.llm_env_var_classes.get(callee.id)
            if env_provider is not None:
                self.pending_llm_clients[id(node)] = {
                    "framework": f"Custom ({env_provider})",
                    "line": node.lineno,
                }

    def resolve_llm_clients(self):
        for call_id, entry in self.pending_llm_clients.items():
            var_name = self.assign_target_for_call.get(call_id)
            if var_name:
                self.llm_client_framework_by_var[var_name] = entry["framework"]
                self.llm_client_source_by_var[var_name] = entry.get("source", (None, None))

    def llm_tool_calls(self):
        """Tools handed to a model: `llm.bind_tools([...])` (LangChain), or a
        request on a CONFIRMED LLM SDK client that carries `tools=`. This is
        how a hand-rolled agent with no tracked framework still shows real
        tool use (e.g. NousResearch/hermes-agent)."""
        calls = []
        for node, func_ctx in walk_with_function_context(self.tree):
            if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
                continue
            if node.func.attr in ("bind_tools", "bindTools"):
                calls.append(self._bind_tools_call(node))
                continue
            entry = self._llm_request_with_tools(node, func_ctx)
            if entry is not None:
                calls.append(entry)
        return calls

    def _bind_tools_call(self, node):
        try:
            matched_call = f"{ast.unparse(node.func)}("
        except Exception:
            matched_call = f".{node.func.attr}("
        receiver = resolve_identity(node.func)
        package, module = var_import_source(receiver, self.assigns_by_func_and_name, self.import_aliases)
        return {
            "line": node.lineno, "variable": receiver, "framework": "LangChain",
            "matched_call": matched_call, "tool_names": extract_bind_tools_names(node),
            "package": package, "module": module, "params": call_params(node),
        }

    def _llm_request_with_tools(self, node, func_ctx):
        base_var = resolve_identity(node.func)
        framework = self.llm_client_framework_by_var.get(base_var)
        if framework is None:
            return None
        request_path = resolve_expr_text(node.func)[len(base_var) + 1:]
        if framework == "Mistral SDK":
            if request_path not in {"chat.complete", "chat.complete_async", "chat.stream", "chat.stream_async"}:
                return None
        elif framework.startswith("Custom ("):
            # An API key alone is not proof of an LLM client: require a
            # recognizable request namespace as well.
            if request_path not in {"chat.completions.create", "messages.create", "messages.stream",
                                    "responses.create", "chat.complete", "chat.complete_async"}:
                return None
        elif node.func.attr not in LLM_TOOL_CALL_METHODS:
            return None
        tools_kwarg = next((kw.value for kw in node.keywords if kw.arg == "tools"), None)
        if tools_kwarg is None:
            tools_kwarg = find_starred_tools_value(node, self.assigns_by_func_and_name, func_ctx)
        if tools_kwarg is None:
            return None
        try:
            matched_call = f"{ast.unparse(node.func)}("  # e.g. "self.client.chat.completions.create("
        except Exception:
            matched_call = f".{node.func.attr}("
        package, module = self.llm_client_source_by_var.get(base_var, (None, None))
        return {
            "line": node.lineno, "variable": base_var, "framework": framework,
            "matched_call": matched_call,
            "tool_names": _extract_literal_tool_names(tools_kwarg),  # None: confirmed but not extractable
            "package": package, "module": module, "params": call_params(node),
        }
