"""Generic Python AST helpers (names, callee text, imports, params, aliases). No detection rules."""

import ast

from ..frameworks import (
    resolve_module_framework,
)
from ..patterns import (
    match_constructor_text,
)
from ..results import (
    clip_param,
)


def _build_import_aliases(tree):
    """
    local_name -> canonical "module.Symbol" (or just "module" for a bare
    `import module`). Examples:
        from crewai import Agent          -> {"Agent": "crewai.Agent"}
        import autogen                     -> {"autogen": "autogen"}
        import autogen as ag               -> {"ag": "autogen"}
    """
    aliases = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                local = alias.asname or alias.name.split(".")[0]
                aliases[local] = alias.name
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            for alias in node.names:
                local = alias.asname or alias.name
                aliases[local] = f"{module}.{alias.name}" if module else alias.name
    return aliases


def walk_with_function_context(node, current_function=None):
    """Like ast.walk, but also yields the enclosing function name (or None
    at module level) -- what makes single-hop, same-function taint lookback
    possible without a real call graph."""
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        current_function = node.name
    yield node, current_function
    for child in ast.iter_child_nodes(node):
        yield from walk_with_function_context(child, current_function)


# ---------------------------------------------------------------------- #
# Python: ast-based reduction, now with class-inheritance resolution,
# named_stores, store/agent linking, and a one-hop taint check.
# ---------------------------------------------------------------------- #

def resolve_expr_text(node):
    """Best-effort text for a base-class expression, e.g. autogen.AssistantAgent."""
    try:
        return ast.unparse(node)
    except Exception:
        return ""


def unwrap_subscript_callee(func_node):
    """Return the constructor behind a parameterized generic."""
    if isinstance(func_node, ast.Subscript):
        return func_node.value
    return func_node


def callee_simple_name(func_node):
    if isinstance(func_node, ast.Name):
        return func_node.id
    if isinstance(func_node, ast.Attribute):
        return func_node.attr
    return None


def resolve_identity(node):
    """
    Resolves 'the thing this belongs to' to a single identity string,
    walking down through however many chained attributes sit on top of the
    base. Handles three shapes with one algorithm:
      - a bare variable (`kb` -> "kb")
      - an instance attribute assignment/receiver (`self.client` -> "self.client")
      - a multi-segment SDK namespace chain with a bare base
        (`client.chat.completions.create` -> "client", ignoring the
        `.chat.completions.create` traversal entirely)
      - the same chain with an instance-attribute base
        (`self.client.chat.completions.create` -> "self.client")

    The key distinction: if the walk bottoms out at a bare Name that ISN'T
    `self`, that Name alone is the real identity -- everything above it
    was just namespace traversal (`.chat.completions...`), not a separate
    binding. If it bottoms out at `self`, `self` alone is never a
    registered variable -- the ONE attribute immediately on top of it
    (`self.client`) is the actual bound identity from a `self.client = ...`
    assignment; anything further above that (`.chat.completions...`) is
    still just traversal.

    Confirmed as a real, broad gap by testing: `self.client = OpenAI()`
    followed by `self.client.chat.completions.create(...)` previously went
    completely unattributed, because only a bare `Name` was ever
    recognized -- and assigning a creation to `self.attr` is one of the
    most common patterns in real object-oriented agent code (confirmed in
    NousResearch/hermes-agent's actual AIAgent class).
    """
    chain = []
    while isinstance(node, ast.Attribute):
        chain.append(node.attr)
        node = node.value
    if not isinstance(node, ast.Name):
        return None
    if node.id == "self" and chain:
        return f"self.{chain[-1]}"  # innermost attribute on self = the actual bound identity
    return node.id


def extract_simple_target_name(targets):
    if len(targets) != 1:
        return None
    return resolve_identity(targets[0])


def canonical_call_text(func_node, import_aliases):
    """
    Rewrites a call's text into its CANONICAL (fully-qualified) form using
    the file's own imports, so a locally-renamed import still matches a
    registry pattern written in qualified form.

    `from chromadb import Client as MyDB` then `MyDB()` produces call text
    "MyDB(", which matches nothing -- the registry lists "chromadb.Client(".
    Resolving MyDB -> chromadb.Client via the import table yields
    "chromadb.Client(", which matches. Confirmed by testing: without this,
    that exact (common) aliasing shape was completely invisible.

    Returns None when there's nothing to rewrite (no matching import, or a
    shape this doesn't handle), so callers can skip the extra match attempt.
    """
    if isinstance(func_node, ast.Name):
        canonical = import_aliases.get(func_node.id)
        return f"{canonical}(" if canonical else None
    if isinstance(func_node, ast.Attribute):
        # `cdb.Client(` where `import chromadb as cdb` -> `chromadb.Client(`
        chain = []
        node = func_node
        while isinstance(node, ast.Attribute):
            chain.append(node.attr)
            node = node.value
        if not isinstance(node, ast.Name):
            return None
        canonical_base = import_aliases.get(node.id)
        if not canonical_base:
            return None
        return canonical_base + "." + ".".join(reversed(chain)) + "("
    return None


def frameworks_for_call_identifier(func_node, import_aliases):
    """
    Narrows framework confirmation to ONLY the framework(s) THIS SPECIFIC
    call's identifier can actually be traced back to via an import --
    not "is this framework imported anywhere in the file at all."

    Confirmed as a real, exploitable gap by testing: a file that imports
    Agno for a legitimate agent, but separately defines its own unrelated
    local `class Workflow:`, had `Workflow()` wrongly confirmed as Agno --
    purely because Agno appeared somewhere else in the same file's
    imports, with no check that THIS "Workflow" identifier actually came
    from Agno at all.

    Bare call (`Workflow(...)`): resolve the bare name through
    import_aliases. If it wasn't imported from anywhere (locally defined,
    or a builtin), it returns an empty set -- it can't be confirmed as any
    tracked framework, no matter what else the file imports.

    Qualified call (`agno.Workflow(...)`, or an aliased module,
    `ag.Workflow(...)`): the module is resolved from the qualifying
    prefix's own import, not from the file's imports in general.
    """
    if isinstance(func_node, ast.Name):
        canonical = import_aliases.get(func_node.id)
        if canonical is None:
            return set()
    elif isinstance(func_node, ast.Attribute) and isinstance(func_node.value, ast.Name):
        base = func_node.value.id
        canonical = import_aliases.get(base) or base
    else:
        return set()
    fw = resolve_module_framework(canonical)
    if fw == "Claude Agent SDK" and canonical_call_text(func_node, import_aliases) not in {
        f"{package}.{entry}("
        for package in ("claude_agent_sdk", "claude_code_sdk")
        for entry in ("query", "ClaudeSDKClient")
    }:
        return set()  # Require the actual export and a surviving import binding.
    return {fw} if fw else set()


def usage_framework(func_node, import_aliases):
    """-> (framework, imported module) for the import a call, decorator or
    base class traces back to, or (None, None). Broader than
    frameworks_for_call_identifier on purpose: this answers "is the
    framework used at all", so any depth of attribute chain counts
    (`openai.chat.completions.create(`)."""
    node = func_node
    while isinstance(node, ast.Attribute):
        node = node.value
    if not isinstance(node, ast.Name):
        return None, None
    canonical = import_aliases.get(node.id)
    if canonical is None:
        return None, None
    framework = resolve_module_framework(canonical)
    # `google` alone is every Google package (google.cloud, google.auth, ...).
    if framework == "Google GenAI" and not canonical.startswith(("google.genai", "google.generativeai")):
        return None, None
    return framework, canonical


def resolve_variable_aliases(tree, *framework_dicts):
    """
    Propagates plain variable-to-variable reassignment (`worker = kb`) so
    `worker` inherits whatever `kb` already resolved to, letting a later
    `worker.add(...)` still attribute correctly instead of being dropped as
    unattributed. Only bare `x = y` counts as an alias -- `x = y.foo()` or
    `x = SomeCall()` are handled separately by the creation-detection logic
    above, not here.

    Accepts any number of variable->framework dicts (store, agent, LLM
    client, ...) and propagates aliases within each independently.

    Fixed-point loop: repeats until nothing new is added, so a multi-hop
    chain (`a = kb`, then later `b = a`) resolves correctly regardless of
    which order the assignments appear in the source. Mutates the dicts
    in place.
    """
    changed = True
    while changed:
        changed = False
        for node in ast.walk(tree):
            # Same shape for `x = y` and an annotated `x: T = y`; only the
            # target/value accessors differ.
            if isinstance(node, ast.Assign):
                if len(node.targets) != 1:
                    continue
                target_node, value_node = node.targets[0], node.value
            elif isinstance(node, ast.AnnAssign):
                target_node, value_node = node.target, node.value
            else:
                continue
            if not isinstance(value_node, ast.Name) or not isinstance(target_node, ast.Name):
                continue
            target = target_node.id
            source_var = value_node.id
            for d in framework_dicts:
                if source_var in d and target not in d:
                    d[target] = d[source_var]
                    changed = True


def wrapping_call_framework(call_node, var_name, prelim_framework_by_var):
    """True when `call_node` is a method call (`X.method(...)`) on a
    receiver that's ALREADY a known creation of the SAME kind in this file
    -- e.g. `app = workflow.compile()` after `workflow = StateGraph(...)`
    is the same agent finalized, not a second one. Returns the receiver's
    framework, or None. A bare-name creation call is never an Attribute
    call and is untouched by this check."""
    func = call_node.func
    if not isinstance(func, ast.Attribute):
        return None
    receiver = resolve_identity(func)
    if receiver is None or receiver == var_name:
        return None
    return prelim_framework_by_var.get(receiver)


def build_subclass_extensions(tree, agent_creation_category, rag_creation_category, import_aliases):
    """
    Detects `class X(KnownBase):` for both agent_creation and rag_creation
    bases. Returns (extra_agent_classes, extra_store_classes), each a dict
    {class_name: framework}, to be checked ALONGSIDE (not instead of) the
    normal compiled-pattern matching for every Call site in this file.
    Single-hop: a subclass of a subclass is not resolved.

    Uses the same per-identifier confirmation as the main call resolution
    (see frameworks_for_call_identifier) -- a class base is only
    confirmed against the framework IT specifically was imported from, not
    "any framework imported anywhere in this file."
    """
    extra_agents, extra_stores = {}, {}
    for node in ast.walk(tree):
        if not isinstance(node, ast.ClassDef):
            continue
        for base in node.bases:
            base_text = resolve_expr_text(base) + "("
            base_frameworks = frameworks_for_call_identifier(base, import_aliases)
            # Same canonical-form fallback as the main call resolution, so a
            # renamed import used as a base class (`from autogen import
            # AssistantAgent as AA` then `class X(AA):`) still matches a
            # qualified registry pattern.
            canonical_base_text = canonical_call_text(base, import_aliases)
            fw = match_constructor_text(base_text, agent_creation_category, base_frameworks)
            if fw is None and canonical_base_text:
                fw = match_constructor_text(canonical_base_text, agent_creation_category, base_frameworks)
            if fw is not None:
                extra_agents[node.name] = fw
                continue
            fw = match_constructor_text(base_text, rag_creation_category, base_frameworks)
            if fw is None and canonical_base_text:
                fw = match_constructor_text(canonical_base_text, rag_creation_category, base_frameworks)
            # Same rule as for calls: a generic `Client` base (botpy.Client,
            # discord.Client) only makes a store when it comes from a
            # tracked store package.
            if fw == "Generic Client" and not (base_frameworks & set(rag_creation_category.frameworks)):
                fw = None
            if fw is not None:
                extra_stores[node.name] = fw
    return extra_agents, extra_stores


def call_params(call_node):
    """`Chroma(path="db", **cfg)` -> ['path="db"', '**cfg']"""
    params = [clip_param(resolve_expr_text(a)) for a in call_node.args]
    params += [clip_param(f"{kw.arg}={resolve_expr_text(kw.value)}" if kw.arg
                           else f"**{resolve_expr_text(kw.value)}") for kw in call_node.keywords]
    return params


def function_params(func_node):
    """A tool function's own parameters: `def search(self, q: str, k=5)` ->
    ['q: str', 'k']. For a decorated tool these ARE the tool's inputs."""
    if func_node is None:
        return []
    a = func_node.args
    positional = a.posonlyargs + a.args
    if positional and positional[0].arg in ("self", "cls"):
        positional = positional[1:]

    def fmt(arg, prefix=""):
        ann = f": {resolve_expr_text(arg.annotation)}" if arg.annotation is not None else ""
        return clip_param(f"{prefix}{arg.arg}{ann}")

    params = [fmt(arg) for arg in positional]
    if a.vararg:
        params.append(fmt(a.vararg, "*"))
    params += [fmt(arg) for arg in a.kwonlyargs]
    if a.kwarg:
        params.append(fmt(a.kwarg, "**"))
    return params


def import_source(func_node, import_aliases):
    """-> (package, module) for the import a callee/decorator/base traces
    back to: `Chroma(` after `from langchain_community.vectorstores import
    Chroma` -> ("langchain_community", "langchain_community.vectorstores")."""
    node = func_node
    while isinstance(node, ast.Attribute):
        node = node.value
    if not isinstance(node, ast.Name):
        return None, None
    canonical = import_aliases.get(node.id)
    if not canonical:
        return None, None
    module = canonical.rpartition(".")[0] if "." in canonical else canonical
    return canonical.split(".")[0], module


def var_import_source(name, assigns_by_func_and_name, import_aliases):
    """(package, module) of the call a variable was last assigned from in
    any function: `mcp = FastMCP("x")` -> ("mcp", "mcp.server.fastmcp"), so
    `@mcp.tool` and `llm.bind_tools(...)` get the package of their object."""
    for (_, var), value in assigns_by_func_and_name.items():
        if var == name and isinstance(value, ast.Call):
            source = import_source(value.func, import_aliases)
            if source != (None, None):
                return source
    return None, None


def first_call_argument(call_node):
    if call_node.args:
        return call_node.args[0]
    if call_node.keywords:
        return call_node.keywords[0].value
    return None


def dict_value_for_key(dict_node, key):
    """Look up a string key in a literal dictionary."""
    if not isinstance(dict_node, ast.Dict):
        return None
    for k, v in zip(dict_node.keys, dict_node.values):
        if isinstance(k, ast.Constant) and k.value == key:
            return v
    return None
