"""RAG rules used by both languages: store/retriever method names, integration stores, which store a variable holds, sanitizer check."""

import re

from ..terms import RAG


STORE_LINK_KWARGS = tuple(RAG["store_link_kwargs"])  # patterns/terms/rag.toml
STORE_HANDLE_METHODS = set(RAG["store_handle_methods"])  # patterns/terms/rag.toml
STORE_HANDLE_NAMESPACE_METHODS = {ns: set(methods) for ns, methods in RAG["store_handle_namespace_methods"].items()}  # patterns/terms/rag.toml
RETRIEVER_METHODS = set(RAG["retriever_methods"])  # patterns/terms/rag.toml
RETRIEVER_INVOKE_METHODS = set(RAG["retriever_invoke_methods"])  # patterns/terms/rag.toml
TAINT_SOURCE_MARKERS = RAG["taint_source_markers"]  # patterns/terms/rag.toml
SANITIZER_KEYWORDS = RAG["sanitizer_keywords"]  # patterns/terms/rag.toml
_STORE_INTEGRATION_MODULE_RE = re.compile(RAG["integration_module_regex"])  # patterns/terms/rag.toml
_STORE_INTEGRATION_PACKAGE_RE = re.compile(RAG["integration_package_regex"])  # patterns/terms/rag.toml
_STORE_CLASS_SUFFIXES = tuple(RAG["store_class_suffixes"])  # patterns/terms/rag.toml
_STORE_CLASSMETHODS = set(RAG["store_classmethods"])  # patterns/terms/rag.toml
_AGNO_VECTORDB_MODULE_RE = re.compile(RAG["agno_vectordb_module_regex"])  # patterns/terms/rag.toml
KNOWLEDGE_MODULES = tuple(RAG["knowledge_modules"])  # patterns/terms/rag.toml
KNOWLEDGE_STORE_KWARGS = set(RAG["knowledge_store_kwargs"])  # patterns/terms/rag.toml


def integration_store(module, class_name, method, framework):
    """-> (framework, backend) when `module.class_name[.method](` creates a
    vector store through a framework integration, else None."""
    if framework == "Agno" and class_name and class_name[0].isupper() and method is None:
        return (framework, class_name) if _AGNO_VECTORDB_MODULE_RE.search(module or "") else None
    if framework not in ("LangChain", "LangGraph", "LlamaIndex") or not class_name or not class_name[0].isupper():
        return None
    if method is not None and method not in _STORE_CLASSMETHODS:
        return None
    if class_name.endswith(("Embeddings", "Retriever", "Loader", "Splitter", "Config", "Settings")):
        return None
    # vector_stores modules also export the query/filter types used with a
    # store (MetadataFilters, VectorStoreQuery, ApproxRetrievalStrategy).
    if any(word in class_name for word in ("Filter", "Query", "Strategy", "Result", "Info", "Mode",
                                           "Condition", "Operator")):
        return None
    if _STORE_INTEGRATION_MODULE_RE.search(module or ""):
        return ("LangChain" if framework == "LangGraph" else framework), class_name
    if _STORE_INTEGRATION_PACKAGE_RE.search(module or "") and class_name.endswith(_STORE_CLASS_SUFFIXES):
        return framework, class_name
    return None


def store_at(variable, line, store_framework_by_var, store_ref_by_var, store_history):
    """-> (framework, ref) of the store `variable` holds at `line`. A name
    assigned a store more than once in a file (`client = chromadb.Client()`
    in two functions, or `kb = QdrantClient()` later rebound to
    `kb = Pinecone()`) resolves to the closest creation above the use, for
    BOTH the framework and the instance -- not to whichever came last.
    store_history[variable] is [((line, col), framework), ...]."""
    creations = store_history.get(variable, ())
    if len(creations) > 1:
        ref, framework = max((c for c in creations if c[0][0] <= line), default=min(creations))
        return framework, ref
    return store_framework_by_var.get(variable), store_ref_by_var.get(variable)


def has_sanitizer_nearby(code_lines, line_no, window=5, keywords=SANITIZER_KEYWORDS, patterns=()):
    """A sanitizer keyword (or regex in `patterns`) in the `window` lines up to
    the write. `code_lines` must have comments blanked out, so a comment that
    merely mentions sanitizing does not count."""
    start = max(0, line_no - window)
    context = " ".join(code_lines[start:line_no]).lower()
    return any(kw in context for kw in keywords) or any(p.search(context) for p in patterns)
