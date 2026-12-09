"""Which framework an import belongs to, and which file extensions are scanned."""

from .terms import FRAMEWORKS


MODULE_TO_FRAMEWORK = FRAMEWORKS["module_to_framework"]  # patterns/terms/frameworks.toml
MODULE_SUBPATH_TO_FRAMEWORK = FRAMEWORKS["module_subpath_to_framework"]  # patterns/terms/frameworks.toml


def resolve_module_framework(canonical):
    """
    `canonical` is the FULL dotted import path (e.g.
    "google.adk.agents.Agent", "browser_use", "langchain_classic.agents"),
    not just its first segment -- needed so a submodule can be resolved
    differently from its top-level package (see MODULE_SUBPATH_TO_FRAMEWORK).

    Falls back to MODULE_TO_FRAMEWORK.get(module_root), plus a prefix rule
    for LangChain's own package split: separate PyPI/import roots per
    integration (langchain_openai, langchain_anthropic, langchain_mistralai,
    langchain_classic, langchain_community, ...) that all still ship as
    part of the LangChain framework. Confirmed a real gap by testing: `from
    langchain_classic.agents import AgentExecutor, create_tool_calling_agent`
    left both calls completely unconfirmed, because only bare "langchain"
    was ever mapped. A prefix rule (vs. hardcoding each package name) covers
    future langchain_* splits the same way.
    """
    parts = canonical.split(".")
    if len(parts) > 1:
        subpath_fw = MODULE_SUBPATH_TO_FRAMEWORK.get(f"{parts[0]}.{parts[1]}")
        if subpath_fw is not None:
            return subpath_fw
    module_root = parts[0]
    fw = MODULE_TO_FRAMEWORK.get(module_root)
    if fw is not None:
        return fw
    if module_root.startswith("langchain_"):
        return "LangChain"
    return None


EXTENSION_LANGUAGE_MAP = {
    ".py": "python",
    ".js": "javascript",
    ".jsx": "javascript",
    ".mjs": "javascript",
    ".cjs": "javascript",
    ".ts": "javascript",
    ".tsx": "javascript",
    ".mts": "javascript",
    ".cts": "javascript",
}


DEFAULT_MAX_FILE_SIZE_BYTES = 2 * 1024 * 1024  # Mudar
