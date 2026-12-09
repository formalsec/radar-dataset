# Toolkit architecture

How a repository goes from a GitHub tarball to the counts in the paper, and
where to look when you want to change something.

## The flow

```
dataset/s2_agentic_apps.json
        |
        v
scan_api.run()                       one repo at a time, results appended to a JSON array
        |
        |  fetch_tarball_bytes()     download the repo tarball (in memory, nothing on disk)
        |  iter_tarball_source_files()   skip vendored/test dirs and *.test.* files
        v
scan_api.scan_tarball()
        |
        |  PASS 1: every .py/.js/.ts file -----------------------------+
        |                                                              |
        |      detector.PatternDetector.analyze_source(file)           |
        |          |                                                   |
        |          +-- Python:  python/analysis.py  PythonFileAnalysis  |
        |          +-- JS/TS:   javascript/analysis.py  JavaScriptFileAnalysis
        |          |       one walk over the file, then the steps in run():
        |          |       creations -> named agents/stores -> aliases ->
        |          |       writes/reads -> tools -> agent calls
        |          |       (the rules are in python/ or javascript/: agents.py, rag.py, tools.py)
        |          v                                                   |
        |      FileResult: named_agents, named_stores, write/read      |
        |      sites, tool definitions/interactions, findings list     |
        |                                                              |
        |  _collect_exports(): which variables each file creates  <----+
        |
        |  PASS 2: re-analyse only the files that import one of those
        |          variables, so `from store import kb; kb.add(...)`
        |          is attributed to the store created in store.py
        |
        |  repo_summary.py: merge all FileResults -> radar_summary (n_agents, n_stores,
        |  n_tools, store_evidence, tool_interaction_evidence, ...)
        v
toolkit/output/scan_results/<run>.json        one record per repo
        |
        v
aggregate.py      per-repo CSV, one row per element CSV, API catalogue, totals
        |
        v
analysis/make_figures.py      charts
```

## Where things live

```
toolkit/
  src/
    scan_api.py           download, the two passes over a repo's files
    repo_summary.py       per-file results -> repo-level counts (radar_summary):
                          agents_summary / tools_summary / skills_summary / rag_summary
    aggregate.py          scan JSON -> CSVs / API catalogue / totals
    js_ast.py             tree-sitter parsing + JS import resolution
    pattern_index.py      patterns/*.md -> data/patterns_verified.json
    patterns/             WHAT IS DETECTED (data, no code)
      *.md                  call patterns per category (`Agent(`, `.add_documents(`, `@tool`, ...);
                            run `python -m toolkit.src.pattern_index` after editing
      terms/*.toml          the term lists around them: import -> framework, LLM SDK clients,
                            store / retriever / tool method names, taint keywords, JS tool
                            factories (read directly, nothing to regenerate)
    detector/
      detector.py         PatternDetector: one file in, FileResult out
      python/             everything about Python files
        analysis.py         PythonFileAnalysis: the walk and the ORDER of the steps
        agents.py           agent creations, executors around agents, calls on agents
        rag.py              stores, writes, reads, retrievers, store-agent links, write taint
        tools.py            @tool / BaseTool / FunctionTool(...), tools bound to agents, invocations, MCP calls
        llm_clients.py      hand-rolled agents: LLM SDK clients + tools handed to a model
        syntax.py           AST helpers (names, imports, params, aliases); no detection rules
      javascript/         everything about JS/TS files
        analysis.py         JavaScriptFileAnalysis: the walk and the ORDER of the steps
        agents.py           agent creations, executors around agents, calls on agents
        agent_tables.py     which packages/exports create agents
        rag.py              stores, writes, reads, retrievers, store-agent links, write taint
        tools.py            tool factories (`tool(`, `createTool(`, ...), `.bindTools(`, invocations, MCP calls
        tool_registries.py  MCP server.tool(...), WebMCP, plain-object tool registries served by MCP
        values.py           following a name to its value: declarations, imports, other files
        syntax.py           tree-sitter helpers; no detection rules
      shared/             rules both languages use
        agents.py           name keywords, grouping hand-rolled agents
        rag.py              store/retriever method names, taint markers, integration stores
        tools.py            methods that invoke a tool / call an MCP tool
      terms.py            loads patterns/terms/*.toml
      frameworks.py       resolving an import to its framework (the map is in terms/frameworks.toml)
      patterns.py         Patterns (every category, loaded once), matching a call against them
      results.py          FileResult, Reduction, build_findings (one file's findings, merged by repo_summary)
      markers.py          unconfirmed regex markers (reported, never counted)
  tests/                  golden test: fixtures/ (tiny fake repos) vs golden/ (expected output)
  analysis/               figures, shard merging, created-at fetch, real-repo regression check
```

Each language's analysis class is assembled from one mixin per concept, all in
the same folder:

```python
# python/analysis.py
class PythonFileAnalysis(PythonAgents, PythonRag, PythonTools, PythonLlmClients):
#                        agents.py    rag.py     tools.py     llm_clients.py
```

so `run()` in `python/analysis.py` (or `javascript/analysis.py`) is the place to
read the order of the steps, and each step's code is in the file next to it.
The only imports that leave a language folder go to `shared/` and to the
top-level infrastructure (`frameworks`, `patterns`, `results`, `markers`).

## To change X, edit Y

| I want to...                                             | Edit                                                      |
|----------------------------------------------------------|-----------------------------------------------------------|
| detect a new agent / store / tool API of a known framework | `src/patterns/<category>.md`, then `python -m toolkit.src.pattern_index` |
| support a new framework (its import name)                | `src/patterns/terms/frameworks.toml` + the pattern `.md`  |
| add a store method, retriever, tool-invoke method, taint keyword | `src/patterns/terms/rag.toml` / `tools.toml`        |
| recognise a new LLM SDK client (hand-rolled agents)      | `src/patterns/terms/llm_clients.toml`                     |
| add a JS tool factory (`tool(`, `createTool(`, ...)      | `src/patterns/terms/tools.toml` `[javascript.tool_factories]` |
| change how agents are recognised or de-duplicated (logic) | `detector/python/agents.py`, `detector/javascript/agents.py` |
| change what counts as a hand-rolled (custom) agent       | `detector/python/llm_clients.py`, and `_drop_framework_bind_tools` in `repo_summary.py` |
| change store / read / write detection                    | `detector/python/rag.py`, `detector/javascript/rag.py`    |
| change tool definitions / bindings / invocations         | `detector/python/tools.py`, `detector/javascript/tools.py` |
| change a repo-level count (`n_agents`, `n_tools`, ...)   | `repo_summary.py` (`agents_summary`, `tools_summary`, `rag_summary`) |
| change the CSV / API catalogue                           | `aggregate.py`                                            |
| change the charts                                        | `analysis/make_figures.py`                                |

## Checking a change

Run everything inside `nix-shell` (it provides tree-sitter; without it every
JS/TS file would be skipped, so the scanner refuses to start).

```bash
# fast: 25 tiny fixtures, ~0.1 s
python -m unittest discover -s toolkit/tests -t .

# the change is meant to alter output: regenerate and read the diff
UPDATE_GOLDEN=1 python -m unittest discover -s toolkit/tests -t .
git diff toolkit/tests/golden

# the change is meant to alter NOTHING (refactor): compare on ~150 real repos
python -m toolkit.analysis.oracle scan . <tarball_dir> before.json   # on the old code
python -m toolkit.analysis.oracle scan . <tarball_dir> after.json    # on the new code
python -m toolkit.analysis.oracle diff before.json after.json
```

## Rules the detector follows everywhere

- **One framework per call.** A creation counts for a framework only when the
  name it calls was imported from that framework's package. Writes, reads and
  agent calls take the framework of the variable they are called on, so
  `kb.add(...)` is not counted once for every framework that has an `.add(`.
- **Confirmed vs markers.** Only import-confirmed findings are counted.
  Regex markers (`markers.py`) are kept as located evidence of hand-rolled
  conventions but never feed a count.
- **Counts are call sites.** `n_agents` counts agent-creation call sites in
  the code, not agents at runtime.
- **Cross-file is one hop.** A store/agent imported by name from another
  file is followed; one passed through function arguments, return values or
  re-exports is not.
