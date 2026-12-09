# Toolkit

The toolkit statically analyzes repository source code for agent, tool, retrieval-augmented generation (RAG), memory, and agent-to-agent interaction patterns. It consumes repository manifests from `dataset/`, downloads repositories through the GitHub API, scans relevant source files, and writes per-repository findings and corpus summaries.

Run toolkit commands from the repository root so Python package imports and default output paths resolve correctly.

## Source files

### `src/scan_api.py`

Main scan command and API-based orchestration layer. It reads a repository manifest, downloads repository tarballs, excludes generated/test/example directories, analyzes relevant source files, aggregates repository-level RADAR fields, and writes incremental JSON results plus a metadata sidecar.

It can resume an interrupted output file and supports options for custom patterns, repository limits, maximum file size, garbage-collection frequency, and GitHub authentication.

Each repository is analyzed in two passes. The first finds every store and agent; the second re-analyzes the files that import one of them by name from another file, so a write, read, call, or `Agent(memory=kb)` link is attributed to the specific store or agent even when it was created elsewhere.

```bash
python -m toolkit.src.scan_api dataset/all_repos.json --limit 50
```

### `src/detector/`

Core detection engine, organised by language: `python/` and `javascript/`, each with `agents.py`, `rag.py` and `tools.py` (plus `shared/` for rules both use). See [`../ARCHITECTURE.md`](../ARCHITECTURE.md) for the flow and a "to change X, edit Y" table. It applies the indexed patterns to Python, JavaScript, and TypeScript source, records file/line evidence, identifies agents, tools, stores, reads, writes, and framework attribution, and computes the structured data used by `radar_summary`.

Python is parsed with `ast` and JavaScript/TypeScript with tree-sitter (`src/js_ast.py`). In both languages a call counts for exactly one framework: creations are confirmed by the import the name comes from, and writes, reads, and agent calls take the framework of the variable they are made on, so a shared verb such as `.add(` is not counted once per framework that lists it. Writes get a coarse one-hop taint check on their first argument; a tainted write is `unsanitized` unless a sanitizer keyword appears in code (not comments) in the five lines before it, or, in JS/TS, a validator of an imported package such as zod's `.parse(`.

Detection is heuristic. Cross-file resolution follows one direct named import; stores passed through function parameters, return values, re-exports, default exports, or tsconfig path aliases are not linked.

### `src/repo_summary.py`

Turns one repository's per-file results into its `radar_summary`: merges them (store ids made repo-wide), then computes the agent, tool, skill and RAG counts and evidence, one function per concept.

### `src/pattern_index.py`

Builds the machine-readable pattern index at `src/data/patterns_verified.json` from the Markdown definitions under `src/patterns/`. Every table row with a backticked pattern becomes a pattern, except in the descriptive sections ("Detection Methods", "Confirmed JS/TS Detection"). Regenerate after editing a `.md` file; the JSON should always be exactly the generator's output.

```bash
python -m toolkit.src.pattern_index
```

### `src/github_fetcher.py`

GitHub API client used to retrieve repository metadata, trees, and source archives/content. It handles authentication, caching, and request/retry behavior needed by the scanner.

### `src/incremental_json.py`

Crash-safe streaming JSON-array writer and loader helpers. It lets scans save records as they complete and repair/load an output file that ends with a partial record after interruption.

### `src/util.py`

Shared scanning utilities, including UTC timestamps, timestamped output paths, JSON helpers, and run metadata used by result sidecars.

### `src/aggregate.py`

Reads a scan result file and produces human-readable rankings and corpus totals. It writes a repository-level CSV and a totals JSON. This is the counting step of the pipeline: agents, tools, and skills per repository.

```bash
python -m toolkit.src.aggregate toolkit/output/scan_results/<scan-file>.json
```

| Option | Description |
|---|---|
| `--repos FILE` | Count only the repositories listed in `FILE`, i.e. the ones that survived the earlier filters. Accepts a text file of URLs, a JSON list, a manifest such as `dataset/all_repos.json`, or a classifier output, of which only the `app` entries are kept |
| `--require-instantiation` | Count only repositories whose code calls a tracked framework (see `framework_usage` below) |
| `--csv PATH`, `--totals-json PATH`, `--elements-csv PATH`, `--api-json PATH`, `--skills-csv PATH` | Output paths; default to timestamped files under `output/aggregate_results/` |
| `--top N` | Number of repositories printed to the terminal |

### `src/__init__.py`

Package documentation describing the detector, pattern definitions, incremental writer, and supported module entry points.

## Pattern definitions

The Markdown files in `src/patterns/` are the human-readable detection rules:

- `agent_creation.md`: agent construction and registration.
- `agent_calls.md`: agent invocation and calls.
- `a2a_interaction.md`: communication or handoffs between agents.
- `rag_creation.md`: creation of indexes, vector stores, and other RAG resources.
- `rag_reads.md`: retrieval/query/read operations.
- `rag_writes.md`: writes to documents, indexes, and stores.
- `unsanitized_writes.md`: writes that lack the expected validation or sanitization.
- `tool_definition.md`: tool declaration and registration markers.

`src/data/patterns_verified.json` is the indexed/generated form consumed during scanning. When Markdown definitions change, rebuild this file before running a scan.

`src/patterns/terms/*.toml` hold the term lists the detector uses around those patterns: `frameworks.toml` (import module -> framework), `agents.toml`, `rag.toml` (store/retriever methods, taint and sanitizer keywords, integration stores), `tools.toml` (tool-invoke and MCP methods, JS tool factories) and `llm_clients.toml` (LLM SDK clients for hand-rolled agents). They are read directly at startup; nothing needs regenerating.

## Output directories

### `output/scan_results/`

Contains timestamped scan snapshots and their metadata sidecars. Only the scan the paper reports is committed: `s2_v5_merged.json.gz`, the S2 corpus (1,867 repositories; 1,852 scanned, 15 no longer on GitHub) scanned on 2026-12-09, gzipped. `aggregate.py`, `merge_shards.py` and `make_figures.py` read `.gz` files directly; everything else here is git-ignored. Scan JSON files are arrays of repository records. A scanned record typically includes repository identity, declared frameworks, status/error, scan time, file counts, `radar_summary`, `other_findings`, and framework comparison data.

Every confirmed element is listed once, in `radar_summary`, with its evidence: `agent_evidence`, `custom_agent_evidence`, `store_evidence`, `rag_interaction_evidence`, `tool_definition_sites`, `tool_interaction_evidence`, `tool_definition_evidence` (unconfirmed tool-definition markers) and `skill_evidence`. `other_findings` holds what is not counted anywhere else: calls on agents (`call`) and the unconfirmed markers for hand-rolled tool registrations (`tool_use` with no framework) and agent abstractions (`agent_marker`).

Important `radar_summary` fields include agent counts and evidence, tool counts and evidence, skill counts, confirmed tool definitions, RAG presence, shared stores, RAG readers/writers, and unsanitized writes.

Skills are the `SKILL.md` files (`skills.py`, terms in `patterns/terms/skills.toml`). Each entry in `skill_evidence` has:

- `name`: the front matter's `name:`, else the skill's folder (a version folder such as `1.0.0/` is skipped).
- `origin`: `coding_assistant` under a hidden directory (`.claude/`, `.agents/`, `.cursor/`, `.github/`, ...), i.e. a skill for the developers' coding assistant rather than the application. `docs` under a documentation or website directory (`docs/`, `website/`, ...), usually a catalogue. `project` anywhere else: a skill the project ships or loads.
- `sha256`: a hash of the content, after normalizing line endings, trailing spaces and surrounding blank lines, so identical copies have the same hash.

`n_skills_project`, `n_skills_coding_assistant` and `n_skills_docs` split `n_skills` by origin, and `n_distinct_skills` counts distinct contents in the repository (a skill mirrored in `.claude/skills` and `.agents/skills` is one). Whether a skill also appears in other repositories is computed across the corpus by `aggregate.py` (`skills*.csv` below).

A LangGraph graph is one agent: its `StateGraph(...)` / `MessageGraph(...)` call, or its `.compile()` when the graph was built elsewhere (`graph_classes`, `graph_builder_methods` and `graph_package_prefix` in `patterns/terms/agents.toml`). `x.compile()` counts only when `x` is a graph variable, a builder chain (`builder.add_node(...).compile()`), or any variable in a file that imports a LangGraph package; `re.compile`, `torch.compile`, SQLAlchemy and other `.compile(` calls are not agents. In JS/TS the file must import LangGraph or a `StateGraph`. Compiles the scanner cannot tie to a `StateGraph` are reported under the `Graph Compile` framework.

Stores are reported per instance:

- `n_stores` and `store_evidence`: one entry per store creation, identified as `file:line:column`, with its framework, `backend`, `n_writes`, `n_reads`, the agents it is linked to, and a `role` (`read_write`, `write_only`, `read_only`, `unused`). A store that is written but never read is a log or sink rather than retrieval memory.
- An Agno knowledge base (`Knowledge(vector_db=PgVector(...))` from `agno.knowledge`) is the store it wraps: `.load(...)` / `.add_content(...)` on it are writes, `.search(...)` a read, and `Agent(knowledge=kb)` links the store to that agent. Agno classes count as stores only when imported from `agno.vectordb`.
- `framework` is the framework whose API creates the store and `backend` the store itself: `chromadb.PersistentClient(...)` is Chroma/Chroma, `Chroma(...)` or `FAISS.from_documents(...)` imported from `langchain_community.vectorstores` is LangChain/Chroma or LangChain/FAISS. Integration stores like the latter are recognised by the module they are imported from (`vectorstores`, `vector_stores`, `langchain_chroma`, `@langchain/pinecone`, ...).
- `store_frameworks`, `store_backends`, `rag_write_frameworks`, `rag_read_frameworks`: the frameworks and backends of the stores created, written, and read.
- `n_stores_written`, `n_stores_read`: how many distinct stores are written and read.
- `n_rag_writes`, `n_rag_reads`, `n_rag_interactions` and `rag_interaction_evidence`: every write and read on a known store.
- every write and read in `rag_interaction_evidence` carries a `store` field naming the instance it targets.

Tools are reported as definitions and interactions:

- `n_tool_definitions` and `tool_definition_sites`: every confirmed tool definition (decorators such as `@tool` / `@function_tool`, `BaseTool` subclasses, `FunctionTool(...)`, MCP `@mcp.tool` / `server.tool(...)`, and in JS/TS the import-confirmed factories `tool(...)` from `ai`, `@openai/agents` or `@langchain/core/tools`, Mastra `createTool(...)`, CopilotKit `useCopilotAction(...)`). `n_tools` still counts distinct tool names: defined, or bound to an agent or a model. A bound list whose tools cannot be resolved statically (a parameter, `await loadTools()`) appears in the evidence as `...name` and is not counted as a tool.
- `n_tool_interactions` and `tool_interaction_evidence`, split into `n_tool_bindings` (tools handed to an agent, `bind_agent`, or to a model with `.bind_tools(...)` / `create(tools=...)`, `bind_model`), `n_tool_invocations` (a confirmed tool called directly, `search.invoke(...)`) and `n_mcp_tool_calls` (`session.call_tool(...)` / `client.callTool(...)` in a file importing an MCP SDK).

Every store, write, read, tool definition and tool interaction keeps the same evidence: `file`, `line`, `line_content` (the line of code), `package` (the top-level import, e.g. `chromadb`, `@langchain/community`) and `module` (the full import path), `framework`, `matched` (the pattern detected) and `params` (the call's arguments as source text, one per entry; for a decorated tool function, its parameters).

In the committed `s2_v5_merged.json.gz`, every agent, custom agent, store, skill, RAG read/write, tool definition and tool interaction also has `added_at`: the date its file was first committed to the repository (ISO 8601, the author date; an exact rename keeps the original date), or `null` when the file is no longer in the history (82 of 31,495 entries). The scanner does not set it, since a tarball has no history: `analysis/fetch_file_dates.py` reads the dates from a partial clone of each repository and `fetch_file_dates annotate` writes them into the scan.

Each record also has `framework_usage`, a stricter version of the crawler's dependency filter:

- `instantiated`: frameworks with at least one call, decorator, subclass, or JSX element in the scanned code whose name traces back to an import of the framework's package (`call_counts` has the numbers).
- `imported_only`: imported somewhere but never called.
- `declared_only`: found by the crawler in the dependency manifest but not imported in the scanned code.
- `passes_instantiation_filter`: true when `instantiated` is not empty.

Test, fixture, benchmark, example, and vendored directories (`test(s)`, `__tests__`, `__mocks__`, `fixtures`, `e2e`, `benchmark(s)`, `evals`, `examples`, `node_modules`, ...; `EXCLUDED_DIR_NAMES` in `scan_api.py`) and `*.test.*` / `*.spec.*` / `test_*.py` files are never scanned, so these describe application code only.

Files ending in `.meta.json` contain provenance and progress information such as input and pattern paths, start/end times, sessions, and scanned/failed/skipped counts.

### `output/aggregate_results/`

Contains summaries created by `aggregate.py`. The committed `s2_v5*` files are built from `s2_v5_merged.json.gz` without `--require-instantiation`; `output/figures/` holds the charts `analysis/make_figures.py` and `analysis/make_adoption_figures.py` make from the same scan (the latter also needs the repositories' creation dates, from `analysis/fetch_created.py`; the charts dated by when each element's file was added read the `added_at` fields of the scan). The skill charts are `skill_origins.png` (skills by origin, split into identical copies, same name with different content, and unique), `most_shared_skills.png` (the SKILL.md contents found in the most repositories) and `skills_by_origin_by_file.png` (skills over time by origin, dated by their SKILL.md).

- `app_corpus_totals*.json`: corpus-wide totals for scanned/failed repositories, agents, tools, skills, stores, RAG repositories, and related counts (for skills also the totals by origin, `total_n_distinct_skill_contents`, `total_n_skills_unique`, `total_n_skills_shared` and the `most_shared_skills`), plus `distributions` (for each count, how many repositories have each value), ready for histograms.
- `out*.csv`: one row per counted repository with `repo_name`, `repo_url`, `stars`, `n_agents`, `n_custom_agents`, `n_tools`, `n_skills`, `n_skills_project`, `n_skills_coding_assistant`, `n_skills_docs`, `n_distinct_skills`, `n_skills_unique` (skills whose content is in no other repository), `n_tool_definition_markers`, `has_rag`, `n_stores`, the RAG and tool interaction counts (`n_rag_writes`, `n_rag_reads`, `n_rag_interactions`, `n_tool_definitions`, `n_tool_interactions`, `n_tool_bindings`, `n_tool_invocations`, `n_mcp_tool_calls`), and `passes_instantiation_filter`. This is the file to build per-repository charts from.
- `skills*.csv`: one row per skill with `repo_name`, `name`, `origin`, `file`, `sha256`, `n_repos_same_content` (repositories with an identical copy, this one included), `n_copies_same_content` (all copies, also within a repository), `n_repos_same_name` (case-insensitive), `unique` (no other repository has the same content) and `added_at` (when the SKILL.md was added).
- `elements*.csv`: one row per identified RAG/tool element (`rag_store`, `rag_write`, `rag_read`, `tool_definition`, `tool_bind_agent`, `tool_bind_model`, `tool_invoke`, `tool_mcp_call`) with its evidence: line of code, file, line, package, module, framework, backend, pattern, parameters (a JSON array) and `added_at` (when its file was added).
- `api_catalogue*.json`: for each element type and framework, the APIs (patterns) used, with the number of occurrences and of repositories.

## Typical workflow

1. Build or update the pattern index with `python -m toolkit.src.pattern_index`.
2. Scan a manifest from `dataset/` with `python -m toolkit.src.scan_api ...`.
3. Inspect the JSON findings and its `.meta.json` sidecar under `output/scan_results/`.
4. Aggregate the scan with `python -m toolkit.src.aggregate ...` to create CSV and totals JSON under `output/aggregate_results/`. Pass `--repos` with the list of repositories that survived the filters to count only those.

The scanner deliberately reports structural evidence rather than confirmed runtime exploits. Results should therefore be interpreted alongside the detector's limitations and the evidence locations in each finding.