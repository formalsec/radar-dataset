"""
pattern_scan -- detects framework usage patterns in the RADAR repo
corpus, driven by the six vetted category markdown files at the
project root (agent_creation.md, agent_calls.md, rag_creation.md,
rag_writes.md, rag_reads.md, a2a_interaction.md).

Modules:
    pattern_index.py    -- builds src/data/patterns_verified.json from the .md files
    detector/           -- per-file detection of agents, RAG and tools (see ../ARCHITECTURE.md)
    js_ast.py           -- tree-sitter parsing and import resolution for JS/TS
    incremental_json.py -- crash-safe, low-memory streaming JSON array writer
    util.py             -- timestamp helpers + run-metadata sidecar
    scan_api.py         -- scans repos via the GitHub API, tarball-in-memory, no disk clone
    repo_summary.py     -- one repo's per-file results -> radar_summary (the counts)
    aggregate.py        -- per-repo CSV, element CSV, API catalogue and totals from a scan

Tests (run inside nix-shell, from the project root):

    python -m unittest discover -s toolkit/tests -t .

Run toolkit modules from the PROJECT ROOT:

    python -m toolkit.src.pattern_index
    python -m toolkit.src.scan_api dataset/all_repos.json
"""
