#!/usr/bin/env python3
"""Fetch each scanned repo's GitHub createdAt via batched GraphQL, cache to JSON.

    python -m toolkit.analysis.fetch_created <scan.json> <out_cache.json>
"""
import json
import subprocess
import sys

from toolkit.src.incremental_json import repair_and_load


def gh_graphql(query):
    p = subprocess.run(["gh", "api", "graphql", "-f", f"query={query}"],
                       capture_output=True, text=True)
    if p.returncode != 0:
        # partial data may still come back on errors (e.g. a 404 repo in the batch)
        try:
            return json.loads(p.stdout)
        except Exception:
            sys.stderr.write(p.stderr[:500] + "\n")
            return {"data": {}}
    return json.loads(p.stdout)


def main():
    scan_path, out_path = sys.argv[1], sys.argv[2]
    recs = repair_and_load(scan_path)  # also reads a .gz scan
    names = [r["repo_name"] for r in recs if r.get("status") == "scanned"]

    try:
        cache = json.load(open(out_path))
    except FileNotFoundError:
        cache = {}

    todo = [n for n in names if n not in cache]
    print(f"{len(names)} scanned, {len(cache)} cached, {len(todo)} to fetch", file=sys.stderr)

    BATCH = 50
    for i in range(0, len(todo), BATCH):
        chunk = todo[i:i + BATCH]
        parts = []
        for j, name in enumerate(chunk):
            owner, _, repo = name.partition("/")
            parts.append(
                f'r{j}: repository(owner: {json.dumps(owner)}, name: {json.dumps(repo)}) '
                f'{{ createdAt }}')
        data = gh_graphql("query {\n" + "\n".join(parts) + "\n}").get("data") or {}
        for j, name in enumerate(chunk):
            node = data.get(f"r{j}")
            cache[name] = node.get("createdAt") if node else None
        if i % (BATCH * 5) == 0:
            json.dump(cache, open(out_path, "w"))
            print(f"  fetched {min(i + BATCH, len(todo))}/{len(todo)}", file=sys.stderr)

    json.dump(cache, open(out_path, "w"))
    got = sum(1 for v in cache.values() if v)
    print(f"done: {got}/{len(cache)} have createdAt ({len(cache) - got} null/404)", file=sys.stderr)


if __name__ == "__main__":
    main()
