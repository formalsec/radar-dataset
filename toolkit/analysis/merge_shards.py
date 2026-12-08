#!/usr/bin/env python3
"""Merge scan_api outputs (parallel shards, retries) into one JSON array.

A repo's successful scan always wins over a failed attempt, and the result
follows the order of the corpus file. Shards cut off mid-write are repaired.

    python -m toolkit.analysis.merge_shards <corpus.json> <out.json> <shard.json>...
"""
import json
import sys

from toolkit.src.incremental_json import repair_and_load


def main(corpus_path, out_path, shard_paths):
    best = {}
    for path in shard_paths:
        try:
            records = repair_and_load(path)
        except FileNotFoundError:
            print(f"missing shard: {path}", file=sys.stderr)
            continue
        for r in records:
            old = best.get(r["repo_name"])
            if old is None or (old["status"] != "scanned" and r["status"] == "scanned"):
                best[r["repo_name"]] = r
    corpus = json.load(open(corpus_path))
    repos = corpus["repos"] if isinstance(corpus, dict) else corpus
    order = [r["name"] for r in repos]
    merged = [best[n] for n in order if n in best]
    print("merged", len(merged), "scanned", sum(r["status"] == "scanned" for r in merged),
          "failed", sum(r["status"] != "scanned" for r in merged), "missing", len(set(order) - set(best)))
    with open(out_path, "w") as f:
        json.dump(merged, f)


if __name__ == "__main__":
    if len(sys.argv) < 4:
        raise SystemExit(__doc__)
    main(sys.argv[1], sys.argv[2], sys.argv[3:])
