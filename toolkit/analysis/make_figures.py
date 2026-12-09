#!/usr/bin/env python3
"""Charts of the RAG and tool characterisation from a scan.

Reads a merged scan JSON (scan_api output) and writes PNGs. Styling matches the
repo's venn_packages chart: white background, 300 dpi, Okabe-Ito CVD-safe
palette, #1A1A1A / #6B6B6B ink. Run inside nix-shell (needs matplotlib).

    python -m toolkit.analysis.make_figures <scan.json> <out_dir>
"""
import collections
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from toolkit.src.aggregate import SkillIndex
from toolkit.src.incremental_json import repair_and_load

INK = "#1A1A1A"        # primary text
MUTED = "#6B6B6B"      # secondary text
GRID = "#E3E3E0"       # recessive grid
RAG = "#009E73"        # RAG accent (green)
TOOL = "#0072B2"       # tool accent (blue)
AGENT = "#2B78D7"      # agent accent (same blue as make_adoption_figures.py)
READ = "#0072B2"       # reads
WRITE = "#D55E00"      # writes
NEUTRAL = "#B4B4AE"    # de-emphasised (unused)
SKILL = "#1EAD7A"      # skill accent (same green as make_adoption_figures.py)
# ordinal green ramp, most shared -> unique (validated: one hue, light end >= 2:1)
SKILL_SHARED = ("#0B5E40", "#1EAD7A", "#5FC29B")

plt.rcParams.update({
    "font.size": 13, "axes.edgecolor": MUTED, "text.color": INK,
    "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "figure.facecolor": "white", "axes.facecolor": "white",
})


def load(path):
    recs = repair_and_load(path)  # also reads a .gz scan
    return [r for r in recs if r.get("status") == "scanned" and r.get("radar_summary")]


def new_ax(h=5.2, w=9.0, title="", subtitle=""):
    fig, ax = plt.subplots(figsize=(w, h))
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color(MUTED)
    ax.spines["bottom"].set_color(MUTED)
    if title:
        ax.set_title(title, fontsize=16, fontweight="bold", color=INK,
                     pad=34 if subtitle else 14, loc="left")
    if subtitle:
        ax.annotate(subtitle, xy=(0, 1), xytext=(0, 6), xycoords="axes fraction",
                    textcoords="offset points", ha="left", va="bottom",
                    fontsize=11, color=MUTED)
    return fig, ax


def save(fig, out_dir, name):
    path = f"{out_dir}/{name}"
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", path)


def hbar(ax, labels, values, color, unit="", muted_mask=None, notes=None):
    """Horizontal bars, largest at top, value labels at the end (plus an
    optional muted note per bar, e.g. how many repositories)."""
    y = range(len(labels))
    colors = [color] * len(labels)
    if muted_mask:
        colors = [NEUTRAL if m else color for m in muted_mask]
    bars = ax.barh(list(y), values, color=colors, height=0.68, zorder=3)
    ax.set_yticks(list(y))
    ax.set_yticklabels(labels, color=INK, fontsize=12)
    ax.invert_yaxis()
    ax.xaxis.grid(True, color=GRID, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    span = max(values) if values else 1
    for i, (b, v) in enumerate(zip(bars, values)):
        ann = ax.annotate(f"{v:,}{unit}", xy=(b.get_width(), b.get_y() + b.get_height() / 2),
                          xytext=(4, 0), textcoords="offset points", va="center", ha="left",
                          fontsize=11, color=INK, fontweight="bold")
        if notes:
            ax.annotate(f"  {notes[i]}", xycoords=ann, xy=(1, 0.5), va="center", ha="left",
                        fontsize=10, color=MUTED)
    ax.set_xlim(0, span * (1.3 if notes else 1.12))
    return bars


def _repos_note(names):
    if not names:
        return ""
    return f"{len(names):,} repo" + ("" if len(names) == 1 else "s")


def top_counter(counter, n=12, other_label="Other"):
    items = counter.most_common()
    if len(items) <= n:
        return items
    head = items[:n]
    tail = sum(v for _, v in items[n:])
    if tail:
        head.append((other_label, tail))
    return head


def skill_sharing(e, index):
    """How far a skill is shared: 'copied' (the same content is in another
    repo), 'same_name' (another repo has a skill with this name but different
    content, often an edited copy) or 'unique'."""
    if not index.is_unique(e):
        return "copied"
    if len(index.repos_by_name.get((e.get("name") or "").lower(), ())) > 1:
        return "same_name"
    return "unique"


def skill_charts(rows, out_dir):
    index = SkillIndex(rows)
    skills = [(r["repo_name"], e) for r in rows for e in r["radar_summary"].get("skill_evidence") or []]
    n_repos = len({name for name, _ in skills})

    # ---- Skills by origin, split by how far they are shared ----------------
    origins = [("project", "Project"), ("coding_assistant", "Coding assistant"), ("docs", "Docs / website")]
    levels = [("copied", "Same content in another repo", SKILL_SHARED[0]),
              ("same_name", "Same name, different content", SKILL_SHARED[1]),
              ("unique", "Unique", SKILL_SHARED[2])]
    counts = {o: collections.Counter() for o, _ in origins}
    repos = {o: set() for o, _ in origins}
    for repo, e in skills:
        counts[e["origin"]][skill_sharing(e, index)] += 1
        repos[e["origin"]].add(repo)
    fig, ax = new_ax(h=3.6, w=10,
                     title="Skills by origin and how often they are shared",
                     subtitle=f"{len(skills):,} SKILL.md files in {n_repos:,} repositories, "
                              f"{len(index.repos_by_content):,} different contents")
    y = list(range(len(origins)))
    left = [0.0] * len(origins)
    for key, label, color in levels:
        shares = [counts[o][key] / max(1, sum(counts[o].values())) for o, _ in origins]
        bars = ax.barh(y, shares, left=left, color=color, height=0.62, zorder=3, label=label,
                       edgecolor="white", linewidth=2)
        for b, sh, o in zip(bars, shares, origins):
            if sh >= 0.05:
                ax.annotate(f"{sh:.0%}", xy=(b.get_x() + b.get_width() / 2, b.get_y() + b.get_height() / 2),
                            ha="center", va="center", fontsize=10, fontweight="bold",
                            color="white" if key != "unique" else INK)
        left = [l + s for l, s in zip(left, shares)]
    ax.set_yticks(y)
    ax.set_yticklabels([f"{label}\n{sum(counts[o].values()):,} skills · {len(repos[o]):,} repos"
                        for o, label in origins], color=INK, fontsize=11)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(PercentFormatter(1.0))
    ax.xaxis.grid(True, color=GRID, zorder=0); ax.set_axisbelow(True); ax.tick_params(length=0)
    ax.set_xlabel("share of the skills with that origin", color=MUTED, fontsize=11)
    ax.legend(frameon=False, ncol=3, fontsize=10, loc="upper left", bbox_to_anchor=(0, -0.22))
    save(fig, out_dir, "skill_origins.png")

    # ---- The skill contents found in the most repositories -----------------
    top = sorted(((len(r), sha) for sha, r in index.repos_by_content.items() if len(r) > 1),
                 key=lambda t: (-t[0], t[1]))[:15]
    names = {}
    for _, e in skills:
        names.setdefault(e["sha256"], collections.Counter())[e.get("name") or "?"] += 1
    labels, seen = [], collections.Counter()
    for _, sha in top:
        name = names[sha].most_common(1)[0][0]
        seen[name] += 1
        labels.append(name if seen[name] == 1 else f"{name} (version {seen[name]})")
    n_shared = sum(1 for r in index.repos_by_content.values() if len(r) > 1)
    fig, ax = new_ax(h=0.42 * len(labels) + 1.6,
                     title="Skills copied into the most repositories",
                     subtitle=f"identical SKILL.md content; {n_shared:,} of the "
                              f"{len(index.repos_by_content):,} contents are in more than one repository")
    hbar(ax, labels, [n for n, _ in top], SKILL,
         notes=[f"{index.copies_by_content[sha]:,} files" for _, sha in top])
    ax.set_xlabel("repositories with this exact skill", color=MUTED, fontsize=11)
    ax.xaxis.get_major_locator().set_params(integer=True)
    save(fig, out_dir, "most_shared_skills.png")


def main():
    scan, out_dir = sys.argv[1], sys.argv[2]
    os.makedirs(out_dir, exist_ok=True)
    rows = load(scan)
    N = len(rows)
    rs = [r["radar_summary"] for r in rows]

    # ---- 1. RAG store frameworks -------------------------------------------
    c = collections.Counter()
    for s in rs:
        for e in s["store_evidence"]:
            c[e["framework"]] += 1
    items = top_counter(c, n=12)
    labels = [k for k, _ in items]
    fig, ax = new_ax(h=0.5 * len(labels) + 1.6,
                     title="RAG stores by framework",
                     subtitle=f"{sum(c.values()):,} store instances across {N:,} scanned repositories")
    hbar(ax, labels, [v for _, v in items], RAG)
    ax.set_xlabel("store instances", color=MUTED, fontsize=11)
    save(fig, out_dir, "rag_store_frameworks.png")

    # ---- 2. RAG store roles -------------------------------------------------
    roles = collections.Counter(e["role"] for s in rs for e in s["store_evidence"])
    order = [("read_write", "Read + write"), ("read_only", "Read only"),
             ("write_only", "Write only"), ("unused", "No read/write seen")]
    labels = [lbl for k, lbl in order]
    vals = [roles.get(k, 0) for k, _ in order]
    total = sum(vals)
    fig, ax = new_ax(h=3.4,
                     title="How RAG stores are used",
                     subtitle=f"{total:,} store instances · read/write distinguishes retrieval memory from write-only logs")
    hbar(ax, labels, vals, RAG, muted_mask=[False, False, False, True])
    ax.set_xlabel("store instances", color=MUTED, fontsize=11)
    save(fig, out_dir, "rag_store_roles.png")

    # ---- 3. RAG reads vs writes by framework --------------------------------
    reads, writes = collections.Counter(), collections.Counter()
    for s in rs:
        for e in s["rag_interaction_evidence"]:
            (reads if e["kind"] == "read" else writes)[e["framework"]] += 1
    fw_total = collections.Counter()
    for fw in set(reads) | set(writes):
        fw_total[fw] = reads[fw] + writes[fw]
    fws = [k for k, _ in fw_total.most_common(8)]
    fig, ax = new_ax(h=0.62 * len(fws) + 1.8,
                     title="RAG interactions: reads vs writes by framework",
                     subtitle=f"{sum(reads.values()):,} reads and {sum(writes.values()):,} writes")
    y = range(len(fws))
    hgt = 0.38
    rb = ax.barh([i - hgt / 2 - 0.02 for i in y], [reads[f] for f in fws], height=hgt,
                 color=READ, zorder=3, label="Reads")
    wb = ax.barh([i + hgt / 2 + 0.02 for i in y], [writes[f] for f in fws], height=hgt,
                 color=WRITE, zorder=3, label="Writes")
    ax.set_yticks(list(y))
    ax.set_yticklabels(fws, color=INK, fontsize=12)
    ax.invert_yaxis()
    ax.xaxis.grid(True, color=GRID, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    mx = max([reads[f] for f in fws] + [writes[f] for f in fws] + [1])
    for bars in (rb, wb):
        for b in bars:
            w = b.get_width()
            if w:
                ax.annotate(f"{int(w):,}", xy=(w, b.get_y() + b.get_height() / 2),
                            xytext=(3, 0), textcoords="offset points", va="center",
                            ha="left", fontsize=10, color=INK)
    ax.set_xlim(0, mx * 1.14)
    ax.set_xlabel("interactions", color=MUTED, fontsize=11)
    ax.legend(frameon=False, loc="lower right", fontsize=11)
    save(fig, out_dir, "rag_reads_vs_writes_by_framework.png")

    # ---- 4. Tool definitions by framework -----------------------------------
    c = collections.Counter()
    for s in rs:
        for d in s["tool_definition_sites"]:
            fw = d["framework"] or "Unattributed"
            c[fw] += 1
    items = top_counter(c, n=12)
    labels = [k for k, _ in items]
    fig, ax = new_ax(h=0.5 * len(labels) + 1.6,
                     title="Tool definitions by framework",
                     subtitle=f"{sum(c.values()):,} tool definitions across {N:,} scanned repositories")
    hbar(ax, labels, [v for _, v in items], TOOL,
         muted_mask=[k == "Unattributed" for k in labels])
    ax.set_xlabel("tool definitions", color=MUTED, fontsize=11)
    save(fig, out_dir, "tool_definition_frameworks.png")

    # ---- 4b. Agents by framework --------------------------------------------
    # "Graph Compile" is a `.compile()` on a LangGraph graph built in another
    # file, so its framework is not confirmed by the file's own imports.
    rename = {"Graph Compile": "LangGraph (unconfirmed)", "Custom": "Custom new Agent()"}
    c, repos = collections.Counter(), collections.defaultdict(set)
    for r in rows:
        for a in r["radar_summary"]["agent_evidence"]:
            fw = rename.get(a["framework"], a["framework"])
            c[fw] += 1
            repos[fw].add(r["repo_name"])
    items = top_counter(c, n=14)
    labels = [k for k, _ in items]
    n_repos = len({r["repo_name"] for r in rows if r["radar_summary"]["agent_evidence"]})
    fig, ax = new_ax(h=0.45 * len(labels) + 1.6,
                     title="Agents by framework",
                     subtitle=f"{sum(c.values()):,} agents in {n_repos:,} of the {N:,} scanned repositories")
    hbar(ax, labels, [v for _, v in items], AGENT,
         muted_mask=[k in ("Other", "LangGraph (unconfirmed)") for k in labels],
         notes=[_repos_note(repos.get(k)) for k in labels])
    ax.set_xlabel("agents", color=MUTED, fontsize=11)
    save(fig, out_dir, "agent_frameworks.png")

    # ---- 4c. Custom (hand-rolled) agents by SDK ----------------------------
    c, repos = collections.Counter(), collections.defaultdict(set)
    for r in rows:
        for a in r["radar_summary"]["custom_agent_evidence"]:
            c[a["framework"]] += 1
            repos[a["framework"]].add(r["repo_name"])
    items = top_counter(c, n=8)
    labels = [k for k, _ in items]
    fig, ax = new_ax(h=0.5 * len(labels) + 1.8,
                     title="Hand-rolled agents by LLM SDK",
                     subtitle=f"{sum(c.values()):,} tool-calling loops written without an agent framework, "
                              f"in {len({n for v in repos.values() for n in v}):,} repositories")
    hbar(ax, labels, [v for _, v in items], AGENT,
         notes=[_repos_note(repos.get(k)) for k in labels])
    ax.set_xlabel("hand-rolled agents", color=MUTED, fontsize=11)
    save(fig, out_dir, "custom_agent_sdks.png")

    # ---- 5. Tool interactions by kind ---------------------------------------
    kinds = collections.Counter()
    for s in rs:
        for t in s["tool_interaction_evidence"]:
            kinds[t["kind"]] += 1
    order = [("bind_agent", "Bound to an agent"), ("bind_model", "Bound to a model"),
             ("mcp_call", "MCP tool call"), ("invoke", "Invoked directly")]
    labels = [lbl for k, lbl in order]
    vals = [kinds.get(k, 0) for k, _ in order]
    fig, ax = new_ax(h=3.4,
                     title="Tool interactions by kind",
                     subtitle=f"{sum(vals):,} interactions across {N:,} scanned repositories")
    hbar(ax, labels, vals, TOOL)
    ax.set_xlabel("interactions", color=MUTED, fontsize=11)
    save(fig, out_dir, "tool_interaction_kinds.png")

    skill_charts(rows, out_dir)

    # ---- 6. Per-repo adoption ----------------------------------------------
    adopt = [
        ("RAG store", sum(1 for s in rs if s["has_rag"])),
        ("RAG interactions", sum(1 for s in rs if s["n_rag_interactions"])),
        ("Tool definitions", sum(1 for s in rs if s["n_tool_definitions"])),
        ("Tool interactions", sum(1 for s in rs if s["n_tool_interactions"])),
    ]
    labels = [k for k, _ in adopt]
    shares = [v / N for _, v in adopt]
    counts = [v for _, v in adopt]
    fig, ax = new_ax(h=3.4,
                     title="Repositories using RAG and tools",
                     subtitle=f"share of the {N:,} scanned repositories")
    colors = [RAG, RAG, TOOL, TOOL]
    y = range(len(labels))
    bars = ax.barh(list(y), shares, color=colors, height=0.66, zorder=3)
    ax.set_yticks(list(y)); ax.set_yticklabels(labels, color=INK, fontsize=12)
    ax.invert_yaxis()
    ax.xaxis.grid(True, color=GRID, zorder=0); ax.set_axisbelow(True); ax.tick_params(length=0)
    ax.xaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_xlim(0, max(shares) * 1.2)
    for b, sh, ct in zip(bars, shares, counts):
        ax.annotate(f"{sh:.1%}  ({ct:,})", xy=(b.get_width(), b.get_y() + b.get_height() / 2),
                    xytext=(4, 0), textcoords="offset points", va="center", ha="left",
                    fontsize=11, color=INK, fontweight="bold")
    save(fig, out_dir, "per_repo_adoption.png")

    # ---- 7. Elements per repo (distribution) --------------------------------
    import numpy as np
    stores_pr = [s["n_stores"] for s in rs if s["n_stores"]]
    tools_pr = [s["n_tool_definitions"] for s in rs if s["n_tool_definitions"]]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, data, color, name, accent in (
            (axes[0], stores_pr, RAG, "RAG stores per repository", RAG),
            (axes[1], tools_pr, TOOL, "Tool definitions per repository", TOOL)):
        hi = max(data)
        # geometric (equal log-width) bins so no single bar is wider on the log axis
        edges = np.unique(np.round(np.logspace(0, np.log10(hi), 11)).astype(int))
        if edges[0] > 1:
            edges = np.insert(edges, 0, 1)
        ax.hist(data, bins=edges, color=accent, zorder=3, rwidth=0.92)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.spines["left"].set_color(MUTED); ax.spines["bottom"].set_color(MUTED)
        ax.set_xscale("log")
        ax.set_xticks([1, 2, 5, 10, 25, 50, 100, 250])
        ax.set_xticklabels(["1", "2", "5", "10", "25", "50", "100", "250"])
        ax.set_xlim(1, hi * 1.05)
        ax.yaxis.grid(True, color=GRID, zorder=0); ax.set_axisbelow(True); ax.tick_params(length=0)
        med = int(np.median(data))
        ax.set_title(name, fontsize=13, fontweight="bold", color=INK, loc="left", pad=26)
        ax.annotate(f"n={len(data):,} repos · median {med} · max {hi}",
                    xy=(0, 1), xytext=(0, 5), xycoords="axes fraction",
                    textcoords="offset points", ha="left", va="bottom", fontsize=10, color=MUTED)
        ax.set_xlabel("count per repository (log scale)", color=MUTED, fontsize=10)
    axes[0].set_ylabel("repositories", color=MUTED, fontsize=10)
    fig.tight_layout()
    save(fig, out_dir, "elements_per_repo_distribution.png")


if __name__ == "__main__":
    main()
