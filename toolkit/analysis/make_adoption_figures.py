#!/usr/bin/env python3
"""Charts of agents, tools, skills and RAG stores against each repo's creation date.

    python -m toolkit.analysis.fetch_created <scan.json[.gz]> <created.json>   # once, needs gh
    python -m toolkit.analysis.make_adoption_figures <scan.json[.gz]> <created.json> <out_dir>

Writes three PNGs, in the style of make_figures.py:
  adoption_cumulative.png    cumulative count of agents/tools/skills/RAG stores by creation month,
                             with the SDK / protocol releases marked
  adoption_per_repo.png      count per repo (log scale, zero excluded): box plot + every repo
  adoption_by_year.png       repos with >= 1 agent/tool/skill/RAG store, by creation year

Counts are n_agents, n_tools, n_skills and n_stores from radar_summary. Repos without a
usable creation date (deleted since the scan, or recreated after collection)
are left out of the date charts.
"""
import collections
import datetime as dt
import json
import os
import random
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

from toolkit.analysis.make_figures import GRID, INK, MUTED, load, new_ax, save

# one fixed hue per element, in this order everywhere (checked with the
# dataviz palette validator over all pairs: CVD and normal-vision separation
# pass; the green is below 3:1 on white, so every series carries a text label)
SERIES = [("Agents", "n_agents", "#2B78D7"),
          ("Tools", "n_tools", "#E8693A"),
          ("Skills", "n_skills", "#1EAD7A"),
          ("RAG stores", "n_stores", "#C2409A")]

# releases marked on the cumulative chart
EVENTS = [(dt.date(2023, 2, 1), "Anthropic SDK · Feb 2023"),
          (dt.date(2023, 11, 1), "OpenAI SDK v1 · Nov 2023"),
          (dt.date(2024, 11, 1), "MCP SDK · Nov 2024"),
          (dt.date(2025, 10, 1), "Agent Skills · Oct 2025")]
EVENT = "#9A9A94"

START = dt.date(2023, 1, 1)  # repos created earlier are counted at the first point
# the last repo was collected on 2026-10-04; a later createdAt means the repo
# was deleted and recreated under the same name, so its date is not usable
COLLECTED_BY = dt.date(2026, 10, 4)


def _created(recs, created):
    out = []
    for r in recs:
        c = created.get(r["repo_name"])
        if c and dt.date.fromisoformat(c[:10]) <= COLLECTED_BY:
            out.append((dt.date.fromisoformat(c[:10]), r["radar_summary"]))
    return out


def cumulative(recs, created, out_dir):
    rows = sorted(_created(recs, created), key=lambda x: x[0])
    last = max(d for d, _ in rows)
    months, m = [], START
    while m <= last.replace(day=1):
        months.append(m)
        m = (m.replace(day=28) + dt.timedelta(days=4)).replace(day=1)

    fig, ax = new_ax(h=5.6, w=11.0, title="Agents, tools, skills and RAG stores by repository creation date",
                     subtitle=f"cumulative count by the month each repository was created; "
                              f"{len(rows):,} of the {len(recs):,} scanned repositories have a usable date")
    ends = []
    for label, field, color in SERIES:
        ys, i, total = [], 0, 0
        for month in months:
            nxt = (month.replace(day=28) + dt.timedelta(days=4)).replace(day=1)
            while i < len(rows) and rows[i][0] < nxt:
                total += rows[i][1].get(field) or 0
                i += 1
            ys.append(total)
        ax.plot(months, ys, color=color, linewidth=2.4, zorder=3, solid_capstyle="round")
        ax.scatter([months[-1]], [ys[-1]], s=36, color=color, zorder=4,
                   edgecolors="white", linewidths=1.5)
        ends.append((ys[-1], label, color))

    top = max(e[0] for e in ends)
    ax.set_ylim(0, top * 1.12)
    # end labels, nudged apart when two totals are close
    placed = []
    for total, label, color in sorted(ends, reverse=True):
        y = total
        for p in placed:
            if abs(p - y) < top * 0.06:
                y = p - top * 0.06
        placed.append(y)
        ax.annotate(f"{label}  {total:,}",
                    xy=(months[-1], y), xytext=(10, 0), textcoords="offset points",
                    va="center", ha="left", fontsize=12, color=INK, fontweight="bold")

    for k, (date, text) in enumerate(EVENTS):
        ax.axvline(date, color=EVENT, linestyle=(0, (2, 3)), linewidth=1.2, zorder=1)
        ax.annotate(text, xy=(date, top * (0.38 + 0.21 * k)), xytext=(5, 0),
                    textcoords="offset points", va="center", ha="left", fontsize=10.5,
                    color=INK, bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=EVENT, lw=0.8))

    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1, 7)))
    ax.xaxis.set_major_formatter(FuncFormatter(
        lambda x, _: (d := mdates.num2date(x)).strftime("%Y" if d.month == 1 else "%b")))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.yaxis.grid(True, color=GRID, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    ax.set_xlim(START, months[-1] + dt.timedelta(days=20))  # end labels sit outside the axes
    ax.set_xlabel("Repository creation date", color=MUTED)
    ax.set_ylabel("Total detected (cumulative)", color=MUTED)
    note = (f"Repositories created before {START.year} are included in the first point. "
            "The last months are partial: the corpus was collected in Aug–Oct 2026.")
    fig.text(0.01, -0.02, note, fontsize=9.5, color=MUTED, ha="left")
    save(fig, out_dir, "adoption_cumulative.png")


def per_repo(recs, out_dir):
    n = len(recs)
    fig, ax = new_ax(h=6.2, w=11.0, title="How many agents, tools, skills and RAG stores a repository has",
                     subtitle=f"per repository, among the {n:,} scanned; "
                              "repositories with none are left out")
    rng = random.Random(7)
    for k, (label, field, color) in enumerate(SERIES):
        vals = sorted(r["radar_summary"].get(field) or 0 for r in recs)
        vals = [v for v in vals if v > 0]
        y = len(SERIES) - 1 - k
        bp = ax.boxplot(vals, positions=[y], orientation="horizontal", widths=0.5, whis=1.5, showfliers=False,
                        patch_artist=True, zorder=3,
                        boxprops=dict(facecolor=color + "33", edgecolor=color, linewidth=1.6),
                        whiskerprops=dict(color=color, linewidth=1.6),
                        capprops=dict(color=color, linewidth=1.6),
                        medianprops=dict(color=INK, linewidth=3))
        ax.scatter(vals, [y + rng.uniform(-0.2, 0.2) for _ in vals], s=10, color=color,
                   alpha=0.4, linewidths=0, zorder=2)
        best = max(recs, key=lambda r: r["radar_summary"].get(field) or 0)
        top_val = best["radar_summary"].get(field)
        ax.annotate(f"{best['repo_name'].split('/')[1]} ({top_val:,})", xy=(top_val, y + 0.12),
                    xytext=(0, 12), textcoords="offset points", ha="right", va="bottom",
                    fontsize=10, color=MUTED)
        med = bp["medians"][0].get_xdata()[0]
        ax.annotate(f"{len(vals):,} repos ({len(vals) / n:.0%})\nmedian {med:g}",
                    xy=(1.01, y), xycoords=("axes fraction", "data"), va="center", ha="left",
                    fontsize=11, color=INK)
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(LogLocator(base=10))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.set_xlim(0.8, None)
    ax.set_yticks(range(len(SERIES)))
    ax.set_yticklabels([s[0] for s in reversed(SERIES)], fontsize=13, color=INK)
    ax.set_ylim(-0.6, len(SERIES) - 0.4)
    ax.spines["left"].set_visible(False)
    ax.xaxis.grid(True, color=GRID, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    ax.set_xlabel("Count per repository (log scale)", color=MUTED)
    fig.text(0.01, -0.03, "Box: quartiles; whiskers: 1.5 × IQR; every dot is a repository; "
             "the repository with the most is named.", fontsize=9.5, color=MUTED, ha="left")
    save(fig, out_dir, "adoption_per_repo.png")


def by_year(recs, created, out_dir):
    rows = _created(recs, created)
    last = max(d for d, _ in rows)
    groups = collections.OrderedDict(
        (key, []) for key in [str(last.year), str(last.year - 1), str(last.year - 2), f"≤{last.year - 3}"])
    for date, s in rows:
        key = str(date.year) if date.year > last.year - 3 else f"≤{last.year - 3}"
        groups[key].append(s)
    fig, ax = new_ax(h=8.0, w=10.0, title="Repositories with agents, tools, skills and RAG stores, by creation year",
                     subtitle="repositories with at least one detected; "
                              "the share is of the repositories created that year")
    h = 0.22
    yticks, ylabels, xmax = [], [], 0
    for g, (year, items) in enumerate(groups.items()):
        base = g * 1.2
        for k, (label, field, color) in enumerate(SERIES):
            c = sum(1 for s in items if s.get(field))
            y = base + (k - (len(SERIES) - 1) / 2) * (h + 0.03)
            ax.barh(y, c, height=h, color=color, zorder=3, label=label if g == 0 else None)
            ax.annotate(f"{c:,} ({c / len(items):.0%})", xy=(c, y), xytext=(4, 0),
                        textcoords="offset points", va="center", ha="left", fontsize=10.5, color=INK)
            xmax = max(xmax, c)
        yticks.append(base)
        star = "*" if year == str(last.year) else ""
        ylabels.append(f"{year}{star}\n({len(items):,} repos)")
    ax.set_yticks(yticks)
    ax.set_yticklabels(ylabels, fontsize=12, color=INK)
    ax.invert_yaxis()
    ax.set_xlim(0, xmax * 1.22)
    ax.xaxis.grid(True, color=GRID, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Repositories with ≥ 1 detected", color=MUTED)
    ax.legend(loc="lower right", frameon=False, fontsize=11)
    fig.text(0.01, -0.02, f"* {last.year} is partial: the corpus was collected in Aug–Oct {last.year}.",
             fontsize=9.5, color=MUTED, ha="left")
    save(fig, out_dir, "adoption_by_year.png")


def main():
    scan, created_path, out_dir = sys.argv[1], sys.argv[2], sys.argv[3]
    os.makedirs(out_dir, exist_ok=True)
    recs = load(scan)
    created = json.load(open(created_path))
    cumulative(recs, created, out_dir)
    per_repo(recs, out_dir)
    by_year(recs, created, out_dir)


if __name__ == "__main__":
    main()
