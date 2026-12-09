#!/usr/bin/env python3
"""Charts of agents, tools, skills and RAG stores against each repo's creation date.

    python -m toolkit.analysis.fetch_created <scan.json[.gz]> <created.json>   # once, needs gh
    python -m toolkit.analysis.fetch_file_dates <scan.json[.gz]> <file_dates.json> <clone_dir>   # optional
    python -m toolkit.analysis.make_adoption_figures <scan.json[.gz]> <created.json> <out_dir> [file_dates.json]

Writes three PNGs, in the style of make_figures.py:
  adoption_cumulative.png    cumulative count of agents/tools/skills/RAG stores by creation month,
                             with the SDK / protocol releases marked and the projects as a line
  adoption_per_repo.png      count per repo (log scale, zero excluded): box plot + every repo
  adoption_by_year.png       repos with >= 1 agent/tool/skill/RAG store, by creation year
  adoption_per_project.png   adoption_cumulative divided by the projects created by each month
  adoption_cumulative_by_file.png, adoption_per_project_by_file.png
                             (with file_dates.json) the same two, but each element is dated by
                             when the file holding it was first committed
  skills_by_origin_by_file.png
                             (with file_dates.json) cumulative skills by SKILL.md date, one line
                             per origin (project / coding assistant / docs)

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
import textwrap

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


def _months(first, last):
    months, m = [], first
    while m <= last.replace(day=1):
        months.append(m)
        m = (m.replace(day=28) + dt.timedelta(days=4)).replace(day=1)
    return months


PROJECTS = ("Projects", "#55554F")  # neutral ink: a reference line, not an element


def _running_totals(rows, months):
    """rows: [(date, count)] -> cumulative total at the end of each month."""
    rows, out, i, total = sorted(rows), [], 0, 0
    for month in months:
        nxt = (month.replace(day=28) + dt.timedelta(days=4)).replace(day=1)
        while i < len(rows) and rows[i][0] < nxt:
            total += rows[i][1]
            i += 1
        out.append(total)
    return out


def _cumulative_chart(points, projects, title, subtitle, xlabel, note, name, out_dir,
                      per_project=False):
    """points: {series label: [(date, count), ...]}, one line per SERIES entry.
    projects: [date, ...], one per repository (its creation date). Drawn as
    its own line, or, with per_project, every series is divided by it."""
    last = max(d for pts in points.values() for d, _ in pts)
    months = _months(START, last)
    n_projects = _running_totals([(d, 1) for d in projects], months)
    fig, ax = new_ax(h=5.6, w=11.0, title=title, subtitle=subtitle)
    lines = []
    for label, _, color in SERIES:
        ys = _running_totals(points[label], months)
        if per_project:
            ys = [y / n if n else float("nan") for y, n in zip(ys, n_projects)]
        lines.append((label, color, ys, 2.4))
    if not per_project:
        lines.append((PROJECTS[0], PROJECTS[1], n_projects, 1.8))
    ends = []
    for label, color, ys, width in lines:
        ax.plot(months, ys, color=color, linewidth=width, zorder=3, solid_capstyle="round",
                linestyle=(0, (5, 2)) if label == PROJECTS[0] else "-")
        ax.scatter([months[-1]], [ys[-1]], s=36, color=color, zorder=4,
                   edgecolors="white", linewidths=1.5)
        ends.append((ys[-1], label, color))

    top = max(max(v for v in ys if v == v) for _, _, ys, _ in lines)
    ax.set_ylim(0, top * 1.12)
    # end labels, nudged apart when two totals are close
    placed = []
    for total, label, color in sorted(ends, reverse=True):
        y = total
        for p in placed:
            if abs(p - y) < top * 0.06:
                y = p - top * 0.06
        placed.append(y)
        value = f"{total:.1f}" if per_project else f"{total:,}"
        ax.annotate(f"{label}  {value}",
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
    ax.yaxis.set_major_formatter(FuncFormatter(
        (lambda v, _: f"{v:.1f}") if per_project else (lambda v, _: f"{v:,.0f}")))
    ax.yaxis.grid(True, color=GRID, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    ax.set_xlim(START, months[-1] + dt.timedelta(days=20))  # end labels sit outside the axes
    ax.set_xlabel(xlabel, color=MUTED)
    ax.set_ylabel("Per project (cumulative)" if per_project else "Total detected (cumulative)",
                  color=MUTED)
    note = textwrap.fill(note, 150)  # a long note would widen the saved figure
    fig.text(0.01, -0.02 - 0.03 * note.count("\n"), note, fontsize=9.5, color=MUTED, ha="left")
    save(fig, out_dir, name)


def _project_dates(recs, created):
    return [d for d, _ in _created(recs, created)]


def cumulative(recs, created, out_dir):
    rows = _created(recs, created)
    points = {label: [(d, s.get(field) or 0) for d, s in rows] for label, field, _ in SERIES}
    projects = [d for d, _ in rows]
    note = (f"Repositories created before {START.year} are included in the first point. "
            "The last months are partial: the corpus was collected in Aug–Oct 2026.")
    _cumulative_chart(
        points, projects, "Agents, tools, skills and RAG stores by repository creation date",
        f"cumulative count by the month each repository was created; "
        f"{len(rows):,} of the {len(recs):,} scanned repositories have a usable date",
        "Repository creation date", note, "adoption_cumulative.png", out_dir)
    _cumulative_chart(
        points, projects, "Agents, tools, skills and RAG stores per project",
        "cumulative count by repository creation month, divided by the projects created by then",
        "Repository creation date", note, "adoption_per_project.png", out_dir, per_project=True)


def element_files(summary):
    """{series label: [[file, ...] per element]}: the files each counted element
    is in. Agents, skills and stores have one file each. A tool is a distinct
    name (as n_tools counts them), in every file that defines or binds it."""
    tools = collections.defaultdict(set)
    for d in summary.get("tool_definition_sites") or []:
        if d.get("name"):
            tools[d["name"]].add(d["file"])
    for e in summary.get("tool_interaction_evidence") or []:
        if e.get("kind", "").startswith("bind"):
            for name in e.get("tools") or []:
                if not name.startswith("..."):
                    tools[name].add(e["file"])
    return {"Agents": [[e["file"]] for e in summary.get("agent_evidence") or []],
            "Tools": [sorted(files) for files in tools.values()],
            "Skills": [[e["file"]] for e in summary.get("skill_evidence") or []],
            "RAG stores": [[e["file"]] for e in summary.get("store_evidence") or []]}


def cumulative_by_file(recs, created, file_dates, out_dir):
    points = {label: [] for label, _, _ in SERIES}
    counted = undated = 0
    for r in recs:
        dates = file_dates.get(r["repo_name"]) or {}
        for label, elements in element_files(r["radar_summary"]).items():
            for files in elements:
                known = [dates[f] for f in files if dates.get(f)]
                if known:
                    points[label].append((dt.datetime.fromisoformat(min(known)).date(), 1))
                    counted += 1
                else:
                    undated += 1
    projects = _project_dates(recs, created)
    first_scan = min(r["scanned_at"] for r in recs)[:10]
    note = (f"Files and repositories from before {START.year} are included in the first point. "
            f"A tool is dated by the earliest file that defines or binds it. Projects are counted "
            f"by repository creation date. Scanned on {first_scan}, so the last month is partial.")
    _cumulative_chart(
        points, projects, "Agents, tools, skills and RAG stores by the date their file was added",
        f"cumulative count by the month the file holding each element was first committed; "
        f"{counted:,} of the {counted + undated:,} elements have a date",
        "Date the file was added to the repository", note,
        "adoption_cumulative_by_file.png", out_dir)
    _cumulative_chart(
        points, projects, "Agents, tools, skills and RAG stores per project, by file date",
        "cumulative count by the month each element's file was first committed, "
        "divided by the projects created by then",
        "Date the file was added to the repository", note,
        "adoption_per_project_by_file.png", out_dir, per_project=True)


# skill origins (validated over all pairs: CVD and normal-vision pass; green
# and amber are below 3:1 on white, so every line carries a text label)
SKILL_ORIGINS = [("project", "Project", "#1EAD7A"),
                 ("coding_assistant", "Coding assistant", "#7356D8"),
                 ("docs", "Docs / website", "#C98A00")]
SKILLS_START = dt.date(2025, 1, 1)  # almost no SKILL.md files are older


def skills_by_origin(recs, file_dates, out_dir):
    """Cumulative skills by the month their SKILL.md was first committed, one
    line per origin."""
    points = {o: [] for o, _, _ in SKILL_ORIGINS}
    undated = 0
    for r in recs:
        dates = file_dates.get(r["repo_name"]) or {}
        for e in r["radar_summary"].get("skill_evidence") or []:
            if dates.get(e["file"]):
                d = max(dt.datetime.fromisoformat(dates[e["file"]]).date(), SKILLS_START)
                points[e["origin"]].append((d, 1))
            else:
                undated += 1
    months = _months(SKILLS_START, max(d for pts in points.values() for d, _ in pts))
    n = sum(len(p) for p in points.values())
    fig, ax = new_ax(h=5.2, w=11.0, title="Skills by origin, by the date their SKILL.md was added",
                     subtitle=f"cumulative count; {n:,} of the {n + undated:,} skills have a date")
    series = [(label, color, _running_totals(points[o], months)) for o, label, color in SKILL_ORIGINS]
    top = max(ys[-1] for _, _, ys in series)
    placed = []
    for label, color, ys in sorted(series, key=lambda s: -s[2][-1]):
        ax.plot(months, ys, color=color, linewidth=2.4, zorder=3, solid_capstyle="round")
        ax.scatter([months[-1]], [ys[-1]], s=36, color=color, zorder=4, edgecolors="white", linewidths=1.5)
        y = ys[-1]
        for p in placed:
            if abs(p - y) < top * 0.06:
                y = p - top * 0.06
        placed.append(y)
        ax.annotate(f"{label}  {ys[-1]:,}", xy=(months[-1], y), xytext=(10, 0),
                    textcoords="offset points", va="center", ha="left", fontsize=12,
                    color=INK, fontweight="bold")
    date, text = EVENTS[-1]
    ax.axvline(date, color=EVENT, linestyle=(0, (2, 3)), linewidth=1.2, zorder=1)
    ax.annotate(text, xy=(date, top * 0.85), xytext=(-5, 0), textcoords="offset points",
                va="center", ha="right", fontsize=10.5, color=INK,
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=EVENT, lw=0.8))
    ax.set_ylim(0, top * 1.1)
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1, 4, 7, 10)))
    ax.xaxis.set_major_formatter(FuncFormatter(
        lambda x, _: (d := mdates.num2date(x)).strftime("%Y" if d.month == 1 else "%b")))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.yaxis.grid(True, color=GRID, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    ax.set_xlim(SKILLS_START, months[-1] + dt.timedelta(days=15))
    ax.set_xlabel("Date the SKILL.md was added to the repository", color=MUTED)
    ax.set_ylabel("Skills (cumulative)", color=MUTED)
    fig.text(0.01, -0.02, f"Skills added before {SKILLS_START.year} are included in the first point.",
             fontsize=9.5, color=MUTED, ha="left")
    save(fig, out_dir, "skills_by_origin_by_file.png")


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
    if len(sys.argv) > 4:
        file_dates = json.load(open(sys.argv[4]))
        cumulative_by_file(recs, created, file_dates, out_dir)
        skills_by_origin(recs, file_dates, out_dir)


if __name__ == "__main__":
    main()
