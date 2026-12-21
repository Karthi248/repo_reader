"""Turns commits into a step-by-step story WITHOUT any AI call, so it is instant:
steps (boxes), phases (colored groups), flowchart text, file table."""
import html
import textwrap
from collections import Counter
from datetime import datetime, timezone

CLUSTER_COLORS = ["#f1f5f9", "#fef9c3", "#f3e8ff", "#ffedd5", "#dcfce7", "#e0f2fe"]
GREEN = ("#d1fae5", "#6ee7b7", "#059669")   # light, strong, border
BLUE = ("#dbeafe", "#93c5fd", "#2563eb")
RED = ("#fee2e2", "#fca5a5", "#dc2626")
MIN_DT = datetime.min.replace(tzinfo=timezone.utc)


def parse_date(iso):
    try:
        d = datetime.fromisoformat(str(iso).replace("Z", "+00:00"))
        return d if d.tzinfo else d.replace(tzinfo=timezone.utc)
    except ValueError:
        return MIN_DT


# ---------- Steps (boxes) ----------

def target_count(n):
    """About 70% of the commits become their own box (30 commits -> 21 boxes)."""
    if n <= 3:
        return n
    return min(35, max(3, round(n * 0.7)))


def _names(group):
    return {f["name"] for c in group for f in c["files"]}


def _size(group):
    return sum(c["add"] + c["del"] for c in group)


def _merge_score(a, b):
    """How much two neighbouring groups of commits belong together."""
    fa, fb = _names(a), _names(b)
    jaccard = len(fa & fb) / len(fa | fb) if (fa | fb) else 0.0
    same_day = 1.0 if a[-1]["date"][:10] == b[0]["date"][:10] else 0.0
    smallness = 1.0 / (1.0 + (_size(a) + _size(b)) / 50.0)
    return 2 * jaccard + 2 * same_day + smallness - 0.15 * (len(a) + len(b))


def _make_node(i, group):
    files = {}
    for c in group:
        for f in c["files"]:
            rec = files.setdefault(f["name"], {"status": f["status"]})
            if rec["status"] != "added" or f["status"] == "removed":
                rec["status"] = f["status"]
    hidden = sum(max(0, c["n_files"] - len(c["files"])) for c in group)
    statuses = [r["status"] for r in files.values()]
    return {
        "id": f"n{i}",
        "commits": group,
        "start": min(c["date"] for c in group),
        "end": max(c["date"] for c in group),
        "stats": {
            "files": len(files) + hidden,
            "add": sum(c["add"] for c in group),
            "del": sum(c["del"] for c in group),
            "added": statuses.count("added"),
            "removed": statuses.count("removed"),
        },
    }


def _days(group):
    return {c["date"][:10] for c in group}


def build_nodes(commits):
    """Merge tiny neighbouring commits of the SAME DAY (never across days), so the
    date on a box is always the date of every commit inside it."""
    groups = [[c] for c in sorted(commits, key=lambda c: c["date"])]
    target = target_count(len(groups))
    while len(groups) > target:
        best, best_score = None, float("-inf")
        for i in range(len(groups) - 1):
            if len(_days(groups[i]) | _days(groups[i + 1])) > 1:
                continue  # different days: never merge
            score = _merge_score(groups[i], groups[i + 1])
            if best is None or score > best_score:
                best, best_score = i, score
        if best is None:
            break  # nothing left that can be merged without mixing days
        groups[best:best + 2] = [groups[best] + groups[best + 1]]
    return [_make_node(i, g) for i, g in enumerate(groups)]


def split_phases(nodes):
    """Group the boxes into a few colored phases, cutting at the biggest time gaps."""
    n = len(nodes)
    ids = [x["id"] for x in nodes]
    k = 1 if n <= 4 else min(6, max(2, round(n / 5)))
    if k == 1:
        cuts = []
    else:
        gaps = [
            (parse_date(nodes[i + 1]["start"]) - parse_date(nodes[i]["end"])).total_seconds()
            for i in range(n - 1)
        ]
        best = sorted(range(n - 1), key=lambda i: (-gaps[i], i))[:k - 1]
        if min(gaps[i] for i in best) >= 3600:
            cuts = sorted(best)
        else:  # everything happened close together: split evenly instead
            cuts = sorted({min(n - 2, max(0, round(n * j / k) - 1)) for j in range(1, k)})
    phases, start = [], 0
    for cut in cuts + [n - 1]:
        part = ids[start:cut + 1]
        if part:
            phases.append({"node_ids": part})
        start = cut + 1
    return phases


# ---------- Labels and flowchart ----------

def short_date(node):
    a, b = parse_date(node["start"]), parse_date(node["end"])
    if a.date() == b.date():
        return a.strftime("%b %d")
    return f"{a.strftime('%b %d')} - {b.strftime('%b %d')}"


def exact_time(node, year=True):
    """Exact date and time of the LAST commit in this step (UTC), never a range."""
    d = parse_date(node["end"])
    return f"{d:%b %d, %Y}, {d:%H:%M} UTC" if year else f"{d:%b %d}, {d:%H:%M} UTC"


def node_title(node, explain=None):
    e = (explain or {}).get(node["id"])
    if e and e.get("title"):
        return e["title"]
    first = node["commits"][0]["title"]
    more = len(node["commits"]) - 1
    return first if more == 0 else f"{first} (+{more} more)"


def _h(s):
    """Escape text for a Graphviz HTML-like label."""
    return html.escape(str(s), quote=True)


def _wrap(text, width=28, lines=3):
    parts = textwrap.wrap(text, width) or [""]
    if len(parts) > lines:
        parts = parts[:lines]
        parts[-1] = parts[-1][:width - 3].rstrip() + "..."
    return parts


def _colors(stats):
    """(light, strong, border) colors: green = added, red = deleted, blue = changed."""
    if stats["files"] and stats["removed"] * 2 >= stats["files"]:
        return RED
    if stats["added"]:
        return GREEN
    return BLUE


def _html_label(node, explain):
    s = node["stats"]
    num = int(node["id"][1:]) + 1
    tail = f"{s['files']} file{'' if s['files'] == 1 else 's'} | +{s['add']} / -{s['del']}"
    if len(node["commits"]) > 1:
        tail = f"{len(node['commits'])} commits | " + tail
    head = (f'<FONT POINT-SIZE="9" COLOR="#475569"><B>STEP {num}</B>'
            f' | {_h(exact_time(node).upper())}</FONT>')
    title = "<BR/>".join(f"<B>{_h(line)}</B>" for line in _wrap(node_title(node, explain)))
    meta = f'<FONT POINT-SIZE="9" COLOR="#334155">{_h(tail)}</FONT>'
    return f"<{head}<BR/>{title}<BR/>{meta}>"


def _phase_label(index, name):
    top = f'<FONT POINT-SIZE="9" COLOR="#cbd5e1"><B>PHASE {index + 1}</B></FONT>'
    if not name:
        return f"<{top}>"
    lines = "<BR/>".join(
        f'<FONT COLOR="#ffffff"><B>{_h(x)}</B></FONT>' for x in _wrap(name, 26, 2)
    )
    return f"<{top}<BR/>{lines}>"


def make_dot(nodes, phases, explain=None, names=None):
    """Graphviz text for the flowchart: one box per step, arrows first -> last.
    Each phase gets its own header box inside the flow, so no arrow crosses a title."""
    by_id = {n["id"]: n for n in nodes}
    out = [
        "digraph G {",
        'rankdir=TB; bgcolor="transparent"; nodesep=0.35; ranksep=0.5; pad=0.2;',
        'node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=11, '
        'fontcolor="#1f2937", margin="0.18,0.10", penwidth=1.4];',
        'edge [color="#94a3b8", penwidth=1.8, arrowsize=0.9, arrowhead=vee];',
    ]

    def node_line(nid):
        n = by_id[nid]
        light, strong, border = _colors(n["stats"])
        return (f'{nid} [label={_html_label(n, explain)}, fillcolor="{light}:{strong}", '
                f'gradientangle=90, color="{border}"];')

    chain = []
    if len(phases) <= 1:
        out += [node_line(n["id"]) for n in nodes]
        chain = [n["id"] for n in nodes]
    else:
        for pi, ph in enumerate(phases):
            name = names[pi] if names and pi < len(names) and names[pi] else ""
            hid = f"ph{pi}"
            out.append(
                f'subgraph cluster_{pi} {{ style="rounded,filled"; color="#e2e8f0"; '
                f'fillcolor="{CLUSTER_COLORS[pi % len(CLUSTER_COLORS)]}"; margin=16;'
            )
            out.append(
                f'{hid} [label={_phase_label(pi, name)}, fillcolor="#1e293b:#334155", '
                f'gradientangle=90, color="#0f172a", penwidth=1];'
            )
            out += [node_line(nid) for nid in ph["node_ids"]]
            out.append("}")
            chain += [hid] + ph["node_ids"]
    out += [f"{a} -> {b};" for a, b in zip(chain, chain[1:])]
    out.append("}")
    return "\n".join(out)


# ---------- Plain-Python facts (no AI, so always exact) ----------

def file_table(commits):
    """One row per file: when created, how often changed, deleted or not."""
    first_day = commits[0]["date"][:10] if commits else ""
    info = {}
    for c in sorted(commits, key=lambda c: c["date"]):  # oldest first
        for f in c["files"]:
            if f["status"] == "renamed" and f.get("prev") and f["prev"] in info:
                info[f["prev"]]["Status"] = f"renamed to {f['name']}"
            rec = info.setdefault(f["name"], {
                "File": f["name"],
                "Created": c["date"][:10] if f["status"] == "added" else f"before {first_day}",
                "Last changed": c["date"][:10],
                "Times changed": 0,
                "Lines added": 0,
                "Lines removed": 0,
                "Status": "exists",
            })
            rec["Times changed"] += 1
            rec["Lines added"] += f["add"]
            rec["Lines removed"] += f["del"]
            rec["Last changed"] = c["date"][:10]
            if f["status"] == "removed":
                rec["Status"] = "deleted"
            elif f["status"] in ("added", "modified"):
                rec["Status"] = "exists"
    return sorted(info.values(), key=lambda r: (-r["Times changed"], r["File"]))


def contributors(commits):
    return Counter(c["author"] for c in commits).most_common()


def overview_text(nodes, phases, explain=None, names=None):
    """Compact timeline handed to the AI as context for every question."""
    by_id = {n["id"]: n for n in nodes}
    lines = []
    for pi, ph in enumerate(phases):
        name = names[pi] if names and pi < len(names) and names[pi] else ""
        lines.append(f"Phase {pi + 1}" + (f": {name}" if name else ""))
        for nid in ph["node_ids"]:
            n = by_id[nid]
            shas = ", ".join(c["short"] for c in n["commits"])
            lines.append(f"  - {exact_time(n)}: {node_title(n, explain)} (commits {shas})")
    return "\n".join(lines)
