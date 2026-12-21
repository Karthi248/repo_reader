"""RAG core: index commits + code changes + issues, search them (time-aware),
explain the story with Gemini, and answer questions only from what was found."""
import os
import re
import json
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

import numpy as np
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

EMBED_MODEL = "gemini-embedding-001"
CHAT_MODEL = "gemini-3.5-flash-lite"
DIMS = 768            # smaller vectors = faster and lighter
BATCH = 50            # chunks per embedding request
CACHE_DIR = ".cache"
CACHE_VERSION = 3
WINDOW_LIMIT = 25     # max items handed over for "last N days" questions
EXPLAIN_BATCH = 8     # story steps explained per Gemini request
MAX_TEXT = 2200       # max size of one chunk

_client = None


def client():
    global _client
    if _client is None:
        _client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
    return _client


# ---------- Embeddings (batches run in parallel) ----------

def _embed_batch(texts, task_type):
    """One embedding request, retried a few times (free tier can rate-limit)."""
    for attempt in range(4):
        try:
            res = client().models.embed_content(
                model=EMBED_MODEL,
                contents=texts,
                config=types.EmbedContentConfig(
                    task_type=task_type, output_dimensionality=DIMS
                ),
            )
            return [e.values for e in res.embeddings]
        except Exception:
            if attempt == 3:
                raise
            time.sleep(5 * 2 ** attempt)  # 5s, 10s, 20s


def embed(texts, task_type):
    """Return an (n, DIMS) float32 array of unit-length vectors."""
    batches = [texts[i:i + BATCH] for i in range(0, len(texts), BATCH)]
    if len(batches) > 1:
        with ThreadPoolExecutor(max_workers=4) as pool:
            parts = list(pool.map(lambda b: _embed_batch(b, task_type), batches))
    else:
        parts = [_embed_batch(batches[0], task_type)]
    arr = np.array([v for part in parts for v in part], dtype=np.float32)
    arr /= np.linalg.norm(arr, axis=1, keepdims=True) + 1e-9  # normalize
    return arr


# ---------- Chunks: what the search can find ----------

def build_chunks(commits, extra):
    """Every commit (message + files) and every file's code change becomes a chunk."""
    chunks = []
    for c in commits:
        when = f"{c['date'][:10]} at {c['date'][11:16]} UTC"
        files = ", ".join(
            f"{f['name']} ({f['status']}, +{f['add']}/-{f['del']})" for f in c["files"]
        )
        hidden = c["n_files"] - len(c["files"])
        if hidden > 0:
            files += f" and {hidden} more files"
        text = f"Commit {c['short']} by {c['author']}, committed on {when}\n{c['message']}"
        if files:
            text += f"\nFiles changed: {files}"
        chunks.append({
            "id": f"commit {c['short']}", "type": "commit", "title": c["title"],
            "text": text[:MAX_TEXT], "url": c["url"], "date": c["date"], "sha": c["short"],
        })
        for f in c["files"][:6]:
            if f["patch"]:
                chunks.append({
                    "id": f"{c['short']} / {f['name']}", "type": "diff",
                    "title": f"{f['name']} in: {c['title']}",
                    "text": (f"Code changes in {f['name']} ({f['status']}, +{f['add']}/-{f['del']}) "
                             f"from commit {c['short']} ({c['title']}), {when}:\n{f['patch']}")[:MAX_TEXT],
                    "url": c["url"], "date": c["date"], "sha": c["short"],
                })
    return chunks + list(extra)


# ---------- Cache (the same repo opens instantly next time) ----------

def _cache_paths(owner, repo):
    os.makedirs(CACHE_DIR, exist_ok=True)
    safe = "".join(ch if ch.isalnum() or ch in "-._" else "_" for ch in f"{owner}__{repo}")
    base = os.path.join(CACHE_DIR, safe.lower())
    return base + ".json", base + ".npy"


def load_cache(owner, repo):
    json_path, npy_path = _cache_paths(owner, repo)
    if not (os.path.exists(json_path) and os.path.exists(npy_path)):
        return None
    try:
        with open(json_path, encoding="utf-8") as f:
            state = json.load(f)
        vectors = np.load(npy_path)
    except Exception:
        return None
    if not isinstance(state, dict) or state.get("version") != CACHE_VERSION:
        return None  # a copy saved by an older version: reload it
    if len(state["chunks"]) != len(vectors):
        return None
    return state, vectors


def save_cache(owner, repo, state, vectors):
    json_path, npy_path = _cache_paths(owner, repo)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({**state, "version": CACHE_VERSION}, f)
    np.save(npy_path, vectors)


# ---------- Time understanding ----------

RECENT_RE = re.compile(r"\b(latest|last|newest|most recent|recent|recently|current)\b")
FIRST_RE = re.compile(r"\b(first|oldest|earliest|initial|original|beginning)\b")
WINDOW_RE = re.compile(r"\b(?:last|past|previous)\s+(\d+\s*)?(day|week|month)s?\b")
SHA_RE = re.compile(r"\b[0-9a-f]{6,40}\b")


def _parse(value):
    """ISO date string -> datetime, or None if missing/invalid."""
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None


def _cutoff(q, now):
    """For 'last 10 days', 'this week', 'today' ... return the start time."""
    m = WINDOW_RE.search(q)
    if m:
        n = int(m.group(1)) if m.group(1) else 1
        return now - timedelta(days=n * {"day": 1, "week": 7, "month": 30}[m.group(2)])
    midnight = now.replace(hour=0, minute=0, second=0, microsecond=0)
    if "today" in q:
        return midnight
    if "yesterday" in q:
        return midnight - timedelta(days=1)
    if "this week" in q:
        return now - timedelta(days=7)
    if "this month" in q:
        return now - timedelta(days=30)
    return None


def _dated(chunks, kinds):
    """[(datetime, index)] for chunks of these types, oldest first."""
    items = []
    for i, c in enumerate(chunks):
        d = _parse(c.get("date", ""))
        if d and c["type"] in kinds:
            items.append((d, i))
    return sorted(items)


def _mentioned(q, chunks):
    """Short commit ids typed in the question (like a1b2c3d)."""
    wanted = set()
    for tok in SHA_RE.findall(q):
        for c in chunks:
            if c.get("sha") and c["sha"].startswith(tok[:7]):
                wanted.add(c["sha"])
    return wanted


# ---------- Retrieval ----------

def search(query, chunks, vectors, k=10, now=None):
    """Return the chunks needed to answer: time-based picks + best text matches.
    Each returned chunk has a 'why' label saying how it was picked."""
    now = now or datetime.now(timezone.utc)
    q = query.lower()
    picked, seen = [], set()

    def add(label, indexes):
        for i in indexes:
            if i not in seen:
                seen.add(i)
                picked.append((label, i))

    commits = _dated(chunks, ("commit",))
    others = _dated(chunks, ("issue", "pr"))

    wanted = _mentioned(q, chunks)
    if wanted:
        add("The commit you asked about",
            [i for i, c in enumerate(chunks) if c.get("sha") in wanted])
        order = [i for _, i in commits]
        for pos, i in enumerate(order):
            if chunks[i].get("sha") in wanted and pos > 0:
                add("The commit just before it", [order[pos - 1]])

    cutoff = _cutoff(q, now)
    if cutoff:
        window = [(d, i) for d, i in sorted(commits + others) if d >= cutoff]
        add("In the requested time period (newest first)",
            [i for _, i in reversed(window)][:WINDOW_LIMIT])
    if RECENT_RE.search(q):
        add("Newest items (newest first)",
            [i for _, i in reversed(commits[-6:])] + [i for _, i in reversed(others[-4:])])
    if FIRST_RE.search(q):
        add("Oldest items in the loaded history (oldest first)",
            [i for _, i in commits[:3]] + [i for _, i in others[:2]])

    qvec = embed([query], "RETRIEVAL_QUERY")[0]
    scores = vectors @ qvec  # cosine similarity (all vectors are normalized)
    add("Most relevant items", [int(i) for i in np.argsort(-scores)[:k]])

    return [{**chunks[i], "why": label} for label, i in picked]


# ---------- Explaining the story (Gemini, runs while the chart is already shown) ----------

def _generate_json(prompt):
    """Ask Gemini for JSON; return the parsed list/dict, or None if it fails."""
    for attempt in range(3):
        try:
            res = client().models.generate_content(
                model=CHAT_MODEL,
                contents=prompt,
                config=types.GenerateContentConfig(response_mime_type="application/json"),
            )
            return json.loads((res.text or "").strip())
        except Exception:
            if attempt == 2:
                return None
            time.sleep(3 * (attempt + 1))


def _brief(node):
    lines = [f"STEP {node['id']} ({node['start'][:10]} to {node['end'][:10]}):"]
    for c in node["commits"]:
        lines.append(f"- commit {c['short']} by {c['author']}: {c['message'][:300]}")
        for f in c["files"][:6]:
            lines.append(f"  file {f['name']} ({f['status']}, +{f['add']}/-{f['del']})")
            if f["patch"]:
                lines.append("  code changes:\n" + f["patch"][:500])
    return "\n".join(lines)[:3500]


EXPLAIN_PROMPT = """You explain a GitHub repo's history to someone new to the repo.
Below are steps of the history (each is one or more commits with their code changes).
For EVERY step write:
- "title": at most 7 plain words saying what happened
- "explanation": 2 or 3 short sentences: what changed in the files/code and, only if the
  commit message gives a reason, why. Mention real file or function names.
- "why_stated": true only if a commit message states the reason, otherwise false.
Use ONLY the text below. Return a JSON list: [{"id": "n0", "title": "...", "explanation": "...", "why_stated": false}]

"""


def explain_nodes(nodes):
    """{node id: {title, explanation, why_stated}} - batches run in parallel."""
    batches = [nodes[i:i + EXPLAIN_BATCH] for i in range(0, len(nodes), EXPLAIN_BATCH)]

    def one(batch):
        data = _generate_json(EXPLAIN_PROMPT + "\n\n".join(_brief(n) for n in batch))
        return data if isinstance(data, list) else []

    out = {}
    with ThreadPoolExecutor(max_workers=3) as pool:
        for items in pool.map(one, batches):
            for it in items:
                if isinstance(it, dict) and it.get("id"):
                    out[str(it["id"])] = {
                        "title": str(it.get("title", ""))[:80],
                        "explanation": str(it.get("explanation", "")),
                        "why_stated": bool(it.get("why_stated", False)),
                    }
    return out


def name_phases(nodes, phases, explain):
    """A short name for each phase (list of strings, '' if unknown)."""
    by_id = {n["id"]: n for n in nodes}
    lines = []
    for i, ph in enumerate(phases, 1):
        titles = "; ".join(
            (explain.get(nid, {}).get("title") or by_id[nid]["commits"][0]["title"])
            for nid in ph["node_ids"]
        )
        lines.append(f"Phase {i}: {titles}")
    prompt = (
        f"Give each phase of a repo's history a short name (max 4 words). "
        f"Return a JSON list of exactly {len(phases)} strings.\n\n" + "\n".join(lines)
    )
    data = _generate_json(prompt)
    if isinstance(data, list) and len(data) == len(phases):
        return [str(x)[:40] for x in data]
    return [""] * len(phases)


def explain_story(nodes, phases):
    explain = explain_nodes(nodes)
    return explain, name_phases(nodes, phases, explain)


# ---------- Grounded, detailed answer ----------

SYSTEM = """You explain a GitHub repository's history to someone who is new to it.
You are given items (commits, code changes, issues, pull requests, README parts)
grouped in sections, plus an auto-generated timeline overview.

Rules:
1. Use ONLY the items provided (and the overview for context). Never use outside
   knowledge about the repo. If the overview and the items disagree, trust the items.
2. Be detailed and well organised. For questions about a change use these bold
   labels: **What changed** (file by file; quote at most 6 lines of code from the
   code changes in a fenced code block when it helps), **Why** (only if a commit
   message, issue or PR states the reason; otherwise write "Not stated in the repo."
   and, if the code makes it obvious, add "Likely reason (inferred): ..."),
   **Difference from the previous version**, **Impact and related commits**.
   Skip a label only if it does not apply.
3. Cite every claim with a markdown link using the item's name and link, for example
   [commit a1b2c3d](https://...) or [PR #12](https://...). Only use links that were
   given to you. Never invent hashes, file names, functions or numbers.
4. If the items do not contain the answer, say exactly: "I couldn't find that in the
   loaded repo history." Do not guess.
5. Every item shows its date and time in UTC. Today's date is given in the question.
   For latest, last, first, oldest or recent questions, use the sections "Newest items"
   and "Oldest items" (already sorted) or compare the dates yourself.
6. Only the recent part of a big repo (about 100 commits) is loaded. For "first" or
   "oldest", say "the oldest commit in the loaded history".
7. If a NOTE says nothing was found in a time period, tell the user plainly."""


def answer(question, hits, history, overview=""):
    """history = list of (speaker, text) for earlier turns."""
    now = datetime.now(timezone.utc)

    sections = []
    for label in dict.fromkeys(h.get("why", "Items") for h in hits):
        body = "\n\n".join(
            f"Item: {h['id']}\nLink: {h['url']}\n{h['text']}"
            for h in hits if h.get("why", "Items") == label
        )
        sections.append(f"## {label}\n{body}")

    note = ""
    cutoff = _cutoff(question.lower(), now)
    if cutoff and not any(h.get("why", "").startswith("In the requested") for h in hits):
        note = (f"NOTE: No commits, issues or PRs were found since "
                f"{cutoff:%Y-%m-%d %H:%M} UTC.\n\n")

    convo = "\n".join(f"{who}: {text}" for who, text in history[-6:])
    prompt = (
        f"Today is {now:%A, %d %B %Y, %H:%M} UTC.\n\n{note}"
        + (f"## Timeline overview (auto-generated)\n{overview}\n\n" if overview else "")
        + "\n\n".join(sections)
        + f"\n\nConversation so far:\n{convo or '(none)'}\n\nQuestion: {question}"
    )
    res = client().models.generate_content(
        model=CHAT_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(system_instruction=SYSTEM),
    )
    return res.text or "I couldn't generate an answer. Please try again."
