"""The RAG part: embed chunks with Gemini, search them, answer only from hits.
Search understands time: 'latest', 'first', 'last 10 days', 'today' ..."""
import os
import re
import json
import time
from datetime import datetime, timedelta, timezone

import numpy as np
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

EMBED_MODEL = "gemini-embedding-001"
CHAT_MODEL = "gemini-3.5-flash-lite"
DIMS = 768          # smaller vectors = faster and lighter
BATCH = 50          # chunks per embedding request
CACHE_DIR = ".cache"
WINDOW_LIMIT = 25   # max items handed over for "last N days" questions

_client = None


def client():
    global _client
    if _client is None:
        _client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
    return _client


# ---------- Embeddings ----------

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


def embed(texts, task_type, progress=None):
    """Return an (n, DIMS) float32 array of unit-length vectors."""
    vectors = []
    for i in range(0, len(texts), BATCH):
        vectors += _embed_batch(texts[i:i + BATCH], task_type)
        if progress:
            progress(min(i + BATCH, len(texts)) / len(texts))
    arr = np.array(vectors, dtype=np.float32)
    arr /= np.linalg.norm(arr, axis=1, keepdims=True) + 1e-9  # normalize
    return arr


# ---------- Cache (so the same repo loads instantly next time) ----------

def _cache_paths(owner, repo):
    os.makedirs(CACHE_DIR, exist_ok=True)
    safe = "".join(ch if ch.isalnum() or ch in "-._" else "_" for ch in f"{owner}__{repo}")
    base = os.path.join(CACHE_DIR, safe.lower())
    return base + ".json", base + ".npy"


def load_cache(owner, repo):
    json_path, npy_path = _cache_paths(owner, repo)
    if os.path.exists(json_path) and os.path.exists(npy_path):
        with open(json_path, encoding="utf-8") as f:
            chunks = json.load(f)
        vectors = np.load(npy_path)
        # A copy saved before dates were stored is out of date: reload it
        if any("date" not in c for c in chunks):
            return None
        if len(chunks) == len(vectors):
            return chunks, vectors
    return None


def save_cache(owner, repo, chunks, vectors):
    json_path, npy_path = _cache_paths(owner, repo)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(chunks, f)
    np.save(npy_path, vectors)


# ---------- Time understanding ----------

RECENT_RE = re.compile(r"\b(latest|last|newest|most recent|recent|recently|current)\b")
FIRST_RE = re.compile(r"\b(first|oldest|earliest|initial|original|beginning)\b")
WINDOW_RE = re.compile(r"\b(?:last|past|previous)\s+(\d+\s*)?(day|week|month)s?\b")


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


# ---------- Retrieval ----------

def search(query, chunks, vectors, k=8, now=None):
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


# ---------- Grounded answer ----------

SYSTEM = """You answer questions about the history of a GitHub repository.
You are given items (commits, issues, pull requests, README parts) grouped in sections.

Rules:
1. Use ONLY the items provided. Never use outside knowledge about the repo.
2. Cite every claim with a markdown link using the item's name and link,
   for example [commit a1b2c3d](https://...) or [PR #12](https://...).
   Only use links that were given to you. Never invent hashes or numbers.
3. If the items do not contain the answer, say exactly: "I couldn't find that
   in the loaded repo history." Do not guess.
4. Every item shows its date and time in UTC. Today's date is given in the
   question. For latest, last, first, oldest or recent questions, use the
   sections "Newest items" and "Oldest items" (already sorted) or compare the
   dates yourself. Give the date (and time if useful) in your answer.
5. Only the recent part of a very large repo (about 300 commits and 300
   issues/PRs) is loaded. For "first" or "oldest", say "the oldest commit in
   the loaded history".
6. If a NOTE says nothing was found in a time period, tell the user plainly.
7. Keep answers short and clear."""


def answer(question, hits, history):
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
        + "\n\n".join(sections)
        + f"\n\nConversation so far:\n{convo or '(none)'}\n\nQuestion: {question}"
    )
    res = client().models.generate_content(
        model=CHAT_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(system_instruction=SYSTEM),
    )
    return res.text or "I couldn't generate an answer. Please try again."
