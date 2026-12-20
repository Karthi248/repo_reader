"""The RAG part: embed chunks with Gemini, search them, answer only from hits."""
import os
import json
import time
import numpy as np
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

EMBED_MODEL = "gemini-embedding-001"
CHAT_MODEL = "gemini-2.5-flash"
DIMS = 768          # smaller vectors = faster and lighter
BATCH = 50          # chunks per embedding request
CACHE_DIR = ".cache"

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
        if len(chunks) == len(vectors):
            return chunks, vectors
    return None


def save_cache(owner, repo, chunks, vectors):
    json_path, npy_path = _cache_paths(owner, repo)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(chunks, f)
    np.save(npy_path, vectors)


# ---------- Retrieval ----------

def search(query, chunks, vectors, k=8):
    """Return the k chunks most similar to the question."""
    q = embed([query], "RETRIEVAL_QUERY")[0]
    scores = vectors @ q  # cosine similarity (all vectors are normalized)
    top = np.argsort(-scores)[:k]
    return [chunks[int(i)] for i in top]


# ---------- Grounded answer ----------

SYSTEM = """You answer questions about the history of a GitHub repository.
You are given numbered items (commits, issues, pull requests, README parts).

Rules:
1. Use ONLY the items provided. Never use outside knowledge about the repo.
2. Cite every claim with a markdown link using the item's name and link,
   for example [commit a1b2c3d](https://...) or [PR #12](https://...).
   Only use links that were given to you. Never invent hashes or numbers.
3. If the items do not contain the answer, say exactly: "I couldn't find that
   in the loaded repo history." Do not guess.
4. Keep answers short and clear."""


def answer(question, hits, history):
    """history = list of (speaker, text) for earlier turns."""
    context = "\n\n".join(
        f"Item: {h['id']}\nLink: {h['url']}\n{h['text']}" for h in hits
    )
    convo = "\n".join(f"{who}: {text}" for who, text in history[-6:])
    prompt = (
        f"Items:\n{context}\n\n"
        f"Conversation so far:\n{convo or '(none)'}\n\n"
        f"Question: {question}"
    )
    res = client().models.generate_content(
        model=CHAT_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(system_instruction=SYSTEM, temperature=0.0),
    )
    return res.text or "I couldn't generate an answer. Please try again."
