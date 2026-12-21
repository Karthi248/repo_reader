# Repo Story

Paste a public GitHub repo link and see how it grew, step by step, from the first
commit to the last, as a flowchart. Then ask anything about it in the chat.

## What you get
- **Story tab:** a flowchart with one box per step, grouped into colored phases. Tiny commits made on the same day can share a box (about 70% as many boxes as commits when possible), but a box never mixes days, so its date is always the date of every commit inside it. Green = files added, red = files deleted, blue = files changed. Tap a box for the plain-English explanation, the commits and the files.
- **Files tab:** every file, when it was created, how often it changed, and whether it was deleted (plain Python, always exact).
- **Chat tab:** detailed answers (what changed file by file, why, difference from the previous commit) with links to the exact commits. Try "Explain commit a1b2c3d", "What changed in style.css?", "What happened in the last 10 days?".

## How it is fast
1. GitHub requests run in parallel, and the chart is built from GitHub data with no AI, so it appears in a few seconds.
2. Gemini then explains each step (batches in parallel) while you already look at the chart.
3. The history is embedded in parallel batches and cached in `.cache/`, so the same repo opens instantly next time.

## How the RAG works
Commits, their code changes (diffs per file), issues, PRs and the README are embedded with `gemini-embedding-001`. For each question the app finds the best matches (plus the newest/oldest commits, a time window, or the exact commit you named and the one before it), then asks `gemini-3.5-flash-lite` to answer only from those items, with links. If the answer is not in the history it says so. A reason ("why") is only given if a commit message, issue or PR states it; otherwise it says "not stated" and labels any guess as inferred.

## Files
- `app.py` - the Streamlit page
- `github_loader.py` - fast, parallel GitHub reader
- `story.py` - boxes, phases, flowchart and file table (no AI)
- `rag.py` - embeddings, search, explanations, answers

## Keys (never commit these)
- `GEMINI_API_KEY` (required): https://aistudio.google.com/apikey
- `GITHUB_TOKEN` (recommended): GitHub > Settings > Developer settings > Personal access tokens. No scopes needed for public repos. Without it GitHub allows only 60 requests/hour, so only 40 commits get code details.

## Run locally
```
pip install -r requirements.txt
streamlit run app.py
```
(put your keys in a `.env` file on your laptop only)

## Deploy on Render
1. Push the files to GitHub (never `.env`).
2. Render > New > Web Service > connect the repo.
3. Build command: `pip install -r requirements.txt`
4. Start command: `streamlit run app.py --server.port $PORT --server.address 0.0.0.0 --server.headless true`
5. Environment: add `GEMINI_API_KEY` and `GITHUB_TOKEN`.
6. On the free plan the first visit after idle takes about a minute, and `.cache/` is cleared on restart (the repo is simply loaded again).

If the build fails on the Python version, add the environment variable `PYTHON_VERSION` = `3.12.3`.

## Limits
- Public repos only. Shows the latest 100 commits; each commit keeps up to 12 files and shortened code changes.
- Very large diffs are shortened and binary files have no readable changes.
- Repo permissions and access settings are not public on GitHub, so only contributors and who changed what are shown.
- Counting questions ("how many commits in total?") are better answered from the Files tab and the chart header than from the chat.
