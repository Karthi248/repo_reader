# Repo History Chat

A RAG chatbot for GitHub repos. Paste a public repo link, then ask questions like
"Why was the login code changed?" Answers come only from the repo's own commits,
issues, pull requests and README, and each claim links to its source.

## How it works
1. `github_loader.py` fetches commits, issues, PRs and the README from the GitHub API and turns each into a text chunk.
2. `rag.py` embeds the chunks with Gemini (`gemini-embedding-001`) and caches them in `.cache/`.
3. For each question it finds the most similar chunks (cosine similarity), then asks `gemini-3.5-flash-lite` to answer only from them, with links.
4. `app.py` is the Streamlit chat page.

## Keys (never commit these)
- `GEMINI_API_KEY` (required): https://aistudio.google.com/apikey
- `GITHUB_TOKEN` (optional, recommended): GitHub > Settings > Developer settings > Personal access tokens. No scopes are needed for public repos. It raises the API limit from 60 to 5000 requests/hour.

## Run locally
```
pip install -r requirements.txt
copy .env.example .env      (Windows)   or   cp .env.example .env
# put your two keys in .env
streamlit run app.py
```

## Deploy on Render
1. Push all files to a GitHub repo (`.env` is ignored, so keys stay private).
2. Render > New > Web Service > connect that repo.
3. Build command: `pip install -r requirements.txt`
4. Start command: `streamlit run app.py --server.port $PORT --server.address 0.0.0.0 --server.headless true`
5. Environment > add `GEMINI_API_KEY` and `GITHUB_TOKEN`.
6. Deploy. On the free plan the first visit after idle takes about a minute, and the `.cache/` folder is cleared on restart (a repo is simply re-embedded when loaded).

If the build fails on Python version, add an environment variable `PYTHON_VERSION` = `3.12.3`.

## Time-aware search
Every commit, issue and PR is saved with its full date and time (UTC). Questions like "latest commit", "first commit", "last 10 days", "this week", "today" or "yesterday" are answered from the commits sorted by date, not just by similar wording.

## Limits
- Public repos only. Reads the latest ~300 commits and ~300 issues/PRs, not code diffs or comments.
- Answers are only as good as the commit messages and issues in the repo.
