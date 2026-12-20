"""Fetch the history of a public GitHub repo (commits, issues, PRs, README)
and turn each item into a small text chunk that can be embedded.
Every commit, issue and PR keeps its full date and time (UTC)."""
import os
import re
import requests

API = "https://api.github.com"
MAX_CHARS = 2000  # keep every chunk small enough to embed


class GitHubError(Exception):
    """A problem we can explain to the user in one sentence."""


def parse_repo(url: str):
    """'https://github.com/owner/repo' or 'owner/repo' -> (owner, repo)."""
    m = re.search(r"github\.com[/:]([^/\s]+)/([^/\s#?]+)", url.strip())
    if not m:
        m = re.fullmatch(r"\s*([\w.-]+)/([\w.-]+)\s*", url)
    if not m:
        raise GitHubError("Please enter a link like https://github.com/owner/repo")
    owner, repo = m.group(1), m.group(2)
    if repo.endswith(".git"):
        repo = repo[:-4]
    return owner, repo


def _headers(raw=False):
    headers = {
        "Accept": "application/vnd.github.raw+json" if raw else "application/vnd.github+json",
        "User-Agent": "repo-history-chat",
    }
    token = os.getenv("GITHUB_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def _get(path, params=None, raw=False):
    try:
        r = requests.get(f"{API}{path}", headers=_headers(raw), params=params, timeout=30)
    except requests.RequestException:
        raise GitHubError("Could not reach GitHub. Check the internet connection.")
    if r.status_code == 404:
        raise GitHubError("Repo not found. Is it public and spelled correctly?")
    if r.status_code == 409:
        raise GitHubError("This repo is empty (no commits yet).")
    if r.status_code == 401:
        raise GitHubError("The GITHUB_TOKEN is invalid or expired. Make a new one.")
    if r.status_code in (403, 429):
        raise GitHubError(
            "GitHub rate limit reached. Add a GITHUB_TOKEN, or try again in an hour."
        )
    r.raise_for_status()
    return r


def _paged(path, limit, extra=None):
    """Collect up to `limit` items from a paginated GitHub list endpoint."""
    items, page = [], 1
    while len(items) < limit:
        params = {"per_page": 100, "page": page, **(extra or {})}
        batch = _get(path, params).json()
        if not batch:
            break
        items.extend(batch)
        if len(batch) < 100:
            break
        page += 1
    return items[:limit]


def _when(iso):
    """'2026-12-19T10:15:00Z' -> '2026-12-19 at 10:15 UTC'"""
    return f"{iso[:10]} at {iso[11:16]} UTC"


def load_repo(owner, repo, max_commits=300, max_issues=300):
    """Return a list of chunks: {id, type, title, text, url, date}."""
    chunks = []

    # 1. Commits
    for c in _paged(f"/repos/{owner}/{repo}/commits", max_commits):
        sha = c["sha"][:7]
        info = c["commit"]
        author = (c.get("author") or {}).get("login") or info["author"]["name"]
        iso = (info.get("committer") or info["author"])["date"]
        message = info["message"].strip()
        chunks.append({
            "id": f"commit {sha}",
            "type": "commit",
            "title": message.splitlines()[0][:100] if message else sha,
            "text": f"Commit {sha} by {author}, committed on {_when(iso)}\n{message}"[:MAX_CHARS],
            "url": c["html_url"],
            "date": iso,
        })

    # 2. Issues and pull requests (GitHub returns both from this endpoint)
    for i in _paged(f"/repos/{owner}/{repo}/issues", max_issues, {"state": "all"}):
        is_pr = "pull_request" in i
        kind = "Pull request" if is_pr else "Issue"
        labels = ", ".join(label["name"] for label in i.get("labels", []))
        body = (i.get("body") or "").strip()
        header = (
            f"{kind} #{i['number']}: {i['title']} [{i['state']}] "
            f"opened by {i['user']['login']} on {_when(i['created_at'])}"
        )
        if i.get("closed_at"):
            header += f", closed on {_when(i['closed_at'])}"
        merged = (i.get("pull_request") or {}).get("merged_at")
        if merged:
            header += f", merged on {_when(merged)}"
        text = header + "\n" + (f"Labels: {labels}\n" if labels else "") + body
        chunks.append({
            "id": f"{'PR' if is_pr else 'issue'} #{i['number']}",
            "type": "pr" if is_pr else "issue",
            "title": i["title"][:100],
            "text": text[:MAX_CHARS],
            "url": i["html_url"],
            "date": i["created_at"],
        })

    # 3. README (split into pieces)
    try:
        readme = _get(f"/repos/{owner}/{repo}/readme", raw=True).text
    except GitHubError:
        readme = ""
    for n, start in enumerate(range(0, min(len(readme), 9000), 1500), 1):
        piece = readme[start:start + 1500].strip()
        if piece:
            chunks.append({
                "id": f"README part {n}",
                "type": "readme",
                "title": "README",
                "text": f"README of {owner}/{repo} (part {n})\n{piece}",
                "url": f"https://github.com/{owner}/{repo}#readme",
                "date": "",
            })

    return chunks
