"""Fetch a public GitHub repo's history FAST (requests run in parallel).
Returns every commit with its changed files and code changes, plus
issue / pull request / README chunks for the chat."""
import os
import re
from concurrent.futures import ThreadPoolExecutor

import requests

API = "https://api.github.com"
MAX_CHARS = 2000      # max size of an issue/README chunk
MAX_COMMITS = 100     # newest commits shown in the story
MAX_ISSUES = 200      # newest issues + PRs loaded
PATCH_CHARS = 1800    # code-change text kept per file
MAX_FILES = 12        # files kept per commit
WORKERS = 8           # parallel GitHub requests
NO_TOKEN_DETAILS = 40  # without a token GitHub allows only 60 requests/hour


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
        "User-Agent": "repo-story",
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


def _commit_detail(owner, repo, sha):
    """Changed files + code changes (diff text) of one commit, or None."""
    try:
        data = _get(f"/repos/{owner}/{repo}/commits/{sha}").json()
    except (GitHubError, requests.RequestException):
        return None
    files = []
    for f in data.get("files", [])[:MAX_FILES]:
        files.append({
            "name": f["filename"],
            "status": f.get("status", "modified"),
            "add": f.get("additions", 0),
            "del": f.get("deletions", 0),
            "prev": f.get("previous_filename", ""),
            "patch": (f.get("patch") or "")[:PATCH_CHARS],
        })
    stats = data.get("stats", {})
    return {
        "files": files,
        "n_files": len(data.get("files", [])),
        "add": stats.get("additions", 0),
        "del": stats.get("deletions", 0),
    }


def _issues_and_readme(owner, repo):
    """Issue, PR and README chunks for the chat (optional extras)."""
    chunks = []
    try:
        issues = _paged(f"/repos/{owner}/{repo}/issues", MAX_ISSUES, {"state": "all"})
    except GitHubError:
        issues = []
    for i in issues:
        is_pr = "pull_request" in i
        kind = "Pull request" if is_pr else "Issue"
        labels = ", ".join(label["name"] for label in i.get("labels", []))
        body = (i.get("body") or "").strip()
        who = (i.get("user") or {}).get("login", "unknown")
        header = (
            f"{kind} #{i['number']}: {i['title']} [{i['state']}] "
            f"opened by {who} on {_when(i['created_at'])}"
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


def load_repo(owner, repo):
    """-> {"commits": [oldest first], "extra": [chunks], "meta": {...}}"""
    raw = _paged(f"/repos/{owner}/{repo}/commits", MAX_COMMITS)
    if not raw:
        raise GitHubError("No commits found in this repo.")

    n_details = len(raw) if os.getenv("GITHUB_TOKEN") else min(len(raw), NO_TOKEN_DETAILS)
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        extra_job = pool.submit(_issues_and_readme, owner, repo)
        details = list(pool.map(
            lambda c: _commit_detail(owner, repo, c["sha"]), raw[:n_details]
        ))
        extra = extra_job.result()

    commits = []
    for i, c in enumerate(raw):
        info = c["commit"]
        iso = (info.get("committer") or info["author"])["date"]
        message = info["message"].strip()
        d = details[i] if i < len(details) else None
        commits.append({
            "sha": c["sha"],
            "short": c["sha"][:7],
            "title": message.splitlines()[0][:120] if message else c["sha"][:7],
            "message": message[:1500],
            "author": (c.get("author") or {}).get("login") or info["author"]["name"],
            "date": iso,
            "url": c["html_url"],
            "files": d["files"] if d else [],
            "n_files": d["n_files"] if d else 0,
            "add": d["add"] if d else 0,
            "del": d["del"] if d else 0,
            "has_details": d is not None,
        })
    commits.sort(key=lambda c: c["date"])  # oldest first, by real commit time
    meta = {
        "truncated": len(raw) >= MAX_COMMITS,
        "no_details": sum(1 for c in commits if not c["has_details"]),
    }
    return {"commits": commits, "extra": extra, "meta": meta}
