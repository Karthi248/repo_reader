import os
from collections import Counter

import streamlit as st
from dotenv import load_dotenv

import github_loader as gh
import rag

load_dotenv()

st.set_page_config(page_title="Repo History Chat", page_icon="🔎")
st.title("🔎 Repo History Chat")
st.caption(
    "Ask why and when things changed in any public GitHub repo. "
    "Every answer links to the exact commit, issue or PR."
)

if not os.getenv("GEMINI_API_KEY"):
    st.error("GEMINI_API_KEY is not set. Add it to .env (local) or to the Render environment variables.")
    st.stop()

ss = st.session_state
ss.setdefault("repo", None)
ss.setdefault("chunks", [])
ss.setdefault("vectors", None)
ss.setdefault("messages", [])  # each: {"role", "content", "sources"}


def show_sources(hits):
    if hits:
        with st.expander("Sources used"):
            for h in hits:
                title = h["title"].replace("[", "(").replace("]", ")")
                st.markdown(f"- [{h['id']}]({h['url']}) - {title}")


# ---------- Load a repo ----------
url = st.text_input("GitHub repo link", placeholder="https://github.com/owner/repo")
fresh = st.checkbox("Fetch fresh data (ignore the saved copy)")

if st.button("Load repo", type="primary"):
    if not url.strip():
        st.warning("Paste a repo link first.")
    else:
        try:
            owner, repo = gh.parse_repo(url)
            cached = None if fresh else rag.load_cache(owner, repo)
            if cached:
                chunks, vectors = cached
            else:
                with st.status("Loading repo history...", expanded=True) as status:
                    st.write("Fetching commits, issues and pull requests from GitHub...")
                    chunks = gh.load_repo(owner, repo)
                    if not chunks:
                        raise gh.GitHubError("No history found in this repo.")
                    st.write(f"Embedding {len(chunks)} items (this can take a minute)...")
                    bar = st.progress(0.0)
                    vectors = rag.embed(
                        [c["text"] for c in chunks], "RETRIEVAL_DOCUMENT", bar.progress
                    )
                    rag.save_cache(owner, repo, chunks, vectors)
                    status.update(label="Repo loaded", state="complete")
            ss.repo = f"{owner}/{repo}"
            ss.chunks, ss.vectors, ss.messages = chunks, vectors, []
        except gh.GitHubError as e:
            st.error(str(e))
        except Exception as e:
            st.error(f"Something went wrong: {e}")

# ---------- Chat ----------
if not ss.repo:
    st.info("Paste a repo link above and click **Load repo** to start.")
    st.stop()

counts = Counter(c["type"] for c in ss.chunks)
st.success(
    f"Loaded {ss.repo}: {counts['commit']} commits, {counts['issue']} issues, "
    f"{counts['pr']} pull requests."
)
if not ss.messages:
    st.caption('Try: "Why was the login code changed?" or "Who worked on the database part?"')

for m in ss.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m["role"] == "assistant":
            show_sources(m["sources"])

question = st.chat_input("Ask about this repo's history...")
if question:
    history = [
        ("User" if m["role"] == "user" else "Assistant", m["content"]) for m in ss.messages
    ]
    # Short follow-ups ("who wrote it?") are searched together with the last question
    search_text = question
    earlier = [m["content"] for m in ss.messages if m["role"] == "user"]
    if earlier and len(question.split()) < 6:
        search_text = earlier[-1] + " " + question

    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("Searching the repo history..."):
            try:
                hits = rag.search(search_text, ss.chunks, ss.vectors)
                reply = rag.answer(question, hits, history)
            except Exception as e:
                hits, reply = [], f"Something went wrong: {e}"
        st.markdown(reply)
        show_sources(hits)

    ss.messages.append({"role": "user", "content": question, "sources": []})
    ss.messages.append({"role": "assistant", "content": reply, "sources": hits})

with st.sidebar:
    if st.button("Clear chat"):
        ss.messages = []
        st.rerun()
