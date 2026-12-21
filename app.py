import os
import time
from concurrent.futures import ThreadPoolExecutor

import streamlit as st
from dotenv import load_dotenv

import github_loader as gh
import rag
import story

load_dotenv()

st.set_page_config(page_title="Repo Story", page_icon="🗺️")
st.title("🗺️ Repo Story")
st.caption(
    "Paste a public GitHub repo to see how it grew, step by step, from the first "
    "commit to the last. Then ask anything about it."
)

if not os.getenv("GEMINI_API_KEY"):
    st.error("GEMINI_API_KEY is not set. Add it to .env (local) or to the Render environment variables.")
    st.stop()

ss = st.session_state
ss.setdefault("data", None)      # everything about the loaded repo
ss.setdefault("vectors", None)   # search index (None = chat not ready)
ss.setdefault("messages", [])    # each: {"role", "content", "sources"}


# ---------- Drawing helpers ----------

def animation_css():
    """Gentle motion: boxes fade in one after another, arrows flow, steps slide up."""
    stagger = "\n".join(
        f"g.node:nth-child({i}) {{ animation-delay: {i * 0.03:.2f}s; }}" for i in range(1, 91)
    )
    return f"""<style>
@keyframes cs-fade {{ from {{ opacity: 0; }} to {{ opacity: 1; }} }}
@keyframes cs-flow {{ to {{ stroke-dashoffset: -28; }} }}
@keyframes cs-rise {{ from {{ opacity: 0; transform: translateY(8px); }} to {{ opacity: 1; transform: none; }} }}
g.edge path {{ stroke-dasharray: 8 6; animation: cs-flow 1.4s linear infinite; }}
g.node {{ animation: cs-fade 0.7s ease both; }}
{stagger}
div[data-testid="stExpander"] {{ animation: cs-rise 0.45s ease both; }}
@media (prefers-reduced-motion: reduce) {{ g.edge path, g.node, div[data-testid="stExpander"] {{ animation: none; }} }}
</style>"""


def show_graph(dot):
    try:
        st.graphviz_chart(dot, width="stretch")
    except TypeError:  # older Streamlit versions have no width option
        st.graphviz_chart(dot)


def draw_story(box, d):
    """Flowchart + the step list. Called twice: instantly, then again with explanations."""
    nodes, phases, explain, names = d["nodes"], d["phases"], d["explain"], d["names"]
    by_id = {n["id"]: n for n in nodes}
    with box.container():
        st.caption(
            f"{len(d['commits'])} commits shown as {len(nodes)} steps, oldest to newest. "
            "Green = files added, red = files deleted, blue = files changed."
        )
        if d["meta"]["truncated"]:
            st.caption("Big repo: showing the latest 100 commits.")
        if d["meta"]["no_details"]:
            st.warning(
                f"File details are missing for {d['meta']['no_details']} commits "
                "(GitHub rate limit). Add a GITHUB_TOKEN to see everything."
            )
        show_graph(story.make_dot(nodes, phases, explain, names))
        if not explain:
            st.info("Explaining each step in plain English... it appears below in a few seconds.")
        for pi, ph in enumerate(phases):
            if len(phases) > 1:
                name = names[pi] if pi < len(names) and names[pi] else ""
                st.markdown(f"#### Phase {pi + 1}" + (f": {name}" if name else ""))
            for nid in ph["node_ids"]:
                n = by_id[nid]
                with st.expander(f"{story.exact_time(n, year=False)} · {story.node_title(n, explain)}"):
                    e = explain.get(nid)
                    if e and e["explanation"]:
                        st.write(e["explanation"])
                        if not e["why_stated"]:
                            st.caption("The commit message doesn't state a reason, so this only describes what the code changed.")
                    if len(n["commits"]) > 1:
                        st.caption(f"This step groups {len(n['commits'])} small commits from the same day. The time on the box is the last one.")
                    for c in n["commits"]:
                        st.markdown(
                            f"- [`{c['short']}`]({c['url']}) {c['title']} - {c['author']}, "
                            f"{c['date'][:10]} {c['date'][11:16]} UTC"
                        )
                    files = list(dict.fromkeys(f["name"] for c in n["commits"] for f in c["files"]))
                    if files:
                        st.caption("Files: " + ", ".join(files[:12]) + (" ..." if len(files) > 12 else ""))


def draw_files(box, d):
    with box.container():
        who = ", ".join(f"{a} ({k})" for a, k in story.contributors(d["commits"]))
        st.caption(f"Contributors: {who}")
        rows = story.file_table(d["commits"])
        if rows:
            st.dataframe(rows)
        else:
            st.info("No file details are available for this repo.")


def show_sources(hits):
    if hits:
        with st.expander("Sources used"):
            for h in hits:
                title = h["title"].replace("[", "(").replace("]", ")")
                st.markdown(f"- [{h['id']}]({h['url']}) - {title}")


# ---------- Load a repo ----------
st.markdown(animation_css(), unsafe_allow_html=True)
url = st.text_input("GitHub repo link", placeholder="https://github.com/owner/repo")
fresh = st.checkbox("Fetch fresh data (ignore the saved copy)")
pressed = st.button("Load repo", type="primary")

if pressed and not url.strip():
    st.warning("Paste a repo link first.")
    st.stop()
if not pressed and ss.data is None:
    st.info("Paste a repo link above and click **Load repo** to start.")
    st.stop()

tab_story, tab_files, tab_chat = st.tabs(["🗺️ Story", "📁 Files", "💬 Chat"])
story_box = tab_story.empty()
files_box = tab_files.empty()
drawn = False

if pressed:
    try:
        owner, repo = gh.parse_repo(url)
        cached = None if fresh else rag.load_cache(owner, repo)
        if cached:
            state, vectors = cached
            commits = state["commits"]
            nodes = story.build_nodes(commits)
            d = {
                "repo": f"{owner}/{repo}", "commits": commits, "nodes": nodes,
                "phases": story.split_phases(nodes), "explain": state["explain"],
                "names": state["names"], "meta": state["meta"], "chunks": state["chunks"],
            }
            ss.data, ss.vectors, ss.messages = d, vectors, []
        else:
            with st.status("Loading the repo...", expanded=True) as status:
                st.write("Reading commits and code changes from GitHub...")
                loaded = gh.load_repo(owner, repo)
                commits = loaded["commits"]
                nodes = story.build_nodes(commits)
                d = {
                    "repo": f"{owner}/{repo}", "commits": commits, "nodes": nodes,
                    "phases": story.split_phases(nodes), "explain": {}, "names": [],
                    "meta": loaded["meta"], "chunks": [],
                }
                # 1) Instant: the chart comes straight from GitHub data (no AI needed)
                draw_story(story_box, d)
                draw_files(files_box, d)
                drawn = True
                ss.data, ss.vectors, ss.messages = d, None, []

                # 2) In parallel: explain every step with Gemini + build the search index
                st.write("Explaining each step and indexing the history...")
                d["chunks"] = rag.build_chunks(commits, loaded["extra"])
                texts = [c["text"] for c in d["chunks"]]
                with ThreadPoolExecutor(max_workers=2) as pool:
                    f_vec = pool.submit(rag.embed, texts, "RETRIEVAL_DOCUMENT")
                    f_exp = pool.submit(rag.explain_story, nodes, d["phases"])
                    redrawn = False
                    while not (f_vec.done() and f_exp.done()):
                        if f_exp.done() and not redrawn:
                            try:
                                d["explain"], d["names"] = f_exp.result()
                            except Exception:
                                pass  # the chart still works without explanations
                            draw_story(story_box, d)
                            redrawn = True
                        time.sleep(0.3)
                    if not redrawn:
                        try:
                            d["explain"], d["names"] = f_exp.result()
                        except Exception:
                            pass
                        draw_story(story_box, d)
                    try:
                        vectors = f_vec.result()
                    except Exception as e:
                        vectors = None
                        st.error(f"The chat index could not be built: {e}")
                ss.vectors = vectors
                if vectors is not None and d["explain"]:
                    rag.save_cache(owner, repo, {
                        "commits": commits, "chunks": d["chunks"], "explain": d["explain"],
                        "names": d["names"], "meta": d["meta"],
                    }, vectors)
                status.update(label="Repo loaded", state="complete")
    except gh.GitHubError as e:
        st.error(str(e))
    except Exception as e:
        st.error(f"Something went wrong: {e}")

if ss.data is None:
    st.stop()
if not drawn:
    draw_story(story_box, ss.data)
    draw_files(files_box, ss.data)

# ---------- Chat ----------
with tab_chat:
    d = ss.data
    if ss.vectors is None:
        st.info("Chat is not available for this repo right now. Click Load repo to try again.")
    else:
        issues = sum(c["type"] == "issue" for c in d["chunks"])
        prs = sum(c["type"] == "pr" for c in d["chunks"])
        st.caption(f"{d['repo']}: {len(d['commits'])} commits, {issues} issues, {prs} pull requests indexed.")
        if not ss.messages:
            st.caption('Try: "Explain commit a1b2c3d", "What changed in style.css?" or "Why was the navbar changed?"')
        for m in ss.messages:
            with st.chat_message(m["role"]):
                st.markdown(m["content"])
                if m["role"] == "assistant":
                    show_sources(m["sources"])

        question = st.chat_input("Ask about this repo's history...")
        if question:
            history = [
                ("User" if m["role"] == "user" else "Assistant", m["content"])
                for m in ss.messages
            ]
            # Short follow-ups ("who wrote it?") are searched with the last question
            search_text = question
            earlier = [m["content"] for m in ss.messages if m["role"] == "user"]
            if earlier and len(question.split()) < 6:
                search_text = earlier[-1] + " " + question

            overview = story.overview_text(d["nodes"], d["phases"], d["explain"], d["names"])
            with st.chat_message("user"):
                st.markdown(question)
            with st.chat_message("assistant"):
                with st.spinner("Reading the repo history..."):
                    try:
                        hits = rag.search(search_text, d["chunks"], ss.vectors)
                        reply = rag.answer(question, hits, history, overview)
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
