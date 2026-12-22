# 🗺️ Repo Reader

**See how a project was built, not just how it looks today.**

Paste a public GitHub repo link and Repo Reader shows its journey from the first commit to the latest one as a step-by-step flowchart. Then ask your doubts and get answers linked to the real commits.

🔗 **Live demo:** https://study-rag-h174.onrender.com/

<!-- To add screenshots: upload them to a "screenshots" folder, then remove this comment and the closing marker.
## Screenshots
![Flowchart](screenshots/flowchart.jpg)
![Chat](screenshots/chat.jpg)
![Files](screenshots/files.jpg)
-->

## Why I built this
When we open a repository, we usually see only the final code. I was curious to see the whole journey: what was added first, what was deleted, what changed and why. Repo Reader makes that visible.

## Features
- **Story tab:** a flowchart of the project's history, grouped into phases, with the exact date and time (UTC) of each step.
  - 🟢 Green: files added
  - 🔴 Red: files deleted
  - 🔵 Blue: files changed
- **Plain-English explanations** for every step. Small commits made on the same day may share a box, but a box never mixes days.
- **Files tab:** when each file was created, how often it changed, lines added and removed, and whether it was deleted.
- **Chat tab:** ask things like:
  - "What is the difference between the first and last version?"
  - "What changed in style.css?"
  - "Explain commit a1b2c3d" (use a real commit id)
  - "What happened in the last 10 days?"

## How it works
1. **Fetch:** commits, code changes, issues, pull requests and the README are read from the GitHub REST API, with parallel requests for speed.
2. **Draw:** the flowchart is built from this data without any AI, so it appears first.
3. **Explain:** Gemini writes a title and short explanation for each step.
4. **Index:** the history is split into chunks, turned into embeddings and cached.
5. **Retrieve and answer (RAG):** for each question, the closest matching chunks are found (along with date-based picks when you ask about first, latest or recent changes). Gemini answers only from them and links the commits.

## Tech stack
| Part | Tool |
|---|---|
| Web app | Python, Streamlit |
| Explanations and answers | Google Gemini (`gemini-3.5-flash-lite`) |
| Embeddings | `gemini-embedding-001` |
| Similarity search | NumPy (cosine similarity) |
| Repository data | GitHub REST API |
| Flowchart | Graphviz (drawn by Streamlit) |
| Hosting | Render |

## Project structure
```
app.py             Streamlit interface (Story, Files, Chat)
github_loader.py   Reads the repository from GitHub
story.py           Builds steps, phases, flowchart and file table
rag.py             Embeddings, search, explanations and answers
requirements.txt   Python libraries
```

## Run locally
1. Clone this repository and open the folder.
2. Install the libraries:
   ```
   pip install -r requirements.txt
   ```
3. Create a file named `.env`:
   ```
   GEMINI_API_KEY=your_gemini_key
   GITHUB_TOKEN=your_github_token
   ```
4. Start the app:
   ```
   streamlit run app.py
   ```

| Key | Needed? | Where to get it |
|---|---|---|
| `GEMINI_API_KEY` | Required | [Google AI Studio](https://aistudio.google.com/apikey) |
| `GITHUB_TOKEN` | Recommended | GitHub → Settings → Developer settings → Personal access tokens |

Never upload `.env` to GitHub.

## Deploy on Render
1. Create a **New Web Service** and connect this repository.
2. **Build command:** `pip install -r requirements.txt`
3. **Start command:**
   ```
   streamlit run app.py --server.port $PORT --server.address 0.0.0.0 --server.headless true
   ```
4. Add `GEMINI_API_KEY` and `GITHUB_TOKEN` under **Environment**.

## Limitations
- Works with public repositories only.
- Shows the latest 100 commits.
- Long code changes and READMEs are shortened, and very large commits show only some of their files.
- Without a GitHub token, code details are fetched for only 40 commits.
- A reason for a change is known only if a commit message, issue or pull request states it.
- AI answers can be wrong, so check the linked commits.
- On Render's free plan, the first visit can be slow and saved repo data is cleared on restart.

## Future improvements
- Private repository support
- Longer commit history
- Local time zone display
- Comparing any two commits from the screen

## Author
**Karthick K**
B.E. Computer Science and Engineering, Government College of Technology, Coimbatore
GitHub: [@Karthi248](https://github.com/Karthi248)
