# CourseChat

An exam-prep app for university courses. Upload your notes, set an exam date, and get a short daily session of practice questions aimed at what you are weakest on. Every question and answer links back to the page it came from.

Built with FastAPI, React, LangGraph, LangChain and PostgreSQL (pgvector).

![Today: what to study next, with a reason for each section](docs/today.png)

## Why

General chatbots explain course topics with outside definitions and methods that differ from what the course teaches. CourseChat works only from the notes you upload. And because chatting is not the same as studying, it is built around practice testing and spaced review.

## What it does

- **Today** recommends what to study, with a reason for each section: due for review, weak, covered but untested, or marked by you.
- **Practice questions** are written from your notes and checked before you see them. Reviews are spaced with FSRS.
- **Study coach** turns "I have a midterm on Friday and an hour a day" into a plan you can edit and approve.
- **Chat** answers from your notes and opens the cited page.
- **Highlights and comments** mark parts of a page as important, confusing or not on the exam. They steer recommendations, new questions and chat.

![A practice question with the supporting quote highlighted on its page](docs/practice.png)

## How it works

### Study coach (LangGraph)

```
gather -> advise -> check -> approve -> apply
            ^         |         |
            |--problems         |
gather <--------- changes wanted
```

- **Advise** is the only agent. It chooses what to look up, with tools that can only read, and at most 6 model calls per draft.
- **Check** is plain code. It ignores coverage changes that don't quote the student's own words, and sends back plans with unknown sections, days after the exam or excluded material, at most twice.
- **Approve** pauses the graph until you accept some of the changes, ask for others or discard them. Its state is saved in Postgres, so this can be days later.
- **Apply** saves only what you accepted.

![A suggested plan, with a checkbox for each change](docs/coach.png)

### Question checks

1. Code checks the format, and that the supporting quote is on the cited page.
2. A second model call answers the question without seeing the answer. It must pick that option and no other.
3. A third looks for an example that proves the answer wrong.

Questions that fail are redrafted once, then dropped. These steps always run in the same order, so they are plain Python and not a graph.

The third step was added after a trial with the real model, where a false answer got past the first two. In a small test it rejected both of two wrong answers in 6 of 6 runs, and none of three good ones. The overall error rate has not been measured.

### Hybrid search

Search by meaning (pgvector) misses exact names such as a lemma's, so it runs alongside Postgres full-text search, and the two are merged with reciprocal rank fusion.

| Search | Right page in top 6, 25 held-back questions |
|---|---|
| Meaning only | 20 |
| Keywords only | 19 |
| Hybrid | **23** |

Measured on 2026-12-24 with 309 passages from one PDF. Exact cosine similarity stood in for pgvector. The questions were drafted by a model reading the notes, and 25 is a small sample, so treat this as encouraging rather than proven. `python eval.py "course name"` runs the comparison on your own database.

### Accounts and background work

- **Accounts:** Supabase Auth signs users in, and the API checks each token.
- **Separation:** every course has an owner, and someone else's course is a 404. The tests try every route as another user. Row-level security closes the tables to Supabase's public API.
- **Slow tasks:** a separate worker reads PDFs and writes questions, from a job queue in Postgres.
- **Limits:** upload size, pages, courses and daily use per user, set in `api/settings.py`.
- **Your data:** `GET /me/export` returns it and `DELETE /me` removes it, including PDFs and the sign-in.

## Try it

Sample mode runs the real app on invented notes, with simple stand-ins for the model and sign-in. It needs no accounts or keys. You need Python 3.11 or later and Node 24.

```bash
git clone https://github.com/RyanTandean/CourseChat.git
cd CourseChat/coursenotes-rag
pip install -r requirements-api.txt
python dev_server.py
```

In a second terminal, from the `CourseChat` folder:

```bash
cd web
npm install
npm run dev
```

Open http://localhost:5173 and sign in with any email and password. `dev_server.py` is for your own computer only.

## Status

The app runs locally and is not hosted yet. The coach and question builder have been tried with the real model on the sample course.

- There are no migrations. Tables are created on first use, so a later change to one needs a manual update.
- Groq has retired the default vision model. Set `VISION_MODEL_NAME`, or leave "Read equations and diagrams in images" off when uploading.

`coursenotes-rag/app.py` is the first version, a Streamlit chat app. It has no accounts, so set `DEMO_MODE=true` if you put it online, which hides uploading, deleting and the study screens.

## Stack

| Part | Uses |
|---|---|
| Web app | React 19, TypeScript, Vite, TanStack Query, KaTeX |
| API and worker | FastAPI, SQLAlchemy |
| Data | PostgreSQL with pgvector, Supabase Auth and Storage |
| Agents | LangGraph, LangChain |
| Model | `openai/gpt-oss-120b` on Groq |
| Embeddings | `all-MiniLM-L6-v2`, run locally |
| PDFs | PyMuPDF, `pymupdf4llm` |
| Spaced review | FSRS |

```
coursenotes-rag/
├── api/              # HTTP API: routes, sign-in, database, worker, coach runs
├── rag/
│   ├── ingest.py     # Reads PDFs into passages and embeddings
│   ├── retriever.py  # Hybrid search and the chat agent
│   └── study/        # Coach graph, question checks, grading, scheduling, recommendations
├── tests/
├── eval.py           # Compares the search methods
└── dev_server.py     # Sample mode
web/                  # React app
```

## Run it with real accounts

1. In a Supabase project, run `create extension if not exists vector;` in the SQL editor and create a private storage bucket named `course-pdfs`. The project must use signing keys (ES256 or RS256), not the legacy shared secret.
2. Copy `coursenotes-rag/.env.example` to `coursenotes-rag/.env` and `web/.env.example` to `web/.env.local`, and fill them in.
3. Start the API and worker from `coursenotes-rag`, each in its own terminal:

```bash
uvicorn api.main:app
python -m api.worker
```

4. Start the web app with `npm run dev`, or build it with `npm run build`.

http://localhost:8000/docs lists the API's routes.

## Tests

```bash
cd coursenotes-rag && pip install -r requirements-dev.txt && pytest
cd ../web && npm test
```

They use fakes, so they need no accounts or keys. The database tests use SQLite unless `TEST_DATABASE_URL` points to an empty local Postgres database, which they will wipe. GitHub Actions runs both.

## Learning Highlights

**Retrieval-Augmented Generation**
RAG outperforms pure LLM generation for domain-specific knowledge by constraining the model to retrieved context, reducing hallucination and making answers verifiable. Key engineering decisions: chunk size (larger = more context per chunk, noisier retrieval), overlap (more overlap = better cross-boundary coherence), and k (more chunks = more coverage, higher token cost).
Sliding window conversation history caps context to the last 10 message pairs to prevent token limit degradation over long sessions, trading full recall for stable inference cost.

**Tool-based vs middleware retrieval**
Two approaches to RAG with LangChain agents: always-retrieve middleware (intercepts every LLM call and injects context regardless of query type) vs tool-based retrieval (agent decides when to invoke the retrieval tool based on the query). Middleware is simpler but wastes tokens on greetings and follow-ups that don't need retrieval. Tool-based is more natural — the agent reasons about whether the question warrants a vector store lookup. The tradeoff is an extra reasoning step and occasional missed retrieval on ambiguous queries.

**Vector databases and embeddings**
Embeddings transform unstructured text into dense vector representations where semantic similarity translates into geometric proximity in a high-dimensional space. During runtime, user queries are embedded using the same `all-MiniLM-L6-v2` model and a cosine similarity nearest-neighbor search is performed against Supabase pgvector. Migrating from local ChromaDB to pgvector highlighted the difference between SQLAlchemy-based connection strings (`postgresql+psycopg://`) and raw psycopg connection strings (`postgresql://`), and how connection pooling (port 6543) is required on managed cloud databases that restrict direct connections.

**Vision enrichment for math content**
Two separate vision-related features exist in the pipeline. At ingest time, `pymupdf4llm` skips embedded images and replaces them with placeholders — for math-heavy PDFs this means equations in images are invisible to the retriever. A vision model pass transcribes each image into LaTeX at ingest time, replacing placeholders with searchable text so equations end up in the vector store. At query time, a separate feature fetches the original PDF from Supabase Storage and renders the source page beside the answer, giving the user visual context alongside the text excerpt.

## License

See [LICENSE](LICENSE).
