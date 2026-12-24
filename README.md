# CourseChat | RAG Study Assistant

A retrieval-augmented generation (RAG) chatbot that answers questions grounded in your own course notes, with source highlighting so you can see exactly where every answer comes from.

Built with LangChain, Supabase pgvector, HuggingFace, Groq, and Streamlit.

**[Live demo →](https://coursechat-ryant.streamlit.app/)**

---

<img width="1901" height="880" alt="image" src="https://github.com/user-attachments/assets/ef3642b1-6b1b-44ac-9e16-397fa446e472" />

---

## Rationale

The primary driver behind this mini-project was an experimental deep-dive to understand the mechanics of LLMs, orchestration frameworks (LangChain), and Retrieval-Augmented Generation (RAG).

While models like GPT, Claude, and Gemini possess immense general knowledge, this breadth becomes a liability in structured academic environments. University courses sometimes introduce complex subjects by deliberately scoping down concepts and utilizing specific terminology that might not be reflective of terminology used in the real world.

When a student asks a general LLM for help with a specialized course concept, the model often pulls in external methodologies, advanced formulations, or conflicting definitions. Instead of helping, this extra "out-of-scope" data introduces noise, breaks the instructor's intended learning progression, and ultimately accelerates student confusion.

This experiment consists of a chatbot that enforces an absolute boundary on information retrieval by grounding the LLM strictly within the official course notes. This ensures that:

- The model only explains concepts using the specific definitions and boundaries established by the course curriculum
- Explanations are consistent with what students see on exams and assignments
- Hallucinations are minimized by restricting the context window strictly to lecture materials

---

## Features

- **PDF ingestion** — upload one or more PDFs per course (lecture notes, textbook chapters, problem sets)
- **Markdown-aware extraction** — uses `pymupdf4llm` to preserve tables, headers, and math notation as structured markdown rather than raw text
- **Vision enrichment** — Groq vision model describes embedded images and equations that text extraction skips, keeping math content searchable
- **Semantic chunking** — splits documents into overlapping chunks to preserve context across page boundaries
- **Local embeddings** — `all-MiniLM-L6-v2` via HuggingFace, runs entirely on CPU with no API cost
- **Supabase pgvector** — named collections per course, persisted in the cloud across sessions and deployments
- **Hybrid search** — combines search by meaning with Postgres full-text search, so exact names such as a lemma's are found too
- **Tool-based retrieval** — agent decides when to call the retrieval tool, avoiding retrieval on greetings and non-course questions
- **Sliding window history** — caps context sent to the agent at the last 10 message pairs to prevent token limit degradation over long sessions
- **Persistent conversation history** — per-course chat history saved to disk, survives browser close and app restart
- **Source highlighting** — every answer links back to the exact source chunk, with the original PDF page rendered inline
- **Multi-course support** — isolated pgvector collections per course; add, switch, and delete courses from the sidebar
- **Per-file management** — view and delete individual indexed files without removing the whole course

---

## Architecture

```
PDF upload (via Streamlit UI)
│
▼
pymupdf4llm (markdown extraction, page-by-page)
│
▼
Groq vision model (describes embedded images/equations)
│
▼
RecursiveCharacterTextSplitter (chunk_size=800, overlap=100)
│
▼
HuggingFace all-MiniLM-L6-v2 (local embeddings, free)
│
▼
Supabase pgvector (named collection per course, cloud-persisted)
    └── Supabase Storage (original PDFs, for page image rendering)
│
▼
User query
│
▼
LangChain create_agent + retrieve_context tool
│
├── agent decides to call retrieve_context
│   └── hybrid search: pgvector + full-text, merged by rank (k=6) → top chunks + metadata
│
└── Groq gpt-oss-120b (answer generation)
    │
    ▼
Streamlit chat UI + collapsible source panel (renders PDF page inline)
```

---

## Project Structure

```
coursenotes-rag/
├── app.py                  # Streamlit entrypoint, UI, session state
├── api/                    # HTTP API with accounts
│   ├── main.py             # Routes
│   ├── auth.py             # Checks Supabase sign-in tokens
│   ├── db.py               # Accounts' courses, files, jobs, chat and usage
│   ├── worker.py           # Reads PDFs and builds quizzes in the background
│   ├── chat.py             # Answers from one course's notes
│   ├── coach.py            # Runs the study coach and saves its place
│   └── settings.py         # Limits
├── rag/
│   ├── ingest.py           # PDF loading, vision enrichment, chunking, pgvector upsert
│   ├── retriever.py        # Agent setup, retrieve_context tool, build_chain()
│   ├── history.py          # Per-course conversation persistence + Supabase queries
│   ├── config.py           # Shared constants
│   ├── storage.py          # Supabase Storage client
│   └── study/              # Study loop
│       ├── quiz.py         # Builds questions and checks each one
│       ├── grading.py      # Grades answers
│       ├── coach.py        # Study coach graph (LangGraph)
│       ├── progress.py     # Mastery, recommendations and plan status
│       ├── schedule.py     # Spaced review (FSRS)
│       ├── sections.py     # Splits files into sections
│       ├── store.py        # Database tables and queries
│       ├── llm.py          # Model calls
│       └── views.py        # Today, practice and Plan screens
├── data/
│   ├── notes/              # Local PDF cache (gitignored, sourced from Supabase Storage)
│   └── conversations/      # Per-course chat history JSON files (gitignored)
├── .streamlit/
│   └── config.toml         # Light and dark colours, server settings
├── requirements.txt        # Pinned runtime dependencies
├── .env.example
└── README.md
```

---

## Stack

| Component      | Library                                      | Why                                                      |
| -------------- | -------------------------------------------- | -------------------------------------------------------- |
| PDF extraction | `pymupdf4llm`                                | Markdown output preserves tables, headers, math notation |
| Vision         | Groq, set by `VISION_MODEL_NAME`             | Describes embedded images and equations in PDFs          |
| Text splitting | `langchain` `RecursiveCharacterTextSplitter` | Overlap preserves context at chunk boundaries            |
| Embeddings     | `all-MiniLM-L6-v2` (HuggingFace)            | Free, local, no API key, good retrieval quality          |
| Vector store   | Supabase pgvector (`langchain-postgres`)     | Cloud-persisted, named collections per course            |
| PDF storage    | Supabase Storage                             | Survives container restarts on Streamlit Cloud           |
| LLM            | `openai/gpt-oss-120b` (Groq)                | Free tier, fast inference, strong instruction following  |
| Agent          | `langchain` `create_agent`                   | Tool-based retrieval with conditional calling            |
| Study coach    | `langgraph`                                  | Saved state, and a pause for the student's approval      |
| UI             | `streamlit`                                  | Chat primitives built in, fast to iterate                |

---

## Study loop

- **Plan:** set an exam date and mark which sections you have covered.
- **Today:** recommends what to study, with a reason for each section: due for review, weak, covered but untested, or marked by you.
- **Questions** are written from one section at a time. Code checks that each supporting quote is on the cited page, then a second model request answers the question without seeing the answer, and a third looks for an example that proves the answer wrong. Questions that fail are redrafted once, then dropped.
- **Grading:** multiple choice is graded by code and short answers by the model. "I disagree" overrules a grade, and "Bad question" removes a question.

The error rate of the generated questions has not been measured yet. Tables named `study_*` are created in your database on first use. There are no accounts, so use this for yourself only. `DEMO_MODE=true` hides it.

---

## Study coach

On the Plan screen, ask for something like "I have a midterm on Friday and an hour a day". It is a LangGraph graph:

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

How good the plans are has not been measured yet.

---

## Web app

A React app for the API, in `web/`: Today, practice, Plan, Chat and Notes. The cited page opens beside each answer with the quote highlighted. Select words on any page to mark them as important, confusing or not on the exam, with a comment. Marks steer recommendations and new questions, and chat sees the marks on pages it uses. It will replace the Streamlit app.

To try it with invented notes, without accounts or keys, run each of these in its own terminal:

```bash
cd coursenotes-rag
pip install -r requirements-api.txt
python dev_server.py
```

```bash
cd web
npm install
npm run dev
```

Then open http://localhost:5173 and sign in with any password. `dev_server.py` is for your own computer only.

To use real accounts, start the API and worker (below) and copy `web/.env.example` to `web/.env.local`. `npm test` runs the tests and `npm run build` makes the files to host.

---

## API

An HTTP API with accounts, used by the web app. The Streamlit app doesn't use it, and neither shows the other's courses.

- **Accounts:** Supabase Auth signs users in, and the API checks each token. The project must use signing keys (ES256 or RS256), not the legacy shared secret.
- **Separation:** every course has an owner, and someone else's course is a 404. `tests/test_api.py` tries every route as another user.
- **Slow tasks:** uploads and quizzes return a job to poll, and a separate worker runs them.
- **Limits:** upload size, pages, courses and daily use per user, set in `api/settings.py`.
- **Your data:** `GET /me/export` returns it and `DELETE /me` removes it, including PDFs and the sign-in.

Tables named `api_*` and LangGraph's `checkpoint*` tables are created on first use. There are no migrations yet, so a later change to a table needs a manual update.

```bash
docker compose up --build
```

Or, without Docker, run each of these in its own terminal:

```bash
pip install -r requirements-api.txt
uvicorn api.main:app
python -m api.worker
```

Then open http://localhost:8000/docs for the list of routes.

---

## Learning Highlights

**Retrieval-Augmented Generation**
RAG outperforms pure LLM generation for domain-specific knowledge by constraining the model to retrieved context, reducing hallucination and making answers verifiable. Key engineering decisions: chunk size (larger = more context per chunk, noisier retrieval), overlap (more overlap = better cross-boundary coherence), and k (more chunks = more coverage, higher token cost).
Sliding window conversation history caps context to the last 10 message pairs to prevent token limit degradation over long sessions, trading full recall for stable inference cost.

**Tool-based vs middleware retrieval**
Two approaches to RAG with LangChain agents: always-retrieve middleware (intercepts every LLM call and injects context regardless of query type) vs tool-based retrieval (agent decides when to invoke the retrieval tool based on the query). Middleware is simpler but wastes tokens on greetings and follow-ups that don't need retrieval. Tool-based is more natural — the agent reasons about whether the question warrants a vector store lookup. The tradeoff is an extra reasoning step and occasional missed retrieval on ambiguous queries.

**Vector databases and embeddings**
Embeddings transform unstructured text into dense vector representations where semantic similarity translates into geometric proximity in a high-dimensional space. During runtime, user queries are embedded using the same `all-MiniLM-L6-v2` model and a cosine similarity nearest-neighbor search is performed against Supabase pgvector. Migrating from local ChromaDB to pgvector highlighted the difference between SQLAlchemy-based connection strings (`postgresql+psycopg://`) and raw psycopg connection strings (`postgresql://`), and how connection pooling (port 6543) is required on managed cloud databases that restrict direct connections.

**Vision enrichment for math content**
Two separate vision-related features exist in the pipeline. At ingest time, `pymupdf4llm` skips embedded images and replaces them with placeholders — for math-heavy PDFs this means equations in images are invisible to the retriever. A vision model pass (`llama-4-scout`) transcribes each image into LaTeX at ingest time, replacing placeholders with searchable text so equations end up in the vector store. At query time, a separate feature fetches the original PDF from Supabase Storage and renders the specific source page as an image inline in the sources panel, giving the user visual context alongside the text excerpt.

---

## Getting Started

### 1. Environment Setup

```bash
git clone https://github.com/RyanTandean/CourseChat.git
cd coursenotes-rag
pip install -r requirements.txt
```

### 2. Configuration

Create a `.env` file with the following:

```
GROQ_API_KEY=your_groq_api_key
SUPABASE_CONNECTION_STRING=postgresql+psycopg://postgres.xxxx:password@aws-0-region.pooler.supabase.com:6543/postgres
SUPABASE_DB_URL=postgresql://postgres.xxxx:password@aws-0-region.pooler.supabase.com:6543/postgres
SUPABASE_URL=https://xxxx.supabase.co
SUPABASE_SERVICE_KEY=your_supabase_service_role_key
HF_TOKEN=your_huggingface_token
```

Model names have defaults in `rag/config.py`. To change one, set `GROQ_MODEL_NAME`, `VISION_MODEL_NAME` or `EMBEDDING_MODEL_NAME` in `.env`. The default vision model has been retired by Groq, so set `VISION_MODEL_NAME` or turn off "Read equations in images" when uploading.

Supabase setup: enable the `vector` extension in your project's SQL editor (`create extension if not exists vector;`), create a private storage bucket named `course-pdfs`. LangChain creates the embedding tables automatically on first ingest.

Set `DEMO_MODE=true` on a public deployment to hide upload and delete. There are no accounts yet, so every visitor shares the same courses.

### 3. Run the Application

```bash
streamlit run app.py
```

### Tests

The tests use fakes, so they need no accounts or API keys:

```bash
pip install -r requirements-dev.txt
pytest
```

The database tests use SQLite. To run them on Postgres, set `TEST_DATABASE_URL` to an empty local database, which they will wipe.

GitHub Actions runs them on every push and pull request.

### 4. CLI Demo

Terminal-based demo for exercising the model flow without the browser UI:

```bash
python test_cli.py
```

### 5. Evaluation

Checks whether search finds a page that answers each question, in a course that holds `Enumeration-1.pdf`:

```bash
python eval.py "course name"
```

| Search | Right page in top 6, 25 held-back questions |
|---|---|
| Meaning only | 20 |
| Keywords only | 19 |
| Hybrid | **23** |

Measured on 2026-12-24 with 309 passages from one PDF. Keyword search ran on Postgres, and exact cosine similarity stood in for pgvector. The questions were drafted by a model reading the notes, and 25 is a small sample, so treat this as encouraging rather than proven.

---

## Roadmap

- Cross-encoder reranking for improved answer quality
