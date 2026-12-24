"""Sample mode: the real API with invented notes, for trying or building the web app.

    python dev_server.py

Needs no accounts or keys. Sign-in, storage, the model and PDF reading are simple
stand-ins, and everything is lost on exit. It accepts any password, so it only
listens on this computer. Never deploy it.
"""
import json
import os
import random
import re
import tempfile
import threading
import time
from datetime import date, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from uuid import NAMESPACE_DNS, uuid5

AUTH_PORT, API_PORT = 8001, 8000
AUTH_URL = f"http://127.0.0.1:{AUTH_PORT}"
# set before the app is imported, and never overridden by .env, so real accounts are not used
os.environ.update({
    "SUPABASE_URL": AUTH_URL, "SUPABASE_SERVICE_KEY": "sample", "GROQ_API_KEY": "sample",
    "SUPABASE_CONNECTION_STRING": "", "SUPABASE_DB_URL": "",
    "ALLOWED_ORIGINS": "http://localhost:5173,http://127.0.0.1:5173",
})

import fitz
import jwt
import uvicorn
from cryptography.hazmat.primitives.asymmetric import ec
from jwt.algorithms import ECAlgorithm
from sqlalchemy import create_engine, insert, select

from api import chat, db, main, worker
from rag.study import coach, grading, quiz, store
from rag.study.marks import is_excluded
from rag.study.sections import build_sections

SAMPLE_EMAIL = "sample@example.com"
PAGES = [
    ("Counting with sets", "The size of a set is the number of elements in it. If two sets are disjoint, the size of their union is the sum of their sizes. The size of a Cartesian product is the product of the sizes."),
    ("", "A list of a set is an ordering of its elements. A set with n elements has n! lists, because there are n choices for the first position, then n minus 1 for the second, and so on."),
    ("Bijections", "A bijection pairs every element of one set with exactly one element of another. Two finite sets have the same size exactly when there is a bijection between them."),
    ("Generating series", "A generating series records how many objects there are of each weight. The coefficient of x to the power n is the number of objects of weight n."),
    ("", "The Sum Lemma applies only when the two sets are disjoint. In that case the series of the union is the sum of the two series, because no object is counted twice."),
    ("The Product Lemma", "The Product Lemma says that the series of a Cartesian product is the product of the two series, as long as the weight of a pair is the sum of the weights of its parts."),
    ("Binary strings", "A binary string is a sequence of zeros and ones. There are 2 to the power n binary strings of length n, because each position has two choices."),
    ("Recurrences", "A recurrence gives each term of a sequence from earlier terms. Initial conditions are needed to fix the first few terms."),
]
QUESTIONS = {
    "Counting with sets": [
        ("multiple_choice", r"Let \(A\) and \(B\) be disjoint, with \(|A| = 4\) and \(|B| = 3\). What is \(|A \cup B|\)?", [r"\(7\)", r"\(12\)", r"\(4^3\)", r"\(1\)"], r"\(7\)", "The sets share no elements, so their sizes add.", 1, "the size of their union is the sum of their sizes"),
        ("multiple_choice", "How many lists does a set with 4 elements have?", [r"\(24\)", r"\(16\)", r"\(4\)", r"\(10\)"], r"\(24\)", r"There are \(4! = 4 \cdot 3 \cdot 2 \cdot 1 = 24\) orderings.", 2, "A set with n elements has n! lists"),
    ],
    "Bijections": [
        ("short_answer", "What does a bijection between two finite sets tell you about their sizes?", [], "The two sets have the same size.", "Every element is paired with exactly one element of the other set.", 3, "Two finite sets have the same size exactly when there is a bijection between them"),
    ],
    "Generating series": [
        ("multiple_choice", r"When is \(\Phi_{A \cup B}(x) = \Phi_A(x) + \Phi_B(x)\) guaranteed?", [r"When \(A \cap B = \emptyset\)", r"When \(|A| = |B|\)", "Always", r"When \(A \subseteq B\)"], r"When \(A \cap B = \emptyset\)", "If an object were in both sets, the sum would count it twice.", 5, "The Sum Lemma applies only when the two sets are disjoint"),
        ("multiple_choice", r"What does the coefficient of \(x^n\) in a generating series count?", [r"Objects of weight \(n\)", r"Objects of weight at most \(n\)", r"Sets of size \(n\)", r"The first \(n\) objects"], r"Objects of weight \(n\)", "That is the definition of the series.", 4, "The coefficient of x to the power n is the number of objects of weight n"),
    ],
}


# ── Stand-ins ────────────────────────────────────────────────────────────────

_key = ec.generate_private_key(ec.SECP256R1())
_jwks = {"keys": [{**json.loads(ECAlgorithm.to_jwk(_key.public_key())), "kid": "sample", "alg": "ES256", "use": "sig"}]}


def user_id(email: str) -> str:
    return str(uuid5(NAMESPACE_DNS, email.lower()))


def session(email: str) -> dict:
    expires = int(time.time()) + 3600
    user = {
        "id": user_id(email), "aud": "authenticated", "role": "authenticated", "email": email,
        "app_metadata": {}, "user_metadata": {}, "created_at": "2026-01-01T00:00:00Z",
    }
    token = jwt.encode(
        {"sub": user["id"], "aud": "authenticated", "iss": f"{AUTH_URL}/auth/v1", "exp": expires, "email": email},
        _key, "ES256", headers={"kid": "sample"},
    )
    return {"access_token": token, "token_type": "bearer", "expires_in": 3600,
            "expires_at": expires, "refresh_token": email, "user": user}


class Auth(BaseHTTPRequestHandler):
    """Enough of Supabase Auth for the web app to sign in. Any password works."""

    def _send(self, status: int, body=None):
        self.send_response(status)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "*, authorization")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, PUT, DELETE")
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        if body is not None:
            self.wfile.write(json.dumps(body).encode())

    def do_OPTIONS(self):
        self._send(200)

    def do_GET(self):
        self._send(200, _jwks) if self.path.endswith("jwks.json") else self._send(404, {})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or "{}")
        if "/token" in self.path or "/signup" in self.path:
            if body.get("password") == "wrong":  # lets the error message be tried
                self._send(400, {"code": 400, "error_code": "invalid_credentials", "msg": "Invalid login credentials"})
            else:
                email = body.get("email") or body.get("refresh_token") or SAMPLE_EMAIL
                welcome(email)
                self._send(200, session(email))
        else:
            self._send(200, {})

    def do_DELETE(self):
        self._send(200, {})

    def log_message(self, *args):
        pass


bucket = None
_welcomed, _welcoming = set(), threading.Lock()


def welcome(email: str) -> None:
    """Give each new account the sample course, except new@..., which starts empty."""
    with _welcoming:
        if email not in _welcomed and not email.startswith("new"):
            add_sample_course(email)
        _welcomed.add(email)


class Bucket(dict):
    def upload(self, path, file, file_options):
        self[path] = file

    def download(self, path):
        return self[path]

    def remove(self, paths):
        for path in paths:
            self.pop(path, None)


def read_pdf(path, collection_name, original_filename, use_vision=False, store_pdf=False):
    """Stores each page's text, with no embeddings."""
    with fitz.open(path) as pdf:
        titles = {page: title for _, title, page in reversed(pdf.get_toc())}
        rows = [(page.number + 1, " ".join(page.get_text().split())) for page in pdf]
    with store.engine().begin() as conn:
        known = conn.execute(select(store._collections.c.uuid).where(store._collections.c.name == collection_name)).scalar()
        if not known:
            conn.execute(insert(store._collections).values(uuid=collection_name, name=collection_name))
        for page, text in rows:
            conn.execute(insert(store._embeddings).values(
                id=f"{collection_name}/{original_filename}/{page}", collection_id=collection_name, document=text,
                cmetadata={"source": original_filename, "page": page, "section": titles.get(page, "")},
            ))


def sample_quiz(passages, existing, marks=()):
    """Fill-in-the-blank questions made from the notes' own sentences."""
    time.sleep(2)  # long enough to see the progress message
    asked = {q["quote"] for q in existing}
    words = sorted({w for p in passages for w in re.findall(r"[a-z]{6,}", p["text"])})
    made = []
    for p in passages:
        for sentence in re.split(r"(?<=\.)\s+", p["text"]):
            options = sorted(set(re.findall(r"[a-z]{6,}", sentence)), key=len)
            others = [w for w in words if w not in options]
            if sentence in asked or not options or len(others) < 3 or len(made) == 3:
                continue
            answer = options[-1]
            choices = [answer, *random.sample(others, 3)]
            random.shuffle(choices)
            made.append({
                "kind": "multiple_choice", "question": "Fill in the blank: " + re.sub(rf"\b{answer}\b", "_____", sentence, count=1),
                "options": choices, "answer": answer, "explanation": "This is the sentence from your notes.",
                "page": p["page"], "quote": sentence,
            })
    made = [q for q in made if not any(is_excluded(m["source"], q["page"], q["quote"], [m]) for m in marks)]
    return quiz.QuizResult(made, [])


def sample_grade(items, limit):
    def score(item):
        expected, given = (set(re.findall(r"[a-z]{4,}", item[k].lower())) for k in ("reference", "answer"))
        share = len(expected & given) / max(len(expected), 1)
        return (1.0, "That covers the main point.") if share >= 0.5 else (0.5, "You have part of it.") if share else (0.0, "This misses the main point.")
    return [score(i) for i in items]


def sample_answer(key, name, history, question):
    time.sleep(1)
    asked = set(re.findall(r"[a-z]{4,}", question.lower()))
    ranked = sorted(store.load_passages(key), key=lambda p: -len(asked & set(re.findall(r"[a-z]{4,}", p["text"].lower()))))
    if not ranked:
        return "There are no notes in this course yet.", []
    best = ranked[0]
    text = f"**Sample mode, no model is connected.** The closest page in your notes says:\n\n> {best['text']}\n\nMaths looks like this: \\(\\Phi_{{A \\cup B}}(x) = \\Phi_A(x) + \\Phi_B(x)\\)."
    return text, [{**{k: best[k] for k in ("source", "page", "section")}, "excerpt": best["text"][:300]}]


def sample_propose(key, facts, requests, previous, problems):
    """A simple plan made by code. The rest of the coach is real."""
    time.sleep(2)
    asked, today = " ".join(requests).lower(), date.today()
    names = [f"{today + timedelta(days=i):%A}".lower() for i in range(1, 8)]
    exam = next((today + timedelta(days=i) for i, name in enumerate(names, 1) if name in asked), None)
    last = exam or store.get_exam_date(key) or today + timedelta(days=7)
    wanted = [s for s in store.list_sections(key) if s["coverage"] != "excluded"]
    minutes = 15 if "short" in asked or "less" in asked else 25
    days = [{"day": str(today + timedelta(days=i)), "steps": [
        {"section_id": s["id"], "task": "read" if s["coverage"] == "not_yet" else "practise", "minutes": minutes}
        for s in (wanted[2 * i % len(wanted)], wanted[(2 * i + 1) % len(wanted)])
    ]} for i in range(min((last - today).days, 5))]
    counts = [q["section_id"] for q in store.list_questions(key)]
    bare = [s for s in wanted if s["coverage"] == "covered" and s["id"] not in counts][:2]
    return {
        "summary": "Sample mode, no model is connected. This plan goes through your sections in order, "
                   "and writes questions for those you covered but have none for.",
        "exam_date": str(exam) if exam else None, "days": days,
        "coverage": [{"section_id": s["id"], "coverage": "covered", "quote": "finished " + s["title"].lower()}
                     for s in wanted if s["coverage"] == "not_yet" and "finished " + s["title"].lower() in asked],
        "questions": [{"section_id": s["id"], "reason": "You covered this but have no questions on it."} for s in bare],
    }


# ── Sample data ──────────────────────────────────────────────────────────────

def sample_pdf() -> bytes:
    pdf, contents = fitz.open(), []
    for number, (title, text) in enumerate(PAGES, 1):
        page = pdf.new_page()
        if title:
            contents.append([1, title, number])
        page.insert_htmlbox(fitz.Rect(72, 72, 523, 700), f"<h2>{title or 'Continued'}</h2><p style='line-height:1.6'>{text}</p>")
        page.insert_text((290, 800), str(number))
    pdf.set_toc(contents)
    return pdf.tobytes()


def add_sample_course(email: str) -> None:
    owner, name, content = user_id(email), "sample-notes.pdf", sample_pdf()
    course = db.add_course(owner, "Combinatorics (sample)")["id"]
    document = db.add_document(owner, course, name, "sample", len(PAGES))
    bucket[db.storage_path(owner, document["id"])] = content
    key = db.course_key(course)
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, name)
        with open(path, "wb") as f:
            f.write(content)
        read_pdf(path, key, name)
    db.set_document_status(document["id"], "ready")
    store.add_sections(key, build_sections(store.load_passages(key)))
    store.set_exam_date(key, date.today() + timedelta(days=16))

    now = store.utcnow()
    sections = {s["title"]: s for s in store.list_sections(key)}
    for days, title in ((12, "Counting with sets"), (9, "Bijections"), (4, "Generating series"), (1, "The Product Lemma")):
        store.update_section(sections[title]["id"], now=now - timedelta(days=days), coverage="covered")
    for title, items in QUESTIONS.items():
        store.add_questions(sections[title]["id"], [
            dict(zip(("kind", "question", "options", "answer", "explanation", "page", "quote"), item)) for item in items
        ])
    store.add_annotation(key, name, 5, "confusing", "The Sum Lemma applies only when the two sets are disjoint.", 1,
                         "Why does it matter if they overlap?", now=now - timedelta(hours=2))
    for q in store.list_questions(key):
        if q["section_id"] == sections["Counting with sets"]["id"]:
            store.record_attempt(q["id"], q["answer"], 1, "", now=now - timedelta(days=6))
        elif q["kind"] == "short_answer":
            store.record_attempt(q["id"], "They overlap.", 0, "", now=now - timedelta(hours=30))


def run() -> None:
    global bucket
    folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
    engine = create_engine("sqlite:///" + os.path.join(folder.name, "sample.db").replace("\\", "/"))
    store.metadata.create_all(engine)
    store._langchain.create_all(engine)
    store._engine = engine

    bucket = Bucket()
    main.bucket = worker.bucket = lambda: bucket
    main.client = lambda: type("Client", (), {"auth": type("A", (), {"admin": type("B", (), {"delete_user": staticmethod(lambda user: None)})})})
    quiz.build_quiz, grading.grade_short, chat.answer = sample_quiz, sample_grade, sample_answer
    coach.propose = sample_propose
    # rag.ingest loads PyTorch, so stand in for the whole module
    import sys
    from types import ModuleType
    sys.modules["rag.ingest"] = ModuleType("rag.ingest")
    sys.modules["rag.ingest"].ingest_pdf = read_pdf

    threading.Thread(target=ThreadingHTTPServer(("127.0.0.1", AUTH_PORT), Auth).serve_forever, daemon=True).start()
    threading.Thread(target=worker.main, daemon=True).start()
    print(f"\nSample mode is ready. In the web app, sign in as {SAMPLE_EMAIL} with any password.\n"
          "Use new@example.com to see an empty account.\n")
    uvicorn.run(main.app, host="127.0.0.1", port=API_PORT, log_level="warning")


if __name__ == "__main__":
    run()
