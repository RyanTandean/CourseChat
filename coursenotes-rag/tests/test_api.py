"""The API with two accounts, Ann and Ben, on a real database.

Sign-in tokens are really signed and checked. Storage, the model and PDF reading are fakes.
"""
import time
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import MagicMock

import fitz
import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import ec
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient
from sqlalchemy import insert, select, text, update

from api import auth, chat, db, main, settings, worker
from database import fresh_engine
from rag import ingest
from rag.study import quiz, store
from rag.study.llm import LLMError

ANN = "11111111-1111-1111-1111-111111111111"
BEN = "22222222-2222-2222-2222-222222222222"
KEY = ec.generate_private_key(ec.SECP256R1())
ISSUER = "http://127.0.0.1:1/auth/v1"
TEXT = "The Sum Lemma applies only when the two sets are disjoint."


def token(user, key=KEY, algorithm="ES256", **changes):
    claims = {"sub": user, "aud": "authenticated", "iss": ISSUER, "exp": time.time() + 60, **changes}
    return jwt.encode({k: v for k, v in claims.items() if v is not None}, key, algorithm)


class Bucket(dict):
    """Fake file storage."""

    def upload(self, path, file, file_options):
        self[path] = file

    def download(self, path):
        return self[path]

    def remove(self, paths):
        for path in paths:
            self.pop(path, None)


@pytest.fixture
def files(monkeypatch):
    bucket = Bucket()
    monkeypatch.setattr(main, "bucket", lambda: bucket)
    monkeypatch.setattr(worker, "bucket", lambda: bucket)
    return bucket


@pytest.fixture
def client(monkeypatch, files):
    monkeypatch.setattr(store, "_engine", fresh_engine())
    monkeypatch.setattr(settings, "SUPABASE_URL", "http://127.0.0.1:1")
    monkeypatch.setattr(auth, "signing_key", lambda token: KEY.public_key())

    def fake_ingest(path, collection_name, original_filename, use_vision, store_pdf):
        assert not store_pdf
        with store.engine().begin() as conn:
            found = conn.execute(
                select(store._collections.c.uuid).where(store._collections.c.name == collection_name)
            ).scalar()
            if not found:
                conn.execute(insert(store._collections).values(uuid=collection_name, name=collection_name))
            conn.execute(insert(store._embeddings).values(
                id=f"{collection_name}/{original_filename}", collection_id=collection_name, document=TEXT,
                cmetadata={"source": original_filename, "page": 1, "section": "Sums"},
            ))

    monkeypatch.setattr(ingest, "ingest_pdf", fake_ingest)
    return TestClient(main.app)


def as_user(user):
    return {"Authorization": f"Bearer {token(user)}"}


def pdf(words=TEXT, pages=1, **options):
    doc = fitz.open()
    for _ in range(pages):
        doc.new_page().insert_text((72, 72), words)
    return doc.tobytes(**options)


def upload(client, user, course, name="notes.pdf", content=None):
    return client.post(f"/courses/{course}/documents", headers=as_user(user),
                       files={"file": (name, content or pdf(), "application/pdf")})


def add_course(client, user, name="MATH239"):
    return client.post("/courses", headers=as_user(user), json={"name": name}).json()["id"]


@pytest.fixture
def ann(client):
    """Ann's course with one of everything. Returns the ids."""
    course = add_course(client, ANN)
    added = upload(client, ANN, course).json()
    assert worker.run_next()
    key = db.course_key(course)
    [section] = store.list_sections(key)
    store.add_questions(section["id"], [{
        "kind": "multiple_choice", "question": "When?", "options": ["disjoint", "equal", "a", "b"],
        "answer": "disjoint", "explanation": "Counted once.", "page": 1, "quote": TEXT,
    }])
    [question] = store.list_questions(key)
    attempt = store.record_attempt(question["id"], "equal", 0, "")
    mark = store.add_annotation(key, "notes.pdf", 1, "confusing", "two sets", 7, "Why?")
    db.add_messages(ANN, course, "Hi", "Hello", [])
    return {
        "course_id": course, "document_id": added["document"]["id"], "job_id": added["job_id"],
        "section_id": section["id"], "question_id": question["id"], "attempt_id": attempt, "page": 1, "mark_id": mark,
    }


# ── Keeping accounts apart ──────────────────────────────────────────────────

ROUTES = [(m, r.path) for r in main.app.routes if isinstance(r, APIRoute) for m in r.methods]
BODIES = {
    "/courses": {"json": {"name": "x"}}, "/courses/{course_id}": {"json": {"name": "stolen"}},
    "/courses/{course_id}/sections/{section_id}": {"json": {"title": "stolen"}},
    "/courses/{course_id}/questions/{question_id}/attempts": {"json": {"response": "equal"}},
    "/courses/{course_id}/documents/{document_id}/marks": {"json": {"page": 1, "kind": "important"}},
    "/courses/{course_id}/marks/{mark_id}": {"json": {"kind": "important", "comment": "stolen"}},
    "/courses/{course_id}/coach": {"json": {"message": "hi"}},
    "/courses/{course_id}/coach/decision": {"json": {"accepted": ["days"]}},
    "/courses/{course_id}/chat": {"json": {"message": "hi"}},
    "/courses/{course_id}/documents": {"files": {"file": ("x.pdf", pdf("other"), "application/pdf")}},
}


def call(client, method, path, ids, user):
    body = BODIES.get(path, {}) if method in ("POST", "PATCH") else {}
    return client.request(method, path.format(**ids), headers=as_user(user) if user else {}, **body)


def snapshot():
    with store.engine().connect() as conn:
        return {t.name: conn.execute(select(t)).all()
                for t in [*store.metadata.sorted_tables, *store._langchain.sorted_tables]}


@pytest.mark.parametrize("method, path", [r for r in ROUTES if r[1] != "/health"])
def test_every_route_needs_sign_in(client, ann, method, path):
    before = snapshot()
    assert call(client, method, path, ann, None).status_code == 401
    assert snapshot() == before


COURSE_ROUTES = [r for r in ROUTES if "{course_id}" in r[1]]


@pytest.mark.parametrize("method, path", COURSE_ROUTES)
def test_other_users_courses_do_not_exist(client, ann, files, method, path):
    before, stored = snapshot(), dict(files)
    assert call(client, method, path, ann, BEN).status_code == 404
    assert snapshot() == before and files == stored


@pytest.mark.parametrize("method, path", [r for r in COURSE_ROUTES if r[1].count("{") > 1])
def test_other_users_items_cannot_be_reached_through_your_own_course(client, ann, files, method, path):
    ids = {**ann, "course_id": add_course(client, BEN)}
    before, stored = snapshot(), dict(files)
    assert call(client, method, path, ids, BEN).status_code == 404
    assert snapshot() == before and files == stored


def test_lists_and_exports_contain_only_your_own(client, ann):
    assert client.get("/courses", headers=as_user(BEN)).json() == []
    assert client.get("/me/export", headers=as_user(BEN)).json() == {"courses": []}
    [course] = client.get("/me/export", headers=as_user(ANN)).json()["courses"]
    assert all(len(course[k]) == n for k, n in
               {"documents": 1, "sections": 1, "marks": 1, "questions": 1, "attempts": 1, "messages": 2}.items())


def test_same_course_and_file_names_do_not_collide(client, ann, files):
    course = add_course(client, BEN)
    assert upload(client, BEN, course).status_code == 202
    worker.run_next()
    assert len(files) == 2
    client.delete(f"/courses/{course}", headers=as_user(BEN))
    assert len(files) == 1
    assert store.load_passages(db.course_key(ann["course_id"]))


def test_chat_searches_only_the_users_course(client, ann, monkeypatch):
    agent = MagicMock()
    agent.invoke.return_value = {"messages": [SimpleNamespace(type="ai", content="A sum.")]}
    asked = []
    monkeypatch.setattr(chat, "_agent", lambda key, name: asked.append((key, name)) or agent)
    reply = client.post(f"/courses/{ann['course_id']}/chat", headers=as_user(ANN), json={"message": "What?"})
    assert reply.json()["content"] == "A sum."
    assert asked == [(db.course_key(ann["course_id"]), "MATH239")]
    sent = agent.invoke.call_args.args[0]["messages"]
    assert [m["content"] for m in sent] == ["Hi", "Hello", "What?"]


# ── Sign-in ─────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("bad", [
    lambda: token(ANN, exp=time.time() - 60),
    lambda: token(ANN, exp=None),
    lambda: token(ANN, aud="anon"),
    lambda: token(ANN, iss="http://evil.example/auth/v1"),
    lambda: token("../" + ANN),
    lambda: token(ANN, key=ec.generate_private_key(ec.SECP256R1())),
    lambda: token(ANN, key="a-shared-secret-that-is-long-enough", algorithm="HS256"),
    lambda: token(ANN, key=None, algorithm="none"),
    lambda: "nonsense",
], ids=["expired", "no expiry", "audience", "issuer", "not an id", "other key", "shared secret",
        "unsigned", "nonsense"])
def test_bad_tokens_are_refused(client, bad):
    assert client.get("/courses", headers={"Authorization": f"Bearer {bad()}"}).status_code == 401


def test_sign_in_outage_is_not_reported_as_a_bad_token(client, monkeypatch):
    monkeypatch.setattr(auth, "signing_key", MagicMock(side_effect=jwt.PyJWKClientConnectionError("down")))
    assert client.get("/courses", headers=as_user(ANN)).status_code == 503


# ── Deleting ────────────────────────────────────────────────────────────────

def test_deleting_a_file_deletes_everything_from_it(client, ann, files):
    url = f"/courses/{ann['course_id']}/documents/{ann['document_id']}"
    assert client.delete(url, headers=as_user(ANN)).status_code == 204
    key = db.course_key(ann["course_id"])
    assert files == {}
    assert store.load_passages(key) == store.list_sections(key) == store.list_attempts(key) == store.list_annotations(key) == []


def test_deleting_an_account_leaves_nothing(client, ann, files, monkeypatch):
    supabase = MagicMock()
    monkeypatch.setattr(main, "client", lambda: supabase)
    assert client.delete("/me", headers=as_user(ANN)).status_code == 204
    assert files == {}
    assert not any(snapshot().values())
    supabase.auth.admin.delete_user.assert_called_once_with(ANN)


def test_failed_storage_delete_keeps_the_rows_so_it_can_be_retried(client, ann, files, monkeypatch):
    monkeypatch.setattr(files, "remove", MagicMock(side_effect=RuntimeError("down")), raising=False)
    before = snapshot()
    assert client.delete(f"/courses/{ann['course_id']}", headers=as_user(ANN)).status_code == 502
    assert snapshot() == before


# ── Uploads and jobs ────────────────────────────────────────────────────────

def status(client, course, job):
    return client.get(f"/courses/{course}/jobs/{job}", headers=as_user(ANN)).json()


def test_upload_is_read_in_the_background(client):
    course = add_course(client, ANN)
    added = upload(client, ANN, course).json()
    assert status(client, course, added["job_id"])["status"] == "queued"
    worker.run_next()
    assert status(client, course, added["job_id"])["status"] == "done"
    [document] = client.get(f"/courses/{course}/documents", headers=as_user(ANN)).json()
    assert document["status"] == "ready"
    image = client.get(f"/courses/{course}/documents/{document['id']}/pages/1", headers=as_user(ANN))
    assert image.content.startswith(b"\x89PNG")


@pytest.mark.parametrize("content, code", [
    (b"MZ not a pdf", 422), (b"%PDF-1.7 broken", 422),
    (pdf(pages=3), 422),
    (pdf(encryption=fitz.PDF_ENCRYPT_AES_256, user_pw="secret"), 422),
    (b"%PDF-" + b"0" * (3 * 1024 * 1024), 413),
], ids=["not a pdf", "broken", "too many pages", "password", "too big"])
def test_bad_uploads_are_refused(client, files, monkeypatch, content, code):
    monkeypatch.setattr(settings, "MAX_PAGES", 2)
    monkeypatch.setattr(settings, "MAX_UPLOAD_MB", 1)
    course = add_course(client, ANN)
    assert upload(client, ANN, course, content=content).status_code == code
    assert files == {}


def test_same_file_twice_is_refused(client, ann):
    assert upload(client, ANN, ann["course_id"]).status_code == 409
    assert upload(client, ANN, ann["course_id"], content=pdf("different")).status_code == 409


@pytest.mark.parametrize("name, clean", [
    ("../../etc/a.pdf", "a.pdf"), ("C:\\x\\b.pdf", "b.pdf"), ("a\x00b\n.pdf", "ab.pdf"), ("", "notes.pdf"),
])
def test_filenames_are_cleaned(name, clean):
    assert main._clean_filename(name) == clean


def test_failing_job_is_retried_then_reported(client, monkeypatch):
    monkeypatch.setattr(ingest, "ingest_pdf", MagicMock(side_effect=RuntimeError("password=hunter2")))
    course = add_course(client, ANN)
    job = upload(client, ANN, course).json()["job_id"]
    for expected in ("queued", "queued", "failed"):
        assert worker.run_next()
        assert status(client, course, job)["status"] == expected
    assert "hunter2" not in status(client, course, job)["error"]
    assert not worker.run_next()


def test_job_left_behind_by_a_stopped_worker_is_picked_up(client):
    course = add_course(client, ANN)
    upload(client, ANN, course)
    assert db.claim_job()
    assert db.claim_job() is None
    with store.engine().begin() as conn:
        conn.execute(update(db.jobs).values(started_at=store.utcnow() - db.STALE_AFTER - timedelta(minutes=1)))
    assert db.claim_job()["attempts"] == 2


def test_uploads_do_not_wait_behind_questions(client, ann):
    for kind in ("quiz", "quiz", "ingest"):
        db.add_job(ANN, ann["course_id"], kind, {})
    assert [db.claim_job()["kind"] for _ in range(3)] == ["ingest", "quiz", "quiz"]


def test_file_deleted_while_being_read_leaves_nothing(client, monkeypatch):
    course = add_course(client, ANN)
    document = upload(client, ANN, course).json()["document"]["id"]
    read = ingest.ingest_pdf

    def delete_midway(*args, **kwargs):
        read(*args, **kwargs)
        client.delete(f"/courses/{course}/documents/{document}", headers=as_user(ANN))
        read(*args, **kwargs)

    monkeypatch.setattr(ingest, "ingest_pdf", delete_midway)
    worker.run_next()
    assert store.load_passages(db.course_key(course)) == []


@pytest.mark.parametrize("quote, found", [
    ("the two sets are disjoint", True), ("**applies only when** the two _sets are disjoint_.", True),
    ("not on this page at all", False), ("", False),
])
def test_quote_is_highlighted_on_the_page(client, ann, quote, found):
    url = f"/courses/{ann['course_id']}/documents/{ann['document_id']}/pages/1"
    plain = client.get(url, headers=as_user(ANN)).content
    marked = client.get(url, headers=as_user(ANN), params={"quote": quote})
    assert marked.status_code == 200
    assert (marked.content != plain) is found


# ── Marks ───────────────────────────────────────────────────────────────────

def test_marking_a_page(client, ann):
    base, ann_ = f"/courses/{ann['course_id']}", as_user(ANN)
    url = f"{base}/documents/{ann['document_id']}/marks"
    new = {"page": 1, "quote": "are disjoint.", "position": 9, "kind": "important", "comment": " Key! "}
    added = client.post(url, headers=ann_, json=new).json()["id"]
    assert client.patch(f"{base}/marks/{added}", headers=ann_, json={"kind": "excluded", "comment": ""}).status_code == 204
    [old, mark] = client.get(f"{base}/marks", headers=ann_).json()
    assert (mark["quote"], mark["kind"], mark["comment"], mark["source"]) == ("are disjoint.", "excluded", "", "notes.pdf")
    assert client.delete(f"{base}/marks/{old['id']}", headers=ann_).status_code == 204
    assert len(client.get(f"{base}/marks", headers=ann_).json()) == 1


@pytest.mark.parametrize("change, code", [
    ({"page": 2}, 404), ({"kind": "boring"}, 422), ({"comment": "x" * 1001}, 422), ({"position": -1}, 422),
])
def test_bad_marks_are_refused(client, ann, change, code):
    url = f"/courses/{ann['course_id']}/documents/{ann['document_id']}/marks"
    assert client.post(url, headers=as_user(ANN), json={"page": 1, "kind": "important", **change}).status_code == code


@pytest.mark.parametrize("rotation", [0, 90, 180, 270])
def test_words_line_up_with_the_picture(client, rotation):
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Hello there")
    page.set_rotation(rotation)
    course = add_course(client, ANN)
    document = upload(client, ANN, course, content=doc.tobytes()).json()["document"]["id"]
    url = f"/courses/{course}/documents/{document}/pages/1"
    data = client.get(f"{url}/words", headers=as_user(ANN)).json()
    assert [w[0] for w in data["words"]] == ["Hello", "there"]
    picture = fitz.Pixmap(client.get(url, headers=as_user(ANN)).content)
    assert data["ratio"] == pytest.approx(picture.height / picture.width, abs=0.01)
    # every dark pixel must be inside one of the words' boxes
    boxes = [w[1:] for w in data["words"]]
    dark = [(x / picture.width, y / picture.height) for x in range(picture.width)
            for y in range(picture.height) if picture.pixel(x, y)[0] < 100]
    assert dark
    assert all(any(a - .005 <= x <= c + .005 and b - .005 <= y <= d + .005 for a, b, c, d in boxes) for x, y in dark)


def test_chat_sees_marks_on_the_pages_it_reads(client, ann, monkeypatch):
    from rag import retriever
    page = SimpleNamespace(metadata={"source": "notes.pdf", "page": 1}, page_content=TEXT)
    other = SimpleNamespace(metadata={"source": "notes.pdf", "page": 2}, page_content="Unmarked.")
    monkeypatch.setattr(retriever, "PGVector", lambda **_: SimpleNamespace(similarity_search=lambda q, k: [page, page, other]))
    monkeypatch.setattr(retriever, "ChatGroq", MagicMock())
    monkeypatch.setattr(retriever, "create_agent", lambda model, tools, system_prompt: tools)
    chat._agent.cache_clear()
    [search] = chat._agent(db.course_key(ann["course_id"]), "MATH239")
    text_, documents = search.func("sums")
    chat._agent.cache_clear()
    assert text_.count('confusing: "two sets" (comment: Why?)') == 1
    assert len(documents) == 2  # the repeated passage is sent once


# ── Studying ────────────────────────────────────────────────────────────────

def test_quiz_job(client, ann, monkeypatch):
    new = {"kind": "short_answer", "question": "Why?", "options": [], "answer": "So.",
           "explanation": "e", "page": 1, "quote": TEXT}
    monkeypatch.setattr(quiz, "build_quiz", lambda passages, existing, marks: quiz.QuizResult([new], ["bad"]))
    base = f"/courses/{ann['course_id']}"
    job = client.post(f"{base}/sections/{ann['section_id']}/quiz", headers=as_user(ANN)).json()["job_id"]
    worker.run_next()
    assert status(client, ann["course_id"], job)["result"] == {"added": 1, "dropped": ["bad"]}


def test_model_failure_is_reported_and_not_retried(client, ann, monkeypatch):
    monkeypatch.setattr(quiz, "build_quiz", MagicMock(side_effect=LLMError("The model is busy.")))
    url = f"/courses/{ann['course_id']}/sections/{ann['section_id']}/quiz"
    job = client.post(url, headers=as_user(ANN)).json()["job_id"]
    worker.run_next()
    assert status(client, ann["course_id"], job)["error"] == "The model is busy."
    assert not worker.run_next()


def test_study_session(client, ann):
    base, ann_ = f"/courses/{ann['course_id']}", as_user(ANN)
    client.patch(f"{base}/sections/{ann['section_id']}", headers=ann_, json={"coverage": "covered"})
    client.patch(base, headers=ann_, json={"exam_date": "2030-01-01"})
    plan = client.get(f"{base}/plan", headers=ann_).json()
    assert plan["covered"] == 1 and plan["exam_date"] == "2030-01-01"
    assert client.get(f"{base}/today", headers=ann_).json()["not_now"][0]["kind"] == "done_today"

    question = client.get(f"{base}/questions/{ann['question_id']}", headers=ann_).json()
    assert not {"answer", "explanation", "quote"} & set(question)
    url = f"{base}/questions/{ann['question_id']}/attempts"
    assert client.post(url, headers=ann_, json={"response": "made up"}).status_code == 422
    result = client.post(url, headers=ann_, json={"response": "disjoint"}).json()
    assert result["score"] == 1 and result["answer"] == "disjoint"

    assert client.post(f"{base}/attempts/{ann['attempt_id']}/overrule", headers=ann_).status_code == 409
    assert client.post(f"{base}/attempts/{result['id']}/overrule", headers=ann_).status_code == 204


def test_failed_chat_saves_nothing(client, ann, monkeypatch):
    monkeypatch.setattr(chat, "answer", MagicMock(side_effect=RuntimeError("quota")))
    url = f"/courses/{ann['course_id']}/chat"
    assert client.post(url, headers=as_user(ANN), json={"message": "What?"}).status_code == 502
    assert len(client.get(url, headers=as_user(ANN)).json()) == 2


# ── Limits ──────────────────────────────────────────────────────────────────

def test_daily_limit_is_per_user(client, ann, monkeypatch):
    monkeypatch.setitem(settings.DAILY_LIMITS, "quiz", 2)
    url = f"/courses/{ann['course_id']}/sections/{ann['section_id']}/quiz"
    assert [client.post(url, headers=as_user(ANN)).status_code for _ in range(3)] == [202, 202, 429]
    assert db.use_allowance(BEN, "quiz", 2)


def test_website_can_read_refusals(client):
    reply = client.post("/courses", headers={"Origin": "http://localhost:5173", "Content-Length": "999999999"})
    assert reply.status_code == 413
    assert reply.headers["access-control-allow-origin"] == "http://localhost:5173"
    assert "access-control-allow-origin" not in client.get("/health", headers={"Origin": "http://evil.example"}).headers


def test_no_table_is_open_to_supabases_public_api(client):
    if store.engine().dialect.name != "postgresql":
        pytest.skip("needs Postgres")
    db.lock_notes_tables()
    with store.engine().connect() as conn:
        assert conn.execute(text(
            "SELECT relname FROM pg_class WHERE relkind = 'r' AND NOT relrowsecurity "
            "AND relnamespace = 'public'::regnamespace"
        )).all() == []
