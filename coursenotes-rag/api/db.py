"""Accounts' courses, files, jobs, chat and usage.

Every course row has an owner. Notes and study data are stored under the course's
key, which is made here and never taken from a request, so checking the owner of a
course is what keeps accounts apart.
"""
from datetime import timedelta
from uuid import uuid4

from sqlalchemy import (
    JSON, Column, Date, DateTime, ForeignKey, Integer, String, Table, Text, UniqueConstraint,
    delete, insert, select, text, update,
)
from sqlalchemy.exc import IntegrityError

from rag.study import store
from rag.study.store import metadata, utcnow

KEY_PREFIX = "course:"  # rag.history.list_courses hides these from the Streamlit app
MAX_ATTEMPTS = 3
STALE_AFTER = timedelta(minutes=30)
COACH_STALE_AFTER = timedelta(minutes=5)

courses = Table(
    "api_courses", metadata,
    Column("id", String, primary_key=True),
    Column("user_id", String, nullable=False, index=True),
    Column("name", String, nullable=False),
    Column("created_at", DateTime, nullable=False),
    UniqueConstraint("user_id", "name"),
)
documents = Table(
    "api_documents", metadata,
    Column("id", String, primary_key=True),
    Column("user_id", String, nullable=False, index=True),
    Column("course_id", ForeignKey("api_courses.id"), nullable=False, index=True),
    Column("filename", String, nullable=False),
    Column("content_hash", String, nullable=False),
    Column("pages", Integer, nullable=False),
    Column("status", String, nullable=False),      # queued, ready or failed
    Column("error", Text),
    Column("created_at", DateTime, nullable=False),
    UniqueConstraint("course_id", "filename"),
    UniqueConstraint("course_id", "content_hash"),
)
jobs = Table(
    "api_jobs", metadata,
    Column("id", String, primary_key=True),
    Column("user_id", String, nullable=False, index=True),
    Column("course_id", ForeignKey("api_courses.id"), nullable=False, index=True),
    Column("kind", String, nullable=False),        # ingest or quiz
    Column("payload", JSON, nullable=False),
    Column("status", String, nullable=False, index=True),  # queued, running, done or failed
    Column("attempts", Integer, nullable=False),
    Column("result", JSON),
    Column("error", Text),
    Column("created_at", DateTime, nullable=False),
    Column("started_at", DateTime),
)
messages = Table(
    "api_messages", metadata,
    Column("id", Integer, primary_key=True),
    Column("user_id", String, nullable=False, index=True),
    Column("course_id", ForeignKey("api_courses.id"), nullable=False, index=True),
    Column("role", String, nullable=False),
    Column("content", Text, nullable=False),
    Column("sources", JSON, nullable=False),
    Column("created_at", DateTime, nullable=False),
)
usage = Table(
    "api_usage", metadata,
    Column("user_id", String, primary_key=True),
    Column("day", Date, primary_key=True),
    Column("kind", String, primary_key=True),
    Column("count", Integer, nullable=False),
)
coach = Table(
    "api_coach", metadata,
    Column("course_id", ForeignKey("api_courses.id"), primary_key=True),
    Column("user_id", String, nullable=False, index=True),
    Column("thread_id", String, nullable=False),   # where LangGraph keeps the run's state
    Column("status", String, nullable=False),      # working, waiting or failed
    Column("error", Text),
    Column("updated_at", DateTime, nullable=False),
)
for _table in (courses, documents, jobs, messages, usage, coach):
    store.protect(_table)


def course_key(course_id: str) -> str:
    return KEY_PREFIX + course_id


def storage_path(user_id: str, document_id: str) -> str:
    return f"{user_id}/{document_id}.pdf"


def _rows(statement) -> list[dict]:
    with store.engine().connect() as conn:
        return [dict(r) for r in conn.execute(statement).mappings()]


def _run(*statements) -> None:
    with store.engine().begin() as conn:
        for statement in statements:
            conn.execute(statement)


def lock_notes_tables() -> None:
    """Close LangChain's tables to Supabase's public web API.

    Once a website uses Supabase sign-in, anyone can call that API with the site's
    public key. LangChain creates its tables without protection.
    """
    with store.engine().begin() as conn:
        if conn.dialect.name != "postgresql":
            return
        for name in ("langchain_pg_collection", "langchain_pg_embedding"):
            is_open = conn.execute(
                text("SELECT NOT relrowsecurity FROM pg_class WHERE oid = to_regclass(:name)"),
                {"name": name},
            ).scalar()
            if is_open:
                conn.execute(text(f"ALTER TABLE {name} ENABLE ROW LEVEL SECURITY"))


# ── Courses ──────────────────────────────────────────────────────────────────

def list_courses(user_id: str) -> list[dict]:
    return _rows(select(courses).where(courses.c.user_id == user_id).order_by(courses.c.name))


def get_course(user_id: str, course_id: str) -> dict | None:
    """The only way to look up a course. Someone else's course does not exist."""
    rows = _rows(select(courses).where(courses.c.id == course_id, courses.c.user_id == user_id))
    return rows[0] if rows else None


def add_course(user_id: str, name: str) -> dict | None:
    """Returns None if the user already has a course with this name."""
    row = {"id": uuid4().hex, "user_id": user_id, "name": name, "created_at": utcnow()}
    try:
        _run(insert(courses).values(**row))
    except IntegrityError:
        return None
    return row


def rename_course(user_id: str, course_id: str, name: str) -> bool:
    try:
        _run(update(courses).where(courses.c.id == course_id, courses.c.user_id == user_id)
             .values(name=name))
    except IntegrityError:
        return False
    return True


def delete_course(user_id: str, course_id: str) -> None:
    """Delete a course's rows. Call after its stored PDFs are gone."""
    if get_course(user_id, course_id) is None:
        return
    store.delete_passages(course_key(course_id))
    store.delete_study_data(course_key(course_id))
    _run(
        *(delete(t).where(t.c.course_id == course_id) for t in (messages, jobs, documents, coach)),
        delete(courses).where(courses.c.id == course_id, courses.c.user_id == user_id),
    )


def delete_usage(user_id: str) -> None:
    _run(delete(usage).where(usage.c.user_id == user_id))


# ── Documents ────────────────────────────────────────────────────────────────

def list_documents(user_id: str, course_id: str) -> list[dict]:
    return _rows(
        select(documents)
        .where(documents.c.user_id == user_id, documents.c.course_id == course_id)
        .order_by(documents.c.filename)
    )


def get_document(user_id: str, course_id: str, document_id: str) -> dict | None:
    return next((d for d in list_documents(user_id, course_id) if d["id"] == document_id), None)


def add_document(user_id: str, course_id: str, filename: str, content_hash: str,
                 pages: int) -> dict | None:
    """Returns None if the course already has this file, by name or by content."""
    row = {
        "id": uuid4().hex, "user_id": user_id, "course_id": course_id, "filename": filename,
        "content_hash": content_hash, "pages": pages, "status": "queued", "error": None,
        "created_at": utcnow(),
    }
    try:
        _run(insert(documents).values(**row))
    except IntegrityError:
        return None
    return row


def set_document_status(document_id: str, status: str, error: str | None = None) -> bool:
    """Returns False if the document was deleted in the meantime."""
    with store.engine().begin() as conn:
        return conn.execute(
            update(documents).where(documents.c.id == document_id)
            .values(status=status, error=error)
        ).rowcount == 1


def delete_document(user_id: str, course_id: str, document: dict) -> None:
    key = course_key(course_id)
    store.delete_passages(key, document["filename"])
    store.delete_study_data(key, document["filename"])
    _run(delete(documents).where(
        documents.c.id == document["id"], documents.c.user_id == user_id
    ))


# ── Jobs ─────────────────────────────────────────────────────────────────────

def add_job(user_id: str, course_id: str, kind: str, payload: dict) -> dict:
    row = {
        "id": uuid4().hex, "user_id": user_id, "course_id": course_id, "kind": kind,
        "payload": payload, "status": "queued", "attempts": 0, "created_at": utcnow(),
    }
    _run(insert(jobs).values(**row))
    return row


def get_job(user_id: str, course_id: str, job_id: str) -> dict | None:
    rows = _rows(select(jobs).where(
        jobs.c.id == job_id, jobs.c.course_id == course_id, jobs.c.user_id == user_id
    ))
    return rows[0] if rows else None


def claim_job() -> dict | None:
    """Take the oldest waiting job, uploads first. Safe with several workers running."""
    now = utcnow()
    stale = (jobs.c.status == "running") & (jobs.c.started_at < now - STALE_AFTER)
    _run(
        # a job left running means its worker stopped, so try again, but not forever
        update(jobs).where(stale, jobs.c.attempts >= MAX_ATTEMPTS)
        .values(status="failed", error="This took too long and was stopped."),
        update(jobs).where(stale).values(status="queued"),
    )
    while waiting := _rows(
        # nothing else works until notes are read, and a set of questions can take a minute
        select(jobs).where(jobs.c.status == "queued")
        .order_by(jobs.c.kind != "ingest", jobs.c.created_at).limit(1)
    ):
        job = waiting[0]
        with store.engine().begin() as conn:
            taken = conn.execute(
                update(jobs).where(jobs.c.id == job["id"], jobs.c.status == "queued")
                .values(status="running", started_at=now, attempts=jobs.c.attempts + 1)
            ).rowcount
        if taken:
            return {**job, "status": "running", "attempts": job["attempts"] + 1}
    return None


def finish_job(job_id: str, status: str, result: dict | None = None, error: str | None = None) -> None:
    _run(update(jobs).where(jobs.c.id == job_id).values(status=status, result=result, error=error))


# ── Chat ─────────────────────────────────────────────────────────────────────

def list_messages(user_id: str, course_id: str) -> list[dict]:
    return _rows(
        select(messages.c.role, messages.c.content, messages.c.sources, messages.c.created_at)
        .where(messages.c.user_id == user_id, messages.c.course_id == course_id)
        .order_by(messages.c.id)
    )


def add_messages(user_id: str, course_id: str, question: str, answer: str, sources: list) -> None:
    common = {"user_id": user_id, "course_id": course_id, "created_at": utcnow()}
    _run(
        insert(messages).values(role="user", content=question, sources=[], **common),
        insert(messages).values(role="assistant", content=answer, sources=sources, **common),
    )


def clear_messages(user_id: str, course_id: str) -> None:
    _run(delete(messages).where(messages.c.user_id == user_id, messages.c.course_id == course_id))


# ── Coach ────────────────────────────────────────────────────────────────────

def get_coach(user_id: str, course_id: str) -> dict | None:
    rows = _rows(select(coach).where(coach.c.course_id == course_id, coach.c.user_id == user_id))
    return rows[0] if rows else None


def coach_is_stale(run: dict) -> bool:
    return run["updated_at"] < utcnow() - COACH_STALE_AFTER


def claim_coach(user_id: str, course_id: str, old: dict | None, thread_id: str) -> dict | None:
    """Mark the coach as working. Returns None if it already is, or if another request won."""
    row = {"course_id": course_id, "user_id": user_id, "thread_id": thread_id,
           "status": "working", "error": None, "updated_at": utcnow()}
    if old is None:
        try:
            _run(insert(coach).values(**row))
        except IntegrityError:
            return None
        return row
    if old["status"] == "working" and not coach_is_stale(old):
        return None
    with store.engine().begin() as conn:
        taken = conn.execute(update(coach).where(
            coach.c.course_id == course_id, coach.c.user_id == user_id,
            coach.c.status == old["status"], coach.c.updated_at == old["updated_at"],
        ).values(**row)).rowcount
    return row if taken else None


def finish_coach(run: dict, status: str, error: str | None) -> bool:
    """Returns False if the run was deleted or replaced in the meantime."""
    with store.engine().begin() as conn:
        return conn.execute(update(coach).where(
            coach.c.course_id == run["course_id"], coach.c.thread_id == run["thread_id"],
        ).values(status=status, error=error, updated_at=utcnow())).rowcount == 1


def delete_coach(user_id: str, course_id: str) -> None:
    _run(delete(coach).where(coach.c.course_id == course_id, coach.c.user_id == user_id))


# ── Daily limits ─────────────────────────────────────────────────────────────

def use_allowance(user_id: str, kind: str, maximum: int) -> bool:
    """Count one use. Returns False if today's limit is already reached."""
    today = utcnow().date()
    row = (usage.c.user_id == user_id) & (usage.c.day == today) & (usage.c.kind == kind)
    for _ in range(2):
        with store.engine().begin() as conn:
            # one statement, so two requests at once cannot both take the last use
            if conn.execute(
                update(usage).where(row, usage.c.count < maximum).values(count=usage.c.count + 1)
            ).rowcount:
                return True
        if maximum < 1 or _rows(select(usage.c.count).where(row)):
            return False
        try:
            _run(insert(usage).values(user_id=user_id, day=today, kind=kind, count=1))
            return True
        except IntegrityError:
            continue  # another request added the row first
    return False
