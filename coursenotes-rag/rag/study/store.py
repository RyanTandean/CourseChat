"""Database access for the study loop.

Uses SQLAlchemy so the same code runs on Supabase in the app and on SQLite in
tests. Tables are created on first use. Times are stored as UTC without a
timezone, because SQLite cannot store one.

Rows belong to a course key. In the Streamlit app that is the course's name. In the API
it is a private key, and api/db.py records which account owns it.
"""
import os
from datetime import datetime, timezone

from dotenv import load_dotenv
from sqlalchemy import (
    DDL, JSON, Boolean, Column, Date, DateTime, Float, ForeignKey, Integer, MetaData,
    String, Table, Text, create_engine, delete, event, insert, inspect, select, text, update,
)
from sqlalchemy.dialects.postgresql import JSONB

from rag.study import schedule
from rag.study.marks import KINDS

load_dotenv()

COVERAGE = ("not_yet", "covered", "excluded")
FLAGS = ("", "important", "confusing")

metadata = MetaData()

courses = Table(
    "study_courses", metadata,
    Column("course", String, primary_key=True),
    Column("exam_date", Date),
)
sections = Table(
    "study_sections", metadata,
    Column("id", Integer, primary_key=True),
    Column("course", String, nullable=False, index=True),
    Column("source", String, nullable=False),
    Column("title", String, nullable=False),
    Column("start_page", Integer, nullable=False),
    Column("end_page", Integer, nullable=False),
    Column("coverage", String, nullable=False, default="not_yet"),
    Column("covered_at", DateTime),
    Column("flag", String, nullable=False, default=""),
)
questions = Table(
    "study_questions", metadata,
    Column("id", Integer, primary_key=True),
    Column("section_id", ForeignKey("study_sections.id"), nullable=False, index=True),
    Column("kind", String, nullable=False),        # multiple_choice or short_answer
    Column("question", Text, nullable=False),
    Column("options", JSON, nullable=False),       # empty for short answers
    Column("answer", Text, nullable=False),        # the option's text, or a model answer
    Column("explanation", Text, nullable=False),
    Column("page", Integer, nullable=False),
    Column("quote", Text, nullable=False),
    Column("removed", Boolean, nullable=False, default=False),
    Column("card", JSON),                          # scheduler state, empty until answered
    Column("due", DateTime),
    Column("created_at", DateTime, nullable=False),
)
attempts = Table(
    "study_attempts", metadata,
    Column("id", Integer, primary_key=True),
    Column("question_id", ForeignKey("study_questions.id"), nullable=False, index=True),
    Column("response", Text, nullable=False),
    Column("score", Float, nullable=False),        # 1 correct, 0.5 partly, 0 incorrect
    Column("feedback", Text, nullable=False),
    Column("overruled", Boolean, nullable=False, default=False),
    Column("card_before", JSON),                   # lets an overruled score be rescheduled
    Column("created_at", DateTime, nullable=False),
)
annotations = Table(
    "study_annotations", metadata,
    Column("id", Integer, primary_key=True),
    Column("course", String, nullable=False, index=True),
    Column("source", String, nullable=False),
    Column("page", Integer, nullable=False),
    Column("quote", Text, nullable=False),         # empty for a mark on the whole page
    Column("position", Integer, nullable=False),   # which word on the page the quote starts at
    Column("kind", String, nullable=False),        # important, confusing or excluded
    Column("comment", Text, nullable=False),
    Column("created_at", DateTime, nullable=False),
)

plans = Table(
    "study_plans", metadata,
    Column("course", String, primary_key=True),
    Column("request", Text, nullable=False),       # what the student asked the coach for
    Column("summary", Text, nullable=False),
    Column("days", JSON, nullable=False),          # [{day, steps: [{section_id, task, minutes}]}]
    Column("created_at", DateTime, nullable=False),
)

# Supabase exposes public tables through its web API. With row-level security on and
# no policies, that API returns nothing, while this app's own connection still works.
def protect(table: Table) -> None:
    event.listen(
        table, "after_create",
        DDL(f"ALTER TABLE {table.name} ENABLE ROW LEVEL SECURITY").execute_if(dialect="postgresql"),
    )


for _table in metadata.sorted_tables:
    protect(_table)

# LangChain's own tables, declared here only so they can be read
_langchain = MetaData()
_collections = Table(
    "langchain_pg_collection", _langchain,
    Column("uuid", String, primary_key=True), Column("name", String),
)
_embeddings = Table(
    "langchain_pg_embedding", _langchain,
    Column("id", String, primary_key=True), Column("collection_id", String),
    Column("document", Text), Column("cmetadata", JSON().with_variant(JSONB, "postgresql")),
)

_engine = None


def engine():
    global _engine
    if _engine is None:
        new = create_engine(
            os.getenv("SUPABASE_CONNECTION_STRING", ""),
            pool_pre_ping=True,
            # Supabase's transaction pooler does not support prepared statements
            connect_args={"prepare_threshold": None},
        )
        metadata.create_all(new)
        _engine = new
    return _engine


def utcnow() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


def _rows(statement) -> list[dict]:
    with engine().connect() as conn:
        return [dict(row) for row in conn.execute(statement).mappings()]


def _has_notes() -> bool:
    """LangChain creates its tables on the first upload, so they may not exist yet."""
    return inspect(engine()).has_table(_embeddings.name)


# ── Notes ────────────────────────────────────────────────────────────────────

def load_passages(course: str) -> list[dict]:
    """Every distinct stored passage in a course, in page order."""
    if not _has_notes():
        return []
    rows = _rows(
        select(_embeddings.c.document, _embeddings.c.cmetadata)
        .join(_collections, _embeddings.c.collection_id == _collections.c.uuid)
        .where(_collections.c.name == course)
    )
    # older uploads may be stored twice, so keep one copy of each
    distinct = {
        (r["cmetadata"]["source"], int(r["cmetadata"]["page"]), r["document"]):
            r["cmetadata"].get("section") or ""
        for r in rows
    }
    return [
        {"source": source, "page": page, "text": text, "section": section}
        for (source, page, text), section in sorted(distinct.items())
    ]


# A word found in few passages says more than one found in most of them, so each word a
# passage shares with the query counts by how rare it is in the course.
_KEYWORD_SEARCH = text("""
WITH notes AS MATERIALIZED (
    SELECT e.document, e.cmetadata, to_tsvector('english', e.document) AS words
    FROM langchain_pg_embedding e JOIN langchain_pg_collection c ON e.collection_id = c.uuid
    WHERE c.name = :course
), asked AS (
    SELECT quote_literal(lexeme)::tsquery AS word FROM unnest(to_tsvector('english', :query))
), weighed AS (
    SELECT word, ln(1 + (SELECT count(*) FROM notes)::float / count(*)) AS weight
    FROM asked JOIN notes ON words @@ word GROUP BY word
)
SELECT document, cmetadata FROM notes JOIN weighed ON words @@ word
GROUP BY document, cmetadata::text, cmetadata
ORDER BY sum(weight) DESC, length(document), document LIMIT :count
""")


def keyword_search(course: str, query: str, count: int) -> list[dict]:
    """The passages that share the most telling words with the query. Needs Postgres."""
    if engine().dialect.name != "postgresql" or not _has_notes():
        return []
    return _rows(_KEYWORD_SEARCH.bindparams(course=course, query=query, count=count))


def delete_passages(course: str, source: str | None = None) -> None:
    """Delete a course's stored passages, or only those from one file."""
    if not _has_notes():
        return
    collection = select(_collections.c.uuid).where(_collections.c.name == course)
    wanted = [_embeddings.c.collection_id.in_(collection)]
    if source is not None:
        wanted.append(_embeddings.c.cmetadata["source"].as_string() == source)
    with engine().begin() as conn:
        conn.execute(delete(_embeddings).where(*wanted))
        if source is None:
            conn.execute(delete(_collections).where(_collections.c.name == course))


# ── Courses and sections ─────────────────────────────────────────────────────

def get_exam_date(course: str):
    rows = _rows(select(courses.c.exam_date).where(courses.c.course == course))
    return rows[0]["exam_date"] if rows else None


def set_exam_date(course: str, exam_date) -> None:
    with engine().begin() as conn:
        conn.execute(delete(courses).where(courses.c.course == course))
        conn.execute(insert(courses).values(course=course, exam_date=exam_date))


def list_sections(course: str) -> list[dict]:
    return _rows(
        select(sections).where(sections.c.course == course)
        .order_by(sections.c.source, sections.c.start_page, sections.c.id)
    )


def get_section(course: str, section_id: int) -> dict | None:
    """None if the section belongs to a different course."""
    return next((s for s in list_sections(course) if s["id"] == section_id), None)


def add_sections(course: str, new: list[dict]) -> None:
    if new:
        with engine().begin() as conn:
            conn.execute(insert(sections), [{"course": course, **s} for s in new])


def update_section(section_id: int, now: datetime | None = None, **changes) -> None:
    """Change a section's title, coverage or flag."""
    if changes.get("coverage", COVERAGE[0]) not in COVERAGE:
        raise ValueError(f"Unknown coverage: {changes['coverage']}")
    if changes.get("flag", "") not in FLAGS:
        raise ValueError(f"Unknown flag: {changes['flag']}")
    if "coverage" in changes:
        changes["covered_at"] = (now or utcnow()) if changes["coverage"] == "covered" else None
    with engine().begin() as conn:
        conn.execute(update(sections).where(sections.c.id == section_id).values(**changes))


# ── Questions and attempts ───────────────────────────────────────────────────

def add_questions(section_id: int, new: list[dict], now: datetime | None = None) -> None:
    if new:
        created = now or utcnow()
        with engine().begin() as conn:
            conn.execute(
                insert(questions),
                [{**q, "section_id": section_id, "created_at": created} for q in new],
            )


def list_questions(course: str) -> list[dict]:
    """Questions still in use, with the file each one came from."""
    return _rows(
        select(questions, sections.c.source)
        .join(sections, questions.c.section_id == sections.c.id)
        .where(sections.c.course == course, questions.c.removed.is_(False))
        .order_by(questions.c.id)
    )


def get_question(course: str, question_id: int) -> dict | None:
    """None if the question was removed or belongs to a different course."""
    return next((q for q in list_questions(course) if q["id"] == question_id), None)


def remove_question(question_id: int) -> None:
    """Stop asking a question. Its row is kept so bad questions can be counted."""
    with engine().begin() as conn:
        conn.execute(update(questions).where(questions.c.id == question_id).values(removed=True))


def list_attempts(course: str) -> list[dict]:
    """Attempts at questions still in use, oldest first."""
    return _rows(
        select(attempts, questions.c.section_id)
        .join(questions, attempts.c.question_id == questions.c.id)
        .join(sections, questions.c.section_id == sections.c.id)
        .where(sections.c.course == course, questions.c.removed.is_(False))
        .order_by(attempts.c.created_at, attempts.c.id)
    )


def record_attempt(question_id: int, response: str, score: float, feedback: str,
                   exam_date=None, now: datetime | None = None) -> int:
    """Save an answer and schedule the question's next review."""
    now = now or utcnow()
    with engine().begin() as conn:
        card = conn.execute(
            select(questions.c.card).where(questions.c.id == question_id)
        ).scalar_one()
        attempt_id = conn.execute(insert(attempts).values(
            question_id=question_id, response=response, score=score,
            feedback=feedback, card_before=card, created_at=now,
        )).inserted_primary_key[0]
        _reschedule(conn, question_id, card, score, now, exam_date)
    return attempt_id


def overrule(attempt_id: int, exam_date=None) -> None:
    """The student disagrees with the grade: count the answer as correct."""
    with engine().begin() as conn:
        attempt = conn.execute(select(attempts).where(attempts.c.id == attempt_id)).mappings().one()
        conn.execute(
            update(attempts).where(attempts.c.id == attempt_id).values(score=1.0, overruled=True)
        )
        _reschedule(conn, attempt["question_id"], attempt["card_before"], 1.0,
                    attempt["created_at"], exam_date)


def _reschedule(conn, question_id, card, score, when, exam_date) -> None:
    card, due = schedule.review(card, score, when, exam_date)
    conn.execute(update(questions).where(questions.c.id == question_id).values(card=card, due=due))


# ── Annotations ──────────────────────────────────────────────────────────────

def list_annotations(course: str) -> list[dict]:
    return _rows(
        select(annotations).where(annotations.c.course == course)
        .order_by(annotations.c.source, annotations.c.page, annotations.c.position, annotations.c.id)
    )


def add_annotation(course: str, source: str, page: int, kind: str, quote: str = "",
                   position: int = 0, comment: str = "", now: datetime | None = None) -> int:
    if kind not in KINDS:
        raise ValueError(f"Unknown mark: {kind}")
    with engine().begin() as conn:
        return conn.execute(insert(annotations).values(
            course=course, source=source, page=page, quote=quote, position=position,
            kind=kind, comment=comment, created_at=now or utcnow(),
        )).inserted_primary_key[0]


def update_annotation(course: str, annotation_id: int, **changes) -> bool:
    """Change the kind or comment. Returns False if the course has no such mark."""
    if changes.get("kind", KINDS[0]) not in KINDS:
        raise ValueError(f"Unknown mark: {changes['kind']}")
    with engine().begin() as conn:
        return conn.execute(
            update(annotations)
            .where(annotations.c.id == annotation_id, annotations.c.course == course)
            .values(**changes)
        ).rowcount == 1


def delete_annotation(course: str, annotation_id: int) -> bool:
    with engine().begin() as conn:
        return conn.execute(delete(annotations).where(
            annotations.c.id == annotation_id, annotations.c.course == course
        )).rowcount == 1


# ── Study plan ───────────────────────────────────────────────────────────────

def get_study_plan(course: str) -> dict | None:
    """The approved plan, without sections that have been deleted since."""
    rows = _rows(select(plans).where(plans.c.course == course))
    if not rows:
        return None
    known = {s["id"] for s in list_sections(course)}
    days = [{**d, "steps": [s for s in d["steps"] if s["section_id"] in known]} for d in rows[0]["days"]]
    return {**rows[0], "days": [d for d in days if d["steps"]]}


def set_study_plan(course: str, request: str, summary: str, days: list[dict]) -> None:
    with engine().begin() as conn:
        conn.execute(delete(plans).where(plans.c.course == course))
        conn.execute(insert(plans).values(
            course=course, request=request, summary=summary, days=days, created_at=utcnow(),
        ))


def delete_study_plan(course: str) -> None:
    with engine().begin() as conn:
        conn.execute(delete(plans).where(plans.c.course == course))


def delete_study_data(course: str, source: str | None = None) -> None:
    """Delete everything stored for a course, or only for one of its files."""
    wanted = [sections.c.course == course]
    if source is not None:
        wanted.append(sections.c.source == source)
    section_ids = select(sections.c.id).where(*wanted)
    question_ids = select(questions.c.id).where(questions.c.section_id.in_(section_ids))
    with engine().begin() as conn:
        conn.execute(delete(attempts).where(attempts.c.question_id.in_(question_ids)))
        conn.execute(delete(questions).where(questions.c.section_id.in_(section_ids)))
        conn.execute(delete(sections).where(*wanted))
        conn.execute(delete(annotations).where(
            annotations.c.course == course,
            *([annotations.c.source == source] if source is not None else []),
        ))
        if source is None:
            conn.execute(delete(courses).where(courses.c.course == course))
            conn.execute(delete(plans).where(plans.c.course == course))
