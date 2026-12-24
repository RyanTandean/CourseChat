"""The HTTP API. Start with: uvicorn api.main:app

Every route except /health needs a signed-in user. Routes under a course go through
owned_course, which answers 404 for a course that belongs to someone else.
"""
import hashlib
import logging
import os
import re
from contextlib import contextmanager
from datetime import date, datetime
from typing import Annotated, Literal

from fastapi import Depends, FastAPI, File, Form, HTTPException, Query, Request, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, StringConstraints

from api import chat, coach, db, settings
from api.auth import current_user
from rag.storage import bucket, client
from rag.study import progress, store
from rag.study.grading import grade
from rag.study.llm import LLMError

log = logging.getLogger("api")
app = FastAPI(title="CourseChat API")


@app.middleware("http")
async def limit_body(request: Request, call_next):
    """Refuse oversized requests before reading them."""
    if request.method in ("POST", "PUT", "PATCH"):
        size = request.headers.get("content-length", "")
        if not size.isdigit():
            return JSONResponse({"detail": "A Content-Length header is required."}, 411)
        if int(size) > (settings.MAX_UPLOAD_MB + 1) * 1024 * 1024:
            return JSONResponse({"detail": f"Files can be up to {settings.MAX_UPLOAD_MB} MB."}, 413)
    return await call_next(request)


# added last so that it runs first, and refusals above are readable by the website too
app.add_middleware(
    CORSMiddleware, allow_origins=settings.ALLOWED_ORIGINS,
    allow_methods=["GET", "POST", "PATCH", "DELETE"], allow_headers=["Authorization", "Content-Type"],
)

User = Annotated[str, Depends(current_user)]
Name = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=100)]
Answer = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)]


def owned_course(course_id: str, user: User) -> dict:
    course = db.get_course(user, course_id)
    if course is None:
        raise HTTPException(404, "Course not found.")
    return {**course, "key": db.course_key(course["id"])}


Course = Annotated[dict, Depends(owned_course)]


def found(row, what: str) -> dict:
    if row is None:
        raise HTTPException(404, f"{what} not found.")
    return row


def allow(user: str, kind: str) -> None:
    if not db.use_allowance(user, kind, settings.DAILY_LIMITS[kind]):
        raise HTTPException(429, "You have reached today's limit for this. It resets at midnight UTC.")


def public(row: dict, *fields: str) -> dict:
    """Pick fields to send, marking stored times as UTC."""
    return {
        f: row[f].isoformat() + "Z" if isinstance(row[f], datetime) else row[f] for f in fields
    }


COURSE = ("id", "name", "created_at")
DOCUMENT = ("id", "filename", "pages", "status", "error", "created_at")
SECTION = ("id", "source", "title", "start_page", "end_page", "coverage", "flag")
MARK = ("id", "source", "page", "quote", "position", "kind", "comment", "created_at")
JOB = ("id", "kind", "status", "result", "error")


@app.get("/health")
def health():
    return {"ok": True}


# ── Account ──────────────────────────────────────────────────────────────────

@app.get("/me/export")
def export(user: User):
    """Everything stored about the user, apart from the PDFs they uploaded."""
    result = []
    for course in db.list_courses(user):
        key = db.course_key(course["id"])
        result.append({
            **public(course, *COURSE),
            "exam_date": store.get_exam_date(key),
            "study_plan": study_plan(key),
            "documents": [public(d, *DOCUMENT) for d in db.list_documents(user, course["id"])],
            "sections": [public(s, *SECTION) for s in store.list_sections(key)],
            "marks": [public(m, *MARK) for m in store.list_annotations(key)],
            "questions": [
                public(q, "id", "section_id", "kind", "question", "options", "answer",
                       "explanation", "source", "page", "quote", "due")
                for q in store.list_questions(key)
            ],
            "attempts": [
                public(a, "question_id", "response", "score", "feedback", "overruled", "created_at")
                for a in store.list_attempts(key)
            ],
            "messages": [
                public(m, "role", "content", "sources", "created_at")
                for m in db.list_messages(user, course["id"])
            ],
        })
    return {"courses": result}


@app.delete("/me", status_code=204)
def delete_account(user: User):
    for course in db.list_courses(user):
        _delete_course(user, course["id"])
    db.delete_usage(user)
    try:
        client().auth.admin.delete_user(user)
    except Exception as e:
        log.exception("Could not delete the sign-in for an account")
        raise HTTPException(502, "Your data is deleted, but not your sign-in. Try again.") from e


# ── Courses ──────────────────────────────────────────────────────────────────

class NewCourse(BaseModel):
    name: Name


class CourseChange(BaseModel):
    name: Name | None = None
    exam_date: date | None = None


@app.get("/courses")
def list_courses(user: User):
    return [public(c, *COURSE) for c in db.list_courses(user)]


@app.post("/courses", status_code=201)
def add_course(body: NewCourse, user: User):
    if len(db.list_courses(user)) >= settings.MAX_COURSES:
        raise HTTPException(409, f"You can have up to {settings.MAX_COURSES} courses.")
    course = db.add_course(user, body.name)
    if course is None:
        raise HTTPException(409, "You already have a course with this name.")
    return public(course, *COURSE)


@app.patch("/courses/{course_id}", status_code=204)
def change_course(body: CourseChange, course: Course, user: User):
    if body.name and not db.rename_course(user, course["id"], body.name):
        raise HTTPException(409, "You already have a course with this name.")
    if "exam_date" in body.model_fields_set:  # sending null clears the date
        store.set_exam_date(course["key"], body.exam_date)


@app.delete("/courses/{course_id}", status_code=204)
def delete_course(course: Course, user: User):
    _delete_course(user, course["id"])


def _delete_course(user: str, course_id: str) -> None:
    _delete_pdfs([db.storage_path(user, d["id"]) for d in db.list_documents(user, course_id)])
    coach.forget(user, course_id)
    db.delete_course(user, course_id)


def _delete_pdfs(paths: list[str]) -> None:
    """Runs before the rows are deleted, so a failure can be retried."""
    if not paths:
        return
    try:
        bucket().remove(paths)
    except Exception as e:
        log.exception("Could not delete stored PDFs")
        raise HTTPException(502, "Could not delete the stored files. Try again.") from e


# ── Documents ────────────────────────────────────────────────────────────────

def _check_pdf(content: bytes) -> int:
    """Return the page count, or refuse the file."""
    import fitz

    if len(content) > settings.MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(413, f"Files can be up to {settings.MAX_UPLOAD_MB} MB.")
    try:
        if not content.startswith(b"%PDF-"):
            raise ValueError("not a PDF")
        with fitz.open(stream=content, filetype="pdf") as pdf:
            locked, pages = pdf.needs_pass, pdf.page_count
    except Exception as e:
        raise HTTPException(422, "This file is not a readable PDF.") from e
    if locked:
        raise HTTPException(422, "This PDF needs a password. Remove it and try again.")
    if not 1 <= pages <= settings.MAX_PAGES:
        raise HTTPException(422, f"PDFs can have up to {settings.MAX_PAGES} pages.")
    return pages


def _clean_filename(name: str | None) -> str:
    name = os.path.basename((name or "").replace("\\", "/"))
    return re.sub(r"[\x00-\x1f\x7f]", "", name).strip()[-150:] or "notes.pdf"


@app.get("/courses/{course_id}/documents")
def list_documents(course: Course, user: User):
    return [public(d, *DOCUMENT) for d in db.list_documents(user, course["id"])]


@app.post("/courses/{course_id}/documents", status_code=202)
def add_document(course: Course, user: User, file: Annotated[UploadFile, File()],
                 read_images: Annotated[bool, Form()] = False):
    """Store a PDF and queue it for reading. Poll the returned job."""
    content = file.file.read()
    pages = _check_pdf(content)
    allow(user, "upload")
    document = db.add_document(
        user, course["id"], _clean_filename(file.filename),
        hashlib.sha256(content).hexdigest(), pages,
    )
    if document is None:
        raise HTTPException(409, "This course already has this file, or one with the same name.")
    try:
        bucket().upload(
            path=db.storage_path(user, document["id"]), file=content,
            file_options={"content-type": "application/pdf"},
        )
    except Exception as e:
        log.exception("Could not store an uploaded PDF")
        db.delete_document(user, course["id"], document)
        raise HTTPException(502, "Could not store the file. Try again.") from e
    job = db.add_job(user, course["id"], "ingest",
                     {"document_id": document["id"], "read_images": read_images})
    return {"document": public(document, *DOCUMENT), "job_id": job["id"]}


@app.delete("/courses/{course_id}/documents/{document_id}", status_code=204)
def delete_document(document_id: str, course: Course, user: User):
    document = found(db.get_document(user, course["id"], document_id), "File")
    _delete_pdfs([db.storage_path(user, document["id"])])
    db.delete_document(user, course["id"], document)


@app.get("/courses/{course_id}/documents/{document_id}/pages/{page}/words")
def page_words(document_id: str, page: int, course: Course, user: User):
    """Each word on the page and where it is, as fractions of the page's size, so that
    the website can lay selectable text over the picture."""
    with _open_page(user, course, document_id, page) as sheet:
        width, height = sheet.rect.width, sheet.rect.height
        words = []
        for x0, y0, x1, y1, word, *_ in sheet.get_text("words"):
            box = _rect(x0, y0, x1, y1) * sheet.rotation_matrix  # words ignore page rotation
            words.append([word, *(round(v, 5) for v in (
                box.x0 / width, box.y0 / height, box.x1 / width, box.y1 / height
            ))])
    return {"ratio": height / width, "words": words}


def _rect(*corners):
    import fitz

    return fitz.Rect(*corners)


@contextmanager
def _open_page(user: str, course: dict, document_id: str, page: int):
    import fitz

    document = found(db.get_document(user, course["id"], document_id), "File")
    if not 1 <= page <= document["pages"]:
        raise HTTPException(404, "Page not found.")
    try:
        content = bucket().download(db.storage_path(user, document["id"]))
    except Exception as e:
        log.exception("Could not fetch a stored PDF")
        raise HTTPException(502, "Could not load the page. Try again.") from e
    with fitz.open(stream=content, filetype="pdf") as pdf:
        yield pdf[page - 1]


def _find_quote(page, quote: str) -> list:
    """Areas of the page to highlight. Notes are stored as markdown, so if the whole
    quote is not found, look for the longer pieces between formatting marks."""
    if not quote.strip():
        return []
    pieces = [p.strip() for p in re.split(r"[*_`#\n]|<br>|\\[()\[\]]", quote)]
    return page.search_for(quote, quads=True) or [
        area for p in pieces if len(p) >= 15 for area in page.search_for(p, quads=True)
    ]


@app.get("/courses/{course_id}/documents/{document_id}/pages/{page}")
def page_image(document_id: str, page: int, course: Course, user: User,
               quote: Annotated[str, Query(max_length=1000)] = ""):
    """The page as a picture, with the quote highlighted where it can be found."""
    import fitz

    with _open_page(user, course, document_id, page) as sheet:
        for area in _find_quote(sheet, quote):
            sheet.add_highlight_annot(area)
        image = sheet.get_pixmap(matrix=fitz.Matrix(1.5, 1.5)).tobytes("png")
    return Response(image, media_type="image/png", headers={"Cache-Control": "private, max-age=3600"})


@app.get("/courses/{course_id}/jobs/{job_id}")
def get_job(job_id: str, course: Course, user: User):
    return public(found(db.get_job(user, course["id"], job_id), "Job"), *JOB)


# ── Marks ────────────────────────────────────────────────────────────────────

Kind = Literal["important", "confusing", "excluded"]
Comment = Annotated[str, StringConstraints(strip_whitespace=True, max_length=1000)]


class NewMark(BaseModel):
    page: int
    quote: Annotated[str, StringConstraints(strip_whitespace=True, max_length=3000)] = ""
    position: Annotated[int, Field(ge=0, le=1_000_000)] = 0
    kind: Kind
    comment: Comment = ""


class MarkChange(BaseModel):
    kind: Kind
    comment: Comment


@app.get("/courses/{course_id}/marks")
def list_marks(course: Course):
    return [public(m, *MARK) for m in store.list_annotations(course["key"])]


@app.post("/courses/{course_id}/documents/{document_id}/marks", status_code=201)
def add_mark(document_id: str, body: NewMark, course: Course, user: User):
    """Mark some words on a page, or the whole page if there is no quote."""
    document = found(db.get_document(user, course["id"], document_id), "File")
    if not 1 <= body.page <= document["pages"]:
        raise HTTPException(404, "Page not found.")
    if len(store.list_annotations(course["key"])) >= settings.MAX_MARKS:
        raise HTTPException(409, f"You can have up to {settings.MAX_MARKS} marks in a course.")
    return {"id": store.add_annotation(
        course["key"], document["filename"], body.page, body.kind,
        body.quote, body.position, body.comment,
    )}


@app.patch("/courses/{course_id}/marks/{mark_id}", status_code=204)
def change_mark(mark_id: int, body: MarkChange, course: Course):
    if not store.update_annotation(course["key"], mark_id, kind=body.kind, comment=body.comment):
        raise HTTPException(404, "Mark not found.")


@app.delete("/courses/{course_id}/marks/{mark_id}", status_code=204)
def delete_mark(mark_id: int, course: Course):
    if not store.delete_annotation(course["key"], mark_id):
        raise HTTPException(404, "Mark not found.")


# ── Studying ─────────────────────────────────────────────────────────────────

class SectionChange(BaseModel):
    title: Name | None = None
    coverage: Literal["not_yet", "covered", "excluded"] | None = None
    flag: Literal["", "important", "confusing"] | None = None


class Attempt(BaseModel):
    response: Answer


@app.get("/courses/{course_id}/today")
def today(course: Course):
    key = course["key"]
    now, later = progress.recommend(
        store.list_sections(key), store.list_questions(key), store.list_attempts(key), date.today(),
        store.list_annotations(key),
    )
    ids = progress.session_ids(now)

    def rows(items):
        return [{"section": public(r.section, *SECTION), "kind": r.kind, "reason": r.reason,
                 "question_ids": r.question_ids} for r in items]

    return {"session": ids, "minutes": progress.session_minutes(len(ids)) if ids else 0,
            "study_now": rows(now), "not_now": rows(later)}


@app.get("/courses/{course_id}/plan")
def plan(course: Course):
    key = course["key"]
    exam_date, sections, attempts = (
        store.get_exam_date(key), store.list_sections(key), store.list_attempts(key)
    )
    result = progress.plan(sections, attempts, exam_date, date.today())
    return {
        "exam_date": exam_date, "total": result.total, "covered": result.covered,
        "solid": result.solid, "status": result.status, "pace": result.pace,
        "study_plan": study_plan(key),
        "sections": [
            {**public(s, *SECTION),
             "level": progress.mastery([a for a in attempts if a["section_id"] == s["id"]])}
            for s in sections
        ],
    }


def study_plan(key: str) -> dict | None:
    saved = store.get_study_plan(key)
    return public(saved, "request", "summary", "days", "created_at") if saved else None


@app.delete("/courses/{course_id}/study-plan", status_code=204)
def remove_study_plan(course: Course):
    store.delete_study_plan(course["key"])


@app.patch("/courses/{course_id}/sections/{section_id}", status_code=204)
def change_section(section_id: int, body: SectionChange, course: Course):
    section = found(store.get_section(course["key"], section_id), "Section")
    changes = {k: v for k, v in body.model_dump(exclude_none=True).items() if v != section[k]}
    if changes:
        store.update_section(section_id, **changes)


@app.post("/courses/{course_id}/sections/{section_id}/quiz", status_code=202)
def add_quiz(section_id: int, course: Course, user: User):
    """Queue questions for a section. Poll the returned job."""
    found(store.get_section(course["key"], section_id), "Section")
    allow(user, "quiz")
    return {"job_id": db.add_job(user, course["id"], "quiz", {"section_id": section_id})["id"]}


@app.get("/courses/{course_id}/questions/{question_id}")
def get_question(question_id: int, course: Course):
    """The question only. The answer is sent after an attempt."""
    question = found(store.get_question(course["key"], question_id), "Question")
    return public(question, "id", "section_id", "kind", "question", "options")


@app.delete("/courses/{course_id}/questions/{question_id}", status_code=204)
def remove_question(question_id: int, course: Course):
    found(store.get_question(course["key"], question_id), "Question")
    store.remove_question(question_id)


@app.post("/courses/{course_id}/questions/{question_id}/attempts", status_code=201)
def add_attempt(question_id: int, body: Attempt, course: Course, user: User):
    key = course["key"]
    question = found(store.get_question(key, question_id), "Question")
    page_text = ""
    if question["options"]:
        if body.response not in question["options"]:
            raise HTTPException(422, "Choose one of the options.")
    else:
        allow(user, "grade")
        page_text = "\n\n".join(
            p["text"] for p in store.load_passages(key)
            if p["source"] == question["source"] and p["page"] == question["page"]
        )
    try:
        score, feedback = grade(question, body.response, page_text)
    except LLMError as e:
        raise HTTPException(502, f"{e} Your answer was not saved.") from e
    attempt = store.record_attempt(
        question_id, body.response, score, feedback, store.get_exam_date(key)
    )
    return {"id": attempt, "score": score, "feedback": feedback,
            **public(question, "answer", "explanation", "source", "page", "quote")}


@app.post("/courses/{course_id}/attempts/{attempt_id}/overrule", status_code=204)
def overrule(attempt_id: int, course: Course):
    attempts = store.list_attempts(course["key"])
    attempt = found(next((a for a in attempts if a["id"] == attempt_id), None), "Answer")
    latest = [a for a in attempts if a["question_id"] == attempt["question_id"]][-1]
    if latest["id"] != attempt_id:
        raise HTTPException(409, "You have answered this question again since.")
    store.overrule(attempt_id, store.get_exam_date(course["key"]))


# ── Coach ────────────────────────────────────────────────────────────────────

class CoachRequest(BaseModel):
    message: Answer


class Decision(BaseModel):
    """Accept some of the proposed changes, or ask for a different proposal."""
    accepted: Annotated[list[Annotated[str, StringConstraints(max_length=40)]], Field(max_length=500)] = []
    change: Annotated[str, StringConstraints(strip_whitespace=True, max_length=2000)] = ""


BUSY = "The coach is already working on this, or has nothing waiting. Reload to see where it is."


@app.get("/courses/{course_id}/coach")
def get_coach(course: Course, user: User):
    return coach.view(user, course["id"])


@app.post("/courses/{course_id}/coach")
def ask_coach(body: CoachRequest, course: Course, user: User):
    """Replaces any proposal that is waiting. Nothing changes until one is accepted."""
    allow(user, "coach")
    try:
        return coach.start(user, course["id"], body.message)
    except coach.Busy as e:
        raise HTTPException(409, BUSY) from e


@app.post("/courses/{course_id}/coach/decision")
def answer_coach(body: Decision, course: Course, user: User):
    if not body.change and not body.accepted:
        raise HTTPException(422, "Choose at least one change to accept.")
    if body.change:
        allow(user, "coach")
    try:
        return coach.decide(user, course["id"], body.model_dump())
    except coach.Busy as e:
        raise HTTPException(409, BUSY) from e


@app.delete("/courses/{course_id}/coach", status_code=204)
def discard_proposal(course: Course, user: User):
    coach.forget(user, course["id"])


# ── Chat ─────────────────────────────────────────────────────────────────────

class Question(BaseModel):
    message: Answer


@app.get("/courses/{course_id}/chat")
def get_chat(course: Course, user: User):
    return [public(m, "role", "content", "sources", "created_at")
            for m in db.list_messages(user, course["id"])]


@app.post("/courses/{course_id}/chat")
def ask(body: Question, course: Course, user: User):
    allow(user, "chat")
    try:
        content, sources = chat.answer(
            course["key"], course["name"], db.list_messages(user, course["id"]), body.message
        )
    except Exception as e:
        log.exception("Chat failed")
        raise HTTPException(502, "Could not get an answer. Try again.") from e
    if not content:
        raise HTTPException(502, "The model returned an empty answer. Try again.")
    db.add_messages(user, course["id"], body.message, content, sources)
    return {"role": "assistant", "content": content, "sources": sources}


@app.delete("/courses/{course_id}/chat", status_code=204)
def clear_chat(course: Course, user: User):
    db.clear_messages(user, course["id"])
