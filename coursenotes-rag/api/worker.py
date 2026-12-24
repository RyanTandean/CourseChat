"""Runs slow jobs outside web requests: reading PDFs and building quizzes.

Start with: python -m api.worker
"""
import logging
import os
import tempfile
import time

from api import db
from rag.storage import bucket
from rag.study import quiz, store
from rag.study.llm import LLMError
from rag.study.marks import in_section
from rag.study.sections import missing_sections, section_passages

log = logging.getLogger("worker")
IDLE_SECONDS = 2


def ingest(job: dict) -> dict:
    from rag.ingest import ingest_pdf  # loads the embedding model, so only when needed

    key = db.course_key(job["course_id"])
    document = db.get_document(job["user_id"], job["course_id"], job["payload"]["document_id"])
    if document is None:
        return {"cancelled": True}
    path = db.storage_path(job["user_id"], document["id"])
    pdf = bucket().download(path)

    store.delete_passages(key, document["filename"])  # left by an attempt that stopped halfway
    with tempfile.TemporaryDirectory() as folder:
        local = os.path.join(folder, "upload.pdf")
        with open(local, "wb") as f:
            f.write(pdf)
        ingest_pdf(local, collection_name=key, original_filename=document["filename"],
                   use_vision=job["payload"]["read_images"], store_pdf=False)
    db.lock_notes_tables()
    if not db.set_document_status(document["id"], "ready"):
        store.delete_passages(key, document["filename"])  # deleted while being read
        return {"cancelled": True}
    store.add_sections(key, missing_sections(store.load_passages(key), store.list_sections(key)))
    return {"document_id": document["id"]}


def build_quiz(job: dict) -> dict:
    key = db.course_key(job["course_id"])
    section = store.get_section(key, job["payload"]["section_id"])
    if section is None:
        return {"cancelled": True}
    existing = [q for q in store.list_questions(key) if q["section_id"] == section["id"]]
    result = quiz.build_quiz(
        section_passages(store.load_passages(key), section), existing,
        in_section(store.list_annotations(key), section),
    )
    store.add_questions(section["id"], result.questions)
    return {"added": len(result.questions), "dropped": result.dropped}


HANDLERS = {"ingest": ingest, "quiz": build_quiz}


def run_next() -> bool:
    """Run one waiting job. Returns False if there was none."""
    job = db.claim_job()
    if job is None:
        return False
    try:
        db.finish_job(job["id"], "done", result=HANDLERS[job["kind"]](job))
    except LLMError as e:
        # not retried, because each try uses up the model quota
        db.finish_job(job["id"], "failed", error=str(e))
    except Exception:
        log.exception("Job %s (%s) failed on attempt %s", job["id"], job["kind"], job["attempts"])
        if job["attempts"] < db.MAX_ATTEMPTS:
            db.finish_job(job["id"], "queued")
        else:
            message = "Something went wrong on our side. Try again later."
            db.finish_job(job["id"], "failed", error=message)
            if job["kind"] == "ingest":
                db.set_document_status(job["payload"]["document_id"], "failed", message)
    return True


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    log.info("Worker started")
    while True:
        try:
            busy = run_next()
        except Exception:
            log.exception("Could not reach the database")
            busy = False
        if not busy:
            time.sleep(IDLE_SECONDS)


if __name__ == "__main__":
    main()
