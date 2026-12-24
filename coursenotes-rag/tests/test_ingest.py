from types import SimpleNamespace
from unittest.mock import MagicMock

import fitz
import psycopg
import pytest

from rag import ingest

PLACEHOLDER = "==> picture [100 x 50] intentionally omitted <=="


# ── Bug 1: LaTeX must survive being spliced into the page text ──────────────

@pytest.mark.parametrize("latex", [
    r"\[\sum_{i=1}^{k} x^i\]",
    r"\(\frac{1}{2}\)",
    r"\(\Phi_S(x)\)",
    r"\(\binom{n}{k}\)",
    r"\(\1 \g<0>\)",
])
def test_vision_latex_is_inserted_unchanged(monkeypatch, latex):
    doc = fitz.open()
    page = doc.new_page()
    pixmap = fitz.Pixmap(fitz.csRGB, fitz.IRect(0, 0, 10, 10))
    pixmap.clear_with(255)
    page.insert_image(fitz.Rect(0, 0, 50, 50), pixmap=pixmap)

    groq = MagicMock()
    groq.chat.completions.create.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=latex))]
    )
    monkeypatch.setattr(ingest, "groq_client", groq)

    result = ingest.describe_page_images(f"before {PLACEHOLDER} after", page, doc)

    assert result == f"before {latex} after"


# ── Bug 2: uploading the same file twice must not add rows ──────────────────

class FakeDatabase:
    """Stands in for Postgres, holding (course, filename) for each passage."""

    def __init__(self):
        self.rows = []
        self.error = None

    def connect(self, *args, **kwargs):
        if self.error:
            raise self.error
        conn, cur = MagicMock(), MagicMock()
        conn.__enter__.return_value = conn
        conn.cursor.return_value = cur
        cur.__enter__.return_value = cur

        def execute(sql, params):
            found = tuple(params) in self.rows
            cur.fetchone.return_value = (found,)

        cur.execute.side_effect = execute
        conn.execute.side_effect = lambda sql, params: (execute(sql, params), cur)[1]
        return conn


@pytest.fixture
def database(monkeypatch, tmp_path):
    db = FakeDatabase()

    def from_documents(chunks, embeddings, connection, collection_name):
        db.rows += [(collection_name, c.metadata["source"]) for c in chunks]
        return MagicMock()

    # spec matters: like the installed PGVector, this fake has no .get()
    vectorstore = MagicMock(return_value=MagicMock(spec=["similarity_search"]))
    vectorstore.from_documents.side_effect = from_documents
    monkeypatch.setattr(ingest, "PGVector", vectorstore)
    monkeypatch.setattr(ingest, "PDF_STORAGE_PATH", str(tmp_path / "stored"))
    monkeypatch.setattr(psycopg, "connect", db.connect)
    return db


@pytest.fixture
def pdf(tmp_path):
    path = tmp_path / "lecture1.pdf"
    doc = fitz.open()
    doc.new_page().insert_text((72, 72), "A generating series encodes a sequence.")
    doc.save(path)
    doc.close()
    return str(path)


def test_uploading_same_file_twice_adds_no_rows(database, pdf):
    _, skipped, _ = ingest.ingest_pdf(pdf, "MATH239", use_vision=False)
    assert not skipped
    after_first = list(database.rows)
    assert after_first

    _, skipped, _ = ingest.ingest_pdf(pdf, "MATH239", use_vision=False)
    assert skipped
    assert database.rows == after_first


def test_same_filename_in_another_course_is_not_a_duplicate(database, pdf):
    ingest.ingest_pdf(pdf, "MATH239", use_vision=False)
    _, skipped, _ = ingest.ingest_pdf(pdf, "STAT230", use_vision=False)
    assert not skipped


def test_first_ever_upload_works_before_tables_exist(database, pdf):
    database.error = psycopg.errors.UndefinedTable("no such table")
    _, skipped, _ = ingest.ingest_pdf(pdf, "MATH239", use_vision=False)
    assert not skipped


def test_failed_duplicate_check_stops_the_upload(database, pdf):
    database.error = psycopg.OperationalError("database is down")
    with pytest.raises(psycopg.OperationalError):
        ingest.ingest_pdf(pdf, "MATH239", use_vision=False)
    assert database.rows == []
