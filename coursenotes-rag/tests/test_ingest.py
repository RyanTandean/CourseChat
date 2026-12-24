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
