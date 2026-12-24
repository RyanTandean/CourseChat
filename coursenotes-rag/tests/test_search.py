"""Hybrid search. The keyword half runs only on Postgres, so set TEST_DATABASE_URL to test it."""
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from langchain_core.documents import Document
from sqlalchemy import insert
from sqlalchemy.exc import OperationalError

from database import fresh_engine
from rag import retriever
from rag.study import store


def passage(text, page=1):
    return Document(page_content=text, metadata={"source": "n.pdf", "page": page})


@pytest.fixture
def notes(monkeypatch):
    monkeypatch.setattr(store, "_engine", fresh_engine())
    if store.engine().dialect.name != "postgresql":
        pytest.skip("needs Postgres")
    texts = {"mine": ["The Sum Lemma needs disjoint sets.", "Sets and more sets of sets.", "Sets have a size."],
             "other": ["The Sum Lemma, from someone else's notes."]}
    with store.engine().begin() as conn:
        for course, items in texts.items():
            conn.execute(insert(store._collections).values(uuid=course, name=course))
            for i, item in enumerate(items):
                conn.execute(insert(store._embeddings).values(
                    id=f"{course}{i}", collection_id=course, document=item, cmetadata={"source": "n.pdf", "page": i + 1}))


def test_rare_words_count_most_and_only_this_course_is_searched(notes):
    found = [r["document"] for r in store.keyword_search("mine", "What do sets have to do with the lemmas?", 9)]
    assert found[0] == "The Sum Lemma needs disjoint sets."
    assert len(found) == 3


@pytest.mark.parametrize("query", ["", "the of and", "zebra", "'; DROP TABLE x; --", "a & | ! <-> :*", r"\(x^2\) 'quoted' \\"])
def test_odd_queries_are_harmless(notes, query):
    assert store.keyword_search("mine", query, 5) == []


def test_combined_order():
    a, b, c, d = (passage(t) for t in "abcd")
    merged = retriever.combine([[a, b, c], [d, c, d]])
    assert [m.page_content for m in merged] == ["c", "a", "d", "b"]  # in both lists, then by place
    assert len(retriever.combine([[passage("same", 1), passage("same", 2)]])) == 2  # different pages


def test_keyword_failure_falls_back_to_meaning(monkeypatch):
    monkeypatch.setattr(store, "keyword_search", MagicMock(side_effect=OperationalError("x", {}, Exception())))
    db = SimpleNamespace(similarity_search=lambda query, k: [passage("a"), passage("b")])
    assert [d.page_content for d in retriever.search("mine", "q", 1, db)] == ["a"]
