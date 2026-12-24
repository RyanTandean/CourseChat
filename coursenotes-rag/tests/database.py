"""A clean database per test: SQLite, or Postgres if TEST_DATABASE_URL is set."""
import os

from sqlalchemy import create_engine
from sqlalchemy.engine import make_url
from sqlalchemy.pool import StaticPool

import api.db  # noqa: F401  (adds its tables to store.metadata)
from rag.study import store

URL = os.getenv("TEST_DATABASE_URL")
if URL and make_url(URL).host not in ("localhost", "127.0.0.1"):
    raise RuntimeError("TEST_DATABASE_URL is wiped by the tests, so it must be a local database.")

_postgres = create_engine(URL) if URL else None


def fresh_engine():
    if _postgres is None:
        engine = create_engine(
            "sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False}
        )
    else:
        engine = _postgres
        store.metadata.drop_all(engine)
        store._langchain.drop_all(engine)
    store.metadata.create_all(engine)
    store._langchain.create_all(engine)
    return engine
