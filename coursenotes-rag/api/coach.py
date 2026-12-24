"""Runs the coach for a course and keeps its place between requests."""
import atexit
import logging
from functools import lru_cache
from uuid import uuid4

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from api import db, settings
from rag.study import coach, store
from rag.study.llm import LLMError

log = logging.getLogger("coach")


class Busy(Exception):
    """The coach is already working on this course, or there is nothing to answer."""


@lru_cache(maxsize=1)
def _graph(engine):
    return coach.build_graph(_saver(engine))


def _saver(engine):
    if engine.dialect.name != "postgresql":
        return InMemorySaver()  # tests and sample mode
    from langgraph.checkpoint.postgres import PostgresSaver
    from psycopg.rows import dict_row
    from psycopg_pool import ConnectionPool

    pool = ConnectionPool(
        engine.url.set(drivername="postgresql").render_as_string(hide_password=False),
        min_size=0, max_size=4, open=True, check=ConnectionPool.check_connection,
        # as in store.engine(): Supabase's transaction pooler has no prepared statements
        kwargs={"autocommit": True, "prepare_threshold": None, "row_factory": dict_row},
    )
    atexit.register(pool.close)
    saver = PostgresSaver(pool)
    saver.supports_pipeline = False  # nor pipelines
    saver.setup()
    with pool.connection() as conn:  # close its tables to Supabase's public web API
        for table in ("checkpoints", "checkpoint_blobs", "checkpoint_writes", "checkpoint_migrations"):
            conn.execute(f"ALTER TABLE {table} ENABLE ROW LEVEL SECURITY")
    return saver


def _open(run: dict):
    """The graph, and the settings for this run. Nothing here comes from the model."""
    user, course = run["user_id"], run["course_id"]

    def queue_questions(section_id: int) -> bool:
        if not db.use_allowance(user, "quiz", settings.DAILY_LIMITS["quiz"]):
            return False
        db.add_job(user, course, "quiz", {"section_id": section_id})
        return True

    return _graph(store.engine()), {"configurable": {
        "thread_id": run["thread_id"], "key": db.course_key(course), "queue_questions": queue_questions,
    }}


def view(user: str, course_id: str) -> dict:
    run = db.get_coach(user, course_id)
    if run is None:
        return {"status": "idle", "error": None, "request": None, "proposal": None}
    status, error = run["status"], run["error"]
    if status == "working" and db.coach_is_stale(run):
        status, error = "failed", "The coach stopped before it finished. Try again."
    graph, config = _open(run)
    values = graph.get_state(config).values if status != "working" else {}
    if status == "failed" and values.get("proposal"):
        status = "waiting"  # a change failed, but the plan before it can still be used
    return {"status": status, "error": error, "request": (values.get("requests") or [None])[0],
            "proposal": values.get("proposal") if status == "waiting" else None}


def start(user: str, course_id: str, request: str) -> dict:
    old = db.get_coach(user, course_id)
    run = db.claim_coach(user, course_id, old, uuid4().hex)
    if run is None:
        raise Busy
    if old:
        _graph(store.engine()).checkpointer.delete_thread(old["thread_id"])
    _run(run, {"requests": [request]})
    return view(user, course_id)


def decide(user: str, course_id: str, decision: dict) -> dict:
    """Answer the proposal. Returns the view, with the outcome if it was accepted."""
    old = db.get_coach(user, course_id)
    if view(user, course_id)["status"] != "waiting":
        raise Busy
    run = db.claim_coach(user, course_id, old, old["thread_id"])
    if run is None:
        raise Busy  # a second click
    graph, config = _open(run)
    state = graph.get_state(config)
    if state.interrupts:
        step = Command(resume=decision)
    else:
        # an earlier answer failed partway, so put this one in its place
        graph.update_state(config, coach.decided(state.values, decision), as_node="approve")
        step = None
    outcome = _run(run, step).get("outcome")
    if outcome is None:
        return view(user, course_id)
    forget(user, course_id)
    return {**view(user, course_id), "outcome": outcome}


def forget(user: str, course_id: str) -> None:
    if run := db.get_coach(user, course_id):
        _graph(store.engine()).checkpointer.delete_thread(run["thread_id"])
        db.delete_coach(user, course_id)


def _run(run: dict, step) -> dict:
    graph, config = _open(run)
    values, error = {}, None
    try:
        values = graph.invoke(step, config)
    except LLMError as e:
        error = str(e)
    except Exception:
        log.exception("Coach failed")
        error = "Something went wrong on our side. Try again."
    if not db.finish_coach(run, "failed" if error else "waiting", error):
        graph.checkpointer.delete_thread(run["thread_id"])  # the course was deleted meanwhile
    return values
