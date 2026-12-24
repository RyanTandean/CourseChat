"""The coach: the real graph, agent loop and saved state, with a scripted model."""
from datetime import date, timedelta
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from sqlalchemy import text

from api import coach as api_coach
from api import db, main, settings
from rag import retriever
from rag.study import coach, store
from test_api import ANN, BEN, add_course, ann, as_user, client, files  # noqa: F401  (fixtures)

TODAY = date.today()


def day(offset):
    return str(TODAY + timedelta(days=offset))


def draft(section, **changes):
    return {"summary": "Start with sums.", "exam_date": day(5), "coverage": [], "questions": [],
            "days": [{"day": day(0), "steps": [{"section_id": section, "task": "read", "minutes": 30}]}], **changes}


class Model(GenericFakeChatModel):
    def bind_tools(self, tools, **_):
        return self


@pytest.fixture
def script(monkeypatch):
    """script(("tool", {args}), ...) sets the model's next tool calls. Returns the prompts it saw."""
    seen = []

    def use(*calls):
        replies = iter(AIMessage("", tool_calls=[{"name": n, "args": a, "id": str(i)}]) for i, (n, a) in enumerate(calls))

        class Recorder(Model):
            def _generate(self, messages, *args, **kwargs):
                seen.append("\n".join(str(m.content) for m in messages))
                return super()._generate(messages, *args, **kwargs)

        model = Recorder(messages=replies)
        monkeypatch.setattr(coach, "chat_model", lambda: model)
        return seen
    return use


def ask(client, ann, message="Midterm in 5 days"):
    return client.post(f"/courses/{ann['course_id']}/coach", headers=as_user(ANN), json={"message": message})


def decide(client, ann, **decision):
    return client.post(f"/courses/{ann['course_id']}/coach/decision", headers=as_user(ANN), json=decision)


def current(client, ann):
    return client.get(f"/courses/{ann['course_id']}/coach", headers=as_user(ANN)).json()


def test_nothing_changes_until_accepted(client, ann, script):
    s, key = ann["section_id"], db.course_key(ann["course_id"])
    seen = script(("look_at_section", {"section_id": s}), ("Proposal", draft(
        s, coverage=[{"section_id": s, "coverage": "covered", "quote": "I finished sums"}],
        questions=[{"section_id": s, "reason": "Only one so far."}])))
    message = "Midterm in 5 days. I finished sums"
    reply = ask(client, ann, message).json()
    assert reply["status"] == "waiting" and reply["request"] == message
    assert reply["proposal"]["coverage"] == [{"section_id": s, "coverage": "covered", "reason": "You said: “I finished sums”"}]
    assert 'confusing: "two sets" (comment: Why?)' in seen[1] and "Recently missed: [\"When?\"]" in seen[1]
    assert store.get_exam_date(key) is None and store.get_study_plan(key) is None
    assert store.get_section(key, s)["coverage"] == "not_yet"
    assert current(client, ann) == reply

    api_coach._graph.cache_clear() if store.engine().dialect.name == "postgresql" else None  # as after a restart
    done = decide(client, ann, accepted=["exam_date", "days", f"questions:{s}"]).json()
    assert done["status"] == "idle" and len(done["outcome"]) == 3
    assert store.get_exam_date(key) == TODAY + timedelta(days=5)
    assert store.get_section(key, s)["coverage"] == "not_yet"  # left unticked
    assert db.claim_job()["payload"] == {"section_id": s}
    plan = client.get(f"/courses/{ann['course_id']}/plan", headers=as_user(ANN)).json()["study_plan"]
    assert plan["days"][0]["steps"][0]["section_id"] == s
    assert decide(client, ann, accepted=["days"]).status_code == 409


def test_bad_draft_goes_back_with_the_reason(client, ann, script):
    s = ann["section_id"]
    seen = script(("Proposal", draft(s, days=[{"day": day(9), "steps": [{"section_id": 999, "task": "read", "minutes": 30}]}])),
                  ("Proposal", draft(s)))
    assert ask(client, ann).json()["status"] == "waiting"
    assert "There is no section 999" in seen[1] and "after the exam" in seen[1]


def test_gives_up_after_too_many_bad_drafts(client, ann, script):
    script(*[("Proposal", draft(ann["section_id"], exam_date=day(-1)))] * 9)
    reply = ask(client, ann).json()
    assert reply["status"] == "failed" and "could not make a plan" in reply["error"]
    assert reply["proposal"] is None


def test_agent_cannot_loop_forever(client, ann, script):
    seen = script(*[("look_at_section", {"section_id": 1})] * 50)
    assert ask(client, ann).json()["status"] == "failed"
    assert len(seen) == coach.MAX_MODEL_CALLS


def test_asking_for_a_change(client, ann, script):
    s = ann["section_id"]
    seen = script(("Proposal", draft(s)), ("Proposal", draft(s, summary="Shorter.")))
    ask(client, ann)
    reply = decide(client, ann, change="Make it shorter").json()
    assert reply["proposal"]["summary"] == "Shorter."
    assert "Make it shorter" in seen[1] and "Start with sums." in seen[1] and "Midterm in 5 days" in seen[1]


def test_failed_change_keeps_the_earlier_proposal(client, ann, script, monkeypatch):
    script(("Proposal", draft(ann["section_id"])))
    ask(client, ann)
    monkeypatch.setattr(coach, "propose", MagicMock(side_effect=RuntimeError("down")))
    reply = decide(client, ann, change="Shorter").json()
    assert reply["error"] and reply["proposal"]["summary"] == "Start with sums."
    assert decide(client, ann, accepted=["exam_date"]).json()["outcome"] == ["Exam date saved."]
    assert store.get_study_plan(db.course_key(ann["course_id"])) is None


def test_new_choice_replaces_one_that_failed_partway(client, ann, script, monkeypatch):
    script(("Proposal", draft(ann["section_id"])))
    ask(client, ann)
    with monkeypatch.context() as m:
        m.setattr(store, "set_study_plan", MagicMock(side_effect=RuntimeError("down")))
        assert decide(client, ann, accepted=["days"]).json()["status"] == "waiting"
    assert decide(client, ann, accepted=["exam_date"]).json()["outcome"] == ["Exam date saved."]


def test_only_one_request_at_a_time(client, ann):
    run = db.claim_coach(ANN, ann["course_id"], None, "t")
    assert current(client, ann)["status"] == "working"
    assert ask(client, ann).status_code == 409
    assert decide(client, ann, accepted=["days"]).status_code == 409
    db.finish_coach(run, "waiting", None)
    old = db.get_coach(ANN, ann["course_id"])
    assert db.claim_coach(ANN, ann["course_id"], old, "t")
    assert not db.claim_coach(ANN, ann["course_id"], old, "t")  # a second click with the same view


def test_stopped_run_can_be_restarted(client, ann, script, monkeypatch):
    db.claim_coach(ANN, ann["course_id"], None, "t")
    monkeypatch.setattr(db, "COACH_STALE_AFTER", timedelta(seconds=-1))
    assert current(client, ann)["status"] == "failed"
    script(("Proposal", draft(ann["section_id"])))
    assert ask(client, ann).json()["status"] == "waiting"


def test_question_limit_is_respected(client, ann, script, monkeypatch):
    monkeypatch.setitem(settings.DAILY_LIMITS, "quiz", 0)
    s = ann["section_id"]
    script(("Proposal", draft(s, questions=[{"section_id": s, "reason": "Few."}])))
    ask(client, ann)
    assert "today's limit" in decide(client, ann, accepted=[f"questions:{s}"]).json()["outcome"][0]
    assert db.claim_job() is None


def test_tools_only_see_this_course(client, ann, monkeypatch):
    other = db.course_key(add_course(client, BEN))
    searched = []
    page = SimpleNamespace(metadata={"source": "notes.pdf", "page": 1}, page_content="Sums.")
    monkeypatch.setattr(retriever, "search", lambda key, q, n: searched.append(key) or [page])
    look, search = coach._tools(other)
    assert look(ann["section_id"]) == "There is no section with that number."
    assert "section none" in search("sums") and searched == [other]
    assert f"section [{ann['section_id']}] Sums" in coach._tools(db.course_key(ann["course_id"]))[1]("sums")


@pytest.mark.parametrize("how", ["discard", "course", "account"])
def test_deleting_leaves_no_saved_state(client, ann, script, monkeypatch, how):
    monkeypatch.setattr(main, "client", MagicMock())
    script(("Proposal", draft(ann["section_id"])))
    ask(client, ann)
    thread = {"configurable": {"thread_id": db.get_coach(ANN, ann["course_id"])["thread_id"]}}
    saver = api_coach._graph(store.engine()).checkpointer
    assert saver.get_tuple(thread)
    path = {"discard": f"/courses/{ann['course_id']}/coach", "course": f"/courses/{ann['course_id']}", "account": "/me"}[how]
    assert client.delete(path, headers=as_user(ANN)).status_code == 204
    assert saver.get_tuple(thread) is None and db.get_coach(ANN, ann["course_id"]) is None


def test_course_deleted_while_the_coach_works(client, ann, monkeypatch):
    def slow(*_):
        db.delete_course(ANN, ann["course_id"])
        return draft(ann["section_id"])
    monkeypatch.setattr(coach, "propose", slow)
    ask(client, ann)
    assert db.get_coach(ANN, ann["course_id"]) is None


def test_saved_state_is_closed_to_supabases_public_api(client):
    if store.engine().dialect.name != "postgresql":
        pytest.skip("needs Postgres")
    api_coach._graph.cache_clear()
    api_coach._graph(store.engine())
    with store.engine().connect() as conn:
        rows = conn.execute(text("SELECT relname, relrowsecurity FROM pg_class WHERE relkind = 'r' AND relname LIKE 'checkpoint%'")).all()
    assert len(rows) == 4 and all(on for _, on in rows)


SECTIONS = [{"id": 1, "coverage": "covered"}, {"id": 2, "coverage": "excluded"}]


@pytest.mark.parametrize("changes, problem", [
    ({"exam_date": day(-1)}, "in the past"),
    ({"days": [{"day": day(-1), "steps": []}]}, "in the past"),
    ({"days": [{"day": day(1), "steps": []}] * 2}, "Use each day once"),
    ({"days": [{"day": day(1), "steps": [{"section_id": 2}]}]}, "not on the exam"),
    ({"coverage": [{"section_id": 1, "coverage": "excluded", "quote": "skip sums"}]}, "not on the exam"),
    ({"questions": [{"section_id": 2}]}, "not on the exam"),
    ({"days": [], "exam_date": None}, "empty"),
    ({"days": [], "exam_date": None, "coverage": [{"section_id": 1, "coverage": "covered", "quote": "skip sums"}]}, "empty"),
])
def test_check(changes, problem):
    _, problems = coach.check_draft(draft(1, **changes), SECTIONS, None, TODAY, ["Please skip sums"])
    assert any(problem in p for p in problems)


def test_check_drops_changes_that_change_nothing():
    result, problems = coach.check_draft(
        draft(1, coverage=[{"section_id": 1, "coverage": "covered", "quote": "skip sums"}]), SECTIONS,
        TODAY + timedelta(days=5), TODAY, ["Please skip sums"])
    assert not problems and result["coverage"] == [] and result["exam_date"] is None


@pytest.mark.parametrize("quote, kept", [
    ("i finished  SUMS", True), ("Will be read before the midterm", False), ("", False), ("I", False),
])
def test_coverage_needs_the_students_own_words(quote, kept):
    sections = [{"id": 1, "coverage": "not_yet"}]
    result, problems = coach.check_draft(
        draft(1, coverage=[{"section_id": 1, "coverage": "covered", "quote": quote}]),
        sections, None, TODAY, ["Midterm Friday", "I finished sums."])
    assert not problems and bool(result["coverage"]) is kept
