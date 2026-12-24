"""The study loop, run against a real database with a scripted model."""
import json
from datetime import date, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from sqlalchemy import insert

from database import fresh_engine
from rag.study import grading, llm, progress, quiz, schedule, store
from rag.study.marks import is_excluded
from rag.study.sections import build_sections, missing_sections, section_passages
from rag.study.views import sections_up_to, table_changes

NOTES = {
    1: "A generating series encodes a sequence of numbers as the coefficients of a formal power series.",
    2: "The Sum Lemma applies only when the two sets are disjoint, so no element is counted twice.",
    3: "The Product Lemma says the series of a Cartesian product is the product of the two series.",
}
NOW = datetime(2026, 3, 10, 17)
TODAY = progress.local_day(NOW)


@pytest.fixture
def db(monkeypatch):
    engine = fresh_engine()
    monkeypatch.setattr(store, "_engine", engine)
    with engine.begin() as conn:
        conn.execute(insert(store._collections), [{"uuid": "a", "name": "MATH239"}, {"uuid": "b", "name": "STAT230"}])
        rows = [
            {"collection_id": "a", "document": text,
             "cmetadata": {"source": "notes.pdf", "page": page, "section": {1: "Series", 3: "Products"}.get(page, "")}}
            for page, text in NOTES.items()
        ]
        rows.append(dict(rows[0]))  # an old duplicate
        rows.append({"collection_id": "b", "document": "Other course", "cmetadata": {"source": "s.pdf", "page": 1}})
        conn.execute(insert(store._embeddings), [{"id": str(i), **r} for i, r in enumerate(rows)])
    return engine


def add_course(coverage="covered", count=1):
    """One section with some questions. Returns its id."""
    store.add_sections("MATH239", build_sections(store.load_passages("MATH239"))[:1])
    section = store.list_sections("MATH239")[0]
    store.update_section(section["id"], now=NOW, coverage=coverage)
    store.add_questions(section["id"], [
        {"kind": "multiple_choice", "question": f"Question {i}", "options": ["a", "b", "c", "d"],
         "answer": "a", "explanation": "Because.", "page": 1, "quote": NOTES[1]} for i in range(count)
    ], NOW)
    return section["id"]


def state():
    return store.list_sections("MATH239"), store.list_questions("MATH239"), store.list_attempts("MATH239")


# ── Notes and sections ──────────────────────────────────────────────────────

def test_passages_are_distinct_and_from_one_course(db):
    assert [(p["page"], p["text"]) for p in store.load_passages("MATH239")] == list(NOTES.items())


def test_sections_follow_headings(db):
    found = build_sections(store.load_passages("MATH239"))
    assert [(s["title"], s["start_page"], s["end_page"]) for s in found] == [("Series", 1, 2), ("Products", 3, 3)]
    assert [p["page"] for p in section_passages(store.load_passages("MATH239"), found[0])] == [1, 2]
    assert missing_sections(store.load_passages("MATH239"), found) == []


def test_files_without_headings_are_split_by_page():
    pages = [{"source": "x.pdf", "page": p, "text": "", "section": ""} for p in range(1, 24)]
    assert [(s["start_page"], s["end_page"]) for s in build_sections(pages)] == [(1, 10), (11, 20), (21, 23)]


def test_pages_before_the_first_heading_are_kept():
    pages = [{"source": "x.pdf", "page": p, "text": "", "section": "One" if p == 3 else ""} for p in (1, 2, 3)]
    assert [(s["title"], s["start_page"], s["end_page"]) for s in build_sections(pages)] == [
        ("Opening pages", 1, 2), ("One", 3, 3)]


# ── Model replies ───────────────────────────────────────────────────────────

@pytest.mark.parametrize("reply, expected", [
    (r'{"a": "\\(\\frac{1}{2}\\)"}', r"\(\frac{1}{2}\)"),
    (r'{"a": "\(\frac{1}{2} \times \beta\)"}', r"\(\frac{1}{2} \times \beta\)"),
    (r'{"a": "\sum \rho \neq \underline{x}"}', r"\sum \rho \neq \underline{x}"),
    (r'{"a": "one\ntwo \u03a3"}', "one\ntwo Σ"),
])
def test_latex_survives_json(reply, expected):
    assert llm.parse_json(reply)["a"] == expected


@pytest.mark.parametrize("reply", ["", "not json", "[1]"])
def test_unusable_replies_raise_a_clear_error(reply):
    with pytest.raises(llm.LLMError):
        llm.parse_json(reply)


def test_request_limit():
    limit = llm.RequestLimit(1)
    limit.use()
    with pytest.raises(llm.LLMError):
        limit.use()


# ── Quiz builder ────────────────────────────────────────────────────────────

def draft(n=1, **changes):
    return {
        "kind": "multiple_choice", "question": {1: "1: What must be true of the two sets?", 2: "2: When may the Sum Lemma be used?"}[n],
        "options": ["disjoint", "equal", "infinite", "empty"], "answer_index": 0,
        "explanation": "Otherwise elements are counted twice.", "page": 2,
        "quote": "applies only when the two sets are disjoint", **changes,
    }


def script_model(monkeypatch, drafts, answer=lambda item: "disjoint", grade="correct", wrong=False, **extra):
    """Fake model: each entry in drafts is one round. Returns the prompts it was sent."""
    prompts, rounds = [], iter(drafts)

    def reply(prompt, limit, **_):
        limit.use()
        prompts.append(prompt)
        if prompt.startswith("Write"):
            batch = next(rounds)
            if isinstance(batch, Exception):
                raise batch
            return {"questions": batch}
        items = json.loads(prompt.split("Items:\n")[1])
        if prompt.startswith("Grade"):
            return {"results": [{"id": i["id"], "grade": grade, "feedback": "Because."} for i in items]}
        if prompt.startswith("Each item"):
            return {"results": [{"id": i["id"], "example": "Take {1}.", "wrong": wrong} for i in items]}
        return {"answers": [
            {"id": i["id"], "right": [n for n, o in enumerate(i["options"]) if o in answer(i)], **extra}
            if "options" in i else {"id": i["id"], "answer": answer(i)} for i in items
        ]}

    monkeypatch.setattr(quiz, "complete_json", reply)
    monkeypatch.setattr(grading, "complete_json", reply)
    return prompts


PASSAGES = [{"source": "notes.pdf", "page": p, "text": t, "section": ""} for p, t in NOTES.items()]


def test_good_questions_pass(monkeypatch):
    short = draft(2, kind="short_answer", answer="They must be disjoint.")
    script_model(monkeypatch, [[draft(1), short]])
    result = quiz.build_quiz(PASSAGES, [], count=2)
    assert [q["kind"] for q in result.questions] == ["multiple_choice", "short_answer"]
    assert result.questions[0]["answer"] == "disjoint"
    assert result.dropped == []


@pytest.mark.parametrize("changes, reason", [
    ({"quote": "applies whenever the two sets overlap"}, "not on page 2"),
    ({"page": 3}, "not on page 3"),
    ({"page": 99}, "not in the notes"),
    ({"page": None}, "not in the notes"),
    ({"quote": "sets"}, "too short"),
    ({"options": ["disjoint", "equal", "equal", "empty"]}, "repeated"),
    ({"options": ["disjoint", "equal"]}, "4 options"),
    ({"answer_index": 7}, "one correct option"),
    ({"answer_index": True}, "one correct option"),
    ({"explanation": ""}, "missing"),
    ({"kind": "short_answer"}, "no answer"),
])
def test_code_checks_reject_bad_questions(changes, reason):
    pages = {p["page"]: [p["text"]] for p in PASSAGES}
    question, problem = quiz.check_with_code(draft(**changes), pages, [])
    assert question is None and reason in problem


def test_quote_check_ignores_markdown_but_not_signs():
    pages = {1: ["So the **series** is  1 / (1 _- x_ ) for this set"]}
    good = draft(page=1, quote="the series is 1/(1 - x) for this set")
    bad = draft(page=1, quote="the series is 1/(1 + x) for this set")
    assert quiz.check_with_code(good, pages, [])[1] is None
    assert "not on page" in quiz.check_with_code(bad, pages, [])[1]


def test_near_copies_are_rejected():
    pages = {p["page"]: [p["text"]] for p in PASSAGES}
    assert "nearly the same" in quiz.check_with_code(draft(), pages, [draft()["question"] + "?"])[1]


def test_wrong_answer_is_caught_then_replaced(monkeypatch):
    prompts = script_model(monkeypatch, [[draft(1, answer_index=1)], [draft(2)]])
    result = quiz.build_quiz(PASSAGES, [], count=1)
    assert [q["question"][0] for q in result.questions] == ["2"]
    assert "different answer" in prompts[2]        # the retry says what went wrong
    assert "answer_index\": 1" not in prompts[1]   # the checker never sees the draft's answer


def test_question_with_two_right_answers_is_dropped(monkeypatch):
    script_model(monkeypatch, [[draft(1)], [draft(2)]], answer=lambda item: ["disjoint", "empty"])
    assert quiz.build_quiz(PASSAGES, [], count=1).questions == []


def test_answer_with_a_counterexample_is_dropped(monkeypatch):
    prompts = script_model(monkeypatch, [[draft(1)], [draft(2)]], wrong=True)
    result = quiz.build_quiz(PASSAGES, [], count=1)
    assert result.questions == [] and "Take {1}." in result.dropped[0]
    assert "Take {1}." in prompts[3]  # the redraft is told why


def test_cut_off_reply_is_retried_once(monkeypatch):
    error = llm.BadRequestError("json_validate_failed", response=MagicMock(), body=None)
    client = MagicMock()
    client.chat.completions.create.side_effect = [error, error]
    monkeypatch.setattr(llm, "Groq", lambda **_: client)
    with pytest.raises(llm.LLMError):
        llm.complete_json("hi", llm.RequestLimit(5))
    assert client.chat.completions.create.call_count == 2


def test_repeated_idea_is_dropped(monkeypatch):
    script_model(monkeypatch, [[draft(1), draft(2)], []], repeats=0)
    result = quiz.build_quiz(PASSAGES, [], count=2)
    assert [q["question"][0] for q in result.questions] == ["1"]


def test_repeat_of_a_dropped_question_is_kept(monkeypatch):
    script_model(monkeypatch, [[draft(1, answer_index=1), draft(2)], []], repeats=0)
    assert [q["question"][0] for q in quiz.build_quiz(PASSAGES, [], count=2).questions] == ["2"]


def test_model_errors_do_not_reach_the_student(monkeypatch):
    error = llm.RateLimitError("limit reached in organization org_secret", response=MagicMock(), body=None)
    client = MagicMock()
    client.chat.completions.create.side_effect = error
    monkeypatch.setattr(llm, "Groq", lambda **_: client)
    with pytest.raises(llm.LLMError) as raised:
        llm.complete_json("hi", llm.RequestLimit(1))
    assert "org_secret" not in str(raised.value) and "usage limit" in str(raised.value)


def test_questions_that_fail_twice_are_dropped(monkeypatch):
    prompts = script_model(monkeypatch, [[draft(1)], [draft(2)]], answer=lambda item: "none")
    result = quiz.build_quiz(PASSAGES, [], count=1)
    assert result.questions == [] and len(result.dropped) == 1
    assert len(prompts) == 4


def test_short_answer_that_disagrees_is_dropped(monkeypatch):
    short = [draft(n, kind="short_answer", answer="They must be equal.") for n in (1, 2)]
    script_model(monkeypatch, [[short[0]], [short[1]]], grade="partly")
    assert quiz.build_quiz(PASSAGES, [], count=1).questions == []


def test_good_questions_are_kept_if_the_retry_fails(monkeypatch):
    script_model(monkeypatch, [[draft(1)], llm.LLMError("rate limit")])
    assert len(quiz.build_quiz(PASSAGES, [], count=2).questions) == 1


def test_section_without_text_gives_a_clear_error():
    with pytest.raises(llm.LLMError, match="no readable text"):
        quiz.build_quiz([{**PASSAGES[0], "text": "Page 1"}], [])


def test_malformed_grader_reply(monkeypatch):
    monkeypatch.setattr(grading, "complete_json", lambda prompt, limit: {"results": [{"id": 0, "grade": "great"}]})
    with pytest.raises(llm.LLMError):
        grading.grade({"kind": "short_answer", "question": "q", "answer": "a"}, "r", "page")


# ── Marks ───────────────────────────────────────────────────────────────────

def mark(kind, page=2, quote="", **more):
    return {"source": "notes.pdf", "page": page, "kind": kind, "quote": quote, "comment": "", "created_at": NOW, **more}


@pytest.mark.parametrize("marks, expected", [
    ([], False),
    ([mark("excluded")], True),
    ([mark("excluded", page=1)], False),
    ([mark("important")], False),
    ([mark("excluded", quote="The Sum Lemma applies only when the two sets are disjoint, so")], True),
    ([mark("excluded", quote="only when the two sets are")], True),
    ([mark("excluded", quote="no element is counted twice")], False),
    ([mark("excluded", quote="the two")], False),
], ids=["none", "page", "other page", "other kind", "around", "inside", "elsewhere", "too short"])
def test_what_counts_as_excluded(marks, expected):
    assert is_excluded("notes.pdf", 2, "applies only when the two sets are disjoint", marks) is expected


def test_new_questions_follow_marks(monkeypatch):
    prompts = script_model(monkeypatch, [[draft(1)], [draft(2, page=3, quote="The Product Lemma says the series")]])
    marks = [mark("excluded", quote="only when the two sets are disjoint"), mark("confusing", 3, "product of the two series"),
             mark("excluded", 1)]
    result = quiz.build_quiz(PASSAGES, [], marks, count=1)
    assert [q["page"] for q in result.questions] == [3]
    assert 'Prefer these parts: ["product of the two series"]' in prompts[0]
    assert "[Page 1]" not in prompts[0]
    assert "not on the exam" in prompts[1]


def test_section_marked_as_not_on_the_exam_gives_a_clear_error():
    with pytest.raises(llm.LLMError, match="not on the exam"):
        quiz.build_quiz(PASSAGES[:1], [], [mark("excluded", 1)])


def test_a_mark_recommends_its_section_until_practised(db):
    add_course(count=3)
    answer_all(1)
    tomorrow = NOW + timedelta(days=1)
    sections, questions, attempts = state()
    questions[2]["page"] = 2
    old, new = mark("important", created_at=NOW - timedelta(hours=1)), mark("confusing", created_at=tomorrow)
    day = progress.local_day(tomorrow)
    assert progress.recommend(sections, questions, attempts, day, [old])[0] == []
    [row] = progress.recommend(sections, questions, attempts, day, [old, new])[0]
    assert row.kind == "flagged" and row.reason == "You marked part of page 2 as confusing"
    assert row.question_ids[0] == questions[2]["id"]


def test_excluded_questions_are_not_asked(db):
    add_course(count=1)
    now, _ = progress.recommend(*state(), TODAY, [mark("excluded", 1)])
    assert [r.question_ids for r in now] == [[]]


# ── Scheduling ──────────────────────────────────────────────────────────────

def test_better_answers_wait_longer():
    due = [schedule.review(None, score, NOW)[1] for score in (0, 1)]
    assert NOW < due[0] < due[1]


def test_reviews_are_brought_forward_to_before_the_exam():
    card = None
    for _ in range(4):
        card, due = schedule.review(card, 1, NOW)
    exam = TODAY + timedelta(days=2)
    assert schedule.review(None, 1, NOW, exam)[1].date() == TODAY + timedelta(days=1)


def test_overruling_reschedules_as_if_correct(db):
    add_course(count=2)
    wrong, right = store.list_questions("MATH239")
    attempt = store.record_attempt(wrong["id"], "b", 0, "", now=NOW)
    store.record_attempt(right["id"], "a", 1, "", now=NOW)
    store.overrule(attempt)
    first, second = store.list_questions("MATH239")
    assert first["due"] == second["due"]
    saved = store.list_attempts("MATH239")[0]
    assert saved["score"] == 1 and saved["overruled"]


# ── Recommendations: one test for every row of the plan's two tables ─────────

def placed(today=TODAY):
    now, later = progress.recommend(*state(), today)
    return (now + later)[0], bool(now)


def answer_all(score, when=NOW):
    for q in store.list_questions("MATH239"):
        store.record_attempt(q["id"], "a", score, "", now=when)


def test_due_for_review(db):
    add_course()
    answer_all(1)
    row, recommended = placed(TODAY + timedelta(days=6))
    assert recommended and row.kind == "due" and row.reason == "Last correct 6 days ago"


def test_weak_topic(db):
    add_course(count=5)
    ids = [q["id"] for q in store.list_questions("MATH239")]
    for i, question_id in enumerate(ids[:4]):
        store.record_attempt(question_id, "a", 1 if i < 2 else 0, "", now=NOW)
    row, recommended = placed()
    assert recommended and row.kind == "weak" and row.reason == "2 of your last 4 were right"
    assert row.question_ids == ids[4:]  # nothing already answered today


def test_covered_but_untested(db):
    add_course()
    row, recommended = placed(TODAY + timedelta(days=1))
    assert recommended and row.kind == "untested" and "yesterday" in row.reason


def test_marked_by_student(db):
    section = add_course(count=3)
    answer_all(1)
    store.update_section(section, flag="confusing")
    row, recommended = placed(TODAY + timedelta(days=1))
    assert recommended and row.kind == "flagged" and "confusing" in row.reason


def test_not_covered_yet(db):
    add_course(coverage="not_yet")
    row, recommended = placed()
    assert not recommended and row.kind == "not_yet"


def test_not_on_the_exam_even_when_due(db):
    section = add_course()
    answer_all(0)
    store.update_section(section, coverage="excluded")
    row, recommended = placed(TODAY + timedelta(days=30))
    assert not recommended and row.kind == "excluded"


def test_solid_and_not_due(db):
    add_course(count=3)
    answer_all(1)
    row, recommended = placed(TODAY + timedelta(days=1))
    assert not recommended and row.reason.startswith("Next review on ")


def test_finished_for_today(db):
    add_course()
    answer_all(0)
    row, recommended = placed()
    assert not recommended and row.kind == "done_today"


def test_sections_are_ranked_in_the_plans_order():
    sections = [{"id": i, "coverage": "covered", "covered_at": NOW, "flag": f}
                for i, f in enumerate(["important", "", "", ""])]
    questions = [{"id": i, "section_id": i, "due": NOW + timedelta(days=9)} for i in range(4)]
    questions[3]["due"] = NOW
    attempts = [{"question_id": i, "section_id": i, "score": s, "created_at": NOW - timedelta(days=3)}
                for i, s in ((0, 1), (2, 0), (3, 1))]
    rows, _ = progress.recommend(sections, questions, attempts, TODAY)
    assert [r.kind for r in rows] == ["due", "weak", "untested", "flagged"]


# ── Coverage, mastery and plan ──────────────────────────────────────────────

def test_covering_a_section_does_not_make_it_look_learned(db):
    add_course(coverage="covered")
    result = progress.plan(*state()[::2], TODAY + timedelta(days=12), TODAY)
    assert (result.covered, result.solid) == (1, 0)
    assert result.status == "1 of 1 sections covered, 0 left, 12 days to go"


@pytest.mark.parametrize("scores, level", [
    ([], "untested"), ([0], "weak"), ([1], "getting there"), ([1, 1, 1], "solid"),
    ([0, 0, 0, 1, 1, 1, 1, 1], "solid"),
])
def test_mastery(scores, level):
    assert progress.mastery([{"score": s} for s in scores]) == level


@pytest.mark.parametrize("covered_days_ago, days_left, expected", [
    ([], 10, "Not enough data"), ([3], 10, "Not enough data"),
    ([14, 10, 7, 3], 28, "On track"), ([20], 7, "Behind"),
    ([9, 9, 9, 9], 28, "On track"),  # the first day counts
])
def test_pace(covered_days_ago, days_left, expected):
    sections = [{"id": i, "coverage": "covered", "covered_at": NOW - timedelta(days=d)}
                for i, d in enumerate(covered_days_ago)]
    sections += [{"id": 100 + i, "coverage": "not_yet", "covered_at": None} for i in range(4)]
    assert progress.plan(sections, [], TODAY + timedelta(days=days_left), TODAY).pace.startswith(expected)


def test_table_saves_only_what_changed():
    sections = [{"id": i, "title": "T", "coverage": "covered", "flag": "", "source": "a", "start_page": i}
                for i in (1, 2)]
    row = {"Section": "T", "Coverage": "Covered", "Mark": None}
    assert table_changes(sections, [row, {**row, "Coverage": "Not on the exam", "Mark": "Confusing"}]) == {
        2: {"coverage": "excluded", "flag": "confusing"}}


def test_mark_up_to_leaves_later_and_excluded_sections_alone():
    sections = [{"id": i, "source": "a", "start_page": i, "coverage": c}
                for i, c in enumerate(["covered", "excluded", "not_yet", "not_yet", "not_yet"])]
    assert [s["id"] for s in sections_up_to(sections, sections[3])] == [2, 3]


def test_deleting_removes_only_that_course(db):
    add_course()
    answer_all(1)
    store.add_sections("STAT230", [{"source": "s.pdf", "title": "S", "start_page": 1, "end_page": 1}])
    store.delete_study_data("MATH239")
    assert state() == ([], [], [])
    assert len(store.list_sections("STAT230")) == 1


# ── Model settings ──────────────────────────────────────────────────────────

def test_model_request(monkeypatch):
    client = MagicMock()
    client.chat.completions.create.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content='{"ok": true}'))])
    monkeypatch.setattr(llm, "Groq", lambda **_: client)
    assert llm.complete_json("hi", llm.RequestLimit(1)) == {"ok": True}
    assert client.chat.completions.create.call_args.kwargs["response_format"] == {"type": "json_object"}


# ── The whole loop through the interface ────────────────────────────────────

def button(app, label):
    return next(b for b in app.button if b.label.startswith(label))


@pytest.fixture
def app(db, monkeypatch):
    from streamlit.testing.v1 import AppTest
    import rag.history
    from test_app import APP
    monkeypatch.setattr(rag.history, "list_courses", lambda: ["MATH239"])
    monkeypatch.setattr(rag.history, "list_files", lambda course: ["notes.pdf"])
    app = AppTest.from_file(APP, default_timeout=60)
    app.session_state["active_course"] = "MATH239"
    return app


def test_daily_session_from_start_to_finish(app, monkeypatch):
    short = draft(2, kind="short_answer", answer="They must be disjoint.")
    script_model(monkeypatch, [[draft(1), short], []], grade="correct")
    app.run()
    assert not app.exception
    store.update_section(store.list_sections("MATH239")[0]["id"], coverage="covered")

    app.run()
    make = button(app, "Make questions")
    script_model(monkeypatch, [[draft(1), short], []], grade="correct")
    make.click().run()
    assert not app.exception
    assert len(store.list_questions("MATH239")) == 2

    button(app, "Start: 2 questions").click().run()
    app.main.radio[0].set_value("equal")
    button(app, "Check answer").click().run()
    assert not app.exception
    assert [e.value for e in app.error] == ["Incorrect"]
    button(app, "I disagree").click().run()
    assert store.list_attempts("MATH239")[0]["overruled"]
    button(app, "Next").click().run()

    script_model(monkeypatch, [], grade="partly")
    app.text_area[0].set_value("Something about sets")
    button(app, "Check answer").click().run()
    assert not app.exception
    assert [w.value for w in app.warning] == ["Partly correct"]
    button(app, "Next").click().run()
    assert any("1 of 2 correct" in m.value for m in app.markdown)
    button(app, "Back to Today").click().run()
    assert not app.exception
    assert any("Nothing left" in s.value for s in app.success)


def test_failed_model_request_saves_nothing(app, monkeypatch):
    script_model(monkeypatch, [llm.LLMError("quota reached")])
    app.run()
    button(app, "Make questions").click().run()
    assert not app.exception
    assert [e.value for e in app.error] == ["quota reached"]
    assert store.list_questions("MATH239") == []


def test_plan_screen_marks_sections_covered(app):
    app.session_state["view"] = "Plan"
    app.run()
    assert not app.exception
    picker = next(s for s in app.selectbox if "covered everything" in s.label)
    picker.set_value(store.list_sections("MATH239")[0]["id"]).run()
    button(app, "Mark covered").click().run()
    assert not app.exception
    assert [s["coverage"] for s in store.list_sections("MATH239")] == ["covered", "not_yet"]
    app.date_input[0].set_value(date.today() + timedelta(days=5)).run()
    assert not app.exception
    assert store.get_exam_date("MATH239") == date.today() + timedelta(days=5)


def test_bad_question_is_removed_with_its_answer(app):
    add_course()
    app.run()
    button(app, "Start: 1 question").click().run()
    app.main.radio[0].set_value("b")
    button(app, "Check answer").click().run()
    button(app, "Bad question").click().run()
    assert not app.exception
    assert state()[1:] == ([], [])


def test_demo_mode_has_no_study_screens(app, monkeypatch):
    import rag.config
    import rag.history
    monkeypatch.setattr(rag.config, "DEMO_MODE", True)
    monkeypatch.setattr(rag.history, "load_history", lambda course: [])
    app.run()
    assert not app.exception
    assert app.chat_input and not any(b.label.startswith("Make") for b in app.button)
