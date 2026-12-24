"""Streamlit screens for the study loop: Today, Practice and Plan."""
from datetime import date

import pandas as pd
import streamlit as st
from sqlalchemy.exc import SQLAlchemyError

from rag.study import progress, quiz, store
from rag.study.grading import grade
from rag.study.llm import LLMError
from rag.study.sections import missing_sections, section_passages

COVERAGE_LABELS = {"not_yet": "Not yet", "covered": "Covered", "excluded": "Not on the exam"}
FLAG_LABELS = {"": "", "important": "Important", "confusing": "Confusing"}


def render(course: str, view: str, format_math, render_page) -> None:
    """Draw one screen. The last two arguments are helpers from app.py."""
    try:
        exam_date = store.get_exam_date(course)
        sections = _load_sections(course)
        if not sections:
            st.info("Upload some notes to this course first.")
            return
        questions = store.list_questions(course)
        attempts = store.list_attempts(course)
        practice = st.session_state.get("practice")
        if view == "Plan":
            _plan(course, exam_date, sections, attempts)
        elif practice and practice["course"] == course:
            _practice(course, exam_date, questions, format_math, render_page)
        else:
            _today(course, exam_date, sections, questions, attempts, format_math)
    except SQLAlchemyError as e:
        st.error(f"Could not reach your study data. Details: {e}")


def _passages(course: str) -> list[dict]:
    """A course's notes, loaded once per browser session."""
    cache = st.session_state.setdefault("study_passages", {})
    if course not in cache:
        cache[course] = store.load_passages(course)
    return cache[course]


def forget_passages(course: str) -> None:
    """Call after a course's files change."""
    st.session_state.get("study_passages", {}).pop(course, None)


def _load_sections(course: str) -> list[dict]:
    sections = store.list_sections(course)
    new = missing_sections(_passages(course), sections)
    if new:
        store.add_sections(course, new)
        sections = store.list_sections(course)
    return sections


# ── Today ────────────────────────────────────────────────────────────────────

def _today(course, exam_date, sections, questions, attempts, format_math) -> None:
    today = date.today()
    st.subheader("Today")
    st.caption(progress.plan(sections, attempts, exam_date, today).status)
    if message := st.session_state.pop("study_message", None):
        st.info(format_math(message))

    study_now, later = progress.recommend(sections, questions, attempts, today)
    ids = progress.session_ids(study_now)
    if ids:
        minutes = progress.session_minutes(len(ids))
        if st.button(f"Start: {len(ids)} questions, about {minutes} min", type="primary"):
            _start(course, ids)
    elif not study_now:
        if any(s["coverage"] == "covered" for s in sections):
            st.success("Nothing left for today.")
        else:
            st.info("Open Plan and mark the sections you have covered. They will show up here.")

    for row in study_now:
        _row(course, row, questions, format_math)
    if later:
        with st.expander(f"Not recommended now ({len(later)})"):
            for row in later:
                _row(course, row, questions, format_math)


def _row(course, row, questions, format_math) -> None:
    section = row.section
    text, practise, make = st.columns([6, 2, 2])
    with text:
        st.markdown(f"**{format_math(section['title'])}**")
        st.caption(f"{row.reason} · {section['source']}, pages {section['start_page']}–{section['end_page']}")
    with practise:
        if row.question_ids and st.button(
            f"Practise {len(row.question_ids)}", key=f"practise_{section['id']}", width="stretch"
        ):
            _start(course, row.question_ids)
    with make:
        if section["coverage"] != "excluded" and st.button(
            "Make questions", key=f"make_{section['id']}", width="stretch"
        ):
            _make_questions(course, section, questions)


def _make_questions(course, section, questions) -> None:
    try:
        with st.spinner("Writing questions and checking each one..."):
            result = quiz.build_quiz(
                section_passages(_passages(course), section),
                [q for q in questions if q["section_id"] == section["id"]],
            )
    except LLMError as e:
        st.error(str(e))
        return
    store.add_questions(section["id"], result.questions)
    message = f"Added {len(result.questions)} checked questions to {section['title']}."
    if result.dropped:
        message += f" Dropped {len(result.dropped)} that failed a check:\n\n"
        message += "\n".join(f"- {reason}" for reason in result.dropped)
    st.session_state.study_message = message
    st.rerun()


# ── Practice ─────────────────────────────────────────────────────────────────

def _start(course, ids) -> None:
    st.session_state.practice = {
        "course": course, "ids": list(ids), "position": 0, "result": None, "scores": [],
    }
    st.rerun()


def _next(practice) -> None:
    practice["position"] += 1
    practice["result"] = None
    st.rerun()


def _practice(course, exam_date, questions, format_math, render_page) -> None:
    practice = st.session_state.practice
    by_id = {q["id"]: q for q in questions}
    if practice["position"] >= len(practice["ids"]):
        scores = practice["scores"]
        st.subheader("Session finished")
        st.markdown(f"{scores.count(1.0)} of {len(scores)} correct.")
        if st.button("Back to Today", type="primary"):
            _end()
        return

    question = by_id.get(practice["ids"][practice["position"]])
    if question is None:  # removed since the session started
        _next(practice)

    st.caption(f"Question {practice['position'] + 1} of {len(practice['ids'])}")
    st.markdown(format_math(question["question"]))
    if practice["result"] is None:
        _ask(course, exam_date, practice, question, format_math)
    else:
        _show_result(exam_date, practice, question, format_math, render_page)
    if st.button("End session"):
        _end()


def _end() -> None:
    del st.session_state["practice"]
    st.rerun()


def _ask(course, exam_date, practice, question, format_math) -> None:
    with st.form(f"answer_{question['id']}"):
        if question["options"]:
            response = st.radio("Your answer", question["options"], index=None,
                                format_func=format_math, label_visibility="collapsed")
        else:
            response = st.text_area("Your answer", placeholder="One or two sentences")
        submitted = st.form_submit_button("Check answer", type="primary")
    if not submitted:
        return
    if not (response or "").strip():
        st.warning("Enter an answer first.")
        return
    page_text = "\n\n".join(
        p["text"] for p in _passages(course)
        if p["source"] == question["source"] and p["page"] == question["page"]
    )
    try:
        with st.spinner("Checking..."):
            score, feedback = grade(question, response, page_text)
    except LLMError as e:
        st.error(f"{e} Your answer was not saved, so you can try again.")
        return
    attempt = store.record_attempt(question["id"], response, score, feedback, exam_date)
    practice["result"] = {
        "attempt": attempt, "response": response, "score": score, "feedback": feedback,
    }
    practice["scores"].append(score)
    st.rerun()


def _show_result(exam_date, practice, question, format_math, render_page) -> None:
    result = practice["result"]
    st.markdown(f"**Your answer:** {format_math(result['response'])}")
    if result["score"] == 1:
        st.success("Correct")
    elif result["score"] > 0:
        st.warning("Partly correct")
    else:
        st.error("Incorrect")
    if result["feedback"]:
        st.markdown(format_math(result["feedback"]))
    if result["score"] < 1 or not question["options"]:
        st.markdown(f"**Expected answer:** {format_math(question['answer'])}")
    st.markdown(format_math(question["explanation"]))

    st.caption(f"Source: {question['source']}, page {question['page']}")
    st.markdown("> " + question["quote"].replace("\n", "\n> "))
    with st.expander("See the page"):
        image = render_page(question["source"], question["page"])
        if image:
            st.image(image, width="stretch")
        else:
            st.caption("The page image is not available.")

    following, disagree, remove = st.columns(3)
    with following:
        if st.button("Next", type="primary", width="stretch"):
            _next(practice)
    with disagree:
        if result["score"] < 1 and st.button(
            "I disagree", help="Count this answer as correct", width="stretch"
        ):
            store.overrule(result["attempt"], exam_date)
            result.update(score=1.0, feedback="You overruled the grade.")
            practice["scores"][-1] = 1.0
            st.rerun()
    with remove:
        if st.button("Bad question", help="Never ask this again, and ignore the answer", width="stretch"):
            store.remove_question(question["id"])
            practice["scores"].pop()
            _next(practice)


# ── Plan ─────────────────────────────────────────────────────────────────────

def _plan(course, exam_date, sections, attempts) -> None:
    st.subheader("Plan")
    chosen = st.date_input("Exam date", value=exam_date, key=f"exam_{course}")
    if chosen != exam_date:
        store.set_exam_date(course, chosen)
        st.rerun()

    plan = progress.plan(sections, attempts, exam_date, date.today())
    st.markdown(f"**{plan.status}**")
    if plan.pace:
        st.caption(plan.pace)
    total = max(plan.total, 1)
    st.progress(plan.covered / total, text=f"Covered: {plan.covered} of {plan.total}")
    st.progress(plan.solid / total, text=f"Solid: {plan.solid} of {plan.total}")

    st.markdown("**Mark several at once**")
    by_id = {s["id"]: s for s in sections}
    pick, button = st.columns([4, 1], vertical_alignment="bottom")
    with pick:
        last = st.selectbox(
            "I have covered everything up to and including", list(by_id), index=None,
            format_func=lambda i: "{title} ({source}, page {start_page})".format(**by_id[i]),
        )
    with button:
        if st.button("Mark covered", disabled=last is None, width="stretch"):
            for section in sections_up_to(sections, by_id[last]):
                store.update_section(section["id"], coverage="covered")
            _reset_table()

    st.markdown("**Sections**")
    st.caption("You can edit the title, coverage and mark. Level comes only from your answers.")
    rows = [
        {
            "Section": s["title"],
            "Coverage": COVERAGE_LABELS[s["coverage"]],
            "Mark": FLAG_LABELS[s["flag"]],
            "Level": progress.mastery([a for a in attempts if a["section_id"] == s["id"]]).capitalize(),
            "Pages": f"{s['start_page']}–{s['end_page']}",
            "File": s["source"],
        }
        for s in sections
    ]
    edited = st.data_editor(
        pd.DataFrame(rows), hide_index=True, width="stretch", disabled=["Level", "Pages", "File"],
        key=f"sections_{course}_{st.session_state.get('table_version', 0)}",
        column_config={
            "Coverage": st.column_config.SelectboxColumn(options=list(COVERAGE_LABELS.values()), required=True),
            "Mark": st.column_config.SelectboxColumn(options=list(FLAG_LABELS.values())),
        },
    )
    changes = table_changes(sections, edited.fillna("").to_dict("records"))
    if st.button("Save changes", type="primary", disabled=not changes):
        for section_id, change in changes.items():
            store.update_section(section_id, **change)
        _reset_table()


def _reset_table() -> None:
    # a new key makes the table reload from the database
    st.session_state.table_version = st.session_state.get("table_version", 0) + 1
    st.rerun()


def sections_up_to(sections: list[dict], last: dict) -> list[dict]:
    """Uncovered sections of the same file, up to and including the chosen one."""
    return [
        s for s in sections
        if s["source"] == last["source"] and s["start_page"] <= last["start_page"]
        and s["coverage"] == "not_yet"
    ]


def table_changes(sections: list[dict], edited: list[dict]) -> dict[int, dict]:
    """Only what differs, so saving never resets an unchanged section's dates."""
    coverage = {label: key for key, label in COVERAGE_LABELS.items()}
    flags = {label: key for key, label in FLAG_LABELS.items()}
    result = {}
    for section, row in zip(sections, edited):
        new = {
            "title": (row["Section"] or "").strip() or section["title"],
            "coverage": coverage[row["Coverage"]],
            "flag": flags[row["Mark"] or ""],
        }
        change = {k: v for k, v in new.items() if v != section[k]}
        if change:
            result[section["id"]] = change
    return result
