"""Mastery, recommendations and the plan's status, all in plain code.

The same data always gives the same result, and every choice comes with a reason.
Coverage (you marked it) and mastery (your answers show it) are never mixed.
"""
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone

from rag.study.marks import in_section, is_excluded

RECENT = 5             # attempts that count towards mastery
SESSION_SIZE = 10
MINUTES_PER_QUESTION = 1.5
PACE_DAYS = 14


@dataclass
class Row:
    section: dict
    kind: str
    reason: str
    question_ids: list[int]


def local_day(moment: datetime) -> date:
    """The local calendar day of a stored UTC time."""
    return moment.replace(tzinfo=timezone.utc).astimezone().date()


def _short_date(day: date) -> str:
    return f"{day:%A}, {day:%B} {day.day}"


def _ago(day: date, today: date) -> str:
    days = (today - day).days
    return "today" if days <= 0 else "yesterday" if days == 1 else f"{days} days ago"


def mastery(attempts: list[dict]) -> str:
    recent = [a["score"] for a in attempts[-RECENT:]]
    if not recent:
        return "untested"
    average = sum(recent) / len(recent)
    if average < 0.6:
        return "weak"
    return "solid" if len(recent) >= 3 and average >= 0.8 else "getting there"


def recommend(sections: list[dict], questions: list[dict], attempts: list[dict],
              today: date, marks=()) -> tuple[list[Row], list[Row]]:
    """Return (study now, not now). Each section appears exactly once."""
    now_rows, later = [], []
    for section in sections:
        nearby = in_section(marks, section) if marks else []
        own = [
            q for q in questions if q["section_id"] == section["id"]
            and not (nearby and is_excluded(q["source"], q["page"], q["quote"], nearby))
        ]
        history = [a for a in attempts if a["section_id"] == section["id"]]
        row = _place(section, own, history, today, nearby)
        (now_rows if row.kind in ORDER else later).append(row)
    now_rows.sort(key=lambda r: ORDER.index(r.kind))
    return now_rows, later


ORDER = ("due", "weak", "untested", "flagged")


def _place(section, own, history, today, marks) -> Row:
    last = {a["question_id"]: a for a in history}
    all_ids = [q["id"] for q in own]

    if section["coverage"] == "excluded":
        return Row(section, "excluded", "You excluded this", all_ids)

    due = [q["id"] for q in own if q["id"] in last and q["due"] and local_day(q["due"]) <= today]
    if due:
        correct = [a for a in history if a["question_id"] in due and a["score"] == 1]
        latest = correct[-1] if correct else history[-1]
        word = "correct" if correct else "answered"
        return Row(section, "due", f"Last {word} {_ago(local_day(latest['created_at']), today)}", due)

    if section["coverage"] != "covered":
        return Row(section, "not_yet", "You haven't reached this section", all_ids)

    # don't repeat a question on the day it was answered
    fresh = [q["id"] for q in own
             if q["id"] not in last or local_day(last[q["id"]]["created_at"]) < today]
    practised_today = bool(history) and local_day(history[-1]["created_at"]) == today
    level = mastery(history)

    if practised_today and not fresh:
        return Row(section, "done_today", "You practised this today", all_ids)
    if level == "weak":
        recent = history[-RECENT:]
        right = sum(a["score"] == 1 for a in recent)
        return Row(section, "weak", f"{right} of your last {len(recent)} were right", fresh)
    if level == "untested":
        day = _ago(local_day(section["covered_at"]), today) if section["covered_at"] else "earlier"
        return Row(section, "untested", f"You covered this {day}, but haven't been tested", fresh)
    if section["flag"] and not practised_today:
        return Row(section, "flagged", f"You marked this {section['flag']}", fresh)

    # a mark counts until the section is next practised, then the normal schedule takes over
    new = [
        m for m in marks if m["kind"] != "excluded"
        and (not history or m["created_at"] > history[-1]["created_at"])
    ]
    if new and not practised_today:
        mark = min(new, key=lambda m: m["kind"] != "confusing")
        pages = {m["page"] for m in new}
        fresh.sort(key=lambda i: next(q["page"] for q in own if q["id"] == i) not in pages)
        return Row(section, "flagged", f"You marked part of page {mark['page']} as {mark['kind']}", fresh)

    dates = [q["due"] for q in own if q["id"] in last and q["due"]]
    reason = f"Next review on {_short_date(local_day(min(dates)))}" if dates else "Nothing due"
    return Row(section, "not_due", reason, all_ids)


def session_ids(rows: list[Row]) -> list[int]:
    return [i for row in rows for i in row.question_ids][:SESSION_SIZE]


def session_minutes(count: int) -> int:
    return max(1, round(count * MINUTES_PER_QUESTION))


# ── Plan ─────────────────────────────────────────────────────────────────────

@dataclass
class Plan:
    total: int
    covered: int
    solid: int
    status: str
    pace: str


def plan(sections: list[dict], attempts: list[dict], exam_date: date | None, today: date) -> Plan:
    included = [s for s in sections if s["coverage"] != "excluded"]
    covered = [s for s in included if s["coverage"] == "covered"]
    solid = sum(
        mastery([a for a in attempts if a["section_id"] == s["id"]]) == "solid" for s in included
    )
    left = len(included) - len(covered)
    status = f"{len(covered)} of {len(included)} sections covered, {left} left"
    days = (exam_date - today).days if exam_date else None
    if days is not None:
        status += (
            f", {days} day{'' if days == 1 else 's'} to go" if days > 0
            else ", exam today" if days == 0 else ", exam finished"
        )
    return Plan(len(included), len(covered), solid, status, _pace(covered, left, days, today))


def _pace(covered, left, days, today) -> str:
    if days is None:
        return "Set an exam date to see whether you are on track."
    if days < 0:
        return ""
    if left == 0:
        return "Everything is covered. Use the time left for review."
    if days == 0:
        return ""
    marked = [local_day(s["covered_at"]) for s in covered if s["covered_at"]]
    if not marked or (today - min(marked)).days < 7:
        return "Not enough data yet to judge your pace. It needs a week of progress."
    window = min(PACE_DAYS, (today - min(marked)).days + 1)  # counts the first day
    recent = sum(day > today - timedelta(days=window) for day in marked)
    pace, needed = recent / window * 7, left / days * 7
    verdict = "On track" if pace >= needed else "Behind"
    return (f"{verdict}: you cover about {pace:.1f} sections a week, "
            f"and need {needed:.1f} a week to finish before the exam.")
