"""When to ask a question again, using the FSRS spaced-repetition scheduler."""
from datetime import date, datetime, time, timedelta, timezone

from fsrs import Card, Rating, Scheduler

# No same-day repeats, since sessions are daily. No random spread, so the same
# answers always give the same schedule.
_scheduler = Scheduler(learning_steps=(), relearning_steps=(), enable_fuzzing=False)


def review(card: dict | None, score: float, now: datetime,
           exam_date: date | None = None) -> tuple[dict, datetime]:
    """Return the updated scheduler state and the next due time."""
    rating = Rating.Good if score >= 1 else Rating.Hard if score > 0 else Rating.Again
    updated, _ = _scheduler.review_card(
        Card.from_dict(card) if card else Card(), rating, now.replace(tzinfo=timezone.utc)
    )
    due = updated.due.astimezone(timezone.utc).replace(tzinfo=None)
    if exam_date:
        # a review after the exam is no use, so bring it forward to the day before
        last_chance = datetime.combine(exam_date - timedelta(days=1), time(12))
        if now < last_chance < due:
            due = last_chance
    return updated.to_dict(), due
