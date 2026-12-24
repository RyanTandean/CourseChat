"""What the student has marked on their notes, and what that means for studying.

A mark is on some selected words, or on a whole page if its quote is empty.
"""
import re
import unicodedata
from difflib import SequenceMatcher

KINDS = ("important", "confusing", "excluded")
SHORTEST_QUOTE = 15  # shorter ones match by accident


def plain(text: str) -> str:
    """Ignore spacing, case and markdown, which vary without changing meaning."""
    text = unicodedata.normalize("NFKC", text).lower().replace("<br>", "")
    return re.sub(r"[\s*_`#]", "", text)


def in_section(marks, section: dict) -> list[dict]:
    return [
        m for m in marks
        if m["source"] == section["source"]
        and section["start_page"] <= m["page"] <= section["end_page"]
    ]


def is_excluded(source: str, page: int, quote: str, marks) -> bool:
    """Whether a question's supporting quote is in a part marked as not on the exam."""
    for mark in marks:
        if (mark["kind"], mark["source"], mark["page"]) != ("excluded", source, page):
            continue
        if not mark["quote"]:
            return True
        ours, theirs = plain(quote), plain(mark["quote"])
        shared = SequenceMatcher(None, ours, theirs, autojunk=False).find_longest_match().size
        if shared >= max(SHORTEST_QUOTE, 0.6 * min(len(ours), len(theirs))):
            return True
    return False


def describe(marks) -> str:
    """The marks on one page, as text for the assistant."""
    names = {"important": "important", "confusing": "confusing", "excluded": "not on the exam"}
    return "\n".join(
        f"- {names[m['kind']]}: " + (f'"{m["quote"]}"' if m["quote"] else "the whole page")
        + (f" (comment: {m['comment']})" if m["comment"] else "")
        for m in marks
    )
