"""Split uploaded files into sections, using the headings saved at upload."""
from itertools import groupby

PAGES_PER_GROUP = 10  # for files with no table of contents


def build_sections(passages: list[dict]) -> list[dict]:
    result = []
    for source, group in groupby(sorted(passages, key=lambda p: (p["source"], p["page"])),
                                 key=lambda p: p["source"]):
        group = list(group)
        first, last = group[0]["page"], group[-1]["page"]
        titles = {}
        for p in group:
            if p["section"]:
                titles.setdefault(p["page"], p["section"])
        if titles:
            starts = sorted(titles.items())
            if starts[0][0] > first:
                starts.insert(0, (first, "Opening pages"))
        else:
            starts = [
                (page, f"Pages {page}–{min(page + PAGES_PER_GROUP - 1, last)}")
                for page in range(first, last + 1, PAGES_PER_GROUP)
            ]
        ends = [page - 1 for page, _ in starts[1:]] + [last]
        result += [
            {"source": source, "title": title, "start_page": start, "end_page": end}
            for (start, title), end in zip(starts, ends)
        ]
    return result


def missing_sections(passages: list[dict], existing: list[dict]) -> list[dict]:
    """Sections for files that do not have any yet."""
    known = {s["source"] for s in existing}
    return build_sections([p for p in passages if p["source"] not in known])


def section_passages(passages: list[dict], section: dict) -> list[dict]:
    return [
        p for p in passages
        if p["source"] == section["source"]
        and section["start_page"] <= p["page"] <= section["end_page"]
    ]
