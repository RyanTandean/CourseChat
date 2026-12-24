"""Collect the passages an answer was based on."""


def collect_sources(messages: list) -> list[dict]:
    """List each page once, from every search the agent made.

    retriever.py returns the matching Documents as each tool message's artifact.
    """
    sources, seen = [], set()
    for message in messages:
        if message.type != "tool":
            continue
        for doc in getattr(message, "artifact", None) or []:
            key = (doc.metadata.get("source"), doc.metadata.get("page"))
            if key not in seen:
                seen.add(key)
                sources.append({
                    "source": doc.metadata.get("source", "unknown"),
                    "page": doc.metadata.get("page", "?"),
                    "section": doc.metadata.get("section", ""),
                    "excerpt": doc.page_content[:300].strip(),
                })
    return sources
