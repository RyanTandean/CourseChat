"""Answer a question from a course's notes."""
from functools import lru_cache

from rag.sources import collect_sources

HISTORY_MESSAGES = 20  # recent messages sent back to the model


@lru_cache(maxsize=32)
def _agent(key: str, name: str):
    from rag.retriever import build_chain  # loads the embedding model, so only when needed

    return build_chain(collection_name=key, course_name=name)[0]


def answer(key: str, name: str, history: list[dict], question: str) -> tuple[str, list[dict]]:
    sent = [{"role": m["role"], "content": m["content"]} for m in history[-HISTORY_MESSAGES:]]
    result = _agent(key, name).invoke({"messages": sent + [{"role": "user", "content": question}]})
    return result["messages"][-1].content or "", collect_sources(result["messages"])
