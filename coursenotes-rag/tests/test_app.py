"""Runs app.py headlessly with a fake agent, history and database."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from streamlit.testing.v1 import AppTest

import rag.config
import rag.history
import rag.retriever

APP = str(Path(__file__).parent.parent / "app.py")


@pytest.fixture
def saved(monkeypatch):
    """Messages stored for the one fake course."""
    messages = []

    def save(course, new):
        messages[:] = new

    monkeypatch.setattr(rag.history, "list_courses", lambda: ["MATH239"])
    monkeypatch.setattr(rag.history, "list_files", lambda course: ["lecture1.pdf"])
    monkeypatch.setattr(rag.history, "load_history", lambda course: list(messages))
    monkeypatch.setattr(rag.history, "save_history", save)
    return messages


def open_course():
    app = AppTest.from_file(APP, default_timeout=60)
    app.session_state["active_course"] = "MATH239"
    app.session_state["view"] = "Chat"
    return app.run()


def use_agent(monkeypatch, stream):
    agent = MagicMock()
    agent.stream.side_effect = stream
    monkeypatch.setattr(rag.retriever, "build_chain", lambda collection_name: (agent, MagicMock()))
    return agent


def answer(text):
    message = SimpleNamespace(type="ai", tool_calls=[], content=text)
    return lambda *args, **kwargs: iter([{"messages": [message]}])


def test_agent_that_fails_to_load_shows_an_error(monkeypatch, saved):
    monkeypatch.setattr(rag.retriever, "build_chain", MagicMock(side_effect=RuntimeError("no key")))
    app = open_course()
    app.chat_input[0].set_value("What is a series?").run()
    assert not app.exception
    assert any("Could not load" in e.value for e in app.error)


def test_successful_answer_is_saved(monkeypatch, saved):
    use_agent(monkeypatch, answer("A sum."))
    app = open_course()
    app.chat_input[0].set_value("What is a series?").run()
    assert not app.exception
    assert [m["content"] for m in saved] == ["What is a series?", "A sum."]


@pytest.mark.parametrize("stream", [RuntimeError("model retired"), answer("")])
def test_failed_answer_is_not_saved(monkeypatch, saved, stream):
    use_agent(monkeypatch, stream)
    app = open_course()
    app.chat_input[0].set_value("What is a series?").run()
    assert not app.exception
    assert app.error
    assert saved == []


def test_empty_messages_already_saved_are_not_sent_to_the_model(monkeypatch, saved):
    saved += [{"role": "user", "content": "old"}, {"role": "assistant", "content": ""}]
    agent = use_agent(monkeypatch, answer("A sum."))
    app = open_course()
    app.chat_input[0].set_value("new").run()
    sent = agent.stream.call_args.args[0]["messages"]
    assert [m["content"] for m in sent] == ["old", "new"]


@pytest.mark.parametrize("demo", [True, False])
def test_demo_mode_hides_upload_and_delete(monkeypatch, saved, demo):
    monkeypatch.setattr(rag.config, "DEMO_MODE", demo, raising=False)
    app = open_course()
    assert not app.exception
    labels = [b.label for b in app.button]
    assert "MATH239" in labels
    assert ("Upload & Index" in labels) is not demo
    assert labels.count("✕") == (0 if demo else 2)
