"""Runs app.py headlessly with a fake agent, history and database."""
import subprocess
import sys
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
    assert app.sidebar.radio[0].options == ["MATH239"]
    labels = [b.label for b in app.button]
    for label in ("Upload", "Remove file", "Delete course"):
        assert (label in labels) is not demo, label


def click(app, label):
    [button] = [b for b in app.button if b.label == label]
    return button.click().run()


def test_delete_course_asks_first(monkeypatch, saved):
    deleted = []
    monkeypatch.setattr(rag.history, "clear_history", deleted.append)
    app = click(open_course(), "Delete course")
    assert not app.exception
    assert deleted == []
    assert any("You can't undo it" in m.value for m in app.markdown)


def test_sources_from_every_search_are_kept_once(monkeypatch, saved):
    def doc(page):
        return SimpleNamespace(metadata={"source": "a.pdf", "page": page}, page_content="text")

    messages = [
        SimpleNamespace(type="tool", artifact=[doc(1), doc(2), doc(1)]),
        SimpleNamespace(type="tool", artifact=[doc(2), doc(3)]),
        SimpleNamespace(type="ai", tool_calls=[], content="A sum."),
    ]
    use_agent(monkeypatch, lambda *args, **kwargs: iter([{"messages": messages}]))
    app = open_course()
    app.chat_input[0].set_value("What is a series?").run()
    assert not app.exception
    assert [s["page"] for s in saved[1]["sources"]] == [1, 2, 3]


def test_suggestions_ask_a_question(monkeypatch, saved):
    use_agent(monkeypatch, answer("A sum."))
    app = click(open_course(), "Summarize the key concepts")
    assert not app.exception
    assert [m["content"] for m in saved] == ["Summarize the key concepts", "A sum."]


def test_first_screen_does_not_load_heavy_modules():
    """These load PyTorch and the embedding model, which leaves the page blank."""
    heavy = "'torch', 'transformers', 'rag.ingest', 'rag.retriever', 'supabase'"
    code = (
        "import sys, rag.history; rag.history.list_courses = lambda: []\n"
        "from streamlit.testing.v1 import AppTest\n"
        f"app = AppTest.from_file({APP!r}, default_timeout=60).run()\n"
        "assert not app.exception and app.title, app.exception\n"
        f"print([m for m in ({heavy}) if m in sys.modules])"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                            cwd=Path(APP).parent)
    assert result.stdout.strip() == "[]", result.stderr
