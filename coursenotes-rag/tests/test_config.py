import importlib

import pytest

import rag.config


@pytest.fixture
def reload_config(monkeypatch):
    yield lambda: importlib.reload(rag.config)
    monkeypatch.undo()
    importlib.reload(rag.config)


@pytest.mark.parametrize("name", ["GROQ_MODEL_NAME", "VISION_MODEL_NAME", "EMBEDDING_MODEL_NAME"])
def test_model_names_can_be_overridden(monkeypatch, reload_config, name):
    monkeypatch.setenv(name, "some/other-model")
    assert getattr(reload_config(), name) == "some/other-model"


@pytest.mark.parametrize("value, expected", [
    ("true", True), ("True", True), ("1", True), ("false", False), ("", False),
])
def test_demo_mode_setting(monkeypatch, reload_config, value, expected):
    monkeypatch.setenv("DEMO_MODE", value)
    assert reload_config().DEMO_MODE is expected
