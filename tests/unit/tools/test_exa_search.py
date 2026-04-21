"""Unit tests for tools/exa_search.py."""

import builtins
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

# parents[0]=tests/unit/tools  parents[1]=tests/unit  parents[2]=tests  parents[3]=Dialectic
_REPO_ROOT = Path(__file__).resolve().parents[3]
MODULE_PATH = _REPO_ROOT / "tools" / "exa_search.py"


def load_module():
    spec = importlib.util.spec_from_file_location("exa_search", MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_get_client_raises_when_exa_py_not_installed(monkeypatch):
    exa_search = load_module()
    monkeypatch.setenv("EXA_API_KEY", "test-key")

    real_import = builtins.__import__

    def mock_import(name, *args, **kwargs):
        if name == "exa_py":
            raise ImportError("No module named 'exa_py'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", mock_import)

    with pytest.raises(RuntimeError, match="exa-py not found"):
        exa_search._get_client()


def test_get_client_raises_when_api_key_missing(monkeypatch):
    exa_search = load_module()
    monkeypatch.delenv("EXA_API_KEY", raising=False)

    fake_exa_module = SimpleNamespace(Exa=lambda api_key: None)

    real_import = builtins.__import__

    def mock_import(name, *args, **kwargs):
        if name == "exa_py":
            return fake_exa_module
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", mock_import)

    with pytest.raises(RuntimeError, match="EXA_API_KEY"):
        exa_search._get_client()


def test_parse_list_splits_comma_separated(monkeypatch):
    exa_search = load_module()
    result = exa_search._parse_list("arxiv.org,huggingface.co,papers.nips.cc")
    assert result == ["arxiv.org", "huggingface.co", "papers.nips.cc"]


def test_parse_list_returns_none_for_none(monkeypatch):
    exa_search = load_module()
    assert exa_search._parse_list(None) is None


def test_parse_list_returns_none_for_empty(monkeypatch):
    exa_search = load_module()
    assert exa_search._parse_list("") is None


def test_process_result_returns_dict_with_url(monkeypatch):
    """_process_result should return a dict that includes the url."""
    exa_search = load_module()
    fake_result = SimpleNamespace(
        title="My Paper",
        url="https://arxiv.org/abs/1234",
        score=0.95,
        published_date="2025-01-01",
        author=None,
        text="some text content",
        highlights=None,
        highlight_scores=None,
    )
    result = exa_search._process_result(fake_result, content_mode="text")
    assert isinstance(result, dict)
    assert result.get("url") == "https://arxiv.org/abs/1234"


def test_build_content_kwargs_text_mode(monkeypatch):
    """_build_content_kwargs for text mode should include text key."""
    exa_search = load_module()
    kwargs = exa_search._build_content_kwargs("text", max_chars=1000)
    assert isinstance(kwargs, dict)
    assert "text" in kwargs or "contents" in str(kwargs)
