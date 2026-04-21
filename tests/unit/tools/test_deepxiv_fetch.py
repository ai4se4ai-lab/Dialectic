"""Unit tests for tools/deepxiv_fetch.py."""

import importlib.util
import json
from pathlib import Path
from subprocess import CompletedProcess

import pytest

# parents[0]=tests/unit/tools  parents[1]=tests/unit  parents[2]=tests  parents[3]=Dialectic
_REPO_ROOT = Path(__file__).resolve().parents[3]
MODULE_PATH = _REPO_ROOT / "tools" / "deepxiv_fetch.py"


def load_module():
    spec = importlib.util.spec_from_file_location("deepxiv_fetch", MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_ensure_deepxiv_installed_returns_error_when_binary_missing(monkeypatch):
    deepxiv_fetch = load_module()
    monkeypatch.setattr(deepxiv_fetch.shutil, "which", lambda _: None)
    info = deepxiv_fetch.ensure_deepxiv_installed()
    assert info["ok"] is False
    assert "pip install deepxiv-sdk" in info["message"]


def test_run_cli_json_returns_decoded_payload(monkeypatch):
    deepxiv_fetch = load_module()
    monkeypatch.setattr(deepxiv_fetch.shutil, "which", lambda _: "deepxiv")

    def fake_run(*args, **kwargs):
        return CompletedProcess(
            args=args[0],
            returncode=0,
            stdout=json.dumps({"results": []}),
            stderr="",
        )

    monkeypatch.setattr(deepxiv_fetch.subprocess, "run", fake_run)
    result = deepxiv_fetch.run_cli_json(["fetch", "2301.07041"])
    assert result == {"results": []}


def test_run_cli_json_raises_on_nonzero_exit(monkeypatch):
    deepxiv_fetch = load_module()
    monkeypatch.setattr(deepxiv_fetch.shutil, "which", lambda _: "deepxiv")

    def fake_run(*args, **kwargs):
        return CompletedProcess(args=args[0], returncode=1, stdout="", stderr="error msg")

    monkeypatch.setattr(deepxiv_fetch.subprocess, "run", fake_run)

    with pytest.raises(Exception):
        deepxiv_fetch.run_cli_json(["fetch", "bad-id"])


def test_run_cli_text_returns_stdout(monkeypatch):
    """run_cli_text should return the raw stdout string."""
    deepxiv_fetch = load_module()
    monkeypatch.setattr(deepxiv_fetch.shutil, "which", lambda _: "deepxiv")

    def fake_run(*args, **kwargs):
        return CompletedProcess(args=args[0], returncode=0, stdout="plain output", stderr="")

    monkeypatch.setattr(deepxiv_fetch.subprocess, "run", fake_run)
    result = deepxiv_fetch.run_cli_text(["summary", "1706.03762"])
    assert "plain output" in result
