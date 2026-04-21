"""Stdlib-only .env file loader.

Loads KEY=VALUE lines from a .env file into os.environ, skipping keys
that are already present (so exported shell vars always win).

Usage
-----
    from tools.env_loader import load_env
    load_env()                        # reads repo-root/.env
    load_env("/path/to/custom.env")   # explicit path
    load_env(override=True)           # override already-set vars

The path is resolved as follows (first match wins):
  1. ``DIALECTIC_ENV_FILE`` environment variable (if set)
  2. ``env_file`` argument (if given)
  3. ``.env`` in the repository root (directory containing this file's parent)
"""

from __future__ import annotations

import os
from pathlib import Path


def _repo_root() -> Path:
    """Return the directory that contains the ``tools/`` folder."""
    return Path(__file__).resolve().parent.parent


def _parse_env_file(path: Path) -> dict[str, str]:
    """Parse a .env file and return a dict of key→value pairs.

    Rules:
    - Lines beginning with ``#`` (after stripping) are comments.
    - Empty lines are skipped.
    - ``export KEY=VALUE`` syntax is supported.
    - Values may be single- or double-quoted (outer quotes are stripped).
    - No variable interpolation is performed.
    """
    result: dict[str, str] = {}
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return result

    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export "):].strip()
        if "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip()
        if not key:
            continue
        # Strip matching outer quotes
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ('"', "'"):
            value = value[1:-1]
        result[key] = value
    return result


def load_env(
    env_file: str | Path | None = None,
    *,
    override: bool = False,
) -> list[str]:
    """Load variables from a .env file into ``os.environ``.

    Parameters
    ----------
    env_file:
        Path to the .env file. Falls back to ``DIALECTIC_ENV_FILE`` env var,
        then ``<repo_root>/.env``.
    override:
        When ``True``, existing environment variables are overwritten.
        Default ``False`` keeps already-exported shell variables untouched.

    Returns
    -------
    list[str]
        Names of the variables that were actually set (for logging/debugging).
    """
    # Resolve target file
    target: Path | None = None
    if env_file is not None:
        target = Path(env_file)
    elif "DIALECTIC_ENV_FILE" in os.environ:
        target = Path(os.environ["DIALECTIC_ENV_FILE"])
    else:
        candidate = _repo_root() / ".env"
        if candidate.is_file():
            target = candidate

    if target is None or not target.is_file():
        return []

    loaded: list[str] = []
    for key, value in _parse_env_file(target).items():
        if override or key not in os.environ:
            os.environ[key] = value
            loaded.append(key)
    return loaded
