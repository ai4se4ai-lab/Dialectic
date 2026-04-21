"""OpenAI-compatible chat completion client used by the llm-chat MCP server.

This module is intentionally free of side-effects at import time (no
sys.stdout/stdin manipulation, no module-level HTTP calls) so that it
can be imported directly from tests without ceremony.

Environment variables
---------------------
LLM_API_KEY           API key for cloud providers.  Leave empty when
                       running against a local Ollama endpoint and set
                       LLM_INSECURE_NO_AUTH=1 instead.
LLM_BASE_URL          Base URL of the OpenAI-compatible API.
                       Default: https://api.openai.com/v1
LLM_MODEL             Primary model name.  Default: gpt-4o
LLM_FALLBACK_MODEL    Model used on third attempt after two 504 errors.
                       Default: same as LLM_MODEL
LLM_INSECURE_NO_AUTH  Set to "1" to call Ollama (or any endpoint) without
                       an Authorization header.  Only use on trusted
                       cluster-internal networks — never against a public API.
"""

from __future__ import annotations

import os
import httpx

# ---------------------------------------------------------------------------
# Module-level config — read from environment at import time so that
# unittest.mock.patch("…openai_chat.API_KEY", …) works correctly.
# ---------------------------------------------------------------------------
API_KEY: str = os.environ.get("LLM_API_KEY", "")
BASE_URL: str = os.environ.get("LLM_BASE_URL", "https://api.openai.com/v1")
DEFAULT_MODEL: str = os.environ.get("LLM_MODEL", "gpt-4o")
FALLBACK_MODEL: str = os.environ.get("LLM_FALLBACK_MODEL", DEFAULT_MODEL)
INSECURE_NO_AUTH: bool = os.environ.get("LLM_INSECURE_NO_AUTH", "").strip() == "1"


def call_llm(
    messages: list[dict],
    model: str | None = None,
    *,
    api_key: str | None = None,
    base_url: str | None = None,
    default_model: str | None = None,
    fallback_model: str | None = None,
    insecure_no_auth: bool | None = None,
    max_tokens: int = 4096,
    timeout: float = 300.0,
) -> tuple[str | None, str | None]:
    """Call an OpenAI-compatible chat completions endpoint.

    The function tries up to three times with the following strategy:
      attempt 1 – primary model
      attempt 2 – primary model (retry on 504)
      attempt 3 – fallback model (different model on 504, same on other errors)

    Parameters override the corresponding module-level defaults when given,
    which is useful for testing without patching globals.

    Returns
    -------
    (content, None)   on success
    (None, error_msg) on failure
    """
    _api_key = api_key if api_key is not None else API_KEY
    _base_url = (base_url or BASE_URL).rstrip("/")
    _default_model = default_model or DEFAULT_MODEL
    _fallback_model = fallback_model or FALLBACK_MODEL
    _insecure = insecure_no_auth if insecure_no_auth is not None else INSECURE_NO_AUTH

    # Auth gate: require a key unless the caller has explicitly opted out.
    if not _api_key and not _insecure:
        return None, (
            "LLM_API_KEY environment variable not set. "
            "For local Ollama endpoints set LLM_INSECURE_NO_AUTH=1."
        )

    use_model = model or _default_model
    url = f"{_base_url}/chat/completions"

    base_headers: dict[str, str] = {"Content-Type": "application/json"}
    if _api_key:
        base_headers["Authorization"] = f"Bearer {_api_key}"

    for attempt in range(3):
        current_model = use_model if attempt < 2 else _fallback_model
        payload = {
            "model": current_model,
            "messages": messages,
            "max_tokens": max_tokens,
        }

        try:
            with httpx.Client(timeout=timeout) as client:
                response = client.post(url, headers=base_headers, json=payload)

                if response.status_code == 504:
                    if attempt < 2:
                        continue

                if response.status_code != 200:
                    return None, f"API error {response.status_code}: {response.text[:500]}"

                data = response.json()
                content: str = data["choices"][0]["message"]["content"]

                if current_model != use_model:
                    note = (
                        f"\n\n[Note: Used fallback model {current_model} "
                        f"after 504 timeout with {use_model}]"
                    )
                    content = note + "\n" + content

                return content, None

        except Exception as exc:
            if attempt == 2:
                return None, str(exc)

    return None, "All attempts failed with 504 Gateway Timeout"
