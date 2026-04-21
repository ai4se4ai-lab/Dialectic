"""Test support for the llm-chat MCP server.

Exposes the same public API as the real server but without the
module-level sys.stdout/stdin manipulation, so tests can import
safely.  ``call_llm`` delegates to ``openai_chat.call_llm`` using
module-level variables that can be patched in tests, e.g.::

    @patch("tests.support.llm_chat_helpers.API_KEY", "test-key")
    def test_something(self): ...
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

# Ensure openai_chat is importable
# parents[0]=tests/support  parents[1]=tests  parents[2]=Dialectic (repo root)
_REPO_ROOT = Path(__file__).resolve().parents[2]
_MCP_DIR = _REPO_ROOT / "mcp-servers" / "llm-chat"
sys.path.insert(0, str(_MCP_DIR))

import openai_chat as _oc  # noqa: E402

# ---------------------------------------------------------------------------
# Module-level config mirrors openai_chat.py; individual tests can patch these.
# ---------------------------------------------------------------------------
API_KEY: str = os.environ.get("LLM_API_KEY", "")
BASE_URL: str = os.environ.get("LLM_BASE_URL", "https://api.openai.com/v1")
DEFAULT_MODEL: str = os.environ.get("LLM_MODEL", "gpt-4o")
FALLBACK_MODEL: str = os.environ.get("LLM_FALLBACK_MODEL", DEFAULT_MODEL)
SERVER_NAME: str = os.environ.get("LLM_SERVER_NAME", "llm-chat")
INSECURE_NO_AUTH: bool = os.environ.get("LLM_INSECURE_NO_AUTH", "").strip() == "1"


def call_llm(messages: list[dict], model: str | None = None) -> tuple[str | None, str | None]:
    """Thin wrapper around openai_chat.call_llm using patchable module globals."""
    return _oc.call_llm(
        messages,
        model,
        api_key=API_KEY,
        base_url=BASE_URL,
        default_model=DEFAULT_MODEL,
        fallback_model=FALLBACK_MODEL,
        insecure_no_auth=INSECURE_NO_AUTH,
    )


def handle_request(request: dict) -> dict | None:
    """Route a JSON-RPC request; mirrors server.py handle_request without I/O."""
    method = request.get("method", "")
    params = request.get("params", {})
    request_id = request.get("id")

    if request_id is None:
        return None

    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": request_id,
            "result": {
                "protocolVersion": "2024-11-05",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": SERVER_NAME, "version": "3.0.0"},
            },
        }

    elif method == "ping":
        return {"jsonrpc": "2.0", "id": request_id, "result": {}}

    elif method == "tools/list":
        return {
            "jsonrpc": "2.0",
            "id": request_id,
            "result": {
                "tools": [{
                    "name": "chat",
                    "description": (
                        f"Send a message to {DEFAULT_MODEL} and get a response. "
                        "Use this for research reviews, code analysis, and general AI tasks."
                    ),
                    "inputSchema": {
                        "type": "object",
                        "properties": {
                            "prompt": {"type": "string", "description": "The prompt to send"},
                            "model": {"type": "string", "description": f"Model to use (default: {DEFAULT_MODEL})"},
                            "system": {"type": "string", "description": "Optional system prompt"},
                        },
                        "required": ["prompt"],
                    },
                }]
            },
        }

    elif method == "tools/call":
        tool_name = params.get("name", "")
        arguments = params.get("arguments", {})

        if tool_name == "chat":
            prompt = arguments.get("prompt", "")
            model = arguments.get("model", DEFAULT_MODEL)
            system = arguments.get("system", "")

            messages: list[dict] = []
            if system:
                messages.append({"role": "system", "content": system})
            messages.append({"role": "user", "content": prompt})

            content, error = call_llm(messages, model)

            if error:
                return {
                    "jsonrpc": "2.0",
                    "id": request_id,
                    "result": {
                        "content": [{"type": "text", "text": f"Error: {error}"}],
                        "isError": True,
                    },
                }

            return {
                "jsonrpc": "2.0",
                "id": request_id,
                "result": {"content": [{"type": "text", "text": content}]},
            }

        return {
            "jsonrpc": "2.0",
            "id": request_id,
            "error": {"code": -32601, "message": f"Unknown tool: {tool_name}"},
        }

    else:
        return {
            "jsonrpc": "2.0",
            "id": request_id,
            "error": {"code": -32601, "message": f"Unknown method: {method}"},
        }
