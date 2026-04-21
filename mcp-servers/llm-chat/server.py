#!/usr/bin/env python3
"""Generic LLM Chat MCP Server - Supports any OpenAI-compatible API

Environment Variables
---------------------
LLM_API_KEY          API key (required for cloud; leave empty for local Ollama)
LLM_BASE_URL         API base URL (default: https://api.openai.com/v1)
LLM_MODEL            Model name (default: gpt-4o)
LLM_FALLBACK_MODEL   Fallback model on 504 timeout (default: LLM_MODEL)
LLM_SERVER_NAME      Server name for MCP (default: llm-chat)
LLM_INSECURE_NO_AUTH Set to "1" for Ollama / local endpoints that need no
                     bearer token.  Only use on trusted cluster networks.

HPC / Ollama quick-start
------------------------
Source the endpoint file written by the GPU job, then start this server:

    source /scratch/$USER/dialectic/llm_endpoint.env
    python mcp-servers/llm-chat/server.py

Supported Providers (examples):
    OpenAI:   LLM_BASE_URL=https://api.openai.com/v1 LLM_MODEL=gpt-4o
    DeepSeek: LLM_BASE_URL=https://api.deepseek.com/v1 LLM_MODEL=deepseek-chat
    Kimi:     LLM_BASE_URL=https://api.moonshot.cn/v1 LLM_MODEL=moonshot-v1-32k
    Ollama:   LLM_BASE_URL=http://<host>:11434/v1 LLM_MODEL=llama3.2
              LLM_INSECURE_NO_AUTH=1
"""

import json
import os
import sys
import tempfile

# ---------------------------------------------------------------------------
# Load .env before reading any config so that all downstream os.environ.get
# calls pick up values from the file.  Existing exported vars take precedence.
# ---------------------------------------------------------------------------
_here = os.path.dirname(os.path.abspath(__file__))
_repo_root = os.path.join(_here, "..", "..")
sys.path.insert(0, _repo_root)
try:
    from tools.env_loader import load_env as _load_env
    _load_env()
except Exception:
    pass

# Force unbuffered stdout/stdin (must happen before any other I/O)
sys.stdout = os.fdopen(sys.stdout.fileno(), 'wb', buffering=0)
sys.stdin = os.fdopen(sys.stdin.fileno(), 'rb', buffering=0)

# ---------------------------------------------------------------------------
# Configuration – read after env file is loaded
# ---------------------------------------------------------------------------
SERVER_NAME = os.environ.get("LLM_SERVER_NAME", "llm-chat")
DEBUG_LOG = os.path.join(tempfile.gettempdir(), f"{SERVER_NAME}-mcp-debug.log")

# Import the shared client module (safe to import after env is loaded)
from openai_chat import (  # noqa: E402
    call_llm,
    API_KEY,
    BASE_URL,
    DEFAULT_MODEL,
    FALLBACK_MODEL,
    INSECURE_NO_AUTH,
)


def debug_log(msg: str) -> None:
    try:
        import datetime
        with open(DEBUG_LOG, "a") as f:
            f.write(f"{datetime.datetime.now()}: {msg}\n")
            f.flush()
    except Exception:
        pass


def log_error(msg: str) -> None:
    try:
        import datetime
        with open(DEBUG_LOG, "a") as f:
            f.write(f"{datetime.datetime.now()}: ERROR: {msg}\n")
    except Exception:
        pass


debug_log(f"=== {SERVER_NAME} MCP Server Starting (v3.0) ===")
debug_log(f"BASE_URL: {BASE_URL}")
debug_log(f"MODEL: {DEFAULT_MODEL}")
debug_log(f"FALLBACK_MODEL: {FALLBACK_MODEL}")
debug_log(f"API_KEY set: {bool(API_KEY)}")
debug_log(f"INSECURE_NO_AUTH: {INSECURE_NO_AUTH}")

_use_ndjson = False


def send_response(response: dict) -> None:
    global _use_ndjson
    json_str = json.dumps(response, separators=(',', ':'))
    json_bytes = json_str.encode('utf-8')

    if _use_ndjson:
        output = json_bytes + b'\n'
    else:
        header = f"Content-Length: {len(json_bytes)}\r\n\r\n".encode('utf-8')
        output = header + json_bytes

    sys.stdout.write(output)
    sys.stdout.flush()


def handle_request(request: dict) -> dict | None:
    """Route a JSON-RPC request and return the response (or None for notifications)."""
    method = request.get("method", "")
    params = request.get("params", {})
    request_id = request.get("id")

    debug_log(f"Handling method: {method}, id: {request_id}")

    # Notifications have no id and require no response
    if request_id is None:
        if method == "notifications/initialized":
            debug_log("Client initialized successfully")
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
        auth_note = "" if (API_KEY or INSECURE_NO_AUTH) else " (no auth configured)"
        return {
            "jsonrpc": "2.0",
            "id": request_id,
            "result": {
                "tools": [{
                    "name": "chat",
                    "description": (
                        f"Send a message to {DEFAULT_MODEL}{auth_note} and get a response. "
                        "Use this for research reviews, code analysis, and general AI tasks."
                    ),
                    "inputSchema": {
                        "type": "object",
                        "properties": {
                            "prompt": {
                                "type": "string",
                                "description": "The prompt to send",
                            },
                            "model": {
                                "type": "string",
                                "description": f"Model to use (default: {DEFAULT_MODEL})",
                            },
                            "system": {
                                "type": "string",
                                "description": "Optional system prompt",
                            },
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

            debug_log(f"Tool call: chat, prompt length: {len(prompt)}")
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


def read_message() -> dict | None:
    """Read a single JSON-RPC message from stdin."""
    global _use_ndjson

    line = sys.stdin.readline()
    if not line:
        return None

    line = line.decode('utf-8').rstrip('\r\n')

    if line.lower().startswith("content-length:"):
        try:
            content_length = int(line.split(":", 1)[1].strip())
        except ValueError:
            return None

        while True:
            hdr = sys.stdin.readline()
            if not hdr:
                return None
            hdr = hdr.decode('utf-8').rstrip('\r\n')
            if hdr == "":
                break

        body = sys.stdin.read(content_length)
        try:
            return json.loads(body.decode('utf-8'))
        except Exception:
            return None

    elif line.startswith("{") or line.startswith("["):
        _use_ndjson = True
        try:
            return json.loads(line)
        except Exception:
            return None

    return None


def main() -> None:
    """Main loop — read JSON-RPC messages from stdin."""
    debug_log("Entering main loop")

    while True:
        try:
            request = read_message()
            if request is None:
                debug_log("EOF, exiting")
                break

            response = handle_request(request)
            if response:
                send_response(response)

        except Exception as e:
            log_error(f"Exception: {e}")

    debug_log("=== Server Exiting ===")


if __name__ == "__main__":
    main()
