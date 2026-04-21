#!/usr/bin/env python3
"""Headless LLM chat completion CLI.

Sends a single prompt to the configured LLM endpoint and writes the response
to stdout (default) or to a Markdown file (--output).  Designed for use in
Slurm worker jobs and CI checks where no IDE or MCP host is available.

Configuration is read from environment variables (same as the llm-chat MCP
server): LLM_BASE_URL, LLM_MODEL, LLM_API_KEY, LLM_INSECURE_NO_AUTH.
A .env file is loaded automatically if present in the repository root.

Usage
-----
    # Basic
    python tools/llm_complete.py --prompt "Summarise attention mechanisms."

    # With system prompt and file output
    python tools/llm_complete.py \\
        --prompt "Write a three-bullet summary of RLHF." \\
        --system "You are a concise research assistant." \\
        --output outputs/rlhf_summary.md

    # Smoke-test the local Ollama endpoint (exits non-zero on failure)
    LLM_BASE_URL=http://gpu-node:11434/v1 \\
    LLM_MODEL=llama3.2 \\
    LLM_INSECURE_NO_AUTH=1 \\
    python tools/llm_complete.py --prompt "Reply OK only." --smoke

    # Pipe a prompt from a file
    python tools/llm_complete.py --prompt-file prompts/my_prompt.txt
"""

from __future__ import annotations

import argparse
import datetime
import os
import sys
from pathlib import Path

# Make sure repo root is on sys.path so env_loader and openai_chat are importable
_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT))
sys.path.insert(0, str(_REPO_ROOT / "mcp-servers" / "llm-chat"))

from tools.env_loader import load_env  # noqa: E402
from openai_chat import call_llm, DEFAULT_MODEL, BASE_URL  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Headless LLM completion — for HPC worker nodes and CI checks.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument(
        "--prompt", "-p",
        help="Prompt text to send to the LLM.",
    )
    p.add_argument(
        "--prompt-file",
        metavar="FILE",
        help="Read prompt from a file instead of --prompt.",
    )
    p.add_argument(
        "--system", "-s",
        default="",
        help="Optional system prompt (sets the AI's role/persona).",
    )
    p.add_argument(
        "--model", "-m",
        default=None,
        help=f"Override LLM_MODEL (default from env: {DEFAULT_MODEL}).",
    )
    p.add_argument(
        "--output", "-o",
        metavar="FILE",
        help="Write response to this file (Markdown) in addition to stdout.",
    )
    p.add_argument(
        "--smoke",
        action="store_true",
        help=(
            "Smoke-test mode: exit 0 on any non-empty response, exit 1 on failure. "
            "Useful as a Slurm health check step."
        ),
    )
    p.add_argument(
        "--env-file",
        metavar="FILE",
        help="Path to a .env file (overrides DIALECTIC_ENV_FILE and auto-discovery).",
    )
    p.add_argument(
        "--max-tokens",
        type=int,
        default=4096,
        help="Maximum tokens in the response (default: 4096).",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    # Load environment configuration
    load_env(args.env_file)

    # Re-import config values after env load
    from openai_chat import DEFAULT_MODEL as _model, BASE_URL as _url  # noqa: F401
    import openai_chat as _oc

    # Resolve prompt
    prompt: str = ""
    if args.prompt_file:
        try:
            prompt = Path(args.prompt_file).read_text(encoding="utf-8").strip()
        except OSError as e:
            print(f"ERROR: Cannot read prompt file: {e}", file=sys.stderr)
            return 1
    elif args.prompt:
        prompt = args.prompt.strip()
    else:
        parser.error("Provide --prompt or --prompt-file.")

    if not prompt:
        print("ERROR: Prompt is empty.", file=sys.stderr)
        return 1

    model = args.model or _oc.DEFAULT_MODEL

    print(f"[llm_complete] endpoint : {_oc.BASE_URL}", file=sys.stderr)
    print(f"[llm_complete] model    : {model}", file=sys.stderr)
    print(f"[llm_complete] auth     : {'none (insecure)' if _oc.INSECURE_NO_AUTH else 'bearer'}", file=sys.stderr)

    messages: list[dict] = []
    if args.system:
        messages.append({"role": "system", "content": args.system})
    messages.append({"role": "user", "content": prompt})

    content, error = call_llm(messages, model, max_tokens=args.max_tokens)

    if error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1

    if args.smoke:
        if content and content.strip():
            print(f"[llm_complete] Smoke test PASSED. Response: {content.strip()[:120]}", file=sys.stderr)
            return 0
        print("[llm_complete] Smoke test FAILED: empty response.", file=sys.stderr)
        return 1

    # Print to stdout
    print(content)

    # Optionally write to a Markdown file
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        md_content = (
            f"# LLM Research Output\n\n"
            f"**Generated:** {timestamp}  \n"
            f"**Model:** {model}  \n"
            f"**Endpoint:** {_oc.BASE_URL}  \n\n"
            f"## Prompt\n\n{prompt}\n\n"
            f"## Response\n\n{content}\n"
        )
        out_path.write_text(md_content, encoding="utf-8")
        print(f"[llm_complete] Output saved to: {out_path}", file=sys.stderr)

    return 0


if __name__ == "__main__":
    sys.exit(main())
