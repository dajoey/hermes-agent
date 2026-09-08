"""Process client for agy (Antigravity CLI) headless print mode.

Each chat-completions call spawns one agy child with a single prompt and reads the
NDJSON event stream until `result`. Tool schemas are inlined into the prompt via the
```hermes-tools fence (extracted by acp_openai_bridge.extract_tool_calls_from_text).

agy-specific: model slug's trailing -<effort> maps to --effort, and the slug must be
stripped before --model (agy knows 'gemini-3.1-pro', not 'gemini-3.1-pro-high').
"""
from __future__ import annotations

import contextlib
import json
import logging
import os
import re
import subprocess
import threading
from types import SimpleNamespace
from typing import Any

from agent.acp_openai_bridge import (
    completion_to_stream_chunks as _completion_to_stream_chunks,
    extract_tool_calls_from_text as _extract_tool_calls_from_text,
    render_tool_bridge_sections as _render_tool_bridge_sections,
)

logger = logging.getLogger(__name__)

_MODEL_SLUG_RE = re.compile(r"^(gemini-[0-9.]+-(?:pro|flash))-(high|medium|low)$")
_EFFORT_SLUG_TO_FLAG = {"high": "high", "medium": "medium", "low": "low"}

AGY_PREAMBLE = (
    "You are being called by Hermes through the `agy` headless print interface. "
    "You have NO local tools (no shell, no filesystem, no browser) — this is a "
    "transcription bridge only. Do NOT attempt to call tools yourself. "
    "Reply with plain text, or call the caller's tools via the ```hermes-tools "
    "fenced block shown below (if any tools are listed)."
)


def _resolve_command() -> str:
    return os.getenv("HERMES_AGY_COMMAND", "").strip() or "agy"


def _resolve_args() -> list[str]:
    import shlex
    return shlex.split(os.getenv("HERMES_AGY_ARGS", "").strip()) or [
        "--mode", "plan",
        "--output-format", "stream-json",
        "--print-timeout", "300s",
    ]


def _split_model(slug: str) -> tuple[str, str | None]:
    m = _MODEL_SLUG_RE.match(str(slug or "").strip())
    if not m:
        # Non-gemini slug (e.g. claude-*): agy rejects --effort for these
        # models ("--effort is not supported for model ...", verified live
        # 2026-09-07), so return effort=None and omit the flag entirely.
        return str(slug or "gemini-3.1-pro"), None
    return m.group(1), _EFFORT_SLUG_TO_FLAG.get(m.group(2), "high")


def _format_messages_as_prompt(messages, tools=None) -> str:
    parts = [AGY_PREAMBLE]
    sections = _render_tool_bridge_sections(tools, tool_choice=None)
    if sections:
        parts.extend(sections)
    transcript: list[str] = []
    for msg in messages or []:
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role") or "user").strip().lower()
        content = msg.get("content")
        if isinstance(content, list):
            content = "\n".join(
                str(p.get("text", "")) for p in content
                if isinstance(p, dict) and p.get("type") == "text"
            )
        if not isinstance(content, str):
            content = json.dumps(content) if content is not None else ""
        tool_calls = msg.get("tool_calls")
        if tool_calls:
            for tc in tool_calls:
                fn = (tc or {}).get("function") or {}
                content = (content + "\n" if content else "") + (
                    "[tool call %s(%s) acknowledged]" % (fn.get("name"), fn.get("arguments"))
                )
        label = {
            "system": "[REQUESTING AGENT — context, not your identity]",
            "assistant": "[ASSISTANT'S PRIOR TURN]",
            "tool": "[RESULT OF PRIOR TOOL CALL]",
        }.get(role, "")
        transcript.append(f"{label}\n{content}".strip())
    if transcript:
        parts.append("Conversation transcript:\n\n" + "\n\n".join(transcript))
    parts.append("Continue the conversation from the latest user request with plain text.")
    return "\n\n".join(p for p in parts if p)


def _reasoning_disable_from_kwargs(kwargs: Any) -> bool:
    """True when the request carries a wire-level reasoning disable (``extra_body.reasoning``
    with ``enabled: false`` or effort ``none``/``minimal``).

    Hermes' one-shot length-continuation override (``_ephemeral_reasoning_off``) and the
    session reasoning config both travel in ``extra_body.reasoning``. Without this check
    the agy bridge ignores them entirely and continuation calls re-think at the slug's
    effort level, re-burning the output cap (kanban t_525a9e8c).
    """
    extra = kwargs.get("extra_body") if isinstance(kwargs, dict) else None
    reasoning = extra.get("reasoning") if isinstance(extra, dict) else None
    if not isinstance(reasoning, dict):
        return False
    if reasoning.get("enabled") is False:
        return True
    return str(reasoning.get("effort") or "").strip().lower() in {"none", "minimal"}


class AgyProcessClient:
    """Minimal OpenAI-compatible facade driving `agy --mode plan` per call."""

    HERMES_SKIP_TRANSPORT_WRAP = True
    HERMES_SKIP_ASYNC_WRAP = True

    def __init__(self, *, api_key=None, base_url=None, default_headers=None, **_: Any):
        self.api_key = api_key or "agy-external"
        self.base_url = base_url or "agy://local"
        self._default_headers = dict(default_headers or {})
        self._command = _resolve_command()
        self._args = _resolve_args()
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create_chat_completion))
        self.is_closed = False
        self._active_process: subprocess.Popen | None = None
        self._lock = threading.Lock()

    def close(self) -> None:
        with self._lock:
            proc, self._active_process = self._active_process, None
        self.is_closed = True
        if proc is not None:
            with contextlib.suppress(Exception):
                proc.terminate()
                proc.wait(timeout=2)
                proc.kill()

    def _create_chat_completion(
        self, *, model=None, messages=None, timeout=None, tools=None,
        tool_choice=None, stream=False, **kwargs: Any,
    ) -> Any:
        prompt_text = _format_messages_as_prompt(messages or [], tools=tools)
        base_model, effort = _split_model(model or "gemini-3.1-pro-high")
        # A wire-level reasoning disable (one-shot continuation override or session
        # config) clamps thinking to agy's lowest level — the slug suffix alone would
        # otherwise keep every continuation at top effort, re-burning the output cap.
        if effort and _reasoning_disable_from_kwargs(kwargs):
            effort = "low"
        # Prompt goes over stdin (stream-json NDJSON) — argv would blow past the
        # kernel's per-arg limit on real kanban-sized contexts.
        argv = [self._command, "--model", base_model]
        if effort:
            argv += ["--effort", effort]
        argv += [*self._args,
                 "--input-format", "stream-json",
                 "-p", ""]  # empty -p: read prompt from stdin instead
        ndjson = json.dumps({
            "type": "user", "event": "user",
            "message": {"role": "user", "content": prompt_text},
        }) + "\n"
        timeout_s = 340.0

        try:
            proc = subprocess.Popen(
                argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                text=True, encoding="utf-8", errors="replace",
            )
            self._active_process = proc
        except FileNotFoundError as exc:
            raise RuntimeError(f"agy not found at '{self._command}': set HERMES_AGY_COMMAND") from exc

        try:
            stdout, stderr = proc.communicate(input=ndjson, timeout=timeout_s)
        except subprocess.TimeoutExpired:
            proc.kill(); proc.wait()
            raise RuntimeError(f"agy timed out after {timeout_s:.0f}s")

        result = None
        for line in stdout.splitlines():
            line = line.strip()
            if not line.startswith("{"):
                continue
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                continue
            if ev.get("event") == "result":
                result = ev.get("result") or {}
        if result is None:
            raise RuntimeError(f"agy produced no result event; stderr: {stderr[-400:]}")
        if result.get("status") != "SUCCESS":
            raise RuntimeError(f"agy run failed: {result.get('error') or 'unknown'} (status={result.get('status')})")

        response_text = result.get("response") or ""
        tool_calls, cleaned = _extract_tool_calls_from_text(response_text)
        message = SimpleNamespace(
            content=cleaned or None, tool_calls=tool_calls or None,
            reasoning=None, reasoning_content=None, reasoning_details=None,
        )
        completion = SimpleNamespace(
            choices=[SimpleNamespace(message=message, finish_reason="tool_calls" if tool_calls else "stop")],
            usage=SimpleNamespace(
                prompt_tokens=(result.get("usage") or {}).get("input_tokens", 0),
                completion_tokens=(result.get("usage") or {}).get("output_tokens", 0),
                total_tokens=(result.get("usage") or {}).get("total_tokens", 0),
            ),
            model=model or "agy",
        )
        return _completion_to_stream_chunks(completion) if stream else completion
