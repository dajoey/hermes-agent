"""Process client for agy (Antigravity CLI) headless stream-json mode.

Each chat-completions call spawns one agy child, feeds the prompt over STDIN as a
single stream-json user event, and RELAYS the child's NDJSON event stream to the
caller WHILE THE RUN IS IN FLIGHT:

- ``step_update``/``agent_response`` ``text_delta`` fragments are yielded as
  OpenAI stream chunks the moment they arrive (true streaming — the consumer
  sees tokens as agy produces them, not one burst after process exit).
- Silent stretches (agy thinking, tool steps, checkpoint phases) emit
  choice-less keepalive chunks so Hermes' stale-stream watchdog sees liveness
  instead of killing the call at its idle threshold.
- The terminal ``result`` event supplies status + usage; failures raise before
  any finish_reason chunk, so the conversation loop can retry/fallback.

EMPTY-SUCCESS SEMANTICS (the 2026-09-08 mid-task provider-switch bug): when agy
returns SUCCESS but no deliverable text was relayed (reasoning consumed the
output budget, or the text only exists in ``result.response``), this client
NEVER hands the loop an empty ``stop`` completion — that classifies as an
invalid/empty response and the loop EAGERLY switches providers mid-task. Instead:
text found only in ``result.response`` is emitted as content; a genuinely empty
run is reported as ``finish_reason="length"`` so ``recover_from_truncation``
continues ON THE SAME PROVIDER with the one-shot reasoning-off override — which
``_reasoning_disable_from_kwargs`` maps to ``--effort low`` for the continuation.
An unparseable ``<tool_call>`` fence (model tried to call a tool, JSON malformed)
raises with the raw excerpt instead of silently degrading to an empty response.

Tool schemas are inlined into the prompt via the ```hermes-tools fence
(extracted by acp_openai_bridge.extract_tool_calls_from_text). While streaming,
text is held back from the moment it could be the start of a ``<tool_call>``
fence, so a fence is never rendered to the UI as prose; it is converted to real
tool-call deltas at finalization.

agy-specific: model slug's trailing -<effort> maps to --effort, and the slug must
be stripped before --model (agy knows 'gemini-3.1-pro', not 'gemini-3.1-pro-high').

Timeouts are IDLE-based (``HERMES_AGY_IDLE_TIMEOUT``, default 240s with no
stream events at all) plus agy's own ``--print-timeout`` as the hard ceiling —
a run that keeps producing tokens can run as long as agy allows it to.
"""
from __future__ import annotations

import json
import logging
import os
import queue
import re
import shlex
import subprocess
import threading
import time
from types import SimpleNamespace
from typing import Any, Generator

from agent.acp_openai_bridge import (
    TOOL_CALL_BLOCK_RE as _TOOL_CALL_BLOCK_RE,
    extract_tool_calls_from_text as _extract_tool_calls_from_text,
    render_tool_bridge_sections as _render_tool_bridge_sections,
)

logger = logging.getLogger(__name__)

_MODEL_SLUG_RE = re.compile(r"^(gemini-[0-9.]+-(?:pro|flash))-(high|medium|low)$")
_EFFORT_SLUG_TO_FLAG = {"high": "high", "medium": "medium", "low": "low"}

_TOOL_OPEN = "<tool_call>"
_TOOL_CLOSE = "</tool_call>"
_MAX_PARTIAL_OPEN = len(_TOOL_OPEN) - 1

AGY_PREAMBLE = (
    "You are being called by Hermes through the `agy` headless print interface. "
    "You have NO local tools (no shell, no filesystem, no browser) — this is a "
    "transcription bridge only. Do NOT attempt to call tools yourself. "
    "Reply with plain text, or call the caller's tools via the ```hermes-tools "
    "fenced block shown below (if any tools are listed)."
)


def _env_float(name: str, default: float) -> float:
    raw = (os.getenv(name) or "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _resolve_command() -> str:
    return os.getenv("HERMES_AGY_COMMAND", "").strip() or "agy"


def _resolve_args() -> list[str]:
    return shlex.split(os.getenv("HERMES_AGY_ARGS", "").strip()) or [
        "--mode", "plan",
        "--output-format", "stream-json",
        "--print-timeout", "600s",
    ]


def _split_model(slug: str) -> tuple[str, str | None]:
    m = _MODEL_SLUG_RE.match(str(slug or "").strip())
    if not m:
        # Non-gemini slug (e.g. claude-*): agy rejects --effort for these
        # models ("--effort is not supported for model ...", verified live
        # 2026-09-07), so return effort=None and omit the flag entirely.
        return str(slug or "gemini-3.1-pro"), None
    return m.group(1), _EFFORT_SLUG_TO_FLAG.get(m.group(2), "high")


def _partial_open_len(tail: str) -> int:
    """Length of the longest suffix of ``tail`` that is a proper prefix of
    ``<tool_call>`` (so a delta ending mid-tag, e.g. ``"... <tool"``, is held
    back until the next fragment resolves or kills the hypothesis)."""
    for size in range(min(len(tail), _MAX_PARTIAL_OPEN), 0, -1):
        if _TOOL_OPEN.startswith(tail[-size:]):
            return size
    return 0


def _drain_safe_text(buffer: str) -> tuple[str, str, str]:
    """Split buffered text into (safe-to-emit, hold-back, consumed-fences).

    Holds back: an in-progress ``<tool_call>`` fence (from its opening tag until
    its closing tag), and any trailing partial opening tag. Closed fences are
    returned separately — the relay re-joins them at finalization so
    ``extract_tool_calls_from_text`` sees them, but they are never emitted live.
    """
    emit_parts: list[str] = []
    fence_parts: list[str] = []
    while buffer:
        idx = buffer.find(_TOOL_OPEN)
        if idx == -1:
            hold = _partial_open_len(buffer)
            if hold == len(buffer):
                return "".join(emit_parts), buffer, "".join(fence_parts)
            emit_parts.append(buffer[:-hold] if hold else buffer)
            return "".join(emit_parts), (buffer[-hold:] if hold else ""), "".join(fence_parts)
        emit_parts.append(buffer[:idx])
        buffer = buffer[idx:]
        close_idx = buffer.find(_TOOL_CLOSE)
        if close_idx == -1:
            # Fence opened but not closed yet: hold the whole fence tail.
            return "".join(emit_parts), buffer, "".join(fence_parts)
        fence_parts.append(buffer[:close_idx + len(_TOOL_CLOSE)])
        buffer = buffer[close_idx + len(_TOOL_CLOSE):]
    return "", "", "".join(fence_parts)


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


def _repair_fence_bodies(text: str) -> str | None:
    """Best-effort repair of common LLM JSON quirks inside ``<tool_call>`` fences.

    Returns the repaired full text when at least one fence body was changed, else
    None (caller keeps the original). Repairs: trailing commas before ``}``/`]``,
    Python-style ``True``/``False``/``None`` literals. Anything else (unescaped
    newlines in strings, single quotes) is left for the loud-failure path.
    """
    from agent.acp_openai_bridge import TOOL_CALL_BLOCK_RE

    changed = False

    def _fix(m: re.Match) -> str:
        nonlocal changed
        body = m.group(1)
        try:
            json.loads(body)
            return m.group(0)
        except Exception:
            pass
        repaired = re.sub(r",\s*([}\]])", r"\1", body)
        repaired = re.sub(r"\bTrue\b", "true", repaired)
        repaired = re.sub(r"\bFalse\b", "false", repaired)
        repaired = re.sub(r"\bNone\b", "null", repaired)
        try:
            json.loads(repaired)
        except Exception:
            return m.group(0)  # unrepairable — keep original for the loud failure
        changed = True
        return m.group(0).replace(body, repaired)

    out = TOOL_CALL_BLOCK_RE.sub(_fix, text)
    return out if changed else None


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


def _stream_chunk(model_name: str, *, content: str | None = None,
                  tool_call_deltas: list | None = None, finish_reason: str | None = None) -> SimpleNamespace:
    delta = SimpleNamespace(
        role="assistant" if (content or tool_call_deltas or finish_reason) else None,
        content=content, tool_calls=tool_call_deltas,
        reasoning_content=None, reasoning=None,
    )
    return SimpleNamespace(
        choices=[SimpleNamespace(index=0, delta=delta, finish_reason=finish_reason)],
        model=model_name, usage=None,
    )


class _AgyChild:
    """One spawned agy process with stdin/stdout/stderr pump threads.

    Pumps exist so the generator never blocks on a pipe that could fill (deadlock),
    and so stderr is captured without competing reads. stdout lines land on a
    queue; ``None`` is the end-of-stream sentinel.
    """

    def __init__(self, argv: list[str], ndjson: str):
        self.proc = subprocess.Popen(
            argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, encoding="utf-8", errors="replace",
        )
        assert self.proc.stdin is not None
        assert self.proc.stdout is not None
        assert self.proc.stderr is not None
        stdin, stdout, stderr = self.proc.stdin, self.proc.stdout, self.proc.stderr
        self.lines: "queue.Queue[str | None]" = queue.Queue()
        self._stderr_buf: list[str] = []
        threading.Thread(target=self._pump_stdin, args=(stdin, ndjson), daemon=True).start()
        threading.Thread(target=self._pump_stdout, args=(stdout,), daemon=True).start()
        threading.Thread(target=self._pump_stderr, args=(stderr,), daemon=True).start()

    def _pump_stdin(self, stdin, ndjson: str) -> None:
        try:
            stdin.write(ndjson)
            stdin.flush()
        except Exception:
            pass
        finally:
            try:
                stdin.close()
            except Exception:
                pass

    def _pump_stdout(self, stdout) -> None:
        try:
            for line in stdout:
                self.lines.put(line)
        except Exception:
            pass
        finally:
            self.lines.put(None)

    def _pump_stderr(self, stderr) -> None:
        try:
            for chunk in iter(lambda: stderr.readline() or "", ""):
                self._stderr_buf.append(chunk)
        except Exception:
            pass

    def stderr_text(self) -> str:
        return "".join(self._stderr_buf)

    def kill(self) -> None:
        try:
            if self.proc.poll() is None:
                self.proc.terminate()
                try:
                    self.proc.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
                    self.proc.wait(timeout=2)
        except Exception:
            pass


class AgyProcessClient:
    """Minimal OpenAI-compatible facade driving `agy --mode plan` per call.

    ``create(stream=True)`` returns a GENERATOR over OpenAI-shaped chunks that
    relays agy's stream-json events live; ``create(stream=False)`` drains the
    same relay internally and returns one completion object.
    """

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
        self._last_completion: Any = None

    def close(self) -> None:
        with self._lock:
            proc, self._active_process = self._active_process, None
        self.is_closed = True
        if proc is not None:
            try:
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=2)
                    except subprocess.TimeoutExpired:
                        proc.kill()
            except Exception:
                pass

    # ── relay ───────────────────────────────────────────────────────────

    def _relay(self, argv: list[str], ndjson: str, model_name: str) -> Generator[Any, None, None]:
        child: _AgyChild | None = None
        try:
            child = _AgyChild(argv, ndjson)
            with self._lock:
                self._active_process = child.proc
            yield from self._relay_events(child, model_name)
        finally:
            if child is not None:
                child.kill()
            with self._lock:
                if self._active_process is not None and child is not None \
                        and self._active_process is child.proc:
                    self._active_process = None

    def _relay_events(self, child: _AgyChild, model_name: str) -> Generator[Any, None, None]:
        idle_timeout = _env_float("HERMES_AGY_IDLE_TIMEOUT", 240.0)
        keepalive_every = _env_float("HERMES_AGY_KEEPALIVE_SECONDS", 15.0)

        emitted_parts: list[str] = []   # text already yielded to the consumer
        held = ""                       # text held back (fence in progress / partial tag)
        fences = ""                     # closed <tool_call> fences (joined at finalization)
        result: dict | None = None
        last_activity = time.monotonic()
        last_keepalive = time.monotonic()

        while True:
            try:
                line = child.lines.get(timeout=0.5)
            except queue.Empty:
                now = time.monotonic()
                if now - last_activity > idle_timeout:
                    child.kill()
                    raise RuntimeError(
                        f"agy idle for {now - last_activity:.0f}s with no stream events; "
                        f"stderr: {child.stderr_text()[-400:]}"
                    ) from None
                if keepalive_every > 0 and now - last_keepalive >= keepalive_every:
                    last_keepalive = now
                    # Choice-less keepalive: feeds Hermes' stale-stream watchdog
                    # without contributing content (consumer treats it as a no-op).
                    yield SimpleNamespace(choices=[], model=model_name, usage=None)
                continue
            if line is None:
                break
            last_activity = time.monotonic()
            line = line.strip()
            if not line.startswith("{"):
                continue
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                continue
            kind = ev.get("event")
            if kind == "result":
                result = ev.get("result") or {}
                break  # result is terminal per the stream-json contract
            if kind == "init":
                # Earliest liveness proof: the child booted and is running.
                yield SimpleNamespace(choices=[], model=model_name, usage=None)
                continue
            if kind != "step_update":
                continue
            su = ev.get("step_update") or {}
            delta_text = su.get("text_delta")
            if not (isinstance(delta_text, str) and delta_text):
                # user_input/tool/checkpoint transitions: forward as keepalive so
                # silent phases (agy thinking between steps) still look live.
                yield SimpleNamespace(choices=[], model=model_name, usage=None)
                continue
            held += delta_text
            safe, held, closed = _drain_safe_text(held)
            if closed:
                fences += closed
            if safe:
                emitted_parts.append(safe)
                yield _stream_chunk(model_name, content=safe)

        if result is None:
            raise RuntimeError(
                f"agy stream ended without a result event; stderr: {child.stderr_text()[-400:]}")
        if result.get("status") != "SUCCESS":
            raise RuntimeError(
                f"agy run failed: {result.get('error') or 'unknown'} (status={result.get('status')})")

        usage = result.get("usage") or {}
        usage_obj = SimpleNamespace(
            prompt_tokens=usage.get("input_tokens", 0),
            completion_tokens=usage.get("output_tokens", 0),
            total_tokens=usage.get("total_tokens", 0),
        )
        # Full text = emitted prose + held-back tails + closed fences; extraction
        # strips the fences (never shown live) and yields the tool calls.
        full_text = "".join(emitted_parts) + held + fences
        result_response = result.get("response")
        if not isinstance(result_response, str):
            result_response = ""
        if result_response and not (emitted_parts or held or fences):
            # agy sometimes relays NO text_delta events but still puts the full
            # deliverable in result.response (verified live 2026-09-08). Emit it
            # as content so the loop never sees an empty stream. When deltas WERE
            # relayed they are authoritative — result.response duplicates them
            # (the fake harness pins this) and must not be merged in.
            safe, held, closed = _drain_safe_text(result_response)
            if closed:
                fences = closed
            full_text = safe + held + fences
            if safe:
                emitted_parts.append(safe)
                yield _stream_chunk(model_name, content=safe)

        # Best-effort fence-body repair BEFORE extraction: without it a fence
        # with trailing commas / Python literals is consumed-and-dropped by
        # extract_tool_calls_from_text and the text vanishes silently (the
        # "empty stop completion" bug shape).
        if _TOOL_CALL_BLOCK_RE.search(full_text):
            repaired = _repair_fence_bodies(full_text)
            if repaired is not None:
                full_text = repaired

        fence_hits = len(_TOOL_CALL_BLOCK_RE.findall(full_text))
        tool_calls, cleaned = _extract_tool_calls_from_text(full_text)
        if fence_hits and not tool_calls:
            # The model DID try to call a tool (fence(s) present) but none
            # parsed even after repair — silently degrading to an empty/plain
            # stop hands the loop a hollow completion. Fail loud instead.
            _excerpt = full_text[:600]
            raise RuntimeError(
                "agy returned SUCCESS with unparseable <tool_call> fence(s) — "
                f"raw excerpt: {_excerpt!r}"
            )

        visible_text = (cleaned or "").strip()
        if tool_calls:
            for index, tc in enumerate(tool_calls):
                yield _stream_chunk(model_name, tool_call_deltas=[SimpleNamespace(
                    index=index, id=getattr(tc, "id", None), type="function",
                    function=SimpleNamespace(name=tc.function.name, arguments=tc.function.arguments),
                )])
            finish_reason = "tool_calls"
        elif visible_text:
            finish_reason = "stop"
        else:
            # SUCCESS with zero deliverable text (thinking consumed the output
            # budget). NEVER hand the loop an empty "stop" — that classifies as
            # an invalid/empty response and eagerly switches providers mid-task
            # (turn_response_check.retry_invalid_response). Report "length" so
            # recover_from_truncation continues ON THE SAME PROVIDER with the
            # one-shot reasoning-off override (mapped to --effort low here).
            finish_reason = "length"

        message = SimpleNamespace(
            content=cleaned or None, tool_calls=tool_calls or None,
            reasoning=None, reasoning_content=None, reasoning_details=None,
        )
        self._last_completion = SimpleNamespace(
            choices=[SimpleNamespace(message=message, finish_reason=finish_reason)],
            usage=usage_obj, model=model_name,
        )
        yield _stream_chunk(model_name, finish_reason=finish_reason)
        yield SimpleNamespace(choices=[], model=model_name, usage=usage_obj)

    # ── entry point ─────────────────────────────────────────────────────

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
        relay = self._relay(argv, ndjson, model or "agy")
        if stream:
            return relay
        for _ in relay:
            pass
        return self._last_completion
