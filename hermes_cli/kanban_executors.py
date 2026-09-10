"""``hermes kanban`` executor catalog — one interface, several coding harnesses.

A card declares WHO does the work via ``tasks.executor``:

``hermes`` (default / NULL)
    Today's behaviour, unchanged: the dispatcher spawns
    ``hermes -p <assignee> --cli chat -q "work kanban task <id>"`` and the
    worker drives itself with the ``kanban_*`` tools.

``claude-code`` / ``codex`` / ``opencode`` / ``agy``
    The dispatcher spawns ``hermes kanban run-executor <id>`` instead, which
    renders the card into a prompt, runs the external CLI once in print /
    non-interactive mode with the workspace as cwd, and writes the harness's
    final answer back onto the card (``complete_task`` / ``block_task``) with
    the argv, sandbox and exit status as event evidence.

Design rules this module enforces
---------------------------------
1. **Sandbox default is workspace-scoped, never full access.** ``NULL`` →
   :data:`SANDBOX_WORKSPACE_WRITE`. ``danger-full-access`` is reachable only
   when the card sets ``executor_sandbox`` explicitly. (Spynel's harness
   package defaults ``Sandbox`` to ``dangerFullAccess`` —
   ``internal/harness/codex.go:155-157``. This does the opposite on purpose.)
2. **A harness that cannot enforce a sandbox level must refuse it, not fake
   it.** :meth:`ExecutorSpec.sandbox_args` raises
   :class:`UnsupportedSandboxError` rather than silently downgrading, so a
   card asking for ``read-only`` never runs write-capable by accident.
3. **The work-type -> model allocation is not bypassed.** No ``--model`` is
   passed unless the card carries an explicit ``model_override``; otherwise
   each harness uses its own configured default (fleet TOKEN-MAP v2).
4. **The harness child never inherits the board handles.** ``HERMES_KANBAN_*``
   is stripped from the harness environment (a nested ``hermes`` invocation
   that inherits ``HERMES_KANBAN_TASK`` believes it is the worker for that
   card and can close it — kanban-worker skill, t_93dbeef6).
"""

from __future__ import annotations

import json
import os
import shutil
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

# --- executor names -------------------------------------------------------

EXECUTOR_HERMES = "hermes"
EXECUTOR_CLAUDE_CODE = "claude-code"
EXECUTOR_CODEX = "codex"
EXECUTOR_OPENCODE = "opencode"
EXECUTOR_AGY = "agy"

# --- sandbox levels (provider-neutral; adapters map to native flags) -------

SANDBOX_READ_ONLY = "read-only"
SANDBOX_WORKSPACE_WRITE = "workspace-write"
SANDBOX_DANGER_FULL_ACCESS = "danger-full-access"

VALID_SANDBOXES = (SANDBOX_READ_ONLY, SANDBOX_WORKSPACE_WRITE, SANDBOX_DANGER_FULL_ACCESS)

#: What a card gets when ``executor_sandbox`` is NULL. Workspace-scoped: the
#: harness may write inside its own workspace and nowhere else. Escalating to
#: full access requires the card to say so.
DEFAULT_SANDBOX = SANDBOX_WORKSPACE_WRITE

# Aliases accepted on the CLI / tool surface, normalised to the canonical name.
_SANDBOX_ALIASES = {
    "readonly": SANDBOX_READ_ONLY, "read_only": SANDBOX_READ_ONLY, "ro": SANDBOX_READ_ONLY,
    "plan": SANDBOX_READ_ONLY,
    "workspace": SANDBOX_WORKSPACE_WRITE, "workspacewrite": SANDBOX_WORKSPACE_WRITE,
    "workspace_write": SANDBOX_WORKSPACE_WRITE, "write": SANDBOX_WORKSPACE_WRITE,
    "full": SANDBOX_DANGER_FULL_ACCESS, "fullaccess": SANDBOX_DANGER_FULL_ACCESS,
    "danger": SANDBOX_DANGER_FULL_ACCESS, "dangerfullaccess": SANDBOX_DANGER_FULL_ACCESS,
    "danger_full_access": SANDBOX_DANGER_FULL_ACCESS, "yolo": SANDBOX_DANGER_FULL_ACCESS,
}

_EXECUTOR_ALIASES = {
    "": EXECUTOR_HERMES, "none": EXECUTOR_HERMES, "default": EXECUTOR_HERMES,
    "worker": EXECUTOR_HERMES, "hermes-worker": EXECUTOR_HERMES,
    "claude": EXECUTOR_CLAUDE_CODE, "claudecode": EXECUTOR_CLAUDE_CODE,
    "claude_code": EXECUTOR_CLAUDE_CODE, "cc": EXECUTOR_CLAUDE_CODE,
    "codex-cli": EXECUTOR_CODEX, "openai-codex": EXECUTOR_CODEX,
    "opencode-cli": EXECUTOR_OPENCODE, "oc": EXECUTOR_OPENCODE,
    "antigravity": EXECUTOR_AGY, "agy-cli": EXECUTOR_AGY,
}


class UnsupportedSandboxError(ValueError):
    """A harness cannot enforce the sandbox level the card asked for.

    Raised instead of downgrading: running a ``read-only`` card under a
    write-capable harness would be a silent policy violation.
    """


class UnknownExecutorError(ValueError):
    """``tasks.executor`` names a harness that is not in the catalog."""


def normalize_executor(value: Optional[str]) -> Optional[str]:
    """Canonical executor name, or ``None`` for the built-in Hermes worker.

    ``None``/``""``/``"hermes"`` all mean "unchanged behaviour" and are stored
    as NULL so an untouched board reads exactly as it did before.
    """
    if value is None:
        return None
    name = str(value).strip().lower()
    name = _EXECUTOR_ALIASES.get(name, name)
    if name == EXECUTOR_HERMES:
        return None
    if name not in _REGISTRY:
        raise UnknownExecutorError(
            f"unknown executor {value!r}; known: {', '.join(known_executor_names())}"
        )
    return name


def normalize_sandbox(value: Optional[str]) -> Optional[str]:
    """Canonical sandbox level, or ``None`` to inherit :data:`DEFAULT_SANDBOX`."""
    if value is None:
        return None
    level = str(value).strip().lower().replace(" ", "")
    if not level:
        return None
    level = _SANDBOX_ALIASES.get(level, level)
    if level not in VALID_SANDBOXES:
        raise ValueError(
            f"sandbox must be one of {', '.join(VALID_SANDBOXES)} (got {value!r})"
        )
    return level


def resolve_sandbox(value: Optional[str]) -> str:
    """The level a card actually runs at. NULL is workspace-scoped, never full."""
    return normalize_sandbox(value) or DEFAULT_SANDBOX


def known_executor_names() -> list[str]:
    """Every accepted ``--executor`` value, including the ``hermes`` default."""
    return [EXECUTOR_HERMES, *sorted(_REGISTRY)]


# --- the contract ---------------------------------------------------------

@dataclass(frozen=True)
class ExecutorRequest:
    """Everything an adapter needs to build one non-interactive invocation."""

    task_id: str
    prompt: str
    cwd: str
    sandbox: str
    model: Optional[str] = None
    timeout_seconds: Optional[int] = None


@dataclass(frozen=True)
class ExecutorSpec:
    """One coding harness behind the common interface.

    ``sandbox_map`` holds the native flags per level; a level absent from the
    map is *not supported* by that harness and raises rather than downgrading.
    """

    name: str
    display_name: str
    command: str
    description: str
    install_url: str
    sandbox_map: dict[str, list[str]]
    #: argv between the command and the sandbox flags (e.g. ``["exec"]``).
    subcommand: list[str] = field(default_factory=list)
    #: how the prompt reaches the harness: "arg" (trailing positional) or
    #: "flag" (attached to :attr:`prompt_flag` as ``-p=<prompt>``).
    prompt_channel: str = "arg"
    #: flag the prompt attaches to when ``prompt_channel == "flag"``. Required
    #: for Go-``flag``-style CLIs, whose ``-p`` consumes the NEXT argv entry:
    #: ``agy -p --sandbox …`` silently takes ``--sandbox`` as the prompt and
    #: drops the real one. ``-p=<prompt>`` is unambiguous regardless of order.
    prompt_flag: Optional[str] = None
    #: extra argv appended after the sandbox flags.
    extra_args: list[str] = field(default_factory=list)
    #: flag pair used only when the card carries an explicit model override.
    model_flag: Optional[str] = None
    #: builds the per-run timeout flag, when the harness has one.
    timeout_args: Optional[Callable[[int], list[str]]] = None
    #: parses the harness's stdout into (final_text, structured_or_None).
    result_parser: Optional[Callable[[str], tuple[str, Optional[dict]]]] = None
    #: reads the harness's own structured payload and returns an error string
    #: when the harness reported failure IN BAND. A zero exit code is not proof
    #: of success: Claude Code emits ``is_error: true`` and agy a non-SUCCESS
    #: ``status`` inside an otherwise well-formed envelope, and a harness that
    #: ever pairs that with rc 0 would otherwise complete the card with its own
    #: error message as the deliverable.
    error_predicate: Optional[Callable[[dict], Optional[str]]] = None
    #: env pairs the harness needs (e.g. disabling its own auto-update).
    env: dict[str, str] = field(default_factory=dict)

    def sandbox_args(self, sandbox: str) -> list[str]:
        """Native flags for *sandbox*, or :class:`UnsupportedSandboxError`."""
        try:
            return list(self.sandbox_map[sandbox])
        except KeyError:
            supported = ", ".join(sorted(self.sandbox_map)) or "(none)"
            raise UnsupportedSandboxError(
                f"{self.display_name} cannot enforce sandbox {sandbox!r}; "
                f"it supports: {supported}. Refusing to run write-capable for a "
                f"card that asked for a stricter level."
            ) from None

    def available(self) -> tuple[bool, str]:
        """``(found, detail)`` — is the harness executable on PATH?

        Presence is NOT authentication: ``claude`` can be installed and still
        fail its OAuth refresh. Adapters report presence; the run reports auth.
        """
        path = shutil.which(self.command)
        if not path:
            return False, f"{self.command!r} not on PATH (install: {self.install_url})"
        return True, path

    def build_argv(self, request: ExecutorRequest) -> list[str]:
        """Full argv for one non-interactive run of this harness.

        The prompt goes LAST (or attached to its flag) so no policy flag can
        ever be consumed as the prompt — the failure mode that silently ran a
        card with ``--sandbox`` as its instructions.
        """
        argv = [self.command, *self.subcommand]
        argv.extend(self.sandbox_args(request.sandbox))
        argv.extend(self.extra_args)
        if request.model and self.model_flag:
            argv.extend([self.model_flag, request.model])
        if request.timeout_seconds and self.timeout_args:
            argv.extend(self.timeout_args(int(request.timeout_seconds)))
        if self.prompt_channel == "flag" and self.prompt_flag:
            argv.append(f"{self.prompt_flag}={request.prompt}")
        else:
            argv.append(request.prompt)
        return argv

    def parse_result(self, stdout: str) -> tuple[str, Optional[dict]]:
        """Final assistant text (+ any structured payload) from *stdout*."""
        if self.result_parser is None:
            return stdout.strip(), None
        try:
            return self.result_parser(stdout)
        except Exception:
            # A parser failure must never lose the harness's work: fall back
            # to raw stdout rather than reporting an empty result.
            return stdout.strip(), None

    def reported_error(self, structured: Optional[dict]) -> Optional[str]:
        """The harness's own in-band failure, if it declared one."""
        if not structured or self.error_predicate is None:
            return None
        try:
            return self.error_predicate(structured)
        except Exception:
            return None


# --- result parsers -------------------------------------------------------

def _parse_agy_json(stdout: str) -> tuple[str, Optional[dict]]:
    """agy ``--output-format json``: one object with ``status``/``response``."""
    payload = json.loads(_last_json_object(stdout))
    text = str(payload.get("response") or "").strip()
    if payload.get("status") and str(payload["status"]).upper() != "SUCCESS":
        text = f"[status={payload['status']}] {text}".strip()
    return text, payload


def _parse_claude_json(stdout: str) -> tuple[str, Optional[dict]]:
    """claude ``-p --output-format json``: a result envelope with ``result``."""
    payload = json.loads(_last_json_object(stdout))
    text = str(payload.get("result") or payload.get("response") or "").strip()
    if payload.get("is_error"):
        text = f"[is_error=true] {text}".strip()
    return text, payload


def _agy_reported_error(payload: dict) -> Optional[str]:
    """agy declares failure via ``status`` != SUCCESS inside a valid envelope."""
    status = str(payload.get("status") or "").upper()
    if status and status != "SUCCESS":
        return f"agy reported status={status}"
    return None


def _claude_reported_error(payload: dict) -> Optional[str]:
    """Claude Code declares failure via ``is_error`` inside a valid envelope.

    Observed live 2026-09-10: an expired OAuth session returns a well-formed
    result envelope with ``is_error: true`` and the auth message in ``result``.
    Without this predicate a harness build that paired that with rc 0 would
    complete the card with "Failed to authenticate" as its deliverable.
    """
    if payload.get("is_error"):
        detail = str(payload.get("result") or payload.get("error") or "").strip()
        return f"claude-code reported is_error: {detail[:300]}" if detail else "claude-code reported is_error"
    if str(payload.get("subtype") or "").lower() in {"error_max_turns", "error_during_execution"}:
        return f"claude-code reported subtype={payload['subtype']}"
    return None


def _last_json_object(stdout: str) -> str:
    """The last top-level ``{...}`` block in *stdout*.

    Harnesses print progress before the envelope; taking the last balanced
    object is what makes the parse robust to that preamble.
    """
    depth = 0
    start = -1
    best = ""
    in_string = False
    escape = False
    for index, char in enumerate(stdout):
        if in_string:
            if escape:
                escape = False
            elif char == "\\":
                escape = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == "{":
            if depth == 0:
                start = index
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0 and start >= 0:
                best = stdout[start:index + 1]
    if not best:
        raise ValueError("no JSON object in harness stdout")
    return best


# --- the catalog ----------------------------------------------------------

_CLAUDE_CODE = ExecutorSpec(
    name=EXECUTOR_CLAUDE_CODE,
    display_name="Claude Code",
    command="claude",
    description="Anthropic Claude Code CLI, print mode",
    install_url="https://docs.anthropic.com/en/docs/claude-code/overview",
    subcommand=["-p"],
    extra_args=["--output-format", "json"],
    model_flag="--model",
    result_parser=_parse_claude_json,
    error_predicate=_claude_reported_error,
    sandbox_map={
        # plan mode cannot edit or run mutating commands.
        SANDBOX_READ_ONLY: ["--permission-mode", "plan"],
        # acceptEdits auto-approves edits inside the cwd; tools stay gated.
        SANDBOX_WORKSPACE_WRITE: ["--permission-mode", "acceptEdits"],
        SANDBOX_DANGER_FULL_ACCESS: ["--dangerously-skip-permissions"],
    },
)

_CODEX = ExecutorSpec(
    name=EXECUTOR_CODEX,
    display_name="Codex",
    command="codex",
    description="OpenAI Codex CLI, exec (one-shot) mode",
    install_url="https://developers.openai.com/codex/cli/",
    subcommand=["exec"],
    model_flag="--model",
    sandbox_map={
        SANDBOX_READ_ONLY: ["--sandbox", "read-only"],
        SANDBOX_WORKSPACE_WRITE: ["--sandbox", "workspace-write"],
        SANDBOX_DANGER_FULL_ACCESS: ["--sandbox", "danger-full-access"],
    },
)

_OPENCODE = ExecutorSpec(
    name=EXECUTOR_OPENCODE,
    display_name="OpenCode",
    command="opencode",
    description="OpenCode CLI, run (one-shot) mode",
    install_url="https://opencode.ai/docs/cli",
    subcommand=["run"],
    model_flag="--model",
    sandbox_map={
        # `opencode run` has no permission/sandbox flag of its own: the only
        # containment is the process cwd. So workspace-write is the ONLY level
        # it may claim. read-only would be a lie and danger-full-access would
        # be an unearned escalation — both refuse (see UnsupportedSandboxError).
        SANDBOX_WORKSPACE_WRITE: [],
    },
)

_AGY = ExecutorSpec(
    name=EXECUTOR_AGY,
    display_name="Antigravity (agy)",
    command="agy",
    description="Antigravity CLI, print mode",
    install_url="https://antigravity.google/",
    # agy parses with Go's `flag` package: a bare `-p` swallows the NEXT argv
    # entry as its value, so `agy -p --sandbox …` runs with "--sandbox" as the
    # prompt and drops the real one (it exits 2 with exactly that complaint).
    # Attach the prompt to the flag instead — unambiguous at any position.
    prompt_channel="flag",
    prompt_flag="-p",
    extra_args=["--output-format", "json", "--disable-slash-commands"],
    model_flag="--model",
    timeout_args=lambda seconds: ["--print-timeout", f"{max(60, int(seconds))}s"],
    result_parser=_parse_agy_json,
    error_predicate=_agy_reported_error,
    sandbox_map={
        # `--sandbox` enables agy's terminal restrictions; `--mode plan` stops
        # it writing at all.
        SANDBOX_READ_ONLY: ["--sandbox", "--mode", "plan"],
        SANDBOX_WORKSPACE_WRITE: ["--sandbox", "--mode", "accept-edits"],
        SANDBOX_DANGER_FULL_ACCESS: ["--dangerously-skip-permissions"],
    },
)

_REGISTRY: dict[str, ExecutorSpec] = {
    spec.name: spec for spec in (_CLAUDE_CODE, _CODEX, _OPENCODE, _AGY)
}


def get_executor(name: str) -> ExecutorSpec:
    """Look up one harness by canonical name."""
    try:
        return _REGISTRY[name]
    except KeyError:
        raise UnknownExecutorError(
            f"unknown executor {name!r}; known: {', '.join(known_executor_names())}"
        ) from None


def catalog() -> list[ExecutorSpec]:
    """Every registered harness, in stable name order."""
    return [_REGISTRY[name] for name in sorted(_REGISTRY)]


# --- environment ----------------------------------------------------------

#: Board handles that must never reach the harness child. A nested ``hermes``
#: call inheriting these believes it is the worker for the card and can close
#: it (kanban-worker skill; t_93dbeef6).
STRIPPED_CHILD_ENV = (
    "HERMES_KANBAN_TASK", "HERMES_KANBAN_WORKSPACE", "HERMES_KANBAN_DB",
    "HERMES_KANBAN_BOARD", "HERMES_KANBAN_BRANCH", "HERMES_KANBAN_RUN_ID",
    "HERMES_KANBAN_CLAIM_LOCK", "HERMES_KANBAN_WORKSPACES_ROOT",
    "HERMES_KANBAN_GOAL_MODE", "HERMES_KANBAN_GOAL_MAX_TURNS",
    "HERMES_DELEGATED_CHILD_CONTEXT", "HERMES_SUBAGENT_ID",
)


def harness_env(spec: ExecutorSpec, base: Optional[dict] = None) -> dict:
    """Environment for the harness child: board handles stripped, HOME real.

    Lane profiles rebind ``$HOME`` to ``~/.hermes/profiles/<lane>/home`` for
    the whole worker session, which hides the harness's own credential store
    (``~/.claude``, ``~/.antigravity``, ...) and makes every run fail auth.
    ``HERMES_REAL_HOME`` (or the invoking user's passwd entry) is restored.
    """
    env = dict(os.environ if base is None else base)
    for key in STRIPPED_CHILD_ENV:
        env.pop(key, None)
    env.update(spec.env)
    real_home = _real_home()
    if real_home:
        env["HOME"] = real_home
    return env


def _real_home() -> Optional[str]:
    """The invoking user's actual home, not a profile-scoped rebinding."""
    explicit = os.environ.get("HERMES_REAL_HOME")
    if explicit and os.path.isdir(explicit):
        return explicit
    home = os.environ.get("HOME")
    if home and os.sep + ".hermes" + os.sep not in home + os.sep:
        return home
    try:
        import pwd

        return pwd.getpwuid(os.getuid()).pw_dir
    except Exception:
        return home


def describe(spec: ExecutorSpec) -> dict[str, Any]:
    """Catalog row for ``hermes kanban executors`` / diagnostics."""
    found, detail = spec.available()
    return {
        "name": spec.name,
        "display_name": spec.display_name,
        "command": spec.command,
        "description": spec.description,
        "available": found,
        "detail": detail,
        "sandboxes": sorted(spec.sandbox_map),
        "default_sandbox": DEFAULT_SANDBOX,
        "install_url": spec.install_url,
    }
