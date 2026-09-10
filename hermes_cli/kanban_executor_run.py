"""``hermes kanban run-executor <id>`` — run one card through a coding harness.

This is the process the dispatcher spawns in place of a Hermes worker when a
card carries ``tasks.executor``. It is deliberately dumb and deterministic:
render prompt -> run one non-interactive harness invocation -> write the
result back onto the card. It holds no model of its own and makes no
judgement about the work; the harness is the only thing that reasons.

Result contract (what lands on the card)
----------------------------------------
* ``executor_started`` event — harness, sandbox, argv, cwd. Evidence that the
  card ran under the policy it declared, recorded BEFORE the run so a crash
  still leaves the argv on the board.
* ``executor_finished`` event — exit code, duration, stdout/stderr byte counts,
  log path, and the harness's own structured payload (turns, tokens, session).
* exit 0 with output -> :func:`complete_task` with the harness's final text as
  ``result`` and the same facts as run ``metadata``.
* anything else -> :func:`block_task` with a typed ``kind`` so the board routes
  it correctly (``capability`` for a missing/unauthenticated harness,
  ``transient`` for a timeout, ``needs_input`` for a refused policy).
"""

from __future__ import annotations

import contextlib
import json
import os
import subprocess
import time
from pathlib import Path
from typing import Optional

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_executors as kx

#: Hard ceiling when a card sets no ``max_runtime_seconds``.
DEFAULT_TIMEOUT_SECONDS = 3600

#: Result text longer than this is truncated on the card (the full transcript
#: stays in the executor log, whose path is on the finished event).
MAX_RESULT_CHARS = 60_000


def build_prompt(task: kb.Task, worker_context: str) -> str:
    """Render a card into a single self-contained prompt for a harness.

    The harness has no board tools, so everything it needs — the objective,
    prior attempts, parent handoffs, comments — has to be in the text. The
    closing contract tells it to end with its deliverable, because the last
    message is the only thing that reaches the card.
    """
    parts = [
        "You are executing one task from a shared engineering task board.",
        "You are running non-interactively: nobody will answer a question, and "
        "this is your only turn. Do the work, then report.",
        "",
        f"TASK ID: {task.id}",
        f"TITLE: {task.title}",
        "",
        "--- TASK CONTEXT (board record) ---",
        worker_context.rstrip(),
        "--- END TASK CONTEXT ---",
        "",
        "RULES",
        "1. Work inside the current directory. It is this task's workspace.",
        "2. Verify your own work before reporting it — run the tests/commands "
        "you would want a reviewer to run, and quote their real output.",
        "3. Never invent a result you did not actually produce. If something "
        "blocked you, say so plainly and say exactly what you need.",
        "",
        "FINAL MESSAGE CONTRACT",
        "Your final message is written verbatim onto the task card and is the "
        "only thing anyone downstream will read. It must state: what you did, "
        "the files you changed (absolute paths), the commands you ran and what "
        "they returned, and anything you could NOT finish. If you were blocked, "
        "begin the final message with the single word BLOCKED followed by the "
        "reason.",
    ]
    return "\n".join(parts)


def _log_path(task_id: str, board: Optional[str]) -> Path:
    log_dir = kb.worker_logs_dir(board=board)
    log_dir.mkdir(parents=True, exist_ok=True)
    return log_dir / f"{task_id}.executor.log"


def _timeout_for(task: kb.Task) -> int:
    if task.max_runtime_seconds and int(task.max_runtime_seconds) > 0:
        return int(task.max_runtime_seconds)
    return DEFAULT_TIMEOUT_SECONDS


def _truncate(text: str) -> str:
    if len(text) <= MAX_RESULT_CHARS:
        return text
    head = text[: MAX_RESULT_CHARS - 2000]
    tail = text[-1500:]
    return (
        f"{head}\n\n[... {len(text) - MAX_RESULT_CHARS + 3500} chars truncated; "
        f"full transcript in the executor log ...]\n\n{tail}"
    )


def run_task_executor(
    task_id: str,
    *,
    board: Optional[str] = None,
    dry_run: bool = False,
    conn=None,
) -> int:
    """Execute one card through its declared harness. Returns a process rc.

    ``dry_run`` resolves and prints the plan (harness, sandbox, argv, prompt
    size) without launching anything — the cheap way to check a card's policy
    before it burns a real run.
    """
    owns_conn = conn is None
    if owns_conn:
        conn = kbc.connect(board=board)
    try:
        task = kb.get_task(conn, task_id)
        if task is None:
            print(f"unknown task {task_id}")
            return 2
        executor_name = kx.normalize_executor(getattr(task, "executor", None))
        if executor_name is None:
            print(f"task {task_id} has no executor set (executor=hermes); nothing to run")
            return 2

        spec = kx.get_executor(executor_name)
        sandbox = kx.resolve_sandbox(getattr(task, "executor_sandbox", None))
        cwd = task.workspace_path or os.getcwd()
        timeout_seconds = _timeout_for(task)

        # Check the POLICY before doing any work: an unsupported sandbox or a
        # missing harness is a configuration fault, not a failed attempt, and
        # must not consume a run.
        try:
            spec.sandbox_args(sandbox)
        except kx.UnsupportedSandboxError as exc:
            return _fail(conn, task, "needs_input", str(exc), dry_run=dry_run)

        available, detail = spec.available()
        if not available:
            return _fail(
                conn, task, "capability",
                f"executor {spec.name!r} unavailable: {detail}",
                dry_run=dry_run,
            )

        prompt = build_prompt(task, kb.build_worker_context(conn, task.id))
        argv = spec.build_argv(kx.ExecutorRequest(
            task_id=task.id,
            prompt=prompt,
            cwd=cwd,
            sandbox=sandbox,
            model=task.model_override,
            timeout_seconds=timeout_seconds,
        ))
        env = kx.harness_env(spec)
        log_file = _log_path(task.id, board)

        # argv with the prompt elided: the prompt can be tens of KB and is
        # already on the card. What matters as evidence is the POLICY flags.
        argv_for_event = [a for a in argv if a is not prompt]
        plan = {
            "executor": spec.name,
            "harness": detail,
            "sandbox": sandbox,
            "sandbox_default": sandbox == kx.DEFAULT_SANDBOX,
            "argv": argv_for_event,
            "cwd": cwd,
            "model_override": task.model_override,
            "timeout_seconds": timeout_seconds,
            "prompt_chars": len(prompt),
            "log": str(log_file),
        }

        if dry_run:
            print(json.dumps(plan, indent=2))
            return 0

        with kb.write_txn(conn):
            kb._append_event(conn, task.id, "executor_started", plan)

        started = time.time()
        try:
            proc = subprocess.run(  # noqa: S603 -- argv is a fixed list built above
                argv,
                cwd=cwd if os.path.isdir(cwd) else None,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=timeout_seconds,
                text=True,
                errors="replace",
            )
            stdout, stderr, rc, timed_out = proc.stdout, proc.stderr, proc.returncode, False
        except subprocess.TimeoutExpired as exc:
            stdout = exc.stdout if isinstance(exc.stdout, str) else ""
            stderr = exc.stderr if isinstance(exc.stderr, str) else ""
            rc, timed_out = -1, True
        except FileNotFoundError:
            return _fail(
                conn, task, "capability",
                f"executor {spec.name!r}: {spec.command!r} vanished from PATH between "
                f"the availability check and the run",
            )
        duration = round(time.time() - started, 2)

        with contextlib.suppress(OSError):
            log_file.write_text(
                f"$ {' '.join(argv_for_event)}\n[prompt: {len(prompt)} chars]\n"
                f"--- STDOUT ---\n{stdout}\n--- STDERR ---\n{stderr}\n"
                f"--- rc={rc} timed_out={timed_out} duration={duration}s ---\n",
                errors="replace",
            )

        text, structured = spec.parse_result(stdout)
        reported_error = spec.reported_error(structured)
        facts = {
            **plan,
            "exit_code": rc,
            "timed_out": timed_out,
            "duration_seconds": duration,
            "stdout_bytes": len(stdout),
            "stderr_bytes": len(stderr),
            "harness_payload": structured,
            "harness_reported_error": reported_error,
        }
        with kb.write_txn(conn):
            kb._append_event(conn, task.id, "executor_finished", facts)

        if timed_out:
            return _fail(
                conn, task, "transient",
                f"executor {spec.name!r} exceeded its {timeout_seconds}s budget "
                f"(log: {log_file})",
                facts=facts,
            )
        if rc != 0:
            tail = (stderr or stdout or "").strip()[-800:]
            return _fail(
                conn, task, "capability",
                f"executor {spec.name!r} exited {rc}: {tail or 'no output'} (log: {log_file})",
                facts=facts,
            )
        if reported_error:
            # rc 0 is NOT proof of success — the harness said so itself in its
            # own envelope. Completing here would put the harness's error text
            # on the card as the deliverable.
            return _fail(
                conn, task, "capability",
                f"executor {spec.name!r} exited 0 but {reported_error} (log: {log_file})",
                facts=facts,
            )
        if not text.strip():
            return _fail(
                conn, task, "transient",
                f"executor {spec.name!r} exited 0 but produced no final message "
                f"(log: {log_file})",
                facts=facts,
            )
        if text.lstrip().upper().startswith("BLOCKED"):
            return _fail(conn, task, "needs_input", _truncate(text), facts=facts)

        summary = text.strip().splitlines()[0][:400] if text.strip() else ""
        ok = kb.complete_task(
            conn, task.id,
            result=_truncate(text),
            summary=f"[{spec.name}] {summary}",
            metadata=facts,
            expected_run_id=task.current_run_id,
        )
        if not ok:
            # The card moved under us (reclaimed, archived, completed twice).
            # The work is not lost: it is on the executor_finished event and
            # in the log. Say so rather than reporting a silent success.
            print(f"executor finished but the card would not accept a completion: {task_id}")
            return 1
        print(f"{task_id}: completed via {spec.name} in {duration}s")
        return 0
    finally:
        if owns_conn:
            with contextlib.suppress(Exception):
                conn.close()


def _fail(
    conn, task: kb.Task, kind: str, reason: str, *,
    facts: Optional[dict] = None, dry_run: bool = False,
) -> int:
    """Park the card with a typed block kind and print the reason."""
    if dry_run:
        print(f"WOULD BLOCK ({kind}): {reason}")
        return 1
    if facts:
        with contextlib.suppress(Exception), kb.write_txn(conn):
            kb._append_event(conn, task.id, "executor_failed", {**facts, "kind": kind})
    with contextlib.suppress(Exception):
        kb.block_task(
            conn, task.id, reason=reason[:2000], kind=kind,
            expected_run_id=task.current_run_id,
        )
    print(f"{task.id}: blocked ({kind}) — {reason[:500]}")
    return 1
