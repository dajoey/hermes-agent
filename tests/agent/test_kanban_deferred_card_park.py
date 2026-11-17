"""A deferred kanban run hands its OWN card a ``not_before`` (card t_38203117).

The gated-rung park (``agent/turn_recovery.gated_exhaustion_deferred_result``) and the
defer-on-429 walk refusal both end a run as a deferred, retryable non-completion. The card
that run owns must be parked with the window the deferral named, or the dispatcher re-offers
it on the next tick: measured live 2026-11-16, card ``t_e12d8f6d`` took four ``rate_limited``
runs at a 300 s cooldown, one per dispatch window, with ``not_before`` NULL every time.

The recording is asserted where the deferral is CREATED, because that is the only place the
live path reaches: a deferred result leaves the turn through ``_run_api_retry_loop``'s
``return _ae.result``, which skips ``finalize_turn`` entirely (probed live on the harness's
managed worker: no ``finalize_turn`` entry, ``deferred_until`` set on the result).

Every test here runs IN PROCESS against a scratch board; the end-to-end shape (a real
dispatcher, a real worker subprocess, a real stub endpoint) lives in
``tests/agent/test_zai_gated_exhaustion_live.py``.
"""

from __future__ import annotations

import sqlite3
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from agent.error_classifier import FailoverReason


class _TurnAgent:
    """The attributes ``_unattended_deferred_result`` reads off a live agent."""

    def __init__(self, *, gated=True):
        self.provider, self.model = "zai", "glm-5.3"
        self.log_prefix = ""
        self._gated_rung_skipped = gated
        self._status = []

    def _flush_status_buffer(self):
        pass

    def _emit_status(self, message):
        self._status.append(message)


@pytest.fixture(autouse=True)
def _clean_kanban_env(monkeypatch):
    """No ambient worker identity: each test declares exactly the one it means to test."""
    for var in ("HERMES_KANBAN_TASK", "HERMES_KANBAN_RUN_ID", "HERMES_KANBAN_DB",
                "HERMES_DELEGATED_CHILD_CONTEXT"):
        monkeypatch.delenv(var, raising=False)
    yield


@pytest.fixture()
def card(tmp_path, monkeypatch):
    """A scratch board holding one CLAIMED card, wired the way the dispatcher wires a worker."""
    home = tmp_path / "hermes-home"
    (home / "profiles" / "zaitest").mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_KANBAN_DB", str(home / "kanban.db"))
    monkeypatch.setenv("HERMES_KANBAN_BOARD", "default")

    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_connect as kbc
    kb.init_db()
    conn = kbc.connect()
    task_id = kb.create_task(conn, title="a card parked by its own deferral", assignee="zaitest",
                             workspace_kind="scratch")
    claimed = kb.claim_task(conn, task_id)
    assert claimed is not None and claimed.current_run_id
    monkeypatch.setenv("HERMES_KANBAN_TASK", task_id)
    monkeypatch.setenv("HERMES_KANBAN_RUN_ID", str(claimed.current_run_id))
    try:
        yield {"conn": conn, "task_id": task_id, "run_id": claimed.current_run_id}
    finally:
        conn.close()


def _row(conn, task_id):
    conn.row_factory = sqlite3.Row
    return conn.execute(
        "SELECT status, consecutive_failures, not_before, current_run_id FROM tasks WHERE id = ?",
        (task_id,)).fetchone()


def _events(conn, task_id):
    return [r[0] for r in conn.execute(
        "SELECT kind FROM task_events WHERE task_id = ? ORDER BY id", (task_id,))]


def test_the_gated_park_hands_the_owning_card_the_window(tmp_path, card):
    """The deferral's window lands on the card, as ``ready`` + ``not_before`` and a ``deferred`` event."""
    from agent import turn_recovery as tr
    from hermes_cli.config_defaults import GATED_DEFER_SECONDS

    agent = _TurnAgent()
    before = time.time()
    result = tr.gated_exhaustion_deferred_result(
        agent, messages=[], api_call_count=3, classified=SimpleNamespace(reason=FailoverReason.rate_limit))
    assert result["failure_reason"] == "gated_rung_plan_window_waiting"

    row = _row(card["conn"], card["task_id"])
    assert row["not_before"] is not None, (
        "the deferral never reached the card: the next dispatch tick would spawn it again")
    assert before + GATED_DEFER_SECONDS - 5 <= row["not_before"] <= time.time() + GATED_DEFER_SECONDS
    assert row["status"] == "ready", "a deferral is a wait, not a block and not a failure"
    assert row["consecutive_failures"] == 0, "a provider window the worker did not cause spends no budget"
    assert "deferred" in _events(card["conn"], card["task_id"])

    runs = card["conn"].execute(
        "SELECT outcome FROM task_runs WHERE task_id = ? ORDER BY id DESC LIMIT 1",
        (card["task_id"],)).fetchone()
    assert runs[0] == "deferred", "attempt history must show the park, not a crash"


def test_the_parked_card_is_not_offered_to_the_dispatcher(tmp_path, card):
    """``not_before`` is what the dispatcher's lane query reads: the card is invisible until the window."""
    from agent import turn_recovery as tr
    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_dispatch as kbd

    tr.gated_exhaustion_deferred_result(
        _TurnAgent(), messages=[], api_call_count=3,
        classified=SimpleNamespace(reason=FailoverReason.rate_limit))
    assert card["task_id"] not in [r["id"] for r in kbd._lane_rows(card["conn"], "ready")]

    kb.clear_task_deferral(card["conn"], card["task_id"])       # the window opened
    assert card["task_id"] in [r["id"] for r in kbd._lane_rows(card["conn"], "ready")]


def test_a_card_claimed_by_another_attempt_is_left_alone(tmp_path, card, monkeypatch):
    """The park names the exact attempt: a stale run id never re-queues a card that moved on."""
    from agent import turn_recovery as tr

    monkeypatch.setenv("HERMES_KANBAN_RUN_ID", str(int(card["run_id"]) + 1))
    tr.gated_exhaustion_deferred_result(
        _TurnAgent(), messages=[], api_call_count=3,
        classified=SimpleNamespace(reason=FailoverReason.rate_limit))

    row = _row(card["conn"], card["task_id"])
    assert row["not_before"] is None
    assert row["status"] == "running"
    assert "deferred" not in _events(card["conn"], card["task_id"])


def test_a_run_with_no_card_identity_is_not_a_worker(tmp_path, card, monkeypatch):
    """A cron fire or an interactive run records the deferral and touches no board."""
    from agent import turn_recovery as tr
    from agent.unattended_defer import get_deferral

    monkeypatch.delenv("HERMES_KANBAN_TASK", raising=False)
    agent = _TurnAgent()
    result = tr.gated_exhaustion_deferred_result(
        agent, messages=[], api_call_count=3, classified=SimpleNamespace(reason=FailoverReason.rate_limit))

    assert result["deferred_until"] == get_deferral(agent), "the result still carries the window"
    row = _row(card["conn"], card["task_id"])
    assert row["not_before"] is None and row["status"] == "running"
