"""While `hermes update` holds the install the dispatcher claims nothing.

Every owner a claim would go to answers ``update_paused`` until the update releases the install
(``gateway_runtime._fenced_verdict``), so a claim made then can only wait or fail in its worker: one
update window claimed eight runs that gave up and spent their cards' failure budgets. The fence is
the judgement ensure makes (``gateway_runtime._update_fenced``); reclaim and promotion still run.
"""
from __future__ import annotations

import os
from pathlib import Path
import time

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd
from hermes_cli import update_lock


@pytest.fixture
def board(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    with kbc.connect() as conn:
        yield conn


def _status(conn, tid):
    return conn.execute("SELECT status FROM tasks WHERE id=?", (tid,)).fetchone()[0]


def _live_update_marker():
    """The marker a running `hermes update` publishes at the install root (this process is its pid)."""
    from hermes_constants import get_default_hermes_root
    from hermes_cli.update_lock import process_create_time
    marker = get_default_hermes_root() / update_lock.MARKER_NAME
    marker.write_text(f"{os.getpid()}\n{int(time.time())}\nct:{process_create_time():.3f}\n", encoding="utf-8")
    return marker


def test_a_dispatch_pass_claims_nothing_while_an_update_holds_the_install(board, all_assignees_spawnable):
    """Fails before the fix: the ready card is claimed and spawned into the update window."""
    tid = kb.create_task(board, title="waits for the update", assignee="fan")
    spawned: list[str] = []

    def spawn(task, workspace, board=None):
        spawned.append(task.id)

    marker = _live_update_marker()
    res = kbd.dispatch_once(board, spawn_fn=spawn)
    assert spawned == [] and res.spawned == []
    assert _status(board, tid) == "ready"
    assert board.execute("SELECT COUNT(*) FROM task_runs WHERE task_id=?", (tid,)).fetchone()[0] == 0

    marker.unlink()  # the update released the install
    kbd.dispatch_once(board, spawn_fn=spawn)
    assert spawned == [tid] and _status(board, tid) == "running"


def test_a_long_update_hold_is_logged_as_a_warning(board, all_assignees_spawnable, monkeypatch, caplog):
    """A hung update (or an unreadable marker) would hold claims with only an info line; past
    UPDATE_HOLD_WARN_SECONDS each held tick warns, naming how long, so the log and board watch see it."""
    import logging
    kb.create_task(board, title="waits for the update", assignee="fan")
    marker = _live_update_marker()
    clock = [1_000_000.0]
    monkeypatch.setattr(kbd, "_update_hold_clock", lambda: clock[0])
    monkeypatch.setattr(kbd, "_UPDATE_HOLD_SINCE", None, raising=False)
    with caplog.at_level(logging.INFO):
        kbd.dispatch_once(board, spawn_fn=lambda *a, **k: None)
        assert not [r for r in caplog.records if r.levelno >= logging.WARNING and "update" in r.getMessage()]
        clock[0] += kbd.UPDATE_HOLD_WARN_SECONDS + 60
        kbd.dispatch_once(board, spawn_fn=lambda *a, **k: None)
    warned = [r for r in caplog.records if r.levelno >= logging.WARNING and "hermes update" in r.getMessage()]
    assert warned and "min" in warned[-1].getMessage()
    marker.unlink()
    kbd.dispatch_once(board, spawn_fn=lambda *a, **k: None)
    assert kbd._UPDATE_HOLD_SINCE is None   # the hold clock resets once the update releases the install
