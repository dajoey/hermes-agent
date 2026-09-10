"""Kanban t_d210a6ed (2026-09-10): 6 OOM kills in 48h reached ``gave_up`` with
zero comments and an empty result — nothing on the board said an OOM kill
(not a task fault) is what happened. ``detect_crashed_workers`` /
``_reclaim_dead_workers`` must post a diagnostic comment identifying an OOM
kill when the reaped worker died to SIGKILL and kernel log evidence names its
systemd scope.
"""

from __future__ import annotations

import signal
import subprocess
import time
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd


@pytest.fixture
def kanban_home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_KANBAN_HOME", str(home))
    monkeypatch.setenv("HERMES_KANBAN_CRASH_GRACE_SECONDS", "0")
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    db_path = kb.kanban_db_path(board="default")
    kb._INITIALIZED_PATHS.discard(str(db_path.resolve()))
    kb.init_db()
    return home


@pytest.fixture
def conn(kanban_home):
    with kbc.connect() as c:
        yield c


def _make_signaled_running_task(conn, monkeypatch, *, sig=signal.SIGKILL):
    """A ``running`` task whose worker pid is dead, reaped as ``signaled``."""
    host = kb._claimer_id().split(":", 1)[0]
    tid = kb.create_task(conn, title="oom-victim", assignee="linuxops")
    kb.claim_task(conn, tid, claimer=f"{host}:parent")
    dead = subprocess.Popen(["sleep", "30"])
    dead.send_signal(sig)
    dead.wait()
    kbd._set_worker_pid(conn, tid, dead.pid)
    conn.commit()
    # ``_classify_worker_exit`` reads the raw os.waitpid()-style status via
    # os.WIFSIGNALED/os.WTERMSIG; encode that directly rather than relying on
    # subprocess's already-decoded ``returncode`` sign convention.
    raw_status = sig  # low byte = terminating signal number, no core-dump bit
    kbd._recent_worker_exits[dead.pid] = (raw_status, time.time())
    return tid, dead.pid


def test_oom_signaled_worker_gets_diagnostic_comment(conn, monkeypatch):
    tid, pid = _make_signaled_running_task(conn, monkeypatch)

    fake_journal_output = (
        f"kernel: Memory cgroup out of memory: Killed process {pid} (hermes) "
        f"total-vm:4048236kB anon-rss:3170884kB\n"
        f"kernel: oom_memcg=/user.slice/.../hermes-worker-kanban-{tid}-run-1.scope\n"
    )

    def fake_run(cmd, **kwargs):
        assert cmd[0] == "journalctl"
        result = MagicMock()
        result.returncode = 0
        result.stdout = fake_journal_output
        return result

    monkeypatch.setattr(kbd.subprocess, "run", fake_run)
    monkeypatch.setattr(kbd.sys, "platform", "linux")

    sweep = kbd._reclaim_dead_workers(conn)
    conn.commit()

    assert tid in sweep.crashed
    comments = kb.list_comments(conn, tid)
    bodies = [c.body for c in comments]
    assert any("OOM kill, not a task fault" in b for b in bodies), bodies
    assert any("journalctl" in b or "Memory cgroup" in b for b in bodies), bodies


def test_non_oom_signal_gets_no_diagnostic_comment(conn, monkeypatch):
    """SIGTERM (e.g. enforce_max_runtime) must not trigger the OOM path."""
    tid, pid = _make_signaled_running_task(conn, monkeypatch, sig=signal.SIGTERM)

    called = []

    def fake_run(cmd, **kwargs):
        called.append(cmd)
        result = MagicMock()
        result.returncode = 0
        result.stdout = ""
        return result

    monkeypatch.setattr(kbd.subprocess, "run", fake_run)
    monkeypatch.setattr(kbd.sys, "platform", "linux")

    sweep = kbd._reclaim_dead_workers(conn)
    conn.commit()

    assert tid in sweep.crashed
    assert called == []  # never looked for OOM evidence on a non-SIGKILL death
    comments = kb.list_comments(conn, tid)
    assert comments == []


def test_sigkill_without_kernel_evidence_gets_no_comment(conn, monkeypatch):
    """A SIGKILL with no matching journalctl lines (e.g. `kill -9` by hand,
    or journald unavailable) must not fabricate an OOM diagnosis."""
    tid, pid = _make_signaled_running_task(conn, monkeypatch, sig=signal.SIGKILL)

    def fake_run(cmd, **kwargs):
        result = MagicMock()
        result.returncode = 0
        result.stdout = "unrelated kernel line\n"
        return result

    monkeypatch.setattr(kbd.subprocess, "run", fake_run)
    monkeypatch.setattr(kbd.sys, "platform", "linux")

    sweep = kbd._reclaim_dead_workers(conn)
    conn.commit()

    assert tid in sweep.crashed
    comments = kb.list_comments(conn, tid)
    assert comments == []


def test_find_oom_kill_evidence_journalctl_failure_returns_none(monkeypatch):
    """Any journalctl failure (missing binary, non-Linux, timeout, bad rc)
    must fail closed to None — a missing diagnostic must never raise."""
    monkeypatch.setattr(kbd.sys, "platform", "linux")

    def fake_run_nonzero(cmd, **kwargs):
        result = MagicMock()
        result.returncode = 1
        result.stdout = ""
        return result

    monkeypatch.setattr(kbd.subprocess, "run", fake_run_nonzero)
    assert kbd._find_oom_kill_evidence("hermes-worker-kanban-x-run-1", 0.0) is None

    def fake_run_raises(cmd, **kwargs):
        raise FileNotFoundError("journalctl missing")

    monkeypatch.setattr(kbd.subprocess, "run", fake_run_raises)
    assert kbd._find_oom_kill_evidence("hermes-worker-kanban-x-run-1", 0.0) is None

    monkeypatch.setattr(kbd.sys, "platform", "win32")
    assert kbd._find_oom_kill_evidence("hermes-worker-kanban-x-run-1", 0.0) is None
