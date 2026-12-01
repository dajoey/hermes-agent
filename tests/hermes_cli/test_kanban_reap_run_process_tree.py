"""Invariant: a reaped or reclaimed run leaves no process behind, and no replacement run
starts beside one that survived.

A board run is two processes: the dispatcher's spawned submitter (``task_runs.worker_pid``)
and the owner-side interpreter that executes the turn (the run's ``worker_bound`` event),
which is the gateway's child in its own session, not the submitter's. Its only tie to the
run was ``_watch_submitter``, which re-read ``task_runs.worker_pid`` each second and exited
only on a recorded pid that is dead; the reaper kills the submitter and clears that column in
the same call, so the watcher read NULL and kept the interpreter running, while the same tick
claimed a replacement run (card t_8020f87f, runs 7927/7929).
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd

REPO = Path(__file__).resolve().parents[2]


@pytest.fixture
def conn(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    db_path = kb.kanban_db_path(board="default")
    kb._INITIALIZED_PATHS.discard(str(db_path.resolve()))
    kb.init_db()
    with kbc.connect() as c:
        yield c


def _sleeper(**kw):
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"],
                            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, **kw)
    return proc


def _bound_interpreter_tree():
    """A stand-in for the owner's managed worker: a session leader with a child in its group."""
    code = ("import subprocess, sys, time\n"
            "c = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'])\n"
            "print(c.pid, flush=True)\n"
            "time.sleep(120)\n")
    leader = subprocess.Popen([sys.executable, "-c", code], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                              stderr=subprocess.DEVNULL, start_new_session=True, text=True)
    child = int(leader.stdout.readline())
    return leader, child


def _gone(pid, timeout=10.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if not kb._pid_alive(pid):
            return True
        time.sleep(0.1)
    return False


def _claimed_run(conn, submitter):
    tid = kb.create_task(conn, title="phone card", assignee="coder")
    kb.claim_task(conn, tid, claimer=kb._claimer_id())
    run_id = kb._current_run_id(conn, tid)
    kbd._set_worker_pid(conn, tid, submitter.pid)
    return tid, run_id


def _bind(conn, tid, run_id, pid):
    lock = conn.execute("SELECT claim_lock FROM tasks WHERE id=?", (tid,)).fetchone()["claim_lock"]
    with kb.write_txn(conn):
        kb._append_event(conn, tid, "worker_bound", {"pid": pid, "claim_lock": lock,
                         "started_at": kbd._process_fingerprint(pid)}, run_id=run_id)


def _blocked_card(conn, submitter, bound_pid, *, ended_ago):
    tid, run_id = _claimed_run(conn, submitter)
    _bind(conn, tid, run_id, bound_pid)
    assert kb.block_task(conn, tid, reason="needs Joey", expected_run_id=run_id) is True
    conn.execute("UPDATE task_runs SET ended_at = ended_at - ? WHERE id=?", (ended_ago, run_id))
    return tid, run_id


def _cleanup(*procs, groups=()):
    """Group leaders first, while their group is still this test's subtree (an orphaned
    group member is outside it, and the live-system guard refuses to signal it)."""
    for leader in groups:
        if leader.poll() is None:
            os.killpg(leader.pid, 9)
    for p in (*groups, *procs):
        if p.poll() is None:
            p.kill()
        p.wait()


def test_reaping_a_run_leaves_no_process_for_it(conn):
    """The reaper ends the submitter AND the run's bound interpreter with its process group."""
    submitter = _sleeper()
    leader, child = _bound_interpreter_tree()
    try:
        tid, run_id = _blocked_card(conn, submitter, leader.pid, ended_ago=600)

        assert kbd.reap_terminal_workers(conn) == [tid]

        assert submitter.wait(timeout=10) is not None
        assert _gone(leader.pid), "the run's bound interpreter survived the reap"
        assert _gone(child), "a process in the bound interpreter's group survived the reap"
        run = conn.execute("SELECT worker_pid FROM task_runs WHERE id=?", (run_id,)).fetchone()
        assert run["worker_pid"] is None
    finally:
        _cleanup(submitter, groups=(leader,))


def test_no_replacement_run_starts_beside_a_surviving_bound_interpreter(conn):
    """A card re-readied while its last run's interpreter still runs is held, not re-claimed."""
    submitter = _sleeper()
    leader, _child = _bound_interpreter_tree()
    try:
        tid, _run_id = _blocked_card(conn, submitter, leader.pid, ended_ago=0)
        submitter.kill()
        submitter.wait()  # the submitter is gone; only the interpreter still acts for the run
        assert kb.unblock_task(conn, tid) is True

        # The gate the dispatcher's spawn path asks before every claim of a ready/review card.
        assert kbd.check_respawn_guard(conn, tid) == "previous_worker_alive"
        leader.kill()
        leader.wait()
        assert _gone(leader.pid)
        assert kbd.check_respawn_guard(conn, tid) is None
    finally:
        _cleanup(submitter, groups=(leader,))


def test_bound_interpreter_exits_when_its_submitter_dies_and_the_row_is_cleared(conn, tmp_path):
    """The watcher keeps the submitter it saw: a reaper that kills it and clears the column before
    the next tick must still take the interpreter down."""
    submitter = _sleeper()
    _tid, run_id = _claimed_run(conn, submitter)
    db = kb.kanban_db_path(board="default")
    code = ("import sys, time\nfrom pathlib import Path\n"
            "from gateway.session_kanban import _watch_submitter\n"
            "_watch_submitter(Path(sys.argv[1]), int(sys.argv[2]))\n"
            "print('armed', flush=True)\ntime.sleep(60)\n")
    watcher = subprocess.Popen([sys.executable, "-c", code, str(db), str(run_id)], cwd=str(REPO),
                               env=dict(os.environ), stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    try:
        assert watcher.stdout.readline().strip() == "armed"
        # health: allow HX013 -- the watcher polls once a second; it must have read the live submitter first
        time.sleep(2.5)
        assert watcher.poll() is None
        submitter.kill()
        submitter.wait()
        with kb.write_txn(conn):  # what _reap_terminal_worker_row does right after the kill
            conn.execute("UPDATE task_runs SET worker_pid = NULL, worker_started_at = NULL WHERE id=?", (run_id,))

        assert watcher.wait(timeout=10) == 1
    finally:
        _cleanup(submitter, watcher)
