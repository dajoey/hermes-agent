"""A run the PLATFORM lost never spends the card's worker retry budget.

Gateway drains and restarts, owner refusals, a worker whose stdin closed under it and a provider
rejecting a configuration the card never chose are booked on ``platform_faults`` (capped by
``kanban.platform_fault_limit``), not ``consecutive_failures``; a run whose own record says it
finished is settled from that record; and a restart pauses new claims while workers drain.

  (a) a pinned platform signature leaves ``consecutive_failures`` alone and counts a platform fault;
  (b) three such crashes with one fingerprint in one tick are not a systemic trip;
  (c) an unknown signature (a bare ``managed_worker_failed``) still spends the worker budget;
  (d) the platform cap blocks non-sticky and ``recompute_ready`` does not re-promote it;
  (e) a crashed run whose current-run events say ``completed``/``review_requested`` is settled;
  (f) a claim-pause marker stops new claims until it is removed;
  (g) the respawn guard spaces retries after a platform-fault crash.
"""
from __future__ import annotations

import json

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_dispatch as kbd
from tests.hermes_cli import test_kanban_managed_worker_loss as _loss
from tests.hermes_cli.test_kanban_managed_worker_loss import CLAIM_LAPSED, HOST, NOW, _absent_pid, _exit_with

board = _loss.board  # the same isolated board fixture the managed-worker-loss contract uses

OWNER_REFUSED = ("Session: local-abc Kanban owner refused: Kanban owner silent for 185s: "
                 "Gateway draining: not_ready")


def _worker_log(tid: str, text: str, code: int = 1) -> None:
    from hermes_cli.quiet_single_query import KANBAN_WORKER_EXIT_TRAILER
    log = kb.worker_log_path(tid)
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text(f"{text}\n{KANBAN_WORKER_EXIT_TRAILER}{code}\n", encoding="utf-8")


def _rerun(board, tid: str, *, worker_lost: str | None = None) -> int:
    """Put an existing card back to ``running`` under a fresh run whose worker is dead."""
    pid, lock = _absent_pid(), f"{HOST}:{_absent_pid(base=3_900_000)}"
    run_id = int(board.conn.execute(
        "INSERT INTO task_runs (task_id, profile, status, claim_lock, claim_expires, worker_pid, started_at) "
        "VALUES (?, 'fan', 'running', ?, ?, ?, ?)", (tid, lock, NOW + 900, pid, NOW - 120)).lastrowid)
    board.conn.execute(
        "UPDATE tasks SET status='running', claim_lock=?, claim_expires=?, worker_pid=?, "
        "worker_started_at=?, current_run_id=?, started_at=? WHERE id=?",
        (lock, NOW + 900, pid, "x|1", run_id, NOW - 120, tid))
    if worker_lost:
        board.event(tid, run_id, "worker_lost", {"reason": worker_lost, "claim_lock": lock, "run_id": run_id,
                                                 "pid": pid, "bound": False}, NOW - 90)
    board.conn.commit()
    return run_id


def _kinds(board, tid: str) -> list[str]:
    return [r[0] for r in board.conn.execute("SELECT kind FROM task_events WHERE task_id=? ORDER BY id", (tid,))]


def _gave_up(board, tid: str) -> list[dict]:
    return [json.loads(r[0]) for r in board.conn.execute(
        "SELECT payload FROM task_events WHERE task_id=? AND kind='gave_up' ORDER BY id", (tid,))]


# --- (a) ---------------------------------------------------------------------------------

@pytest.mark.parametrize("lost", ["runtime_draining", "runtime_retired", "EOFError"])
def test_a_platform_signature_counts_a_platform_fault_not_a_worker_failure(board, lost):
    """Fails before the fix: no classification exists, so the crash spends ``consecutive_failures``."""
    run_id = board.running("t_pf", claim_expires_in=900, heartbeat_age=30, worker_lost=lost)
    board.tick(failure_limit=2)
    row, run = board.state("t_pf"), board.run(run_id)
    assert run["outcome"] == "crashed"
    assert row["status"] == "ready"
    assert row["consecutive_failures"] == 0
    assert row["platform_faults"] == 1
    meta = json.loads(run["metadata"])
    assert meta["infrastructure"] is True and meta["platform_fault"] is True
    assert "gave_up" not in _kinds(board, "t_pf")


def test_three_platform_faults_keep_the_worker_budget_and_count_three(board):
    """C3: the counter rises by one per classified run; ``consecutive_failures`` never moves."""
    board.running("t_three", claim_expires_in=900, heartbeat_age=30, worker_lost="runtime_draining")
    board.conn.execute("UPDATE tasks SET consecutive_failures = 1 WHERE id = 't_three'")
    board.conn.commit()
    board.tick()
    for _ in range(2):
        _rerun(board, "t_three", worker_lost="runtime_draining")
        board.tick()
    row = board.state("t_three")
    assert (row["status"], row["consecutive_failures"], row["platform_faults"]) == ("ready", 1, 3)


def test_a_stale_claim_lost_to_a_drain_is_a_platform_fault(board):
    """D4: ``release_stale_claims`` classifies the reclaim error the owner's record names."""
    run_id = board.running("t_stale_pf", claim_expires_in=CLAIM_LAPSED, owner=True, worker_lost="runtime_draining")
    board.tick(failure_limit=2)
    row, run = board.state("t_stale_pf"), board.run(run_id)
    assert run["outcome"] == "reclaimed"
    assert (row["status"], row["consecutive_failures"], row["platform_faults"]) == ("ready", 0, 1)
    assert json.loads(run["metadata"])["platform_fault"] is True


# --- (b) ---------------------------------------------------------------------------------

def test_three_identical_owner_refusals_in_one_tick_are_not_systemic(board):
    """Fails before the fix: ``is_systemic`` counts the shared fingerprint and trips all three sticky."""
    tids = [f"t_ref{i}" for i in range(3)]
    for tid in tids:
        board.running(tid, claim_expires_in=900, heartbeat_age=30, owner=False)
        _worker_log(tid, OWNER_REFUSED)
    board.tick()
    for tid in tids:
        row = board.state(tid)
        assert row["status"] == "ready", tid
        assert (row["consecutive_failures"], row["platform_faults"]) == (0, 1)
        assert "gave_up" not in _kinds(board, tid)


# --- (c) A3 regression guard: passes before AND after ------------------------------------

def test_an_unknown_signature_still_spends_the_worker_budget_and_trips(board):
    board.running("t_unknown", claim_expires_in=900, heartbeat_age=30, worker_lost="managed_worker_failed")
    board.conn.execute("UPDATE tasks SET consecutive_failures = ? WHERE id = 't_unknown'",
                       (kbd.DEFAULT_FAILURE_LIMIT - 1,))
    board.conn.commit()
    board.tick()
    row = board.state("t_unknown")
    assert row["status"] == "blocked"
    assert row["consecutive_failures"] == kbd.DEFAULT_FAILURE_LIMIT
    assert row.get("platform_faults") in (None, 0)
    assert _gave_up(board, "t_unknown")[-1]["limit_source"] != "platform"


# --- (d) ---------------------------------------------------------------------------------

@pytest.mark.parametrize("limit", [None, 3], ids=["default-6", "configured-3"])
def test_the_platform_cap_blocks_non_sticky_and_stays_blocked(board, limit):
    """Fails before the fix: ``platform_faults`` does not exist."""
    cap = limit or 6
    board.running("t_cap", claim_expires_in=900, heartbeat_age=30, worker_lost="runtime_draining")
    board.conn.execute("UPDATE tasks SET platform_faults = ? WHERE id = 't_cap'", (cap - 1,))
    board.conn.commit()
    kwargs = {} if limit is None else {"platform_fault_limit": limit}
    kbd.dispatch_once(board.conn, max_spawn=0, stale_timeout_seconds=0, **kwargs)
    row = board.state("t_cap")
    assert (row["status"], row["platform_faults"], row["consecutive_failures"]) == ("blocked", cap, 0)
    trip = _gave_up(board, "t_cap")[-1]
    assert trip["limit_source"] == "platform" and trip["effective_limit"] == cap
    assert not trip.get("sticky")
    # D2: the worker counter is below its limit, yet the platform cap holds the block.
    kb.recompute_ready(board.conn)
    kbd.dispatch_once(board.conn, max_spawn=0, stale_timeout_seconds=0, **kwargs)
    assert board.state("t_cap")["status"] == "blocked"
    assert kb.unblock_task(board.conn, "t_cap")
    assert board.state("t_cap")["platform_faults"] == 0


# --- (e) ---------------------------------------------------------------------------------

@pytest.mark.parametrize("kind, settled", [("completed", "done"), ("review_requested", "review")])
def test_a_run_whose_record_says_it_finished_is_settled_not_crashed(board, kind, settled):
    """Fails before the fix: ``_reclaim_dead_workers`` books every dead worker ``crashed``."""
    run_id = board.running("t_done", claim_expires_in=900, heartbeat_age=30, worker_lost="managed_worker_failed")
    board.event("t_done", run_id, kind, {"summary": "shipped the fix; tests pass"}, NOW - 30)
    board.conn.commit()
    board.tick(failure_limit=2)
    row = board.state("t_done")
    assert row["status"] == settled
    assert row["consecutive_failures"] == 0
    kinds = _kinds(board, "t_done")
    assert "crashed" not in kinds and "gave_up" not in kinds
    payload = json.loads(board.conn.execute(
        "SELECT payload FROM task_events WHERE task_id='t_done' AND kind='settled_from_owner_record'"
    ).fetchone()[0])
    assert payload == {"from_run_id": run_id, "settled_state": settled, "evidence": kind}


# --- (f) ---------------------------------------------------------------------------------

def test_a_claim_pause_marker_stops_new_claims_until_removed(board, all_assignees_spawnable):
    """Fails before the fix: nothing reads the marker, so the ready card is claimed at once."""
    from hermes_cli import kanban_platform_faults as pf
    tid = kb.create_task(board.conn, title="waits for the restart", assignee="fan")
    spawned: list[str] = []

    def spawn(task, workspace, board=None):
        spawned.append(task.id)

    pf.write_claim_pause("restart", 900)
    res = kbd.dispatch_once(board.conn, spawn_fn=spawn)
    assert spawned == [] and board.state(tid)["status"] == "ready"
    assert res.spawned == []
    pf.remove_claim_pause()
    kbd.dispatch_once(board.conn, spawn_fn=spawn)
    assert spawned == [tid]


def test_an_interrupt_inside_the_restart_window_is_a_platform_fault(board):
    """Exit 130 alone is the card's failure (A2); inside a claim-pause window it is the restart's."""
    from hermes_cli import kanban_platform_faults as pf
    board.running("t_int", claim_expires_in=900, heartbeat_age=30)
    _exit_with(board, "t_int", 130)
    pf.write_claim_pause("restart", 900)
    pf.remove_claim_pause()  # the new gateway reclaims after the CLI lifted the pause
    board.tick()
    row = board.state("t_int")
    assert (row["status"], row["consecutive_failures"], row["platform_faults"]) == ("ready", 0, 1)


# --- (g) ---------------------------------------------------------------------------------

def test_a_platform_fault_crash_is_spaced_by_the_respawn_guard(board, monkeypatch):
    """Fails before the fix: the guard's infrastructure branch only reads ``spawn_failed`` runs."""
    monkeypatch.setenv("HERMES_KANBAN_RATE_LIMIT_COOLDOWN_SECONDS", "300")
    board.running("t_guard", claim_expires_in=900, heartbeat_age=30, worker_lost="runtime_draining")
    board.tick()
    assert kbd.check_respawn_guard(board.conn, "t_guard") == "infrastructure_cooldown"


# --- the pinned table ---------------------------------------------------------------------

def test_the_pinned_signatures():
    from hermes_cli.kanban_platform_faults import classify_platform_fault as classify
    provider_400 = ("Provider said: HTTP 400: This model always engages in thinking and cannot be "
                    "disabled; please use low, high, or max")
    assert classify(provider_400, {"terminal_provider": True}) == (True, "provider_config_400")
    assert classify("credential revoked", {"terminal_provider": True}) == (False, None)
    assert classify("pid 1 exited with code 1 [managed worker lost: managed_worker_failed]", {}) == (False, None)
    assert classify("x", {"worker_lost": {"reason": "EOFError"}}) == (True, "worker_eof")
    # A worker fault the dispatcher named outranks a platform string in the worker's own output.
    assert classify("worker exited cleanly — protocol violation. Worker's last output: 'Kanban owner refused'",
                    {}) == (False, None)


# --- restart: claim-pause wrapper and the drain bound ------------------------------------

def test_the_restart_wrapper_pauses_drains_and_always_lifts(board):
    """The CLI restart path: marker written before the restart, the drain waits on running
    workers, the marker is gone afterwards (even when the restart raises) and the window stays."""
    from hermes_cli import kanban_platform_faults as pf
    board.running("t_busy", claim_expires_in=900, heartbeat_age=30)
    lines: list[str] = []
    with pytest.raises(RuntimeError):
        with pf.restart_claim_pause({"restart_drain_seconds": 1}, drain=True, echo=lines.append):
            assert pf.claim_pause_active() is not None
            raise RuntimeError("systemctl failed")
    assert pf.claim_pause_active() is None
    assert pf.in_pause_window()
    assert any("still running: t_busy" in line for line in lines)


def test_running_kanban_workers_hold_a_restart_wait_only_inside_the_bound(board):
    from types import SimpleNamespace
    from gateway.restart_when_idle import kanban_units
    board.running("t_busy", claim_expires_in=900, heartbeat_age=30)
    runner = SimpleNamespace(_kanban_drain_deadline=NOW + 60)
    assert [u["id"] for u in kanban_units(runner, NOW)] == ["t_busy"]
    assert kanban_units(SimpleNamespace(_kanban_drain_deadline=NOW - 1), NOW) == []
    assert kanban_units(SimpleNamespace(), NOW) == []  # not in a restart wait


# --- the restarted gateway retires a marker its killed CLI left behind --------------------

def _write_pause_from_a_dying_cli():
    """The cgroup-internal restart (card t_a40a8dd7): the CLI writes the claim-pause marker,
    then systemd's stop kills its own cgroup tree before ``remove_claim_pause`` ever runs.
    Writes the marker from a real subprocess and lets it exit, so the recorded writer pid is
    provably gone. Returns the marker's payload."""
    import os
    import subprocess
    import sys
    from hermes_cli.kanban_db import kanban_home
    from hermes_cli.kanban_platform_faults import _PAUSE_FILE
    proc = subprocess.run(
        [sys.executable, "-c",
         "from hermes_cli.kanban_platform_faults import write_claim_pause; write_claim_pause('restart', 900)"],
        env={**os.environ},
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    return json.loads((kanban_home() / _PAUSE_FILE).read_text())


def test_an_orphaned_restart_marker_is_retired_by_the_restarted_gateway(board, all_assignees_spawnable, monkeypatch):
    """Fails before the fix: the CLI died mid-restart inside the gateway unit's cgroup, so the
    marker froze new claims until ``started_at + drain + PAUSE_MARKER_ORPHAN_SECONDS`` (~45 min).
    The restarted gateway (a process started after the marker) retires it on its first
    dispatcher tick instead, moving it to the last-pause record so the window stays classifiable."""
    from hermes_cli import kanban_platform_faults as pf
    from hermes_cli.kanban_db import kanban_home
    tid = kb.create_task(board.conn, title="frozen by the orphan", assignee="fan")
    spawned: list[str] = []

    def spawn(task, workspace, board=None):
        spawned.append(task.id)

    marker = _write_pause_from_a_dying_cli()
    started = int(marker["started_at"])
    assert pf.claim_pause_active() is not None  # the freeze the incident saw
    # The gateway that boots after the restart started AFTER the marker was written.
    monkeypatch.setattr(pf, "process_start_time", lambda pid=None: started + 5)
    kbd.dispatch_once(board.conn, spawn_fn=spawn)
    assert spawned == [tid] and board.state(tid)["status"] == "running"  # claims resume on the first tick
    assert not (kanban_home() / pf._PAUSE_FILE).exists()
    record = json.loads((kanban_home() / pf._LAST_PAUSE_FILE).read_text())
    assert record["reason"] == "restart" and record["ended_at"] >= started
    assert pf.in_pause_window(now=started + 10)  # the window survives for fault classification


def test_the_gateway_does_not_retire_a_pause_its_writer_still_holds(board):
    """A restart CLI outside the unit's cgroup survives the stop and lifts the pause itself."""
    from hermes_cli import kanban_platform_faults as pf
    marker = pf.write_claim_pause("restart", 900)
    assert pf.retire_orphaned_restart_pause(gateway_started_at=marker["started_at"] + 5) is None
    assert pf.claim_pause_active() is not None
    pf.remove_claim_pause()


def test_the_gateway_does_not_retire_a_pause_before_the_restart_completed(board):
    """While the drain runs the gateway process predates the marker: the CLI may still be
    mid-restart, and retiring then would unpause claims during the restart itself."""
    from hermes_cli import kanban_platform_faults as pf
    marker = _write_pause_from_a_dying_cli()
    assert pf.retire_orphaned_restart_pause(gateway_started_at=marker["started_at"] - 5) is None
    assert pf.claim_pause_active() is not None


def test_a_non_restart_marker_is_never_retired(board):
    from hermes_cli import kanban_platform_faults as pf
    marker = pf.write_claim_pause("not-a-restart", 900)
    assert pf.retire_orphaned_restart_pause(gateway_started_at=marker["started_at"] + 5) is None
    assert pf.claim_pause_active() is not None
    pf.remove_claim_pause()
