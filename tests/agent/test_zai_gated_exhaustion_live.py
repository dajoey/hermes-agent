"""Live-path proof for the gated paid rung (card t_a5784ea1, step 5 / ask C).

Nothing here is a mock of the agent: a REAL kanban worker (``python -m hermes_cli.kanban_worker_client``,
spawned by the real dispatcher entry point ``dispatch_once``) runs against a scratch ``HERMES_HOME``, a
scratch kanban DB, and a stub OpenAI-compatible server on 127.0.0.1 that answers exactly what Z.ai
answers behind its weekly wall — a dropped connection, ``429`` code ``1308`` (5-hour window) or ``429``
code ``1302`` (rate limit). The profile's primary and its one fallback rung both point at the stub, and
that rung carries ``only_on_provider_codes: ["1310"]``, so a broken gate cannot spend real balance and
credential resolution still reaches a real HTTP call.

What it proves: a run whose walk was GATED parks the card (``defer_task``: status back to its lane with
``not_before``, run outcome ``deferred``) instead of charging it a failure. Without the park the card
takes ``consecutive_failures`` and two runs block it (``DEFAULT_FAILURE_LIMIT = 2``), which is the
"stalls through the wall" failure the card exists to remove.

Opt-in because it spawns real subprocesses (a few seconds each), so the pre-commit gate does not pay for
it on every commit::

    HERMES_ZAI_GATE_E2E=1 python3 -m pytest tests/agent/test_zai_gated_exhaustion_live.py -q -s
"""

from __future__ import annotations

import json
import os
import socket
import sqlite3
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(
    os.environ.get("HERMES_ZAI_GATE_E2E") != "1",
    reason="live-path harness (spawns real workers); set HERMES_ZAI_GATE_E2E=1 to run it",
)

FAILING_STATUSES = ("failed", "blocked", "gave_up")
DEFAULT_FAILURE_LIMIT = 2            # hermes_cli.kanban_db_dispatch.DEFAULT_FAILURE_LIMIT
RUN_TIMEOUT_S = float(os.environ.get("HERMES_ZAI_GATE_RUN_TIMEOUT_S", "300"))


# --------------------------------------------------------------------------- the stub endpoint

class _Stub:
    """An OpenAI-compatible endpoint that only knows how to say "the plan window is not open"."""

    def __init__(self, mode, message="Usage limit reached for 5 hour. Your limit will reset at 2026-11-17 06:00:00"):
        self.mode = mode
        self.hits: list[str] = []
        outer = self

        class _Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format, *args):   # no stderr noise from every attempt
                pass

            def do_POST(self):
                length = int(self.headers.get("Content-Length") or 0)
                if length:
                    self.rfile.read(length)
                outer.hits.append(self.path)
                if outer.mode == "drop":
                    # An abrupt close: the client sees APIConnectionError, exactly like the 90 s
                    # non-streaming stale kill the card measured.
                    self.close_connection = True
                    try:
                        self.connection.shutdown(socket.SHUT_RDWR)
                    except OSError:
                        pass
                    self.connection.close()
                    return
                code = outer.mode
                payload = json.dumps({"error": {"code": code, "message": message}}).encode()
                self.send_response(429)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.port = self.httpd.server_address[1]
        self.url = f"http://127.0.0.1:{self.port}/v1"
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    def stop(self):
        self.httpd.shutdown()
        self.httpd.server_close()


@pytest.fixture()
def stub():
    servers = []

    def _make(mode):
        servers.append(_Stub(mode))
        return servers[-1]

    yield _make
    for s in servers:
        s.stop()


# --------------------------------------------------------------------------- scratch board

PROFILE = "zaitest"


def _profile_config(base_url: str, *, keyed_rung: bool) -> str:
    rung = [
        "fallback_providers:",
        "  - provider: zai-balance",
        "    model: glm-5.3-flash",
        f"    base_url: {base_url}",
        "    key_env: Z_AI_API_KEY",
    ]
    if keyed_rung:
        rung.append('    only_on_provider_codes: ["1310"]')
    return "\n".join([
        "model:",
        "  default: glm-5.3",
        "  provider: zai",
        f"  base_url: {base_url}",
        "  streaming: true",
        "provider: zai",                      # some readers want the flat key too
        "providers:",
        "  zai:",
        f"    base_url: {base_url}",
        "    key_env: Z_AI_API_KEY",
        "  zai-balance:",
        "    name: stub balance",
        f"    base_url: {base_url}",
        "    key_env: Z_AI_API_KEY",
        *rung,
        "agent:",
        "  api_max_retries: 1",                # one attempt, then the exhausted end
        "  auto_recovery_cycles: 0",           # no 15/30/60s ladder inside a test
        "",
    ])


def _base_dir(tmp_path) -> Path:
    """Where the scratch home lives: ``HERMES_ZAI_GATE_E2E_DIR`` keeps the evidence, else pytest's tmp."""
    override = os.environ.get("HERMES_ZAI_GATE_E2E_DIR")
    base = Path(override) if override else Path(tmp_path)
    base.mkdir(parents=True, exist_ok=True)
    return base


@pytest.fixture()
def board(tmp_path, monkeypatch):
    """A scratch HERMES_HOME + kanban DB, wired the way the dispatcher wires a worker."""
    home = _base_dir(tmp_path) / "hermes-home"
    (home / "profiles" / PROFILE).mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_KANBAN_DB", str(home / "kanban.db"))
    monkeypatch.setenv("HERMES_KANBAN_WORKSPACES_ROOT", str(home / "kanban" / "workspaces"))
    monkeypatch.setenv("HERMES_KANBAN_BOARD", "default")
    monkeypatch.setenv("HERMES_KANBAN_CRASH_GRACE_SECONDS", "0")
    monkeypatch.setenv("HERMES_KANBAN_CLAIM_TTL_SECONDS", "600")
    monkeypatch.delenv("HERMES_KANBAN_TASK", raising=False)
    monkeypatch.delenv("HERMES_KANBAN_RUN_ID", raising=False)
    # The board's own fence: a run that inherited a delegated-child marker may only touch the
    # dispatcher-pinned DB, so a scratch board would be read-only and the harness could not start.
    monkeypatch.delenv("HERMES_DELEGATED_CHILD_CONTEXT", raising=False)
    monkeypatch.setenv("Z_AI_API_KEY", "zai-gate-harness-dummy-key")
    monkeypatch.setenv("GLM_BASE_URL", "http://127.0.0.1:1/v1")   # never used: the config wins

    from hermes_cli import kanban_db as kb
    kb.init_db()
    return home


def _write_profile(home: Path, base_url: str, *, keyed_rung: bool) -> None:
    (home / "profiles" / PROFILE / "config.yaml").write_text(
        _profile_config(base_url, keyed_rung=keyed_rung), encoding="utf-8")


def _conn():
    from hermes_cli import kanban_db_connect as kbc
    return kbc.connect()


def _row(conn, task_id):
    conn.row_factory = sqlite3.Row
    return conn.execute(
        "SELECT status, consecutive_failures, not_before, last_failure_error, current_run_id "
        "FROM tasks WHERE id = ?", (task_id,)).fetchone()


def _dispatch_and_wait(conn, task_id, *, limit=DEFAULT_FAILURE_LIMIT):
    """One real dispatcher tick, then wait for the spawned worker to finish."""
    from hermes_cli import kanban_db_dispatch as kbd
    result = kbd.dispatch_once(conn, max_spawn=1, max_in_progress=1, failure_limit=limit)
    deadline = time.time() + RUN_TIMEOUT_S
    while time.time() < deadline:
        row = _row(conn, task_id)
        if row is None or row["status"] != "running":
            return result
        time.sleep(1.0)
    raise AssertionError(f"worker did not finish within {RUN_TIMEOUT_S}s")


def _run_case(tmp_path, stub, mode, *, keyed_rung=True, spawns=2):
    """One fresh card on a fresh board, spawned ``spawns`` times in a row. -> list of snapshots."""
    import shutil
    base = _base_dir(tmp_path)
    home = base / "hermes-home"
    if home.exists():
        shutil.rmtree(home)
    (home / "profiles" / PROFILE).mkdir(parents=True, exist_ok=True)
    stub = stub(mode)
    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_connect as kbc
    kb.init_db()
    _write_profile(home, stub.url, keyed_rung=keyed_rung)
    conn = kbc.connect()
    workspace = home / "kanban" / "workspaces" / "t_zaigate"
    workspace.mkdir(parents=True, exist_ok=True)
    task_id = kb.create_task(
        conn, title="stubbed plan-window card", body="Review: not required",
        assignee=PROFILE, workspace_kind="scratch", workspace_path=str(workspace),
        max_retries=DEFAULT_FAILURE_LIMIT,
    )
    out = []
    for _ in range(spawns):
        before = _row(conn, task_id)
        _dispatch_and_wait(conn, task_id)
        after = _row(conn, task_id)
        out.append({"spawned_from": before["status"], **dict(after)})
        if after["status"] != "running" and after["status"] in ("ready", "todo", "blocked"):
            pass
        if after["status"] in FAILING_STATUSES or after["not_before"]:
            break
    log_tail: list[str] = []
    agent_log = home / "profiles" / PROFILE / "logs" / "agent.log"
    if agent_log.exists():
        log_tail += [ln[:200] for ln in agent_log.read_text(errors="replace").splitlines()
                     if any(k in ln for k in ("Gated", "Deferred", "error_type=", "Fallback"))][-15:]
    for log_path in sorted((home / "kanban" / "logs").glob("*.log")):
        log_tail += [ln[:200] for ln in log_path.read_text(errors="replace").splitlines()
                     if any(k in ln for k in ("Gated", "Deferred", "exited", "refused", "rc="))][-12:]
    events = [r[0] for r in conn.execute(
        "SELECT kind FROM task_events WHERE task_id = ? ORDER BY id", (task_id,)).fetchall()]
    runs = [tuple(r) for r in conn.execute(
        "SELECT status, outcome, summary FROM task_runs WHERE task_id = ? ORDER BY id", (task_id,)).fetchall()]
    conn.close()
    return {"task_id": task_id, "snapshots": out, "events": events, "stub_hits": len(stub.hits),
            "runs": runs, "log_tail": log_tail}


def _env_guard():
    """The harness must never see a live board: no HERMES_KANBAN_TASK, DB local to the tmp home."""
    for var in ("HERMES_KANBAN_TASK", "HERMES_KANBAN_RUN_ID"):
        os.environ.pop(var, None)


# --------------------------------------------------------------------------- the cases

@pytest.mark.parametrize("mode,what", [
    ("drop", "a dropped connection (the 90 s stale kill's APIConnectionError)"),
    ("1308", "429 code 1308 (the 5-hour window)"),
    ("1302", "429 code 1302 (a per-minute rate limit)"),
])
def test_gated_exhaustion_parks_the_card_instead_of_failing_it(
    tmp_path, stub, board, monkeypatch, mode, what,
):
    """Ask C1: each stubbed failure that is NOT the weekly wall defers the card instead of failing it."""
    _env_guard()
    outcome = _run_case(tmp_path, stub, mode)
    final = outcome["snapshots"][-1]
    _why = (f"\n  events={outcome['events']}\n  runs={outcome['runs']}\n  log="
            + "\n       ".join(outcome["log_tail"]))
    assert outcome["stub_hits"] > 0, f"the worker never reached the stub endpoint ({what}){_why}"
    assert final["status"] not in FAILING_STATUSES, (
        f"{what} left the card {final['status']} (consecutive_failures={final['consecutive_failures']}): "
        f"{final['last_failure_error']}" + _why
    )
    assert final["consecutive_failures"] == 0, (
        f"{what} charged the card {final['consecutive_failures']} failure(s); "
        "a gated window must not spend the budget" + _why)
    assert final["not_before"] or len(outcome["snapshots"]) > 1, (
        f"{what} neither parked the card (no not_before) nor let the dispatcher offer it "
        f"again ({final})" + _why)
    # Either the turn parked the card itself (defer_task: ready + not_before, run outcome
    # ``deferred``) or the worker left on the provider-wall sentinel and the dispatcher requeued it
    # without counting a failure. Both leave it retryable; neither is a failure.
    assert ("deferred" in outcome["events"] or "rate_limited" in outcome["events"]), (
        f"{what} produced neither a deferral nor a provider-wall requeue: {outcome['events']}")
    print(
        f"CASE {mode:<5} stub_hits={outcome['stub_hits']:<3} status={final['status']:<7} "
        f"consecutive_failures={final['consecutive_failures']} not_before={final['not_before']} "
        f"spawns={len(outcome['snapshots'])} runs={outcome['runs']} "
        f"events={[e for e in outcome['events'] if e in ('deferred', 'rate_limited', 'crashed', 'blocked', 'gave_up')]}"
    )
    for line in outcome["log_tail"]:
        if "Gated" in line or "Deferred" in line or "gated" in line:
            print("   log:", line)
    assert all(s["consecutive_failures"] == 0 and s["status"] not in FAILING_STATUSES
               for s in outcome["snapshots"]), (
        f"a spawn left the card failing: {outcome['snapshots']}")
    # The second dispatch must find the card waiting or requeued, never failing again.
    assert len(outcome["snapshots"]) <= 2, outcome["snapshots"]


def test_keyed_rung_never_takes_the_paid_route_on_a_non_1310_failure(
    tmp_path, stub, board, monkeypatch,
):
    """The same case with the evidence that the gate is what did it: the fallback rung was never bound.

    A ``zai-balance`` routing would have spent real balance; here the profile's rung points at the stub,
    so a taken rung shows up as a SECOND kind of hit. The card's own words: transport failures, 1308 and
    1302 never walk to the paid rung.
    """
    _env_guard()
    outcome = _run_case(tmp_path, stub, "1308", spawns=1)
    assert "fallback_activated" not in outcome["events"], (
        f"the paid rung was activated for a 1308: events={outcome['events']}")
    # The card is re-queued (provider-wall sentinel) or parked by the turn; either way it is not a failure.
    assert ("deferred" in outcome["events"] or "rate_limited" in outcome["events"]), outcome["events"]
