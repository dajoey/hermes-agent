"""A Kanban worker spawned while `hermes update` drains the owner waits for it instead of failing.

The dispatcher keeps spawning workers during an update window; the owner answers ``draining``
until the update releases the install. Exiting 1 there books a crash against the card, and two
of those trip the breaker and park a card that never ran (the in-flight handoff cell). The wait
must never submit the claim twice, and a non-transient refusal still fails at once.
"""

import asyncio
from contextlib import asynccontextmanager
import os
import sqlite3
import time
from types import SimpleNamespace

import pytest

from hermes_cli import gateway_client, kanban_worker_client


def _owner(states, submitted):
    @asynccontextmanager
    async def connect():
        state = states.pop(0) if states else None
        if state:
            # The exact refusal connect_gateway raises for a draining/starting owner.
            unavailable = getattr(gateway_client, "GatewayUnavailableError", None)
            if unavailable is None:  # pre-fix tree: the same message as a plain client error
                raise gateway_client.GatewayClientError(f"Gateway {state}: update_paused")
            raise unavailable(f"Gateway {state}: update_paused", state)

        class _Client:
            events = asyncio.Queue()

            async def rpc(self, method, **params):
                submitted.append(method)
                return {"session_id": "s1", "receipt": {"status": "terminal", "admission_id": "a1"}}

        yield _Client()

    return connect


@pytest.mark.asyncio
async def test_worker_waits_out_a_draining_owner_and_submits_once(monkeypatch, tmp_path):
    submitted = []
    monkeypatch.setattr(gateway_client, "connect_gateway", _owner(["draining", "starting"], submitted))
    monkeypatch.setattr(kanban_worker_client.asyncio, "sleep", _no_sleep)
    from gateway import session_kanban
    monkeypatch.setattr(session_kanban, "worker_result", lambda *_: {"exit_code": 0, "last_output": "card closed"})
    monkeypatch.delenv("HERMES_TUI_GATEWAY_URL", raising=False)

    assert await kanban_worker_client.run({"task_id": "t1"}, str(tmp_path / "kanban.db")) == 0
    assert submitted == ["kanban.run"]


@pytest.mark.asyncio
async def test_worker_fails_at_once_when_the_owner_is_not_transiently_down(monkeypatch, tmp_path):
    submitted = []
    monkeypatch.setattr(gateway_client, "connect_gateway", _owner(["inaccessible"], submitted))
    monkeypatch.setattr(kanban_worker_client.asyncio, "sleep", _no_sleep)
    monkeypatch.delenv("HERMES_TUI_GATEWAY_URL", raising=False)

    with pytest.raises(gateway_client.GatewayClientError):
        await kanban_worker_client.run({"task_id": "t1"}, str(tmp_path / "kanban.db"))
    assert submitted == []


async def _no_sleep(_seconds):
    return None


# --- an update that outlasts OWNER_WAIT_S, and a supervised owner that is briefly absent ---------

class _Clock:
    """The worker's clocks, advanced only by its own backoff sleeps."""

    def __init__(self):
        self.mono, self.wall = 1_000.0, 1_795_867_000.0

    def monotonic(self):
        return self.mono

    def time(self):
        return self.wall

    async def sleep(self, seconds):
        self.mono += seconds
        self.wall += seconds


def _scripted_owner(answers, submitted, *, on_ready=None):
    """``answers``: ``(state, reason_code)`` refusals connect_gateway raises, in order; then a ready owner."""
    @asynccontextmanager
    async def connect():
        if answers:
            state, reason = answers.pop(0)
            raise gateway_client.GatewayUnavailableError(f"Gateway {state}: {reason}", state, reason)
        if on_ready is not None:
            on_ready()

        class _Client:
            events = asyncio.Queue()

            async def rpc(self, method, **params):
                submitted.append(method)
                return {"session_id": "s1", "receipt": {"status": "terminal", "admission_id": "a1"}}

        yield _Client()

    return connect


def _live_update_marker():
    """The marker a running `hermes update` publishes at the install root (this process is its pid)."""
    from hermes_constants import get_default_hermes_root
    from hermes_cli import update_lock
    from hermes_cli.update_lock import process_create_time
    marker = get_default_hermes_root() / update_lock.MARKER_NAME
    marker.write_text(f"{os.getpid()}\n{int(time.time())}\nct:{process_create_time():.3f}\n", encoding="utf-8")
    return marker


def _card_db(path, *, started_at, max_runtime):
    """The two board columns the worker reads: the attempt's start and the card's max runtime."""
    with sqlite3.connect(path) as conn:
        conn.execute("CREATE TABLE tasks (id TEXT PRIMARY KEY, max_runtime_seconds INTEGER)")
        conn.execute("CREATE TABLE task_runs (id INTEGER PRIMARY KEY, task_id TEXT, started_at INTEGER)")
        conn.execute("INSERT INTO tasks VALUES ('t1', ?)", (max_runtime,))
        conn.execute("INSERT INTO task_runs VALUES (7, 't1', ?)", (int(started_at),))
    return str(path)


@pytest.fixture
def clock(monkeypatch):
    clock = _Clock()
    monkeypatch.setattr(kanban_worker_client, "time", SimpleNamespace(monotonic=clock.monotonic, time=clock.time))
    monkeypatch.setattr(kanban_worker_client.asyncio, "sleep", clock.sleep)
    monkeypatch.delenv("HERMES_TUI_GATEWAY_URL", raising=False)
    from gateway import session_kanban
    monkeypatch.setattr(session_kanban, "worker_result", lambda *_: {"exit_code": 0, "last_output": "card closed"})
    return clock


@pytest.mark.asyncio
async def test_worker_waits_out_an_update_longer_than_the_owner_wait(monkeypatch, tmp_path, clock):
    """Fails before the fix: the worker gave up after OWNER_WAIT_S ("owner silent for 18xs: Gateway
    draining: update_paused") while the update that held the install ran for 13 minutes."""
    submitted = []
    marker = _live_update_marker()
    answers = [("draining", "update_paused")] * 120  # far past OWNER_WAIT_S of backoff
    monkeypatch.setattr(gateway_client, "connect_gateway", _scripted_owner(answers, submitted, on_ready=marker.unlink))
    db = _card_db(tmp_path / "kanban.db", started_at=clock.wall, max_runtime=7200)
    started = clock.mono

    assert await kanban_worker_client.run({"task_id": "t1", "run_id": 7}, db) == 0
    assert clock.mono - started > kanban_worker_client.OWNER_WAIT_S
    assert submitted == ["kanban.run"]


@pytest.mark.asyncio
async def test_an_update_is_waited_out_only_within_the_card_max_runtime(monkeypatch, tmp_path, clock):
    submitted = []
    _live_update_marker()
    answers = [("draining", "update_paused")] * 10_000
    monkeypatch.setattr(gateway_client, "connect_gateway", _scripted_owner(answers, submitted))
    deadline = clock.wall - 100 + 900  # the attempt started 100 s ago; the card allows 900 s
    db = _card_db(tmp_path / "kanban.db", started_at=clock.wall - 100, max_runtime=900)

    with pytest.raises(gateway_client.GatewayClientError, match="max runtime"):
        await kanban_worker_client.run({"task_id": "t1", "run_id": 7}, db)
    assert submitted == []
    assert deadline <= clock.wall < deadline + 20  # one backoff step (at most 16 s) past it


@pytest.mark.asyncio
async def test_update_paused_without_a_live_update_is_ordinary_silence(monkeypatch, tmp_path, clock):
    """No update holds the install (its marker is gone): the answer is waited out like any restart."""
    submitted = []
    answers = [("draining", "update_paused")] * 10_000
    monkeypatch.setattr(gateway_client, "connect_gateway", _scripted_owner(answers, submitted))
    started = clock.mono

    with pytest.raises(gateway_client.GatewayClientError, match="silent for"):
        await kanban_worker_client.run({"task_id": "t1"}, str(tmp_path / "kanban.db"))
    assert kanban_worker_client.OWNER_WAIT_S <= clock.mono - started < kanban_worker_client.OWNER_WAIT_S + 60
    assert submitted == []


@pytest.mark.asyncio
async def test_worker_retries_an_unverifiable_unit_while_its_owner_restarts(monkeypatch, tmp_path, clock):
    """Fails before the fix: the systemd unit's ExecStartPre makes ensure refuse to start it
    (``service_identity_unverified``), and the worker exited at once although the unit's own
    supervisor was bringing the owner back."""
    submitted = []
    answers = [("inaccessible", "service_identity_unverified")]
    monkeypatch.setattr(gateway_client, "connect_gateway", _scripted_owner(answers, submitted))

    assert await kanban_worker_client.run({"task_id": "t1"}, str(tmp_path / "kanban.db")) == 0
    assert submitted == ["kanban.run"]


@pytest.mark.asyncio
async def test_an_unverifiable_unit_that_never_returns_fails_after_the_owner_wait(monkeypatch, tmp_path, clock):
    submitted = []
    answers = [("inaccessible", "service_identity_unverified")] * 10_000
    monkeypatch.setattr(gateway_client, "connect_gateway", _scripted_owner(answers, submitted))
    started = clock.mono

    with pytest.raises(gateway_client.GatewayClientError, match="service_identity_unverified"):
        await kanban_worker_client.run({"task_id": "t1"}, str(tmp_path / "kanban.db"))
    assert clock.mono - started >= kanban_worker_client.OWNER_WAIT_S
    assert submitted == []
