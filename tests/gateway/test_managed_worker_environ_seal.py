"""A managed worker's own environment is not readable by any other same-uid process.

The fence (card t_4f912281) can give a wrapped shell every mount, socket and cgroup rule it
has, but a per-command PID namespace cannot cover ``background=true`` commands: the owner
polls the child with ``kill -0 <pid>`` from separate invocations, so the child must stay in
the host PID namespace and ``/proc/<pid>/environ`` of every other process on this host stays
visible to it. ``PR_SET_DUMPABLE = 0`` on the worker itself is what closes that: with it set
the kernel makes ``/proc/<pid>/{environ,io,auxv,maps,fd}`` root-owned, so a same-uid reader
gets ``EACCES`` while the worker keeps working, keeps answering ``kill -0``, and keeps its
``/proc/<pid>/{stat,status,cmdline}`` readable for the owner's polls and dashboards.

The limit is pinned too: ``execve`` resets dumpable, so a *child* this worker execs (its
shell) is readable again — that residual is the child card filed from here, not a
regression in this test.
"""
from __future__ import annotations

import contextlib
import json
import os
import select
import signal
import subprocess
import sys
import time
import types
from pathlib import Path

import pytest

from agent import managed_worker

HELLO_TIMEOUT = 30.0
REPO_ROOT = Path(managed_worker.__file__).resolve().parents[1]


def _wait_for(predicate, timeout=10.0, interval=0.02):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        value = predicate()
        if value:
            return value
        time.sleep(interval)
    return None


def _read_environ_names(pid: int) -> list[str]:
    raw = Path(f"/proc/{pid}/environ").read_bytes()
    return [part.split(b"=", 1)[0].decode("utf-8", "replace") for part in raw.split(b"\x00") if part]


def _read_environ(pid: int) -> bytes:
    """Read raw environ bytes — used only to assert it raises PermissionError when sealed."""
    return Path(f"/proc/{pid}/environ").read_bytes()


@pytest.fixture()
def sealed_worker():
    """A real worker process, spawned through its real entry point and left blocking on its
    bootstrap frame (stdin stays open), so /proc can be probed while it runs."""
    proc = subprocess.Popen(
        [sys.executable, "-m", "agent.managed_worker"],
        cwd=str(REPO_ROOT), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL, env={**os.environ, "PYTHONPATH": str(REPO_ROOT)})
    try:
        ready, _, _ = select.select([proc.stdout], [], [], HELLO_TIMEOUT)
        assert ready, "worker never sent its hello frame"
        hello = json.loads(proc.stdout.readline())
        assert hello.get("type") == "hello", hello
        assert proc.poll() is None, "worker exited before it could be probed"
        yield proc
    finally:
        with contextlib.suppress(ProcessLookupError, OSError):
            proc.send_signal(signal.SIGKILL)
        with contextlib.suppress(Exception):
            proc.wait(timeout=10)
        for stream in (proc.stdin, proc.stdout):
            with contextlib.suppress(Exception):
                stream.close()


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="PR_SET_DUMPABLE is Linux")
@pytest.mark.skipif(os.geteuid() == 0, reason="root reads any environ; nothing to assert")
def test_worker_entry_hides_its_environ_from_same_uid(sealed_worker):
    pid = sealed_worker.pid

    with pytest.raises(PermissionError):
        _read_environ_names(pid)

    assert os.stat(f"/proc/{pid}/environ").st_uid == 0, "environ must fall back to root-only"
    assert os.stat(f"/proc/{pid}/environ").st_mode & 0o077 == 0

    # Positive controls: everything the owner needs to see stays visible.
    assert subprocess.run(["kill", "-0", str(pid)], check=False).returncode == 0
    assert "managed_worker" in Path(f"/proc/{pid}/cmdline").read_bytes().decode("utf-8", "replace")
    assert Path(f"/proc/{pid}/status").read_text().startswith("Name:")
    assert Path(f"/proc/{pid}/stat").read_text()
    for gated in ("maps", "io", "auxv"):
        with pytest.raises(PermissionError):
            Path(f"/proc/{pid}/{gated}").read_bytes()
    with pytest.raises(PermissionError):
        os.listdir(f"/proc/{pid}/fd")


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="PR_SET_DUMPABLE is Linux")
def test_main_seals_before_it_touches_the_channel(monkeypatch):
    """The seal must be the worker's first act: the gateway's bootstrap frame carries the launch
    key, so a window before the seal is a window in which the environ is still readable."""
    calls: list[str] = []

    class _Sentinel(RuntimeError):
        pass

    def _recording_seal():
        calls.append("seal")
        raise _Sentinel("stop here: nothing after the seal may have run")

    monkeypatch.setattr(managed_worker, "seal_own_environ", _recording_seal)
    with pytest.raises(_Sentinel):
        managed_worker.main()
    assert calls == ["seal"]


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="PR_SET_DUMPABLE is Linux")
def test_kanban_worker_client_seals_before_it_reads_its_own_identity(monkeypatch):
    """The board records the client as the run's worker_pid, and on a private card that process
    carries the profile's secrets for the whole run: it must be sealed before it touches the
    HERMES_KANBAN_* identity it is launched with."""
    from hermes_cli import kanban_worker_client

    calls: list[str] = []

    class _Sentinel(RuntimeError):
        pass

    def _recording_seal():
        calls.append("seal")
        raise _Sentinel("stop here: nothing after the seal may have run")

    monkeypatch.setattr(managed_worker, "seal_own_environ", _recording_seal)
    with pytest.raises(_Sentinel):
        kanban_worker_client.main()
    assert calls == ["seal"]


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="PR_SET_DUMPABLE is Linux")
def test_seal_keeps_the_workers_own_environment():
    """Positive control for the secret path: the seal hides /proc, it does not clear the process's
    own os.environ, so the worker still reads the profile's secrets it was launched with."""
    helper = (
        "import os, sys\n"
        f"sys.path.insert(0, {str(REPO_ROOT)!r})\n"
        "import agent.managed_worker as m\n"
        "before = len(os.environ)\n"
        "assert m.seal_own_environ()\n"
        "after = len(os.environ)\n"
        "print(f'{before} {after}')\n"
    )
    out = subprocess.run([sys.executable, "-c", helper], check=False, capture_output=True, text=True, cwd=str(REPO_ROOT))
    assert out.returncode == 0, out.stderr
    before, after = (int(n) for n in out.stdout.split())
    assert before > 0 and after == before


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="PR_SET_DUMPABLE is Linux")
def test_seal_does_not_survive_exec(tmp_path):
    """Documented limit (child card from this one): an exec'd child is dumpable again, so a
    worker's shell is *not* covered by its parent's seal."""
    marker = tmp_path / "sealed"
    helper = (
        "import ctypes, os, sys, time, pathlib\n"
        f"sys.path.insert(0, {str(REPO_ROOT)!r})\n"
        "import agent.managed_worker as m\n"
        "assert m.seal_own_environ()\n"
        f"pathlib.Path({str(marker)!r}).write_text('sealed')\n"
        "os.execv('/bin/sleep', ['sleep', '20'])\n"
    )
    # Strip LD_PRELOAD so the helper inherits a clean env; otherwise this card's
    # LD_PRELOAD=seal.so would seal the helper's child and make the test itself
    # fail with PermissionError when it tries to read the child's environ.
    clean_env = {k: v for k, v in os.environ.items() if k != "LD_PRELOAD"}
    proc = subprocess.Popen([sys.executable, "-c", helper], env=clean_env)
    try:
        assert _wait_for(marker.exists), "helper never reached its exec"
        assert _wait_for(lambda: Path(f"/proc/{proc.pid}/comm").read_text().strip() == "sleep")
        # readable again after the exec: this is the limit, pinned so nobody overclaims
        assert isinstance(_read_environ_names(proc.pid), list)
    finally:
        with contextlib.suppress(ProcessLookupError, OSError):
            proc.kill()
        with contextlib.suppress(Exception):
            proc.wait(timeout=10)


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="PR_SET_DUMPABLE is Linux")
@pytest.mark.skipif(os.geteuid() == 0, reason="root reads any environ; nothing to assert")
def test_seal_survives_exec_when_ld_preload_set(tmp_path):
    """When the sealed worker spawns a child with LD_PRELOAD set to the seal library,
    the child is also sealed (environ is EACCES), even after execve resets the dumpable flag.

    This closes the documented limit in test_seal_does_not_survive_exec: the library's
    constructor runs before the child's main() and calls prctl(PR_SET_DUMPABLE, 0).
    """
    from agent.managed_worker import _SEAL_LIB

    marker = tmp_path / "sealed_child"

    # Helper: seal its own environ, write marker, then exec into sleep
    helper = (
        "import ctypes, os, sys, time, pathlib, signal, stat\n"
        f"sys.path.insert(0, {str(REPO_ROOT)!r})\n"
        f"os.environ['LD_PRELOAD'] = {_SEAL_LIB!r}\n"
        "import agent.managed_worker as m\n"
        "assert m.seal_own_environ(), 'worker itself must be sealed first'\n"
        f"pathlib.Path({str(marker)!r}).write_text('sealed')\n"
        "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        "os.execv('/bin/sleep', ['sleep', '20'])\n"
    )
    proc = subprocess.Popen([sys.executable, "-c", helper])
    try:
        assert _wait_for(marker.exists), "helper never reached its exec"
        # Child is sealed even after exec: environ must be EACCES
        with pytest.raises(PermissionError):
            _read_environ(proc.pid)
        # But status is still readable (polling still works)
        comm = Path(f"/proc/{proc.pid}/comm").read_text().strip()
        assert comm == "sleep", f"expected 'sleep', got {comm!r}"
    finally:
        with contextlib.suppress(ProcessLookupError, OSError):
            proc.kill()
        with contextlib.suppress(Exception):
            proc.wait(timeout=10)


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="PR_SET_DUMPABLE is Linux")
def test_worker_env_seals_the_launch_profile_child(tmp_path, monkeypatch):
    """Regression for card t_a3c8cff3: _worker_env must return a sealed env for the
    launch profile's own worker (not routed, not multiplexed).

    The previous code returned None for this path, short-circuiting seal_env(env) so
    the worker's exec'd children inherited the plain process env with secrets — readable
    by any same-uid process.

    This test mocks the routing/multiplex flags to the launch-profile scenario, calls
    _worker_env, and asserts the result has LD_PRELOAD set to the seal library. Without
    the seal_env() call in _worker_env, this test goes red (returns None).
    """
    import gateway.session_managed_worker as smw
    from agent.managed_worker import _SEAL_LIB

    # Simulate the launch profile's own worker: not routed, not multiplexed.
    # These functions are imported inside _worker_env at runtime, so we patch their
    # source modules (not the smw module) so the runtime import picks up the mock.
    monkeypatch.setattr(
        "tools.environments.local._is_routed_home", lambda home: False)
    monkeypatch.setattr(
        "agent.secret_scope.is_multiplex_active", lambda: False)

    # Minimal authority with just the profile_id
    authority = types.SimpleNamespace(profile_id="/home/dajoey/.hermes")

    env = smw._worker_env(authority)

    # Must be a dict with LD_PRELOAD — not None
    assert env is not None, "launch-profile worker env must be sealed (was None — seal_env not called)"
    assert isinstance(env, dict), f"env must be dict, got {type(env).__name__}"
    assert env.get("LD_PRELOAD") == _SEAL_LIB, (
        f"LD_PRELOAD must point to seal.so, got {env.get('LD_PRELOAD')!r}"
    )


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="PR_SET_DUMPABLE is Linux")
@pytest.mark.skipif(os.geteuid() == 0, reason="root reads any environ; nothing to assert")
def test_run_inspect_keeps_its_stats_when_fd_count_is_unreadable(sealed_worker, monkeypatch):
    """The board's run inspector reads psutil stats off the worker pid. A sealed worker hides
    fd/ (so ``num_fds`` raises AccessDenied) while cpu/memory/threads/status stay readable: the
    endpoint must report those and leave ``num_fds`` empty, never degrade to 'access denied'."""
    plugin_api = pytest.importorskip("plugins.kanban.dashboard.plugin_api")

    @contextlib.contextmanager
    def _fake_board_conn(board):
        yield board, None

    monkeypatch.setattr(plugin_api, "_board_conn", _fake_board_conn)
    monkeypatch.setattr(plugin_api, "_require_run", lambda conn, run_id: types.SimpleNamespace(
        ended_at=None, worker_pid=sealed_worker.pid))
    payload = plugin_api.inspect_run_endpoint(1, board=None)
    assert payload["alive"] is True, payload
    assert "error" not in payload, payload
    assert payload["num_fds"] is None
    assert payload["memory_rss_bytes"] and payload["num_threads"] == 1
    assert "managed_worker" in " ".join(payload["cmdline"])
