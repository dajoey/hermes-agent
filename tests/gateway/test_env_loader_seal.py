"""Env-loader seal: every CLI/cron process that loads secrets is sealed at startup.

The gateway (``hermes-gateway.service``) is excluded — identified positively as
the unit's MainPID (``_is_gateway_root()``), because ``ppid == 1`` also matches
every orphaned/daemonized long-lived hermes process, which hold secrets and must
be sealed (t_a0c62274 round 2). CLI sessions, cron runs, and orphans are not the
gateway MainPID and must be sealed.
"""
from __future__ import annotations

import contextlib
import json
import os
import signal
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest

from hermes_cli.resource_limits import glibc_malloc

REPO_ROOT = Path(__file__).resolve().parent.parent.parent  # hermes-agent root


def _read_environ(pid: int) -> bytes:
    """Read raw environ bytes."""
    return Path(f"/proc/{pid}/environ").read_bytes()


def _read_status(pid: int) -> str:
    """Read /proc/<pid>/status."""
    return Path(f"/proc/{pid}/status").read_text()


def _read_cmdline(pid: int) -> str:
    """Read /proc/<pid>/cmdline."""
    return Path(f"/proc/{pid}/cmdline").read_bytes().decode("utf-8", "replace")


def _wait_predicate(predicate, timeout=10.0, interval=0.05):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        val = predicate()
        if val:
            return val
        time.sleep(interval)
    return None


def _helper_env(**extra) -> dict:
    return {**os.environ, "PYTHONPATH": str(REPO_ROOT),
            "HERMES_HOME": str(Path.home() / ".hermes"), **extra}


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="PR_SET_DUMPABLE is Linux")
@pytest.mark.skipif(os.geteuid() == 0, reason="root reads any environ")
def test_env_loader_seals_non_gateway_process(tmp_path):
    """A CLI child that loads .env via load_hermes_dotenv is sealed (environ EACCES)."""
    helper_script = tmp_path / "env_seal_helper.py"
    pid_file = tmp_path / "env_seal_helper.pid"
    helper_script.write_text(
        "import os, sys, signal, pathlib\n"
        f"sys.path.insert(0, {str(REPO_ROOT)!r})\n"
        "from hermes_cli.env_loader import load_hermes_dotenv\n"
        "load_hermes_dotenv()\n"
        f"pathlib.Path({str(pid_file)!r}).write_text(str(os.getpid()))\n"
        "signal.signal(signal.SIGUSR1, signal.SIG_IGN)\n"
        "while True:\n"
        "    signal.pause()\n"
    )
    proc = subprocess.Popen(
        [sys.executable, str(helper_script)],
        cwd=str(REPO_ROOT),
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        env=_helper_env(),
    )
    try:
        pid = _wait_predicate(lambda: pid_file.exists(), timeout=10)
        assert pid is not None, "helper never wrote PID; stderr: " + proc.stderr.read().decode()
        pid = int(pid_file.read_text().strip())

        # 1. environ is unreadable (sealed)
        with pytest.raises(PermissionError):
            _read_environ(pid)

        # 2. Positive controls: cmdline and status stay readable
        assert "python" in _read_cmdline(pid).lower()
        assert _read_status(pid).startswith("Name:")

        # 3. process is alive
        os.kill(pid, 0)  # signal 0: no-op, raises if process gone
    finally:
        with contextlib.suppress(ProcessLookupError):
            proc.send_signal(signal.SIGTERM)
        with contextlib.suppress(Exception):
            proc.wait(timeout=5)


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="PR_SET_DUMPABLE is Linux")
@pytest.mark.skipif(os.geteuid() == 0, reason="root reads any environ")
def test_env_loader_seal_does_not_clear_os_environ(tmp_path):
    """The seal hides /proc/<pid>/environ from readers but does not clear the
    process's own os.environ — secrets remain accessible at runtime."""
    helper_script = tmp_path / "env_seal_env_helper.py"
    helper_script.write_text(
        "import os, sys\n"
        f"sys.path.insert(0, {str(REPO_ROOT)!r})\n"
        "from hermes_cli.env_loader import load_hermes_dotenv\n"
        "load_hermes_dotenv()\n"
        "env_before = dict(os.environ)\n"
        "# Seal using ctypes (same as env_loader.py does)\n"
        "import ctypes\n"
        "libc = ctypes.CDLL(None, use_errno=True)\n"
        "libc.prctl(4, 0, 0, 0, 0)\n"
        "env_after = dict(os.environ)\n"
        "print(len(env_before))\n"
        "print(len(env_after))\n"
    )
    out = subprocess.run(
        [sys.executable, str(helper_script)],
        check=False,
        cwd=str(REPO_ROOT),
        capture_output=True, text=True,
        env=_helper_env(),
    )
    assert out.returncode == 0, f"helper failed: {out.stderr}"
    lines = out.stdout.strip().split("\n")
    before, after = int(lines[0]), int(lines[1])
    assert before > 0 and before == after, "seal should not clear os.environ"


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="PR_SET_DUMPABLE is Linux")
def test_is_gateway_root_matches_published_mainpid(monkeypatch):
    """_is_gateway_root() is True only when this pid IS the unit's MainPID.

    The MainPID lookup is cached; the tests seed the cache directly so no
    subprocess is needed and the comparison itself is what is exercised.
    """
    from hermes_cli import env_loader

    monkeypatch.setattr(env_loader, "_gateway_main_pid_cache", os.getpid())
    assert env_loader._is_gateway_root() is True

    # Any other pid (the real gateway's, or "unknown"/-1) -> not the gateway.
    monkeypatch.setattr(env_loader, "_gateway_main_pid_cache", 1)
    assert env_loader._is_gateway_root() is False
    monkeypatch.setattr(env_loader, "_gateway_main_pid_cache", -1)
    assert env_loader._is_gateway_root() is False


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="PR_SET_DUMPABLE is Linux")
def test_gateway_main_pid_read_from_systemctl():
    """The live lookup returns the gateway unit's MainPID (or -1 without systemd)."""
    from hermes_cli import env_loader

    # Fresh cache: force a real read in this process.
    saved = env_loader._gateway_main_pid_cache
    env_loader._gateway_main_pid_cache = None
    try:
        pid = env_loader._gateway_main_pid()
        expected = int(subprocess.run(
            ["systemctl", "show", env_loader._GATEWAY_UNIT, "--property", "MainPID", "--value"],
            capture_output=True, text=True, check=False,
        ).stdout.strip() or "0")
        assert pid == (expected if expected > 0 else -1)
    finally:
        env_loader._gateway_main_pid_cache = saved


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="PR_SET_DUMPABLE is Linux")
@pytest.mark.skipif(os.geteuid() == 0, reason="root reads any environ")
@pytest.mark.live_system_guard_bypass  # the daemon reparents away from the test tree; only a real signal cleans it up
def test_orphaned_cli_process_is_still_sealed(tmp_path):
    """A daemonized (double-fork, detached-session) CLI-shaped process is sealed.

    Regression for the round-1 finding: ``_is_gateway_root()`` used ``ppid == 1``,
    which exempted exactly the orphaned long-lived processes (nohup/setsid/
    double-fork) that hold secrets in their environment. The MainPID check must
    seal them.
    """
    helper_script = tmp_path / "orphan_seal_helper.py"
    pid_file = tmp_path / "orphan_seal_helper.pid"
    helper_script.write_text(
        "import os, signal, sys, time, pathlib\n"
        f"sys.path.insert(0, {str(REPO_ROOT)!r})\n"
        "pid = os.fork()\n"
        "if pid == 0:\n"
        "    os.setsid()\n"                      # new session: detached from the test's tree
        "    gc = os.fork()\n"
        "    if gc == 0:\n"
        # The setsid'd child above is this session's leader; when it exits the
        # kernel SIGHUPs the process group — ignore it before that can happen,
        # or the grandchild dies before the test can probe it.
        "        signal.signal(signal.SIGHUP, signal.SIG_IGN)\n"
        # Redirect stdio to devnull: the grandchild inherits the helper's
        # captured pipes, and subprocess.run would otherwise block until the
        # grandchild exits (waiting for EOF) — by which time it is dead.
        "        dn = os.open(os.devnull, os.O_WRONLY)\n"
        "        os.dup2(dn, 1); os.dup2(dn, 2)\n"
        "        from hermes_cli.env_loader import load_hermes_dotenv, _is_gateway_root\n"
        "        load_hermes_dotenv()\n"
        f"        pathlib.Path({str(pid_file)!r}).write_text("
        "f'{os.getpid()} {os.getppid()} {_is_gateway_root()}')\n"
        "        time.sleep(60)\n"
        "        os._exit(0)\n"
        "    time.sleep(0.5)   # let the grandchild ignore SIGHUP before the leader exits\n"
        "    os._exit(0)\n"
        "os.wait()\n"
    )
    out = subprocess.run(
        [sys.executable, str(helper_script)],
        check=False, cwd=str(REPO_ROOT), capture_output=True, text=True,
        env=_helper_env(),
    )
    assert out.returncode == 0, f"helper failed: {out.stderr}"
    pid = _wait_predicate(lambda: pid_file.exists(), timeout=15)
    assert pid is not None, "orphaned grandchild never wrote its pid; stderr: " + out.stderr
    child_pid, child_ppid, was_gateway_root = pid_file.read_text().split()
    child_pid, child_ppid = int(child_pid), int(child_ppid)
    try:
        # The daemonized shape is what the old code exempted: anything whose
        # parentage looks like the gateway's (ppid == 1). Where exactly the
        # daemon reparents to is host policy (pid 1, or the nearest ancestor
        # that set PR_SET_CHILD_SUBREAPER — the fleet's supervisors do), so
        # assert the seal, and require the old exemption to be gone whenever
        # the daemon actually landed on pid 1.
        if child_ppid == 1:
            assert was_gateway_root == "False", (
                "orphaned CLI process with ppid==1 must not be exempt as gateway")
        # environ denied, cmdline/status readable — the seal, not an absence.
        with pytest.raises(PermissionError):
            _read_environ(child_pid)
        assert "python" in _read_cmdline(child_pid).lower()
        assert _read_status(child_pid).startswith("Name:")
    finally:
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.kill(child_pid, signal.SIGTERM)


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="PR_SET_DUMPABLE is Linux")
@pytest.mark.skipif(os.geteuid() == 0, reason="root reads any environ")
def test_hydrate_profile_secret_sources_seals_too(tmp_path):
    """The hydrate choke point seals as well: a process whose only secret activity
    is hydrate_profile_secret_sources() ends up non-dumpable (run in a subprocess
    so the seal does not leak into the pytest process)."""
    helper_script = tmp_path / "hydrate_seal_helper.py"
    helper_script.write_text(
        "import ctypes, sys\n"
        f"sys.path.insert(0, {str(REPO_ROOT)!r})\n"
        "from hermes_cli.env_loader import hydrate_profile_secret_sources\n"
        f"hydrate_profile_secret_sources({str(tmp_path / 'profile-home')!r})\n"
        "print(ctypes.CDLL(None, use_errno=True).prctl(3, 0, 0, 0, 0))\n"  # PR_GET_DUMPABLE
    )
    out = subprocess.run(
        [sys.executable, str(helper_script)],
        check=False, cwd=str(REPO_ROOT), capture_output=True, text=True,
        env=_helper_env(),
    )
    assert out.returncode == 0, f"helper failed: {out.stderr}"
    assert out.stdout.strip() == "0", f"expected non-dumpable (0), got {out.stdout.strip()}"


_ARENA_ORDER_CHILD = textwrap.dedent("""\
    import ctypes, json, os, sys
    sys.path.insert(0, sys.argv[2])
    # Seat independence: kanban worker seats are sealed via LD_PRELOAD heredity and
    # dumpable=0 survives exec — reset the bit so the child starts unsealed like a
    # user-launched process (the snapshot under test must see a readable environ).
    ctypes.CDLL(None, use_errno=True).prctl(4, 1, 0, 0, 0)  # PR_SET_DUMPABLE -> 1
    from hermes_cli import env_loader, resource_limits

    env_loader._gateway_main_pid_cache = os.getpid() if sys.argv[1] == "gateway" else 1
    # The REAL main.py order: load_hermes_dotenv() seals at its top before
    # apply_malloc_arena_max() runs for serve/dashboard/gateway.
    env_loader._seal_unless_gateway()
    sealed = ctypes.CDLL(None, use_errno=True).prctl(3, 0, 0, 0, 0)  # PR_GET_DUMPABLE

    # Profile-.env shape (the case the review pinned): the arena setting exists ONLY in
    # os.environ — loaded by the dotenv pass AFTER the seal — never in the exec env.
    os.environ["MALLOC_ARENA_MAX"] = "4"
    applied = resource_limits.apply_malloc_arena_max({"runtime": {"malloc_arena_max": 2}})
    launch_env = resource_limits._launch_environ()
    print(json.dumps({
        "applied": applied, "sealed": sealed,
        "launch_env_readable": launch_env is not None,
        "launch_env_has_arena": launch_env is not None and "MALLOC_ARENA_MAX" in launch_env,
    }))
""")


def _arena_child_env() -> dict:
    env = _helper_env()
    env.pop("MALLOC_ARENA_MAX", None)
    env.pop("GLIBC_TUNABLES", None)
    return env


def _run_arena_child(mode: str) -> dict:
    out = subprocess.run(
        [sys.executable, "-c", _ARENA_ORDER_CHILD, mode, str(REPO_ROOT)],
        check=False, cwd=str(REPO_ROOT), capture_output=True, text=True,
        env=_arena_child_env(), timeout=120,
    )
    assert out.returncode == 0, f"child failed: {out.stderr[-3000:]}"
    return json.loads(out.stdout.strip().splitlines()[-1])


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="PR_SET_DUMPABLE is Linux")
@pytest.mark.skipif(glibc_malloc() is None,
                    reason="arena caps are glibc malloc behaviour (not musl)")
def test_sealed_startup_still_applies_arena_cap_from_profile_env():
    """Seal-first-then-cap (the real main.py order) still applies the operator's cap.

    Regression for the round-2 blocking finding: sealing makes /proc/self/environ
    unreadable to the process itself, which made _launch_environ() return None and
    apply_malloc_arena_max() take the "glibc already applied it" branch — silently
    skipping the cap whenever MALLOC_ARENA_MAX/GLIBC_TUNABLES comes from the profile
    .env. The seal now snapshots the exec-time environ BEFORE the prctl, so the
    cap-vs-launched comparison still works after the seal.
    """
    result = _run_arena_child("cli")
    assert result["sealed"] == 0, f"child should be sealed, got {result}"
    assert result["launch_env_readable"] is True, "snapshot must keep the exec env readable"
    assert result["launch_env_has_arena"] is False, "exec env must NOT hold the profile-.env key"
    # The pinned behaviour: applied is True here, and False only when the value is
    # genuinely in the exec-time environment (test_exported_malloc_arena_max_wins_over_config).
    assert result["applied"] is True, f"arena cap lost under the seal: {result}"


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="PR_SET_DUMPABLE is Linux")
@pytest.mark.skipif(glibc_malloc() is None,
                    reason="arena caps are glibc malloc behaviour (not musl)")
def test_gateway_mainpid_startup_applies_arena_cap_unsealed():
    """Control: the gateway MainPID (exempt from the seal) still applies the cap."""
    result = _run_arena_child("gateway")
    assert result["sealed"] == 1, f"gateway child must stay unsealed, got {result}"
    assert result["applied"] is True, f"arena cap lost on the unsealed path: {result}"