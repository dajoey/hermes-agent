"""Env-loader seal: every CLI/cron process that loads secrets is sealed at startup.

The gateway (hermes-gateway.service) is excluded — its parent is PID 1, which
``_is_gateway_root()`` detects.  CLI sessions and ``hermes cron`` runs are
not the gateway root and must be sealed.

Parent task: t_a0c62274 (tooling honesty for sealed processes).
"""
from __future__ import annotations

import contextlib
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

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


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="PR_SET_DUMPABLE is Linux")
@pytest.mark.skipif(os.geteuid() == 0, reason="root reads any environ")
def test_env_loader_seals_non_gateway_process():
    """A CLI child that loads .env via load_hermes_dotenv is sealed (environ EACCES)."""
    helper_script = Path("/tmp/_hermes_env_seal_helper.py")
    helper_script.write_text(
        "import os, sys, signal, pathlib\n"
        f"sys.path.insert(0, {str(REPO_ROOT)!r})\n"
        "from hermes_cli.env_loader import load_hermes_dotenv\n"
        "load_hermes_dotenv()\n"
        "pathlib.Path('/tmp/_hermes_env_seal_test.pid').write_text(str(os.getpid()))\n"
        "signal.signal(signal.SIGUSR1, signal.SIG_IGN)\n"
        "while True:\n"
        "    signal.pause()\n"
    )
    proc = subprocess.Popen(
        [sys.executable, str(helper_script)],
        cwd=str(REPO_ROOT),
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        env={**os.environ, "PYTHONPATH": str(REPO_ROOT), "HERMES_HOME": str(Path.home() / ".hermes")},
    )
    pid_file = Path("/tmp/_hermes_env_seal_test.pid")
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
        with contextlib.suppress(Exception):
            pid_file.unlink(missing_ok=True)
        with contextlib.suppress(Exception):
            helper_script.unlink(missing_ok=True)


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="PR_SET_DUMPABLE is Linux")
@pytest.mark.skipif(os.geteuid() == 0, reason="root reads any environ")
def test_env_loader_seal_does_not_clear_os_environ():
    """The seal hides /proc/<pid>/environ from readers but does not clear the
    process's own os.environ — secrets remain accessible at runtime."""
    helper_script = Path("/tmp/_hermes_env_seal_helper2.py")
    helper_script.write_text(
        "import os, sys, ctypes, pathlib\n"
        f"sys.path.insert(0, {str(REPO_ROOT)!r})\n"
        "from hermes_cli.env_loader import load_hermes_dotenv\n"
        "load_hermes_dotenv()\n"
        "env_before = dict(os.environ)\n"
        "# Seal using ctypes (same as env_loader.py does)\n"
        "libc = ctypes.CDLL(None, use_errno=True)\n"
        "libc.prctl(4, 0, 0, 0, 0)\n"
        "env_after = dict(os.environ)\n"
        "print(len(env_before))\n"
        "print(len(env_after))\n"
        "secret_count = sum(1 for k in env_after if any(k.endswith(s) for s in ('_KEY', '_TOKEN', '_SECRET', '_API_KEY')))\n"
        "print(secret_count)\n"
    )
    out = subprocess.run(
        [sys.executable, str(helper_script)],
        check=False,
        cwd=str(REPO_ROOT),
        capture_output=True, text=True,
        env={**os.environ, "PYTHONPATH": str(REPO_ROOT), "HERMES_HOME": str(Path.home() / ".hermes")},
    )
    assert out.returncode == 0, f"helper failed: {out.stderr}"
    lines = out.stdout.strip().split("\n")
    before, after = int(lines[0]), int(lines[1])
    assert before > 0 and before == after, "seal should not clear os.environ"
    with contextlib.suppress(Exception):
        helper_script.unlink(missing_ok=True)


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="PR_SET_DUMPABLE is Linux")
def test_is_gateway_root_returns_false_in_child():
    """_is_gateway_root() returns False for a child process (not having PID 1 as parent)."""
    helper_script = Path("/tmp/_hermes_env_seal_helper3.py")
    helper_script.write_text(
        f"import sys\n"
        f"sys.path.insert(0, {str(REPO_ROOT)!r})\n"
        "from hermes_cli.env_loader import _is_gateway_root\n"
        "print(_is_gateway_root())\n"
    )
    out = subprocess.run(
        [sys.executable, str(helper_script)],
        check=False,
        cwd=str(REPO_ROOT),
        capture_output=True, text=True,
        env={**os.environ, "PYTHONPATH": str(REPO_ROOT)},
    )
    assert out.returncode == 0, f"helper failed: {out.stderr}"
    assert out.stdout.strip() == "False", f"expected False, got {out.stdout.strip()}"
    with contextlib.suppress(Exception):
        helper_script.unlink(missing_ok=True)
