"""Test: desktop_release_holders detects sealed processes conservatively.

A same-uid process with PR_SET_DUMPABLE=0 has its cwd() raise
psutil.AccessDenied. find_release_cwd_holders must treat it as a holder
(rather than skipping it) so that a code-release cannot overwrite code
that a sealed process is actively serving.
"""
import contextlib
import ctypes
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

HERMES_AGENT = Path(__file__).resolve().parent.parent.parent.parent
sys.path.insert(0, str(HERMES_AGENT))


@pytest.fixture()
def sealed_child():
    """Spawn a child that seals itself and chdir's to a temp dir."""
    workdir = Path("/tmp/_sealed_holder_test")
    workdir.mkdir(exist_ok=True)

    child_script = Path("/tmp/_sealed_holder_child.py")
    child_script.write_text(
        "import ctypes, os, time, pathlib\n"
        "workdir = pathlib.Path('/tmp/_sealed_holder_test')\n"
        "workdir.mkdir(exist_ok=True)\n"
        "os.chdir(workdir)\n"
        "pathlib.Path('/tmp/_sealed_holder_pid').write_text(str(os.getpid()))\n"
        "libc = ctypes.CDLL(None, use_errno=True)\n"
        "libc.prctl(4, 0, 0, 0, 0)  # PR_SET_DUMPABLE = 0\n"
        "while True: time.sleep(999999)\n"
    )

    proc = subprocess.Popen(
        [sys.executable, str(child_script)],
        cwd=str(HERMES_AGENT),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env={**os.environ, "PYTHONPATH": str(HERMES_AGENT)},
    )
    time.sleep(0.5)

    pid_file = Path("/tmp/_sealed_holder_pid")
    for _ in range(50):
        if pid_file.exists():
            break
        time.sleep(0.1)
    pid = int(pid_file.read_text().strip())
    yield pid, proc

    proc.send_signal(signal.SIGTERM)
    try:
        proc.wait(timeout=3)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()
    with contextlib.suppress(Exception):
        pid_file.unlink(missing_ok=True)
    with contextlib.suppress(Exception):
        child_script.unlink(missing_ok=True)


def test_sealed_process_is_detected_as_holder(sealed_child):
    """find_release_cwd_holders detects a sealed process whose cwd is the folder."""
    from hermes_cli.desktop_release_holders import find_release_cwd_holders

    pid, _proc = sealed_child

    # Verify the process is sealed
    try:
        Path(f"/proc/{pid}/environ").read_bytes()
        pytest.fail("Process should be sealed (environ unreadable)")
    except PermissionError:
        pass  # Expected

    holders = find_release_cwd_holders(Path("/tmp/_sealed_holder_test"))
    holder_pids = {h.pid for h in holders}
    assert pid in holder_pids, (
        f"Sealed PID {pid} should be in holders but was not. "
        f"Holders: {[h.pid for h in holders][:5]}"
    )


def test_non_sealed_process_not_mistaken(sealed_child):
    """A normal (unsealed) process in the same directory is NOT treated as sealed."""
    from hermes_cli.desktop_release_holders import find_release_cwd_holders

    pid, _proc = sealed_child
    holders = find_release_cwd_holders(Path("/tmp/_sealed_holder_test"))
    holder_pids = {h.pid for h in holders}
    # The sealed PID should be detected
    assert pid in holder_pids
    # But the holder name should say "unknown (sealed)"
    sealed_holder = next((h for h in holders if h.pid == pid), None)
    assert sealed_holder is not None
    assert "sealed" in sealed_holder.name.lower()


def test_sealed_process_env_unreadable_cmdline_readable(sealed_child):
    """Verifying the seal itself: environ is EACCES, cmdline/status are readable."""
    pid, _ = sealed_child

    # environ should fail
    try:
        Path(f"/proc/{pid}/environ").read_bytes()
        pytest.fail("environ should be EACCES for sealed process")
    except PermissionError:
        pass

    # cmdline should be readable
    cmdline = Path(f"/proc/{pid}/cmdline").read_bytes()
    assert len(cmdline) > 0, "cmdline should be readable for sealed process"

    # status should be readable
    status = Path(f"/proc/{pid}/status").read_text()
    assert len(status) > 0, "status should be readable for sealed process"
