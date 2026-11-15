"""Sealed-process honesty for the destructive holder scans (t_a0c62274).

Two rules, both tested against a REAL sealed child (PR_SET_DUMPABLE=0, same uid)
and against the host's foreign-uid processes (pid 1 et al.):

1. Positive: a sealed SAME-UID process whose cwd is inside the folder must be
   counted — as a release holder (desktop stage-and-swap must not rename code a
   sealed worker is serving) and as live in a monitored worktree root.
2. Negative: an unreadable FOREIGN-uid process (systemd, dockerd, ...) must NOT
   be counted. cwd()/readlink deny for both — the discriminator is the
   ``/proc/<pid>`` directory owner (kept = real uid for a sealed same-uid
   process, carried = their uid for a foreign one). Without it every foreign
   pid is a permanent holder of any folder and the sweeps freeze forever.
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


def _dir_owner(pid: int) -> int:
    return os.stat(f"/proc/{pid}").st_uid


@pytest.fixture()
def sealed_child(tmp_path):
    """Spawn a child that seals itself and chdir's to a temp dir inside tmp_path."""
    workdir = tmp_path / "held"
    workdir.mkdir()
    child_script = tmp_path / "sealed_child.py"
    pid_file = tmp_path / "sealed_child.pid"
    child_script.write_text(
        "import ctypes, os, pathlib, time\n"
        f"os.chdir({str(workdir)!r})\n"
        f"pathlib.Path({str(pid_file)!r}).write_text(str(os.getpid()))\n"
        "libc = ctypes.CDLL(None, use_errno=True)\n"
        "libc.prctl(4, 0, 0, 0, 0)  # PR_SET_DUMPABLE = 0\n"
        "while True: time.sleep(999999)\n"
    )
    proc = subprocess.Popen(
        [sys.executable, str(child_script), str(workdir)],
        cwd=str(HERMES_AGENT),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env={**os.environ, "PYTHONPATH": str(HERMES_AGENT)},
    )
    for _ in range(50):
        if pid_file.exists():
            break
        time.sleep(0.1)
    assert pid_file.exists(), "sealed child never wrote its pid; " + proc.stderr.read().decode()
    pid = int(pid_file.read_text().strip())
    yield pid, proc, workdir

    proc.send_signal(signal.SIGTERM)
    try:
        proc.wait(timeout=3)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()


def _assert_sealed(pid: int):
    """The child is sealed: environ/cwd deny while cmdline/status stay readable."""
    with pytest.raises(PermissionError):
        Path(f"/proc/{pid}/environ").read_bytes()
    with pytest.raises(PermissionError):
        os.readlink(f"/proc/{pid}/cwd")
    assert len(Path(f"/proc/{pid}/cmdline").read_bytes()) > 0
    assert Path(f"/proc/{pid}/status").read_text().startswith("Name:")


def test_sealed_process_is_detected_as_holder(sealed_child):
    """find_release_cwd_holders counts a sealed same-uid process in the folder."""
    from hermes_cli.desktop_release_holders import find_release_cwd_holders

    pid, _proc, workdir = sealed_child
    _assert_sealed(pid)
    holders = find_release_cwd_holders(workdir)
    assert pid in {h.pid for h in holders}, (
        f"Sealed PID {pid} should be in holders but was not. "
        f"Holders: {[h.pid for h in holders][:5]}"
    )


def test_foreign_unreadable_process_is_not_a_holder(sealed_child):
    """A folder nothing can be tied to has no holders (regression: without the
    ownership check find_release_cwd_holders returned 540 holders for a folder
    that does not exist — 517 of them not our uid, blocking promotion forever)."""
    from hermes_cli.desktop_release_holders import find_release_cwd_holders

    _pid, _proc, _workdir = sealed_child
    missing = Path("/tmp/definitely-not-a-release-dir-xyz-t_a0c62274")
    holders = find_release_cwd_holders(missing)
    foreign = [h.pid for h in holders if _dir_owner(h.pid) != os.getuid()]
    assert foreign == [], (
        f"foreign-uid pids reported as holders: {foreign[:5]} "
        f"(of {len(holders)} total)"
    )
    assert 1 not in {h.pid for h in holders}, "pid 1 (systemd) must never be a holder"


def test_sealed_process_env_unreadable_cmdline_readable(sealed_child):
    """Verifying the seal itself: environ is EACCES, cmdline/status are readable."""
    pid, _, _ = sealed_child
    _assert_sealed(pid)


def test_worktree_sweep_counts_sealed_same_uid_process(sealed_child):
    """live_process_pids merges a sealed same-uid pid into the root it sits in."""
    from hermes_cli.worktree_sweep import live_process_pids

    pid, _proc, workdir = sealed_child
    _assert_sealed(pid)
    hits = live_process_pids([str(workdir)])
    assert pid in hits.get(str(workdir), []), (
        f"sealed PID {pid} missing from live pids for {workdir}: "
        f"{hits.get(str(workdir), [])[:5]}"
    )


def test_worktree_sweep_ignores_foreign_unreadable_processes(sealed_child):
    """No foreign-uid pid is reported live in a root (regression: without the
    ownership check live_process_pids reported 524 foreign-uid pids as live in
    the repo root, so the sweep never removed anything)."""
    from hermes_cli.worktree_sweep import live_process_pids

    _pid, _proc, _workdir = sealed_child
    missing = "/tmp/definitely-not-a-worktree-root-xyz-t_a0c62274"
    hits = live_process_pids([missing])
    pids = hits.get(missing, [])
    foreign = [p for p in pids if _dir_owner(p) != os.getuid()]
    assert foreign == [], (
        f"foreign-uid pids reported live in {missing}: {foreign[:5]} (of {len(pids)})"
    )
    assert 1 not in pids, "pid 1 (systemd) must never count as live in a worktree root"


def test_unreadable_same_uid_discriminator():
    """process_identity.unreadable_same_uid: True for our own sealed pid shape
    (same-uid dir), False for a foreign-uid pid (pid 1: dir owner 0)."""
    from hermes_cli.process_identity import unreadable_same_uid

    assert unreadable_same_uid(os.getpid()) is True  # ourselves: same uid
    assert unreadable_same_uid(1) is (os.getuid() == 0)  # systemd: foreign unless root