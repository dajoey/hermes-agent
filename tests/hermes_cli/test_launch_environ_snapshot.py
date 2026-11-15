"""``_launch_environ`` under the env-loader seal (t_a0c62274 round 3).

The env-loader seal (``prctl(PR_SET_DUMPABLE, 0)``) makes ``/proc/self/environ``
unreadable to the sealed process ITSELF, which would leave
``resource_limits.apply_malloc_arena_max()`` unable to tell what glibc read at exec —
and silently skipping the operator's arena cap whenever the setting comes only from
the profile ``.env``. The seal therefore snapshots the block before the prctl
(``snapshot_launch_environ``) and ``_launch_environ()`` prefers that snapshot.

These tests run the snapshot logic in a subprocess: the hermetic pytest process
itself runs ``load_hermes_dotenv`` during conftest imports and ends up sealed
(dumpable=0), so its own /proc/self/environ state is not stable test scaffolding.
"""
from __future__ import annotations

import builtins
import json
import subprocess
import sys
from pathlib import Path

import pytest

from hermes_cli import resource_limits

_REPO = Path(__file__).resolve().parents[2]

_SNAPSHOT_CHILD = """\
import ctypes, json, os, sys
sys.path.insert(0, sys.argv[1])
# Seat independence: worker seats are sealed via LD_PRELOAD heredity (dumpable=0
# survives exec); start unsealed like a user-launched process.
ctypes.CDLL(None, use_errno=True).prctl(4, 1, 0, 0, 0)  # PR_SET_DUMPABLE -> 1
from hermes_cli import resource_limits

exec_raw = open("/proc/self/environ", "rb").read()
exec_env = {}
for entry in exec_raw.split(b"\\0"):
    if entry:
        name, sep, value = os.fsdecode(entry).partition("=")
        if sep:
            exec_env[name] = value

ok = resource_limits.snapshot_launch_environ()
snap = resource_limits._LAUNCH_ENVIRON_SNAPSHOT
result = {"ok": ok, "matches_exec_env": snap == exec_env,
          "exec_env_names": len(exec_env)}
# Idempotent: a later call must not overwrite the first read.
resource_limits._LAUNCH_ENVIRON_SNAPSHOT = {"SENTINEL": "1"}
result["idempotent"] = (resource_limits.snapshot_launch_environ() is True
                        and resource_limits._LAUNCH_ENVIRON_SNAPSHOT == {"SENTINEL": "1"})
print(json.dumps(result))
"""


@pytest.fixture(autouse=True)
def _clean_snapshot():
    saved = resource_limits._LAUNCH_ENVIRON_SNAPSHOT
    resource_limits._LAUNCH_ENVIRON_SNAPSHOT = None
    yield
    resource_limits._LAUNCH_ENVIRON_SNAPSHOT = saved


def _run_snapshot_child() -> dict:
    out = subprocess.run(
        [sys.executable, "-c", _SNAPSHOT_CHILD, str(_REPO)],
        check=False, capture_output=True, text=True, timeout=120,
    )
    assert out.returncode == 0, f"child failed: {out.stderr[-3000:]}"
    return json.loads(out.stdout.strip().splitlines()[-1])


def test_snapshot_launch_environ_captures_exec_env():
    """The snapshot is a faithful copy of the exec-time environment, taken once."""
    result = _run_snapshot_child()
    assert result["ok"] is True, result
    assert result["matches_exec_env"] is True, result
    assert result["exec_env_names"] > 0, result
    assert result["idempotent"] is True, result


def test_launch_environ_prefers_snapshot_over_live_read(monkeypatch):
    """With a snapshot present, the live /proc read is not consulted at all."""
    resource_limits._LAUNCH_ENVIRON_SNAPSHOT = {"MALLOC_ARENA_MAX": "16", "HOME": "/x"}
    real_open = builtins.open

    def refuse(path, *a, **kw):
        if "environ" in str(path):
            raise PermissionError(13, "sealed")
        return real_open(path, *a, **kw)

    monkeypatch.setattr(builtins, "open", refuse)
    assert resource_limits._launch_environ() == {"MALLOC_ARENA_MAX": "16", "HOME": "/x"}


def test_launch_environ_without_snapshot_keeps_none_on_eacces(monkeypatch):
    """No snapshot + unreadable environ (e.g. pre-sealed by an earlier mechanism) → None.

    This is the pre-seal semantics: the caller treats None as "glibc already applied the
    current setting". The snapshot path must not change it when no snapshot exists.
    """
    assert resource_limits._LAUNCH_ENVIRON_SNAPSHOT is None
    real_open = builtins.open

    def refuse(path, *a, **kw):
        if "environ" in str(path):
            raise PermissionError(13, "sealed")
        return real_open(path, *a, **kw)

    monkeypatch.setattr(builtins, "open", refuse)
    assert resource_limits._launch_environ() is None


def test_snapshot_launch_environ_never_raises(monkeypatch):
    """A read failure leaves the snapshot unset and returns False (seal still proceeds)."""
    real_open = builtins.open

    def refuse(path, *a, **kw):
        if "environ" in str(path):
            raise PermissionError(13, "sealed")
        return real_open(path, *a, **kw)

    monkeypatch.setattr(builtins, "open", refuse)
    assert resource_limits.snapshot_launch_environ() is False
    assert resource_limits._LAUNCH_ENVIRON_SNAPSHOT is None