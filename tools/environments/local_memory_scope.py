"""Per-call memory ceiling for foreground local terminal commands.

A foreground command runs as a child of the Hermes process, so under a systemd unit it shares
that unit's cgroup. One runaway call then grows until the unit-level ``MemoryMax`` OOM kill,
which takes every session in the unit down with it. Wrapping the call in its own transient
``systemd-run --user --scope`` (the same isolation background commands already get, see
``tools.process_registry``) makes the kernel kill only that call.

Applies on Linux when this process runs under a systemd unit (``INVOCATION_ID``) and
``systemd-run --user --scope`` is usable. The ceiling is ``process_registry._worker_memory_max_bytes()``:
``terminal.local_memory_max_mb`` (env ``TERMINAL_LOCAL_MEMORY_MAX_MB``) can only lower the
built-in bound. ``terminal.local_memory_scope: false`` (env ``TERMINAL_LOCAL_MEMORY_SCOPE=0``)
turns the per-call scope off.
"""

from __future__ import annotations

import logging
import os
import shutil
import sys
import uuid
from typing import NamedTuple, Optional

logger = logging.getLogger(__name__)

_IS_LINUX = sys.platform.startswith("linux")
_OFF_VALUES = frozenset({"0", "false", "no", "off"})
# A scope stopped for exceeding MemoryMax ends its processes with SIGTERM then SIGKILL; bash
# reports that as 143/137, a direct wait as -15/-9.
KILLED_EXIT_CODES = frozenset({-9, -15, 137, 143})


class MemoryScoped(NamedTuple):
    """``argv``/``env`` to spawn; ``ceiling_mb`` is None when the call is not scoped."""

    argv: list[str]
    env: dict
    ceiling_mb: Optional[int]


def scope_enabled() -> bool:
    if not _IS_LINUX or not os.environ.get("INVOCATION_ID"):
        return False
    return os.environ.get("TERMINAL_LOCAL_MEMORY_SCOPE", "").strip().lower() not in _OFF_VALUES


def memory_scoped(argv: list[str], env: dict) -> MemoryScoped:
    """Wrap *argv* in a memory-capped transient scope, or return it unchanged."""
    unscoped = MemoryScoped(argv, env, None)
    if not scope_enabled():
        return unscoped
    # Lazy: tools.process_registry imports this package.
    from tools.process_registry import (
        _systemd_run_user_scope_available, _systemd_scope_argv, _worker_memory_max_bytes,
        systemd_user_bus_env)

    binary = shutil.which("systemd-run")
    if binary is None or not _systemd_run_user_scope_available():
        logger.debug("local terminal command not memory-scoped: systemd-run --user unavailable")
        return unscoped
    ceiling = _worker_memory_max_bytes()
    scoped = _systemd_scope_argv(binary, f"hermes-tool-{uuid.uuid4().hex[:12]}", *argv)
    # Swap would let a runaway call keep growing past the ceiling instead of being stopped by it.
    separator = scoped.index("--")
    scoped[separator:separator] = ["--property", "MemorySwapMax=0"]
    return MemoryScoped(scoped, systemd_user_bus_env(env), ceiling // (1024 * 1024))


def killed_hint(ceiling_mb: int, returncode: int) -> str:
    """Output note for a scoped call that ended on a kill signal: the kill has other causes
    (timeout, user signal), so say what applied rather than claiming the ceiling was hit."""
    return (f"\n[exit {returncode}: killed by a signal. Terminal commands run under a {ceiling_mb} MiB "
            "memory ceiling (terminal.local_memory_max_mb); with no other cause, the command exceeded it.]")
