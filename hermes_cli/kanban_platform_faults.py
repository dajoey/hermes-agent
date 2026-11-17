"""Platform-fault accounting for kanban runs, and the restart claim-pause marker.

A platform fault is a run lost to the host, not to the card: a gateway drain or restart, the
owner refusing the worker's board calls, a worker whose stdin closed under it, or a provider
rejecting a configuration the card never chose. Those runs are booked on ``tasks.platform_faults``
(capped by ``kanban.platform_fault_limit``) instead of the worker retry budget
(``consecutive_failures``), so a card that did nothing wrong is never given up on.

Classification is by pinned signature only (case-insensitive substring) on the run's error text
and on the owner's own ``worker_lost.reason`` / ``attempt_note``. A bare ``managed_worker_failed``
names no cause and classifies nothing. An interrupt exit (130/143, SIGINT/SIGTERM) or an
``owner admission settled interrupted`` is ambiguous on its own: a stop the operator sent to one
worker is the card's failure, so it classifies only inside a restart claim-pause window.

A dead worker whose CURRENT run already carries a ``completed`` / ``review_requested`` event is
settled from that record (``settle_or_book_crash``) instead of being booked as a crash.

The claim-pause marker (``<kanban home>/.kanban_claim_pause.json``) is written by the CLI restart
path before it signals the gateway and removed after the restart; while it is active no
dispatcher claims new work. Removal leaves ``.kanban_claim_pause.last.json`` behind so a worker
killed at the drain bound and reclaimed by the NEW gateway still falls inside the window.

When the CLI itself runs inside the gateway unit's cgroup, systemd's stop kills it mid-restart
and the removal never happens; the restarted gateway then retires the orphaned marker on its
first dispatcher tick (``retire_orphaned_restart_pause``) so the freeze lasts seconds, not
``drain_seconds + PAUSE_MARKER_ORPHAN_SECONDS``.
"""
from __future__ import annotations

import contextlib
import json
import os
import sqlite3
import time
from pathlib import Path
from typing import Any, Mapping, Optional

DEFAULT_PLATFORM_FAULT_LIMIT = 6
DEFAULT_RESTART_DRAIN_SECONDS = 900
# A reclaim this long after the drain bound still belongs to the restart that killed it.
PAUSE_WINDOW_GRACE_SECONDS = 300
# A marker older than its drain bound plus this is an orphan (its CLI died mid-restart).
PAUSE_MARKER_ORPHAN_SECONDS = 1800

_PAUSE_FILE = ".kanban_claim_pause.json"
_LAST_PAUSE_FILE = ".kanban_claim_pause.last.json"

# Pinned against the live board's gave_up/crashed tails (card t_65619f4b, step 1).
PLATFORM_SIGNATURES: tuple[tuple[str, str], ...] = (
    ("runtime_draining", "runtime_draining"),
    ("runtime_retired", "runtime_retired"),
    ("owner_refused", "kanban owner refused"),
    ("worker_eof", "eoferror"),
    ("provider_config_400",
     "this model always engages in thinking and cannot be disabled; please use low, high, or max"),
)
# Ambiguous alone; a platform fault only inside a restart claim-pause window.
WINDOW_SIGNATURES: tuple[tuple[str, str], ...] = (
    ("owner_interrupted", "owner admission settled interrupted"),
)
# A worker fault the dispatcher itself named (the error head, never the worker's quoted output)
# outranks any platform signature in the same text.
WORKER_SIGNATURES: tuple[tuple[str, str], ...] = (
    ("protocol_violation", "protocol violation"),
    ("max_runtime", "> limit"),
)
_WORKER_OUTPUT_SEP = " worker's last output: "
_INTERRUPT_EXIT_CODES = frozenset({130, 143})
_INTERRUPT_SIGNALS = frozenset({2, 15})


def _texts(error_text: Optional[str], event_payload: Optional[Mapping[str, Any]]) -> str:
    payload = event_payload or {}
    lost = payload.get("worker_lost")
    parts = [error_text or "", str(payload.get("attempt_note") or "")]
    if isinstance(lost, Mapping):
        parts.append(str(lost.get("reason") or ""))
    return "\n".join(parts).lower()


def _match(text: str, table: tuple[tuple[str, str], ...]) -> Optional[str]:
    return next((name for name, needle in table if needle in text), None)


def _interrupt_exit(payload: Mapping[str, Any]) -> bool:
    try:
        code = int(payload.get("exit_code"))
    except (TypeError, ValueError):
        return False
    kind = payload.get("exit_kind")
    return (kind == "nonzero_exit" and code in _INTERRUPT_EXIT_CODES) or (
        kind == "signaled" and code in _INTERRUPT_SIGNALS)


def classify_platform_fault(
    error_text: Optional[str], event_payload: Optional[Mapping[str, Any]] = None, *,
    now: Optional[float] = None, home: Optional[Path] = None,
) -> tuple[bool, Optional[str]]:
    """``(is_platform, signature)`` for one lost run; ``(False, None)`` when nothing pinned matches."""
    payload = event_payload or {}
    text = _texts(error_text, payload)
    if _match(text.partition(_WORKER_OUTPUT_SEP)[0], WORKER_SIGNATURES):
        return False, None
    signature = _match(text, PLATFORM_SIGNATURES)
    if payload.get("terminal_provider"):
        # A terminal provider exit is the card's configuration fault, except the pinned 400.
        return (True, signature) if signature == "provider_config_400" else (False, None)
    if signature:
        return True, signature
    windowed = _match(text, WINDOW_SIGNATURES) or ("interrupt_exit" if _interrupt_exit(payload) else None)
    if windowed and in_pause_window(now=now, home=home):
        return True, f"{windowed}_in_restart"
    return False, None


# --- claim-pause marker ------------------------------------------------------------------

def _home(home: Optional[Path]) -> Path:
    if home is not None:
        return Path(home)
    from hermes_cli.kanban_db import kanban_home
    return kanban_home()


def pause_marker_path(home: Optional[Path] = None) -> Path:
    return _home(home) / _PAUSE_FILE


def _read_marker(path: Path) -> Optional[dict]:
    """The marker's payload, ``{}`` when present but unreadable, None when absent."""
    try:
        raw = path.read_text(encoding="utf-8")
        mtime = path.stat().st_mtime
    except FileNotFoundError:
        return None
    except OSError:
        return {}
    try:
        data = json.loads(raw)
    except ValueError:
        data = None
    if not isinstance(data, dict):
        return {"started_at": mtime}
    return data


def _number(value: Any, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def write_claim_pause(reason: str, drain_seconds: int, *, home: Optional[Path] = None) -> dict:
    """Pause new dispatcher claims (every dispatcher reading this kanban home) until removed."""
    marker: dict[str, Any] = {
        "reason": reason, "started_at": int(time.time()), "drain_seconds": int(drain_seconds)}
    # Writer identity lets the restarted gateway tell a CLI that died mid-restart (orphan) from
    # one that survived outside the unit's cgroup and will lift the pause itself.
    proc_start = process_start_time()
    if proc_start is not None:
        marker["writer_pid"] = os.getpid()
        marker["writer_started_at"] = proc_start
    path = pause_marker_path(home)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(marker), encoding="utf-8")
    tmp.replace(path)
    return marker


def process_start_time(pid: Optional[int] = None) -> Optional[float]:
    """Epoch seconds when ``pid`` (default: this process) started, or None when that cannot be
    determined (non-Linux, /proc entry already gone)."""
    try:
        pid = os.getpid() if pid is None else pid
        # Field 22 of /proc/<pid>/stat is the start time in clock ticks; the comm field may
        # contain spaces and parens, so parse from the last ') '.
        fields = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8").rsplit(") ", 1)[1].split()
        ticks = float(fields[19])
        btime = float(next(line for line in Path("/proc/stat").read_text(encoding="utf-8").splitlines()
                           if line.startswith("btime ")).split()[1])
        return btime + ticks / os.sysconf("SC_CLK_TCK")
    except (OSError, ValueError, IndexError, StopIteration):
        return None


def _writer_gone(marker: Mapping[str, Any]) -> bool:
    """True when the marker's writer CLI is provably no longer the process that wrote it
    (its /proc entry is gone, or the pid was reused by a different start time). A marker with
    no recorded writer identity (legacy) defers to the gateway-started check alone."""
    pid = marker.get("writer_pid")
    if not isinstance(pid, int):
        return True
    wrote_at = _number(marker.get("writer_started_at"), -1.0)
    now_start = process_start_time(pid)
    if now_start is None:
        return True  # no /proc entry: the writer is dead
    return wrote_at < 0 or abs(now_start - wrote_at) > 1.0


def retire_orphaned_restart_pause(*, now: Optional[float] = None, home: Optional[Path] = None,
                                  gateway_started_at: Optional[float] = None) -> Optional[dict]:
    """Retire a ``reason=restart`` marker whose restart already completed but whose writer CLI
    died before it could lift the pause (the cgroup-internal restart: the CLI ran inside the
    gateway unit's own cgroup, so systemd's stop killed it mid-restart). Called from the
    dispatcher before each pause check: when the running gateway started AFTER the marker was
    written and the writer CLI is provably gone, the marker moves to the last-pause record
    (``ended_at=now``) so new claims resume immediately while the window stays classifiable.
    Returns the retirement record, or None when nothing was retired — including the two cases
    that must keep pausing: the gateway predates the marker (the CLI may still be mid-drain)
    and the writer CLI is still alive (it lifts the pause itself). An unreadable marker is
    never retired; the fail-safe in :func:`claim_pause_active` is untouched."""
    marker = _read_marker(pause_marker_path(home))
    if marker is None or marker.get("reason") != "restart":
        return None
    now = time.time() if now is None else now
    started = _number(marker.get("started_at"), now)
    if gateway_started_at is None:
        gateway_started_at = process_start_time()
    if gateway_started_at is None or gateway_started_at <= started:
        return None  # the restart has not completed (or cannot be proven)
    if not _writer_gone(marker):
        return None  # the writer CLI survived and will lift the pause itself
    return remove_claim_pause(home=home)


def remove_claim_pause(*, home: Optional[Path] = None) -> Optional[dict]:
    """Lift the pause; the marker is kept as the last-pause record the window check reads."""
    path = pause_marker_path(home)
    marker = _read_marker(path)
    if marker is None:
        return None
    record = {**marker, "ended_at": int(time.time())}
    last = path.with_name(_LAST_PAUSE_FILE)
    with contextlib.suppress(OSError):
        last.write_text(json.dumps(record), encoding="utf-8")
    with contextlib.suppress(FileNotFoundError):
        path.unlink()
    return record


def claim_pause_active(*, now: Optional[float] = None, home: Optional[Path] = None) -> Optional[dict]:
    """The active pause marker, or None. Unreadable is active (fail-safe toward not claiming);
    an orphan older than its drain bound plus ``PAUSE_MARKER_ORPHAN_SECONDS`` is not."""
    marker = _read_marker(pause_marker_path(home))
    if marker is None:
        return None
    now = time.time() if now is None else now
    started = _number(marker.get("started_at"), now)
    drain = _number(marker.get("drain_seconds"), DEFAULT_RESTART_DRAIN_SECONDS)
    if now - started > drain + PAUSE_MARKER_ORPHAN_SECONDS:
        return None
    return marker


def in_pause_window(*, now: Optional[float] = None, home: Optional[Path] = None) -> bool:
    """True when ``now`` falls inside an active pause or the last one's
    ``[started_at, started_at + drain_seconds + PAUSE_WINDOW_GRACE_SECONDS]``."""
    now = time.time() if now is None else now
    if claim_pause_active(now=now, home=home) is not None:
        return True
    last = _read_marker(pause_marker_path(home).with_name(_LAST_PAUSE_FILE))
    if not last:
        return False
    started = _number(last.get("started_at"), -1)
    drain = _number(last.get("drain_seconds"), DEFAULT_RESTART_DRAIN_SECONDS)
    return started >= 0 and started <= now <= started + drain + PAUSE_WINDOW_GRACE_SECONDS


# --- config + drain ----------------------------------------------------------------------

def _positive_setting(kanban_cfg: Optional[Mapping[str, Any]], key: str, default: int) -> int:
    raw = (kanban_cfg or {}).get(key, default)
    try:
        value = int(raw)
    except (TypeError, ValueError):
        return default
    return value if value >= 1 else default


def resolve_platform_fault_limit(kanban_cfg: Optional[Mapping[str, Any]]) -> int:
    return _positive_setting(kanban_cfg, "platform_fault_limit", DEFAULT_PLATFORM_FAULT_LIMIT)


def resolve_restart_drain_seconds(kanban_cfg: Optional[Mapping[str, Any]]) -> int:
    return _positive_setting(kanban_cfg, "restart_drain_seconds", DEFAULT_RESTART_DRAIN_SECONDS)


_DRAIN_POLL_SECONDS = 5.0
_DRAIN_REPORT_EVERY_SECONDS = 30.0


def wait_for_kanban_drain(drain_seconds: float, *, echo=print, sleep=time.sleep) -> list[tuple[str, str]]:
    """Wait until no kanban worker is running or ``drain_seconds`` pass; returns what still runs."""
    started = time.monotonic()
    last_report = started
    running = running_kanban_workers()
    if running:
        echo(f"⏳ kanban claim pause: waiting up to {drain_seconds:.0f}s for {len(running)} running kanban worker(s)...")
    while running and time.monotonic() - started < drain_seconds:
        sleep(_DRAIN_POLL_SECONDS)
        running = running_kanban_workers()
        if running and time.monotonic() - last_report >= _DRAIN_REPORT_EVERY_SECONDS:
            echo(f"⏳ kanban drain: {len(running)} still running after {time.monotonic() - started:.0f}s")
            last_report = time.monotonic()
    waited = time.monotonic() - started
    if running:
        echo(f"⚠ kanban drain bound ({drain_seconds:.0f}s) reached; still running: "
             + ", ".join(tid for _, tid in running))
    else:
        echo(f"✓ kanban drain complete after {waited:.0f}s")
    return running


@contextlib.contextmanager
def restart_claim_pause(kanban_cfg: Optional[Mapping[str, Any]], *, drain: bool, echo=print):
    """The CLI restart's claim-pause: write the marker, wait for kanban workers (``drain``), yield
    for the restart itself, and always lift the pause afterwards."""
    drain_seconds = resolve_restart_drain_seconds(kanban_cfg)
    marker = write_claim_pause("restart", drain_seconds)
    echo(f"⏸ kanban claim pause written (started_at={marker['started_at']}, drain bound {drain_seconds}s)")
    try:
        if drain:
            wait_for_kanban_drain(drain_seconds, echo=echo)
        yield marker
    finally:
        record = remove_claim_pause()
        echo(f"▶ kanban claim pause removed (ended_at={(record or {}).get('ended_at')})")


def running_kanban_workers() -> list[tuple[str, str]]:
    """``(board, task_id)`` for every ``running`` card on every board; read-only, never raises."""
    from hermes_cli import kanban_db as kb
    from hermes_cli.kanban_db_boards import list_boards
    found: list[tuple[str, str]] = []
    try:
        slugs = [b.get("slug") or kb.DEFAULT_BOARD for b in list_boards(include_archived=False)]
    except (OSError, ValueError):
        slugs = [kb.DEFAULT_BOARD]
    for slug in slugs:
        try:
            path = kb.kanban_db_path(board=slug)
            if not path.exists():
                continue
            with contextlib.closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=5)) as conn:
                found += [(slug, r[0]) for r in conn.execute("SELECT id FROM tasks WHERE status='running'")]
        except (sqlite3.Error, OSError, ValueError):
            continue
    return found


# --- settle from the run's own record ----------------------------------------------------

_SETTLE_STATES = {"completed": "done", "review_requested": "review"}


def owner_record_settlement(conn: sqlite3.Connection, task_id: str) -> Optional[tuple[int, str, dict]]:
    """``(run_id, kind, payload)`` of a ``completed``/``review_requested`` event on the task's
    CURRENT run, else None: the worker finished and only the card transition was lost."""
    from hermes_cli import kanban_db as kb
    row = conn.execute(
        "SELECT e.run_id, e.kind, e.payload FROM task_events e JOIN tasks t ON t.current_run_id = e.run_id "
        "WHERE t.id = ? AND e.task_id = t.id AND e.kind IN ('completed', 'review_requested') "
        "ORDER BY e.id DESC LIMIT 1", (task_id,),
    ).fetchone()
    if row is None:
        return None
    return int(row["run_id"]), str(row["kind"]), kb._json_dict(row["payload"])


def _settle_from_owner_record(conn: sqlite3.Connection, task_id: str, settle: tuple[int, str, dict]) -> bool:
    """Move the card where its run's record says it went, through the same transition the worker's
    own call uses; one ``settled_from_owner_record`` event, no ``crashed``/``gave_up``."""
    from hermes_cli import kanban_db as kb
    run_id, kind, payload = settle
    summary = (payload.get("summary") or payload.get("result")
               or f"settled from run {run_id}'s own {kind} record after its worker exited")
    try:
        if kind == "completed":
            ok = kb.complete_task(conn, task_id, result=payload.get("result") or summary, summary=summary,
                                  expected_run_id=run_id)
        else:
            ok = kb.request_review(conn, task_id, summary=summary, expected_run_id=run_id)
    # health: allow BLE001 -- the transition's own refusals (evidence, artifacts) roll it back; the crash is booked instead
    except Exception:
        kb._log.warning("kanban: could not settle %s from run %s's %s record", task_id, run_id, kind, exc_info=True)
        return False
    if ok:
        with kb.write_txn(conn):
            kb._append_event(conn, task_id, "settled_from_owner_record", {
                "from_run_id": run_id, "settled_state": _SETTLE_STATES[kind], "evidence": kind,
            }, run_id=run_id)
    return bool(ok)


def settle_or_book_crash(conn: sqlite3.Connection, task_id: str, pid: int, claimer, dead) -> bool:
    """Settle a dead worker's card from its run's record; True only when that could not be applied
    and the reclaim's own crash booking was written instead (the caller then accounts it). False
    when the card settled, or its claim moved under us (nothing left to book)."""
    if _settle_from_owner_record(conn, task_id, dead.settle):
        return False
    from hermes_cli import kanban_db as kb
    with kb.write_txn(conn):
        dead.event_payload["retry_status"] = retry_status = kb._retry_status_for_run(conn, task_id)
        cur = conn.execute(
            "UPDATE tasks SET status = ?, claim_lock = NULL, claim_expires = NULL, worker_pid = NULL, "
            "worker_started_at = NULL WHERE id = ? AND status = 'running' AND worker_pid = ? AND claim_lock IS ?",
            (retry_status, task_id, pid, claimer),
        )
        if cur.rowcount != 1:
            return False
        run_id = kb._end_run(conn, task_id, outcome="crashed", status="crashed", error=dead.error_text,
                             metadata=dict(dead.event_payload))
        kb._append_event(conn, task_id, "crashed", dead.event_payload, run_id=run_id)
    dead.settle = None
    return True


def platform_cap_trip(conn: sqlite3.Connection, task_id: str) -> bool:
    """True when the newest ``gave_up`` since the last ``unblocked`` is a platform-cap trip, so a
    ``recompute_ready`` caller passing no ``platform_fault_limit`` never lifts a lower cap's block."""
    from hermes_cli import kanban_db as kb
    trip = conn.execute(
        "SELECT payload FROM task_events "
        "WHERE task_id = ? AND kind = 'gave_up' AND id > COALESCE("
        "  (SELECT MAX(id) FROM task_events WHERE task_id = ? AND kind = 'unblocked'), 0) "
        "ORDER BY id DESC LIMIT 1", (task_id, task_id),
    ).fetchone()
    return bool(trip) and kb._json_dict(trip["payload"]).get("limit_source") == "platform"
