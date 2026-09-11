"""Profile-local durable store for the HermesChat v8 BE9 notes/prompts workspace.

Two lightweight resource kinds — ``note`` and ``prompt`` — share one SQLite table so the
schema, caps, and CRUD helpers stay in exactly one place. Each row is scoped to whichever
profile's ``HERMES_HOME`` is active when a function runs (same per-profile isolation the
cron store and memory tool already rely on): callers MUST invoke these functions inside the
correct ``APIServerAdapter._profile_scope(profile)`` block, mirroring ``/api/memory`` and
``/api/jobs``.

Caps are a documented contract, not a suggestion: ``MAX_TITLE_CHARS`` / ``MAX_BODY_BYTES``
bound one row, and ``MAX_ITEMS_PER_KIND`` bounds how many rows one profile can accumulate —
this is a saved-snippet workspace, not an unbounded data store. Oversized/over-quota writes
raise ``ValueError`` and leave the store untouched.
"""

from __future__ import annotations

import sqlite3
import threading
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

from hermes_constants import get_hermes_home
from hermes_time import now as _hermes_now

# Optional test override, same pattern as cron/notepad.py's NOTEPAD_FILE: production resolves
# the path at transaction time so a temporarily-entered profile scope can't leak rows into (or
# read out of) the wrong profile's store.
WORKSPACE_ITEMS_FILE: Optional[Path] = None

KINDS = ("note", "prompt")
MAX_TITLE_CHARS = 200
MAX_BODY_BYTES = 64 * 1024
MAX_ITEMS_PER_KIND = 500

_lock = threading.RLock()


def _current_store_file() -> Path:
    return WORKSPACE_ITEMS_FILE or (get_hermes_home().resolve() / "workspace_items.db")


def _connect() -> sqlite3.Connection:
    # Late imports: a scheduler daemon that outlives an on-disk upgrade already has the OLD
    # ``hermes_cli.sqlite_util`` cached, so new names must be resolved at call time,
    # not at import time (same guarantee cron/notepad.py carries).
    from hermes_cli.sqlite_util import open_db

    return open_db(
        _current_store_file(), db_label="workspace_items.db",
        synchronous_full=False, initialize=_initialize_schema)


def _initialize_schema(conn: sqlite3.Connection) -> None:
    conn.execute(
        """CREATE TABLE IF NOT EXISTS workspace_items (
             id TEXT PRIMARY KEY,
             kind TEXT NOT NULL,
             title TEXT NOT NULL,
             body TEXT NOT NULL DEFAULT '',
             created_at TEXT NOT NULL,
             updated_at TEXT NOT NULL
           )"""
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_workspace_items_kind ON workspace_items(kind)")


@contextmanager
def _transaction() -> Iterator[sqlite3.Connection]:
    from hermes_cli.sqlite_util import transaction

    with _lock, transaction(_connect()) as conn:
        yield conn


def _check_kind(kind: str) -> None:
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS!r}")


def _validate_fields(title: str, body: str) -> None:
    if not title or not title.strip():
        raise ValueError("title is required")
    if len(title) > MAX_TITLE_CHARS:
        raise ValueError(f"title too long (max {MAX_TITLE_CHARS} characters)")
    if len(body.encode("utf-8")) > MAX_BODY_BYTES:
        raise ValueError(f"body too large (max {MAX_BODY_BYTES} bytes)")


def _row_to_dict(row: sqlite3.Row) -> Dict[str, Any]:
    return dict(row)


def list_items(kind: str) -> List[Dict[str, Any]]:
    """All rows of one kind for the active profile, newest-updated first."""
    _check_kind(kind)
    with _transaction() as conn:
        rows = conn.execute(
            "SELECT * FROM workspace_items WHERE kind=? ORDER BY updated_at DESC",
            (kind,),
        ).fetchall()
    return [_row_to_dict(row) for row in rows]


def get_item(kind: str, item_id: str) -> Optional[Dict[str, Any]]:
    _check_kind(kind)
    with _transaction() as conn:
        row = conn.execute(
            "SELECT * FROM workspace_items WHERE kind=? AND id=?", (kind, str(item_id)),
        ).fetchone()
    return None if row is None else _row_to_dict(row)


def create_item(kind: str, title: str, body: str = "") -> Dict[str, Any]:
    """Insert one row. Raises ValueError on invalid fields or a full per-kind quota."""
    _check_kind(kind)
    title, body = str(title), str(body)
    _validate_fields(title, body)
    now = _hermes_now().isoformat()
    item_id = uuid.uuid4().hex
    with _transaction() as conn:
        count = conn.execute(
            "SELECT COUNT(*) FROM workspace_items WHERE kind=?", (kind,),
        ).fetchone()[0]
        if count >= MAX_ITEMS_PER_KIND:
            raise ValueError(
                f"{kind} quota reached ({MAX_ITEMS_PER_KIND} items); delete one first")
        conn.execute(
            """INSERT INTO workspace_items (id, kind, title, body, created_at, updated_at)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (item_id, kind, title, body, now, now),
        )
    return {
        "id": item_id, "kind": kind, "title": title, "body": body,
        "created_at": now, "updated_at": now,
    }


def update_item(kind: str, item_id: str, updates: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Patch ``title``/``body`` on an existing row. Returns None if the row doesn't exist
    (or belongs to a different kind). Raises ValueError on invalid fields."""
    _check_kind(kind)
    item_id = str(item_id)
    with _transaction() as conn:
        row = conn.execute(
            "SELECT * FROM workspace_items WHERE kind=? AND id=?", (kind, item_id),
        ).fetchone()
        if row is None:
            return None
        current = _row_to_dict(row)
        title = str(updates["title"]) if "title" in updates else current["title"]
        body = str(updates["body"]) if "body" in updates else current["body"]
        _validate_fields(title, body)
        now = _hermes_now().isoformat()
        conn.execute(
            "UPDATE workspace_items SET title=?, body=?, updated_at=? WHERE kind=? AND id=?",
            (title, body, now, kind, item_id),
        )
    current.update(title=title, body=body, updated_at=now)
    return current


def delete_item(kind: str, item_id: str) -> bool:
    _check_kind(kind)
    with _transaction() as conn:
        cur = conn.execute(
            "DELETE FROM workspace_items WHERE kind=? AND id=?", (kind, str(item_id)),
        )
    return cur.rowcount > 0
