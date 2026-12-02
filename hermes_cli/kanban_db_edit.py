"""Task field edits and result backfill, including the completion-contract
demotion door (persisted PR contract -> ``local-only`` with an audit event).
"""
from __future__ import annotations

import json
import sqlite3
from typing import Optional


def edit_task(
    conn: sqlite3.Connection, task_id: str, *, title: Optional[str] = None,
    body: Optional[str] = None, priority: Optional[int] = None,
    result: Optional[str] = None, summary: Optional[str] = None,
    metadata: Optional[dict] = None, board: Optional[str] = None,
    completion_contract: Optional[str] = None, actor: Optional[str] = None,
) -> bool:
    """Edit task fields, optionally backfilling a completed task's result.

    ``completion_contract='local-only'`` is the sanctioned demotion door for a
    persisted PR contract whose acceptance gate can never pass (no ``gh`` login
    on the completing host, a repository without required checks): the contract
    is set to ``local-only`` and a ``contract_demoted`` event names the actor.
    Any other value is refused — contracts are declared at creation and only
    ever demoted, never upgraded through edit. Demotion is refused on
    done/archived cards and is a silent no-op on a card that is already
    local-only (or undeclared), so the audit log carries exactly one event per
    actual demotion.
    """
    from hermes_cli.kanban_db import (
        _append_event, _first_line, _synthesize_ended_run, _task_status,
        notify_task_updated, write_txn,
    )

    if completion_contract is not None and completion_contract != "local-only":
        raise ValueError(
            "completion_contract demotion must be 'local-only': contracts are "
            "declared at creation and only ever demoted, never upgraded through edit"
        )
    changed_fields = [
        field for field, value in (("title", title), ("body", body), ("priority", priority))
        if value is not None
    ]
    demoted_from: Optional[str] = None
    with write_txn(conn):
        status = _task_status(conn, task_id)
        if status is None or (result is not None and status != "done"):
            return False
        if completion_contract is not None and status in ("done", "archived"):
            raise ValueError(f"cannot demote completion_contract on a {status} card")
        assignments = []
        params = []
        for field, value in (("title", title), ("body", body), ("priority", priority)):
            if value is not None:
                assignments.append(f"{field} = ?")
                params.append(value)
        if result is not None:
            assignments.append("result = ?")
            params.append(result)
            changed_fields.append("result")
        if completion_contract is not None:
            row = conn.execute(
                "SELECT completion_contract FROM tasks WHERE id = ?", (task_id,)
            ).fetchone()
            current = row["completion_contract"] if row is not None else None
            if current and current != "local-only":
                demoted_from = current
                assignments.append("completion_contract = ?")
                params.append("local-only")
                changed_fields.append("completion_contract")
        if not assignments:
            # A local-only request on a card that already carries no demotable
            # contract is an idempotent success (nothing to demote); an
            # otherwise empty edit stays a False no-op as before.
            return completion_contract is not None
        conn.execute(
            f"UPDATE tasks SET {', '.join(assignments)} WHERE id = ?",
            (*params, task_id),
        )
        if priority is not None:
            _append_event(conn, task_id, "reprioritized", {"priority": priority})
        if demoted_from is not None:
            _append_event(conn, task_id, "contract_demoted", {
                "from": demoted_from, "to": "local-only", "actor": actor,
            })
        if result is None:
            excluded = ("priority", "completion_contract")
            non_priority_fields = [field for field in changed_fields if field not in excluded]
            if non_priority_fields:
                _append_event(conn, task_id, "edited", {"fields": non_priority_fields})
        else:
            handoff_summary = summary if summary is not None else result
            changed_fields.append("summary")
            if metadata is not None:
                changed_fields.append("metadata")
            run = conn.execute(
            """
            SELECT id FROM task_runs
             WHERE task_id = ?
               AND outcome = 'completed'
             ORDER BY COALESCE(ended_at, started_at, 0) DESC, id DESC
             LIMIT 1
            """,
            (task_id,),
        ).fetchone()
            if run is None:
                run_id = _synthesize_ended_run(
                    conn, task_id, outcome="completed", summary=handoff_summary, metadata=metadata,
                )
            else:
                run_id = int(run["id"])
                conn.execute("UPDATE task_runs SET summary = ? WHERE id = ?", (handoff_summary, run_id))
                if metadata is not None:
                    conn.execute(
                        "UPDATE task_runs SET metadata = ? WHERE id = ?",
                        (json.dumps(metadata, ensure_ascii=False), run_id),
                    )
            _append_event(
                conn, task_id, "edited",
                {
                    "fields": ["result", "summary"] + (["metadata"] if metadata is not None else []),
                    "result_len": len(result) if result else 0,
                    "summary": _first_line(handoff_summary, 400) or None,
                },
                run_id=run_id,
            )
    notify_task_updated(conn, task_id, changed_fields, board=board)
    return True
