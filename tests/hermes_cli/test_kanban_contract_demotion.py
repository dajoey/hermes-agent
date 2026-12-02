"""The completion-contract demotion door on ``edit_task``.

A persisted PR contract (OWNER/REPO or exact PR URL) whose acceptance gate can
never pass must not wedge the card forever: ``edit_task`` demotes it to
``local-only`` on a non-terminal card, writes a ``contract_demoted`` event
naming the actor, refuses any upgrade (contracts stay create-time only),
refuses done/archived cards, and a demoted card then completes without PR
acceptance — proven with a ``gh``-less PATH, so any gate invocation would fail
loudly instead of silently passing. ``create_task`` defaults every card to
``local-only`` (``validate_contract`` normalizes the absent declaration), so a
demotion request on a never-declared card is an idempotent no-op success.
"""
import json
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli.kanban_db_connect import connect

OWNER_REPO = "acme/repo"
PR_URL = "https://github.com/acme/repo/pull/7"


@pytest.fixture
def board(tmp_path, monkeypatch):
    """Isolated HERMES_HOME with an empty kanban DB and no ``gh`` on PATH."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    empty_bin = tmp_path / "empty-bin"
    empty_bin.mkdir()
    monkeypatch.setenv("PATH", str(empty_bin))
    kb.init_db()
    with connect() as conn:
        yield conn


def _events(conn, task_id):
    rows = conn.execute(
        "SELECT kind, payload FROM task_events WHERE task_id = ? ORDER BY id", (task_id,),
    ).fetchall()
    return [(row["kind"], json.loads(row["payload"]) if row["payload"] else None) for row in rows]


@pytest.mark.parametrize("contract", [OWNER_REPO, PR_URL])
def test_demotion_succeeds_and_records_event(board, contract):
    tid = kb.create_task(board, title="pr work", completion_contract=contract)
    assert kb.get_task(board, tid).completion_contract == contract

    assert kb.edit_task(board, tid, completion_contract="local-only", actor="generalist") is True

    task = kb.get_task(board, tid)
    assert task.completion_contract == "local-only"
    assert ("contract_demoted", {"from": contract, "to": "local-only", "actor": "generalist"}) \
        in _events(board, tid)


def test_contract_cannot_be_upgraded_via_edit(board):
    tid = kb.create_task(board, title="local work")  # create default: local-only
    with pytest.raises(ValueError):
        kb.edit_task(board, tid, completion_contract=OWNER_REPO)
    assert kb.get_task(board, tid).completion_contract == "local-only"
    assert "contract_demoted" not in [kind for kind, _ in _events(board, tid)]


def test_demotion_refused_on_done_and_archived_cards(board):
    tid = kb.create_task(board, title="pr work", completion_contract=PR_URL)
    assert kb.edit_task(board, tid, completion_contract="local-only", actor="generalist") is True
    assert kb.complete_task(board, tid, result="done", summary="landed locally") is True
    with pytest.raises(ValueError):
        kb.edit_task(board, tid, completion_contract="local-only", actor="generalist")
    assert kb.get_task(board, tid).completion_contract == "local-only"

    archived = kb.create_task(board, title="archived work", completion_contract=PR_URL)
    assert kb.archive_task(board, archived) is True
    with pytest.raises(ValueError):
        kb.edit_task(board, archived, completion_contract="local-only", actor="generalist")
    assert kb.get_task(board, archived).completion_contract == PR_URL


def test_demoted_card_completes_without_pr_acceptance(board):
    tid = kb.create_task(board, title="pr work", completion_contract=PR_URL)
    assert kb.edit_task(board, tid, completion_contract="local-only", actor="generalist") is True
    # PATH has no gh: had the acceptance gate still run, completion would be
    # refused as an infra failure rather than succeeding.
    assert kb.complete_task(board, tid, result="done", summary="landed locally") is True
    assert kb.get_task(board, tid).status == "done"
    assert "pr_acceptance" not in [kind for kind, _ in _events(board, tid)]


def test_demotion_is_idempotent_with_one_event_per_actual_change(board):
    already_local = kb.create_task(board, title="already local")
    assert kb.get_task(board, already_local).completion_contract == "local-only"
    assert kb.edit_task(board, already_local, completion_contract="local-only", actor="a") is True
    assert kb.get_task(board, already_local).completion_contract == "local-only"
    assert "contract_demoted" not in [kind for kind, _ in _events(board, already_local)]

    tid = kb.create_task(board, title="pr work", completion_contract=PR_URL)
    assert kb.edit_task(board, tid, title="renamed", completion_contract="local-only", actor="a") \
        is True
    assert [kind for kind, _ in _events(board, tid)].count("contract_demoted") == 1
    edited = [payload for kind, payload in _events(board, tid)
              if kind == "edited" and payload is not None]
    assert all("completion_contract" not in (payload.get("fields") or []) for payload in edited)

    # A second demotion is a no-op: succeed, change nothing, log nothing.
    assert kb.edit_task(board, tid, completion_contract="local-only", actor="a") is True
    assert [kind for kind, _ in _events(board, tid)].count("contract_demoted") == 1
