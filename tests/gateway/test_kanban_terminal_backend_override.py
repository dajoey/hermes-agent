"""A card can name its own terminal backend; its siblings keep the profile's.

The S4 docker trial (t_b85bb883) showed the backend was only per PROFILE
(``config.yaml terminal.*`` plus ``TERMINAL_ENV`` in the profile ``.env``), so
the moment one card needed to be sandboxed the whole lane — every card of that
profile, review cards included — moved into the container. The trial's lane-wide
switch was reverted for exactly that reason.

These tests pin the per-card override: the card's own session binds the backend
the card names, the sibling card of the same profile keeps the profile's, and a
name that is not a backend fails loudly instead of silently running on the
profile's backend.
"""

import json
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def board(tmp_path, monkeypatch):
    """A disposable board + profile home, as tests/gateway/test_session_kanban.py sets up."""
    from hermes_cli import kanban_db as kb
    monkeypatch.setenv('HERMES_KANBAN_HOME', str(tmp_path))
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    monkeypatch.setenv('HOME', str(tmp_path / 'home'))
    monkeypatch.delenv('HERMES_KANBAN_DB', raising=False)
    monkeypatch.delenv('HERMES_DELEGATED_CHILD', raising=False)
    monkeypatch.setattr('hermes_cli.profiles.resolve_profile_env',
                        lambda name: str(tmp_path) if name == 'default' else str(tmp_path / name))
    (tmp_path / 'home').mkdir(exist_ok=True)
    (tmp_path / 'work').mkdir(exist_ok=True)
    kb.create_board('probe')
    return tmp_path


def _claim(conn, kb, **kwargs):
    import os
    from hermes_cli import kanban_db as _kb
    kwargs.setdefault('workspace_kind', 'dir')
    kwargs.setdefault('workspace_path', str(Path(os.environ['HERMES_KANBAN_HOME']) / 'work'))
    tid = kb.create_task(conn, assignee='default', **kwargs)
    _kb.recompute_ready(conn)
    return _kb.claim_task(conn, tid)


def _connection(home):
    from gateway.session_contract import SessionActor
    actor = SessionActor('owner', str(home), frozenset({'session:create'}), 'transport')
    return SimpleNamespace(authority=SimpleNamespace(profile_id=str(home)), actor=actor, native_owner=True)


def _params(task, board='probe'):
    return dict(board=board, task_id=task.id, run_id=task.current_run_id, claim_lock=task.claim_lock)


def _build(connection, params):
    from gateway.session_kanban import build_kanban_policy
    policy, _secrets = build_kanban_policy(connection, params, {})
    return policy, json.loads(policy.terminal_json)


def test_create_task_stores_the_backend_and_normalises_it(board):
    from hermes_cli import kanban_db as kb
    from hermes_cli.kanban_db_connect import connect
    with closing(connect(board='probe')) as conn:
        typed = kb.create_task(conn, title='pinned', assignee='default', terminal_backend='  Docker ')
        plain = kb.create_task(conn, title='plain', assignee='default')
        assert kb.get_task(conn, typed).terminal_backend == 'docker'
        assert kb.get_task(conn, plain).terminal_backend is None


def test_a_malformed_backend_is_refused_when_the_card_is_filed(board):
    from hermes_cli import kanban_db as kb
    from hermes_cli.kanban_db_connect import connect
    with closing(connect(board='probe')) as conn:
        with pytest.raises(ValueError, match='terminal_backend'):
            kb.create_task(conn, title='bad', assignee='default', terminal_backend='docker sandbox')
        with pytest.raises(ValueError, match='terminal_backend'):
            kb.create_task(conn, title='bad', assignee='default', terminal_backend='Docker--Sandbox')


def test_the_card_backend_is_bound_for_that_card_only(board):
    from hermes_cli import kanban_db as kb
    from hermes_cli.kanban_db_connect import connect
    connection = _connection(board)
    with closing(connect(board='probe')) as conn:
        pinned = _claim(conn, kb, title='needs the sandbox', terminal_backend='docker')
        sibling = _claim(conn, kb, title='needs the host')

    pinned_policy, pinned_terminal = _build(connection, _params(pinned))
    sibling_policy, sibling_terminal = _build(connection, _params(sibling))

    assert pinned_terminal['TERMINAL_ENV'] == 'docker'
    # The sibling card of the SAME profile is untouched: it keeps whatever the
    # profile's own policy says (code defaults here, no config.yaml terminal section).
    assert sibling_terminal.get('TERMINAL_ENV') == 'local'
    assert sibling_policy.terminal_json != pinned_policy.terminal_json
    # Nothing was written to the profile: the pin lives on the card.
    assert not list(Path(board).glob('config.yaml'))
    assert not list(Path(board).glob('**/*.env'))


def test_a_cleared_override_leaves_the_profile_policy_alone(board):
    from hermes_cli import kanban_db as kb
    from hermes_cli.kanban_db_connect import connect
    connection = _connection(board)
    with closing(connect(board='probe')) as conn:
        task = _claim(conn, kb, title='plain')
    _policy, terminal = _build(connection, _params(task))
    assert terminal.get('TERMINAL_ENV') == 'local'


def test_an_unknown_backend_is_refused_at_session_build(board):
    """A typo must fail the card, not silently run it on the profile's backend."""
    from hermes_cli import kanban_db as kb
    from hermes_cli.kanban_db_connect import connect
    from hermes_state_runtime import RuntimeStoreError
    connection = _connection(board)
    with closing(connect(board='probe')) as conn:
        task = _claim(conn, kb, title='typo', terminal_backend='dockerr')
    with pytest.raises(RuntimeStoreError, match='invalid_kanban_terminal_backend'):
        _build(connection, _params(task))


def test_set_terminal_backend_round_trips(board):
    from hermes_cli import kanban_db as kb
    from hermes_cli.kanban_db_connect import connect
    with closing(connect(board='probe')) as conn:
        tid = kb.create_task(conn, title='later', assignee='default')
        assert kb.set_terminal_backend(conn, tid, 'docker') is True
        assert kb.get_task(conn, tid).terminal_backend == 'docker'
        assert kb.set_terminal_backend(conn, tid, None) is True
        assert kb.get_task(conn, tid).terminal_backend is None
        with pytest.raises(ValueError):
            kb.set_terminal_backend(conn, tid, 'not a backend')
