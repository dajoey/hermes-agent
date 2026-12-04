"""A claimed card's own ``max_runtime_seconds`` is the run budget its worker session carries.

Without it the worker's session carries no wall-clock budget at all (``agent.run_budget_seconds``
unset), so the one-time 80% wrap-up notice never lands and an implicit provider stale timeout is
never capped by the remaining run (upstream #97968). A worker can then spend its final stretch
inside one in-flight call, the ``pre_tool_call`` board-runtime-budget-guard hook is never spawned,
and the run dies on the dispatcher's time cap with no verdict (card t_9fd39d98).

The budget is the card's declared cap and nobody else's: a card that declares none keeps today's
behavior (no budget), and one card's cap never leaks into another session's policy.
"""
from contextlib import closing
from types import SimpleNamespace

import pytest


def _claimed_card_policy(tmp_path, monkeypatch, **card):
    """Build the session policy of one claimed card, the way the dispatcher's claim builds it."""
    from hermes_cli import kanban_db as kb
    from hermes_cli.kanban_db_connect import connect
    from gateway.session_contract import SessionActor
    monkeypatch.setenv('HERMES_KANBAN_HOME', str(tmp_path))
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    monkeypatch.setenv('HOME', str(tmp_path / 'home'))
    monkeypatch.delenv('HERMES_KANBAN_DB', raising=False)
    monkeypatch.delenv('HERMES_DELEGATED_CHILD', raising=False)
    monkeypatch.setattr('hermes_cli.profiles.resolve_profile_env',
                        lambda name: str(tmp_path) if name == 'default' else str(tmp_path / name))
    workspace = tmp_path / 'workspace'
    workspace.mkdir(exist_ok=True)
    kb.create_board('owned')  # explicit creation; connect() never creates a board
    with closing(connect(board='owned')) as conn:
        task_id = kb.create_task(conn, title='Budget', assignee='default', workspace_kind='dir',
                                 workspace_path=str(workspace), **card)
        kb.recompute_ready(conn)
        task = kb.claim_task(conn, task_id)
    actor = SessionActor('owner', str(tmp_path), frozenset({'session:create'}), 'transport')
    connection = SimpleNamespace(authority=SimpleNamespace(profile_id=str(tmp_path)), actor=actor,
                                 native_owner=True)
    params = dict(board='owned', task_id=task.id, run_id=task.current_run_id, claim_lock=task.claim_lock)
    from gateway.session_kanban import build_kanban_policy
    config = {'model': {'default': 'loop-model', 'provider': 'custom'},
              'platform_toolsets': {'cli': ['terminal', 'file']}}
    policy, _secrets = build_kanban_policy(connection, params, config)
    return policy, task


def test_claimed_card_runs_under_its_own_max_runtime_seconds(tmp_path, monkeypatch):
    policy, task = _claimed_card_policy(tmp_path, monkeypatch, max_runtime_seconds=5400)
    assert task.max_runtime_seconds == 5400
    assert policy.run_budget_seconds == 5400.0


@pytest.mark.parametrize('cap', [900, 7200])
def test_the_budget_is_the_cards_own_number(tmp_path, monkeypatch, cap):
    policy, _task = _claimed_card_policy(tmp_path, monkeypatch, max_runtime_seconds=cap)
    assert policy.run_budget_seconds == float(cap)


def test_card_without_a_runtime_cap_gets_no_run_budget(tmp_path, monkeypatch):
    policy, task = _claimed_card_policy(tmp_path, monkeypatch)
    assert task.max_runtime_seconds is None
    assert policy.run_budget_seconds is None


@pytest.mark.parametrize('raw,expected', [
    (None, None),
    (0, None),
    (-5, None),
    (True, None),          # YAML `true` must not become a 1-second budget
    ('abc', None),
    (float('nan'), None),
    (5400, 5400),
    ('5400', 5400),        # the same reading _worker_terminal_timeout_env gives the same column
])
def test_cap_reading_matches_the_terminal_bound(raw, expected):
    from gateway.session_kanban import kanban_run_budget_seconds
    assert kanban_run_budget_seconds(raw) == expected


def test_one_cards_cap_never_leaks_into_another_session(tmp_path, monkeypatch):
    """The cap is folded into a copy of the config; the caller's config stays untouched."""
    from hermes_cli import kanban_db as kb
    from hermes_cli.kanban_db_connect import connect
    from gateway.session_contract import SessionActor
    monkeypatch.setenv('HERMES_KANBAN_HOME', str(tmp_path))
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    monkeypatch.setenv('HOME', str(tmp_path / 'home'))
    monkeypatch.delenv('HERMES_KANBAN_DB', raising=False)
    monkeypatch.delenv('HERMES_DELEGATED_CHILD', raising=False)
    monkeypatch.setattr('hermes_cli.profiles.resolve_profile_env',
                        lambda name: str(tmp_path) if name == 'default' else str(tmp_path / name))
    workspace = tmp_path / 'workspace'
    workspace.mkdir(exist_ok=True)
    kb.create_board('owned')
    from gateway.session_kanban import build_kanban_policy
    config = {'model': {'default': 'loop-model', 'provider': 'custom'},
              'platform_toolsets': {'cli': ['terminal']}}
    actor = SessionActor('owner', str(tmp_path), frozenset({'session:create'}), 'transport')
    connection = SimpleNamespace(authority=SimpleNamespace(profile_id=str(tmp_path)), actor=actor,
                                 native_owner=True)
    budgets = []
    for cap in (900, 5400):
        with closing(connect(board='owned')) as conn:
            task_id = kb.create_task(conn, title=f'Budget {cap}', assignee='default',
                                     workspace_kind='dir', workspace_path=str(workspace),
                                     max_runtime_seconds=cap)
            kb.recompute_ready(conn)
            task = kb.claim_task(conn, task_id)
        params = dict(board='owned', task_id=task.id, run_id=task.current_run_id,
                      claim_lock=task.claim_lock)
        policy, _secrets = build_kanban_policy(connection, params, config)
        budgets.append(policy.run_budget_seconds)
    assert budgets == [900.0, 5400.0]
    assert 'agent' not in config or 'run_budget_seconds' not in config.get('agent', {})
