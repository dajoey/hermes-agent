"""Domain-expert (SME) skills join a claimed card's forced skills; any resolver fault leaves them unchanged."""
from types import SimpleNamespace


import pytest


@pytest.fixture(autouse=True)
def _sme_on(monkeypatch, tmp_path):
    # conftest turns the hook off for every other test; these tests drive it, with a fake profile skills dir
    monkeypatch.delenv('HERMES_SME_OFF', raising=False)
    home = tmp_path / 'profile-skills'
    for n in ('sme-core', 'sme-security', 'owned', 'ok'):
        (home / 'sme' / n).mkdir(parents=True)
        (home / 'sme' / n / 'SKILL.md').write_text(f'---\nname: {n}\n---\n')
    monkeypatch.setattr('gateway.kanban_sme._profile_skills', lambda assignee: home)
    return home


def _task(skills=None, title='Rotate the leaked credential', body='## Objective\nfix it\n', tid='t_x'):
    return SimpleNamespace(id=tid, title=title, body=body, skills=skills, assignee='linuxops')


def _resolver(tmp_path, code):
    p = tmp_path / 'sme_attach.py'
    p.write_text(code)
    return p


def test_resolver_picks_are_appended_after_card_skills(tmp_path, monkeypatch):
    from gateway import kanban_sme
    seen = {}
    p = _resolver(tmp_path, (
        "def skills_for(title, body='', *, existing=None, card_id=''):\n"
        "    SEEN.update(title=title, body=body, existing=existing, card_id=card_id)\n"
        "    return ['sme-core', 'sme-security', 'owned']\n"
        "SEEN = {}\n"))
    monkeypatch.setenv('HERMES_SME_RESOLVER', str(p))
    out = kanban_sme.with_sme(['owned'], _task(skills=['owned']))
    assert out == ['owned', 'sme-core', 'sme-security']
    mod = kanban_sme._load(str(p))
    seen = mod.SEEN
    assert seen['card_id'] == 't_x' and seen['existing'] == ['owned'] and 'Objective' in seen['body']


def test_explicit_empty_skills_mean_none(tmp_path, monkeypatch):
    from gateway import kanban_sme
    p = _resolver(tmp_path, "def skills_for(*a, **k):\n    return ['sme-core']\n")
    monkeypatch.setenv('HERMES_SME_RESOLVER', str(p))
    assert kanban_sme.with_sme([], _task(skills=[])) == []


def test_none_skills_get_experts(tmp_path, monkeypatch):
    from gateway import kanban_sme
    p = _resolver(tmp_path, "def skills_for(*a, **k):\n    return ['sme-core']\n")
    monkeypatch.setenv('HERMES_SME_RESOLVER', str(p))
    assert kanban_sme.with_sme([], _task(skills=None)) == ['sme-core']


def test_missing_raising_or_bad_resolver_leaves_skills(tmp_path, monkeypatch):
    from gateway import kanban_sme
    monkeypatch.setenv('HERMES_SME_RESOLVER', str(tmp_path / 'absent.py'))
    assert kanban_sme.with_sme(['a'], _task(skills=['a'])) == ['a']
    for code in ("raise RuntimeError('boom')\n",
                 "def skills_for(*a, **k):\n    raise ValueError('x')\n",
                 "def skills_for(*a, **k):\n    return 'sme-core'\n",
                 "def skills_for(*a, **k):\n    return ['ok', 3, '', 'bad,comma']\n"):
        p = _resolver(tmp_path, code)
        monkeypatch.setenv('HERMES_SME_RESOLVER', str(p))
        got = kanban_sme.with_sme(['a'], _task(skills=['a']))
        assert got in (['a'], ['a', 'ok']), (code, got)


def test_kill_env_disables(tmp_path, monkeypatch):
    from gateway import kanban_sme
    p = _resolver(tmp_path, "def skills_for(*a, **k):\n    return ['sme-core']\n")
    monkeypatch.setenv('HERMES_SME_RESOLVER', str(p))
    monkeypatch.setenv('HERMES_SME_OFF', '1')
    assert kanban_sme.with_sme(['a'], _task(skills=['a'])) == ['a']


def test_session_kanban_calls_with_sme():
    from pathlib import Path
    src = (Path(__file__).resolve().parents[2] / 'gateway' / 'session_kanban.py').read_text()
    assert 'kanban_sme.with_sme(skills, task, review=review_run)' in src


def test_picks_the_profile_cannot_see_are_dropped(tmp_path, monkeypatch, _sme_on):
    from gateway import kanban_sme
    p = _resolver(tmp_path, "def skills_for(*a, **k):\n    return ['sme-core', 'sme-desktop']\n")
    monkeypatch.setenv('HERMES_SME_RESOLVER', str(p))
    assert kanban_sme.with_sme(['a'], _task(skills=['a'])) == ['a', 'sme-core']
    empty = tmp_path / 'private-skills'
    empty.mkdir()
    monkeypatch.setattr('gateway.kanban_sme._profile_skills', lambda assignee: empty)
    assert kanban_sme.with_sme(['a'], _task(skills=['a'])) == ['a']


def test_review_runs_get_no_experts(tmp_path, monkeypatch):
    from gateway import kanban_sme
    p = _resolver(tmp_path, "def skills_for(*a, **k):\n    return ['sme-core']\n")
    monkeypatch.setenv('HERMES_SME_RESOLVER', str(p))
    assert kanban_sme.with_sme(['sdlc-review'], _task(), review=True) == ['sdlc-review']


def test_conftest_keeps_the_hook_off_elsewhere():
    from pathlib import Path
    src = (Path(__file__).resolve().parents[1] / 'conftest.py').read_text()
    assert 'os.environ["HERMES_SME_OFF"] = "1"' in src


def test_card_without_skills_passes_none_not_empty(tmp_path, monkeypatch):
    # the resolver's contract: existing=[] means the card asked for no extras; None means defaults
    from gateway import kanban_sme
    p = _resolver(tmp_path, (
        "def skills_for(title, body='', *, existing=None, card_id=''):\n"
        "    if existing is not None and len(existing) == 0:\n"
        "        return []\n"
        "    return ['sme-core']\n"))
    monkeypatch.setenv('HERMES_SME_RESOLVER', str(p))
    assert kanban_sme.with_sme([], _task(skills=None)) == ['sme-core']
