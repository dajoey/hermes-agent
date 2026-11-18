"""Local fork: domain-expert (SME) skills for a claimed Kanban card.

The fleet keeps its experts and their picking rule outside this repo, in ~/ops (sme_attach.py, sme/registry.json,
sme/skills/, reached by the skill loader through ~/.hermes/skills/sme). At each claim session_kanban.py passes the
card's forced skills through with_sme(); the resolver's picks are appended. The resolver file is loaded by path and
re-loaded when it changes, so the fleet can edit it without a gateway restart.

Fail open: a missing, raising or malformed resolver leaves the skills exactly as they were. An explicit empty
skills list on the card means none; a review run gets none (sdlc-review alone governs a reviewer). A pick is kept
only when the claiming profile's own skills dir has it (<profile home>/skills/sme/<name>/SKILL.md): profiles with a
private skills dir cannot see the fleet experts, and a forced skill nobody can load would fail the run. HERMES_SME_OFF=1 disables; HERMES_SME_RESOLVER overrides the path
(default ~/ops/sme_attach.py).
"""
import importlib.util
import logging
import os
import re
import threading
from pathlib import Path

logger = logging.getLogger(__name__)
_NAME = re.compile(r'[a-z0-9][a-z0-9-]{1,60}')
_LOCK = threading.Lock()
_CACHE = {}


def _path():
    return os.environ.get('HERMES_SME_RESOLVER') or str(Path.home() / 'ops' / 'sme_attach.py')


def _load(path):
    st = os.stat(path)
    key = (path, st.st_mtime_ns, st.st_size)
    with _LOCK:
        mod = _CACHE.get(path)
        if mod is not None and mod[0] == key:
            return mod[1]
        spec = importlib.util.spec_from_file_location('fleet_sme_attach', path)
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        _CACHE[path] = (key, m)
        return m


def _profile_skills(assignee):
    from hermes_cli.profiles import resolve_profile_env
    return Path(resolve_profile_env(assignee)) / 'skills'


def with_sme(skills, task, *, review=False, skills_home=None):
    """The card's forced skills plus the fleet's expert picks (never raises)."""
    base = list(skills or ())
    try:
        if os.environ.get('HERMES_SME_OFF') == '1' or review:
            return base
        if task.skills is not None and len(task.skills) == 0:
            return base
        home = Path(skills_home) if skills_home is not None else _profile_skills(task.assignee)
        path = _path()
        if not os.path.isfile(path):
            return base
        picks = _load(path).skills_for(task.title or '', task.body or '', existing=None if task.skills is None else list(task.skills),
                                       card_id=task.id)
        if not isinstance(picks, list):
            return base
        keep = [p for p in picks if isinstance(p, str) and _NAME.fullmatch(p)
                and (home / 'sme' / p / 'SKILL.md').is_file()]
        return list(dict.fromkeys([*base, *keep]))
    except Exception:  # an expert is advice; never fail a claim over it
        logger.warning('kanban_sme: resolver failed for %s', getattr(task, 'id', '?'), exc_info=True)
        return base
