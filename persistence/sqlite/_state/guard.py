"""Live-DB test-isolation guard and the per-process "last init error" record.
Every store holder resolves its path through _ensure_test_isolation
so a pytest-context process (env OR ancestry) can never open a production
state.db; env-based so subprocess children are protected too."""

import os
import sys
import threading
import weakref
from pathlib import Path
from typing import Any, Optional

try:  # Hard dependency, but tolerate scaffold-phase imports before pip install.
    import psutil
except ImportError:  # pragma: no cover - stripped/scaffold installs only
    psutil = None  # type: ignore[assignment]

# Field evidence: pytest fixture rows landed in the production state.db and a
# pytest-spawned child flipped the journal mode under the live WAL writer.

#: Env twin of ``_STATE_DB_GUARD_BYPASS`` for child processes (a module global
#: cannot cross a process boundary, and ancestry arms the guard there).
_STATE_DB_GUARD_BYPASS_ENV = "HERMES_STATE_DB_GUARD_BYPASS"


#: Hermes rebinds ``HOME`` to ``{HERMES_HOME}/home`` for profile/lane workers, so
#: ``expanduser("~")`` stops naming the OS user's home. Deriving the production root
#: from it then yields a PHANTOM path two levels too deep
#: (``~/.hermes/profiles/<lane>/home/.hermes``), which exists nowhere — every
#: deny-list keyed on it matches nothing and the guard silently stops guarding.
#: Recognising that shape is what keeps the real root reachable.
_PROFILE_HOME_DIRNAME = "home"
_PROFILES_DIRNAME = "profiles"
#: Files that prove a directory is a real Hermes home (mirrors
#: ``hermes_constants._HERMES_HOME_MARKERS``; duplicated to keep this module
#: importable with stdlib only — it is imported during pytest collection).
_HERMES_HOME_MARKERS = ("config.yaml", ".env", "state.db")


def _root_for_home(home: Path) -> Path:
    """The Hermes root a given OS home implies."""
    if sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA", "").strip()
        return Path(base) / "hermes" if base else home / "AppData" / "Local" / "hermes"
    return home / ".hermes"


def _looks_like_hermes_root(path: Path) -> bool:
    """True when *path* carries Hermes-home marker files."""
    try:
        return any((path / marker).exists() for marker in _HERMES_HOME_MARKERS)
    except OSError:
        return False


def _root_from_profile_home(candidate: Path) -> Optional[Path]:
    """``<root>/profiles/<name>/home`` -> ``<root>``, else None.

    This is the shape ``HOME`` takes inside a Hermes profile/lane worker. The
    parent chain is only trusted when it actually looks like a Hermes home, so
    an unrelated ``.../profiles/x/home`` directory cannot inject a bogus root.
    """
    parent = candidate.parent          # <root>/profiles/<name>
    if candidate.name != _PROFILE_HOME_DIRNAME or parent.parent.name != _PROFILES_DIRNAME:
        return None
    root = parent.parent.parent        # <root>
    return root if _looks_like_hermes_root(root) else None


def _real_platform_state_roots() -> tuple[Path, ...]:
    """Every REAL production Hermes root this process could be sitting next to.

    Ordered by trust, deduped, most-trusted first. Avoids ``Path.home()`` /
    ``hermes_constants`` (tests monkeypatch ``Path.home`` to a tempdir).

    Sources, in order:

    1. ``HERMES_REAL_HOME`` — Hermes stamps the OS user's home here precisely
       because it rewrites ``HOME``; it is the one signal that survives that.
    2. ``expanduser("~")`` / ``HOME`` — correct for ordinary shells and CI.
    3. The POSIX passwd entry — correct even when ``HOME`` is rebound, and
       independent of the environment entirely.
    4. The root recovered from a profile-home-shaped ``HOME``
       (``<root>/profiles/<lane>/home`` -> ``<root>``).

    Returning a TUPLE rather than one path is deliberate: the callers are
    deny-lists, and under a rebound ``HOME`` there is genuinely more than one
    directory that must stay protected. Guessing a single winner is how the
    lane-worker hole opened.
    """
    homes: list[Path] = []
    roots: list[Path] = []

    def _add(items: list[Path], value: Optional[Path]) -> None:
        if value is None:
            return
        try:
            resolved = value.resolve()
        except OSError:
            return
        if resolved not in items:
            items.append(resolved)

    with_env = os.environ.get("HERMES_REAL_HOME", "").strip()
    if with_env:
        _add(homes, Path(with_env))
    try:
        _add(homes, Path(os.path.expanduser("~")))
    except Exception:
        pass
    if sys.platform != "win32":
        try:
            import pwd  # windows-footgun: ok — POSIX-only module inside try/except

            _add(homes, Path(pwd.getpwuid(os.getuid()).pw_dir))
        except Exception:
            pass

    for home in homes:
        # A profile/lane HOME hides the real root two levels up. Recover it FIRST:
        # the root this home nominally implies is the phantom
        # ``<root>/profiles/<lane>/home/.hermes``, so the recovered one is the
        # only trustworthy answer for that home.
        _add(roots, _root_from_profile_home(home))
        _add(roots, _root_for_home(home))
    # Roots that carry Hermes-home markers are real; keep them ahead of any
    # speculative path so single-root callers get the one that matters.
    return tuple(
        sorted(roots, key=lambda p: 0 if _looks_like_hermes_root(p) else 1)
    )


def _real_platform_state_root() -> Optional[Path]:
    """The single most-trusted REAL Hermes root, or None.

    Kept for callers (and tests) that want one path. Guards must prefer
    :func:`_real_platform_state_roots` — under a rebound ``HOME`` one path is
    not enough.
    """
    roots = _real_platform_state_roots()
    return roots[0] if roots else None


#: Exported by the hermetic conftest alongside the HERMES_HOME redirect. Unlike
#: PYTEST_* it is OURS and inherits by default, so a child carrying it that
#: resolves a production DB is by definition an isolation escape.
# : Env marker exported by the hermetic test conftest at the same moment it : redirects ``HERMES_HOME`` to
# the per-session tmp isolation root. Unlike ``PYTEST_*`` (owned by pytest, and : routinely scrubbed by
# tests that rebuild a child environment), this marker : is OURS: it declares "this process tree is running
# under Hermes test : isolation", and it inherits into subprocess children by default — so a : child that
# received the patched ``HERMES_HOME`` also received the marker, : and a child that resolves a production DB
# while carrying it is, by : definition, an isolation escape (#82770).
_TEST_ISOLATION_MARKER_ENV = "HERMES_TEST_ISOLATION"


def _running_under_pytest() -> bool:
    """True when this process (or a parent test process) is a pytest run."""
    return bool(
        os.environ.get("PYTEST_CURRENT_TEST")
        or os.environ.get("PYTEST_VERSION")
        or os.environ.get(_TEST_ISOLATION_MARKER_ENV)
    )


def _pytest_loaded_in_this_process() -> bool:
    """True when pytest is imported in THIS interpreter.

    Every env-carried signal (``PYTEST_*``, ``HERMES_TEST_ISOLATION``) dies to
    ``@patch.dict(os.environ, {}, clear=True)`` — a common decorator that wipes the
    whole environment for the duration of a test. That single decorator removes the
    ``HERMES_HOME`` redirect and disarms every env-based guard *in the same
    statement*, which is precisely the state in which a test writes to production.
    Measured: 57 uses of ``clear=True`` in ``tests/gateway`` alone, and one of them
    (``test_feishu.py::test_connect_websocket_sets_channel_ua_tag``) drove the
    Feishu adapter's ``_mark_connected`` into the operator's live
    ``gateway_state.json``.

    ``sys.modules`` is not environment state, so it survives that decorator. It is
    an in-process signal only: subprocess children are covered by the env marker and
    the ancestry walk, both of which remain.

    Deliberately NOT folded into ``_running_under_pytest``: that function is the
    documented *env* predicate and is pinned by tests that assert it goes False when
    the environment is scrubbed.
    """
    return "pytest" in sys.modules


#: pytest launcher names, matched against each argv token's *basename* so
#: ``/tmp/pytest-of-dev/...`` paths cannot false-positive.
_PYTEST_LAUNCHER_NAMES = frozenset({"pytest", "py.test", "pytest.exe", "py.test.exe"})
#: The repo's test runner: under its fork server (HERMES_TEST_FORKSERVER) a test
#: process has no ``python -m pytest`` ancestor, only ``python .../run_tests_parallel.py``.
#: It counts only as the script a Python interpreter runs: a prompt or an editor
#: naming the file (``hermes chat -q "fix scripts/run_tests_parallel.py"``) is no test.
_TEST_RUNNER_SCRIPT = "run_tests_parallel.py"

#: Memoised ancestry answer: the tree above us doesn't change; keep the hot path free.
_PYTEST_ANCESTOR: Optional[bool] = None


def _process_looks_like_pytest(proc: Any) -> bool:
    """True when *proc*'s command line is a pytest invocation. Unreadable cmdline
    => not pytest: guessing the other way would refuse production opens."""
    try:
        cmdline = proc.cmdline() or []
    except Exception:
        return False
    names = []
    for arg in cmdline:
        try:
            # Split on both separators on every host so the answer is platform-independent.
            names.append(str(arg).strip('"').strip("'").replace("\\", "/").rsplit("/", 1)[-1].lower())
        except Exception:
            names.append("")
    if any(name in _PYTEST_LAUNCHER_NAMES for name in names):
        return True
    if not names or not names[0].startswith("python"):
        return False
    script = next((name for name in names[1:] if not name.startswith("-")), "")
    return script == _TEST_RUNNER_SCRIPT


def _has_pytest_ancestor() -> bool:
    """True when an ancestor process is a pytest run: a child spawned with a
    rebuilt env loses PYTEST_* and the HERMES_HOME redirect together, ancestry
    survives that. Fails open without psutil / on walk errors.

    ``_running_under_pytest`` reads ``PYTEST_*`` env vars, which a child spawned with a rebuilt environment
    loses at the same moment it loses the ``HERMES_HOME`` redirect: that child aims at the production DB
    *and* disarms the guard in one step (#82770). Ancestry is the one test-context signal that survives an
    env rebuild, so it backs the env check up.
    """
    global _PYTEST_ANCESTOR
    if _PYTEST_ANCESTOR is not None:
        return _PYTEST_ANCESTOR
    found = False
    if psutil is not None:
        try:
            found = any(_process_looks_like_pytest(p) for p in psutil.Process().parents())
        except Exception:
            found = False
    _PYTEST_ANCESTOR = found
    return found


def _in_test_context() -> bool:
    """Test run by in-process import, environment, or ancestry (memoised parts last).

    In-process ``sys.modules`` is checked FIRST because it is the only signal that
    survives ``@patch.dict(os.environ, {}, clear=True)``, which strips the
    ``HERMES_HOME`` redirect and every env-carried guard signal in one statement.
    """
    return _pytest_loaded_in_this_process() or _running_under_pytest() or _has_pytest_ancestor()


def _is_production_state_db(resolved: Path, root: Path) -> bool:
    """*resolved* is ``<root>/state.db`` or ``<root>/profiles/<name>/state.db``;
    deeper scratch paths (repo worktrees) are deliberately NOT matched."""
    if resolved.parent == root:
        return True
    try:
        parts = resolved.relative_to(root).parts
    except ValueError:
        return False
    return len(parts) == 3 and parts[0] == "profiles"


# Test-only store holder registry. Under the hermetic suite every
# successfully opened store holder is added to this WeakSet so the autouse
# teardown in tests/conftest.py (_close_leaked_session_dbs) can close whatever
# a test forgot to close. Dozens of tests open a store directly and never
# close it; each instance holds a writer connection plus pooled readers, and a
# single-process run over tests/hermes_cli/ accumulated 16-25 GB RSS (OOM
# incident 20260816). The per-file runner masks this in CI; the registry fixes
# the class at the source instead of patching ~40 test files.
#
# Population is gated on the isolation marker (exported by tests/conftest.py
# before any test module imports). Production processes never populate it;
# do not "simplify" the gate away. WeakSet membership never pins an instance.
_test_instance_registry: weakref.WeakSet[Any] = weakref.WeakSet()


def _register_test_instance(db: Any) -> None:
    """Track *db* for suite-level teardown closing (test-isolation runs only)."""
    if os.environ.get(_TEST_ISOLATION_MARKER_ENV):
        try:
            _test_instance_registry.add(db)
        except Exception:  # pragma: no cover — registry must never break init
            pass


# Last state.db init error, per-process, as ``_set_last_init_error`` records it;
# ``get_last_init_error`` reads it.
_last_init_error: Optional[str] = None
_last_init_error_lock = threading.Lock()


def _set_last_init_error(msg: Optional[str]) -> None:
    """Record (or clear with None) the most recent init failure. __init__ never
    clears on success: a concurrent open would erase the cause another thread's
    /resume is about to format."""
    global _last_init_error
    with _last_init_error_lock:
        _last_init_error = msg


def get_last_init_error() -> Optional[str]:
    """Most recent state.db init failure (None if none/never attempted)."""
    return _last_init_error
