"""Real-home guards are exercised against disposable protected roots only."""
from __future__ import annotations

import io
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys
import textwrap

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def protected_home(tmp_path, monkeypatch):
    from tests import conftest

    root = tmp_path / "protected"
    root.mkdir()
    (root / "file.txt").write_text("unchanged", encoding="utf-8")
    (root / "empty").mkdir()
    monkeypatch.setattr(conftest, "_REAL_HERMES_ROOT_CANDIDATES", [root])
    yield root
    # Restore access before tmp_path/pytest cleanup even when an assertion fails.
    monkeypatch.setattr(conftest, "_REAL_HERMES_ROOT_CANDIDATES", [])


def _open_close(path):
    with open(path, encoding="utf-8"):
        pass


def _io_open_close(path):
    # io.open is a separate guarded entry point from builtins.open (HomeIOGuard wraps both);
    # bare `open` would only re-exercise the builtin-open case above.
    with io.open(path, encoding="utf-8"):  # noqa: UP020 — exercise io.open separately
        pass


def _os_open_close(path):
    descriptor = os.open(path, os.O_RDONLY)
    os.close(descriptor)


_OPERATIONS = {
    "builtin-open": _open_close,
    "io-open": _io_open_close,
    "os-open": _os_open_close,
    "read-text": lambda path: path.read_text(encoding="utf-8"),
    "write-text": lambda path: path.write_text("changed", encoding="utf-8"),
    "read-bytes": lambda path: path.read_bytes(),
    "write-bytes": lambda path: path.write_bytes(b"changed"),
    "stat": lambda path: path.stat(),
    "lstat": lambda path: path.lstat(),
    "unlink": lambda path: path.unlink(),
    "remove": lambda path: os.remove(path),
    "rename-out": lambda path: path.rename(path.parent.parent / "moved.txt"),
    "replace-out": lambda path: path.replace(path.parent.parent / "replaced.txt"),
    "mkdir": lambda path: (path.parent / "new").mkdir(),
    "makedirs": lambda path: os.makedirs(path.parent / "deep" / "child"),
    "rmdir": lambda path: (path.parent / "empty").rmdir(),
    "rmtree": lambda path: shutil.rmtree(path.parent),
    "listdir": lambda path: os.listdir(path.parent),
    "scandir": lambda path: list(os.scandir(path.parent)),
    "sqlite": lambda path: sqlite3.connect(path.parent / "state.db").close(),
}


@pytest.mark.parametrize("operation", _OPERATIONS, ids=_OPERATIONS)
def test_io_guard_denies_protected_roots_before_mutation(protected_home, operation):
    with pytest.raises((AssertionError, pytest.fail.Exception), match="REAL hermes home"):
        _OPERATIONS[operation](protected_home / "file.txt")


def test_rename_cannot_overwrite_a_protected_destination(protected_home, tmp_path):
    source = tmp_path / "source.txt"
    source.write_text("external", encoding="utf-8")
    with pytest.raises((AssertionError, pytest.fail.Exception), match="REAL hermes home"):
        source.replace(protected_home / "file.txt")
    assert source.read_text(encoding="utf-8") == "external"


def test_installed_desktop_app_can_be_read_but_never_changed(tmp_path, monkeypatch):
    from tests import conftest

    app = tmp_path / "Applications" / "Hermes.app"
    (app / "Contents").mkdir(parents=True)
    plist = app / "Contents" / "Info.plist"
    plist.write_text("unchanged", encoding="utf-8")
    replacement = tmp_path / "Hermes.app.new"
    replacement.mkdir()
    changes = [lambda: shutil.rmtree(app), plist.unlink, lambda: replacement.replace(app),
               lambda: plist.write_text("clobbered", encoding="utf-8")]
    try:  # Windows without Developer Mode cannot create symlinks
        (tmp_path / "linked").symlink_to(app.parent, target_is_directory=True)
        changes.append(lambda: shutil.rmtree(tmp_path / "linked" / "Hermes.app"))
    except OSError:
        pass
    monkeypatch.setattr(conftest, "_REAL_INSTALLED_GUI_APPS", [os.path.normcase(os.path.realpath(app))])
    assert plist.read_text(encoding="utf-8") == "unchanged"
    for change in changes:
        with pytest.raises(pytest.fail.Exception, match="REAL installed Hermes desktop app"):
            change()
    assert plist.read_text(encoding="utf-8") == "unchanged"


def test_unprotected_paths_and_open_descriptors_still_work(protected_home, tmp_path):
    target = tmp_path / "allowed" / "file.txt"
    target.parent.mkdir()
    target.write_text("ok", encoding="utf-8")
    assert target.read_text(encoding="utf-8") == "ok"
    fd = os.open(target, os.O_RDONLY)
    with os.fdopen(fd, "r", encoding="utf-8") as stream:
        assert stream.read() == "ok"
    moved = target.replace(target.with_name("moved.txt"))
    assert list(moved.parent.iterdir()) == [moved]
    moved.unlink()
    moved.parent.rmdir()
    connection = sqlite3.connect(tmp_path / "allowed.db")
    connection.close()


@pytest.mark.allow_real_home_io
def test_explicit_opt_out_allows_only_the_disposable_canary(protected_home):
    target = protected_home / "file.txt"
    target.write_text("opted out", encoding="utf-8")
    assert target.read_text(encoding="utf-8") == "opted out"


def test_close_keeps_a_reused_descriptors_new_owner(tmp_path, monkeypatch):
    from tests.home_io_guard import HomeIOGuard

    first, second = tmp_path / "first", tmp_path / "second"
    first.touch()
    second.touch()
    original_close = os.close
    reopened = []

    def close_and_reopen(fd):
        original_close(fd)
        reopened.append(os.open(second, os.O_RDONLY))

    guard = HomeIOGuard(list)
    try:
        with monkeypatch.context() as patcher:
            patcher.setattr(os, "close", close_and_reopen)
            guard.install(patcher)
            fd = os.open(first, os.O_RDONLY)
            os.close(fd)
            assert reopened == [fd], "the test must exercise descriptor reuse"
            assert guard.directories[fd] == second
    finally:
        for fd in reopened:
            original_close(fd)


def test_path_metadata_exemption_tracks_path_changes(protected_home, monkeypatch):
    from tests.home_io_guard import HomeIOGuard

    target = protected_home / "file.txt"
    guard = HomeIOGuard(lambda: [protected_home])
    monkeypatch.setenv("PATH", str(protected_home))
    guard.check(target, metadata=True)  # executable lookup, not a state read
    monkeypatch.setenv("PATH", str(protected_home.parent))
    with pytest.raises(AssertionError, match="REAL hermes home"):
        guard.check(target, metadata=True)


def test_relative_path_metadata_exemption_tracks_working_directory(protected_home, tmp_path, monkeypatch):
    from tests.home_io_guard import HomeIOGuard

    target = protected_home / "file.txt"
    guard = HomeIOGuard(lambda: [protected_home])
    other = tmp_path / "other"
    other.mkdir()
    (other / "nested").mkdir()
    monkeypatch.setenv("PATH", "../protected")
    monkeypatch.chdir(other)
    guard.check(target, metadata=True)
    monkeypatch.chdir(other / "nested")
    with pytest.raises(AssertionError, match="REAL hermes home"):
        guard.check(target, metadata=True)


def test_resolving_a_path_entry_under_the_home_is_command_lookup(protected_home, monkeypatch):
    """Command resolution realpath()s a PATH entry under the home (``~/.hermes/tools/<tool>``)
    to tell Hermes-managed bin dirs apart; that lstats the entry and each of its ancestors."""
    from tests.home_io_guard import HomeIOGuard

    entry = protected_home / "tools" / "npm" / "bin"
    guard = HomeIOGuard(lambda: [protected_home])
    monkeypatch.setenv("PATH", str(entry))
    guard.check(entry, metadata=True)
    guard.check(entry.parent, metadata=True)
    with pytest.raises(AssertionError, match="REAL hermes home"):
        guard.check(protected_home / "tools" / "other", metadata=True)
    with pytest.raises(AssertionError, match="REAL hermes home"):
        guard.check(entry.parent, metadata=False)


def test_path_entry_directory_metadata_exemption(protected_home, monkeypatch):
    """Probing the PATH entry directory itself (e.g. os.path.isdir during binary
    resolution) is permitted for metadata checks when the directory is on PATH."""
    from tests.home_io_guard import HomeIOGuard

    bin_dir = protected_home / "installs" / "venv" / "bin"
    guard = HomeIOGuard(lambda: [protected_home])
    monkeypatch.setenv("PATH", str(bin_dir))
    guard.check(bin_dir, metadata=True)  # PATH directory probe permitted for metadata
    # But non-metadata (file content read/write) or non-PATH directories still fail
    with pytest.raises(AssertionError, match="REAL hermes home"):
        guard.check(bin_dir, metadata=False)
    monkeypatch.setenv("PATH", str(protected_home.parent))
    with pytest.raises(AssertionError, match="REAL hermes home"):
        guard.check(bin_dir, metadata=True)



def test_checkout_inside_a_guarded_root_is_not_hermes_state():
    """The default install checks the repo out INSIDE the home (install.sh:
    INSTALL_DIR=$HERMES_HOME/hermes-agent): the checkout, its .venv and test
    data are exempt even when the guarded root contains them; siblings under
    that root are still refused."""
    from tests.home_io_guard import HomeIOGuard

    guard = HomeIOGuard(lambda: [PROJECT_ROOT.parent])
    guard.check(PROJECT_ROOT / "tests" / "home_io_guard.py")
    guard.check(PROJECT_ROOT / ".venv" / "bin" / "python", metadata=True)
    with pytest.raises(AssertionError, match="REAL hermes home"):
        guard.check(PROJECT_ROOT.parent / "config.yaml")


@pytest.mark.parametrize("kind", ["environments", "test-environment"])
def test_pm_generation_dir_around_the_running_venv_is_the_interpreter(tmp_path, kind):
    """scripts/run_tests.sh runs ``<home>/installs/<key>/<kind>/<gen>/venv`` with HOME pointed at the
    run's fake home, so that venv sits under the guarded root. `hermes update` probes
    ``<venv>/../hermes_cli/main.py`` (update_owning_install) and must not trip the guard."""
    from tests.home_io_guard import _pm_generation_dirs

    generation = tmp_path / ".hermes" / "installs" / "0123456789abcdef" / kind / "gen-1"
    venv = generation / "venv"
    venv.mkdir(parents=True)
    assert _pm_generation_dirs([venv]) == {generation.resolve()}
    # Only a generation venv: a checkout's .venv or a venv elsewhere adds nothing new.
    assert _pm_generation_dirs([tmp_path / "checkout" / ".venv", tmp_path / "other" / "venv"]) == set()


def test_manifest_metadata_probe_beside_checkout_is_exempt():
    """PM environment discovery (payload_venv, store_root) probes for a sealed payload's
    manifest.json beside the project root; in an in-home default install that probe stats
    <HERMES_HOME>/manifest.json for metadata, which reads no Hermes state."""
    from tests.home_io_guard import HomeIOGuard

    guard = HomeIOGuard(lambda: [PROJECT_ROOT.parent])
    guard.check(PROJECT_ROOT.parent / "manifest.json", metadata=True)
    # But non-metadata or other sibling files still fail
    with pytest.raises(AssertionError, match="REAL hermes home"):
        guard.check(PROJECT_ROOT.parent / "manifest.json", metadata=False)
    with pytest.raises(AssertionError, match="REAL hermes home"):
        guard.check(PROJECT_ROOT.parent / "config.yaml", metadata=True)



def test_home_marker_discovery_probe_is_exempt_but_other_access_is_not(protected_home):
    """SessionDB isolation discovery (hermes_state_guard._looks_like_hermes_root) stats
    <candidate home>/config.yaml; on a host with a real home that must not trip the guard,
    while a direct stat or read of the same file, or any other file, still must."""
    import persistence.sqlite._state.guard as hermes_state_guard

    marker = protected_home / "config.yaml"
    # No marker exists in the disposable root (the guard forbids creating one): the probe
    # must still run without tripping the guard.
    assert hermes_state_guard._looks_like_hermes_root(protected_home) is False
    for access in (marker.stat, marker.read_text, marker.exists,
                   (protected_home / "file.txt").stat, (protected_home / "other.yaml").exists):
        with pytest.raises(AssertionError, match="REAL hermes home"):
            access()


def test_interrupted_update_marker_probe_is_exempt_but_other_access_is_not(protected_home, tmp_path):
    """hermes_cli._early_recovery.restore_interrupted_pull (import time, via
    hermes_bootstrap._settle_interrupted_update) existence-probes <git-dir>/hermes-update-pull
    and <checkout>/.hermes-update-zip-swap. On this host a throwaway checkout lives outside the
    real home while its linked git dir sits inside it, so those marker stats must not trip the
    guard; a direct stat or read of the same markers, or any other file in the home, still must."""
    from hermes_cli import _early_recovery

    checkout = tmp_path / "checkout"
    checkout.mkdir()
    # Throwaway-checkout shape: the checkout lives outside the guarded home, its linked git
    # dir inside it. Nothing is created inside the home — the probe only stats the marker.
    (checkout / ".git").write_text(f"gitdir: {protected_home / 'wt-git'}\n", encoding="utf-8")
    # Nothing to repair: the fast path stats both markers through the exemption and returns.
    assert _early_recovery.restore_interrupted_pull(checkout) is False
    for access in ((protected_home / "wt-git" / "hermes-update-pull").stat,
                   (protected_home / "wt-git" / "hermes-update-pull").read_text,
                   (protected_home / ".hermes-update-zip-swap").exists,
                   (protected_home / "file.txt").stat):
        with pytest.raises(AssertionError, match="REAL hermes home"):
            access()


def test_payload_manifest_probe_is_exempt_but_other_access_is_not(protected_home):
    """pm.environments._payload_manifest (import time, via the pm dependency bootstrap)
    reads <checkout>/../manifest.json to decide whether the checkout ships as a sealed
    payload. On a default install the checkout lives inside the home, so beside-the-
    checkout is the real home's own manifest.json; the probe reads no Hermes state (and
    a manifest that does not name the checkout is discarded), so it must not trip the
    guard; a direct read of the same path, or any other file in the home, still must."""
    from pm.environments import _payload_manifest

    from tests import home_io_guard

    checkout = Path(home_io_guard.__file__).resolve().parent.parent
    # Every install asks: in-home this reads <home>/manifest.json through the exemption,
    # elsewhere it reads a path outside the guarded home. Missing/mistyped -> not a payload.
    assert _payload_manifest(checkout.parent / "payload-tree") is None
    for access in ((protected_home / "manifest.json").read_text,
                   (protected_home / "manifest.json").open,
                   (protected_home / "facts.json").read_text):
        with pytest.raises(AssertionError, match="REAL hermes home"):
            access()


def test_owner_discovery_install_facts_probe_is_exempt_but_other_access_is_not(protected_home):
    """pm.environments.owning_home_root (PM dependency-state discovery, reached from the
    shell tool's env resolution on every command) resolves the checkout path it is handed
    and existence-probes <candidate home>/installs/<install-key>/facts.json per candidate
    root. On a default install the checkout lives inside its home (install.sh:
    INSTALL_DIR=$HERMES_HOME/hermes-agent), so that resolution and probe run against the
    guarded REAL home: before the owner-discovery exemption the first such stat tripped
    the guard (14 test_file_write_safety failures at the 2026-10-18 tip) — the regression
    pinned here. The end-to-end call below hands the discovery a synthetic checkout path
    under the disposable protected root, under an installs/ segment so every path the call
    resolves and probes lies inside the guarded root, and it must complete (fresh-install
    shape: no owner state exists there, so it finds nothing); a direct stat or read of the
    same files, or any other file in the home, still must trip."""
    from pm.environments import owning_home_root

    # End to end inside the guarded root: resolving the checkout path and the per-candidate
    # installs/<key>/facts.json probe are metadata stats under an installs/ segment of the
    # guarded root. Before the exemption the first of them refused and this call raised;
    # with it the discovery runs to completion and, finding no owner state, returns None.
    assert owning_home_root(protected_home / "installs" / "k" / "hermes-agent") is None
    # Direct access to an install-state file (or anything else in a home) still fails: only
    # the discovery call tree's metadata stats and registry read are exempt. Nothing is
    # created inside the home — the guard forbids it, and the refusal is lexical.
    for access in ((protected_home / "installs" / "k" / "facts.json").exists,
                   (protected_home / "installs" / "k" / "facts.json").read_text,
                   (protected_home / "installs" / "k").mkdir,
                   (protected_home / "config.yaml").stat,
                   (protected_home / "file.txt").stat):
        with pytest.raises(AssertionError, match="REAL hermes home"):
            access()


def test_hermes_exported_scratch_tmp_is_not_the_test_temp_root(tmp_path):
    """A Hermes-launched shell hands pytest TMPDIR=<home>/cache/scratch (tagged by
    HERMES_SCRATCH_DIR). With that home guarded, honoring it would put the session
    sandbox, basetemp and every tempfile default inside the guarded root; the
    conftest must drop Hermes' own export before anything allocates temp space."""
    home = tmp_path / "home"
    scratch = home / "cache" / "scratch"
    scratch.mkdir(parents=True)
    probe = tmp_path / "test_probe.py"
    probe.write_text(textwrap.dedent(f"""
        import tempfile
        from pathlib import Path

        def test_temp_root_is_outside_the_honored_home():
            home = Path({str(home)!r}).resolve()
            assert not Path(tempfile.gettempdir()).resolve().is_relative_to(home)
            with tempfile.TemporaryDirectory() as made:
                assert not Path(made).resolve().is_relative_to(home)
        """), encoding="utf-8")
    env = {k: v for k, v in os.environ.items()
           if k not in ("TMPDIR", "TMP", "TEMP", "HERMES_SCRATCH_DIR", "HERMES_TEST_SANDBOX_HOME")}
    env.update(HERMES_HOME=str(home), TMPDIR=str(scratch), HERMES_SCRATCH_DIR=str(scratch))
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-p", "tests.conftest", "-p", "no:cacheprovider", "-q", str(probe)],
        cwd=PROJECT_ROOT, env=env, capture_output=True, text=True, timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "1 passed" in result.stdout
