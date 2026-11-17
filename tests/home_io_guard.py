"""Guard Python filesystem calls in tests, not arbitrary native/subprocess I/O."""
from __future__ import annotations

import builtins
from functools import lru_cache, wraps
import io
import os
from pathlib import Path
import shutil
import sqlite3
import sys
import threading


def _pm_generation_dirs(prefixes) -> set[Path]:
    """The PM generation dir (``<installs>/<key>/{environments,test-environment}/<gen>``) around
    each prefix that is a generation's ``venv``."""
    found = set()
    for prefix in prefixes:
        venv = Path(prefix).resolve()
        if venv.name in ("venv", ".venv") and venv.parent.parent.name in ("environments", "test-environment"):
            found.add(venv.parent)
    return found


_INTERPRETER_PREFIXES = tuple({
    Path(p).resolve() for p in (sys.prefix, sys.base_prefix, sys.exec_prefix, sys.base_exec_prefix)
} | {
    # A PM-activated developer shell runs sys.prefix's python against a dependency generation
    # whose site-packages sits under the (real) Hermes home; third-party imports from it are the
    # interpreter's installation, not Hermes state.
    Path(p).resolve() for p in sys.path if p and Path(p).name in ("site-packages", "dist-packages")
} | {
    # scripts/run_tests.sh runs a PM generation venv (<installs>/<key>/{environments,test-environment}
    # /<gen>/venv) that sits under the home whenever HOME is the run's fake home. The generation dir
    # around the venv is that interpreter's installation too: `hermes update` probes
    # <venv>/../hermes_cli/main.py to find the checkout owning its venv (update_owning_install).
    *_pm_generation_dirs((sys.prefix, sys.exec_prefix)),
} | {
    # The default install checks the repo out INSIDE the home (install.sh:
    # INSTALL_DIR=$HERMES_HOME/hermes-agent). Reading test data, sources for tracebacks, or the
    # checkout's own .venv is not Hermes state; without this every run from a default install
    # trips on its first traceback.
    Path(__file__).resolve().parent.parent,
})
# The same prefixes as plain strings for the check() fast path. PurePath comparison folds case on
# Windows; ``os.path.normcase`` (identity on POSIX) reproduces that for string compares. Prefixes
# resolve once at import, as before: they are fixed for the process lifetime.
_normcase = os.path.normcase
_INTERPRETER_PREFIX_STRS = tuple(_normcase(os.fspath(p)) for p in _INTERPRETER_PREFIXES)
_MANIFEST_CANDIDATE_STRS = tuple({
    _normcase(os.fspath(p / "manifest.json")) for p in _INTERPRETER_PREFIXES
} | {
    _normcase(os.fspath(p.parent / "manifest.json")) for p in _INTERPRETER_PREFIXES
})

# Marker files ``hermes_state_guard._looks_like_hermes_root`` probes (see _called_from_home_discovery).
_HERMES_HOME_MARKER_NAMES = frozenset({"config.yaml", ".env", "state.db"})

# Update markers ``hermes_cli._early_recovery.restore_interrupted_pull`` existence-probes before
# deciding whether an interrupted update needs repair (see _called_from_interrupted_update_settle).
_EARLY_RECOVERY_MARKER_NAMES = frozenset(
    {"hermes-update-pull", "hermes-update-pull.claim", ".hermes-update-zip-swap"})


def _within(path: str, prefix: str) -> bool:
    """``Path(path).is_relative_to(prefix)`` for two normalized, case-folded absolute strings."""
    if path == prefix:
        return True
    return path.startswith(prefix) if prefix == os.sep else path.startswith(prefix + os.sep)


def _contains(path: str, prefix: str) -> bool:
    """``Path(prefix).is_relative_to(path)``: *path* is *prefix* or one of its ancestors."""
    if path == prefix:
        return True
    return prefix.startswith(path) if path == os.sep else prefix.startswith(path + os.sep)


class HomeIOGuard:
    def __init__(self, roots, installed_apps=lambda: ()):
        self.roots = roots
        # The machine's installed desktop app (``packaged_gui_app_paths()`` before any test ran):
        # deleting, replacing or writing into it is refused. Reads stay allowed: several update
        # paths only probe it.
        self.installed_apps = installed_apps
        self.checking = threading.local()
        self.directories: dict[int, Path] = {}

    def check(self, value, *, dir_fd=None, metadata=False, destructive=False):
        if value is None or isinstance(value, int) or getattr(self.checking, "active", False):
            return
        self.checking.active = True
        try:
            candidate = os.fsdecode(value)
            if candidate.startswith("~"):
                # A test may have patched Path.expanduser to fail; the guard must not
                # turn that into its own crash — the unexpanded path is checked instead.
                try:
                    candidate = os.fspath(Path(candidate).expanduser())
                except Exception:
                    pass
            if dir_fd is not None and not os.path.isabs(candidate):
                parent = self.directories.get(dir_fd)
                if parent is None:
                    raise AssertionError("TEST BUG: untracked dir_fd in guarded filesystem I/O")
                candidate = os.path.join(os.fspath(parent), candidate)
            absolute = _normcase(os.path.abspath(candidate))
            # /proc/<pid>/fd/N is descriptor inspection (deleted-WAL holder scans stat the magic
            # link to compare inode identity); resolving it names whatever file that fd holds,
            # which is not I/O against the home.
            if metadata and (absolute == "/proc" or absolute.startswith("/proc" + os.sep)):
                return
            resolved = self._refuse_installed_app_change(value, absolute) if destructive else None
            roots = tuple(_normcase(os.fspath(r)) for r in self.roots())
            # Resolving the root itself (get_default_hermes_root's relative_to
            # probe) reads no state; only its contents are guarded.
            if metadata and absolute in roots:
                return
            # ``shutil.which`` stats/accesses ``<PATH entry>/<name>``, and command resolution
            # realpath()s the entry itself (is it a Hermes-managed bin dir?), which lstats each of
            # its ancestors. A developer shell puts PM's tool store (~/.hermes/tools/...) on PATH;
            # probing there is command lookup, not reading Hermes state. CI has no such entries.
            if metadata:
                path = os.environ.get("PATH", "")
                cwd = os.getcwd() if self._relative_path_entries(path) else None
                entries = self._path_entries(path, cwd)
                if os.path.dirname(absolute) in entries or any(_contains(absolute, entry) for entry in entries):
                    return
            # The interpreter's own installation (a PM-managed python under ~/.hermes/tools):
            # stdlib source reads (linecache, traceback) are not Hermes state either, nor is
            # realpath() walking up through its ancestors.
            for prefix in _INTERPRETER_PREFIX_STRS:
                if _within(absolute, prefix) or (metadata and _contains(absolute, prefix)):
                    return
            # Probing a sealed-payload manifest beside an in-home checkout or interpreter
            # prefix during bootstrap / PM environment discovery reads no Hermes state.
            # ``pm.environments._payload_manifest`` (every install asks, at process bootstrap)
            # reads the manifest beside the resolved checkout — metadata stats alone miss
            # that read. Only that caller's non-destructive access is exempt; any other
            # stat or read of the manifest, or any write, still fails.
            if not destructive and absolute in _MANIFEST_CANDIDATE_STRS and (
                metadata or self._called_from_payload_manifest_probe()
            ):
                return
            # ``hermes_state_guard._looks_like_hermes_root`` stats ``<candidate home>/<marker>``
            # to decide whether a directory is a Hermes home (SessionDB isolation discovery).
            # On a developer host the candidate is the real home, so the existence probe would
            # trip the guard; CI has no such home. Only that caller's marker-name stat is
            # exempt: it reads no Hermes state, and any other stat or read still fails.
            if metadata and os.path.basename(absolute) in _HERMES_HOME_MARKER_NAMES \
                    and self._called_from_home_discovery():
                return
            # ``hermes_cli._early_recovery.restore_interrupted_pull`` (reached at import time via
            # ``hermes_bootstrap._settle_interrupted_update``) stats ``<git-dir>/hermes-update-pull``
            # and ``<checkout>/.hermes-update-zip-swap`` to decide whether an interrupted update
            # needs repair — before its own pytest-owns-the-checkout check runs. On a developer
            # host the checkout (or its linked git dir) sits under the real home, so the existence
            # probe would trip the guard; CI has no such home. Only that caller's marker-name
            # metadata stats are exempt: they read no Hermes state, and any other stat or read
            # still fails.
            if metadata and os.path.basename(absolute) in _EARLY_RECOVERY_MARKER_NAMES \
                    and self._called_from_interrupted_update_settle():
                return
            # ``pm.environments.owning_home_root`` / ``pm.install._installed_location`` /
            # ``pm.user_facing.user_facing_path`` / the shell tool's managed-runtime PATH
            # construction (PM dependency-state discovery and tool resolution, reached from
            # env setup on every command) decide which data root owns this checkout and what
            # its store provides: they stat ``<candidate home>/installs/<install-key>/`` and
            # the candidate stores' facts.json per candidate, stat the store interpreter the
            # checkout's launcher execs, realpath the candidates' stores to match one
            # (``_launcher_bound_root``), read the owning store's registry facts.json, and
            # existence-check and list the store entries and dirs it hands the shell as PATH
            # candidates (a package binary() globs its whole store entry). On a
            # developer host the checkout sits INSIDE its home (install.sh:
            # INSTALL_DIR=$HERMES_HOME/hermes-agent), so the candidate IS the real home and
            # the probes would trip the guard; CI has no such home. Only that call tree's
            # metadata stats under an installs/ or tools/ store segment and its reads and
            # listings under the tools/ store are exempt: they read no Hermes state — writes
            # and deletions arrive here destructive and still fail.
            # ``hermes_cli._launchers.resolve_store_python`` / ``_store_python``
            # (``get_python_path`` for generated service units, launcher staging) resolve the
            # store interpreter a unit will exec: they stat and read the store's
            # ``facts.json`` and stat the recorded interpreter binary. ``hermes_cli.gateway.
            # _pm_managed_node_dirs`` reads the target home's store ``facts.json`` via
            # ``pm.lock.Facts`` and existence-checks the recorded dirs it hands a unit as
            # PATH entries. These read PM's package registry, not Hermes state — the same
            # non-destructive installs/tools conditions below apply to them.
            if not destructive and self._called_from_owner_discovery() and (
                    (metadata and (f"{os.sep}installs{os.sep}" in absolute
                                   or f"{os.sep}tools{os.sep}" in absolute
                                   or absolute.endswith(f"{os.sep}installs")
                                   or absolute.endswith(f"{os.sep}tools")))
                    or f"{os.sep}tools{os.sep}" in absolute):
                return
            # Check the lexical path first: resolving must not probe a protected
            # tree merely to decide that the original path was forbidden.
            for root in roots:
                if _within(absolute, root):
                    self.refuse(value)
            if resolved is None:
                resolved = _normcase(os.path.realpath(absolute))
            if metadata and (resolved in roots or resolved in _MANIFEST_CANDIDATE_STRS):
                return

            # A fixture symlink to the running interpreter resolves into its installation.
            for prefix in _INTERPRETER_PREFIX_STRS:
                if _within(resolved, prefix):
                    return
            for root in roots:
                if _within(resolved, root):
                    self.refuse(value)
        finally:
            self.checking.active = False

    @staticmethod
    def _called_from_home_discovery() -> bool:
        frame = sys._getframe(2)
        for _ in range(8):  # stat wrapper -> pathlib.stat -> exists -> genexpr -> any -> probe
            if frame is None:
                return False
            if (frame.f_code.co_name == "_looks_like_hermes_root"
                    and os.path.basename(frame.f_code.co_filename) == "hermes_state_guard.py"):
                return True
            frame = frame.f_back
        return False

    @staticmethod
    def _called_from_interrupted_update_settle() -> bool:
        frame = sys._getframe(2)
        for _ in range(8):  # stat wrapper -> pathlib.stat -> is_file -> restore_interrupted_pull
            if frame is None:
                return False
            if (frame.f_code.co_name == "restore_interrupted_pull"
                    and os.path.basename(frame.f_code.co_filename) == "_early_recovery.py"):
                return True
            frame = frame.f_back
        return False

    @staticmethod
    def _called_from_owner_discovery() -> bool:
        def pm_module(filename: str, basename: str) -> bool:
            return (os.path.basename(filename) == basename
                    and os.path.basename(os.path.dirname(filename)) == "pm")

        frame = sys._getframe(2)
        for _ in range(12):
            # metadata stats: stat wrapper -> pathlib.stat -> is_file/realpath -> discovery;
            # registry read: open wrappers -> _read -> Facts.__init__ -> _facts -> resolver
            if frame is None:
                return False
            name = frame.f_code.co_name
            filename = frame.f_code.co_filename
            if (pm_module(filename, "environments.py") and name == "owning_home_root") \
                    or (pm_module(filename, "install.py") and name == "_installed_location") \
                    or (pm_module(filename, "user_facing.py") and name == "user_facing_path") \
                    or (name in ("_store_python", "resolve_store_python")
                        and os.path.basename(filename) == "_launchers.py"
                        and os.path.basename(os.path.dirname(filename)) == "hermes_cli") \
                    or (name == "_pm_managed_node_dirs"
                        and os.path.basename(filename) == "gateway.py"
                        and os.path.basename(os.path.dirname(filename)) == "hermes_cli") \
                    or (name == "_managed_runtime_path_entries"
                        and os.path.basename(filename) == "local.py"
                        and os.path.basename(os.path.dirname(filename)) == "environments"
                        and os.path.basename(os.path.dirname(os.path.dirname(filename))) == "tools"):
                return True
            frame = frame.f_back
        return False

    @staticmethod
    def _called_from_payload_manifest_probe() -> bool:
        frame = sys._getframe(2)
        for _ in range(8):  # open wrapper -> pathlib.open -> read_text -> _payload_manifest
            if frame is None:
                return False
            if (frame.f_code.co_name == "_payload_manifest"
                    and os.path.basename(frame.f_code.co_filename) == "environments.py"
                    and os.path.basename(os.path.dirname(frame.f_code.co_filename)) == "pm"):
                return True
            frame = frame.f_back
        return False

    def _refuse_installed_app_change(self, value, absolute):
        """Fail on a change to an installed app (already normalized, literal and resolved);
        returns the resolved path so check() does not resolve it again, or None."""
        apps = self.installed_apps()
        if not apps:
            return None
        resolved = _normcase(os.path.realpath(absolute))
        for app in apps:
            if _within(absolute, app) or _within(resolved, app):
                import pytest
                # pytest.fail, not AssertionError: removal helpers catch Exception and would log
                # the refusal as a warning while the test passed.
                pytest.fail(f"TEST BUG: changing the REAL installed Hermes desktop app: {value}\n"
                            "Stub hermes_cli.gui_uninstall.packaged_gui_app_paths to a temporary path.")
        return resolved

    @staticmethod
    def refuse(value):
        raise AssertionError(
            f"TEST BUG: file I/O against the REAL hermes home: {value}\n"
            "Use the isolated HERMES_HOME or a temporary fixture instead."
        )

    @staticmethod
    @lru_cache(maxsize=8)
    def _relative_path_entries(path: str) -> bool:
        return any(entry and not os.path.isabs(entry) for entry in path.split(os.pathsep))

    @staticmethod
    @lru_cache(maxsize=8)
    def _path_entries(path: str, cwd: str | None):
        # Relative PATH entries change meaning after chdir; absolute ones need no cwd.
        return frozenset(
            _normcase(os.path.normpath(os.path.join(cwd or "", entry)))
            for entry in path.split(os.pathsep) if entry
        )

    def install(self, monkeypatch):
        def wrap(module, name, parameters, *, metadata=False, destructive=False):
            original = getattr(module, name)

            @wraps(original)
            def guarded(*args, **kwargs):
                for index, (parameter, descriptor) in enumerate(parameters):
                    value = args[index] if index < len(args) else kwargs.get(parameter)
                    self.check(value, dir_fd=kwargs.get(descriptor) if descriptor else None, metadata=metadata,
                               destructive=destructive(args, kwargs) if callable(destructive) else destructive)
                return original(*args, **kwargs)

            monkeypatch.setattr(module, name, guarded)

        def open_writes(args, kwargs):
            mode = args[1] if len(args) > 1 else kwargs.get("mode", "r")
            return any(flag in mode for flag in "wax+")

        for module in (builtins, io):
            wrap(module, "open", (("file", None),), destructive=open_writes)
        for name in ("mkdir", "unlink", "remove", "rmdir", "chmod", "utime"):
            wrap(os, name, (("path", "dir_fd"),), destructive=name != "mkdir")
        for name in ("stat", "lstat", "readlink", "access"):
            wrap(os, name, (("path", "dir_fd"),), metadata=True)
        for name in ("makedirs", "listdir", "scandir"):
            wrap(os, name, (("name" if name == "makedirs" else "path", None),))
        for name in ("rename", "replace"):
            wrap(os, name, (("src", "src_dir_fd"), ("dst", "dst_dir_fd")), destructive=True)
        wrap(shutil, "rmtree", (("path", "dir_fd"),), destructive=True)
        wrap(sqlite3, "connect", (("database", None),))

        original_open, original_close = os.open, os.close

        @wraps(original_open)
        def guarded_open(path, flags, *args, **kwargs):
            self.check(path, dir_fd=kwargs.get("dir_fd"), destructive=bool(flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC)))
            fd = original_open(path, flags, *args, **kwargs)
            candidate = Path(os.fsdecode(path))
            if kwargs.get("dir_fd") is not None and not candidate.is_absolute():
                candidate = self.directories[kwargs["dir_fd"]] / candidate
            self.directories[fd] = candidate.absolute()
            return fd

        @wraps(original_close)
        def guarded_close(fd):
            # Forget the old owner before close releases the number for reuse
            # by another thread's open; afterwards we could erase its mapping.
            self.directories.pop(fd, None)
            return original_close(fd)

        monkeypatch.setattr(os, "open", guarded_open)
        monkeypatch.setattr(os, "close", guarded_close)
