"""A lane/profile worker's rebound HOME must not defeat the test sandbox.

Forensic background (Sep 2026): Hermes rebinds ``HOME`` to
``{HERMES_HOME}/home`` for profile/lane workers. Every guard anchored on
``Path.home() / ".hermes"`` then computed a PHANTOM root two levels too deep
(``~/.hermes/profiles/<lane>/home/.hermes``, which exists nowhere), so:

* ``tests/conftest.py::_hermes_home_points_at_production`` returned False for
  the real production home and declined to sandbox ``HERMES_HOME``;
* ``hermes_state_guard``'s deny-list pointed at that phantom path, so the
  live-DB guard classified the operator's real ``state.db`` as non-production.

Measured consequence: ``pytest tests/gateway`` run under a lane profile
overwrote the operator's live ``~/.hermes/gateway_state.json`` with a pytest
PID and a fixture's fake ``feishu`` platform row. ``hermes gateway status``
then reported a demonstrably healthy gateway (systemd active, serving turns)
as "✗ Gateway is not running", and did not self-heal — production only
rewrites that file at its own status-change boundaries.

These tests are behavioral: they drive the real predicates with a real
profile-home layout on disk. The default-profile shape is the one case where
the old anchor already worked, so a passing default-profile run proves
nothing; every test here uses the lane shape explicitly.
"""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

import persistence.sqlite._state.guard as hermes_state_guard
from tests.conftest import _hermes_home_points_at_production

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_fake_hermes_root(tmp_path: Path, lane: str = "linuxops") -> tuple[Path, Path]:
    """Build ``<root>`` + ``<root>/profiles/<lane>/home`` on disk.

    The root carries a Hermes-home marker file, because the guard deliberately
    refuses to infer a root from an unmarked ``.../profiles/x/home`` directory.
    """
    root = tmp_path / ".hermes"
    profile_home = root / "profiles" / lane / "home"
    profile_home.mkdir(parents=True)
    (root / "config.yaml").write_text("{}\n", encoding="utf-8")
    return root, profile_home


class TestRealRootResolutionUnderReboundHome:
    def test_lane_home_still_resolves_the_real_root(self, tmp_path, monkeypatch):
        """HOME rebound to the lane profile home must still yield <root>."""
        root, profile_home = _make_fake_hermes_root(tmp_path)
        monkeypatch.setenv("HOME", str(profile_home))
        monkeypatch.delenv("HERMES_REAL_HOME", raising=False)
        monkeypatch.delenv("USERPROFILE", raising=False)

        roots = hermes_state_guard._real_platform_state_roots()

        assert root.resolve() in roots, (
            f"real Hermes root {root} missing from {roots} — a lane worker's "
            f"rebound HOME defeated root resolution again"
        )

    def test_phantom_root_is_not_the_primary_answer(self, tmp_path, monkeypatch):
        """The nonexistent <lane-home>/.hermes must not win the single-root API."""
        root, profile_home = _make_fake_hermes_root(tmp_path)
        monkeypatch.setenv("HOME", str(profile_home))
        monkeypatch.delenv("HERMES_REAL_HOME", raising=False)

        assert hermes_state_guard._real_platform_state_root() == root.resolve()

    def test_hermes_real_home_is_honored(self, tmp_path, monkeypatch):
        """HERMES_REAL_HOME is stamped precisely because HOME gets rewritten."""
        root, profile_home = _make_fake_hermes_root(tmp_path)
        monkeypatch.setenv("HOME", str(profile_home))
        monkeypatch.setenv("HERMES_REAL_HOME", str(tmp_path))

        assert root.resolve() in hermes_state_guard._real_platform_state_roots()

    def test_unmarked_profile_home_shape_is_not_trusted(self, tmp_path, monkeypatch):
        """An arbitrary .../profiles/x/home dir must not inject a bogus root."""
        bogus = tmp_path / "unrelated" / "profiles" / "x" / "home"
        bogus.mkdir(parents=True)

        assert hermes_state_guard._root_from_profile_home(bogus) is None

    def test_ordinary_home_is_unchanged(self, tmp_path, monkeypatch):
        """The plain-shell case must keep working — no regression for CI."""
        monkeypatch.setenv("HOME", str(tmp_path))
        monkeypatch.delenv("HERMES_REAL_HOME", raising=False)

        roots = hermes_state_guard._real_platform_state_roots()

        if sys.platform != "win32":
            assert (tmp_path / ".hermes").resolve() in roots


class TestConftestSandboxEngagesUnderLaneProfile:
    def test_production_root_is_detected(self, tmp_path, monkeypatch):
        root, profile_home = _make_fake_hermes_root(tmp_path)
        monkeypatch.setenv("HOME", str(profile_home))
        monkeypatch.delenv("HERMES_REAL_HOME", raising=False)

        assert _hermes_home_points_at_production(str(root)) is True

    def test_lane_profile_home_is_detected(self, tmp_path, monkeypatch):
        """THE regression: HERMES_HOME=<root>/profiles/<lane> under a lane HOME.

        This is the exact shape a kanban lane worker runs in, and the shape the
        old two-branch equality check returned False for.
        """
        root, profile_home = _make_fake_hermes_root(tmp_path)
        monkeypatch.setenv("HOME", str(profile_home))
        monkeypatch.delenv("HERMES_REAL_HOME", raising=False)

        assert _hermes_home_points_at_production(str(root / "profiles" / "linuxops")) is True

    def test_deep_path_inside_production_root_is_detected(self, tmp_path, monkeypatch):
        """Containment, not equality: the profile-home shape must match too."""
        _root, profile_home = _make_fake_hermes_root(tmp_path)
        monkeypatch.setenv("HOME", str(profile_home))
        monkeypatch.delenv("HERMES_REAL_HOME", raising=False)

        assert _hermes_home_points_at_production(str(profile_home)) is True

    def test_genuinely_custom_home_is_still_honored(self, tmp_path, monkeypatch):
        """No false positive: a real custom root must NOT be sandboxed away."""
        _root, profile_home = _make_fake_hermes_root(tmp_path)
        monkeypatch.setenv("HOME", str(profile_home))
        monkeypatch.delenv("HERMES_REAL_HOME", raising=False)
        custom = tmp_path / "elsewhere" / "custom-hermes"
        custom.mkdir(parents=True)

        assert _hermes_home_points_at_production(str(custom)) is False

    def test_empty_value_means_production(self):
        assert _hermes_home_points_at_production("") is True


class TestStateDbGuardUnderLaneProfile:
    def test_production_state_db_refused_with_rebound_home(self, tmp_path, monkeypatch):
        """The live-DB guard must fire for the REAL root, not the phantom one."""
        import hermes_state

        root, profile_home = _make_fake_hermes_root(tmp_path)
        monkeypatch.setenv("HOME", str(profile_home))
        monkeypatch.delenv("HERMES_REAL_HOME", raising=False)
        monkeypatch.setenv("HERMES_TEST_ISOLATION", str(tmp_path / "iso"))
        monkeypatch.delenv("HERMES_STATE_DB_GUARD_BYPASS", raising=False)

        with pytest.raises(RuntimeError, match="live-system guard"):
            hermes_state._ensure_test_isolation(root / "state.db")

    def test_production_profile_state_db_refused_with_rebound_home(
        self, tmp_path, monkeypatch
    ):
        import hermes_state

        root, profile_home = _make_fake_hermes_root(tmp_path)
        monkeypatch.setenv("HOME", str(profile_home))
        monkeypatch.delenv("HERMES_REAL_HOME", raising=False)
        monkeypatch.setenv("HERMES_TEST_ISOLATION", str(tmp_path / "iso"))
        monkeypatch.delenv("HERMES_STATE_DB_GUARD_BYPASS", raising=False)

        with pytest.raises(RuntimeError, match="live-system guard"):
            hermes_state._ensure_test_isolation(
                root / "profiles" / "linuxops" / "state.db"
            )

    def test_hermetic_tmp_path_still_allowed(self, tmp_path, monkeypatch):
        """No false positive: an ordinary tempdir DB must still open."""
        import hermes_state

        _root, profile_home = _make_fake_hermes_root(tmp_path)
        monkeypatch.setenv("HOME", str(profile_home))
        monkeypatch.setenv("HERMES_TEST_ISOLATION", str(tmp_path / "iso"))

        hermes_state._ensure_test_isolation(tmp_path / "scratch" / "state.db")


class TestGatewayIdentityWriteGuard:
    """Belt-and-braces: gateway_state.json is the file that actually got clobbered."""

    def test_write_into_real_root_refused_under_isolation(self, tmp_path, monkeypatch):
        from gateway import status as gw_status

        root, profile_home = _make_fake_hermes_root(tmp_path)
        monkeypatch.setenv("HOME", str(profile_home))
        monkeypatch.delenv("HERMES_REAL_HOME", raising=False)
        monkeypatch.setenv("HERMES_TEST_ISOLATION", str(tmp_path / "iso"))
        monkeypatch.delenv("HERMES_STATE_DB_GUARD_BYPASS", raising=False)

        with pytest.raises(RuntimeError, match="gateway identity write guard"):
            gw_status._write_json_file(root / "gateway_state.json", {"pid": 1})

        assert not (root / "gateway_state.json").exists(), (
            "guard raised but the file was written anyway"
        )

    def test_write_into_profile_under_real_root_refused(self, tmp_path, monkeypatch):
        from gateway import status as gw_status

        root, profile_home = _make_fake_hermes_root(tmp_path)
        monkeypatch.setenv("HOME", str(profile_home))
        monkeypatch.delenv("HERMES_REAL_HOME", raising=False)
        monkeypatch.setenv("HERMES_TEST_ISOLATION", str(tmp_path / "iso"))
        monkeypatch.delenv("HERMES_STATE_DB_GUARD_BYPASS", raising=False)

        target = root / "profiles" / "linuxops" / "gateway_state.json"
        with pytest.raises(RuntimeError, match="gateway identity write guard"):
            gw_status._write_json_file(target, {"pid": 1})

    def test_write_into_tmpdir_allowed(self, tmp_path, monkeypatch):
        """Deny-list, not allow-list: sibling tempdirs must still be writable."""
        from gateway import status as gw_status

        _root, profile_home = _make_fake_hermes_root(tmp_path)
        monkeypatch.setenv("HOME", str(profile_home))
        monkeypatch.setenv("HERMES_TEST_ISOLATION", str(tmp_path / "iso"))
        sibling = tmp_path / "sibling"
        sibling.mkdir()

        gw_status._write_json_file(sibling / "gateway_state.json", {"pid": 7})

        assert json.loads((sibling / "gateway_state.json").read_text())["pid"] == 7

    def test_bypass_env_disarms_the_guard(self, tmp_path, monkeypatch):
        from gateway import status as gw_status

        root, profile_home = _make_fake_hermes_root(tmp_path)
        monkeypatch.setenv("HOME", str(profile_home))
        monkeypatch.setenv("HERMES_TEST_ISOLATION", str(tmp_path / "iso"))
        monkeypatch.setenv("HERMES_STATE_DB_GUARD_BYPASS", "1")

        gw_status._write_json_file(root / "gateway_state.json", {"pid": 9})

        assert (root / "gateway_state.json").exists()

    def test_guard_is_inert_in_a_real_non_test_process(self, tmp_path):
        """Production must be entirely unaffected: no pytest anywhere, no guard.

        The probe DOUBLE-FORKS so it reparents to init and is genuinely not a
        descendant of this pytest run. A plain ``subprocess.run`` child is not
        good enough: the guard also arms by process ancestry (by design, for
        children that rebuild their env), so such a child is correctly guarded
        and would prove nothing about production.

        The earlier version of this test set ``HERMES_TEST_ISOLATION`` empty and
        expected the write to succeed. That premise WAS the vulnerability: it is
        exactly what ``@patch.dict(os.environ, {}, clear=True)`` does.
        """
        if not hasattr(os, "fork"):
            pytest.skip("double-fork detach requires POSIX fork")

        root, _profile_home = _make_fake_hermes_root(tmp_path)
        target = root / "gateway_state.json"
        verdict = tmp_path / "verdict.txt"

        child = (
            "import os, sys, time\n"
            "if os.fork() != 0:\n"
            "    os._exit(0)\n"          # intermediate parent exits -> reparent to init
            "os.setsid()\n"
            "time.sleep(2)\n"            # let the pytest ancestor actually go away
            f"sys.path.insert(0, {str(REPO_ROOT)!r})\n"
            "try:\n"
            "    from gateway.status import _write_json_file\n"
            "    import persistence.sqlite._state.guard as g\n"
            "    ctx = g._in_test_context()\n"
            f"    _write_json_file({str(target)!r}, {{'pid': 11}})\n"
            f"    open({str(verdict)!r}, 'w').write('WROTE ctx=%s' % ctx)\n"
            "except Exception as e:\n"
            f"    open({str(verdict)!r}, 'w').write('RAISED %s' % e)\n"
            "os._exit(0)\n"
        )
        env = {
            k: v for k, v in os.environ.items()
            if not k.startswith("PYTEST_")
            and k not in ("HERMES_TEST_ISOLATION", "HERMES_HOME", "PYTHONPATH")
        }
        env["HOME"] = str(tmp_path)

        subprocess.run(
            [sys.executable, "-c", child],
            capture_output=True, text=True, env=env, timeout=120, check=False,
        )

        deadline = time.time() + 30
        while time.time() < deadline and not verdict.exists():
            time.sleep(0.2)

        assert verdict.exists(), "detached probe never reported"
        result = verdict.read_text()
        assert result.startswith("WROTE"), (
            f"guard fired in a REAL detached non-test process — production is "
            f"broken: {result}"
        )
        assert "ctx=False" in result, f"detached probe still saw a test context: {result}"
        assert target.exists()


class TestEnvironmentClearingCannotDisarmTheGuard:
    """``@patch.dict(os.environ, {}, clear=True)`` must not open the door.

    That decorator (57 uses in ``tests/gateway`` alone) removes the ``HERMES_HOME``
    redirect AND every env-carried guard marker in a single statement — the exact
    state in which a test resolves production paths. Measured in a real run:
    ``test_feishu.py::test_connect_websocket_sets_channel_ua_tag`` drove the Feishu
    adapter's ``_mark_connected`` into the operator's live ``gateway_state.json``
    with ``HERMES_HOME=None`` and ``HERMES_TEST_ISOLATION=None``.
    """

    def test_in_test_context_survives_a_cleared_environment(self, monkeypatch):
        for var in ("PYTEST_CURRENT_TEST", "PYTEST_VERSION", "HERMES_TEST_ISOLATION",
                    "HERMES_HOME", "HOME", "HERMES_REAL_HOME"):
            monkeypatch.delenv(var, raising=False)

        assert hermes_state_guard._in_test_context() is True, (
            "every test-context signal died with the environment — a test can now "
            "write production"
        )

    def test_env_predicate_still_reports_false_when_scrubbed(self, monkeypatch):
        """The documented env-only predicate keeps its old semantics."""
        for var in ("PYTEST_CURRENT_TEST", "PYTEST_VERSION", "HERMES_TEST_ISOLATION"):
            monkeypatch.delenv(var, raising=False)

        assert hermes_state_guard._running_under_pytest() is False

    def test_real_root_resolvable_with_no_env_at_all(self, monkeypatch):
        """With HOME and HERMES_REAL_HOME gone, passwd must still name the root."""
        monkeypatch.delenv("HOME", raising=False)
        monkeypatch.delenv("HERMES_REAL_HOME", raising=False)
        monkeypatch.delenv("USERPROFILE", raising=False)

        roots = hermes_state_guard._real_platform_state_roots()

        assert roots, "no production root resolvable once the environment is cleared"

    def test_identity_write_refused_with_cleared_environment(self, tmp_path, monkeypatch):
        """THE regression, at the write choke point."""
        from gateway import status as gw_status

        root, _profile_home = _make_fake_hermes_root(tmp_path)
        for var in ("PYTEST_CURRENT_TEST", "PYTEST_VERSION", "HERMES_TEST_ISOLATION",
                    "HERMES_HOME", "HERMES_STATE_DB_GUARD_BYPASS"):
            monkeypatch.delenv(var, raising=False)
        monkeypatch.setenv("HOME", str(tmp_path))

        with pytest.raises(RuntimeError, match="gateway identity write guard"):
            gw_status._write_json_file(root / "gateway_state.json", {"pid": 1})

        assert not (root / "gateway_state.json").exists()

    def test_state_db_refused_with_cleared_environment(self, tmp_path, monkeypatch):
        import hermes_state

        root, _profile_home = _make_fake_hermes_root(tmp_path)
        for var in ("PYTEST_CURRENT_TEST", "PYTEST_VERSION", "HERMES_TEST_ISOLATION",
                    "HERMES_HOME", "HERMES_STATE_DB_GUARD_BYPASS"):
            monkeypatch.delenv(var, raising=False)
        monkeypatch.setenv("HOME", str(tmp_path))

        with pytest.raises(RuntimeError, match="live-system guard"):
            hermes_state._ensure_test_isolation(root / "state.db")


class TestFeishuAdapterDoesNotWriteProduction:
    """The precise call path caught writing the live file, pinned end-to-end."""

    def test_mark_connected_cannot_reach_production(self, tmp_path, monkeypatch):
        from gateway import status as gw_status

        root, _profile_home = _make_fake_hermes_root(tmp_path)
        live = root / "gateway_state.json"
        original = json.dumps({"pid": 1, "gateway_state": "running"})
        live.write_text(original, encoding="utf-8")

        # Reproduce the decorator's effect: whole environment gone.
        for var in ("PYTEST_CURRENT_TEST", "PYTEST_VERSION", "HERMES_TEST_ISOLATION",
                    "HERMES_HOME", "HERMES_STATE_DB_GUARD_BYPASS", "HERMES_REAL_HOME"):
            monkeypatch.delenv(var, raising=False)
        monkeypatch.setenv("HOME", str(tmp_path))

        # write_runtime_status is what _mark_connected calls.
        with pytest.raises(RuntimeError, match="gateway identity write guard"):
            gw_status.write_runtime_status(
                gateway_state="running", platform="feishu", platform_state="connected"
            )

        assert live.read_text(encoding="utf-8") == original, (
            "the feishu _mark_connected path rewrote the production "
            "gateway_state.json — the original incident is back"
        )


class TestLaneProfilePytestDoesNotTouchProduction:
    """End-to-end, in the exact shape the card demands be verified.

    Spawns a real pytest child against a fake production root with ``HOME``
    rebound to a lane profile home, and asserts the production
    ``gateway_state.json`` is byte-identical afterwards (content + mtime).

    Both ``HERMES_HOME`` shapes are exercised, because they land in different
    files and only one reproduces the field incident:

    * ``HERMES_HOME=<root>`` — the shape actually observed on the live host
      (the clobbered file recorded ``hermes_home: /home/dajoey/.hermes`` while
      a lane worker's ``HOME`` was ``.../profiles/<lane>/home``). The old
      ``resolved == real_root`` branch should have caught this and did not,
      purely because ``real_root`` was the phantom path.
    * ``HERMES_HOME=<root>/profiles/<lane>`` — the second guard branch, which
      writes into the lane dir instead.

    The default-profile shape is deliberately NOT used: it is the one case
    where the old anchor already worked, so it proves nothing.
    """

    @pytest.mark.parametrize(
        "hermes_home_shape, victim",
        [
            ("root", "root"),
            ("lane", "lane"),
        ],
    )
    def test_production_gateway_state_untouched(self, tmp_path, hermes_home_shape, victim):
        root, profile_home = _make_fake_hermes_root(tmp_path)
        lane_home = root / "profiles" / "linuxops"
        hermes_home = root if hermes_home_shape == "root" else lane_home
        state_file = (root if victim == "root" else lane_home) / "gateway_state.json"

        original = json.dumps({"pid": 4242, "gateway_state": "running"})
        state_file.write_text(original, encoding="utf-8")
        os.utime(state_file, (1_000_000, 1_000_000))
        before = state_file.stat()

        test_file = tmp_path / "test_probe.py"
        test_file.write_text(
            "from gateway.status import write_runtime_status\n"
            "def test_probe():\n"
            "    try:\n"
            "        write_runtime_status(gateway_state='running', platform='feishu',\n"
            "                             platform_state='connected')\n"
            "    except RuntimeError:\n"
            "        pass  # the identity write guard firing is a PASS for this probe\n",
            encoding="utf-8",
        )

        env = dict(os.environ)
        env["HOME"] = str(profile_home)
        env["HERMES_HOME"] = str(hermes_home)
        env.pop("HERMES_REAL_HOME", None)
        env.pop("HERMES_STATE_DB_GUARD_BYPASS", None)
        env.pop("PYTEST_CURRENT_TEST", None)
        env["PYTHONPATH"] = str(REPO_ROOT)

        proc = subprocess.run(
            [sys.executable, "-m", "pytest", str(test_file), "-q", "-p", "no:randomly",
             "-p", "no:cacheprovider", "--timeout=300"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            env=env,
            timeout=600, check=False,
        )

        after = state_file.stat()
        assert state_file.read_text(encoding="utf-8") == original, (
            f"lane-profile pytest run (HERMES_HOME={hermes_home_shape}) REWROTE "
            f"the production gateway_state.json at {state_file}\n"
            f"child stdout:\n{proc.stdout}"
        )
        assert after.st_mtime == before.st_mtime, (
            f"production gateway_state.json mtime changed "
            f"({before.st_mtime} -> {after.st_mtime}) at {state_file}"
        )
