"""Tests for gateway.shutdown_forensics — fast snapshot + async diag spawn."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time

import pytest

from gateway import shutdown_forensics as sf

# ---------------------------------------------------------------------------
# _signal_name
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# snapshot_shutdown_context
# ---------------------------------------------------------------------------

class TestSnapshotShutdownContext:

    def test_detects_takeover_marker_for_self(self, tmp_path, monkeypatch):
        monkeypatch.setenv("HERMES_HOME", str(tmp_path))
        marker = tmp_path / ".gateway-takeover.json"
        marker.write_text(
            f'{{"target_pid": {os.getpid()}, "replacer_pid": 99999}}',
            encoding="utf-8",
        )
        ctx = sf.snapshot_shutdown_context(signal.SIGTERM)
        assert "takeover_marker" in ctx
        assert ctx["takeover_marker_for_self"] is True

    @pytest.mark.parametrize("env, expected", [
        ({}, "under_systemd=no supervisor=none"),  # a macOS launchd orphan: ppid 1, nothing revives it
        ({"INVOCATION_ID": "abc"}, "under_systemd=yes supervisor=systemd"),
        ({"HERMES_LAUNCHD_LABEL": "ai.hermes.gateway"}, "under_systemd=no supervisor=launchd"),
    ])
    def test_supervisor_comes_from_its_stamp_not_from_ppid_1(self, monkeypatch, env, expected):
        for key in ("INVOCATION_ID", "XPC_SERVICE_NAME", "HERMES_LAUNCHD_LABEL"):
            monkeypatch.delenv(key, raising=False)
        for key, value in env.items():
            monkeypatch.setenv(key, value)
        monkeypatch.setattr(sf.os, "getppid", lambda: 1)
        line = sf.format_context_for_log(sf.snapshot_shutdown_context(signal.SIGTERM))
        assert expected in line

# ---------------------------------------------------------------------------
# format_context_for_log / context_as_json
# ---------------------------------------------------------------------------

class TestFormatters:

    def test_context_as_json_handles_unserialisable_values(self):
        ctx = {"signal": "SIGTERM", "weird": object()}
        payload = sf.context_as_json(ctx)
        # default=str means objects get repr'd, JSON stays valid
        decoded = json.loads(payload)
        assert decoded["signal"] == "SIGTERM"
        assert "weird" in decoded

# ---------------------------------------------------------------------------
# persisted snapshots must never include process argv (#112459)
# ---------------------------------------------------------------------------

_ARGV_CANARY = "lin_api_CANARY_SHUTDOWN_FORENSICS_9f3a2c"

@pytest.fixture
def child_with_secret_argv():
    """A live child whose argv carries a token-shaped value, like ``docker exec -e KEY=...``."""
    proc = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(30)", f"--token={_ARGV_CANARY}"],
        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        yield proc
    finally:
        proc.kill()
        proc.wait()

class TestArgvFreePersistence:

    @pytest.mark.platforms("linux")
    def test_snapshot_and_log_line_identify_process_without_argv(self, child_with_secret_argv):
        """/proc-backed summaries keep pid/name/ppid/state but never the command line, so neither
        the JSON snapshot nor the warning line can carry a credential from a parent's argv."""
        summary = sf._proc_summary(child_with_secret_argv.pid)
        assert summary["pid"] == child_with_secret_argv.pid
        assert summary["name"]  # identity survives
        assert "cmdline" not in summary

        ctx = sf.snapshot_shutdown_context(signal.SIGTERM)
        ctx["parent"] = summary
        line = sf.format_context_for_log(ctx)
        assert _ARGV_CANARY not in line and _ARGV_CANARY not in sf.context_as_json(ctx)
        assert f"parent_pid={child_with_secret_argv.pid}" in line

# ---------------------------------------------------------------------------
# spawn_async_diagnostic
# ---------------------------------------------------------------------------

class TestSpawnAsyncDiagnostic:
    @pytest.mark.platforms("linux")
    def test_spawns_subprocess_and_writes_output(self, tmp_path):
        self._assert_diagnostic_written(tmp_path)

    @pytest.mark.platforms("macos")
    def test_spawns_without_gnu_timeout_on_macos(self, tmp_path):
        """Stock macOS has no ``timeout`` binary and BSD ``ps``; the diagnostic still lands."""
        self._assert_diagnostic_written(tmp_path)

    @staticmethod
    def _assert_diagnostic_written(tmp_path):
        log_path = tmp_path / "diag.log"
        pid = sf.spawn_async_diagnostic(log_path, "SIGTERM", timeout_seconds=3.0)
        assert pid is not None and pid > 0

        # Wait briefly for the subprocess to write — bounded by its own timeout.
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            if log_path.exists() and log_path.stat().st_size > 0:
                # Wait a touch longer for the script to finish writing
                time.sleep(0.2)
                break
            time.sleep(0.1)

        # Reap the subprocess so it doesn't show up as a zombie.
        try:
            os.waitpid(pid, 0)
        except (ChildProcessError, OSError):
            pass

        assert log_path.exists()
        contents = log_path.read_text(encoding="utf-8", errors="replace")
        assert "shutdown diagnostic" in contents
        assert "SIGTERM" in contents
        lines = contents.splitlines()
        ps_section = lines[lines.index("--- ps (top 60 by cpu, comm only) ---") + 1:]
        assert ps_section and ps_section[0].split()[:2] == ["PID", "PPID"], \
            "ps column header must lead the listing, not sort as a 0.0-cpu row"

    @pytest.mark.platforms("linux")
    def test_diagnostic_log_omits_child_argv_and_is_owner_only(self, tmp_path, child_with_secret_argv):
        """The detached ps/pstree walk must not write any process's argv to disk, and the log
        (even one created 0644 by an earlier release) ends up owner-only."""
        log_path = tmp_path / "diag.log"
        log_path.write_text("prior\n", encoding="utf-8")
        os.chmod(log_path, 0o644)

        pid = sf.spawn_async_diagnostic(log_path, "SIGTERM", timeout_seconds=5.0)
        assert pid is not None
        deadline = time.monotonic() + 8.0
        while time.monotonic() < deadline:
            try:
                if os.waitpid(pid, os.WNOHANG)[0] == pid:
                    break
            except ChildProcessError:
                break
            time.sleep(0.1)

        contents = log_path.read_text(encoding="utf-8", errors="replace")
        assert "shutdown diagnostic" in contents
        assert _ARGV_CANARY not in contents
        assert (log_path.stat().st_mode & 0o777) == 0o600

# ---------------------------------------------------------------------------
# parse_systemd_duration_to_us
# ---------------------------------------------------------------------------

class TestParseSystemdDuration:
    def test_seconds(self):
        assert sf.parse_systemd_duration_to_us("90s") == 90 * 1_000_000

    def test_minutes(self):
        assert sf.parse_systemd_duration_to_us("3min") == 180 * 1_000_000

# ---------------------------------------------------------------------------
# check_systemd_timing_alignment
# ---------------------------------------------------------------------------

class TestCheckSystemdTimingAlignment:

    def test_verdict_uses_the_owning_manager_value(self, monkeypatch):
        """The alignment dict is computed from the value of the unit on the manager that owns it;
        a 90s loaded unit under a 210s stop budget is a real mismatch (the warning must fire)."""
        monkeypatch.setenv("INVOCATION_ID", "test-invocation")
        monkeypatch.setattr(sf, "_cgroup_unit",
                            lambda: ("hermes-gateway.service", "/system.slice/hermes-gateway.service"))
        monkeypatch.setattr(sf, "_systemd_timeout_stop_us", lambda unit, path="": 90 * 1_000_000)
        assert sf.check_systemd_timing_alignment(180.0, 30.0) == {
            "unit": "hermes-gateway.service", "timeout_stop_sec": 90.0,
            "drain_timeout": 180.0, "cron_drain_timeout": 30.0,
            "expected_min": 210.0, "mismatch": True,
        }

    def test_no_unit_in_cgroup_is_undeterminable(self, monkeypatch):
        monkeypatch.setenv("INVOCATION_ID", "test-invocation")
        monkeypatch.setattr(sf, "_cgroup_unit", lambda: (None, ""))
        assert sf.check_systemd_timing_alignment(180.0, 30.0) is None


# ---------------------------------------------------------------------------
# _systemd_timeout_stop_us — owning-manager order + not-found guard
# ---------------------------------------------------------------------------

class TestSystemdTimeoutStopUs:
    """A systemd manager that does not have the unit still answers ``show`` with rc=0 and its
    compiled-in default (90s), so a manager default must never be reported as the unit's value."""

    @staticmethod
    def _fake_systemctl(monkeypatch, responses):
        """responses: {flags-tuple-before-'show': (stdout, returncode)}. Returns the call log."""
        calls: list[tuple[str, ...]] = []

        def run(cmd, **_kwargs):
            flags = tuple(cmd[1:cmd.index("show")])
            calls.append(flags)
            stdout, returncode = responses[flags]
            return subprocess.CompletedProcess(cmd, returncode, stdout, "")

        monkeypatch.setattr(sf.subprocess, "run", run)
        return calls

    def test_skips_manager_that_lacks_the_unit(self, monkeypatch):
        """User manager: not-found + its 90s default; system manager: the real 210s. The
        user-manager default must never win (card t_d78fd035's false positive)."""
        self._fake_systemctl(monkeypatch, {
            ("--user",): ("LoadState=not-found\nTimeoutStopUSec=1min 30s\n", 0),
            (): ("LoadState=loaded\nTimeoutStopUSec=3min 30s\n", 0),
        })
        assert sf._systemd_timeout_stop_us(
            "hermes-gateway.service", "/system.slice/hermes-gateway.service") == 210 * 1_000_000

    def test_not_found_on_every_manager_is_undeterminable(self, monkeypatch):
        self._fake_systemctl(monkeypatch, {
            ("--user",): ("LoadState=not-found\nTimeoutStopUSec=1min 30s\n", 0),
            (): ("LoadState=not-found\nTimeoutStopUSec=1min 30s\n", 0),
        })
        assert sf._systemd_timeout_stop_us("ghost.service", "/system.slice/ghost.service") is None

    def test_system_slice_cgroup_tries_system_manager_first(self, monkeypatch):
        calls = self._fake_systemctl(monkeypatch, {
            (): ("LoadState=loaded\nTimeoutStopUSec=3min 30s\n", 0),
        })
        assert sf._systemd_timeout_stop_us(
            "hermes-gateway.service", "/system.slice/hermes-gateway.service") == 210 * 1_000_000
        assert calls[0] == ()  # owning manager first: first query carries no --user

    def test_user_slice_cgroup_tries_user_manager_first(self, monkeypatch):
        calls = self._fake_systemctl(monkeypatch, {
            ("--user",): ("LoadState=loaded\nTimeoutStopUSec=2min\n", 0),
        })
        path = "/user.slice/user-1000.slice/user@1000.service/app.slice/hermes-gateway.service"
        assert sf._systemd_timeout_stop_us("hermes-gateway.service", path) == 120 * 1_000_000
        assert calls[0] == ("--user",)

    def test_stale_loaded_unit_still_reports_its_value(self, monkeypatch):
        """A genuinely stale unit (loaded, 90s against a 210s budget) yields 90s — the real
        mismatch signal is preserved, only manager defaults are filtered."""
        self._fake_systemctl(monkeypatch, {
            (): ("LoadState=loaded\nTimeoutStopUSec=90s\n", 0),
        })
        assert sf._systemd_timeout_stop_us(
            "hermes-gateway.service", "/system.slice/hermes-gateway.service") == 90 * 1_000_000
