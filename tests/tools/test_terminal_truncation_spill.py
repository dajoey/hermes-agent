"""Tests for terminal truncation spill + metadata (deferred retrieval)."""

import json
import os
from pathlib import Path

import pytest

from tools.terminal_tool import terminal_tool


@pytest.fixture
def small_cap(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
    from hermes_constants import hermes_home_key
    import tools.tool_output_limits as lim
    monkeypatch.setattr(lim, "_cached_limits", {hermes_home_key(): {
        "max_bytes": 2000, "max_lines": 2000, "max_line_length": 2000,
    }})
    return tmp_path


class TestTruncationSpill:
    @pytest.mark.platforms("linux")
    def test_truncated_output_has_metadata_and_spill(self, small_cap):
        r = json.loads(terminal_tool(
            "python3 -c \"print('marker_head'); [print(f'row_{i}', 'x'*80) for i in range(200)]; print('marker_tail')\"",
            task_id="t-spill-1"))
        assert r["exit_code"] == 0
        assert "OUTPUT TRUNCATED" in r["output"]
        assert r["output_total_chars"] > 2000
        p = Path(r["full_output_path"])
        assert p.exists()
        full = p.read_text()
        assert "marker_head" in full and "marker_tail" in full
        # The spill contains rows that were cut from the visible window.
        assert "row_100 " in full
        assert "read_file" in r["truncation_note"]

    def test_small_output_has_no_metadata(self, small_cap):
        r = json.loads(terminal_tool("echo tiny", task_id="t-spill-2"))
        assert r["exit_code"] == 0
        assert "full_output_path" not in r
        assert "output_total_chars" not in r

    @pytest.mark.platforms("linux")
    def test_spill_is_redacted(self, small_cap):
        r = json.loads(terminal_tool(
            "python3 -c \"print('sk-proj-' + 'a1B2c3D4e5F6g7H8i9J0' * 3); [print('pad', 'y'*90) for i in range(200)]\"",
            task_id="t-spill-3"))
        p = Path(r["full_output_path"])
        full = p.read_text()
        assert "a1B2c3D4e5F6g7H8i9J0a1B2c3D4e5F6g7H8i9J0" not in full

    def test_old_spills_cleaned(self, small_cap, tmp_path):
        spill_dir = tmp_path / ".hermes" / "cache" / "terminal-output"
        spill_dir.mkdir(parents=True, exist_ok=True)
        stale = spill_dir / "out-1-2-dead.log"
        stale.write_text("old")
        os.utime(stale, (1, 1))
        json.loads(terminal_tool(
            "python3 -c \"[print('z'*90) for i in range(200)]\"", task_id="t-spill-4"))
        assert not stale.exists()

    @pytest.mark.platforms("linux")
    def test_failed_command_still_gets_spill(self, small_cap):
        r = json.loads(terminal_tool(
            "python3 -c \"[print('e'*90) for i in range(200)]; import sys; sys.exit(3)\"",
            task_id="t-spill-5"))
        assert r["exit_code"] == 3
        assert Path(r["full_output_path"]).exists()


class TestStrictSpillRedaction:
    """The spill tee gets a STRICTER pass than the model window: the full pattern set
    regardless of command class (G1), by-value registry scrub extended by the
    ``tool_output.spill_redaction_secret_names`` value-source, settled at every close —
    normal/timeout finalize, interrupt unwind (G2), background handoff (G2) — and
    fail-closed: a spill that cannot be proven redacted is unlinked, and a settled tee
    never re-opens for straggler drain writes (G3). Synthetic values only."""

    def test_strict_stricter_than_window_pass(self, monkeypatch):
        """G1: a JSON sensitive-key value stays raw in the command-aware window pass for a
        non-env-dump command but is masked by the strict spill pass."""
        monkeypatch.setattr("agent.redact_vault_values._VAULT_REDACTION_VALUES", {})
        from agent.redact import redact_spill_strict, redact_terminal_output
        synth = "SYNTHSPILLJSON0123456789abcdef"
        line = json.dumps({"token": synth})
        assert synth in redact_terminal_output(line, "cat config.json")
        assert synth not in redact_spill_strict(line)

    def test_strict_settlement_converges(self, monkeypatch):
        """Settlement runs the strict pass to a bounded fixpoint: one pass can orphan a JSON
        value (an earlier pass consumes an adjacent line's opening brace), so settlement must
        not depend on call ordering — the close settlement and the finalize re-pass reach the
        same fully masked text, and the settled text is stable."""
        monkeypatch.setattr("agent.redact_vault_values._VAULT_REDACTION_VALUES", {})
        from agent.redact import strict_redact_spill_text
        sample = (
            "Authorization: Bearer ghp_a1B2c3D4e5F6g7H8i9J0k1L2m3N4o5P6\n"
            "API_KEY=***\n"
            '"token": "SYNTHIDEMJSON0123456789"}\n'
            "postgresql://synthuser:***@db.example.com/x\n"
            "[print('pad', 'x' * 90) for i in range(200)]\n")
        settled = strict_redact_spill_text(sample)
        assert "SYNTHIDEMJSON0123456789" not in settled
        assert "SynthPw0123456789" not in settled
        assert "ghp_a1B2c3D4e5F6g7H8i9J0k1L2m3N4o5P6" not in settled
        assert settled == strict_redact_spill_text(settled)

    def test_registry_value_masked_in_spill(self, small_cap, monkeypatch):
        """A registered vault value is masked in the spill even echoed bare (regression for
        the by-value scrub the strict pass is built on)."""
        monkeypatch.setattr("agent.redact_vault_values._VAULT_REDACTION_VALUES", {})
        from agent.redact import register_vault_redaction_value
        synth = "SYNTHVAULTREGISTRY012345"
        register_vault_redaction_value(synth)
        r = json.loads(terminal_tool(
            f"python3 -c \"[print('{synth}', 'x' * 90) for _ in range(200)]\"",
            task_id="t-spill-strict-reg"))
        assert synth not in Path(r["full_output_path"]).read_text()

    def test_value_source_masks_unfetched_secret(self, small_cap, tmp_path, monkeypatch):
        """The incident class: a value the session never fetched, configured by NAME via
        ``tool_output.spill_redaction_secret_names``, is registered at settlement from the
        session env and masked in the spill. Also the loader invariant test for the new key
        (temp config.yaml → reader → behaviour)."""
        name, value = "SYNTH_UNFETCHED_SECRET", "SYNTHUNFETCHEDVALUE012345"
        (tmp_path / ".hermes").mkdir(parents=True, exist_ok=True)
        (tmp_path / ".hermes" / "config.yaml").write_text(
            "tool_output:\n"
            "  max_bytes: 2000\n"
            f"  spill_redaction_secret_names: [\"{name}\"]\n")
        monkeypatch.setenv(name, value)
        import tools.tool_output_limits as lim
        monkeypatch.setattr(lim, "_cached_spill_secret_names", {})
        from tools.tool_output_limits import get_spill_redaction_secret_names
        assert get_spill_redaction_secret_names() == [name]
        r = json.loads(terminal_tool(
            f"python3 -c \"[print('{value}', 'x' * 90) for _ in range(200)]\"",
            task_id="t-spill-strict-src"))
        assert value not in Path(r["full_output_path"]).read_text()

    def test_sensitive_key_json_masked_in_spill(self, small_cap):
        """A non-env-dump command's JSON token value is masked on disk though the window pass
        would keep it (the spill is an internal cache, not a fidelity artifact)."""
        synth = "SYNTHSPILLJSON0123456789abcdef"
        r = json.loads(terminal_tool(
            "python3 -c \"import json; "
            f"print(json.dumps({{'token': '{synth}'}})); "
            "[print('pad', 'x' * 90) for _ in range(200)]\"",
            task_id="t-spill-strict-json"))
        assert synth not in Path(r["full_output_path"]).read_text()

    def test_settled_spill_never_reopens(self, tmp_path, monkeypatch):
        """After settlement a straggler drain write must not recreate a raw spill, and a
        second close is a no-op."""
        monkeypatch.setattr("agent.redact_vault_values._VAULT_REDACTION_VALUES", {})
        from tools.environments.base_output import _BoundedOutputCollector
        synth = "SYNTHREOPENTEE0123456789"
        spill = tmp_path / "out-reopen.log"
        c = _BoundedOutputCollector(2000, spill_path=spill)
        c.append(f"SYNTH_TOKEN={synth}\n" + "x" * 3000)
        path = c.close_spill()
        assert path is not None
        settled = Path(path).read_text()
        assert synth not in settled
        c.append(f"SYNTH_TOKEN={synth}\n" + "y" * 3000)
        assert Path(path).read_text() == settled
        assert c.close_spill() is None

    def test_redaction_error_unlinks_spill(self, small_cap, tmp_path, monkeypatch):
        """Fail-closed: a redaction error unlinks the spill at BOTH settlement sites
        (close_spill and the finalize defense-in-depth pass)."""
        def boom(text):
            raise RuntimeError("synthetic redaction failure")
        monkeypatch.setattr("agent.redact.redact_spill_strict", boom)
        from tools.environments.base_output import _BoundedOutputCollector
        from tools.terminal_tool_result import _redact_spill_file
        spill1 = tmp_path / "out-boom-settle.log"
        c = _BoundedOutputCollector(2000, spill_path=spill1)
        c.append("x" * 3000)
        assert c.close_spill() is None
        assert not spill1.exists()
        spill2 = tmp_path / "out-boom-finalize.log"
        spill2.write_text("hello " * 100)
        assert _redact_spill_file(str(spill2), 600, "echo hi") == []
        assert not spill2.exists()

    @pytest.mark.platforms("linux")
    def test_interrupt_settles_spill(self, small_cap, tmp_path, monkeypatch):
        """G2 interrupt path: KeyboardInterrupt/SystemExit during the wait settles the spill
        (rewrites it strictly) instead of leaving the raw tee on disk."""
        from tools.environments import base
        from tools.environments.local import LocalEnvironment
        spill_dir = tmp_path / ".hermes" / "cache" / "terminal-output"
        real_touch = base.touch_activity_if_due

        def boom(state, label):
            real_touch(state, label)
            if spill_dir.is_dir() and any(spill_dir.glob("out-*.log")):
                raise SystemExit("synthetic interrupt")

        monkeypatch.setattr(base, "touch_activity_if_due", boom)
        synth = "SYNTHINTERRUPTTEE0123456789"
        env = LocalEnvironment(cwd=str(tmp_path))
        with pytest.raises(SystemExit):
            env.execute(
                "python3 -c \"import time; "
                f"[print('SYNTH_TOKEN={synth}', 'x' * 80, flush=True) for _ in range(200)]; "
                "time.sleep(5)\"",
                timeout=30, bounded_capture=True)
        files = list(spill_dir.glob("out-*.log"))
        assert files, "spill must survive settlement (rewritten), not silently vanish"
        assert synth not in files[0].read_text()

    @pytest.mark.platforms("linux")
    def test_handoff_settles_spill(self, small_cap, tmp_path, monkeypatch):
        """G2 background-handoff path: the spill is settled at close_spill during the
        handoff, so no raw tee is left for a process the registry now owns."""
        from tools.environments import base
        from tools.environments.local import LocalEnvironment
        spill_dir = tmp_path / ".hermes" / "cache" / "terminal-output"

        def fake_consume_yield(tid):
            return bool(tid) and spill_dir.is_dir() and any(spill_dir.glob("out-*.log"))

        monkeypatch.setattr(base, "consume_yield", fake_consume_yield)
        synth = "SYNTHHANDOFFTEE0123456789"
        env = LocalEnvironment(cwd=str(tmp_path))

        def handler(proc, render):
            return {"output": render, "returncode": None, "yielded": True}

        env.execute(
            "python3 -c \"import time; "
            f"[print('SYNTH_TOKEN={synth}', 'x' * 80, flush=True) for _ in range(200)]; "
            "time.sleep(5)\"",
            timeout=30, bounded_capture=True, yield_handler=handler)
        files = list(spill_dir.glob("out-*.log"))
        assert files, "handoff must leave a settled (not raw, not dropped) spill"
        assert synth not in files[0].read_text()
