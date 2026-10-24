"""Unit tests for the verification-loop policy (agent/verify_hooks.py) and the
``pre_verify`` stop gate's scope (agent/turn_stop_gates._pre_verify_nudge).

The `pre_verify` user-hook aggregation lives in `hermes_cli.plugins`
(`get_pre_verify_continue_message`) and is tested in
`tests/hermes_cli/test_plugins.py`, alongside `get_pre_tool_call_block_message`.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from agent import turn_stop_gates, verify_hooks


class TestMaxVerifyNudges:
    def test_default_when_unset(self):
        assert (
            verify_hooks.max_verify_nudges({})
            == verify_hooks.DEFAULT_MAX_VERIFY_NUDGES
        )
        assert (
            verify_hooks.max_verify_nudges({"agent": {}})
            == verify_hooks.DEFAULT_MAX_VERIFY_NUDGES
        )

    def test_reads_and_coerces(self):
        assert verify_hooks.max_verify_nudges({"agent": {"max_verify_nudges": 5}}) == 5
        assert verify_hooks.max_verify_nudges({"agent": {"max_verify_nudges": "2"}}) == 2
        assert verify_hooks.max_verify_nudges({"agent": {"max_verify_nudges": -1}}) == 0

    def test_bad_value_falls_back(self):
        assert (
            verify_hooks.max_verify_nudges({"agent": {"max_verify_nudges": "x"}})
            == verify_hooks.DEFAULT_MAX_VERIFY_NUDGES
        )


class TestCodingVerifyGuidance:
    def test_enabled_by_default(self):
        assert (
            verify_hooks.coding_verify_guidance({})
            == verify_hooks.CODING_VERIFY_GUIDANCE
        )
        assert (
            verify_hooks.coding_verify_guidance({"agent": {}})
            == verify_hooks.CODING_VERIFY_GUIDANCE
        )

    def test_reads_truthy_config(self):
        cfg = {"agent": {"verify_guidance": "yes"}}
        assert verify_hooks.coding_verify_guidance(cfg) == verify_hooks.CODING_VERIFY_GUIDANCE

    def test_opt_out_via_config(self):
        off = {"agent": {"verify_guidance": False}}
        assert verify_hooks.coding_verify_guidance(off) is None


class TestPreVerifyEveryTurn:
    def test_off_by_default(self):
        assert verify_hooks.pre_verify_every_turn({}) is False
        assert verify_hooks.pre_verify_every_turn({"agent": {}}) is False

    def test_reads_truthy_config(self):
        assert verify_hooks.pre_verify_every_turn({"agent": {"pre_verify_every_turn": True}}) is True
        assert verify_hooks.pre_verify_every_turn({"agent": {"pre_verify_every_turn": "yes"}}) is True
        assert verify_hooks.pre_verify_every_turn({"agent": {"pre_verify_every_turn": "off"}}) is False


class TestPreVerifyNudgeScope:
    """``pre_verify`` fires after file edits; ``agent.pre_verify_every_turn`` extends it to
    reply-only turns (a gate on the answer itself), still bounded by ``max_verify_nudges``."""

    @pytest.fixture
    def calls(self, monkeypatch):
        seen = []

        def continue_message(**kwargs):
            seen.append(kwargs)
            return "rewrite the reply"

        monkeypatch.setattr("hermes_cli.lifecycle.has_hook", lambda name: name == "pre_verify")
        monkeypatch.setattr("hermes_cli.plugins.get_pre_verify_continue_message", continue_message)
        return seen

    @staticmethod
    def _config(monkeypatch, **agent_cfg):
        monkeypatch.setattr("hermes_cli.config.load_config", lambda: {"agent": agent_cfg})

    @staticmethod
    def _agent(*edited):
        return SimpleNamespace(_turn_file_mutation_paths=set(edited), _resolved_is_coding=False,
                               session_id="s1", platform="cli", model="m")

    def test_reply_only_turn_is_not_gated_by_default(self, monkeypatch, calls):
        self._config(monkeypatch)
        assert turn_stop_gates._pre_verify_nudge(self._agent(), "done", 0) is None
        assert calls == []

    def test_edit_turn_is_gated_as_before(self, monkeypatch, calls):
        self._config(monkeypatch)
        assert turn_stop_gates._pre_verify_nudge(self._agent("a.py"), "done", 0) == "rewrite the reply"
        assert calls[0]["changed_paths"] == ["a.py"]

    def test_every_turn_gates_a_reply_only_turn(self, monkeypatch, calls):
        self._config(monkeypatch, pre_verify_every_turn=True)
        assert turn_stop_gates._pre_verify_nudge(self._agent(), "done", 0) == "rewrite the reply"
        assert calls[0]["changed_paths"] == [] and calls[0]["final_response"] == "done"

    def test_every_turn_stays_bounded(self, monkeypatch, calls):
        self._config(monkeypatch, pre_verify_every_turn=True, max_verify_nudges=2)
        assert turn_stop_gates._pre_verify_nudge(self._agent(), "done", 2) is None
        assert calls == []
