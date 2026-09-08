"""Regression tests for kanban t_525a9e8c — thinking-eats-the-output-cap deaths.

Two structural fixes are pinned here:

1. Truncated tool-call arguments (a provider whose reasoning burns the whole
   output cap emits finish_reason=tool_calls with arguments cut off
   mid-JSON) used to exit immediately via _partial_exit("Response truncated
   due to output length limit") without ever consulting the fallback chain.
   Now: escalate to the fallback chain first (messages are clean — the
   broken response was never appended — so a bare ``continue`` re-issues
   against the new provider). No fallback configured → behavior unchanged.

2. The length-continuation ceiling (4 continuations, still no visible text)
   used to dead-end the same way. Now: escalate to the fallback chain before
   the ceiling exit. No fallback → unchanged ceiling behavior.

3. The agy (Antigravity CLI) process bridge ignored wire-level reasoning
   disables, so every length continuation re-thought at the slug's effort
   level. Now: ``extra_body.reasoning`` disable/none/minimal clamps
   ``--effort`` to low, and AgyProfile.build_extra_body passes the session
   reasoning config through instead of silently dropping it.
"""

from __future__ import annotations

import importlib.util
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from hermes_constants import FINISH_REASON_LENGTH

from tests.agent.test_run_agent import (
    _mock_assistant_msg,
    _mock_response,
    _mock_tool_call,
)


# ── shared fixtures ────────────────────────────────────────────────────────

@pytest.fixture()
def loop_agent():
    from run_agent import AIAgent

    with (
        patch("model_tools.get_tool_definitions", return_value=[]),
        patch("model_tools.check_toolset_requirements", return_value={}),
        patch("agent.process_bootstrap.OpenAI"),
    ):
        a = AIAgent(
            api_key="test-key-1234567890",
            base_url="https://openrouter.ai/api/v1",
            quiet_mode=True,
            skip_context_files=True,
            skip_memory=True,
        )
        a.client = MagicMock()
        a._cached_system_prompt = "You are helpful."
        a._use_prompt_caching = False
        a.compression_enabled = False
        a.save_trajectories = False
        return a


def _thinking_only_length_response():
    """finish_reason='length', zero visible content — the agy/gemini-3.8-flash-high
    shape from the incident (every call burns the cap on thinking)."""
    return SimpleNamespace(
        id="chatcmpl-thinking-exhausted",
        model="test/model",
        choices=[SimpleNamespace(
            index=0,
            message=_mock_assistant_msg(content=""),
            finish_reason=FINISH_REASON_LENGTH,
        )],
        usage=None,
    )


def _truncated_tool_args_response():
    """finish_reason='tool_calls' with arguments cut off mid-JSON — the real
    death shape from session 20260907_230913_452119 (the agy bridge reports
    stop/tool_calls, never length, so truncation surfaces as broken args)."""
    return _mock_response(
        content="",
        finish_reason="tool_calls",
        tool_calls=[_mock_tool_call(
            name="read_file",
            arguments='{"path": "/opt/docker/comp',  # cut off mid-JSON
        )],
    )


def _prime_valid_tool(agent):
    """The loop_agent fixture patches get_tool_definitions to [] so the agent
    starts with NO valid tool names; without this the truncated-args response
    routes down the invalid-NAME 3-strike path instead of the truncated-args
    refusal these tests pin (same priming as test_run_agent.py's truncated
    tool-call tests)."""
    agent.valid_tool_names.add("read_file")


def _run(agent, message, history=None):
    with (
        patch.object(agent, "_persist_session"),
        patch.object(agent, "_save_trajectory"),
        patch.object(agent, "_cleanup_task_resources"),
    ):
        return agent.run_conversation(message, conversation_history=history)


def _arm_fallback(agent, *, available=True):
    """Configure a one-rung fallback chain and a fake _try_activate_fallback
    that swaps in the 'new provider' without any network. Mirrors the pattern
    in test_partial_stream_finish_reason.py::test_tagged_stub_activates_fallback_first_pass."""
    agent._fallback_chain = (
        [{"provider": "openrouter", "model": "anthropic/claude-sonnet-4.7"}]
        if available else []
    )
    agent._fallback_index = 0
    calls = {"n": 0}

    def _fake_activate(reason=None):
        calls["n"] += 1
        agent._fallback_index = len(agent._fallback_chain)
        return True

    return calls, _fake_activate


# ── 1. truncated tool-args → fallback escalation ──────────────────────────

class TestTruncatedToolArgsFallback:
    def test_truncated_args_with_fallback_completes_on_fallback(self, loop_agent):
        """The incident path: cut-off tool arguments + a configured fallback
        chain must escalate to the fallback and deliver an answer — not exit
        with a silent status=error partial."""
        _prime_valid_tool(loop_agent)
        calls, fake_activate = _arm_fallback(loop_agent, available=True)
        loop_agent.client.chat.completions.create.side_effect = [
            _truncated_tool_args_response(),
            _mock_response(content="Answer from the fallback provider.", finish_reason="stop"),
        ]
        with patch.object(loop_agent, "_try_activate_fallback", side_effect=fake_activate):
            result = _run(loop_agent, "check the helm board")

        assert calls["n"] == 1, "truncated args must activate the fallback exactly once"
        assert result["completed"] is True
        assert result["final_response"] == "Answer from the fallback provider."

    def test_truncated_args_without_fallback_still_partial_exits(self, loop_agent):
        """Chain-gated: no fallback configured → the pre-fix partial exit is
        preserved verbatim (no crash, no infinite retry)."""
        _prime_valid_tool(loop_agent)
        calls, fake_activate = _arm_fallback(loop_agent, available=False)
        loop_agent.client.chat.completions.create.side_effect = [
            _truncated_tool_args_response(),
        ]
        with patch.object(loop_agent, "_try_activate_fallback", side_effect=fake_activate):
            result = _run(loop_agent, "check the helm board")

        assert calls["n"] == 0
        assert result["completed"] is False
        assert result["partial"] is True
        assert "cut off before it finished" in (result.get("error") or "")

    def test_truncated_args_fallback_exhaustion_keeps_partial_exit(self, loop_agent):
        """Fallback configured but activation fails (chain exhausted) → still
        the clear partial exit, never a silent death."""
        loop_agent._fallback_chain = [
            {"provider": "openrouter", "model": "anthropic/claude-sonnet-4.7"},
        ]
        loop_agent._fallback_index = 1  # already exhausted
        _prime_valid_tool(loop_agent)
        loop_agent.client.chat.completions.create.side_effect = [
            _truncated_tool_args_response(),
        ]
        result = _run(loop_agent, "check the helm board")

        assert result["completed"] is False
        assert result["partial"] is True
        assert "cut off before it finished" in (result.get("error") or "")


# ── 2. length-continuation ceiling → fallback escalation ──────────────────

class TestLengthCeilingFallback:
    def test_ceiling_with_fallback_completes_on_fallback(self, loop_agent):
        """The card's acceptance target: 4 thinking-only length truncations
        with a working fallback chain must end with a fallback answer, not
        'Response remained truncated after 4 continuation attempts'."""
        calls, fake_activate = _arm_fallback(loop_agent, available=True)
        loop_agent.client.chat.completions.create.side_effect = [
            *(_thinking_only_length_response() for _ in range(4)),
            _mock_response(content="Rescued by the fallback.", finish_reason="stop"),
        ]
        with patch.object(loop_agent, "_try_activate_fallback", side_effect=fake_activate):
            result = _run(loop_agent, "write me a long report")

        assert calls["n"] == 1, "ceiling must activate the fallback exactly once"
        assert result["completed"] is True
        assert result["final_response"] == "Rescued by the fallback."

    def test_ceiling_without_fallback_keeps_ceiling_exit(self, loop_agent):
        """Chain-gated: no fallback → the ceiling exit with the actionable
        user-facing message is preserved (existing behavior)."""
        loop_agent._fallback_chain = []
        loop_agent._fallback_index = 0
        loop_agent.client.chat.completions.create.side_effect = [
            _thinking_only_length_response() for _ in range(4)
        ]
        result = _run(loop_agent, "write me a long report")

        assert result["completed"] is False
        assert result["partial"] is True
        assert "truncated after 4 continuation attempts" in (result.get("error") or "")
        assert result["final_response"], "ceiling exit must still surface a message"


# ── 3. agy bridge: reasoning disable reaches --effort ─────────────────────

_AGY_RESULT_STDOUT = (
    '{"event":"result","result":'
    '{"status":"SUCCESS","response":"ok","usage":{"input_tokens":1,"output_tokens":1,"total_tokens":2}}}\n'
)


class TestAgyReasoningDisable:
    """agent/agy_process_client.py — _reasoning_disable_from_kwargs + the
    effort clamp in _create_chat_completion."""

    def test_reasoning_disable_detected_from_extra_body(self):
        from agent.agy_process_client import _reasoning_disable_from_kwargs
        assert _reasoning_disable_from_kwargs(
            {"extra_body": {"reasoning": {"enabled": False}}}) is True
        assert _reasoning_disable_from_kwargs(
            {"extra_body": {"reasoning": {"effort": "none"}}}) is True
        assert _reasoning_disable_from_kwargs(
            {"extra_body": {"reasoning": {"effort": "Minimal"}}}) is True

    def test_reasoning_disable_not_detected_for_normal_configs(self):
        from agent.agy_process_client import _reasoning_disable_from_kwargs
        assert _reasoning_disable_from_kwargs(
            {"extra_body": {"reasoning": {"enabled": True, "effort": "high"}}}) is False
        assert _reasoning_disable_from_kwargs({"extra_body": {}}) is False
        assert _reasoning_disable_from_kwargs({}) is False
        assert _reasoning_disable_from_kwargs(None) is False

    def test_effort_clamp_hits_the_agy_argv(self):
        """The disable must actually change the spawned agy argv: a -high
        slug + wire-level reasoning disable → --effort low (not high)."""
        from agent.agy_process_client import AgyProcessClient
        with patch("agent.agy_process_client.subprocess.Popen") as popen:
            popen.return_value.communicate.return_value = (_AGY_RESULT_STDOUT, "")
            client = AgyProcessClient()
            client._create_chat_completion(
                model="gemini-3.8-flash-high",
                messages=[{"role": "user", "content": "hi"}],
                extra_body={"reasoning": {"enabled": False, "effort": "none"}},
            )
            argv = popen.call_args[0][0]
        assert "--effort" in argv and argv[argv.index("--effort") + 1] == "low", (
            f"reasoning disable must clamp --effort to low, got argv: {argv}"
        )

    def test_slug_effort_untouched_without_disable(self):
        """No reasoning config → slug suffix stays the default (Joey's alias
        decision, sibling card t_a42966a4, is not pre-empted here)."""
        from agent.agy_process_client import AgyProcessClient
        with patch("agent.agy_process_client.subprocess.Popen") as popen:
            popen.return_value.communicate.return_value = (_AGY_RESULT_STDOUT, "")
            client = AgyProcessClient()
            client._create_chat_completion(
                model="gemini-3.8-flash-high",
                messages=[{"role": "user", "content": "hi"}],
            )
            argv = popen.call_args[0][0]
        assert argv[argv.index("--effort") + 1] == "high", (
            f"slug effort must be untouched without a disable, got argv: {argv}"
        )

    def test_build_extra_body_passes_reasoning_config_through(self):
        """plugins/model-providers/agy — the profile must no longer silently
        drop the reasoning config (snapshot/restore the registry so loading
        the plugin here cannot pollute other tests)."""
        import providers as _providers
        registry_before = dict(_providers._REGISTRY)
        aliases_before = dict(_providers._ALIASES)
        try:
            spec = importlib.util.spec_from_file_location(
                "agy_plugin_under_test",
                str(_repo_root() / "plugins" / "model-providers" / "agy" / "__init__.py"),
            )
            assert spec and spec.loader
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            profile = mod.agy_profile
            out = profile.build_extra_body(
                reasoning_config={"enabled": False, "effort": "none"})
            assert out == {"reasoning": {"enabled": False, "effort": "none"}}
            assert profile.build_extra_body(reasoning_config=None) == {}
            assert profile.build_extra_body(reasoning_config={}) == {}
        finally:
            _providers._REGISTRY.clear()
            _providers._REGISTRY.update(registry_before)
            _providers._ALIASES.clear()
            _providers._ALIASES.update(aliases_before)


def _repo_root():
    from pathlib import Path
    return Path(__file__).resolve().parents[2]
