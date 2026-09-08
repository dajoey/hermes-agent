# MOVED 2026-09-08: TestAgyReasoningDisable imports agent.agy_process_client,
# removed by the agy decommission (commit 71c815f4c7). History: git log this file.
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
