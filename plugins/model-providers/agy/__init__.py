"""agy (Antigravity CLI) external-process provider.

Drives `agy --mode plan --output-format stream-json -p <prompt>` as a child process,
one per request. Read-only plan mode with a settings.json deny rule means agy's own
agent tools (run_command, file ops, browser) can never hang the bridge on a permission
prompt — they return an error the model sees as a denied action.
"""
from typing import Any

from providers import register_provider
from providers.base import ProviderProfile


class AgyProfile(ProviderProfile):
    """Antigravity CLI as an external-process provider."""

    def create_client(self, **client_kwargs: Any) -> Any:
        from agent.agy_process_client import AgyProcessClient
        return AgyProcessClient(**client_kwargs)

    def fetch_models(self, *, api_key=None, base_url=None, timeout: float = 8.0):
        return None

    def build_extra_body(
        self, *, reasoning_config: dict | None = None, **context: Any
    ) -> dict[str, Any]:
        # Pass the session reasoning config through as ``extra_body.reasoning`` even
        # though supports_reasoning is False for this provider (agy://local is not a
        # reasoning-capable OpenRouter family). The process client reads it to map a
        # reasoning disable / low effort onto ``agy --effort`` (the slug suffix stays
        # the default when no config is set). Without this the one-shot
        # continuation override can never reach the bridge and every length
        # continuation re-thinks at the slug's effort level (kanban t_525a9e8c).
        if isinstance(reasoning_config, dict) and reasoning_config:
            return {"reasoning": reasoning_config}
        return {}


agy_profile = AgyProfile(
    name="agy",
    aliases=("antigravity", "antigravity-cli"),
    api_mode="chat_completions",
    env_vars=(),
    base_url="agy://local",
    auth_type="external_process",
    process_command="agy",
    process_args=("--mode", "plan", "--output-format", "stream-json", "--print-timeout", "300s"),
    process_command_env_vars=("HERMES_AGY_COMMAND",),
    process_args_env_var="HERMES_AGY_ARGS",
    default_aux_model="gemini-3.8-flash-high",
)

register_provider(agy_profile)
