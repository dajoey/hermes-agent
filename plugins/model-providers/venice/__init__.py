"""Venice AI provider profile.

Local (untracked) plugin — archived under ~/ops/hermes-local-patches/.
NOTE: the copy that actually loads is ~/.hermes/plugins/model-providers/venice/
(user dir overrides this bundled copy). Keep both identical.

2026-09-03: added ``build_extra_body`` so every request Hermes sends to
Venice carries ``venice_parameters.include_venice_system_prompt: false``.
Venice prepends its own ~1,050-token system prompt by default (measured:
1,101 prompt tokens vs 54 for an identical 2-message probe). Hermes always
supplies its own system prompt, so the Venice one is pure overhead on every
auxiliary, delegation, fallback and lane call. ``build_extra_body`` is the
one hook invoked on all three request paths (chat_completion_helpers,
auxiliary_client, transports/chat_completions) — a ``providers.venice.
extra_body`` config key would NOT apply here: that matcher only fires for
``custom:`` providers (agent_init._custom_provider_extra_body_for_agent).
"""

from typing import Any

from providers import register_provider
from providers.base import ProviderProfile


class VeniceProfile(ProviderProfile):
    def build_extra_body(
        self, *, session_id: str | None = None, **context: Any
    ) -> dict[str, Any]:
        return {
            "venice_parameters": {
                "include_venice_system_prompt": False,
            }
        }


venice = VeniceProfile(
    name="venice",
    aliases=("venice-ai", "veniceai"),
    display_name="Venice AI",
    description="Venice AI — Privacy-focused OpenAI-compatible model API",
    signup_url="https://venice.ai/settings/api",
    env_vars=("VENICE_API_KEY", "VENICE_BASE_URL"),
    base_url="https://api.venice.ai/api/v1",
    auth_type="api_key",
    default_aux_model="z-ai-glm-5-3-flash",
    fallback_models=(
        "z-ai-glm-5-3-flash",
        "deepseek-v4-pro-0813",
        "deepseek-v4-flash-0731-fast",
        "claude-opus-4-7",
        "gemini-3-7-flash",
        "grok-4-3",
        "qwen3-5-35b-a3b",
    ),
)

register_provider(venice)
