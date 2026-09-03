"""Venice AI provider profile."""

from providers import register_provider
from providers.base import ProviderProfile

venice = ProviderProfile(
    name="venice",
    aliases=("venice-ai", "veniceai"),
    display_name="Venice AI",
    description="Venice AI — Privacy-focused OpenAI-compatible model API",
    signup_url="https://venice.ai/settings/api",
    env_vars=("VENICE_API_KEY", "VENICE_BASE_URL"),
    base_url="https://api.venice.ai/api/v1",
    auth_type="api_key",
    default_aux_model="deepseek-v4-flash-0731-fast",
    fallback_models=(
        "deepseek-v4-flash-0731-fast",
        "claude-opus-4-7",
        "gemini-3-7-flash",
        "grok-4-3",
        "qwen3-5-35b-a3b",
    ),
)

register_provider(venice)
