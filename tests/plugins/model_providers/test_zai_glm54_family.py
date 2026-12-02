"""GLM-5.4 is a GLM-5.3-family model: same 1M window, same low..max effort ladder, thinking always on.

docs.z.ai/guides/llm/glm-5.4: 1M context, ``thinking.type`` only supports ``enabled``, reasoning_effort
recommended ``max``; live on api.z.ai/api/coding/paas/v4 low, high and max are accepted. Without these
entries the ``glm`` 202,752 catch-all wins and the configured effort never reaches the wire.
"""

from __future__ import annotations

import pytest

from agent import reasoning_effort as re_
from agent.model_metadata import DEFAULT_CONTEXT_LENGTHS, get_model_context_length


@pytest.fixture
def zai_profile():
    import model_tools  # plugin discovery registers the zai profile
    import providers

    profile = providers.get_provider_profile("zai")
    assert profile is not None
    return profile


@pytest.mark.parametrize("model", ["glm-5.4", "z-ai/glm-5.4", "z-ai-glm-5-4"])
def test_glm_5_4_resolves_the_1m_window_not_the_glm_catch_all(model):
    assert DEFAULT_CONTEXT_LENGTHS["glm-5.4"] == 1_048_576
    assert get_model_context_length(model, provider="custom") == 1_048_576


@pytest.mark.parametrize(("effort", "expected"), [("low", "low"), ("high", "high"), ("max", "max"), ("xhigh", "max")])
@pytest.mark.parametrize("model", ["glm-5.4", "z-ai/glm-5.4", "glm-5-4", "glm-5p4"])
def test_glm_5_4_effort_reaches_the_wire(zai_profile, model, effort, expected):
    extra_body, top_level = zai_profile.build_api_kwargs_extras(
        reasoning_config={"enabled": True, "effort": effort}, model=model)
    assert extra_body == {"thinking": {"type": "enabled", "clear_thinking": False}}
    assert top_level == {"reasoning_effort": expected}


def test_glm_5_4_disabled_thinking_becomes_enabled_plus_low(zai_profile):
    extra_body, top_level = zai_profile.build_api_kwargs_extras(reasoning_config={"enabled": False}, model="glm-5.4")
    assert extra_body == {"thinking": {"type": "enabled", "clear_thinking": False}}
    assert top_level == {"reasoning_effort": "low"}


def test_glm_5_4_plain_paas_gets_the_glm53_vocabulary():
    assert re_.zai_plain_paas_glm53_efforts("https://api.z.ai/api/paas/v4", "glm-5.4") == re_.ZAI_PAAS_GLM53_EFFORTS
    assert re_.zai_plain_paas_glm53_efforts("https://api.z.ai/api/coding/paas/v4", "glm-5.4") is None
