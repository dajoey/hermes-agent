"""The paid ``zai-balance`` rung is taken ONLY on a Z.ai weekly-wall 1310.

``only_on_provider_codes`` is an opt-in key on a fallback chain entry: an entry that carries it may
be taken only when the provider's own error-body ``code`` is one of the listed codes. Everything
else — a transport failure (no body at all), a 5-hour window (1308), a per-minute rate limit (1302),
a 5xx, an empty response, a tool-validation walk, a stall — must leave the paid rung alone, so the
run waits instead of spending the pay-as-you-go balance.

An entry WITHOUT the key is unchanged: every other provider's fallback behaviour is byte-for-byte
what it was (that is what test ``test_unkeyed_rung_is_unchanged`` is for).

The harness builds real ``openai`` exceptions out of ``httpx.Response`` objects with a JSON body, so
``extract_api_error_context`` and ``classify_api_error`` see exactly what a live Z.ai 429 gives them,
and drives the real walk site ``chat_completion_helpers.try_activate_fallback`` (the same entry point
``tests/agent/test_unattended_defer_on_rate_limit.py`` drives).
"""

from __future__ import annotations

import time
from types import SimpleNamespace
from unittest.mock import patch

import httpx
import pytest

from agent.error_classifier import FailoverReason
from agent import chat_completion_helpers as cch


BALANCE_ENTRY = {"provider": "zai-balance", "model": "glm-5.3-flash",
                 "base_url": "https://api.z.ai/api/paas/v4", "key_env": "Z_AI_API_KEY",
                 "only_on_provider_codes": ["1310"]}
PLAN_ENTRY = {"provider": "zai", "model": "glm-5.3", "base_url": "https://api.z.ai/api/coding/paas/v4"}


# --------------------------------------------------------------------------
# real provider errors
# --------------------------------------------------------------------------

def _zai_body(code, message):
    """The shape Z.ai's coding-plan endpoint answers with (verified from profiles/*/logs/agent.log)."""
    return {"error": {"code": code, "message": message}}


def _status_error(status, payload, headers=None):
    """A real ``openai.APIStatusError`` carrying ``payload`` as its parsed body."""
    request = httpx.Request("POST", "https://api.z.ai/api/coding/paas/v4/chat/completions")
    response = httpx.Response(status, json=payload, headers=headers or {}, request=request)
    from openai import APIStatusError
    return APIStatusError(f"Error code: {status}", response=response, body=payload)


def _connection_error():
    import openai
    request = httpx.Request("POST", "https://api.z.ai/api/coding/paas/v4/chat/completions")
    return openai.APIConnectionError(request=request)


WEEKLY_1310 = _status_error(429, _zai_body(
    "1310", "Weekly/Monthly Limit Exhausted. Your limit will reset at 2026-11-20 18:53:12"))
FIVE_HOUR_1308 = _status_error(429, _zai_body(
    "1308", "Usage limit reached for 5 hour. Your limit will reset at 2026-11-16 23:00:00"))
RATE_1302 = _status_error(429, _zai_body("1302", "Rate limit reached for requests"))
OVERLOAD_1305 = _status_error(429, _zai_body("1305", "The service may be temporarily overloaded, please try again later"))


@pytest.fixture(autouse=True)
def _no_ambient_worker_identity(monkeypatch):
    """No inherited kanban pins: the gated park hands its card a ``not_before``, so a test
    process running INSIDE a kanban worker (the normal case for a board worker lane) would
    otherwise park the worker's own card on the real board."""
    for var in ("HERMES_KANBAN_TASK", "HERMES_KANBAN_RUN_ID", "HERMES_KANBAN_DB"):
        monkeypatch.delenv(var, raising=False)
    yield


# --------------------------------------------------------------------------
# agent fixture
# --------------------------------------------------------------------------

def _agent(chain, *, index=0, failure_code=None, provider="zai", model="glm-5.3-flash"):
    ns = SimpleNamespace(
        provider=provider, model=model, base_url="https://api.z.ai/api/coding/paas/v4",
        _fallback_chain=list(chain), _fallback_index=index,
        _unavailable_fallback_keys=set(),
        _last_failure_code=failure_code, _gated_rung_skipped=False,
        _buffer_status=lambda *_a, **_k: None,
        _pending_fallback_notice=None,
        _rate_limit_backoff_count=0,
        _primary_runtime={"provider": provider},
    )
    # What AIAgent._buffer_fallback_notice / _buffer_diagnostic_status reduce to.
    ns._buffer_diagnostic_status = lambda *_a, **_k: None
    return ns


@pytest.fixture()
def no_activation(monkeypatch):
    """Any real activation is a failure: the walk must never reach bind_route_entry."""
    calls = []
    monkeypatch.setattr(cch, "_buffer_fallback_notice", lambda *a, **k: calls.append(a))

    def _boom(*a, **k):
        raise AssertionError("bind_route_entry reached: the gated rung was taken")

    monkeypatch.setattr("agent.route_binding.bind_route_entry", _boom)
    return calls


@pytest.fixture()
def activation(monkeypatch):
    """Let a real activation through, recording it."""
    seen = {"bound": [], "notices": []}
    monkeypatch.setattr("agent.route_binding.bind_route_entry",
                        lambda agent, fb, prov, mod: (seen["bound"].append((prov, mod)) or
                                                      (agent.model, agent.provider)))
    monkeypatch.setattr(cch, "_buffer_fallback_notice", lambda agent, msg: seen["notices"].append(msg))
    monkeypatch.setattr(cch, "_log_fallback_activated", lambda *a, **k: None)
    monkeypatch.setattr(cch, "_reset_stale_streak", lambda *a, **k: None)
    monkeypatch.setattr("agent.native_compaction.resolve_native_compaction_capabilities", lambda **k: None)
    monkeypatch.setattr("hermes_cli.observability.shared_metrics_events.record_fallback", lambda **k: None)
    return seen


# --------------------------------------------------------------------------
# extract_api_error_context: the provider code, beside the untouched reason
# --------------------------------------------------------------------------

@pytest.mark.parametrize("exc,want", [
    (WEEKLY_1310, "1310"),
    (FIVE_HOUR_1308, "1308"),
    (RATE_1302, "1302"),
    (OVERLOAD_1305, "1305"),
])
def test_provider_code_is_the_body_code_as_a_string(exc, want):
    from agent.agent_runtime_helpers import extract_api_error_context
    assert extract_api_error_context(exc).get("provider_code") == want


def test_integer_body_code_still_yields_a_string_provider_code():
    """Z.ai has answered with an int code before; ``reason`` drops it (strings only) and must keep doing so."""
    from agent.agent_runtime_helpers import extract_api_error_context
    ctx = extract_api_error_context(_status_error(429, {"error": {"code": 1310, "message": "exhausted"}}))
    assert ctx.get("provider_code") == "1310"
    assert "reason" not in ctx


def test_transport_failure_has_no_provider_code():
    from agent.agent_runtime_helpers import extract_api_error_context
    assert extract_api_error_context(_connection_error()).get("provider_code") is None


def test_reason_is_unchanged_for_every_provider():
    """REGRESSION GUARD: adding provider_code must not move ``reason`` for anyone."""
    from agent.agent_runtime_helpers import extract_api_error_context
    assert extract_api_error_context(WEEKLY_1310)["reason"] == "1310"
    assert extract_api_error_context(FIVE_HOUR_1308)["reason"] == "1308"
    assert extract_api_error_context(_status_error(429, {"error": {"type": "rate_limit_error", "message": "x"}}))["reason"] == "rate_limit_error"
    # A top-level string error IS the reason today (recorded so the guard is a guard, not a wish).
    assert extract_api_error_context(_status_error(429, {"error": "plain string"}))["reason"] == "plain string"


# --------------------------------------------------------------------------
# rung_allowed: the one pure predicate every walker shares
# --------------------------------------------------------------------------

@pytest.mark.parametrize("code,allowed", [
    ("1310", True), ("1308", False), ("1302", False), ("1305", False), (None, False), ("", False),
])
def test_kayed_rung_only_on_a_listed_code(code, allowed):
    assert cch.rung_allowed(BALANCE_ENTRY, code) is allowed


def test_unkeyed_rung_is_allowed_for_any_failure_including_no_code():
    assert cch.rung_allowed(PLAN_ENTRY, None) is True
    assert cch.rung_allowed({"provider": "venice", "model": "m"}, "1308") is True


def test_fails_closed_on_a_missing_failure_code():
    assert cch.rung_allowed(BALANCE_ENTRY, None) is False


def test_a_numeric_code_matches_the_string_list():
    assert cch.rung_allowed(BALANCE_ENTRY, 1310) is True


# --------------------------------------------------------------------------
# main chain walk site
# --------------------------------------------------------------------------

def test_stale_kill_then_connection_error_takes_no_balance_rung(no_activation):
    """(a) the replay that caused 47 of the 48 paid walks: stale kill, then APIConnectionError #2."""
    agent = _agent([BALANCE_ENTRY], failure_code=None, provider="zai")
    assert cch.try_activate_fallback(agent, FailoverReason.timeout) is False
    assert agent._fallback_index == 0
    assert agent._gated_rung_skipped is True
    assert no_activation == []


@pytest.mark.parametrize("code", ["1308", "1302", "1305"])
def test_five_hour_rate_and_overload_codes_never_take_the_paid_rung(no_activation, code):
    """(b) 1308 (5-hour), 1302 (rate) and 1305 (overload) all leave the rung alone."""
    agent = _agent([BALANCE_ENTRY], failure_code=code)
    assert cch.try_activate_fallback(agent, FailoverReason.rate_limit) is False
    assert agent._fallback_index == 0
    assert no_activation == []


def test_weekly_wall_1310_takes_the_paid_rung_in_the_same_call(activation):
    """(c) the only code that may spend the balance, and it must work right now."""
    agent = _agent([BALANCE_ENTRY], failure_code="1310")
    assert cch.try_activate_fallback(agent, FailoverReason.rate_limit) is True
    assert agent._fallback_index == 1
    assert activation["bound"] == [("zai-balance", "glm-5.3-flash")]


def test_a_gated_skip_does_not_use_up_the_chain(activation):
    """(c) a 1308 first, then a 1310 in the SAME turn, still reaches the rung."""
    agent = _agent([BALANCE_ENTRY], failure_code="1308")
    assert cch.try_activate_fallback(agent, FailoverReason.rate_limit) is False
    assert agent._fallback_index == 0
    agent._last_failure_code = "1310"                 # the provider is retried and now says 1310
    assert cch.try_activate_fallback(agent, FailoverReason.rate_limit) is True
    assert agent._fallback_index == 1


def test_gated_walk_arms_no_cooldown_and_buffers_no_notice(no_activation):
    """(k) a walk that cannot happen must not announce itself or arm a cooldown."""
    agent = _agent([BALANCE_ENTRY], failure_code="1308")
    assert cch.try_activate_fallback(agent, FailoverReason.rate_limit) is False
    assert no_activation == []
    assert getattr(agent, "_rate_limited_until", None) in (None, 0)


def test_unkeyed_rung_is_unchanged(activation):
    """(f) the same failure with an unkeyed rung takes it, exactly as before this change."""
    agent = _agent([PLAN_ENTRY], failure_code=None)
    assert cch.try_activate_fallback(agent, FailoverReason.timeout) is True
    assert agent._fallback_index == 1


def test_plan_rung_then_paid_rung_still_reaches_the_plan_rung(activation):
    """The shipped chain: plan first, paid last. A 1308 takes the plan rung and stops there."""
    agent = _agent([PLAN_ENTRY, BALANCE_ENTRY], failure_code="1308")
    assert cch.try_activate_fallback(agent, FailoverReason.rate_limit) is True
    assert activation["bound"] == [("zai", "glm-5.3")]
    assert agent._fallback_index == 1


def test_unavailable_plan_rung_then_gated_paid_rung_does_not_activate(no_activation):
    """(l) the unkeyed rung is already skipped; the keyed one gates and the index still points at it."""
    agent = _agent([PLAN_ENTRY, BALANCE_ENTRY], failure_code="1308")
    agent._unavailable_fallback_keys.add(cch._fallback_entry_key(PLAN_ENTRY))
    assert cch.try_activate_fallback(agent, FailoverReason.rate_limit) is False
    assert agent._fallback_index == 1                     # still pointing at the keyed rung
    assert no_activation == []
    agent._last_failure_code = "1310"
    assert cch.pending_fallback_rungs(agent) is True      # and a real 1310 would still take it


def test_pending_fallback_is_false_for_a_gated_chain(no_activation):
    """(k) the 'trying fallback...' status is gated by the same predicate."""
    agent = _agent([BALANCE_ENTRY], failure_code="1308")
    assert cch.pending_fallback_rungs(agent) is False
    agent._last_failure_code = "1310"
    assert cch.pending_fallback_rungs(agent) is True


def test_agent_has_pending_fallback_uses_the_same_predicate():
    """The AIAgent method the terminal sites call must agree with the predicate."""
    import run_agent
    agent = run_agent.AIAgent.__new__(run_agent.AIAgent)
    agent._fallback_chain = [BALANCE_ENTRY]
    agent._fallback_index = 0
    agent._last_failure_code = "1308"
    assert agent._has_pending_fallback() is False
    agent._last_failure_code = "1310"
    assert agent._has_pending_fallback() is True


# --------------------------------------------------------------------------
# auxiliary walkers (16 of the 17 rungs of an ordinary profile)
# --------------------------------------------------------------------------

@pytest.fixture()
def aux_env(monkeypatch):
    """A configured auxiliary fallback_chain, with entry resolution stubbed out."""
    from agent import auxiliary_client as aux
    monkeypatch.setattr(aux, "_task_minimum_context_length", lambda task: 0)
    monkeypatch.setattr(aux, "_is_provider_unhealthy", lambda *a, **k: False)
    monkeypatch.setattr(aux, "_context_too_small", lambda *a, **k: None)
    monkeypatch.setattr(aux, "_resolve_fallback_entry",
                        lambda entry: (SimpleNamespace(base_url=entry.get("base_url") or ""), entry.get("model")))
    monkeypatch.setattr(aux, "_get_auxiliary_task_config",
                        lambda task: {"fallback_chain": list(_AUX_CHAIN)})
    return aux


_AUX_CHAIN = [BALANCE_ENTRY]


def _aux_chain(monkeypatch, aux, entries):
    monkeypatch.setattr(aux, "_get_auxiliary_task_config",
                        lambda task: {"fallback_chain": list(entries)})


def test_aux_walker_takes_the_rung_only_on_1310(aux_env, monkeypatch):
    """(e) 1310 selects the rung; 1308, a connection error and no code all skip it."""
    aux = aux_env
    client, model, label = aux._try_configured_fallback_chain(
        "compression", "anthropic", failure_code="1310")
    assert client is not None and label == "fallback_chain[0](zai-balance)"
    for code in ("1308", "1302", None):
        _aux_chain(monkeypatch, aux, _AUX_CHAIN)
        client, model, label = aux._try_configured_fallback_chain(
            "compression", "anthropic", failure_code=code)
        assert (client, model, label) == (None, None, ""), f"code {code!r} must not take the paid rung"
    # An entry with no key is unaffected by a missing code.
    _aux_chain(monkeypatch, aux, [PLAN_ENTRY])
    client, model, label = aux._try_configured_fallback_chain("compression", "anthropic", failure_code=None)
    assert label == "fallback_chain[0](zai)"


def test_aux_main_chain_walker_is_gated_too(aux_env, monkeypatch):
    """The main-chain aux walker (provider: auto) uses the same rule."""
    aux = aux_env
    import hermes_cli.config as hcc
    import hermes_cli.fallback_config as hfc
    monkeypatch.setattr(hfc, "get_fallback_chain", lambda cfg: [dict(BALANCE_ENTRY)])
    monkeypatch.setattr(hcc, "load_config_readonly", dict)
    assert aux._try_main_fallback_chain("compression", "anthropic", failure_code="1308") == (None, None, "")
    client, _model, label = aux._try_main_fallback_chain("compression", "anthropic", failure_code="1310")
    assert client is not None and label == "zai-balance"   # the walker labels by provider


def test_payment_fallback_never_reaches_the_paid_route_without_1310(monkeypatch):
    """(j) the discovery walk picks providers by label, so it needs its own copy of the rule."""
    from agent import auxiliary_client as aux
    monkeypatch.setattr(aux, "_read_main_provider", lambda: "auto")
    monkeypatch.setattr(aux, "_discovery_chain_allowed", lambda *a, **k: True)
    monkeypatch.setattr(aux, "_custom_health_base_url", lambda *a, **k: "")
    monkeypatch.setattr(aux, "_is_provider_unhealthy", lambda *a, **k: False)
    monkeypatch.setattr(aux, "_get_provider_chain",
                        lambda: [("zai-balance", lambda: (SimpleNamespace(base_url=""), "glm-5.3-flash"))])

    assert aux._try_payment_fallback("anthropic", "compression", failure_code=None) == (None, None, "")
    assert aux._try_payment_fallback("anthropic", "compression", failure_code="1308") == (None, None, "")
    _client, model, label = aux._try_payment_fallback("anthropic", "compression", failure_code="1310")
    assert label == "zai-balance" and model == "glm-5.3-flash"


def test_main_agent_model_fallback_never_reaches_the_paid_route_without_1310(monkeypatch):
    """(j) same for the main-agent-model net."""
    from agent import auxiliary_client as aux
    monkeypatch.setattr(aux, "_read_main_provider", lambda: "zai-balance")
    monkeypatch.setattr(aux, "_read_main_model", lambda: "glm-5.3-flash")
    monkeypatch.setattr(aux, "_custom_health_base_url", lambda *a, **k: "")
    monkeypatch.setattr(aux, "_is_provider_unhealthy", lambda *a, **k: False)
    monkeypatch.setattr(aux, "resolve_provider_client",
                        lambda provider=None, model=None: (SimpleNamespace(base_url=""), model))

    assert aux._try_main_agent_model_fallback("anthropic", "compression", failure_code=None) == (None, None, "")
    assert aux._try_main_agent_model_fallback("anthropic", "compression", failure_code="1308") == (None, None, "")
    client, model, _label = aux._try_main_agent_model_fallback("anthropic", "compression", failure_code="1310")
    assert client is not None and model == "glm-5.3-flash"


# --------------------------------------------------------------------------
# compression stall retry: a stall carries no code, so a keyed rung is never usable
# --------------------------------------------------------------------------

def test_compression_stall_skips_the_paid_rung(monkeypatch):
    """(m) chain [[paid]] resolves no route; with an unkeyed rung ahead, that rung is used."""
    from agent import auxiliary_client as aux
    from agent import conversation_compression as cc
    monkeypatch.setattr(aux, "_fallback_entry_api_key", lambda entry: None)

    monkeypatch.setattr(aux, "_get_auxiliary_task_config",
                        lambda task: {"fallback_chain": [dict(BALANCE_ENTRY)]})
    assert cc.resolve_compression_fallback_route() is None

    monkeypatch.setattr(aux, "_get_auxiliary_task_config",
                        lambda task: {"fallback_chain": [dict(PLAN_ENTRY), dict(BALANCE_ENTRY)]})
    route = cc.resolve_compression_fallback_route()
    assert route is not None and route["label"] == "fallback_chain[0](zai)"


# --------------------------------------------------------------------------
# init-time walker
# --------------------------------------------------------------------------

def test_init_time_walker_never_takes_a_gated_rung(monkeypatch):
    """(g) resolution time has no provider failure, so a keyed rung cannot be unlocked."""
    from hermes_cli import runtime_provider as rp
    from hermes_cli.auth import AuthError
    from hermes_cli import fallback_config as hfc

    calls = []
    state = {"raise_primary": True}

    def _resolve(requested=None, target_model=None, explicit_base_url=None, explicit_api_key=None, **kw):
        calls.append(requested)
        if state["raise_primary"]:
            state["raise_primary"] = False
            raise AuthError("no credentials for the primary")
        return {"provider": "zai-balance", "model": "glm-5.3-flash", "api_key": "x", "base_url": ""}

    monkeypatch.setattr(rp, "resolve_runtime_provider", _resolve)
    monkeypatch.setattr(hfc, "get_fallback_chain", lambda cfg: [dict(BALANCE_ENTRY)])
    with pytest.raises(AuthError):
        rp.resolve_runtime_with_fallback({})
    assert len(calls) == 1, "a gated rung must not be resolved at init time"

    state["raise_primary"] = True
    monkeypatch.setattr(hfc, "get_fallback_chain", lambda cfg: [dict(PLAN_ENTRY)])
    runtime, _entry = rp.resolve_runtime_with_fallback({})
    assert runtime["provider"] == "zai-balance"
    assert len(calls) == 3, "the unkeyed rung must still be resolved"


def test_unknown_entry_key_survives_config_loading():
    """(i) the chain entry keeps only_on_provider_codes, and it still gates."""
    from hermes_cli.fallback_config import get_fallback_chain
    chain = get_fallback_chain({"fallback_providers": [dict(BALANCE_ENTRY)]})
    assert chain[0]["only_on_provider_codes"] == ["1310"]
    assert cch.rung_allowed(chain[0], "1308") is False
    assert cch.rung_allowed(chain[0], "1310") is True


# --------------------------------------------------------------------------
# the exhausted end: a gated walk PARKS the run, it does not fail it
# --------------------------------------------------------------------------

class _TurnAgent:
    """The attributes ``_unattended_deferred_result`` reads off a live agent."""

    def __init__(self, *, gated):
        self.provider, self.model = "zai", "glm-5.3"
        self.log_prefix = ""
        self._gated_rung_skipped = gated
        self._deferrals = []
        self._status = []

    def _flush_status_buffer(self):
        pass

    def _emit_status(self, message):
        self._status.append(message)


def test_gated_exhaustion_parks_and_is_not_a_plain_failure():
    """(n) the exhausted end returns a deferred, retryable result when the rung was GATED.

    Without this the card burns its failure budget on a provider window it did not cause: two
    runs and the dispatcher blocks it (DEFAULT_FAILURE_LIMIT = 2).
    """
    from agent import turn_recovery as tr
    from hermes_cli.config_defaults import GATED_DEFER_SECONDS
    agent = _TurnAgent(gated=True)
    before = time.time()
    result = tr.gated_exhaustion_deferred_result(
        agent, messages=[], api_call_count=3, classified=SimpleNamespace(reason=FailoverReason.rate_limit),
    )
    assert result is not None, "a gated exhaustion must be parked, not ended as a plain failure"
    assert result["failure_reason"] == "gated_rung_plan_window_waiting"
    assert result["failed"] is True and result["failure_retryable"] is True
    assert before + GATED_DEFER_SECONDS <= result["deferred_until"] <= time.time() + GATED_DEFER_SECONDS
    from agent.unattended_defer import get_deferral
    assert get_deferral(agent) == result["deferred_until"], "the card's re-queue time comes from the deferral"


def test_no_gated_rung_means_no_parking():
    """(o) a walk that was never gated keeps today's behaviour, in every direction."""
    from agent import turn_recovery as tr
    agent = _TurnAgent(gated=False)
    assert tr.gated_exhaustion_deferred_result(
        agent, messages=[], api_call_count=1, classified=SimpleNamespace(reason=FailoverReason.rate_limit),
    ) is None
    from agent.unattended_defer import get_deferral
    assert get_deferral(agent) is None
