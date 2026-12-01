"""Assistant stage 2: the phone may claim a voice turn after the transcript.

turn_start with "hold": "transcript" makes the server wait (VOICE_HOLD_SECONDS)
for {"type": "turn_resolve", "action": "claim" | "continue"} before it runs the
agent. A plain turn_start behaves exactly as before.
"""

import pytest
from aiohttp.test_utils import TestClient, TestServer

from tests.gateway.test_voice_session_api import FAKE_AUDIO, _adapter, _app, _auth


def _wire(monkeypatch, adapter, ran):
    monkeypatch.setattr(adapter, "_voice_session_tts_available", lambda profile: False)

    async def _stt(profile, audio_bytes):
        return "call mom", None

    async def _agent(*, user_message, **_kw):
        ran.append(user_message)
        return {"final_response": "Sure."}, {"total_tokens": 1}

    monkeypatch.setattr(adapter, "_transcribe_voice_utterance", _stt)
    monkeypatch.setattr(adapter, "_run_agent", _agent)


async def _turn(ws, start):
    await ws.receive_json()  # ready
    await ws.send_json(start)
    await ws.send_bytes(FAKE_AUDIO)
    await ws.send_json({"type": "turn_end"})
    assert await ws.receive_json() == {"type": "transcript", "text": "call mom"}


@pytest.mark.asyncio
async def test_claim_ends_the_turn_without_running_the_agent(monkeypatch):
    adapter, ran = _adapter(), []
    _wire(monkeypatch, adapter, ran)
    async with TestClient(TestServer(_app(adapter))) as client:
        async with client.ws_connect("/api/voice/session?session_id=voice-session-fixture", headers=_auth()) as ws:
            await _turn(ws, {"type": "turn_start", "hold": "transcript"})
            await ws.send_json({"type": "turn_resolve", "action": "claim"})
            done = await ws.receive_json()
            assert done["type"] == "turn_done" and isinstance(done["latency_ms"], int)
            assert ran == []


@pytest.mark.asyncio
async def test_continue_runs_the_agent_as_usual(monkeypatch):
    adapter, ran = _adapter(), []
    _wire(monkeypatch, adapter, ran)
    async with TestClient(TestServer(_app(adapter))) as client:
        async with client.ws_connect("/api/voice/session?session_id=voice-session-fixture", headers=_auth()) as ws:
            await _turn(ws, {"type": "turn_start", "hold": "transcript"})
            await ws.send_json({"type": "turn_resolve", "action": "continue"})
            assert (await ws.receive_json())["type"] == "response_text"
            assert ran == ["call mom"]


@pytest.mark.asyncio
async def test_no_answer_never_runs_the_agent_and_says_so(monkeypatch):
    import gateway.platforms.api_server as server

    monkeypatch.setattr(server, "VOICE_HOLD_SECONDS", 0.2)
    adapter, ran = _adapter(), []
    _wire(monkeypatch, adapter, ran)
    async with TestClient(TestServer(_app(adapter))) as client:
        async with client.ws_connect("/api/voice/session?session_id=voice-session-fixture", headers=_auth()) as ws:
            await _turn(ws, {"type": "turn_start", "hold": "transcript"})
            err = await ws.receive_json()
            assert err["type"] == "error" and err["code"] == "hold_timeout"
            assert (await ws.receive_json())["type"] == "turn_done"
            assert ran == []
            # a late resolve is ignored and the next turn works
            await ws.send_json({"type": "turn_resolve", "action": "continue"})
            await ws.send_json({"type": "turn_start"})
            await ws.send_bytes(FAKE_AUDIO)
            await ws.send_json({"type": "turn_end"})
            assert (await ws.receive_json())["type"] == "transcript"
            assert (await ws.receive_json())["type"] == "response_text"
            assert ran == ["call mom"]


@pytest.mark.asyncio
async def test_disconnect_during_the_hold_runs_nothing(monkeypatch):
    import asyncio

    adapter, ran = _adapter(), []
    _wire(monkeypatch, adapter, ran)
    async with TestClient(TestServer(_app(adapter))) as client:
        async with client.ws_connect("/api/voice/session?session_id=voice-session-fixture", headers=_auth()) as ws:
            await _turn(ws, {"type": "turn_start", "hold": "transcript"})
        await asyncio.sleep(0.3)
    assert ran == []


@pytest.mark.asyncio
async def test_claim_then_next_turn_is_not_rejected(monkeypatch):
    adapter, ran = _adapter(), []
    _wire(monkeypatch, adapter, ran)
    async with TestClient(TestServer(_app(adapter))) as client:
        async with client.ws_connect("/api/voice/session?session_id=voice-session-fixture", headers=_auth()) as ws:
            await _turn(ws, {"type": "turn_start", "hold": "transcript"})
            await ws.send_json({"type": "turn_resolve", "action": "claim"})
            assert (await ws.receive_json())["type"] == "turn_done"
            await ws.send_json({"type": "turn_start"})
            await ws.send_bytes(FAKE_AUDIO)
            await ws.send_json({"type": "turn_end"})
            assert (await ws.receive_json())["type"] == "transcript"
            assert (await ws.receive_json())["type"] == "response_text"
            assert ran == ["call mom"]


@pytest.mark.asyncio
async def test_a_plain_turn_start_never_waits_and_ignores_a_stray_resolve(monkeypatch):
    adapter, ran = _adapter(), []
    _wire(monkeypatch, adapter, ran)
    async with TestClient(TestServer(_app(adapter))) as client:
        async with client.ws_connect("/api/voice/session?session_id=voice-session-fixture", headers=_auth()) as ws:
            await ws.receive_json()  # ready
            await ws.send_json({"type": "turn_resolve", "action": "claim"})  # no turn: ignored
            await ws.send_json({"type": "turn_start"})
            await ws.send_bytes(FAKE_AUDIO)
            await ws.send_json({"type": "turn_end"})
            assert (await ws.receive_json())["type"] == "transcript"
            assert (await ws.receive_json())["type"] == "response_text"
            assert ran == ["call mom"]


@pytest.mark.asyncio
async def test_an_empty_transcript_is_never_held(monkeypatch):
    adapter, ran = _adapter(), []
    _wire(monkeypatch, adapter, ran)

    async def _silence(profile, audio_bytes):
        return "", None

    monkeypatch.setattr(adapter, "_transcribe_voice_utterance", _silence)
    async with TestClient(TestServer(_app(adapter))) as client:
        async with client.ws_connect("/api/voice/session?session_id=voice-session-fixture", headers=_auth()) as ws:
            await ws.receive_json()
            await ws.send_json({"type": "turn_start", "hold": "transcript"})
            await ws.send_bytes(FAKE_AUDIO)
            await ws.send_json({"type": "turn_end"})
            assert await ws.receive_json() == {"type": "transcript", "text": ""}
            assert (await ws.receive_json())["type"] == "turn_done"
