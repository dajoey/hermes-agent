"""BE6 (t_c6801e90): realtime duplex voice-mode streaming route.

Exercises ``GET /api/voice/session`` -- a WebSocket that streams raw mic
audio for one utterance, transcribes it, runs exactly one agent turn on an
existing server session, and streams the reply back as text plus (when a
server TTS provider is available) one synthesized audio clip.
"""

import json

import pytest
from aiohttp import WSMsgType, web
from aiohttp.test_utils import TestClient, TestServer

from gateway.config import PlatformConfig
from gateway.platforms.api_server import (
    VOICE_SESSION_MAX_UTTERANCE_BYTES,
    APIServerAdapter,
)

API_KEY = "-".join(("fixture", "voice", "session", "api", "key", "123"))
FAKE_AUDIO = b"\x00\x01\x02\x03" * 100


class _SessionDB:
    def __init__(self):
        self.sessions = {
            "voice-session-fixture": {
                "id": "voice-session-fixture",
                "source": "api_server",
                "model": None,
            },
        }

    def get_session(self, session_id):
        return self.sessions.get(session_id)

    def get_messages_as_conversation(self, session_id):
        return []


def _adapter(*, key=API_KEY, realtime_enabled=True):
    adapter = APIServerAdapter(
        PlatformConfig(enabled=True, extra={"key": key} if key else {})
    )
    adapter._session_db = _SessionDB()

    # The session store moved off ``_session_db``; stub the two lookups the
    # voice route makes so the fixture session still resolves.
    async def _get_existing(session_id):
        row = adapter._session_db.get_session(session_id)
        if row is None:
            return None, web.Response(status=404)
        return row, None

    async def _history(session_id):
        return []

    adapter._get_existing_session_or_404 = _get_existing
    adapter._conversation_history_for_session = _history
    adapter._voice_realtime_enabled = lambda: realtime_enabled
    return adapter


def _app(adapter):
    app = web.Application()
    app.router.add_get("/api/voice/session", adapter._handle_voice_session)
    app.router.add_get("/v1/capabilities", adapter._handle_capabilities)
    return app


def _auth():
    return {"Authorization": f"Bearer {API_KEY}"}


@pytest.mark.asyncio
async def test_disabled_by_default_returns_404(monkeypatch):
    adapter = _adapter(realtime_enabled=False)
    async with TestClient(TestServer(_app(adapter))) as client:
        resp = await client.get(
            "/api/voice/session?session_id=voice-session-fixture", headers=_auth()
        )
        assert resp.status == 404


@pytest.mark.asyncio
async def test_capabilities_reflect_the_live_flag():
    adapter = _adapter(realtime_enabled=True)
    async with TestClient(TestServer(_app(adapter))) as client:
        resp = await client.get("/v1/capabilities", headers=_auth())
        data = await resp.json()
    assert data["features"]["realtime_voice"] is True
    assert data["endpoints"]["voice_session"] == {
        "method": "GET",
        "path": "/api/voice/session",
        "protocol": "websocket",
    }


@pytest.mark.asyncio
async def test_missing_session_id_is_400():
    adapter = _adapter()
    async with TestClient(TestServer(_app(adapter))) as client:
        resp = await client.get("/api/voice/session", headers=_auth())
        assert resp.status == 400


@pytest.mark.asyncio
async def test_unknown_session_is_404():
    adapter = _adapter()
    async with TestClient(TestServer(_app(adapter))) as client:
        resp = await client.get(
            "/api/voice/session?session_id=does-not-exist", headers=_auth()
        )
        assert resp.status == 404


@pytest.mark.asyncio
async def test_missing_or_bad_auth_is_rejected():
    adapter = _adapter()
    async with TestClient(TestServer(_app(adapter))) as client:
        resp = await client.get(
            "/api/voice/session?session_id=voice-session-fixture"
        )
        assert resp.status == 401
        resp = await client.get(
            "/api/voice/session?session_id=voice-session-fixture",
            headers={"Authorization": "Bearer wrong-key"},
        )
        assert resp.status == 401


@pytest.mark.asyncio
async def test_full_round_trip_text_only(monkeypatch):
    """End-to-end: turn_start -> audio -> turn_end yields transcript + reply.

    TTS is forced unavailable so this test exercises the pure text path
    (the acceptance-criteria-required round trip works with or without
    server TTS being configured).
    """
    adapter = _adapter()
    monkeypatch.setattr(adapter, "_voice_session_tts_available", lambda profile: False)

    async def _fake_transcribe(profile, audio_bytes):
        assert audio_bytes == FAKE_AUDIO
        return "hello hermes", None

    monkeypatch.setattr(adapter, "_transcribe_voice_utterance", _fake_transcribe)

    async def _fake_run_agent(*, user_message, conversation_history, session_id, route, session_model):
        assert user_message == "hello hermes"
        assert session_id == "voice-session-fixture"
        return {"final_response": "Hello back!"}, {"total_tokens": 12}

    monkeypatch.setattr(adapter, "_run_agent", _fake_run_agent)

    async with TestClient(TestServer(_app(adapter))) as client:
        async with client.ws_connect(
            "/api/voice/session?session_id=voice-session-fixture", headers=_auth()
        ) as ws:
            ready = await ws.receive_json()
            assert ready == {
                "type": "ready",
                "session_id": "voice-session-fixture",
                "tts": "none",
            }

            await ws.send_json({"type": "turn_start"})
            await ws.send_bytes(FAKE_AUDIO)
            await ws.send_json({"type": "turn_end"})

            transcript = await ws.receive_json()
            assert transcript == {"type": "transcript", "text": "hello hermes"}

            response_text = await ws.receive_json()
            assert response_text == {"type": "response_text", "text": "Hello back!"}

            tts_status = await ws.receive_json()
            assert tts_status == {"type": "tts_unavailable"}

            done = await ws.receive_json()
            assert done["type"] == "turn_done"
            assert isinstance(done["latency_ms"], int)

            await ws.send_json({"type": "stop"})
            closing = await ws.receive()
            assert closing.type in (WSMsgType.CLOSE, WSMsgType.CLOSED)


@pytest.mark.asyncio
async def test_full_round_trip_with_server_tts(monkeypatch):
    adapter = _adapter()
    monkeypatch.setattr(adapter, "_voice_session_tts_available", lambda profile: True)

    async def _fake_transcribe(profile, audio_bytes):
        return "play me back", None

    monkeypatch.setattr(adapter, "_transcribe_voice_utterance", _fake_transcribe)

    async def _fake_run_agent(**kwargs):
        return {"final_response": "Sure, here you go."}, {}

    monkeypatch.setattr(adapter, "_run_agent", _fake_run_agent)

    async def _fake_synthesize(profile, text):
        assert text == "Sure, here you go."
        return "audio/mpeg", b"FAKE-MP3-BYTES"

    monkeypatch.setattr(adapter, "_synthesize_voice_reply", _fake_synthesize)

    async with TestClient(TestServer(_app(adapter))) as client:
        async with client.ws_connect(
            "/api/voice/session?session_id=voice-session-fixture", headers=_auth()
        ) as ws:
            ready = await ws.receive_json()
            assert ready["tts"] == "server"

            await ws.send_json({"type": "turn_start"})
            await ws.send_bytes(FAKE_AUDIO)
            await ws.send_json({"type": "turn_end"})

            assert (await ws.receive_json())["type"] == "transcript"
            assert (await ws.receive_json())["type"] == "response_text"

            audio_start = await ws.receive_json()
            assert audio_start == {"type": "response_audio_start", "format": "audio/mpeg"}

            clip = await ws.receive()
            assert clip.type == WSMsgType.BINARY
            assert clip.data == b"FAKE-MP3-BYTES"

            audio_end = await ws.receive_json()
            assert audio_end == {"type": "response_audio_end"}

            done = await ws.receive_json()
            assert done["type"] == "turn_done"


@pytest.mark.asyncio
async def test_silence_yields_empty_transcript_no_error(monkeypatch):
    adapter = _adapter()
    monkeypatch.setattr(adapter, "_voice_session_tts_available", lambda profile: False)

    async def _fake_transcribe(profile, audio_bytes):
        return "", None  # silence / no_speech

    monkeypatch.setattr(adapter, "_transcribe_voice_utterance", _fake_transcribe)

    async with TestClient(TestServer(_app(adapter))) as client:
        async with client.ws_connect(
            "/api/voice/session?session_id=voice-session-fixture", headers=_auth()
        ) as ws:
            await ws.receive_json()  # ready
            await ws.send_json({"type": "turn_start"})
            await ws.send_bytes(FAKE_AUDIO)
            await ws.send_json({"type": "turn_end"})

            transcript = await ws.receive_json()
            assert transcript == {"type": "transcript", "text": ""}
            done = await ws.receive_json()
            assert done["type"] == "turn_done"


@pytest.mark.asyncio
async def test_stt_failure_surfaces_as_error_frame(monkeypatch):
    adapter = _adapter()

    async def _fake_transcribe(profile, audio_bytes):
        return "", "provider unreachable"

    monkeypatch.setattr(adapter, "_transcribe_voice_utterance", _fake_transcribe)

    async with TestClient(TestServer(_app(adapter))) as client:
        async with client.ws_connect(
            "/api/voice/session?session_id=voice-session-fixture", headers=_auth()
        ) as ws:
            await ws.receive_json()  # ready
            await ws.send_json({"type": "turn_start"})
            await ws.send_bytes(FAKE_AUDIO)
            await ws.send_json({"type": "turn_end"})

            error = await ws.receive_json()
            assert error == {
                "type": "error",
                "code": "stt_failed",
                "message": "provider unreachable",
            }
            done = await ws.receive_json()
            assert done["type"] == "turn_done"


@pytest.mark.asyncio
async def test_empty_utterance_without_any_audio_is_reported():
    adapter = _adapter()
    async with TestClient(TestServer(_app(adapter))) as client:
        async with client.ws_connect(
            "/api/voice/session?session_id=voice-session-fixture", headers=_auth()
        ) as ws:
            await ws.receive_json()  # ready
            await ws.send_json({"type": "turn_start"})
            await ws.send_json({"type": "turn_end"})

            error = await ws.receive_json()
            assert error["type"] == "error"
            assert error["code"] == "empty_utterance"
            done = await ws.receive_json()
            assert done["type"] == "turn_done"


@pytest.mark.asyncio
async def test_audio_outside_a_declared_turn_is_ignored(monkeypatch):
    """Binary frames sent before turn_start must not leak into the next turn."""
    adapter = _adapter()
    seen_audio = {}

    async def _fake_transcribe(profile, audio_bytes):
        seen_audio["bytes"] = audio_bytes
        return "ok", None

    monkeypatch.setattr(adapter, "_transcribe_voice_utterance", _fake_transcribe)

    async def _fake_run_agent(**kwargs):
        return {"final_response": "ack"}, {}

    monkeypatch.setattr(adapter, "_run_agent", _fake_run_agent)
    monkeypatch.setattr(adapter, "_voice_session_tts_available", lambda profile: False)

    async with TestClient(TestServer(_app(adapter))) as client:
        async with client.ws_connect(
            "/api/voice/session?session_id=voice-session-fixture", headers=_auth()
        ) as ws:
            await ws.receive_json()  # ready
            # Stray audio with no turn_start yet -- must be dropped, not buffered.
            await ws.send_bytes(b"\xff\xff\xff\xff")
            await ws.send_json({"type": "turn_start"})
            await ws.send_bytes(FAKE_AUDIO)
            await ws.send_json({"type": "turn_end"})

            assert (await ws.receive_json())["type"] == "transcript"
            assert (await ws.receive_json())["type"] == "response_text"
            assert (await ws.receive_json())["type"] == "tts_unavailable"
            assert (await ws.receive_json())["type"] == "turn_done"

    assert seen_audio["bytes"] == FAKE_AUDIO


@pytest.mark.asyncio
async def test_oversized_utterance_is_rejected_and_cleared(monkeypatch):
    adapter = _adapter()
    calls = []

    async def _fake_transcribe(profile, audio_bytes):
        calls.append(audio_bytes)
        return "should not run", None

    monkeypatch.setattr(adapter, "_transcribe_voice_utterance", _fake_transcribe)

    async with TestClient(TestServer(_app(adapter))) as client:
        async with client.ws_connect(
            "/api/voice/session?session_id=voice-session-fixture", headers=_auth()
        ) as ws:
            await ws.receive_json()  # ready
            await ws.send_json({"type": "turn_start"})
            # Several chunks that individually stay under aiohttp's default
            # per-frame WS message-size ceiling but sum past the utterance
            # cap -- exercises the server's cumulative-size guard, not a
            # transport-level frame limit. Interleave sends with a short
            # non-blocking-ish read so neither side's socket buffer fills
            # while the client is still writing.
            import asyncio as _asyncio

            chunk = b"\x00" * (1024 * 1024)
            chunks_needed = (VOICE_SESSION_MAX_UTTERANCE_BYTES // len(chunk)) + 2
            error = None
            for _ in range(chunks_needed):
                await ws.send_bytes(chunk)
                try:
                    msg = await _asyncio.wait_for(ws.receive(), timeout=0.05)
                except _asyncio.TimeoutError:
                    continue
                error = json.loads(msg.data)
                break
            assert error is not None, "server never reported utterance_too_large"
            assert error["code"] == "utterance_too_large"

            # turn_end after the overflow should find an empty (cleared)
            # buffer, not a partially accumulated oversized one -- and must
            # not have reached STT at all for the overflowed turn.
            await ws.send_json({"type": "turn_end"})
            empty_error = await ws.receive_json()
            assert empty_error["code"] == "empty_utterance"

    assert calls == []


@pytest.mark.asyncio
async def test_agent_turn_exception_surfaces_as_error_not_a_crash(monkeypatch):
    adapter = _adapter()
    monkeypatch.setattr(adapter, "_voice_session_tts_available", lambda profile: False)

    async def _fake_transcribe(profile, audio_bytes):
        return "trigger a failure", None

    monkeypatch.setattr(adapter, "_transcribe_voice_utterance", _fake_transcribe)

    async def _boom(**kwargs):
        raise RuntimeError("provider exploded")

    monkeypatch.setattr(adapter, "_run_agent", _boom)

    async with TestClient(TestServer(_app(adapter))) as client:
        async with client.ws_connect(
            "/api/voice/session?session_id=voice-session-fixture", headers=_auth()
        ) as ws:
            await ws.receive_json()  # ready
            await ws.send_json({"type": "turn_start"})
            await ws.send_bytes(FAKE_AUDIO)
            await ws.send_json({"type": "turn_end"})

            assert (await ws.receive_json())["type"] == "transcript"
            error = await ws.receive_json()
            assert error["code"] == "agent_turn_failed"
            done = await ws.receive_json()
            assert done["type"] == "turn_done"


def _slow_turn_adapter(monkeypatch, *, turn_seconds, started=None, cancelled=None):
    adapter = _adapter()
    monkeypatch.setattr(adapter, "_voice_session_tts_available", lambda profile: False)

    async def _fake_transcribe(profile, audio_bytes):
        return "slow request", None

    monkeypatch.setattr(adapter, "_transcribe_voice_utterance", _fake_transcribe)

    async def _slow_agent(**kwargs):
        import asyncio

        if started is not None:
            started.set()
        try:
            await asyncio.sleep(turn_seconds)
        except asyncio.CancelledError:
            if cancelled is not None:
                cancelled.set()
            raise
        return {"final_response": "finally"}, {}

    monkeypatch.setattr(adapter, "_run_agent", _slow_agent)
    return adapter


@pytest.mark.asyncio
async def test_ping_is_answered_while_a_long_turn_is_running(monkeypatch):
    """The socket must keep being read during a turn, else aiohttp never
    auto-answers client PING frames and OkHttp drops the connection."""
    import asyncio

    adapter = _slow_turn_adapter(monkeypatch, turn_seconds=1.5)
    async with TestClient(TestServer(_app(adapter))) as client:
        async with client.ws_connect(
            "/api/voice/session?session_id=voice-session-fixture",
            headers=_auth(),
            autoping=False,
        ) as ws:
            await ws.receive_json()  # ready
            await ws.send_json({"type": "turn_start"})
            await ws.send_bytes(FAKE_AUDIO)
            await ws.send_json({"type": "turn_end"})
            await asyncio.sleep(0.3)  # turn is now inside the agent run
            await ws.ping()

            seen = []
            while True:
                msg = await asyncio.wait_for(ws.receive(), timeout=5)
                if msg.type == WSMsgType.PONG:
                    seen.append("pong")
                elif msg.type == WSMsgType.TEXT:
                    seen.append(json.loads(msg.data)["type"])
                else:
                    break
                if seen and seen[-1] == "turn_done":
                    break
            assert "pong" in seen
            assert seen.index("pong") < seen.index("turn_done")


@pytest.mark.asyncio
async def test_turn_start_during_running_turn_gets_error_frame(monkeypatch):
    import asyncio

    started = asyncio.Event()
    adapter = _slow_turn_adapter(monkeypatch, turn_seconds=0.8, started=started)
    async with TestClient(TestServer(_app(adapter))) as client:
        async with client.ws_connect(
            "/api/voice/session?session_id=voice-session-fixture", headers=_auth()
        ) as ws:
            await ws.receive_json()  # ready
            await ws.send_json({"type": "turn_start"})
            await ws.send_bytes(FAKE_AUDIO)
            await ws.send_json({"type": "turn_end"})
            assert (await ws.receive_json())["type"] == "transcript"
            await asyncio.wait_for(started.wait(), timeout=2)

            await ws.send_json({"type": "turn_start"})
            err = await ws.receive_json()
            assert err["type"] == "error"
            assert err["code"] == "turn_in_progress"

            # The original turn is unharmed and finishes normally.
            assert (await ws.receive_json())["type"] == "response_text"
            assert (await ws.receive_json())["type"] == "tts_unavailable"
            assert (await ws.receive_json())["type"] == "turn_done"


@pytest.mark.asyncio
async def test_client_close_mid_turn_cancels_the_turn(monkeypatch):
    import asyncio

    started = asyncio.Event()
    cancelled = asyncio.Event()
    adapter = _slow_turn_adapter(
        monkeypatch, turn_seconds=30, started=started, cancelled=cancelled
    )
    async with TestClient(TestServer(_app(adapter))) as client:
        async with client.ws_connect(
            "/api/voice/session?session_id=voice-session-fixture", headers=_auth()
        ) as ws:
            await ws.receive_json()  # ready
            await ws.send_json({"type": "turn_start"})
            await ws.send_bytes(FAKE_AUDIO)
            await ws.send_json({"type": "turn_end"})
            await asyncio.wait_for(started.wait(), timeout=2)
            await ws.close()
        await asyncio.wait_for(cancelled.wait(), timeout=3)
