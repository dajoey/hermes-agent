#!/usr/bin/env python3
"""LIVE verify for t_c6801e90 -- GET /api/voice/session realtime voice route.

Boots a REAL APIServerAdapter through the PRODUCTION route table
(_http_route_table()) on a spare loopback port, with a real API_SERVER_KEY
enforced by the real _check_auth, against a temp HERMES_HOME/config.yaml so
nothing touches the live profile's sessions/history. Real WebSocket client
(aiohttp), real SessionDB-backed session, real STT (WhisperX on :9000, the
gateway's already-configured stt.openai wire pointed at a local endpoint),
real agent turn (local Ollama on 192.168.10.154:11434, no credential
needed), and real TTS (edge-tts, the shipped default provider, needs
outbound internet but no API key).

This is NOT a unit test double -- every hop actually leaves the process.

SAFETY: this harness spawns a REAL AIAgent turn. If HERMES_KANBAN_TASK /
HERMES_KANBAN_* env vars are present in the environment this script runs
in, the spawned agent turn inherits the kanban-worker lifecycle system
prompt and CAN take a real action against the live kanban board (this
happened once during development of this route: the spawned turn called
kanban_block on the very card this script verifies). Always run this via:
    env -u HERMES_KANBAN_TASK -u HERMES_KANBAN_WORKSPACE \
        -u HERMES_KANBAN_WORKSPACES_ROOT -u HERMES_KANBAN_DB \
        -u HERMES_KANBAN_BOARD -u HERMES_KANBAN_RUN_ID \
        -u HERMES_KANBAN_CLAIM_LOCK \
        python live_verify_voice_session.py
"""
import asyncio
import json
import os
import socket
import subprocess
import sys
import tempfile
import textwrap
import time
from pathlib import Path

REPO = "/tmp/voice-be6-t_c6801e90"
sys.path.insert(0, REPO)

HERMES_HOME = tempfile.mkdtemp(prefix="verify-voice-session-")
os.environ["HERMES_HOME"] = HERMES_HOME
API_KEY = "verify-voice-" + os.urandom(12).hex()
os.environ["API_SERVER_KEY"] = API_KEY

CONFIG_YAML = textwrap.dedent(f"""
model:
  provider: local-ollama
  default: gemma4:12b-fleet-64k
providers:
  local-ollama:
    base_url: http://192.168.10.154:11434/v1
    default_model: gemma4:12b-fleet-64k
toolsets: []
voice:
  realtime_enabled: true
stt:
  enabled: true
  provider: openai
  openai:
    model: whisper-1
    base_url: http://127.0.0.1:9000/v1
    api_key: not-needed
tts:
  provider: edge
  edge:
    voice: en-US-AriaNeural
""").strip() + "\n"

Path(HERMES_HOME).mkdir(parents=True, exist_ok=True)
(Path(HERMES_HOME) / "config.yaml").write_text(CONFIG_YAML)
# No .env needed -- WhisperX takes no key, local-ollama takes no key, edge-tts
# takes no key.

RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append((name, bool(ok), detail))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"\n         {detail}" if detail else ""))


def free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


async def main() -> int:
    import aiohttp
    from aiohttp import web

    from gateway.config import PlatformConfig
    from gateway.platforms.api_server import APIServerAdapter
    from hermes_state import SessionDB

    # --- pre-flight: confirm the two real backends this run depends on ---
    async with aiohttp.ClientSession() as probe:
        try:
            async with probe.get("http://127.0.0.1:9000/health", timeout=aiohttp.ClientTimeout(total=5)) as r:
                check("WhisperX (:9000) reachable", r.status == 200, f"status={r.status}")
        except Exception as exc:
            check("WhisperX (:9000) reachable", False, str(exc))
            return 1
        try:
            async with probe.get("http://192.168.10.154:11434/v1/models", timeout=aiohttp.ClientTimeout(total=5)) as r:
                check("local-ollama (:11434) reachable", r.status == 200, f"status={r.status}")
        except Exception as exc:
            check("local-ollama (:11434) reachable", False, str(exc))
            return 1

    db_path = Path(HERMES_HOME) / "state.db"
    session_db = SessionDB(db_path)
    session_id = "voice-live-verify-" + os.urandom(4).hex()
    session_db.create_session(session_id, source="api_server")

    adapter = APIServerAdapter(PlatformConfig(enabled=True, extra={"key": API_KEY}))
    adapter._session_db = session_db

    app = web.Application()
    for method, path, handler in adapter._http_route_table():
        app.router.add_route(method, path, handler)
    app["api_server_adapter"] = adapter

    runner = web.AppRunner(app)
    await runner.setup()
    port = free_port()
    site = web.TCPSite(runner, "127.0.0.1", port)
    await site.start()
    base = f"http://127.0.0.1:{port}"
    ws_base = f"ws://127.0.0.1:{port}"

    try:
        headers = {"Authorization": f"Bearer {API_KEY}"}

        # --- capabilities advertise the live flag ---
        async with aiohttp.ClientSession(headers=headers) as client:
            async with client.get(f"{base}/v1/capabilities") as r:
                caps = await r.json()
        check(
            "capabilities.features.realtime_voice is True",
            caps.get("features", {}).get("realtime_voice") is True,
        )
        check(
            "capabilities.endpoints.voice_session present",
            caps.get("endpoints", {}).get("voice_session")
            == {"method": "GET", "path": "/api/voice/session", "protocol": "websocket"},
        )

        # --- auth boundary: same as every other route ---
        async with aiohttp.ClientSession() as client:
            try:
                async with client.get(f"{base}/api/voice/session?session_id={session_id}") as r:
                    check("no-auth request rejected (401)", r.status == 401, f"status={r.status}")
            except aiohttp.WSServerHandshakeError as exc:
                check("no-auth request rejected (401)", exc.status == 401, f"status={exc.status}")

        # --- unknown session -> 404 before upgrade ---
        async with aiohttp.ClientSession(headers=headers) as client:
            try:
                async with client.get(f"{base}/api/voice/session?session_id=does-not-exist") as r:
                    check("unknown session rejected (404)", r.status == 404, f"status={r.status}")
            except aiohttp.WSServerHandshakeError as exc:
                check("unknown session rejected (404)", exc.status == 404, f"status={exc.status}")

        # --- the real round trip ---
        audio_path = Path("/tmp/voice_test.mp3")
        if not audio_path.is_file():
            check("fixture audio clip exists", False, str(audio_path))
            return 1
        audio_bytes = audio_path.read_bytes()
        check("fixture audio clip loaded", len(audio_bytes) > 0, f"{len(audio_bytes)} bytes")

        async with aiohttp.ClientSession(headers=headers) as client:
            async with client.ws_connect(
                f"{ws_base}/api/voice/session?session_id={session_id}"
            ) as ws:
                ready = json.loads((await ws.receive()).data)
                check("ready frame received", ready.get("type") == "ready", json.dumps(ready))
                check("ready.session_id matches", ready.get("session_id") == session_id)
                check(
                    "ready.tts reports server (edge-tts configured)",
                    ready.get("tts") == "server",
                    json.dumps(ready),
                )

                t0 = time.monotonic()
                await ws.send_json({"type": "turn_start"})
                # Chunk the clip like a real streaming client would.
                chunk_size = 4096
                for i in range(0, len(audio_bytes), chunk_size):
                    await ws.send_bytes(audio_bytes[i : i + chunk_size])
                await ws.send_json({"type": "turn_end"})

                transcript_frame = json.loads((await ws.receive()).data)
                check(
                    "transcript frame received",
                    transcript_frame.get("type") == "transcript",
                    json.dumps(transcript_frame),
                )
                transcript_text = transcript_frame.get("text", "")
                check(
                    "transcript is non-empty and plausible",
                    "hermes" in transcript_text.lower() or "voice" in transcript_text.lower(),
                    repr(transcript_text),
                )

                response_frame = json.loads((await ws.receive()).data)
                check(
                    "response_text frame received",
                    response_frame.get("type") == "response_text",
                    json.dumps(response_frame)[:300],
                )
                reply_text = response_frame.get("text", "")
                check("agent reply is non-empty", len(reply_text.strip()) > 0, repr(reply_text)[:200])

                audio_start = json.loads((await ws.receive()).data)
                got_audio = audio_start.get("type") == "response_audio_start"
                check(
                    "response_audio_start frame received (server TTS ran)",
                    got_audio,
                    json.dumps(audio_start),
                )

                reply_audio_bytes = b""
                if got_audio:
                    clip_msg = await ws.receive()
                    check(
                        "response audio clip is a BINARY frame",
                        clip_msg.type == aiohttp.WSMsgType.BINARY,
                        str(clip_msg.type),
                    )
                    reply_audio_bytes = clip_msg.data
                    check(
                        "response audio clip is non-trivially sized",
                        len(reply_audio_bytes) > 1000,
                        f"{len(reply_audio_bytes)} bytes",
                    )
                    audio_end = json.loads((await ws.receive()).data)
                    check(
                        "response_audio_end frame received",
                        audio_end.get("type") == "response_audio_end",
                        json.dumps(audio_end),
                    )

                done_frame = json.loads((await ws.receive()).data)
                elapsed_ms = (time.monotonic() - t0) * 1000
                check(
                    "turn_done frame received",
                    done_frame.get("type") == "turn_done",
                    json.dumps(done_frame),
                )
                check(
                    "server-reported latency_ms is present and plausible",
                    isinstance(done_frame.get("latency_ms"), int) and done_frame["latency_ms"] > 0,
                    f"server={done_frame.get('latency_ms')}ms wall-clock={elapsed_ms:.0f}ms",
                )
                print(f"\n  >>> end-to-end wall-clock latency for this turn: {elapsed_ms:.0f} ms")
                print(f"  >>> STT transcript: {transcript_text!r}")
                print(f"  >>> agent reply:    {reply_text!r}")
                print(f"  >>> reply audio:    {len(reply_audio_bytes)} bytes\n")

                await ws.send_json({"type": "stop"})
                closing = await ws.receive()
                check(
                    "server closes cleanly on stop",
                    closing.type in (aiohttp.WSMsgType.CLOSE, aiohttp.WSMsgType.CLOSED),
                    str(closing.type),
                )

        # --- session read-back: the turn is durably recorded, same DB every ---
        # --- other client of this session reads through.                  ---
        messages = session_db.get_messages_as_conversation(session_id)
        check(
            "turn is durably recorded in the session (read-back)",
            len(messages) >= 2
            and messages[-2].get("role") == "user"
            and messages[-1].get("role") == "assistant",
            f"{len(messages)} messages",
        )

    finally:
        await runner.cleanup()
        try:
            session_db.close()
        except Exception:
            pass

    failed = [n for n, ok, _ in RESULTS if not ok]
    print(f"\n{len(RESULTS) - len(failed)}/{len(RESULTS)} checks passed")
    if failed:
        print("FAILED:", ", ".join(failed))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
