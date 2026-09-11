"""Regression lock for BE10 (t_91355aaf): the streamed-turn usage event must carry the
message id it describes, so a client can attribute token/context figures to the right
message instead of falling back to timestamp-only.

Investigation finding (2026-09-11): the gateway's ``run.completed`` SSE event has carried
BOTH ``message_id`` and ``usage`` in the same payload since 001bcb908e8 (2026-08-13) —
confirmed here and independently confirmed live against the running gateway (curl capture,
event: run.completed, single JSON object with both keys). The "backend architecture gap"
accepted as PARTIAL in DEFINITION-OF-DONE-t_880822b0.md row 14 does not exist server-side;
StreamEvent.Usage there refers to the *Kotlin* client's ``sealed class StreamEvent.Usage``
in HermesChat's ApiClient.kt, which discards the message id when it parses ``run.completed``
(only ``inputTokens`` is threaded through) — a client-side defect, not this endpoint's.
This test exists so a future refactor of ``_handle_session_chat_stream`` can't silently
split ``message_id`` and ``usage`` back into separate events without a test failing.
"""

import json as _json

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from gateway.config import PlatformConfig
from gateway.platforms.api_server import APIServerAdapter
from hermes_state import SessionDB


@pytest.fixture
def session_db(tmp_path):
    db = SessionDB(tmp_path / "state.db")
    try:
        yield db
    finally:
        close = getattr(db, "close", None)
        if callable(close):
            close()


@pytest.fixture
def adapter(session_db):
    adapter = APIServerAdapter(PlatformConfig(enabled=True))
    adapter._session_db = session_db
    return adapter


def _create_session_app(adapter: APIServerAdapter) -> web.Application:
    app = web.Application()
    app.router.add_post("/api/sessions/{session_id}/chat/stream", adapter._handle_session_chat_stream)
    return app


def _sse_event_payload(body: str, event_name: str):
    for block in body.split("\n\n"):
        if f"event: {event_name}" in block:
            for line in block.splitlines():
                if line.startswith("data: "):
                    return _json.loads(line[len("data: "):])
    return None


@pytest.mark.asyncio
async def test_run_completed_usage_event_carries_matching_message_id(adapter, session_db, monkeypatch):
    """The run.completed event (the streamed turn's usage carrier) must include the
    message id its usage figures belong to, and it must match message.started's id —
    the client keys the streaming row on message.started's id, so a mismatch would
    silently misattribute tokens to the wrong bubble."""
    session_id = session_db.create_session("usage-message-id-session", "api_server")

    async def fake_run(**kwargs):
        kwargs["stream_delta_callback"]("hello")
        return (
            {"final_response": "hello", "session_id": session_id,
             "messages": [{"role": "assistant", "content": "hello"}]},
            {"input_tokens": 12, "output_tokens": 3, "total_tokens": 15},
        )

    app = _create_session_app(adapter)
    monkeypatch.setattr(adapter, "_run_agent", fake_run)
    async with TestClient(TestServer(app)) as cli:
        resp = await cli.post(f"/api/sessions/{session_id}/chat/stream", json={"message": "hi"})
        assert resp.status == 200
        body = await resp.text()

    started_payload = _sse_event_payload(body, "message.started")
    completed_payload = _sse_event_payload(body, "run.completed")

    assert started_payload is not None, body
    assert completed_payload is not None, body

    started_message_id = started_payload["message"]["id"]
    assert started_message_id, started_payload

    # The contract this card exists to lock in: usage travels in the SAME event as
    # message_id, and that id is the same one message.started announced.
    assert completed_payload.get("message_id") == started_message_id
    assert completed_payload.get("usage") == {"input_tokens": 12, "output_tokens": 3, "total_tokens": 15}
