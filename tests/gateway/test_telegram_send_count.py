"""The Telegram send count, gateway side (task t_80383ec1, stage 1).

One line per Bot API call that reaches the owner's chat, written at ``telegram.Bot._do_post`` — the
bottom layer the gateway adapter, the cron delivery and the standalone/CLI sender all go through.

``tests/gateway/conftest.py`` replaces the ``telegram`` package with a mock, so this file drives the
counter's contract (endpoint, chat, characters, one line) and the gateway's own senders against a
real async stand-in for that bottom layer; the PTB method plumbing itself (drafts, typing, edits,
media groups, retries) is proven against the real library in
``tests/cron/test_telegram_send_count_cron.py``.

Run: scripts/run_tests.sh tests/gateway/test_telegram_send_count.py
"""
from __future__ import annotations

import asyncio
import sys
import types
from pathlib import Path

import pytest
import telegram

HOME = "1701167661"


def lines(log: Path):
    return [ln.split("\t") for ln in log.read_text().splitlines()]


def senders(log: Path):
    return [row[1] for row in lines(log)]


@pytest.fixture
def bot(monkeypatch):
    """A fresh async bottom layer plus the counter over it, exactly as the gateway installs it."""
    state = {"calls": [], "exc": None}

    async def fake_do_post(self, endpoint, data=None, *args, **kwargs):
        state["calls"].append((endpoint, data))
        if state["exc"] is not None:
            raise state["exc"]
        return {"ok": True}

    monkeypatch.setattr(telegram.Bot, "_do_post", fake_do_post, raising=True)
    from plugins.platforms.telegram import send_count

    monkeypatch.setattr(send_count, "_INSTALLED", None)
    assert send_count.install("gateway") == "gateway"
    return state


@pytest.fixture
def counter(tmp_path, monkeypatch, bot):
    """The temp log the counter writes to; JOEY_INBOX_LOG also lifts the writer's test refusal."""
    log = tmp_path / "joey-inbox.log"
    monkeypatch.setenv("JOEY_INBOX_LOG", str(log))
    monkeypatch.setenv("TELEGRAM_HOME_CHANNEL", HOME)
    monkeypatch.delenv("TELEGRAM_COUNT_OUTER", raising=False)
    monkeypatch.delenv("TELEGRAM_COUNT_ORIGIN", raising=False)
    return log


async def send(endpoint="sendMessage", chat_id=HOME, **payload):
    """One call on the counted bottom layer, as any sender in this process makes it."""
    return await telegram.Bot._do_post(object(), endpoint, {"chat_id": int(chat_id), **payload})


class FakeAdapter:
    """A platform adapter whose send goes through the counted layer, as the real ones do."""

    async def send(self, chat_id, message=None, content=None, **kw):
        await send(text=message if message is not None else content, chat_id=chat_id)
        return types.SimpleNamespace(success=True, error=None, message_id=1)


# ------------------------------------------------------------------ the line itself

def test_an_unattributed_gateway_send_still_gets_a_line(counter, bot):
    asyncio.run(send(text="hello"))
    rows = lines(counter)
    assert len(rows) == 1
    assert rows[0][1] == "gateway:unattributed" and rows[0][4] == "chars=5"
    assert rows[0][5] == "sent" and rows[0][6] == "path=gateway"
    assert "hello" not in counter.read_text() and HOME not in counter.read_text()


def test_a_send_to_another_chat_is_not_counted(counter, bot):
    asyncio.run(send(chat_id=424242, text="x"))
    assert bot["calls"] == [("sendMessage", {"chat_id": 424242, "text": "x"})] and not counter.exists()


def test_a_failing_call_is_a_failed_line_and_the_error_still_raises(counter, bot):
    bot["exc"] = RuntimeError("network down")
    with pytest.raises(RuntimeError, match="network down"):
        asyncio.run(send(text="x"))
    assert [row[5] for row in lines(counter)] == ["failed"]


def test_an_outer_count_already_taken_silences_this_one(counter, bot, monkeypatch):
    monkeypatch.setenv("TELEGRAM_COUNT_OUTER", "1")
    asyncio.run(send(text="x"))
    assert not counter.exists()


def test_the_environment_names_a_send_the_context_never_did(counter, bot, monkeypatch):
    monkeypatch.setenv("TELEGRAM_COUNT_ORIGIN", "notify-breakglass")
    asyncio.run(send(text="x"))
    assert senders(counter) == ["notify-breakglass"]


def test_an_internal_counter_error_leaves_the_send_alone(counter, bot, monkeypatch):
    monkeypatch.setattr(sys.modules["telegram_send_log"], "chars_of", lambda *a, **k: 1 / 0)
    assert asyncio.run(send(text="x")) == {"ok": True}
    assert not counter.exists()


# ------------------------------------------------------------------ the setters

def test_a_partner_reply_is_counted_once_as_partner_reply(counter, bot, monkeypatch):
    from gateway.run_inbound import GatewayInboundMixin

    async def fake_turn(self, event):
        await send(text="hello there")
        return "hello there"

    monkeypatch.setattr(GatewayInboundMixin, "_handle_message_impl", fake_turn)
    runner = object.__new__(GatewayInboundMixin)            # only the mixin's methods are reached
    assert asyncio.run(GatewayInboundMixin._handle_message(runner, None)) == "hello there"
    rows = lines(counter)
    assert len(rows) == 1 and rows[0][1] == "partner-reply" and rows[0][6] == "path=gateway"


def test_a_home_channel_notice_names_its_failure_format(counter, monkeypatch):
    from gateway.run_notifications import GatewayNotificationsMixin

    runner = object.__new__(GatewayNotificationsMixin)
    monkeypatch.setattr(type(runner), "_thread_metadata_for_target",
                        lambda self, *a, **kw: None, raising=False)
    adapter = FakeAdapter()
    transport = types.SimpleNamespace(
        is_relay=False, adapter=adapter,
        send=lambda platform, chat_id, message, **kw: adapter.send(chat_id, message))
    home = types.SimpleNamespace(chat_id=HOME, thread_id=None, user_id=None, scope_id=None)
    platform = types.SimpleNamespace(value="telegram")
    ok = asyncio.run(GatewayNotificationsMixin._send_home_channel_message(
        runner, platform, home, transport, "body text", "Auto-prune prompt failed for %s:%s: %s"))
    assert ok is True
    assert senders(counter) == ["gateway-notice:auto-prune-prompt-failed"]


def test_a_shutdown_notice_is_counted(counter):
    from gateway.run_shutdown import GatewayShutdownMixin

    ok = asyncio.run(GatewayShutdownMixin._send_notice_logged(
        FakeAdapter(), HOME, "shutting down", "telegram", "failed %s:%s: %s"))
    assert ok is True
    assert senders(counter) == ["gateway-notice:shutdown"]


def test_a_kanban_event_is_counted(counter, monkeypatch):
    from gateway import kanban_watchers_notifier as kw
    import gateway.warning_notifications as warnings

    notifier = object.__new__(kw._KanbanNotification)
    for name, value in (("adapter", FakeAdapter()), ("sub", {"chat_id": HOME}),
                        ("platform_str", "telegram"), ("task_id", "t_80383ec1"),
                        ("board_slug", "default"), ("runner", types.SimpleNamespace())):
        setattr(notifier, name, value)

    async def present_notification(send_ping, **kw):
        await send_ping()
        return True

    monkeypatch.setattr(warnings, "present_notification", present_notification)
    ev = types.SimpleNamespace(kind="failed", payload={})
    assert asyncio.run(kw._KanbanNotification._send_event(notifier, ev, "card failed")) is True
    assert senders(counter) == ["kanban:failed"]


def test_the_send_message_tool_route_is_counted(counter, monkeypatch):
    from gateway.config import Platform
    from tools import send_message_tool as smt

    runner = types.SimpleNamespace(_gateway_loop=None)      # no gateway loop: the send runs inline
    monkeypatch.setattr(smt, "_live_adapter", lambda *a, **kw: (runner, FakeAdapter()))
    result = asyncio.run(smt._send_via_adapter(Platform.TELEGRAM, None, HOME, "via tool"))
    assert result == {"success": True, "message_id": 1}
    assert senders(counter) == ["send-message-tool"] and lines(counter)[0][6] == "path=gateway"


def test_the_outer_send_message_tool_entry_names_its_sends(counter, monkeypatch):
    from gateway import send_origin
    from tools import send_message_tool as smt

    seen = {}

    def fake_impl(args):
        seen["origin"] = send_origin.get_origin()
        return {"success": True}

    monkeypatch.setattr(smt, "_handle_send_impl", fake_impl)
    assert smt._handle_send({"action": "send"}) == {"success": True}
    assert seen["origin"] == "send-message-tool"
    assert send_origin.get_origin() is None                 # the name does not leak past the call


def test_a_cron_delivery_is_counted_as_its_job(counter, monkeypatch):
    from cron import scheduler_delivery as sd

    async def fake_impl(job, content, adapters=None, loop=None, *, for_failure=False):
        await send(text=content)
        return "delivered"

    def fake_delivery(job, content, adapters=None, loop=None, *, for_failure=False):
        return asyncio.run(fake_impl(job, content, adapters, loop, for_failure=for_failure))

    monkeypatch.setattr(sd, "_deliver_result_impl", fake_delivery)
    assert sd._deliver_result({"id": "6be4201ec5b1"}, "morning brief") == "delivered"
    assert senders(counter) == ["cron:6be4201ec5b1"]


# ------------------------------------------------------------------ install itself

def test_a_writer_that_cannot_load_leaves_every_send_working(counter, bot, monkeypatch):
    from plugins.platforms.telegram import send_count

    async def bare_do_post(self, endpoint, data=None, *args, **kwargs):
        return {"ok": True}

    monkeypatch.setattr(telegram.Bot, "_do_post", bare_do_post, raising=True)
    monkeypatch.setattr(send_count, "_INSTALLED", None)
    monkeypatch.setattr(send_count, "_WRITER", None)
    monkeypatch.setattr(send_count, "WRITER_PATH", Path("/nonexistent/telegram_send_log.py"))
    monkeypatch.delitem(sys.modules, "telegram_send_log", raising=False)
    assert send_count.install("gateway") is None
    assert telegram.Bot._do_post is bare_do_post          # nothing was patched
    assert asyncio.run(send(text="x")) == {"ok": True} and not counter.exists()


def test_install_is_idempotent_and_the_first_path_wins(counter, bot):
    from plugins.platforms.telegram import send_count

    assert send_count.install("cli") == "gateway"            # the gateway claimed this process
    asyncio.run(send(text="x"))
    assert lines(counter)[0][6] == "path=gateway"
