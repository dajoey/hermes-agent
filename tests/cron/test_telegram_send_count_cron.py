"""The Telegram send count, cron/CLI side (task t_80383ec1, stage 1).

These tests install the counter the way a one-shot process does (``send_count.install("cli")``) and
drive the **real** python-telegram-bot methods over a fake HTTP transport: the counted endpoints, the
ones that are not deliveries, the retry pair and the ``cli``/``TELEGRAM_COUNT_ORIGIN`` naming.

Run: scripts/run_tests.sh tests/cron/test_telegram_send_count_cron.py
"""
from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

pytest.importorskip("telegram", reason="python-telegram-bot not installed")

import telegram
from telegram import Bot, InputMediaPhoto
from telegram.request import BaseRequest

#: ``_do_post`` as PTB ships it: every test installs its own counter over this, never over the
#: previous test's wrapper (an install is once-per-process by design).
ORIGINAL_DO_POST = telegram.Bot._do_post

HOME = "1701167661"
TOKEN = "1" * 3 + ":" + "A" * 6
MESSAGE = {"message_id": 1, "date": 0, "chat": {"id": 7, "type": "private"}}


class FakeRequest(BaseRequest):
    """PTB's HTTP transport, replaced: records the endpoint called and answers from the test."""

    def __init__(self, result=None, exc=None):
        super().__init__()
        self.endpoints: list[str] = []
        self.result = MESSAGE if result is None else result
        self.exc = exc

    @property
    def read_timeout(self):
        return 2.0

    async def initialize(self):
        pass

    async def shutdown(self):
        pass

    async def do_request(self, *a, **kw):
        return (200, b"{}")

    async def post(self, url, request_data=None, **kw):
        self.endpoints.append(url.rsplit("/", 1)[-1])
        if self.exc is not None:
            raise self.exc
        return self.result


def make_bot(result=None, exc=None):
    req = FakeRequest(result, exc)
    return Bot(token=TOKEN, request=req), req


def lines(log: Path):
    return [ln.split("\t") for ln in log.read_text().splitlines()]


def senders(log: Path):
    return [row[1] for row in lines(log)]


@pytest.fixture
def log(tmp_path, monkeypatch):
    """The temp log the counter writes to; JOEY_INBOX_LOG also lifts the writer's test refusal."""
    path = tmp_path / "joey-inbox.log"
    monkeypatch.setenv("JOEY_INBOX_LOG", str(path))
    monkeypatch.setenv("TELEGRAM_HOME_CHANNEL", HOME)
    monkeypatch.delenv("TELEGRAM_COUNT_OUTER", raising=False)
    monkeypatch.delenv("TELEGRAM_COUNT_ORIGIN", raising=False)
    from plugins.platforms.telegram import send_count

    monkeypatch.setattr(telegram.Bot, "_do_post", ORIGINAL_DO_POST, raising=True)
    monkeypatch.setattr(send_count, "_INSTALLED", None)
    assert send_count.install("cli") == "cli"
    return path


def test_a_standalone_send_is_counted_under_the_cli_path(log):
    bot, req = make_bot()
    asyncio.run(bot.send_message(chat_id=int(HOME), text="hello"))
    assert req.endpoints == ["sendMessage"]
    rows = lines(log)
    assert rows[0][1] == "cli:unattributed" and rows[0][4] == "chars=5" and rows[0][6] == "path=cli"


def test_every_delivered_call_is_its_own_line(log):
    bot, req = make_bot()
    for part in ("one", "two", "three"):
        asyncio.run(bot.send_message(chat_id=int(HOME), text=part))
    assert req.endpoints == ["sendMessage"] * 3 and len(lines(log)) == 3


def test_a_rich_send_is_counted_once_with_its_nested_text(log):
    bot, req = make_bot()
    asyncio.run(bot.do_api_request("sendRichMessage", api_kwargs={
        "chat_id": int(HOME), "rich_message": {"blocks": [{"text": "abc"}, {"text": "de"}]}}))
    assert req.endpoints == ["sendRichMessage"]
    rows = lines(log)
    assert len(rows) == 1 and rows[0][4] == "chars=5"


def test_a_media_group_is_one_line_with_its_captions(log):
    bot, req = make_bot([MESSAGE, MESSAGE])
    asyncio.run(bot.send_media_group(chat_id=int(HOME), media=[
        InputMediaPhoto(media="a", caption="xy"), InputMediaPhoto(media="b", caption="z")]))
    assert req.endpoints == ["sendMediaGroup"]
    rows = lines(log)
    assert len(rows) == 1 and rows[0][4] == "chars=3"


def test_drafts_typing_and_edits_are_not_deliveries(log):
    bot, req = make_bot()
    for _ in range(3):
        asyncio.run(bot.do_api_request("sendMessageDraft", api_kwargs={"chat_id": int(HOME), "text": "x"}))
    asyncio.run(bot.send_chat_action(chat_id=int(HOME), action="typing"))
    asyncio.run(bot.do_api_request("editMessageText", api_kwargs={
        "chat_id": int(HOME), "message_id": 1, "text": "x"}))
    assert req.endpoints == ["sendMessageDraft"] * 3 + ["sendChatAction", "editMessageText"]
    assert not log.exists()


def test_a_send_to_another_chat_is_not_counted(log):
    bot, req = make_bot()
    asyncio.run(bot.send_message(chat_id=424242, text="x"))
    assert req.endpoints == ["sendMessage"] and not log.exists()


def test_an_empty_message_never_reaches_the_api(log):
    """The adapter skips blank text before any API call (PTB itself would post an empty sendMessage)."""
    from plugins.platforms.telegram.adapter import TelegramAdapter

    adapter = object.__new__(TelegramAdapter)          # built without __init__, as the adapter allows
    adapter._bot = object()                            # connected: the blank-text guard is next
    result = asyncio.run(TelegramAdapter.send(adapter, HOME, "   "))
    assert result.success is True and result.message_id is None
    assert not log.exists()


def test_an_outer_count_already_taken_silences_this_one(log, monkeypatch):
    monkeypatch.setenv("TELEGRAM_COUNT_OUTER", "1")
    bot, req = make_bot()
    asyncio.run(bot.send_message(chat_id=int(HOME), text="x"))
    assert req.endpoints == ["sendMessage"] and not log.exists()


def test_a_cron_delivery_is_counted_as_its_job(log, monkeypatch):
    from cron import scheduler_delivery as sd

    bot, _ = make_bot()

    def fake_delivery(job, content, adapters=None, loop=None, *, for_failure=False):
        asyncio.run(bot.send_message(chat_id=int(HOME), text=content))
        return "delivered"

    monkeypatch.setattr(sd, "_deliver_result_impl", fake_delivery)
    assert sd._deliver_result({"id": "6be4201ec5b1"}, "morning brief") == "delivered"
    assert senders(log) == ["cron:6be4201ec5b1"] and lines(log)[0][6] == "path=cli"


def test_the_environment_names_a_send_the_context_never_did(log, monkeypatch):
    monkeypatch.setenv("TELEGRAM_COUNT_ORIGIN", "notify-breakglass")
    bot, _ = make_bot()
    asyncio.run(bot.send_message(chat_id=int(HOME), text="x"))
    assert senders(log) == ["notify-breakglass"]


def test_a_retried_standalone_send_is_a_failed_line_then_a_sent_one(log):
    from plugins.platforms.telegram.standalone import _send_telegram_message_with_retry

    class Flaky(FakeRequest):
        async def post(self, url, request_data=None, **kw):
            self.endpoints.append(url.rsplit("/", 1)[-1])
            if len(self.endpoints) == 1:
                raise telegram.error.RetryAfter(0)
            return MESSAGE

    req = Flaky()
    bot = Bot(token=TOKEN, request=req)
    msg = asyncio.run(_send_telegram_message_with_retry(bot, chat_id=int(HOME), text="x"))
    assert msg.message_id == 1 and req.endpoints == ["sendMessage"] * 2
    assert [row[5] for row in lines(log)] == ["failed", "sent"]


def test_a_permanent_failure_is_one_failed_line(log):
    bot, req = make_bot(exc=telegram.error.BadRequest("chat not found"))
    with pytest.raises(telegram.error.BadRequest):
        asyncio.run(bot.send_message(chat_id=int(HOME), text="x"))
    assert req.endpoints == ["sendMessage"]
    assert [row[5] for row in lines(log)] == ["failed"]
