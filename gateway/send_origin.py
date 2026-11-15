"""Who caused the Telegram message that is being sent right now.

The Telegram send count (``plugins/platforms/telegram/send_count.py``) writes one line per Bot API
call that reaches the owner's chat, and the line's ``sender`` is the origin set here. Core senders
set it around their own send::

    from gateway import send_origin
    with send_origin.origin(f"cron:{job_id}"):
        ...                      # any send inside this block is counted under that sender

A send that never set one is recorded as ``<path>:unattributed`` (``path`` is ``gateway`` or ``cli``,
whichever process installed the counter). A caller outside Python (``hermes send``) sets
``TELEGRAM_COUNT_ORIGIN`` in the child's environment instead.

stdlib only, and it imports nothing from a plugin: this is the one file core setters and the Telegram
plugin can both reach without crossing the core/module boundary in either direction.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from typing import Iterator, Optional

#: The sender of the send in flight (``cron:<job id>``, ``partner-reply``, ``kanban:<kind>`` ...).
telegram_send_origin: ContextVar[Optional[str]] = ContextVar("telegram_send_origin", default=None)


@contextmanager
def origin(value: Optional[str]) -> Iterator[None]:
    """Name the sender for every send inside this block, and restore the previous name on exit."""
    token = telegram_send_origin.set(value)
    try:
        yield
    finally:
        telegram_send_origin.reset(token)


def get_origin() -> Optional[str]:
    """The origin set for this context, or None when the send is unattributed."""
    return telegram_send_origin.get()
