"""Count every message this process sends to the owner's Telegram chat.

``install(kind)`` patches ``telegram.Bot._do_post`` — the one bottom layer every PTB send goes
through, adapter or standalone — with ``~/ops/telegram_send_log.wrap_do_post``, which appends one
line per Bot API call to a counted endpoint (``sendMessage``, ``sendRichMessage``, ``sendDocument``,
``sendPhoto``, ``sendVoice``, ``sendAudio``, ``sendVideo``, ``sendAnimation``, ``sendMediaGroup``)
to ``~/ops/logs/joey-inbox.log``. The line's ``sender`` comes from ``gateway.send_origin``; ``path``
is ``kind`` (``gateway`` in the gateway process, ``cli`` in a one-shot process).

Install is idempotent and best-effort: a writer that cannot be loaded (or a patch that fails) leaves
sends exactly as they were and writes nothing, and the first install in a process wins, so the
gateway and a CLI send in the same process do not both claim the same lines.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any, Optional

#: The writer, owned by ~/ops (stdlib only, no python-telegram-bot). Loaded by absolute path, so it
#: works whatever the working directory and is shared with every other process that counts sends.
WRITER_PATH = Path("/home/dajoey/ops/telegram_send_log.py")

_INSTALLED: Optional[str] = None
_WRITER: Any = None


def _load_writer():
    """The writer module, once per process; None when it cannot be loaded."""
    global _WRITER
    if _WRITER is not None:
        return _WRITER
    loaded = sys.modules.get("telegram_send_log")
    if loaded is None:
        try:
            spec = importlib.util.spec_from_file_location("telegram_send_log", WRITER_PATH)
            if spec is None or spec.loader is None:
                return None
            loaded = importlib.util.module_from_spec(spec)
            sys.modules["telegram_send_log"] = loaded
            spec.loader.exec_module(loaded)
        except Exception:                      # a counter that cannot load never breaks a send
            sys.modules.pop("telegram_send_log", None)
            return None
    _WRITER = loaded
    return _WRITER


def install(kind: str) -> Optional[str]:
    """Count this process's sends as ``kind``. Returns the path it installed under, else None."""
    global _INSTALLED
    if _INSTALLED is not None:
        return _INSTALLED                     # the gateway already claimed this process
    writer = _load_writer()
    if writer is None or not callable(getattr(writer, "wrap_do_post", None)):
        return None
    try:
        import telegram

        from gateway.send_origin import get_origin

        telegram.Bot._do_post = writer.wrap_do_post(telegram.Bot._do_post, kind, get_origin)
    except Exception:                          # never a reason to lose a send
        return None
    _INSTALLED = kind
    return kind
