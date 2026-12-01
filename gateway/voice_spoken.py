"""Spoken-reply helpers for the realtime voice route (``/api/voice/session``).

``sanitize_spoken_reply`` turns an agent reply into text fit for TTS and for the
``response_text`` frame: no markdown, no whole lines of agent bookkeeping.
"""

from __future__ import annotations

import re
from typing import Optional

# Said when a voice turn is stopped for running past its time or tool-call cap.
TURN_CAP_MESSAGE = "That's taking too long, I've stopped."

# A line that starts with one of these labels (after optional list/emphasis marks) is bookkeeping
# the agent writes for the fleet, never for a listener.
_BOOKKEEPING_LABELS = (
    "routed", "review", "helm thread", "ask thread", "old ref", "media", "card", "task",
    "evidence", "kanban", "needs_input", "scheduled_until",
)
_BOOKKEEPING_LINE = re.compile(
    r"^[\s>*_\-•#`]*(?:" + "|".join(re.escape(l) for l in _BOOKKEEPING_LABELS) + r")\b[\s*_`]*:",
    re.IGNORECASE,
)
_CARD_ID = re.compile(r"\s*\(?\bt_[0-9a-f]{8}\b\)?", re.IGNORECASE)
_FENCE = re.compile(r"```.*?(?:```|\Z)", re.DOTALL)
_IMAGE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
_LINK = re.compile(r"\[([^\]]*)\]\([^)]*\)")
_URL = re.compile(r"(?:https?|ftp)://\S+|\bwww\.\S+", re.IGNORECASE)
_HTML_TAG = re.compile(r"</?[a-zA-Z][^>]*>")
_LIST_MARK = re.compile(r"^\s*(?:[-*+•]|\d{1,3}[.)])\s+")
_HEADER = re.compile(r"^\s*#{1,6}\s*")
_QUOTE = re.compile(r"^\s*>+\s?")
_RULE = re.compile(r"^\s*(?:[-*_=]\s*){3,}$")
_TABLE_SEP = re.compile(r"^\s*\|?\s*:?-{2,}:?\s*(?:\|\s*:?-{2,}:?\s*)*\|?\s*$")
_EMPHASIS = re.compile(r"(\*\*|__|\*|~~)")
_UNDERSCORE_EM = re.compile(r"(?<![A-Za-z0-9])_+|_+(?![A-Za-z0-9])")


def sanitize_spoken_reply(text: Optional[str]) -> str:
    """Return *text* as plain speech; ``""`` when nothing speakable remains."""
    if not text or not isinstance(text, str):
        return ""
    text = _FENCE.sub("\n", text)
    spoken: list[str] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line or _RULE.match(line) or _TABLE_SEP.match(line):
            continue
        if _BOOKKEEPING_LINE.match(line):
            continue
        line = _HEADER.sub("", line)
        line = _QUOTE.sub("", line)
        line = _LIST_MARK.sub("", line)
        line = _IMAGE.sub("", line)
        line = _LINK.sub(r"\1", line)
        line = _URL.sub("", line)
        line = _HTML_TAG.sub("", line)
        line = line.replace("|", " ")
        line = _EMPHASIS.sub("", line)
        line = _UNDERSCORE_EM.sub("", line)
        line = line.replace("`", "")
        line = _CARD_ID.sub("", line)
        line = re.sub(r"\s+", " ", line).strip()
        if not line:
            continue
        if line[-1] not in ".!?:;,":
            line += "."
        spoken.append(line)
    return " ".join(spoken).strip()
