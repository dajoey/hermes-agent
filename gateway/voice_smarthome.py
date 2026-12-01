"""Deterministic smart-home fast path for the realtime voice route.

A clear light command ("turn the lights off", "bedroom lights on") is answered by calling Home
Assistant directly, through the homeassistant plugin's own client code, and speaking a one-line
confirmation. Nothing here asks a model. Anything ambiguous returns ``None`` so the turn falls
through to the voice profile's agent.
"""

from __future__ import annotations

import asyncio
import importlib.util
import logging
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Protocol

logger = logging.getLogger(__name__)

_LEAD = re.compile(r"^(?:(?:hey|ok|okay|please|can you|could you|would you|will you)\s+)+")
_TRAIL = re.compile(r"(?:\s+(?:please|for me|now|thanks|thank you))+$")
_ALL_LIGHTS = re.compile(r"^(?:all\s+(?:of\s+)?)?(?:the\s+)?(?:all\s+)?lights?$")
_ROOM_LIGHTS = re.compile(r"^(?:the\s+)?(?:all\s+)?(?P<room>[a-z][a-z' ]*?)\s+lights?$")
_LIGHTS_IN_ROOM = re.compile(r"^(?:the\s+)?(?:all\s+)?lights?\s+in\s+(?:the\s+)?(?P<room>[a-z][a-z' ]*)$")
# A room phrase is one to three plain words and never a connective, a qualifier or the word "light".
_ROOM_STOP = {"and", "then", "or", "all", "the", "of", "in", "at", "to", "my", "these", "those", "some"}


@dataclass(frozen=True)
class LightIntent:
    service: str            # "turn_on" | "turn_off"
    room: Optional[str]     # None = every light


def _normalize(text: str) -> str:
    text = (text or "").lower().replace("’", "'")
    text = re.sub(r"[^a-z' ]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    text = _LEAD.sub("", text)
    return _TRAIL.sub("", text).strip()


def _room_ok(room: str) -> bool:
    words = room.split()
    return 1 <= len(words) <= 3 and not (set(words) & _ROOM_STOP)


def match_light_command(text: str) -> Optional[LightIntent]:
    """The light command *text* clearly is, or ``None`` when it is anything else."""
    norm = _normalize(text)
    if not norm:
        return None
    action: Optional[str] = None
    rest: Optional[str] = None
    m = re.fullmatch(r"(?:turn|switch)\s+(on|off)\s+(.+)", norm)
    if m:
        action, rest = m.group(1), m.group(2)
    else:
        m = re.fullmatch(r"(?:turn|switch)\s+(.+?)\s+(on|off)", norm)
        if m:
            rest, action = m.group(1), m.group(2)
        else:
            m = re.fullmatch(r"(.+?)\s+(on|off)", norm)
            if m:
                rest, action = m.group(1), m.group(2)
    if not action or not rest:
        return None
    service = "turn_on" if action == "on" else "turn_off"
    rest = rest.strip()
    if _ALL_LIGHTS.fullmatch(rest):
        return LightIntent(service, None)
    m = _LIGHTS_IN_ROOM.fullmatch(rest) or _ROOM_LIGHTS.fullmatch(rest)
    if m and _room_ok(m.group("room").strip()):
        return LightIntent(service, m.group("room").strip())
    return None


# A voice turn never waits longer than this for Home Assistant. Many lights change through slow
# integrations that confirm late; HA keeps applying the change after the wait ends.
FAST_PATH_WAIT = 4.0
# Margin on top of the wait, for a client that ignores it; only a misbehaving client reaches it.
_HARD_CAP_GRACE = 0.25


class HAClient(Protocol):
    async def list_lights(self) -> list[dict]: ...
    async def call_light(self, service: str, target: Any) -> Optional[dict]:
        """Returns ``{"outcome": "confirmed"|"accepted"|"rejected"|"unreachable"}`` (``None`` = confirmed).

        ``accepted``: the request reached Home Assistant, which had not confirmed within the wait.
        Raises ``ValueError`` for an invalid target.
        """
        ...


_PLUGIN_MODULE = "_voice_fastpath_ha_tools"


def _load_plugin_tools():
    """The homeassistant plugin's ``tools`` module (its own HA REST client), loaded by path.

    The module only imports ``agent.secret_scope``, so it loads standalone; credentials are read
    through ``get_secret`` in whatever profile scope the voice turn runs in. Needs the plugin's
    ``async_list_lights`` / ``async_call_light`` helpers.
    """
    mod = sys.modules.get(_PLUGIN_MODULE)
    if mod is not None:
        return mod
    from hermes_constants import get_hermes_home
    from hermes_cli.profiles import _get_default_hermes_home
    candidates = [Path(get_hermes_home()) / "plugins" / "homeassistant" / "tools.py",
                  Path(_get_default_hermes_home()) / "plugins" / "homeassistant" / "tools.py"]
    for path in candidates:
        if path.is_file():
            spec = importlib.util.spec_from_file_location(_PLUGIN_MODULE, path)
            mod = importlib.util.module_from_spec(spec)
            sys.modules[_PLUGIN_MODULE] = mod
            try:
                spec.loader.exec_module(mod)
            except Exception:
                sys.modules.pop(_PLUGIN_MODULE, None)
                raise
            return mod
    raise RuntimeError("homeassistant plugin not found")


class PluginHAClient:
    """Home Assistant calls through the plugin's own public light helpers."""

    async def list_lights(self) -> list[dict]:
        return await _load_plugin_tools().async_list_lights()

    async def call_light(self, service: str, target: Any) -> Optional[dict]:
        return await _load_plugin_tools().async_call_light_outcome(service, target, wait=FAST_PATH_WAIT)


def _names(state: dict) -> tuple[str, str]:
    attrs = state.get("attributes") or {}
    return (str(attrs.get("friendly_name") or "").lower(), str(attrs.get("area") or "").lower())


def _resolve_room(lights: list[dict], room: str) -> Optional[str]:
    """The one light entity for *room*, or ``None`` when none or several match."""
    room = room.lower()
    exact = [s for s in lights if _names(s)[0] in (room, f"{room} light", f"{room} lights")
             or _names(s)[1] == room and not _names(s)[0]]
    if len(exact) == 1:
        return exact[0]["entity_id"]
    loose = [s for s in lights if room in _names(s)[0] or room in _names(s)[1]]
    if len(loose) == 1:
        return loose[0]["entity_id"]
    return None


_COULDNT = "Sorry, I couldn't reach the lights."
_NO_ANSWER = "Sorry, Home Assistant didn't answer, so I couldn't reach the lights."
_SAID_NO = "Sorry, Home Assistant said no, so I couldn't change the lights."
_BAD_TARGET = "Sorry, I couldn't tell which lights you meant."


def _spoken_for(outcome: Optional[dict], done: str, doing: str) -> str:
    """The line for one light call's outcome: *done* ("are on") or *doing* ("turning ... on")."""
    kind = (outcome or {}).get("outcome", "confirmed")
    if kind == "confirmed":
        return done
    if kind == "accepted":
        return doing
    if kind == "rejected":
        return _SAID_NO
    return _NO_ANSWER


async def try_light_fast_path(text: str, client: Optional[HAClient] = None) -> Optional[str]:
    """Run a clear light command and return the line to speak, or ``None`` to fall through."""
    intent = match_light_command(text)
    if intent is None:
        return None
    client = client or PluginHAClient()
    state = "on" if intent.service == "turn_on" else "off"
    cap = FAST_PATH_WAIT + _HARD_CAP_GRACE
    try:
        if intent.room is None:
            outcome = await asyncio.wait_for(client.call_light(intent.service, "all"), cap)
            return _spoken_for(outcome, f"Okay, all the lights are {state}.",
                               f"Okay, turning all the lights {state}.")
        entity = _resolve_room(await asyncio.wait_for(client.list_lights(), cap), intent.room)
        if entity is None:
            return None
        outcome = await asyncio.wait_for(client.call_light(intent.service, entity), cap)
        return _spoken_for(outcome, f"Okay, the {intent.room} lights are {state}.",
                           f"Okay, turning the {intent.room} lights {state}.")
    except TimeoutError:
        logger.warning("voice light fast path: Home Assistant did not answer within the cap")
        return _NO_ANSWER
    except ValueError:
        logger.warning("voice light fast path: invalid light target", exc_info=True)
        return _BAD_TARGET
    except Exception:
        logger.warning("voice light fast path failed", exc_info=True)
        return _COULDNT
