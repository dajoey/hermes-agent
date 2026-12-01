"""Deterministic light fast path ahead of the model on a voice turn."""

import pytest

from gateway.voice_smarthome import LightIntent, match_light_command, try_light_fast_path


@pytest.mark.parametrize("text,service,room", [
    ("turn the lights on", "turn_on", None),
    ("Turn the lights off.", "turn_off", None),
    ("turn all the lights on", "turn_on", None),
    ("turn all lights off", "turn_off", None),
    ("turn on all the lights", "turn_on", None),
    ("turn off the lights", "turn_off", None),
    ("lights on", "turn_on", None),
    ("lights off", "turn_off", None),
    ("all lights off", "turn_off", None),
    ("Please turn the lights on!", "turn_on", None),
    ("hey, turn off all of the lights please", "turn_off", None),
    ("switch the lights off", "turn_off", None),
    ("turn on the bedroom lights", "turn_on", "bedroom"),
    ("turn the bedroom lights off", "turn_off", "bedroom"),
    ("turn off the living room lights", "turn_off", "living room"),
    ("turn on the kitchen light", "turn_on", "kitchen"),
    ("bedroom lights on", "turn_on", "bedroom"),
    ("turn on the lights in the office", "turn_on", "office"),
])
def test_clear_commands_match(text, service, room):
    assert match_light_command(text) == LightIntent(service=service, room=room)


@pytest.mark.parametrize("text", [
    "",
    "what's the capital of Peru",
    "dim the lights",
    "turn the lights on and play music",
    "turn the lights on in five minutes",
    "turn on the bedroom lights at 50 percent",
    "set the lights to blue",
    "are the lights on",
    "turn on the tv",
    "turn the thermostat up",
    "turn the lights",
    "lights",
    "turn on the lights and turn off the fan",
])
def test_ambiguous_or_other_requests_fall_through(text):
    assert match_light_command(text) is None


class FakeHA:
    def __init__(self, states, fail_call=False, fail_list=False, outcome=None, delay=0.0):
        self.states = states
        self.calls = []
        self.fail_call = fail_call
        self.fail_list = fail_list
        self.outcome = outcome
        self.delay = delay

    async def list_lights(self):
        if self.fail_list:
            raise RuntimeError("ha down")
        return self.states

    async def call_light(self, service, target):
        if self.fail_call:
            raise RuntimeError("ha down")
        self.calls.append((service, target))
        return self.outcome


def _light(entity_id, name, area=""):
    return {"entity_id": entity_id, "state": "off",
            "attributes": {"friendly_name": name, "area": area}}


@pytest.mark.asyncio
async def test_all_lights_call_uses_all_and_confirms():
    ha = FakeHA([_light("light.a", "A")])
    spoken = await try_light_fast_path("turn all the lights on", client=ha)
    assert ha.calls == [("turn_on", "all")]
    assert spoken == "Okay, all the lights are on."


@pytest.mark.asyncio
async def test_all_lights_off():
    ha = FakeHA([])
    spoken = await try_light_fast_path("lights off", client=ha)
    assert ha.calls == [("turn_off", "all")]
    assert spoken == "Okay, all the lights are off."


@pytest.mark.asyncio
async def test_single_room_match_calls_that_entity():
    ha = FakeHA([_light("light.bedroom", "Bedroom Light"), _light("light.kitchen", "Kitchen Light")])
    spoken = await try_light_fast_path("turn on the bedroom lights", client=ha)
    assert ha.calls == [("turn_on", "light.bedroom")]
    assert spoken == "Okay, the bedroom lights are on."


@pytest.mark.asyncio
async def test_room_matches_area_attribute():
    ha = FakeHA([_light("light.x1", "Lamp", area="Office"), _light("light.k", "Kitchen")])
    await try_light_fast_path("office lights off", client=ha)
    assert ha.calls == [("turn_off", "light.x1")]


@pytest.mark.asyncio
async def test_exact_name_wins_over_substring_matches():
    ha = FakeHA([_light("light.lr", "Living Room"), _light("light.lr_lamp", "Living Room Lamp")])
    await try_light_fast_path("turn on the living room lights", client=ha)
    assert ha.calls == [("turn_on", "light.lr")]


@pytest.mark.asyncio
async def test_room_with_several_matches_falls_through():
    ha = FakeHA([_light("light.b1", "Bedroom Lamp"), _light("light.b2", "Bedroom Ceiling")])
    assert await try_light_fast_path("turn on the bedroom lights", client=ha) is None
    assert ha.calls == []


@pytest.mark.asyncio
async def test_room_with_no_match_falls_through():
    ha = FakeHA([_light("light.k", "Kitchen")])
    assert await try_light_fast_path("turn on the garage lights", client=ha) is None
    assert ha.calls == []


@pytest.mark.asyncio
async def test_non_light_text_never_touches_ha():
    ha = FakeHA([])
    assert await try_light_fast_path("what time is it", client=ha) is None
    assert ha.calls == []


@pytest.mark.asyncio
async def test_ha_failure_on_clear_command_is_spoken_not_forwarded():
    ha = FakeHA([], fail_call=True)
    spoken = await try_light_fast_path("turn the lights on", client=ha)
    assert spoken and "couldn't" in spoken.lower()


@pytest.mark.asyncio
async def test_ha_list_failure_for_room_is_spoken():
    ha = FakeHA([], fail_list=True)
    spoken = await try_light_fast_path("turn on the bedroom lights", client=ha)
    assert spoken and "couldn't" in spoken.lower()


@pytest.mark.asyncio
@pytest.mark.parametrize("text,expect", [
    ("turn all the lights on", "Okay, turning all the lights on."),
    ("turn off the lights", "Okay, turning all the lights off."),
    ("turn on the bedroom lights", "Okay, turning the bedroom lights on."),
])
async def test_slow_confirm_speaks_turning_line_not_failure(text, expect):
    ha = FakeHA([_light("light.bedroom", "Bedroom Light")], outcome={"outcome": "accepted"})
    spoken = await try_light_fast_path(text, client=ha)
    assert spoken == expect


@pytest.mark.asyncio
async def test_fast_confirm_still_says_are_on():
    ha = FakeHA([], outcome={"outcome": "confirmed"})
    assert await try_light_fast_path("lights on", client=ha) == "Okay, all the lights are on."


@pytest.mark.asyncio
async def test_unreachable_names_the_cause():
    ha = FakeHA([], outcome={"outcome": "unreachable"})
    spoken = await try_light_fast_path("lights on", client=ha)
    assert "didn't answer" in spoken and "couldn't" in spoken.lower()


@pytest.mark.asyncio
async def test_http_error_names_the_cause():
    ha = FakeHA([], outcome={"outcome": "rejected", "status": 500})
    spoken = await try_light_fast_path("lights on", client=ha)
    assert "said no" in spoken


@pytest.mark.asyncio
async def test_invalid_target_is_a_failure_line():
    ha = FakeHA([], fail_call=True)
    ha.call_light = lambda *a: (_ for _ in ()).throw(ValueError("invalid light target"))
    spoken = await try_light_fast_path("lights on", client=ha)
    assert spoken and "couldn't" in spoken.lower()


@pytest.mark.asyncio
async def test_hung_client_is_cut_off_at_the_cap(monkeypatch):
    """A client that never returns must not hold the voice turn: speak at the cap, as a non-answer."""
    import asyncio
    from gateway import voice_smarthome as vs
    monkeypatch.setattr(vs, "FAST_PATH_WAIT", 0.05)

    class Hung(FakeHA):
        async def call_light(self, service, target):
            await asyncio.sleep(5)

    t0 = asyncio.get_running_loop().time()
    spoken = await try_light_fast_path("lights on", client=Hung([]))
    assert asyncio.get_running_loop().time() - t0 < 1
    assert "didn't answer" in spoken
