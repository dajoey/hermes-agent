"""``Bearer <opaque>`` inside JSON arrays/strings must not survive terminal-output redaction.

Caddy's admin API (``GET :2019/config/``) is one minified JSON line carrying
``"Authorization":["Bearer <opaque>"]`` for any route that injects an upstream token. The HTTP
header shape (``Authorization: Bearer <opaque>``) was always masked on the terminal path; the JSON
array/string shape was only masked by the chat-egress sweep (``redact_for_egress``), so a
``grep`` over that line wrote the live token into the spill file at rest.

All values here are synthetic.
"""

import pytest

from agent.redact import redact_for_egress, redact_terminal_output

SYN = ("SYNTH" + "Q7bD3eF9hIj2L5mN8pR4sT1uV6wX0yZaBcEdGfH")[:43]
assert len(SYN) == 43

CADDY_LINE = (
    '{"apps":{"http":{"servers":{"srv0":{"routes":[{"handle":[{"handler":"reverse_proxy",'
    '"headers":{"request":{"set":{"Authorization":["Bearer ' + SYN + '"]}}}}]}}]}}}}'
)
CADDY_CMD = (
    'ssh dajoey@192.168.10.210 "sudo docker exec caddy wget -qO- http://127.0.0.1:2019/config/ | '
    "grep -c '203.0.113.7'; sudo docker exec caddy wget -qO- http://127.0.0.1:2019/config/ | "
    "grep -B1 -A1 '203.0.113.7' | head -6\""
)


@pytest.fixture(autouse=True)
def _ensure_redaction_enabled(monkeypatch):
    monkeypatch.delenv("HERMES_REDACT_SECRETS", raising=False)
    monkeypatch.setattr("agent.redact._REDACT_ENABLED", True)


@pytest.mark.parametrize(
    "command, kwargs",
    [
        pytest.param(CADDY_CMD, {}, id="code_file-live-path"),
        pytest.param(CADDY_CMD, {"force": True}, id="force"),
        pytest.param("env", {}, id="env-dump-command"),
        pytest.param("cat /home/u/.env", {}, id="secret-file-command"),
        pytest.param(None, {}, id="no-command"),
    ],
)
def test_json_array_bearer_masked_in_every_mode(command, kwargs):
    out = redact_terminal_output(CADDY_LINE, command, **kwargs)
    assert SYN not in out, out
    if command != "cat /home/u/.env":
        # structure around the value survives: only the credential is replaced. (The secret-file
        # mode masks the whole line by its own earlier pass, which is stricter and also fine.)
        assert '"Authorization":["Bearer [redacted]"]' in out


def test_json_string_bearer_masked():
    text = '{"headers": {"Authorization": "Bearer ' + SYN + '"}}'
    assert SYN not in redact_terminal_output(text, "curl -s http://x/config")


def test_http_header_form_still_masked():
    assert SYN not in redact_terminal_output("Authorization: Bearer " + SYN, CADDY_CMD)


def test_terminal_and_egress_agree_on_the_shape():
    assert SYN not in redact_for_egress(CADDY_LINE)
    assert redact_terminal_output(CADDY_LINE, CADDY_CMD) == redact_for_egress(CADDY_LINE)


def test_bearer_prose_below_the_floor_untouched():
    for prose in (
        "the bearer of bad news",
        "Bearer tokens are described in RFC 6750",
    ):
        assert redact_terminal_output(prose, "cat notes.txt") == prose


def test_bare_opaque_token_without_bearer_prefix_is_not_covered():
    """Documented limit: no ``Bearer`` prefix, no ``NAME=`` form, no vendor prefix -> nothing to key on."""
    # The key is one no keyword pass treats as a credential name.
    bare = '{"routes":[{"x-upstream":["' + SYN + '"]}]}'
    assert SYN in redact_terminal_output(bare, CADDY_CMD)


def test_spill_file_rewrite_masks_the_shape(tmp_path, monkeypatch):
    """The surface that leaked: ``_redact_spill_file`` re-reads the raw spill and rewrites it."""
    from tools import terminal_tool_result as ttr

    spill = tmp_path / "out-synthetic.log"
    raw = "\n".join(["noise line"] * 50 + [CADDY_LINE] + ["tail line"] * 5)
    spill.write_text(raw, encoding="utf-8")
    assert SYN in spill.read_text(encoding="utf-8")

    extras = ttr._redact_spill_file(str(spill), len(raw), CADDY_CMD)

    assert dict(extras).get("full_output_path") == str(spill)  # handle kept, not dropped
    rewritten = spill.read_text(encoding="utf-8")
    assert SYN not in rewritten
    assert "Bearer [redacted]" in rewritten
    assert "noise line" in rewritten and "tail line" in rewritten
