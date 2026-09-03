"""Regression pins for the single-query approval-callback guard.

``hermes chat -q`` never builds the prompt_toolkit application, yet the CLI
registered its interactive ``_approval_callback`` on both the main thread
(``_install_tool_callbacks`` in the constructor) and the agent thread
(``_chat_run_agent``). Gates that call that callback directly — the protected
agent-instruction gate in ``tools/file_tools_write_guards.py`` — then sat on a
response queue nothing could answer for the full ``approvals.timeout`` and
reported "timed out without a user response", as if a human had been asked and
declined. Every kanban worker is a ``-q`` run, so the gate fired only where
consent was impossible (t_1903afc8).

Fix: single-query mode leaves the per-thread approval slot empty so those
gates take their existing no-human-channel refusal immediately. Same
headless contract as the clarify callback (#94943). Source-level pins,
modeled on ``test_single_query_clarify.py`` — the -q entry point is too
integration-heavy to drive with a stub, but the wiring contract is one
expression at each site.

Rebased onto upstream 2026-09-06: the agent-thread registration moved out of
``cli.py``'s ``chat()`` into ``hermes_cli/cli_chat_turn_mixin._chat_run_agent``
during the CLI mixin extraction, so the second pin follows it there. The
contract being pinned is unchanged.
"""

from __future__ import annotations

import inspect
import re


def _cli_source() -> str:
    import cli

    return inspect.getsource(cli)


def _chat_turn_source() -> str:
    from hermes_cli import cli_chat_turn_mixin

    return inspect.getsource(cli_chat_turn_mixin)


def _single_query_source() -> str:
    from hermes_cli import cli_single_query

    return inspect.getsource(cli_single_query)


def test_single_query_entry_clears_main_thread_approval_callback():
    """The -q branch must unregister the constructor's approval callback
    right after it marks the session single-query."""
    src = _single_query_source()
    marker = 'os.environ["HERMES_SINGLE_QUERY_SESSION"] = "1"'
    idx = src.find(marker)
    assert idx != -1, "single-query marker moved; update this pin"
    window = src[idx : idx + 2000]
    assert "set_approval_callback(None)" in window, (
        "the -q entry no longer clears the interactive approval callback — "
        "headless workers would block approvals.timeout on an unpaintable "
        "panel again"
    )


def test_agent_thread_registration_is_gated_on_single_query_mode():
    """The agent-thread body re-registers the callback; that registration
    must consult ``_single_query_mode``."""
    src = _chat_turn_source()
    pattern = re.compile(
        r'if not getattr\(self, "_single_query_mode", False\):\s*\n'
        r'\s*set_approval_callback\(self\._approval_callback\)'
    )
    assert pattern.search(src), (
        "_chat_run_agent registers self._approval_callback unconditionally — "
        "-q turns would wait on the interactive approval panel again"
    )


def test_interactive_registration_still_present():
    """Sanity: the interactive path must still register the real callback
    (the guard narrows, it does not remove)."""
    needle = "set_approval_callback(self._approval_callback)"
    total = _cli_source().count(needle) + _chat_turn_source().count(needle)
    assert total >= 2
