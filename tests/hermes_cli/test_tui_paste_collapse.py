"""Paste-collapse files must be unique per paste, even for two fresh TUI processes of one
profile pasting in the same second.

``_tui_collapse_paste`` writes large pastes under ``<profile>/pastes`` and replaces the
buffer text with a ``[Pasted text #N: L lines -> <file>]`` placeholder; the placeholder is
expanded back into the message by reading that file at submit time. The file name used only
a per-process counter and a one-second-resolution timestamp, so concurrent fresh TUIs (for
example Werkrby worker panes sharing one profile) that paste within the same second all
wrote the same ``paste_1_HHMMSS.txt``: the last writer's text won and every pane submitted
it (2026-10-26 wk-code cross-delivery: three panes, three own prompts, all three
conversations received the identical 38625-byte dispatch prompt)."""
from __future__ import annotations

import datetime as _datetime
from pathlib import Path

import pytest

import cli
from cli import HermesCLI, _PASTE_REF_RE


class _FrozenDatetime(_datetime.datetime):
    """Every call to now() returns the same second, as concurrent panes do."""

    @classmethod
    def now(cls, tz=None):
        return cls(2026, 10, 26, 6, 13, 29)


def _shell() -> HermesCLI:
    shell = object.__new__(HermesCLI)
    shell._tui_paste_counter = 0
    shell._tui_paste_just_collapsed = False
    shell.config = {}
    return shell


def _ref_path(placeholder: str) -> Path:
    match = _PASTE_REF_RE.search(placeholder)
    assert match, f"not a paste placeholder: {placeholder!r}"
    return Path(match.group(1))


@pytest.fixture()
def frozen_profile_home(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "_hermes_home", tmp_path)
    monkeypatch.setattr(cli, "datetime", _FrozenDatetime)
    return tmp_path


def test_two_fresh_tuis_pasting_in_the_same_second_expand_to_their_own_text(frozen_profile_home):
    """The regression: two fresh TUI processes (both counters at 1) paste distinct texts
    inside one second; each submitted placeholder must expand to that TUI's own text."""
    text_a = "ALPHA-XDEL-A\n" * 300
    text_b = "BETA-XDEL-B\n" * 300
    shell_a, shell_b = _shell(), _shell()

    placeholder_a = shell_a._tui_collapse_paste(text_a, 299, fallback=False)
    placeholder_b = shell_b._tui_collapse_paste(text_b, 299, fallback=False)

    assert shell_a._expand_paste_references(placeholder_a) == text_a
    assert shell_b._expand_paste_references(placeholder_b) == text_b


def test_consecutive_pastes_in_one_tui_keep_distinct_files(frozen_profile_home):
    """Second paste in the same TUI and second must land on its own file too."""
    shell = _shell()
    first = _ref_path(shell._tui_collapse_paste("FIRST\n" * 500, 499, fallback=False))
    second = _ref_path(shell._tui_collapse_paste("SECOND\n" * 500, 499, fallback=False))

    assert first != second
    assert first.read_text(encoding="utf-8-sig") == "FIRST\n" * 500
    assert second.read_text(encoding="utf-8-sig") == "SECOND\n" * 500
