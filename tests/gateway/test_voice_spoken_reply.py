"""Spoken-reply sanitizer: what reaches TTS and ``response_text`` on a voice turn."""

from gateway.voice_spoken import sanitize_spoken_reply


def test_plain_sentence_is_untouched():
    assert sanitize_spoken_reply("Lima is the capital of Peru.") == "Lima is the capital of Peru."


def test_routed_bookkeeping_line_is_dropped():
    text = "Lima is the capital of Peru.\n\nRouted: nothing to route"
    assert sanitize_spoken_reply(text) == "Lima is the capital of Peru."


def test_other_bookkeeping_lines_are_dropped():
    text = (
        "Done, lights are on.\n"
        "Helm thread: abc123\n"
        "Ask thread: def456\n"
        "Old ref: t_0948a524\n"
        "- Review: required\n"
        "**Routed:** x -> y\n"
        "MEDIA:/tmp/a.png\n"
    )
    assert sanitize_spoken_reply(text) == "Done, lights are on."


def test_inline_card_ids_are_removed():
    out = sanitize_spoken_reply("I filed it as card t_0948a524 for you.")
    assert "t_0948a524" not in out
    assert out.startswith("I filed it as card")


def test_markdown_emphasis_headers_and_code_are_stripped():
    text = "## Answer\nThe **capital** is _Lima_ and `code` too."
    out = sanitize_spoken_reply(text)
    for ch in "#*_`":
        assert ch not in out
    assert "capital" in out and "Lima" in out and "code" in out


def test_links_keep_text_and_bare_urls_vanish():
    out = sanitize_spoken_reply("See [the docs](https://example.com/x) or https://example.com/y now.")
    assert "the docs" in out
    assert "http" not in out and "](" not in out


def test_lists_become_sentences_without_markers():
    out = sanitize_spoken_reply("You need:\n- eggs\n- milk\n1. flour")
    assert "-" not in out and "1." not in out
    assert "eggs" in out and "milk" in out and "flour" in out
    assert "\n" not in out


def test_fenced_code_blocks_are_dropped():
    out = sanitize_spoken_reply("Run this:\n```bash\nrm -rf /\n```\nThat is all.")
    assert "rm -rf" not in out and "```" not in out
    assert "That is all." in out


def test_table_pipes_removed():
    out = sanitize_spoken_reply("| a | b |\n|---|---|\n| 1 | 2 |")
    assert "|" not in out and "---" not in out


def test_only_bookkeeping_becomes_empty():
    assert sanitize_spoken_reply("Routed: nothing to route") == ""
    assert sanitize_spoken_reply("") == ""
    assert sanitize_spoken_reply(None) == ""
