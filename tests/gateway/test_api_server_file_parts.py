"""Non-image file attachments on the API-server chat surfaces (card t_ede0b683).

Covers ``_decode_file_part`` (wire shapes + rejection ladder) and ``_materialize_file_parts``
(bytes -> cache file -> context-note text part), plus the guarantees the Android client depends
on: a file-only turn is not "empty", and ``file_too_large`` maps to 413 rather than 400.
"""

import asyncio
import base64
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from gateway.platforms.api_server import (  # noqa: E402
    _MAX_FILE_PART_BYTES, _MAX_FILE_PART_TEXT_INLINE_BYTES, _content_has_visible_payload,
    _decode_file_part, _file_part_cache, _materialize_file_parts,
    _multimodal_validation_error, _normalize_multimodal_content,
)

PDF_BYTES = b"%PDF-1.4\n1 0 obj\n<<>>\nendobj\ntrailer\n%%EOF\n"


def _data_url(data: bytes, mime: str) -> str:
    return f"data:{mime};base64,{base64.b64encode(data).decode()}"


def _chat_part(data: bytes, filename: str, mime: str) -> dict:
    """Chat Completions spelling: payload nested under ``file``."""
    return {"type": "file", "file": {"filename": filename, "file_data": _data_url(data, mime)}}


def _cached_path(note: str) -> str:
    """Pull the cache path out of a context note.

    The note's terminator after the path differs by MIME — ``...saved at: <p>]`` for an
    inlined text file, ``...saved at: <p>. Its content...`` otherwise — so match either.
    """
    import re
    match = re.search(r"saved at: (.+?)(?:\]|\.\s)", note)
    assert match, f"no cache path in context note: {note!r}"
    return match.group(1)


def _responses_part(data: bytes, filename: str, mime: str) -> dict:
    """Responses spelling: same keys, top-level."""
    return {"type": "input_file", "filename": filename, "file_data": _data_url(data, mime)}


@pytest.fixture(autouse=True)
def _isolated_cache(tmp_path, monkeypatch):
    """Point every cache dir at tmp_path and clear the dedupe map between tests."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    from gateway.platforms import base as gw_base
    for const, sub in (("IMAGE_CACHE_DIR", "images"), ("AUDIO_CACHE_DIR", "audio"),
                       ("VIDEO_CACHE_DIR", "video"), ("DOCUMENT_CACHE_DIR", "documents")):
        if hasattr(gw_base, const):
            d = tmp_path / "cache" / sub
            d.mkdir(parents=True, exist_ok=True)
            monkeypatch.setattr(gw_base, const, d, raising=False)
    _file_part_cache.clear()
    yield
    _file_part_cache.clear()


# --- _decode_file_part -------------------------------------------------------------

def test_decode_accepts_chat_completions_nested_shape():
    data, filename, mime = _decode_file_part(_chat_part(PDF_BYTES, "report.pdf", "application/pdf"))
    assert data == PDF_BYTES
    assert filename == "report.pdf"
    assert mime == "application/pdf"


def test_decode_accepts_responses_top_level_shape():
    data, filename, mime = _decode_file_part(
        _responses_part(PDF_BYTES, "report.pdf", "application/pdf"))
    assert (data, filename, mime) == (PDF_BYTES, "report.pdf", "application/pdf")


def test_decode_accepts_bare_base64_without_data_url():
    data, _filename, mime = _decode_file_part(
        {"type": "file", "file": {"filename": "a.txt", "file_data": base64.b64encode(b"hi").decode()}})
    assert data == b"hi"
    assert mime == ""  # no data URL -> no declared MIME; classification falls back to the ext


def test_decode_tolerates_wrapped_base64():
    wrapped = "\n".join(base64.b64encode(PDF_BYTES).decode()[i:i + 16] for i in range(0, 80, 16))
    data, _f, _m = _decode_file_part({"type": "file", "file": {"filename": "a.pdf", "file_data": wrapped}})
    assert data == base64.b64decode("".join(wrapped.split()))


@pytest.mark.parametrize("ref_key", ["file_id", "file_url"])
def test_decode_rejects_server_side_references(ref_key):
    with pytest.raises(ValueError) as exc:
        _decode_file_part({"type": "file", "file": {ref_key: "abc123"}})
    assert str(exc.value).startswith("unsupported_file_reference:")


def test_decode_rejects_missing_payload():
    with pytest.raises(ValueError) as exc:
        _decode_file_part({"type": "file", "file": {"filename": "a.pdf"}})
    assert str(exc.value).startswith("invalid_file_part:")


def test_decode_rejects_bad_base64():
    with pytest.raises(ValueError) as exc:
        _decode_file_part({"type": "file", "file": {"filename": "a.pdf", "file_data": "not!base64!"}})
    assert str(exc.value).startswith("invalid_file_part:")


def test_decode_rejects_non_base64_data_url():
    with pytest.raises(ValueError) as exc:
        _decode_file_part({"type": "file", "file": {"filename": "a.txt", "file_data": "data:text/plain,hello"}})
    assert str(exc.value).startswith("invalid_file_part:")


def test_decode_rejects_empty_payload():
    with pytest.raises(ValueError) as exc:
        _decode_file_part({"type": "file", "file": {"filename": "a.pdf", "file_data": _data_url(b"", "application/pdf")}})
    assert str(exc.value).startswith("invalid_file_part:")


def test_decode_rejects_oversize_on_encoded_length_without_decoding():
    """The cap must trip on the base64 string, before a hostile payload is allocated."""
    oversize_b64 = "A" * ((_MAX_FILE_PART_BYTES // 3 + 1) * 4 + 8)
    with pytest.raises(ValueError) as exc:
        _decode_file_part({"type": "file", "file": {"filename": "big.bin", "file_data": oversize_b64}})
    assert str(exc.value).startswith("file_too_large:")


# --- _materialize_file_parts -------------------------------------------------------

def test_materialize_pdf_writes_cache_file_and_emits_path_note():
    content = [{"type": "text", "text": "summarize this"},
               _chat_part(PDF_BYTES, "report.pdf", "application/pdf")]
    out = asyncio.run(_materialize_file_parts(content))
    assert out[0] == {"type": "text", "text": "summarize this"}
    note = out[1]["text"]
    assert out[1]["type"] == "text"
    assert "report.pdf" in note
    # The note must name a real file the agent can open.
    path = _cached_path(note)
    assert os.path.isfile(path), f"context note points at a nonexistent path: {path}"
    assert Path(path).read_bytes() == PDF_BYTES
    # A binary document is NOT inlined.
    assert "[Content of" not in note


def test_materialize_small_text_file_inlines_content_and_caches_it():
    body = b"alpha\nbeta\ngamma\n"
    out = asyncio.run(_materialize_file_parts([_chat_part(body, "notes.txt", "text/plain")]))
    text = out[0]["text"]
    assert "[Content of notes.txt]:" in text
    assert "alpha\nbeta\ngamma" in text
    path = _cached_path(text)
    assert Path(path).read_bytes() == body


def test_materialize_large_text_file_is_cached_but_not_inlined():
    body = b"x" * (_MAX_FILE_PART_TEXT_INLINE_BYTES + 1)
    out = asyncio.run(_materialize_file_parts([_chat_part(body, "big.txt", "text/plain")]))
    text = out[0]["text"]
    assert "[Content of" not in text
    assert "not inlined here" in text
    path = _cached_path(text)
    assert Path(path).stat().st_size == len(body)


def test_materialize_is_a_noop_without_file_parts():
    """The hot text/image path must be returned untouched (identity, not a rebuilt list)."""
    content = [{"type": "text", "text": "hi"},
               {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}]
    assert asyncio.run(_materialize_file_parts(content)) is content
    assert asyncio.run(_materialize_file_parts("plain string")) == "plain string"


def test_materialize_dedupes_identical_bytes_across_turns():
    """A stateless client replaying its history must not write a new cache file each turn."""
    part = _chat_part(PDF_BYTES, "report.pdf", "application/pdf")
    first = asyncio.run(_materialize_file_parts([part]))[0]["text"]
    second = asyncio.run(_materialize_file_parts([part]))[0]["text"]
    assert first == second, "replaying the same attachment produced a second cache file"


def test_materialize_does_not_reuse_a_deleted_cache_file():
    part = _chat_part(PDF_BYTES, "report.pdf", "application/pdf")
    first = asyncio.run(_materialize_file_parts([part]))[0]["text"]
    stale = _cached_path(first)
    os.unlink(stale)  # simulate the 24h cache cleanup
    second = asyncio.run(_materialize_file_parts([part]))[0]["text"]
    fresh = _cached_path(second)
    assert fresh != stale
    assert os.path.isfile(fresh)


def test_materialize_rejects_bytes_that_lie_about_being_an_image():
    with pytest.raises(ValueError) as exc:
        asyncio.run(_materialize_file_parts([_chat_part(b"not an image at all", "x.png", "image/png")]))
    assert str(exc.value).startswith("file_rejected:")


def test_materialized_output_survives_normalization():
    """End-to-end: the shape materialize emits must pass the validator that used to reject it."""
    content = [{"type": "text", "text": "read this"},
               _chat_part(PDF_BYTES, "report.pdf", "application/pdf")]
    normalized = _normalize_multimodal_content(asyncio.run(_materialize_file_parts(content)))
    # Text-only content collapses to a plain string by design.
    assert isinstance(normalized, str)
    assert "read this" in normalized
    assert "report.pdf" in normalized


def test_normalize_still_rejects_an_unmaterialized_file_part():
    """Skipping materialization must fail loudly, never drop the attachment silently."""
    with pytest.raises(ValueError) as exc:
        _normalize_multimodal_content([_chat_part(PDF_BYTES, "report.pdf", "application/pdf")])
    assert str(exc.value).startswith("unsupported_content_type:")


# --- request-level guarantees ------------------------------------------------------

def test_file_only_turn_is_not_treated_as_empty():
    """An attachment with no caption is a real message; the empty-turn guard must allow it."""
    assert _content_has_visible_payload([_chat_part(PDF_BYTES, "report.pdf", "application/pdf")])
    assert _content_has_visible_payload([_responses_part(PDF_BYTES, "r.pdf", "application/pdf")])


def test_file_too_large_maps_to_413_everything_else_to_400():
    assert _multimodal_validation_error(
        ValueError("file_too_large:too big"), param="message").status == 413
    for raw in ("invalid_file_part:bad", "unsupported_file_reference:no store",
                "file_rejected:nope", "unsupported_content_type:nope"):
        assert _multimodal_validation_error(ValueError(raw), param="message").status == 400
