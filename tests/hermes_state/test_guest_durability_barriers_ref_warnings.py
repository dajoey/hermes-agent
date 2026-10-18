"""The durability-barrier config read must not emit unresolved-ref warnings.

``apply_durability_barriers()`` reads ``database.synchronous`` via
``load_config_readonly()`` on bare gateway threads: every async-delegation
``state.db`` open (the delegation-queue drain runs each housekeeping tick,
plus queue-watch events) expands the serving profile's whole config with no
secret scope installed. A multiplexed gateway therefore emitted the journal's
recurring ``Config ref '${env:...}' ... is not set (check ~/.hermes/.env)``
burst — one full pass over the routed profile's refs per drain, forever.

The pragma read must resolve silently. Every OTHER config load keeps the
warning: an unresolved ref on a normal load path is still a user-facing
detection signal (asserted here so the silence cannot quietly swallow it).
"""

import sqlite3

import pytest

import hermes_cli.config as config_mod
from hermes_state_repair import apply_durability_barriers

_REF = "HERMES_TEST_MISSING_REF_XYZ"


@pytest.fixture()
def ref_home(tmp_path, monkeypatch):
    """A hermes home whose config carries an unresolved ``${env:}`` ref."""
    home = tmp_path / "hermes-home"
    home.mkdir()
    (home / "config.yaml").write_text(
        "database:\n"
        "  synchronous: FULL\n"
        "mcp_servers:\n"
        "  probe:\n"
        f"    headers:\n      Authorization: Bearer ${{env:{_REF}}}\n"
    )
    monkeypatch.setenv("HERMES_HOME", str(home))
    return home


def _fresh_cache(monkeypatch):
    """Loader results are cached per path (sig + env snapshot); a warm cache
    hides re-expansion, so every load under observation starts cold."""
    monkeypatch.setattr(config_mod, "_LOAD_CONFIG_CACHE", {})
    monkeypatch.setattr(config_mod, "_LAST_EXPANDED_CONFIG_BY_PATH", {}, raising=False)


def _ref_warnings(caplog):
    return [
        r for r in caplog.records
        if r.name == "hermes_cli.config" and "is not set" in r.getMessage()
        and _REF in r.getMessage()
    ]


def test_plain_read_still_warns_on_unresolved_ref(ref_home, monkeypatch, caplog):
    """Detection retained: a normal read-only load warns on unresolved refs."""
    _fresh_cache(monkeypatch)
    caplog.set_level("WARNING", logger="hermes_cli.config")
    config_mod.load_config_readonly()
    assert _ref_warnings(caplog), (
        "detection lost: unresolved ${env:} refs must still warn on normal loads")


def test_durability_barrier_read_is_silent_but_applies_pragma(ref_home, monkeypatch, caplog):
    """The barriers' pragma lookup resolves without ref-expansion warnings and
    still applies the configured synchronous level (FULL -> 2)."""
    _fresh_cache(monkeypatch)
    caplog.set_level("WARNING", logger="hermes_cli.config")
    conn = sqlite3.connect(ref_home / "state.db")
    try:
        conn.execute("PRAGMA journal_mode=DELETE")
        conn.execute("PRAGMA synchronous=1")
        apply_durability_barriers(conn)
        assert conn.execute("PRAGMA synchronous").fetchone()[0] == 2
        assert not _ref_warnings(caplog), (
            "the durability-barrier config read must not warn about unresolved ${env:} refs")
    finally:
        conn.close()


def test_suppression_is_scoped_to_its_context(ref_home, monkeypatch, caplog):
    """The suppression helper is silent inside its block and inert after it."""
    _fresh_cache(monkeypatch)
    caplog.set_level("WARNING", logger="hermes_cli.config")
    with config_mod.suppress_env_ref_warnings():
        config_mod.load_config_readonly()
    assert not _ref_warnings(caplog)
    _fresh_cache(monkeypatch)
    config_mod.load_config_readonly()
    assert _ref_warnings(caplog), "suppression must not leak past its context"
