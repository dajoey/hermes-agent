"""The import-time provider-injection config read must not emit unresolved-ref warnings.

Importing ``hermes_cli.config`` runs ``_inject_profile_env_vars()`` at module
scope. Its ``list_providers()`` discovery reads ``plugins.enabled`` through a
full ``load_config()``, which expands the whole config — with no secret scope
installed and always before ``load_hermes_dotenv()`` populates the process
environment. Every hermes process pays this at bootstrap, and a gateway start
pays it twice (``hermes_bootstrap`` re-execs the interpreter for the venv
pass), so every restart opened with two full
``Config ref '${env:...}' ... is not set (check ~/.hermes/.env)`` warning
bursts before any turn ran.

The import-time read must resolve silently. Every normal load keeps the
warning: an unresolved ref on a user-facing load path is still the detection
signal (asserted here so the silence cannot quietly swallow it).
"""

import pytest

import hermes_cli.config as config_mod
import hermes_cli.plugins as plugins_mod
import providers as providers_mod

_REF = "HERMES_TEST_MISSING_REF_XYZ"


@pytest.fixture()
def ref_home(tmp_path, monkeypatch):
    """A hermes home whose config carries an unresolved ``${env:}`` ref."""
    home = tmp_path / "hermes-home"
    home.mkdir()
    (home / "config.yaml").write_text(
        "mcp_servers:\n"
        "  probe:\n"
        f"    headers:\n      Authorization: Bearer ${{env:{_REF}}}\n"
    )
    monkeypatch.setenv("HERMES_HOME", str(home))
    return home


def _fresh_caches(monkeypatch):
    """Loader and discovery results are cached per process; observation starts cold."""
    monkeypatch.setattr(config_mod, "_LOAD_CONFIG_CACHE", {})
    monkeypatch.setattr(config_mod, "_LAST_EXPANDED_CONFIG_BY_PATH", {}, raising=False)
    monkeypatch.setattr(providers_mod, "_discovered", False)
    monkeypatch.setattr(providers_mod, "_PROVIDER_LIST_CACHE", None)


def _spy_enabled_plugins(monkeypatch):
    """Record that discovery actually performed its config read, so a pass
    cannot come from the chain being skipped. Discovery resolves the name
    from ``hermes_cli.plugins`` at call time (providers/__init__ imports it
    inside the function), so that binding is the one to watch."""
    calls = []
    original = plugins_mod._get_enabled_plugins

    def wrapped(*args, **kwargs):
        calls.append(True)
        return original(*args, **kwargs)

    monkeypatch.setattr(plugins_mod, "_get_enabled_plugins", wrapped)
    return calls


def _ref_warnings(caplog):
    return [
        r for r in caplog.records
        if r.name == "hermes_cli.config" and "is not set" in r.getMessage()
        and _REF in r.getMessage()
    ]


def test_import_time_provider_injection_is_silent_on_unresolved_ref(
        ref_home, monkeypatch, caplog):
    """The discovery config read behind _inject_profile_env_vars resolves
    without ref-expansion warnings."""
    _fresh_caches(monkeypatch)
    calls = _spy_enabled_plugins(monkeypatch)
    caplog.set_level("WARNING", logger="hermes_cli.config")
    config_mod._inject_profile_env_vars()
    assert calls, "discovery did not run; the test no longer exercises the import-time chain"
    assert not _ref_warnings(caplog), (
        "the import-time provider-injection config read must not warn "
        "about unresolved ${env:} refs")


def test_normal_load_after_injection_still_warns(ref_home, monkeypatch, caplog):
    """Detection retained: after the import-time read, a normal load still
    warns on the same unresolved ref."""
    config_mod._inject_profile_env_vars()
    _fresh_caches(monkeypatch)
    caplog.set_level("WARNING", logger="hermes_cli.config")
    config_mod.load_config_readonly()
    assert _ref_warnings(caplog), (
        "detection lost: unresolved ${env:} refs must still warn on normal loads")
