"""BasicAuthProvider must refuse to register when a config value is an unresolved ${env:...}.

A dashboard instance that starts without ``~/.hermes/.env`` loaded (e.g. the 2026-11-15
03:56 relaunch after an interrupted ``hermes update``) saw ``dashboard.basic_auth.secret``
/ ``password_hash`` still holding the literal ``${env:HERMES_DASHBOARD_BASIC_AUTH_*}``
placeholders: the provider registered, signed every session with the placeholder text as
the HMAC key, hashed nothing, and rejected every valid client while clearing its cookie —
a one-minute bad start signed clients out for good. ``_settings()`` must raise
``SkipRegistration`` (level ``error``) instead, so the dashboard comes up *down* on a
non-loopback bind rather than up with a known, wrong key.
"""

from __future__ import annotations

import logging

import pytest

from plugins.dashboard_auth import basic
from plugins.dashboard_auth._shared import SkipRegistration


SECRET_REF = "${env:HERMES_DASHBOARD_BASIC_AUTH_SECRET}"
HASH_REF = "${env:HERMES_DASHBOARD_BASIC_AUTH_PASSWORD_HASH}"
PASSWORD_REF = "${env:HERMES_DASHBOARD_BASIC_AUTH_PASSWORD}"
USERNAME_REF = "${env:HERMES_DASHBOARD_BASIC_AUTH_USERNAME}"


@pytest.fixture(autouse=True)
def _clear_basic_env(monkeypatch):
    for var in (
        "HERMES_DASHBOARD_BASIC_AUTH_USERNAME",
        "HERMES_DASHBOARD_BASIC_AUTH_PASSWORD",
        "HERMES_DASHBOARD_BASIC_AUTH_PASSWORD_HASH",
        "HERMES_DASHBOARD_BASIC_AUTH_SECRET",
        "HERMES_DASHBOARD_BASIC_AUTH_TTL_SECONDS",
    ):
        monkeypatch.delenv(var, raising=False)


def _config_section(section: dict, monkeypatch):
    monkeypatch.setattr(basic, "_load_config_basic_auth_section", lambda: section)


# The 2026-11-15 incident shape: every credential field still a placeholder because
# .env was not loaded and config.yaml only holds ${env:...} references.
class _StubCtx:
    def __init__(self):
        self.providers = []

    def register_dashboard_auth_provider(self, provider):
        self.providers.append(provider)


def test_all_placeholder_config_refuses_to_register(monkeypatch, caplog):
    _config_section(
        {"username": USERNAME_REF, "password_hash": HASH_REF, "secret": SECRET_REF}, monkeypatch)
    with caplog.at_level(logging.ERROR, logger=basic.logger.name):
        with pytest.raises(SkipRegistration) as excinfo:
            basic._settings()
    assert "unresolved" in excinfo.value.reason
    assert "${" in excinfo.value.reason
    assert excinfo.value.level == "error"
    # Through the real register path: logged at ERROR, provider NOT registered.
    ctx = _StubCtx()
    with caplog.at_level(logging.ERROR, logger=basic.logger.name):
        basic.register(ctx)
    assert not ctx.providers
    assert "unresolved" in basic.LAST_SKIP_REASON
    errors = [r for r in caplog.records if r.levelno == logging.ERROR]
    assert errors and "unresolved" in errors[0].getMessage()


@pytest.mark.parametrize("section,expected_key", [
    ({"username": "admin", "password_hash": HASH_REF, "secret": SECRET_REF}, "password_hash"),
    ({"username": "admin", "password": PASSWORD_REF, "secret": SECRET_REF}, "password"),
    ({"username": USERNAME_REF, "password_hash": "scrypt$16384$8$1$abc$def", "secret": SECRET_REF}, "username"),
    ({"username": "admin", "password_hash": "scrypt$16384$8$1$abc$def", "secret": SECRET_REF}, "secret"),
])
def test_each_placeholder_field_is_named(section, expected_key, monkeypatch):
    _config_section(section, monkeypatch)
    with pytest.raises(SkipRegistration) as excinfo:
        basic._settings()
    assert expected_key in excinfo.value.reason
    assert excinfo.value.level == "error"


def test_placeholder_secret_via_env_is_refused(monkeypatch):
    # env wins over config; a placeholder that arrives through the environment
    # (e.g. a .env file with the unexpanded line) must be refused too.
    _config_section({"username": "admin", "password_hash": "scrypt$16384$8$1$abc$def"}, monkeypatch)
    monkeypatch.setenv("HERMES_DASHBOARD_BASIC_AUTH_SECRET", SECRET_REF)
    with pytest.raises(SkipRegistration) as excinfo:
        basic._settings()
    assert "secret" in excinfo.value.reason


def test_placeholder_password_hash_via_env_is_refused(monkeypatch):
    _config_section({"username": "admin"}, monkeypatch)
    monkeypatch.setenv("HERMES_DASHBOARD_BASIC_AUTH_SECRET", "a" * 32)
    monkeypatch.setenv("HERMES_DASHBOARD_BASIC_AUTH_PASSWORD_HASH", HASH_REF)
    with pytest.raises(SkipRegistration) as excinfo:
        basic._settings()
    assert "password_hash" in excinfo.value.reason


def test_valid_config_still_resolves(monkeypatch):
    _config_section(
        {"username": "admin", "password_hash": "scrypt$16384$8$1$abc$def", "secret": "a" * 32},
        monkeypatch)
    kwargs = basic._settings()
    assert kwargs["username"] == "admin"
    assert kwargs["password_hash"].startswith("scrypt$")
    assert len(kwargs["secret"]) >= 16


def test_empty_username_without_placeholders_still_skips_as_before(monkeypatch):
    # The pre-existing skip reasons keep firing when nothing is a placeholder.
    _config_section({"password_hash": "scrypt$16384$8$1$abc$def"}, monkeypatch)
    with pytest.raises(SkipRegistration) as excinfo:
        basic._settings()
    assert "username is not set" in excinfo.value.reason
