"""Exact-value redaction of secrets that transited a server-side vault fill (browser_vault).

Re-exported by ``agent.redact``; moved out of it unchanged.
"""

from __future__ import annotations

import threading

# ---------------------------------------------------------------------------
# Vault-value redaction registry (profile-scoped, bounded)
# ---------------------------------------------------------------------------
# Exact secret values that transited a server-side vault fill (browser_vault). Generic
# credential-shaped regexes cannot catch an arbitrary user password, so the fill path registers
# the exact bytes and every browser_* tool result (including browser_cdp Runtime.evaluate
# passthrough) is scrubbed against them before it can reach the model. Memory only: never
# persisted or logged. Keyed by profile home so a multiplex gateway never scrubs profile B's
# output with profile A's passwords (which would also confirm to B that the bytes exist), and
# bounded per profile: a fill-heavy session evicts its oldest entries rather than growing forever.
_VAULT_REDACTION_MAX_PER_PROFILE = 64
_VAULT_REDACTION_VALUES: dict = {}  # profile home → ordered {value: None}
_VAULT_REDACTION_LOCK = threading.Lock()


def _vault_scope() -> str:
    from hermes_constants import get_hermes_home
    return str(get_hermes_home())


def register_vault_redaction_value(value) -> None:
    """Register an exact vault secret value for model-facing redaction.

    Called by the vault fill path BEFORE the injection happens, so no later browser tool result
    can echo the value back into model context. Also registers the form a text input normalizes
    it to (CR/LF stripped), since that is what the page holds.
    """
    if not isinstance(value, str) or not value:
        return
    normalized = value.replace("\r", "").replace("\n", "")
    with _VAULT_REDACTION_LOCK:
        bucket = _VAULT_REDACTION_VALUES.setdefault(_vault_scope(), {})
        for v in (value, normalized):
            if v:
                bucket.pop(v, None)  # re-registering refreshes recency
                bucket[v] = None
        while len(bucket) > _VAULT_REDACTION_MAX_PER_PROFILE:
            del bucket[next(iter(bucket))]


def clear_vault_redaction_values() -> None:
    """Drop the current profile's registered values (profile teardown / explicit lock)."""
    with _VAULT_REDACTION_LOCK:
        _VAULT_REDACTION_VALUES.pop(_vault_scope(), None)


def redact_registered_vault_values(text: str) -> str:
    """Exact-substring scrub of every vault secret value registered for the current profile."""
    if not isinstance(text, str) or not text:
        return text
    with _VAULT_REDACTION_LOCK:
        bucket = _VAULT_REDACTION_VALUES.get(_vault_scope())
        values = sorted(bucket, key=len, reverse=True) if bucket else ()  # longest first: a substring never shadows its superstring
    for value in values:
        if value in text:
            text = text.replace(value, "«redacted-vault-secret»")
    return text


# ---------------------------------------------------------------------------
# Spill value-source (``tool_output.spill_redaction_secret_names``)
# ---------------------------------------------------------------------------
# A terminal spill file can hold a secret the session never fetched — a command that dumped a
# config file or environment carrying a vault-backed credential — so by-value masking from the
# fetch-time registry alone misses it. At spill settlement the strict redaction pass resolves
# these NAMES and registers their values into the registry above. Resolution is bounded: the
# session's scoped secret first (no I/O), then ONE secret-source apply pass per process+home,
# into a scratch env (never os.environ); any failure skips the name and masking continues with
# the pattern passes, which stay fully armed.
_SPILL_SOURCE_BACKEND_ATTEMPTED: set[str] = set()


def _spill_redaction_secret_names() -> list[str]:
    """Configured secret names for the spill value-source; never raises."""
    try:
        from tools.tool_output_limits import get_spill_redaction_secret_names
        return get_spill_redaction_secret_names()
    except Exception:
        return []


def _resolve_spill_secret_value(name: str, *, attempt_backend: bool) -> str | None:
    """Resolve one secret name to its value, or None on any miss (never raises)."""
    try:
        from agent.secret_scope import get_secret
        value = get_secret(name)
    except Exception:
        value = None
    if isinstance(value, str) and value:
        return value
    if not attempt_backend:
        return None
    try:
        from agent.secret_sources.registry import apply_all
        from hermes_cli.config import load_config
        cfg = load_config() or {}
        secrets_cfg = cfg.get("secrets") if isinstance(cfg, dict) else None
        scratch: dict[str, str] = {}  # never os.environ: a fetch must not leak into the session env
        apply_all(secrets_cfg if isinstance(secrets_cfg, dict) else {},
                  _vault_scope_path(), environ=scratch)
        value = scratch.get(name)
    except Exception:
        value = None
    return value if isinstance(value, str) and value else None


def _vault_scope_path():
    """The current profile home as a Path (the secret-source orchestrator wants a Path)."""
    from pathlib import Path
    return Path(_vault_scope())


def register_spill_redaction_secret_names() -> int:
    """Resolve ``tool_output.spill_redaction_secret_names`` and register each value for
    by-value masking. Called by the strict spill redaction pass at settlement; safe to call
    repeatedly (the secret-source pass runs at most once per process+home). Never raises;
    never logs a value. Returns the number of names whose value was registered."""
    names = _spill_redaction_secret_names()
    if not names:
        return 0
    home = _vault_scope()
    with _VAULT_REDACTION_LOCK:
        attempt_backend = home not in _SPILL_SOURCE_BACKEND_ATTEMPTED
        _SPILL_SOURCE_BACKEND_ATTEMPTED.add(home)  # mark first: a slow/failing pass must not re-run per settlement
    registered = 0
    for name in names:
        value = _resolve_spill_secret_value(name, attempt_backend=attempt_backend)
        if value is not None:
            register_vault_redaction_value(value)
            registered += 1
    return registered
