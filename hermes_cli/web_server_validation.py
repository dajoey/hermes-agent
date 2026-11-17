"""Validation-error responses for the dashboard app: the field pointer, never the body.

FastAPI's stock ``RequestValidationError`` handler serializes each pydantic error whole,
including its ``input``. For a MISSING field that ``input`` is the entire parsed request
body, so a malformed POST to ``/auth/password-login`` answered with the password it had just
been sent; for a wrong-type field it is the offending value. Anything that persists a
response -- the fleet's agent hooks, a transcript, a log -- then holds that credential
verbatim (card t_abe3a244).

This module keeps ``type``/``loc``/``msg`` per error and drops ``input`` plus everything
else pydantic attaches (``ctx``, which can carry the offending object, and ``url``). The
envelope the app already promised is unchanged: status 422 and ``{"detail": [...]}`` with
the same triples the in-repo consumers read (``web_routers``, ``tools/mcp_oauth``,
``gateway/session_local_mcp``, ``agent/error_classifier``).
"""

from __future__ import annotations

from typing import Any

from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

# Kept from each pydantic error; ``input``/``ctx``/``url`` never leave the process.
_KEPT_ERROR_KEYS = ("type", "loc", "msg")

# A validation failure always explains itself: were an error list to carry no usable
# entry, answer with one generic reason rather than an empty ``detail``.
_GENERIC_ERROR: dict[str, Any] = {
    "type": "value_error",
    "loc": [],
    "msg": "Invalid request",
}


def sanitized_detail(exc: RequestValidationError) -> list[dict[str, Any]]:
    """The error list with only the keys a caller may rely on."""
    detail = [
        {key: err[key] for key in _KEPT_ERROR_KEYS if key in err}
        for err in exc.errors()
        if isinstance(err, dict)
    ]
    return detail or [dict(_GENERIC_ERROR)]


def validation_error_response(
    _request: Any, exc: RequestValidationError
) -> JSONResponse:
    """422 with loc/msg/type only, for every route of the app that installs it."""
    return JSONResponse(status_code=422, content={"detail": sanitized_detail(exc)})
