"""
Tests for GET /api/executions — cron run history on the API server adapter.

Covers:
- Newest-first list with the documented envelope
- job_id filter + validation (invalid ids rejected before touching the ledger)
- limit default / bounds / non-integer rejection
- before_claimed_at cursor pass-through and echo
- Internal owner-process bookkeeping is NOT published
- error text goes through the API redactor
- Auth enforcement (401 when API_SERVER_KEY is set)
- Cron module unavailability (501 when _CRON_AVAILABLE is False)
- Ledger failure surfaces a redacted 500
"""

from unittest.mock import MagicMock, patch

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from gateway.config import PlatformConfig
from gateway.platforms.api_server import APIServerAdapter, cors_middleware

_MOD = "gateway.platforms.api_server"

VALID_JOB_ID = "aabbccddeeff"

# A full ledger row as cron/executions.list_executions actually returns it —
# including the internal owner-process columns the REST projection must drop.
SAMPLE_ROW = {
    "id": "e40a9b7ce3fb45ebabf9dd3de210c2d6",
    "job_id": VALID_JOB_ID,
    "source": "builtin",
    "process_id": "deadbeefdeadbeefdeadbeefdeadbeef",
    "pid": 31337,
    "process_started_at": 123456789,
    "status": "completed",
    "handoff_pending": 0,
    "handoff_started_at": None,
    "claimed_at": "2026-09-03T19:09:29.276917-04:00",
    "started_at": "2026-09-03T19:09:29.400000-04:00",
    "finished_at": "2026-09-03T19:10:02.100000-04:00",
    "error": None,
}

INTERNAL_FIELDS = (
    "process_id", "pid", "process_started_at",
    "handoff_pending", "handoff_started_at",
)


def _make_adapter(api_key: str = "") -> APIServerAdapter:
    extra = {}
    if api_key:
        extra["key"] = api_key
    return APIServerAdapter(PlatformConfig(enabled=True, extra=extra))


def _create_app(adapter: APIServerAdapter) -> web.Application:
    app = web.Application(middlewares=[cors_middleware])
    app["api_server_adapter"] = adapter
    app.router.add_get("/api/executions", adapter._handle_list_executions)
    return app


@pytest.fixture
def adapter():
    return _make_adapter()


@pytest.fixture
def auth_adapter():
    return _make_adapter(api_key="sk-secret")


class TestListExecutions:
    @pytest.mark.asyncio
    async def test_list_executions_envelope(self, adapter):
        """GET /api/executions returns the documented list envelope."""
        app = _create_app(adapter)
        mock_list = MagicMock(return_value=[SAMPLE_ROW])
        async with TestClient(TestServer(app)) as cli:
            with patch(f"{_MOD}._CRON_AVAILABLE", True), patch(
                f"{_MOD}._cron_list_executions", mock_list
            ):
                resp = await cli.get("/api/executions")
                assert resp.status == 200
                data = await resp.json()

        assert data["object"] == "list"
        assert data["pagination"] == {
            "limit": 50, "before_claimed_at": None, "returned": 1,
        }
        row = data["data"][0]
        assert row == {
            "id": SAMPLE_ROW["id"],
            "job_id": VALID_JOB_ID,
            "status": "completed",
            "source": "builtin",
            "claimed_at": SAMPLE_ROW["claimed_at"],
            "started_at": SAMPLE_ROW["started_at"],
            "finished_at": SAMPLE_ROW["finished_at"],
            "error": None,
        }
        mock_list.assert_called_once_with(
            job_id=None, limit=50, before_claimed_at=None,
        )

    @pytest.mark.asyncio
    async def test_internal_process_fields_not_published(self, adapter):
        """Owner-process bookkeeping must not leak host PIDs to API clients."""
        app = _create_app(adapter)
        async with TestClient(TestServer(app)) as cli:
            with patch(f"{_MOD}._CRON_AVAILABLE", True), patch(
                f"{_MOD}._cron_list_executions", MagicMock(return_value=[SAMPLE_ROW])
            ):
                resp = await cli.get("/api/executions")
                data = await resp.json()

        row = data["data"][0]
        for field in INTERNAL_FIELDS:
            assert field not in row, f"{field} must not be published"

    @pytest.mark.asyncio
    async def test_error_text_is_redacted(self, adapter):
        """Stored failure text crosses the boundary through the redactor."""
        app = _create_app(adapter)
        failed = {
            **SAMPLE_ROW,
            "status": "failed",
            "error": "delivery failed: Bearer sk-abcdefghijklmnopqrstuvwxyz012345",
        }
        async with TestClient(TestServer(app)) as cli:
            with patch(f"{_MOD}._CRON_AVAILABLE", True), patch(
                f"{_MOD}._cron_list_executions", MagicMock(return_value=[failed])
            ):
                resp = await cli.get("/api/executions")
                data = await resp.json()

        assert "sk-abcdefghijklmnopqrstuvwxyz012345" not in data["data"][0]["error"]

    @pytest.mark.asyncio
    async def test_empty_ledger(self, adapter):
        """No rows is a 200 with an empty list, not a 404."""
        app = _create_app(adapter)
        async with TestClient(TestServer(app)) as cli:
            with patch(f"{_MOD}._CRON_AVAILABLE", True), patch(
                f"{_MOD}._cron_list_executions", MagicMock(return_value=[])
            ):
                resp = await cli.get("/api/executions")
                assert resp.status == 200
                data = await resp.json()

        assert data["data"] == []
        assert data["pagination"]["returned"] == 0


class TestJobIdFilter:
    @pytest.mark.asyncio
    async def test_job_id_filter_forwarded(self, adapter):
        app = _create_app(adapter)
        mock_list = MagicMock(return_value=[SAMPLE_ROW])
        async with TestClient(TestServer(app)) as cli:
            with patch(f"{_MOD}._CRON_AVAILABLE", True), patch(
                f"{_MOD}._cron_list_executions", mock_list
            ):
                resp = await cli.get(f"/api/executions?job_id={VALID_JOB_ID}")
                assert resp.status == 200

        mock_list.assert_called_once_with(
            job_id=VALID_JOB_ID, limit=50, before_claimed_at=None,
        )

    @pytest.mark.asyncio
    async def test_invalid_job_id_rejected_before_ledger(self, adapter):
        """A bad job_id is a 400 and never reaches the ledger."""
        app = _create_app(adapter)
        mock_list = MagicMock(return_value=[])
        async with TestClient(TestServer(app)) as cli:
            with patch(f"{_MOD}._CRON_AVAILABLE", True), patch(
                f"{_MOD}._cron_list_executions", mock_list
            ):
                resp = await cli.get("/api/executions?job_id=../../etc/passwd")
                assert resp.status == 400
                data = await resp.json()

        assert "Invalid job ID" in data["error"]
        mock_list.assert_not_called()


class TestLimit:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("value", ["1", "500", "200"])
    async def test_limit_accepted_in_range(self, adapter, value):
        app = _create_app(adapter)
        mock_list = MagicMock(return_value=[])
        async with TestClient(TestServer(app)) as cli:
            with patch(f"{_MOD}._CRON_AVAILABLE", True), patch(
                f"{_MOD}._cron_list_executions", mock_list
            ):
                resp = await cli.get(f"/api/executions?limit={value}")
                assert resp.status == 200
                data = await resp.json()

        assert data["pagination"]["limit"] == int(value)
        assert mock_list.call_args[1]["limit"] == int(value)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("value", ["0", "-1", "501", "9999"])
    async def test_limit_out_of_range_rejected(self, adapter, value):
        """Out-of-range limits are a 400, not silently clamped."""
        app = _create_app(adapter)
        mock_list = MagicMock(return_value=[])
        async with TestClient(TestServer(app)) as cli:
            with patch(f"{_MOD}._CRON_AVAILABLE", True), patch(
                f"{_MOD}._cron_list_executions", mock_list
            ):
                resp = await cli.get(f"/api/executions?limit={value}")
                assert resp.status == 400

        mock_list.assert_not_called()

    @pytest.mark.asyncio
    async def test_limit_non_integer_rejected(self, adapter):
        app = _create_app(adapter)
        mock_list = MagicMock(return_value=[])
        async with TestClient(TestServer(app)) as cli:
            with patch(f"{_MOD}._CRON_AVAILABLE", True), patch(
                f"{_MOD}._cron_list_executions", mock_list
            ):
                resp = await cli.get("/api/executions?limit=abc")
                assert resp.status == 400

        mock_list.assert_not_called()

    @pytest.mark.asyncio
    async def test_blank_limit_uses_default(self, adapter):
        """An empty ?limit= (common from a UI with no value set) is not a 400."""
        app = _create_app(adapter)
        mock_list = MagicMock(return_value=[])
        async with TestClient(TestServer(app)) as cli:
            with patch(f"{_MOD}._CRON_AVAILABLE", True), patch(
                f"{_MOD}._cron_list_executions", mock_list
            ):
                resp = await cli.get("/api/executions?limit=")
                assert resp.status == 200

        assert mock_list.call_args[1]["limit"] == 50


class TestCursor:
    @pytest.mark.asyncio
    async def test_cursor_forwarded_and_echoed(self, adapter):
        app = _create_app(adapter)
        cursor = SAMPLE_ROW["claimed_at"]
        mock_list = MagicMock(return_value=[])
        async with TestClient(TestServer(app)) as cli:
            with patch(f"{_MOD}._CRON_AVAILABLE", True), patch(
                f"{_MOD}._cron_list_executions", mock_list
            ):
                resp = await cli.get(
                    "/api/executions", params={"before_claimed_at": cursor}
                )
                assert resp.status == 200
                data = await resp.json()

        assert mock_list.call_args[1]["before_claimed_at"] == cursor
        assert data["pagination"]["before_claimed_at"] == cursor

    @pytest.mark.asyncio
    async def test_blank_cursor_becomes_none(self, adapter):
        app = _create_app(adapter)
        mock_list = MagicMock(return_value=[])
        async with TestClient(TestServer(app)) as cli:
            with patch(f"{_MOD}._CRON_AVAILABLE", True), patch(
                f"{_MOD}._cron_list_executions", mock_list
            ):
                resp = await cli.get("/api/executions?before_claimed_at=")
                assert resp.status == 200

        assert mock_list.call_args[1]["before_claimed_at"] is None

    @pytest.mark.asyncio
    async def test_oversized_cursor_rejected(self, adapter):
        app = _create_app(adapter)
        mock_list = MagicMock(return_value=[])
        async with TestClient(TestServer(app)) as cli:
            with patch(f"{_MOD}._CRON_AVAILABLE", True), patch(
                f"{_MOD}._cron_list_executions", mock_list
            ):
                resp = await cli.get("/api/executions?before_claimed_at=" + "x" * 65)
                assert resp.status == 400

        mock_list.assert_not_called()


class TestAuthAndAvailability:
    @pytest.mark.asyncio
    async def test_auth_required(self, auth_adapter):
        app = _create_app(auth_adapter)
        mock_list = MagicMock(return_value=[SAMPLE_ROW])
        async with TestClient(TestServer(app)) as cli:
            with patch(f"{_MOD}._CRON_AVAILABLE", True), patch(
                f"{_MOD}._cron_list_executions", mock_list
            ):
                resp = await cli.get("/api/executions")
                assert resp.status == 401

        mock_list.assert_not_called()

    @pytest.mark.asyncio
    async def test_auth_passes_with_valid_key(self, auth_adapter):
        app = _create_app(auth_adapter)
        async with TestClient(TestServer(app)) as cli:
            with patch(f"{_MOD}._CRON_AVAILABLE", True), patch(
                f"{_MOD}._cron_list_executions", MagicMock(return_value=[])
            ):
                resp = await cli.get(
                    "/api/executions",
                    headers={"Authorization": "Bearer sk-secret"},
                )
                assert resp.status == 200

    @pytest.mark.asyncio
    async def test_cron_unavailable(self, adapter):
        app = _create_app(adapter)
        async with TestClient(TestServer(app)) as cli:
            with patch(f"{_MOD}._CRON_AVAILABLE", False):
                resp = await cli.get("/api/executions")
                assert resp.status == 501
                data = await resp.json()

        assert "not available" in data["error"].lower()

    @pytest.mark.asyncio
    async def test_ledger_failure_is_redacted_500(self, adapter):
        app = _create_app(adapter)
        boom = MagicMock(
            side_effect=RuntimeError(
                "db locked at /home/u/.hermes/cron/executions.db "
                "token=sk-abcdefghijklmnopqrstuvwxyz012345"
            )
        )
        async with TestClient(TestServer(app)) as cli:
            with patch(f"{_MOD}._CRON_AVAILABLE", True), patch(
                f"{_MOD}._cron_list_executions", boom
            ):
                resp = await cli.get("/api/executions")
                assert resp.status == 500
                data = await resp.json()

        assert "sk-abcdefghijklmnopqrstuvwxyz012345" not in data["error"]


class TestRouteRegistration:
    def test_route_registered_natively_and_profile_prefixed(self, adapter):
        """The route table entry is what gets the /p/{profile} mirror."""
        table = adapter._http_route_table()
        entry = [
            (m, p) for m, p, h in table
            if p == "/api/executions" and h == adapter._handle_list_executions
        ]
        assert entry == [("GET", "/api/executions")]


class TestLedgerContract:
    def test_list_executions_signature_matches_call(self):
        """Guard the handler's kwargs against a ledger signature change."""
        import inspect

        from cron.executions import list_executions

        params = inspect.signature(list_executions).parameters
        for name in ("job_id", "limit", "before_claimed_at"):
            assert name in params, f"list_executions lost the {name} parameter"
            assert params[name].kind is inspect.Parameter.KEYWORD_ONLY

    def test_public_fields_exist_on_real_rows(self):
        """Every published field is a real column on the executions table."""
        import sqlite3
        import tempfile
        from pathlib import Path

        import cron.executions as ex

        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "executions.db"
            conn = sqlite3.connect(db)
            try:
                ex._initialize_schema(conn)
                cols = {
                    r[1] for r in conn.execute("PRAGMA table_info(executions)")
                }
            finally:
                conn.close()

        missing = set(APIServerAdapter._EXECUTION_PUBLIC_FIELDS) - cols
        assert not missing, f"published fields absent from the ledger: {missing}"
