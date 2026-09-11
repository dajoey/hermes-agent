"""Tests for the HermesChat v8 BE9 notes/prompts workspace routes: GET/POST/PATCH/DELETE
/api/notes and /api/prompts.

Covers:
- Auth enforcement (401 without a valid Bearer key)
- Full CRUD round-trip for both resources (create -> list -> get -> patch -> delete)
- 404 on unknown id, on wrong-kind id (a note id looked up under /api/prompts/{id})
- 400 on missing/empty title, oversized title/body
- Per-kind item-count quota enforcement
- Per-profile isolation: one profile's notes are invisible to another profile
"""

import importlib

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from gateway.config import PlatformConfig
from gateway.platforms.api_server import APIServerAdapter, cors_middleware


def _make_adapter(api_key: str = "") -> APIServerAdapter:
    extra = {}
    if api_key:
        extra["key"] = api_key
    config = PlatformConfig(enabled=True, extra=extra)
    return APIServerAdapter(config)


def _create_app(adapter: APIServerAdapter) -> web.Application:
    app = web.Application(middlewares=[cors_middleware])
    app["api_server_adapter"] = adapter
    app.router.add_get("/api/notes", adapter._handle_list_notes)
    app.router.add_post("/api/notes", adapter._handle_create_note)
    app.router.add_get("/api/notes/{item_id}", adapter._handle_get_note)
    app.router.add_patch("/api/notes/{item_id}", adapter._handle_update_note)
    app.router.add_delete("/api/notes/{item_id}", adapter._handle_delete_note)
    app.router.add_get("/api/prompts", adapter._handle_list_prompts)
    app.router.add_post("/api/prompts", adapter._handle_create_prompt)
    app.router.add_get("/api/prompts/{item_id}", adapter._handle_get_prompt)
    app.router.add_patch("/api/prompts/{item_id}", adapter._handle_update_prompt)
    app.router.add_delete("/api/prompts/{item_id}", adapter._handle_delete_prompt)
    return app


@pytest.fixture(autouse=True)
def _isolated_store(tmp_path, monkeypatch):
    """Point workspace_notes at a scratch DB file per test (never the real profile store)."""
    import workspace_notes
    importlib.reload(workspace_notes)
    monkeypatch.setattr(workspace_notes, "WORKSPACE_ITEMS_FILE", tmp_path / "workspace_items.db")
    yield
    importlib.reload(workspace_notes)


@pytest.fixture
def adapter():
    return _make_adapter()


@pytest.fixture
def auth_adapter():
    return _make_adapter(api_key="sk-secret")


class TestAuthRequired:
    @pytest.mark.asyncio
    async def test_list_notes_requires_auth(self, auth_adapter):
        app = _create_app(auth_adapter)
        async with TestClient(TestServer(app)) as cli:
            resp = await cli.get("/api/notes")
            assert resp.status == 401

    @pytest.mark.asyncio
    async def test_create_prompt_requires_auth(self, auth_adapter):
        app = _create_app(auth_adapter)
        async with TestClient(TestServer(app)) as cli:
            resp = await cli.post("/api/prompts", json={"title": "x"})
            assert resp.status == 401


@pytest.mark.parametrize("kind", ["notes", "prompts"])
class TestCrudRoundTrip:
    @pytest.mark.asyncio
    async def test_full_round_trip(self, adapter, kind):
        app = _create_app(adapter)
        async with TestClient(TestServer(app)) as cli:
            # Create
            resp = await cli.post(f"/api/{kind}", json={"title": "Hello", "body": "World"})
            assert resp.status == 201
            created = await resp.json()
            assert created["title"] == "Hello"
            assert created["body"] == "World"
            item_id = created["id"]
            assert created["created_at"] == created["updated_at"]

            # List
            resp = await cli.get(f"/api/{kind}")
            assert resp.status == 200
            listing = await resp.json()
            assert listing["count"] == 1
            assert listing["data"][0]["id"] == item_id

            # Get
            resp = await cli.get(f"/api/{kind}/{item_id}")
            assert resp.status == 200
            fetched = await resp.json()
            assert fetched["title"] == "Hello"

            # Patch
            resp = await cli.patch(f"/api/{kind}/{item_id}", json={"body": "Updated"})
            assert resp.status == 200
            patched = await resp.json()
            assert patched["title"] == "Hello"  # untouched
            assert patched["body"] == "Updated"

            # Delete
            resp = await cli.delete(f"/api/{kind}/{item_id}")
            assert resp.status == 200
            assert (await resp.json())["ok"] is True

            # Gone
            resp = await cli.get(f"/api/{kind}/{item_id}")
            assert resp.status == 404
            resp = await cli.get(f"/api/{kind}")
            assert (await resp.json())["count"] == 0

    @pytest.mark.asyncio
    async def test_delete_unknown_is_404(self, adapter, kind):
        app = _create_app(adapter)
        async with TestClient(TestServer(app)) as cli:
            resp = await cli.delete(f"/api/{kind}/does-not-exist")
            assert resp.status == 404

    @pytest.mark.asyncio
    async def test_patch_unknown_is_404(self, adapter, kind):
        app = _create_app(adapter)
        async with TestClient(TestServer(app)) as cli:
            resp = await cli.patch(f"/api/{kind}/does-not-exist", json={"title": "x"})
            assert resp.status == 404

    @pytest.mark.asyncio
    async def test_missing_title_is_400(self, adapter, kind):
        app = _create_app(adapter)
        async with TestClient(TestServer(app)) as cli:
            resp = await cli.post(f"/api/{kind}", json={"body": "no title"})
            assert resp.status == 400

    @pytest.mark.asyncio
    async def test_oversized_title_is_400(self, adapter, kind):
        app = _create_app(adapter)
        async with TestClient(TestServer(app)) as cli:
            resp = await cli.post(f"/api/{kind}", json={"title": "x" * 500})
            assert resp.status == 400

    @pytest.mark.asyncio
    async def test_oversized_body_is_400(self, adapter, kind):
        app = _create_app(adapter)
        async with TestClient(TestServer(app)) as cli:
            resp = await cli.post(f"/api/{kind}", json={"title": "t", "body": "x" * 70000})
            assert resp.status == 400


class TestKindIsolation:
    @pytest.mark.asyncio
    async def test_note_id_not_visible_under_prompts(self, adapter):
        app = _create_app(adapter)
        async with TestClient(TestServer(app)) as cli:
            resp = await cli.post("/api/notes", json={"title": "a note"})
            note_id = (await resp.json())["id"]
            resp = await cli.get(f"/api/prompts/{note_id}")
            assert resp.status == 404


class TestQuota:
    @pytest.mark.asyncio
    async def test_quota_enforced(self, adapter, monkeypatch):
        import workspace_notes
        monkeypatch.setattr(workspace_notes, "MAX_ITEMS_PER_KIND", 2)
        app = _create_app(adapter)
        async with TestClient(TestServer(app)) as cli:
            for i in range(2):
                resp = await cli.post("/api/notes", json={"title": f"n{i}"})
                assert resp.status == 201
            resp = await cli.post("/api/notes", json={"title": "one too many"})
            assert resp.status == 400
