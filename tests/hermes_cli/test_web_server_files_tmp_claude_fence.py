"""The ``/tmp/claude-*`` agent-scratchpad fence on the dashboard file APIs (card t_86db2d45).

Claude Code parks per-uid scratchpad trees under ``/tmp/claude-<uid>/`` (plus
``/tmp/claude-*-cwd`` markers), and agent runs have dumped whole-board JSON into
them — live secret values included. A home install has no locked managed-files
root, so every readable absolute path is servable to an authenticated session;
the credential basename/dir denylist does not match (``all.json`` passes). These
tests pin the fence: the managed and fs routes refuse the trees for reads,
listings and writes, lexically and through symlinks, while ordinary ``/tmp``
files (the pytest tmp root itself lives there) stay servable.
"""

import secrets
import shutil
import sys
from pathlib import Path

import pytest

from hermes_cli import web_server

pytest.importorskip("starlette.testclient")
from starlette.testclient import TestClient

MARKER = "SYNTHETIC-t86db2d45-not-a-secret"


@pytest.fixture
def client(monkeypatch):
    previous_auth_required = getattr(web_server.app.state, "auth_required", None)
    web_server.app.state.auth_required = False
    test_client = TestClient(web_server.app)
    test_client.headers[web_server._SESSION_HEADER_NAME] = web_server._SESSION_TOKEN
    try:
        yield test_client
    finally:
        if previous_auth_required is None:
            try:
                delattr(web_server.app.state, "auth_required")
            except AttributeError:
                pass
        else:
            web_server.app.state.auth_required = previous_auth_required


@pytest.fixture
def scratch_tree():
    """A synthetic tree shaped exactly like a Claude Code scratchpad: ``/tmp/claude-<x>/probe/all.json``."""
    tree = Path("/tmp") / f"claude-fence-test-{secrets.token_hex(8)}"
    probe = tree / "probe"
    probe.mkdir(parents=True)
    (probe / "all.json").write_text(MARKER + "\n")
    tree.chmod(0o700)
    probe.chmod(0o700)
    (probe / "all.json").chmod(0o600)
    try:
        yield tree
    finally:
        shutil.rmtree(tree, ignore_errors=True)


@pytest.mark.parametrize(
    "path,expected",
    [
        ("/tmp/claude-1000", True),
        ("/tmp/claude-1000/session/scratchpad/all.json", True),
        ("/tmp/claude-0698-cwd", True),
        ("/tmp/CLAUDE-1000/x", True),  # case-blind: case-insensitive mounts
        ("/tmp/claude-1000/../claude-1000/x", True),  # parts match before any fold
        ("/tmp", False),
        ("/tmp/claude", False),
        ("/tmp/claude-photos", True),  # over-inclusive by design: deny beats convenience
        ("/tmp/pytest-of-dajoey/pytest-0/x.json", False),
        ("/var/tmp/claude-1000/x", False),
        ("/home/dajoey/claude-1000/x", False),
        ("claude-1000/x", False),
        ("/tmpx/claude-1000/x", False),
        ("C:/tmp/claude-1000/x", False),
    ],
)
def test_scratchpad_predicate(path, expected):
    from hermes_cli.web_server_files import is_agent_scratchpad_path

    assert is_agent_scratchpad_path(path) is expected


@pytest.mark.platforms("posix")
@pytest.mark.parametrize(
    "route",
    [
        "/api/files/read",
        "/api/files/download",
        "/api/fs/read-text",
        "/api/fs/read-data-url",
        "/api/fs/download",
    ],
)
def test_read_routes_refuse_tmp_claude_tree(client, scratch_tree, route):
    target = scratch_tree / "probe" / "all.json"
    response = client.get(route, params={"path": str(target)})

    assert response.status_code == 403, response.text
    assert MARKER not in response.text


@pytest.mark.platforms("posix")
def test_managed_listing_refuses_tmp_claude_tree(client, scratch_tree):
    response = client.get("/api/files", params={"path": str(scratch_tree)})

    assert response.status_code == 403, response.text
    assert "probe" not in response.text  # not even the entry names


@pytest.mark.platforms("posix")
def test_writes_into_tmp_claude_tree_refused(client, scratch_tree):
    response = client.post("/api/files/mkdir", json={"path": str(scratch_tree / "poison")})

    assert response.status_code == 403, response.text
    assert not (scratch_tree / "poison").exists()


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("route", ["/api/files/read", "/api/fs/read-text"])
def test_symlink_into_tmp_claude_tree_refused(client, scratch_tree, tmp_path, route):
    link = tmp_path / "innocent.json"
    link.symlink_to(scratch_tree / "probe" / "all.json")

    response = client.get(route, params={"path": str(link)})

    assert response.status_code == 403, response.text
    assert MARKER not in response.text


@pytest.mark.platforms("posix")
def test_ordinary_tmp_files_stay_servable(client, tmp_path):
    """The fence is the scratchpad trees, not /tmp: the pytest tmp root serves as-is."""
    target = tmp_path / "notes.txt"
    target.write_text("ordinary tmp file\n")

    managed = client.get("/api/files/read", params={"path": str(target)})
    fs = client.get("/api/fs/read-text", params={"path": str(target)})

    assert managed.status_code == 200, managed.text
    assert fs.status_code == 200, fs.text
    assert "ordinary tmp file" in fs.json()["text"]
