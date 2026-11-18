"""A Kanban card's container must bind the card's workspace, and say where it is.

The S4 docker trial (t_b85bb883) found that a card whose terminal backend was
``docker`` ran in a sandbox the card could not write to: ``/workspace`` was a
tmpfs, the card's own workspace directory was not mounted at all, and
``$HERMES_KANBAN_WORKSPACE`` — the path every Kanban card is told to work in —
was empty inside the container. Files written by the card were gone with the
container; the host never saw them.

Pinned here:
  1. ``_get_env_config()`` binds the card's workspace and works in it.
  2. ``_resolve_task_host_cwd()`` treats the card workspace as the mount source.
  3. ``DockerEnvironment`` emits ``-v <card workspace>:/workspace`` and repoints
     ``$HERMES_KANBAN_WORKSPACE`` at the in-container path.
  4. A container that is NOT a card's gets none of this.
"""

import os
import subprocess

import pytest

import tools.terminal_tool as tt
from tools.environments import docker as docker_env


@pytest.fixture
def card_workspace(tmp_path, monkeypatch):
    """A Kanban card worker: HERMES_KANBAN_WORKSPACE points at a real directory."""
    workspace = tmp_path / "kanban" / "workspaces" / "t_probe"
    workspace.mkdir(parents=True)
    monkeypatch.setenv("HERMES_KANBAN_WORKSPACE", str(workspace))
    # Worker identity: the process IS the card's own worker. The predicate itself
    # (delegated children, in-process cron) is tested where it lives; here it is
    # pinned so these tests are about the mount decision.
    monkeypatch.setattr("agent.delegation_context.is_dispatcher_owned_worker_context", lambda: True)
    # The config→env bridge would rewrite TERMINAL_* from the developer's own
    # config.yaml; the environment IS what this test sets up.
    monkeypatch.setattr(tt, "_ensure_terminal_env_bridged", lambda: None)
    return workspace


def test_env_config_binds_the_card_workspace(card_workspace, monkeypatch):
    monkeypatch.setenv("TERMINAL_ENV", "docker")
    monkeypatch.delenv("TERMINAL_DOCKER_MOUNT_CWD_TO_WORKSPACE", raising=False)

    config = tt._get_env_config()

    assert config["env_type"] == "docker"
    assert config["host_cwd"] == str(card_workspace)
    assert config["cwd"] == "/workspace"
    # The profile's own "mount the process cwd" preference must not be needed for
    # the card's workspace to be mounted.
    assert config["docker_mount_cwd_to_workspace"] is True


def test_env_config_leaves_a_non_card_alone(monkeypatch):
    monkeypatch.delenv("HERMES_KANBAN_WORKSPACE", raising=False)
    monkeypatch.setenv("TERMINAL_ENV", "docker")
    monkeypatch.delenv("TERMINAL_DOCKER_MOUNT_CWD_TO_WORKSPACE", raising=False)

    config = tt._get_env_config()

    assert config["host_cwd"] is None
    assert config["docker_mount_cwd_to_workspace"] is False


def test_resolve_task_host_cwd_returns_the_card_workspace(card_workspace):
    config = {"env_type": "docker", "docker_mount_cwd_to_workspace": False, "host_cwd": None}
    assert tt._resolve_task_host_cwd(config, "card") == str(card_workspace)


def test_workspace_mount_source_ignores_in_container_paths(monkeypatch):
    monkeypatch.setattr("agent.delegation_context.is_dispatcher_owned_worker_context", lambda: True)
    monkeypatch.setenv("HERMES_KANBAN_WORKSPACE", "/workspace")
    assert tt._kanban_workspace_mount_source() is None
    monkeypatch.setenv("HERMES_KANBAN_WORKSPACE", "/does/not/exist/t_probe")
    assert tt._kanban_workspace_mount_source() is None


def _docker_calls(monkeypatch):
    """Capture ``docker`` argv, as tests/tools/test_docker_environment.py does."""
    docker_env._cgroup_limits_ok = True
    calls = []

    def _run(cmd, **kwargs):
        calls.append((list(cmd) if isinstance(cmd, list) else cmd, kwargs))
        if isinstance(cmd, list) and len(cmd) >= 2:
            if cmd[1] == "version":
                return subprocess.CompletedProcess(cmd, 0, stdout="Docker version", stderr="")
            if cmd[1] == "run":
                return subprocess.CompletedProcess(cmd, 0, stdout="fake-container-id\n", stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(docker_env, "find_docker", lambda: "/usr/bin/docker")
    monkeypatch.setattr(docker_env.subprocess, "run", _run)
    return calls


def _make_env(monkeypatch, **overrides):
    calls = _docker_calls(monkeypatch)
    # init_session would run a real ``docker exec`` against the fake container id
    # (one snapshot bootstrap + a non-login probe, each to timeout). The docker
    # argv this test inspects is built before it.
    monkeypatch.setattr(docker_env.DockerEnvironment, "init_session", lambda self: None)
    kwargs = dict(
        image="python:3.11", cwd="/workspace", timeout=60, persistent_filesystem=False,
        task_id="t_probe", host_cwd=None, auto_mount_cwd=False, kanban_workspace=None,
    )
    kwargs.update(overrides)
    env = docker_env.DockerEnvironment(**kwargs)
    return env, calls


def _run_args(calls):
    runs = [c for c in calls if isinstance(c[0], list) and len(c[0]) >= 2 and c[0][1] == "run"]
    assert runs, "docker run was never called"
    return " ".join(runs[0][0]), runs[0][0], runs[0][1]


def test_card_container_binds_the_workspace_and_repoints_the_variable(card_workspace, monkeypatch):
    env, calls = _make_env(
        monkeypatch, host_cwd=str(card_workspace), auto_mount_cwd=True,
        kanban_workspace=str(card_workspace),
    )

    joined, argv, _kwargs = _run_args(calls)
    assert f"{card_workspace}:/workspace" in joined
    # No tmpfs /workspace: it is the bind.
    assert not any(a.startswith("/workspace:") for a in argv)
    # The value the container's shell will export is the in-container path, not
    # the host path the worker process carries.
    assert env._init_env_values["HERMES_KANBAN_WORKSPACE"] == "/workspace"
    # Name-only -e flag: the value never reaches world-readable argv.
    assert argv[argv.index("-e") + 1] == "HERMES_KANBAN_WORKSPACE" or "HERMES_KANBAN_WORKSPACE" in argv
    assert "HERMES_KANBAN_WORKSPACE=/workspace" not in joined


def test_a_plain_container_gets_no_kanban_variable(monkeypatch, tmp_path):
    monkeypatch.delenv("HERMES_KANBAN_WORKSPACE", raising=False)
    project = tmp_path / "project"
    project.mkdir()
    env, calls = _make_env(monkeypatch, host_cwd=str(project), auto_mount_cwd=True)

    joined, _argv, _kwargs = _run_args(calls)
    assert f"{project}:/workspace" in joined
    assert "HERMES_KANBAN_WORKSPACE" not in env._init_env_values


def test_forwarded_host_workspace_cannot_override_the_in_container_path(card_workspace, monkeypatch):
    """A passthrough/forwarded host value must not put the unusable host path back."""
    from tools.environments import remote_common
    monkeypatch.setattr(
        remote_common, "resolve_passthrough_env",
        lambda *a, **k: ({"HERMES_KANBAN_WORKSPACE": str(card_workspace)}, set()),
    )
    monkeypatch.setattr(docker_env.DockerEnvironment, "_resolve_passthrough_env",
                        lambda self: ({"HERMES_KANBAN_WORKSPACE": str(card_workspace)}, set()))

    env, _calls = _make_env(
        monkeypatch, host_cwd=str(card_workspace), auto_mount_cwd=True,
        kanban_workspace=str(card_workspace),
    )

    assert env._init_env_values["HERMES_KANBAN_WORKSPACE"] == "/workspace"


def test_workspace_mount_source_ignores_a_session_that_is_not_the_card_worker(monkeypatch, tmp_path):
    """A stale variable in a process that does not own a card binds nothing."""
    workspace = tmp_path / "elsewhere"
    workspace.mkdir()
    monkeypatch.setenv("HERMES_KANBAN_WORKSPACE", str(workspace))
    monkeypatch.setattr("agent.delegation_context.is_dispatcher_owned_worker_context", lambda: False)
    assert tt._kanban_workspace_mount_source() is None


def test_kanban_workspace_is_not_read_from_a_stale_directory(monkeypatch, tmp_path):
    """A workspace path that no longer exists mounts nothing (deleted scratch)."""
    monkeypatch.setenv("HERMES_KANBAN_WORKSPACE", str(tmp_path / "gone"))
    assert tt._kanban_workspace_mount_source() is None


def test_mount_source_is_ignored_for_non_docker_backends(card_workspace):
    config = {"env_type": "local", "docker_mount_cwd_to_workspace": False, "host_cwd": None}
    assert tt._resolve_task_host_cwd(config, "card") is None
    assert tt._kanban_workspace_mount_source() == str(card_workspace)
    assert os.path.isdir(str(card_workspace))
