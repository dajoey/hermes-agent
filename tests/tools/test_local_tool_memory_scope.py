"""A foreground local terminal command runs under a per-call memory ceiling.

Incident: a bash-tool-launched ``python3`` grew to 48 GB of anonymous memory over ~90 minutes
inside the gateway's own cgroup. Nothing bounded the call, so the only stop was the unit-level
``MemoryMax`` OOM kill, which takes down every session. Background commands already run in their
own ``systemd-run --user --scope`` (``tools.process_registry``); foreground ones did not.

The live-path tests drive a real ``LocalEnvironment`` and a real transient scope, and skip where
no user systemd manager is reachable (CI containers).
"""

import os
import sys
import textwrap

import pytest

from tools.environments.local import LocalEnvironment

pytestmark = pytest.mark.platforms("linux")

_ALLOCATE_1_GIB = textwrap.dedent(
    """
    import sys
    held = []
    for _ in range(32):
        held.append(b"\\x01" * (32 * 1024 * 1024))  # written, so it is charged to the cgroup
    print("ALLOCATED-1GiB")
    """
)


def _require_user_scope() -> None:
    from tools.process_registry import _systemd_run_user_scope_available

    if not _systemd_run_user_scope_available():
        pytest.skip("no usable `systemd-run --user --scope` on this host")


def _run_python(env: LocalEnvironment, source: str) -> dict:
    path = os.path.join(env.get_temp_dir(), "mem_scope_probe.py")
    with open(path, "w", encoding="utf-8") as fh:
        # Tag the kernel-visible comm before allocating so a deliberate ceiling kill
        # reads "Killed process <pid> (mem-scope-test)" in the OOM report and stays
        # excludable by log-error-watch.py's TEST_PROBE_EXCLUDE (same pattern as the
        # herdr-oom-test probe, Helm joey-20261118-log-error-burst-jobunthree-journald-err-2).
        # prctl(PR_SET_NAME) — a /proc/self/comm write is LSM-denied on this kernel.
        fh.write(
            "import ctypes as _ct\n"
            "_ct.CDLL('libc.so.6', use_errno=True).prctl(15, b'mem-scope-test')\n"
        )
        fh.write(source)
    return env.execute(f"{sys.executable} {path}", timeout=60)


@pytest.fixture
def scoped_env(tmp_path, monkeypatch):
    # Under the gateway unit and its workers systemd sets INVOCATION_ID; that is what makes the
    # per-call scope apply by default.
    monkeypatch.setenv("INVOCATION_ID", "memory-scope-test")
    monkeypatch.setenv("TERMINAL_LOCAL_MEMORY_MAX_MB", "128")
    monkeypatch.delenv("TERMINAL_LOCAL_MEMORY_SCOPE", raising=False)
    _require_user_scope()
    env = LocalEnvironment(cwd=str(tmp_path), timeout=60)
    try:
        yield env
    finally:
        env.cleanup()


def test_runaway_foreground_command_is_killed_at_the_ceiling(scoped_env):
    result = _run_python(scoped_env, _ALLOCATE_1_GIB)

    assert "ALLOCATED-1GiB" not in result["output"]
    assert result["returncode"] != 0
    assert "memory ceiling" in result["output"]
    assert "128 MiB" in result["output"]


def test_session_survives_a_killed_command(scoped_env):
    _run_python(scoped_env, _ALLOCATE_1_GIB)

    after = scoped_env.execute("echo still-alive", timeout=30)

    assert after["returncode"] == 0
    assert "still-alive" in after["output"]


def test_command_under_the_ceiling_is_unaffected(scoped_env):
    result = _run_python(scoped_env, "print('x' * 1024)\nprint('done')\n")

    assert result["returncode"] == 0
    assert "done" in result["output"]
    assert "memory ceiling" not in result["output"]


def test_scope_can_be_switched_off(scoped_env, monkeypatch):
    monkeypatch.setenv("TERMINAL_LOCAL_MEMORY_SCOPE", "0")

    result = _run_python(scoped_env, _ALLOCATE_1_GIB)

    assert result["returncode"] == 0
    assert "ALLOCATED-1GiB" in result["output"]


# --- wrapping rules, without a live systemd -------------------------------------------------


@pytest.fixture
def fake_user_scope(monkeypatch):
    """A usable user scope, so ``memory_scoped`` builds the wrapper without spawning one."""
    import shutil

    import tools.process_registry as pr

    monkeypatch.setattr(pr, "_systemd_run_user_scope_available", lambda: True)
    monkeypatch.setattr(shutil, "which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setenv("INVOCATION_ID", "memory-scope-test")
    monkeypatch.delenv("TERMINAL_LOCAL_MEMORY_SCOPE", raising=False)


def test_wrapper_carries_ceiling_no_swap_and_the_original_command(fake_user_scope, monkeypatch):
    from tools.environments.local_memory_scope import memory_scoped

    monkeypatch.setenv("TERMINAL_LOCAL_MEMORY_MAX_MB", "256")
    command = ["/bin/bash", "-c", "echo hi"]

    scoped = memory_scoped(command, {"PATH": "/usr/bin"})

    assert scoped.argv[:3] == ["/usr/bin/systemd-run", "--user", "--scope"]
    assert f"MemoryMax={256 * 1024 * 1024}" in scoped.argv
    separator = scoped.argv.index("--")
    assert scoped.argv[separator - 2:separator] == ["--property", "MemorySwapMax=0"]
    assert scoped.argv[separator + 1:] == command
    assert scoped.ceiling_mb == 256


def test_each_call_gets_its_own_unit(fake_user_scope):
    from tools.environments.local_memory_scope import memory_scoped

    def unit_of(argv):
        return argv[argv.index("--unit") + 1]

    units = {unit_of(memory_scoped(["/bin/true"], {}).argv) for _ in range(3)}

    assert len(units) == 3


def test_not_wrapped_outside_a_systemd_unit(fake_user_scope, monkeypatch):
    from tools.environments.local_memory_scope import memory_scoped

    monkeypatch.delenv("INVOCATION_ID")
    command = ["/bin/bash", "-c", "true"]

    scoped = memory_scoped(command, {})

    assert scoped.argv == command and scoped.ceiling_mb is None


@pytest.mark.parametrize("off", ["0", "false", "False", "no", "off"])
def test_not_wrapped_when_switched_off(fake_user_scope, monkeypatch, off):
    from tools.environments.local_memory_scope import memory_scoped

    monkeypatch.setenv("TERMINAL_LOCAL_MEMORY_SCOPE", off)

    assert memory_scoped(["/bin/true"], {}).ceiling_mb is None


def test_not_wrapped_when_no_user_scope_is_reachable(fake_user_scope, monkeypatch):
    import tools.process_registry as pr
    from tools.environments.local_memory_scope import memory_scoped

    monkeypatch.setattr(pr, "_systemd_run_user_scope_available", lambda: False)

    assert memory_scoped(["/bin/true"], {}).ceiling_mb is None


def test_config_keys_reach_the_env_vars_the_ceiling_reads():
    from hermes_cli.config import terminal_config_env_var_for_key

    assert terminal_config_env_var_for_key("terminal.local_memory_max_mb") == "TERMINAL_LOCAL_MEMORY_MAX_MB"
    assert terminal_config_env_var_for_key("terminal.local_memory_scope") == "TERMINAL_LOCAL_MEMORY_SCOPE"
