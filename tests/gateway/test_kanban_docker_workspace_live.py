"""Live-path proof for the Docker review-lane prerequisites (card t_81ad9afc).

Runs tests/gateway/fixtures/kanban_docker_workspace_probe.py: a real dispatcher,
a real gateway owner, two real cards on a disposable board in a throwaway
HERMES_HOME, and a real Docker container for the card that pins
``terminal_backend=docker``.

Asserts, from the host, the acceptance criteria of the card:
  * ``docker inspect`` of that card's container shows a bind of the card's
    Kanban workspace at ``/workspace``;
  * a file the container wrote there is read back on the host after the run;
  * the sibling card of the same profile ran locally, in no container at all.

Armed by ``HERMES_TEST_DOCKER_IMAGE`` (a small image with bash), the same
convention as tests/tools/test_docker_backend_real.py; skipped otherwise, so the
default suite stays hermetic. Run it with:

    HERMES_TEST_DOCKER_IMAGE=debian:13-slim \\
        python -m pytest tests/gateway/test_kanban_docker_workspace_live.py -q -s
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
PROBE = Path(__file__).parent / 'fixtures' / 'kanban_docker_workspace_probe.py'

pytestmark = pytest.mark.skipif(not os.getenv('HERMES_TEST_DOCKER_IMAGE'),
                                reason='HERMES_TEST_DOCKER_IMAGE not set')


def run_probe(tmp_path, timeout=900):
    from tests.gateway.fixtures.local_recovery_probe import child_env
    env = child_env()
    env.update(HOME=str(tmp_path / 'home'), USERPROFILE=str(tmp_path / 'home'),
               HERMES_HOME=str(tmp_path / 'state'), PYTHONPATH=str(REPO))
    # child_env() keeps only the shell's plumbing: the armed image must be passed on
    # explicitly, or the probe would pull the shipped sandbox image instead.
    env['HERMES_TEST_DOCKER_IMAGE'] = os.environ['HERMES_TEST_DOCKER_IMAGE']
    result = subprocess.run([sys.executable, str(PROBE)], env=env, cwd=REPO,
                            stdin=subprocess.DEVNULL, capture_output=True, text=True,
                            timeout=timeout, check=False)
    assert result.returncode == 0, result.stdout + result.stderr
    return json.loads((tmp_path / 'state' / 'receipt.json').read_text()), result.stdout


def test_card_runs_in_docker_with_its_workspace_bound_and_sibling_stays_local(tmp_path):
    receipt, _stdout = run_probe(tmp_path)

    docker_card, local_card = receipt['card_docker'], receipt['card_local']

    # The pin is on the card, not on the profile.
    assert docker_card['terminal_backend'] == 'docker'
    assert local_card['terminal_backend'] is None
    assert docker_card['status'] == 'done', docker_card
    assert local_card['status'] == 'done', local_card

    # Inside the container the card was told where its workspace is, and it is the
    # bind target — not the host path, which names nothing in a sandbox.
    assert docker_card['evidence_on_host'], 'the container wrote nothing back'
    assert 'in_docker=yes' in docker_card['evidence_on_host'], docker_card['evidence_on_host']
    assert 'workspace=/workspace' in docker_card['evidence_on_host'], docker_card['evidence_on_host']
    # ...and the file the CONTAINER wrote is readable on the host, after the run.
    assert docker_card['payload_on_host'] == 'payload-from-yes', docker_card

    # docker inspect: the card's workspace is bound into that container.
    binds = docker_card['container_mounts']
    assert binds, 'no container binds the card workspace'
    expected = f"{docker_card['workspace']} -> /workspace"
    assert expected in [b['bind'] for b in binds], (expected, binds)

    # The sibling card on the same profile ran on the host, in no container.
    assert 'in_docker=no' in (local_card['evidence_on_host'] or ''), local_card
    assert local_card['payload_on_host'] == 'payload-from-no', local_card
    assert local_card['container_mounts'] == [], local_card
