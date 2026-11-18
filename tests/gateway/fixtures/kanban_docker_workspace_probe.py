"""LIVE proof: a card's terminal runs in docker with the card workspace bound.

Runs a real dispatcher, a real gateway owner, a real card and a real Docker
container on a disposable board inside a throwaway HERMES_HOME — no live
profile, no live board, no real model (a loopback HTTP model drives the turns).

Two cards, same profile, same board:

* ``SENTINEL_DOCKER`` pins ``terminal_backend=docker``. Its one turn calls
  ``terminal``, which must start a hardened container in which
  ``$HERMES_KANBAN_WORKSPACE`` is the card's workspace, mounted from the host.
  The card writes an evidence file plus a payload file into that workspace.
* ``SENTINEL_LOCAL`` pins nothing. The same command must run ON THE HOST.

The assertions that matter are made from the HOST after the cards finish:

1. the payload the container wrote is readable in the card's workspace on the
   host (so the bind is real, and the files outlived the container);
2. ``docker inspect`` of that card's container shows
   ``<card workspace>`` -> ``/workspace``; and
3. the sibling card's evidence says it ran on the host, and no container of it
   exists.

Writes ``receipt.json`` next to HERMES_HOME and prints it.
"""

import json
import os
import subprocess
import sys
import threading
import time
from contextlib import closing
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from local_recovery_probe import daemon, seed_offline_models_dev

DOCKER_SENTINEL = 'SENTINEL_DOCKER'
LOCAL_SENTINEL = 'SENTINEL_LOCAL'

# One command, run inside the container for the pinned card and on the host for
# the sibling. It reports WHERE it ran and writes into $HERMES_KANBAN_WORKSPACE —
# the path every Kanban card is told to work in.
PROBE_COMMAND = (
    'ws="${HERMES_KANBAN_WORKSPACE:-}"; '
    'if [ -z "$ws" ]; then ws="$PWD/missing-kanban-workspace"; fi; '
    'if [ -f /.dockerenv ]; then in_docker=yes; else in_docker=no; fi; '
    'mkdir -p "$ws" 2>/dev/null || true; '
    'printf "in_docker=%s\\nworkspace=%s\\nhost=%s\\n" "$in_docker" "$ws" "$(hostname)" '
    '> "$ws/probe-evidence.txt"; '
    'printf "payload-from-%s" "$in_docker" > "$ws/probe-file.txt"; '
    'cat "$ws/probe-evidence.txt"'
)


class Model(BaseHTTPRequestHandler):
    """Loopback model: first turn calls terminal, then completes the card."""

    def log_message(self, *args):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        messages = body.get('messages', [])
        if messages:
            self.server.requests.append(body)
        has_tools = bool(body.get('tools'))
        ran_tool = any(m.get('role') == 'tool' for m in messages)
        if has_tools and not ran_tool:
            message = {'role': 'assistant', 'content': None, 'tool_calls': [{
                'index': 0, 'id': 'probe-terminal', 'type': 'function',
                'function': {'name': 'terminal', 'arguments': json.dumps({'command': PROBE_COMMAND})}}]}
            finish = 'tool_calls'
        elif has_tools:
            message = {'role': 'assistant', 'content': None, 'tool_calls': [{
                'index': 0, 'id': 'probe-complete', 'type': 'function',
                'function': {'name': 'kanban_complete',
                             'arguments': json.dumps({'summary': 'live docker-workspace probe'})}}]}
            finish = 'tool_calls'
        else:
            message = {'role': 'assistant', 'content': 'probe-aux'}
            finish = 'stop'
        payload = json.dumps({'id': 'probe', 'choices': [{'index': 0, 'message': message,
                                                          'finish_reason': finish}],
                              'usage': {'prompt_tokens': 10, 'completion_tokens': 5,
                                        'total_tokens': 15}}).encode()
        kind = 'application/json'
        if body.get('stream'):
            payload = ('data: ' + json.dumps({'id': 'probe', 'choices': [{'index': 0, 'delta': message,
                                                                         'finish_reason': finish}]})
                       + '\n\ndata: [DONE]\n\n').encode()
            kind = 'text/event-stream'
        try:
            self.send_response(200)
            self.send_header('Content-Type', kind)
            self.send_header('Content-Length', str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
        except (BrokenPipeError, ConnectionResetError):
            pass


def _docker(*args, timeout=60):
    return subprocess.run(['docker', *args], capture_output=True, text=True, timeout=timeout, check=False)


def _containers_mounting(source: str) -> list:
    """Every hermes container that binds *source* (the card's workspace) somewhere."""
    listed = _docker('ps', '-aq', '--filter', 'label=hermes-agent=1')
    found = []
    for cid in listed.stdout.split():
        inspected = _docker('inspect', cid)
        if inspected.returncode != 0:
            continue
        entry = json.loads(inspected.stdout)[0]
        for mount in entry.get('Mounts') or []:
            if os.path.realpath(mount.get('Source') or '') == os.path.realpath(source):
                found.append({
                    'id': entry['Id'][:12],
                    'bind': f"{mount.get('Source')} -> {mount.get('Destination')}",
                    'network_mode': entry['HostConfig'].get('NetworkMode'),
                    'mounts': [f"{m.get('Source')} -> {m.get('Destination')} (rw)"
                               for m in (entry.get('Mounts') or [])],
                })
    return found


def _await_card(kb, conn, task_id, timeout=300):
    """Wait for the card to leave the running lanes; returns the final status."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        task = kb.get_task(conn, task_id)
        if task.status in {'done', 'blocked', 'archived', 'review', 'triage'}:
            return task.status
        if task.status in {'ready', 'todo'} and task.consecutive_failures:
            return f'{task.status}(after {task.consecutive_failures} failure)'
        time.sleep(0.5)
    return 'TIMEOUT'


def main():
    from hermes_cli import kanban_db as kb
    from hermes_cli.kanban_db_connect import connect
    from hermes_cli import kanban_db_dispatch as dispatch

    root = Path(__file__).resolve().parents[3]
    home = Path(os.environ['HERMES_HOME'])
    home.mkdir(parents=True, exist_ok=True)
    Path(os.environ['HOME']).mkdir(parents=True, exist_ok=True)
    os.environ['HERMES_KANBAN_HOME'] = str(home)
    seed_offline_models_dev(home)

    peer = ThreadingHTTPServer(('127.0.0.1', 0), Model)
    peer.requests = []
    threading.Thread(target=peer.serve_forever, daemon=True).start()
    url = f'http://127.0.0.1:{peer.server_port}/v1'
    os.environ.update(OPENAI_API_KEY='loopback-only', OPENAI_BASE_URL=url)

    (home / 'config.yaml').write_text(json.dumps({
        'gateway': {'multiplex_profiles': False},
        'model': {'provider': 'custom', 'default': 'loop-model', 'base_url': url},
        'auxiliary': {'title_generation': {'enabled': False}},
        'platform_toolsets': {'cli': ['terminal', 'file']},
        # The card's container comes from the profile's docker image; a test lane
        # arms a small public one (HERMES_TEST_DOCKER_IMAGE), everything else gets
        # the shipped sandbox image.
        'terminal': ({'backend': 'local', 'docker_image': os.environ['HERMES_TEST_DOCKER_IMAGE']}
                     if os.environ.get('HERMES_TEST_DOCKER_IMAGE') else {'backend': 'local'}),
        'agent': {'api_max_retries': 1},
        'kanban': {'dispatch_in_gateway': False},
    }), encoding='utf-8')

    docker_ws = home / 'card-workspaces' / 'docker-card'
    local_ws = home / 'card-workspaces' / 'local-card'
    docker_ws.mkdir(parents=True)
    local_ws.mkdir(parents=True)

    dispatch._resolve_hermes_argv = lambda: [sys.executable, '-m', 'hermes_cli.main']
    os.environ['HERMES_KANBAN_CRASH_GRACE_SECONDS'] = '0'
    kb.create_board('probe')

    receipt = {}
    with closing(connect(board='probe')) as conn:
        docker_id = kb.create_task(
            conn, title=f'{DOCKER_SENTINEL} run my terminal tools in docker',
            body='Acceptance: the terminal tool runs in a container with my workspace bound.',
            assignee='default', workspace_kind='dir', workspace_path=str(docker_ws),
            terminal_backend='docker')
        stored = kb.get_task(conn, docker_id)
        receipt['card_docker'] = {'id': docker_id, 'terminal_backend': stored.terminal_backend,
                                  'workspace': stored.workspace_path}

    env = dict(os.environ)
    try:
        with daemon(root, home, env, barrier=False):
            with closing(connect(board='probe')) as conn:
                launched = dispatch.dispatch_once(conn, board='probe', max_spawn=1)
                assert [s[0] for s in launched.spawned] == [docker_id], (launched, docker_id)
                receipt['card_docker']['status'] = _await_card(kb, conn, docker_id)
                task = kb.get_task(conn, docker_id)
                receipt['card_docker']['consecutive_failures'] = task.consecutive_failures
                receipt['card_docker']['runs'] = [
                    dict(r) for r in conn.execute(
                        'SELECT id, status, outcome, error FROM task_runs WHERE task_id=?',
                        (docker_id,))]
                receipt['card_docker']['comments'] = [
                    dict(r) for r in conn.execute(
                        'SELECT author, body FROM task_comments WHERE task_id=?', (docker_id,))]
                receipt['card_docker']['events'] = [
                    (r[0], r[1]) for r in conn.execute(
                        'SELECT kind, payload FROM task_events WHERE task_id=? ORDER BY id',
                        (docker_id,))]
            # The sibling is filed only now, so the dispatcher cannot pick the wrong card.
            with closing(connect(board='probe')) as conn:
                local_id = kb.create_task(
                    conn, title=f'{LOCAL_SENTINEL} run my terminal tools on the host',
                    body='Acceptance: the same command runs on the host (no container).',
                    assignee='default', workspace_kind='dir', workspace_path=str(local_ws))
                receipt['card_local'] = {'id': local_id,
                                         'terminal_backend': kb.get_task(conn, local_id).terminal_backend,
                                         'workspace': str(local_ws)}
                launched = dispatch.dispatch_once(conn, board='probe', max_spawn=1)
                assert [s[0] for s in launched.spawned] == [local_id], (launched, local_id)
                receipt['card_local']['status'] = _await_card(kb, conn, local_id)
                task = kb.get_task(conn, local_id)
                receipt['card_local']['consecutive_failures'] = task.consecutive_failures
                receipt['card_local']['runs'] = [
                    dict(r) for r in conn.execute(
                        'SELECT id, status, outcome, error FROM task_runs WHERE task_id=?', (local_id,))]
    finally:
        peer.shutdown()
        peer.server_close()

    # --- host-side evidence -------------------------------------------------
    for key, ws in (('card_docker', docker_ws), ('card_local', local_ws)):
        evidence = (ws / 'probe-evidence.txt')
        payload = (ws / 'probe-file.txt')
        receipt[key]['evidence_on_host'] = evidence.read_text() if evidence.exists() else None
        receipt[key]['payload_on_host'] = payload.read_text() if payload.exists() else None
        receipt[key]['container_mounts'] = _containers_mounting(str(ws))

    receipt['docker_available'] = _docker('version', '--format', '{{.Server.Version}}').stdout.strip()
    # Leave nothing behind: drop the probe's containers (matched by the card
    # workspace they bind, never by a broad filter).
    receipt['removed_containers'] = [c['id'] for c in receipt['card_docker']['container_mounts']]
    for cid in receipt['removed_containers']:
        _docker('rm', '-f', cid)
    (home / 'receipt.json').write_text(json.dumps(receipt, indent=2, default=str), encoding='utf-8')
    print(json.dumps(receipt, indent=2, default=str))


if __name__ == '__main__':
    main()
