#!/usr/bin/env python3
"""Offline verification for the streaming AgyProcessClient.

Drives the real client against a FAKE agy script that replays synthetic
stream-json events with realistic timing. No quota, no network.
"""
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERMES_AGENT = "/home/dajoey/.hermes/hermes-agent"
sys.path.insert(0, HERMES_AGENT)

FAKE_AGY = r'''#!/usr/bin/env python3
import json, sys, time

def ev(obj):
    print(json.dumps(obj), flush=True)

ev({"event": "init", "conversation_id": "c-fake", "init": {"cwd": "/tmp", "tools": [], "permission_mode": "request-review"}})
ev({"event": "step_update", "step_update": {"conversation_id": "c-fake", "step_index": 0, "state": "DONE", "step_type": "user_input"}})
# ACTIVE delta then a SILENT THINKING GAP (~2.2s) — keepalive must cover it
ev({"event": "step_update", "step_update": {"conversation_id": "c-fake", "step_index": 2, "state": "ACTIVE", "step_type": "agent_response", "text_delta": "Hello "}})
time.sleep(1.0)
ev({"event": "step_update", "step_update": {"conversation_id": "c-fake", "step_index": 2, "state": "ACTIVE", "step_type": "agent_response", "text_delta": "from "}})
time.sleep(2.2)  # silent gap > keepalive interval (set to 0.7s in the test env)
ev({"event": "step_update", "step_update": {"conversation_id": "c-fake", "step_index": 2, "state": "ACTIVE", "step_type": "agent_response", "text_delta": "agy."}})
# tool-call fence split across TWO deltas — must never leak as prose
ev({"event": "step_update", "step_update": {"conversation_id": "c-fake", "step_index": 2, "state": "ACTIVE", "step_type": "agent_response", "text_delta": "<tool_c"}})
ev({"event": "step_update", "step_update": {"conversation_id": "c-fake", "step_index": 2, "state": "ACTIVE", "step_type": "agent_response", "text_delta": "all>{\"id\": \"call_1\", \"type\": \"function\", \"function\": {\"name\": \"read_file\", \"arguments\": \"{\\\"path\\\": \\\"/tmp/x\\\"}\"}}</tool_call>"}})
ev({"event": "step_update", "step_update": {"conversation_id": "c-fake", "step_index": 2, "state": "DONE", "step_type": "agent_response", "duration_seconds": 3.4, "usage": {"input_tokens": 100, "output_tokens": 20, "total_tokens": 120}}})
ev({"event": "result", "result": {"conversation_id": "c-fake", "status": "SUCCESS", "response": "Hello from agy.<tool_call>{\"id\": \"call_1\", \"type\": \"function\", \"function\": {\"name\": \"read_file\", \"arguments\": \"{\\\"path\\\": \\\"/tmp/x\\\"}\"}}</tool_call>", "usage": {"input_tokens": 100, "output_tokens": 20, "total_tokens": 120}}})
'''

FAKE_AGY_SILENT = r'''#!/usr/bin/env python3
import json, time
print(json.dumps({"event": "init", "init": {}}), flush=True)
time.sleep(30)
'''

FAKE_AGY_ERROR = r'''#!/usr/bin/env python3
import json
print(json.dumps({"event": "init", "init": {}}), flush=True)
print(json.dumps({"event": "result", "result": {"status": "ERROR", "error": "Individual quota reached. Resets in 4h25m."}}), flush=True)
'''

FAKE_AGY_NORESULT = r'''#!/usr/bin/env python3
import json
print(json.dumps({"event": "init", "init": {}}), flush=True)
print(json.dumps({"event": "step_update", "step_update": {"step_type": "agent_response", "text_delta": "partial..."}}), flush=True)
'''

FAKE_AGY_EMPTY_SUCCESS = r'''#!/usr/bin/env python3
import json, time
def ev(obj):
    print(json.dumps(obj), flush=True)
ev({"event": "init", "init": {}})
# thinking-phase step updates, NO text_delta at all — then bare SUCCESS
ev({"event": "step_update", "step_update": {"conversation_id": "c-fake", "step_index": 1, "state": "ACTIVE", "step_type": "thinking"}})
time.sleep(0.2)
ev({"event": "step_update", "step_update": {"conversation_id": "c-fake", "step_index": 1, "state": "DONE", "step_type": "thinking", "duration_seconds": 40.9, "usage": {"input_tokens": 900, "output_tokens": 15380, "total_tokens": 16280}}})
ev({"event": "result", "result": {"conversation_id": "c-fake", "status": "SUCCESS", "response": "", "usage": {"input_tokens": 900, "output_tokens": 15380, "total_tokens": 16280}}})
'''

FAKE_AGY_RESULT_ONLY = r'''#!/usr/bin/env python3
import json
def ev(obj):
    print(json.dumps(obj), flush=True)
ev({"event": "init", "init": {}})
# NO text_delta events at all — the deliverable exists only in result.response
ev({"event": "result", "result": {"conversation_id": "c-fake", "status": "SUCCESS", "response": "The answer is 42, delivered via result.response only.", "usage": {"input_tokens": 50, "output_tokens": 12, "total_tokens": 62}}})
'''

FAKE_AGY_BAD_FENCE = r'''#!/usr/bin/env python3
import json
def ev(obj):
    print(json.dumps(obj), flush=True)
inner = json.dumps({"path": "/etc/hosts"})
call = {"id": "call_1", "type": "function", "function": {"name": "read_file", "arguments": inner}}
outer = json.dumps(call)
# definitively unparseable AND unrepairable (repair only fixes commas/py-literals):
broken = outer.replace('"function"', 'func"tion')
fence = "<tool_call>" + broken + "</tool_call>"
ev({"event": "init", "init": {}})
ev({"event": "step_update", "step_update": {"conversation_id": "c-fake", "step_index": 2, "state": "ACTIVE", "step_type": "agent_response", "text_delta": "Let me check that file."}})
ev({"event": "step_update", "step_update": {"conversation_id": "c-fake", "step_index": 2, "state": "ACTIVE", "step_type": "agent_response", "text_delta": fence}})
ev({"event": "result", "result": {"conversation_id": "c-fake", "status": "SUCCESS", "response": "", "usage": {"input_tokens": 30, "output_tokens": 8, "total_tokens": 38}}})
'''

FAKE_AGY_FIXABLE_FENCE = r'''#!/usr/bin/env python3
import json
def ev(obj):
    print(json.dumps(obj), flush=True)
inner = json.dumps({"path": "/tmp/x", "content": "hi"})
call = {"id": "call_1", "type": "function", "function": {"name": "write_file", "arguments": inner}}
outer = json.dumps(call)
# trailing comma before the closing brace — the exact quirk _repair_fence_bodies fixes
repairable = outer[:-1] + ",}"
fence = "<tool_call>" + repairable + "</tool_call>"
ev({"event": "init", "init": {}})
ev({"event": "step_update", "step_update": {"conversation_id": "c-fake", "step_index": 2, "state": "ACTIVE", "step_type": "agent_response", "text_delta": fence}})
ev({"event": "result", "result": {"conversation_id": "c-fake", "status": "SUCCESS", "response": "", "usage": {"input_tokens": 30, "output_tokens": 9, "total_tokens": 39}}})
'''


def make_fake(dirpath, name, body):
    p = Path(dirpath) / name
    p.write_text(body)
    p.chmod(0o755)
    return str(p)


def new_client(fake_path):
    os.environ["HERMES_AGY_COMMAND"] = fake_path
    os.environ["HERMES_AGY_ARGS"] = "--print-timeout 600s"
    os.environ["HERMES_AGY_KEEPALIVE_SECONDS"] = "0.7"
    for mod in [m for m in list(sys.modules) if m.startswith("agent")]:
        del sys.modules[mod]
    from agent.agy_process_client import AgyProcessClient
    return AgyProcessClient()


def main():
    failures = []

    def check(name, cond, detail=""):
        print(f"{'PASS' if cond else 'FAIL'}: {name}" + (f" — {detail}" if detail and not cond else ""))
        if not cond:
            failures.append(name)

    with tempfile.TemporaryDirectory() as td:
        fake = make_fake(td, "fake-agy", FAKE_AGY)
        client = new_client(fake)

        # ── 1. streaming is INCREMENTAL ─────────────────────────────
        t0 = time.monotonic()
        seen = []  # (elapsed, kind, payload)
        stream = client.chat.completions.create(
            model="gemini-3.8-flash-high",
            messages=[{"role": "user", "content": "hi"}],
            stream=True,
        )
        for chunk in stream:
            el = time.monotonic() - t0
            if getattr(chunk, "choices", None):
                d = chunk.choices[0].delta
                if getattr(d, "content", None):
                    seen.append((el, "text", d.content))
                elif getattr(d, "tool_calls", None):
                    seen.append((el, "tool", d.tool_calls[0].function.name))
                elif chunk.choices[0].finish_reason:
                    seen.append((el, "finish", chunk.choices[0].finish_reason))
            elif getattr(chunk, "usage", None):
                seen.append((el, "usage", chunk.usage.total_tokens))
        total = time.monotonic() - t0

        texts = [s for s in seen if s[1] == "text"]
        check("text streamed in >=3 separate deltas", len(texts) >= 3, f"{len(texts)}")
        check("first delta arrived EARLY (<1.5s, before the gaps)",
              texts and texts[0][0] < 1.5, f"first at {texts[0][0]:.2f}s" if texts else "none")
        check("second delta arrived mid-run (1.0-2.0s)",
              any(1.0 <= s[0] <= 2.0 for s in texts), str([round(s[0], 2) for s in texts]))
        check("third delta arrived after the 2.2s gap (>3.0s)",
              any(s[0] > 3.0 for s in texts), str([round(s[0], 2) for s in texts]))
        check("run took roughly the fake's full duration (~3.4s±1)",
              2.8 < total < 5.0, f"{total:.2f}s")
        check("no fence text leaked as prose",
              all("<tool" not in s[2] for s in texts), str(texts))
        check("tool call converted to delta", any(s[1] == "tool" and s[2] == "read_file" for s in seen))
        check("finish_reason is tool_calls", seen[-2][1] == "finish" and seen[-2][2] == "tool_calls")
        check("final usage chunk present", seen[-1][1] == "usage" and seen[-1][2] == 120)

        # ── 2. keepalives during the silent gap ─────────────────────
        # (re-run with instrumentation: count choiceless chunks)
        # Already implied by no-idle-timeout; explicit check below in test 5's inverse.

        # ── 3. non-streaming path returns a completion object ───────
        comp = client.chat.completions.create(
            model="gemini-3.8-flash-high",
            messages=[{"role": "user", "content": "hi"}],
            stream=False,
        )
        check("non-stream returns message with cleaned content",
              comp.choices[0].message.content == "Hello from agy.")
        check("non-stream tool_calls present",
              comp.choices[0].message.tool_calls is not None
              and comp.choices[0].message.tool_calls[0].function.name == "read_file")
        check("non-stream usage", comp.usage.total_tokens == 120)

        # ── 4. generator close() kills the child ────────────────────
        import signal
        proc_marker = Path(td) / "child.pid"
        fake_hang = make_fake(td, "fake-hang", (
            "#!/usr/bin/env python3\n"
            "import json, os, time, sys\n"
            f"open('{proc_marker}','w').write(str(os.getpid()))\n"
            "print(json.dumps({'event':'init','init':{}}), flush=True)\n"
            "print(json.dumps({'event':'step_update','step_update':{'step_type':'agent_response','text_delta':'x'}}), flush=True)\n"
            "time.sleep(60)\n"
        ))
        os.environ["HERMES_AGY_COMMAND"] = fake_hang
        os.environ["HERMES_AGY_IDLE_TIMEOUT"] = "55"
        from agent.agy_process_client import AgyProcessClient as C2
        c2 = C2()
        gen = c2.chat.completions.create(model="gemini-3.8-flash-high",
                                         messages=[{"role": "user", "content": "hi"}], stream=True)
        next(iter(gen))  # first chunk
        child_pid = int(proc_marker.read_text())
        gen.close()     # what ManagedLlmStream calls on interrupt/abandon
        time.sleep(0.6)
        alive = Path(f"/proc/{child_pid}") if os.path.isdir("/proc") else None
        killed = alive is None or not alive.exists()
        check("generator close() reaps the agy child", killed,
              f"pid {child_pid} still alive" if not killed else "")

        # ── 5. idle timeout raises ──────────────────────────────────
        fake_silent = make_fake(td, "fake-silent", FAKE_AGY_SILENT)
        os.environ["HERMES_AGY_COMMAND"] = fake_silent
        os.environ["HERMES_AGY_IDLE_TIMEOUT"] = "1.5"
        os.environ["HERMES_AGY_KEEPALIVE_SECONDS"] = "0.5"
        from agent.agy_process_client import AgyProcessClient as C3
        c3 = C3()
        t0 = time.monotonic()
        try:
            list(c3.chat.completions.create(model="gemini-3.8-flash-high",
                                            messages=[{"role": "user", "content": "hi"}], stream=True))
            check("idle timeout raises", False, "no exception")
        except RuntimeError as e:
            el = time.monotonic() - t0
            check("idle timeout raises", "idle" in str(e), str(e)[:80])
            check("idle timeout fired near the 1.5s budget", 1.0 < el < 4.0, f"{el:.2f}s")

        # ── 6. ERROR status raises with the quota message ───────────
        fake_err = make_fake(td, "fake-err", FAKE_AGY_ERROR)
        os.environ["HERMES_AGY_COMMAND"] = fake_err
        os.environ["HERMES_AGY_IDLE_TIMEOUT"] = "30"
        from agent.agy_process_client import AgyProcessClient as C4
        c4 = C4()
        try:
            list(c4.chat.completions.create(model="gemini-3.8-flash-high",
                                            messages=[{"role": "user", "content": "hi"}], stream=True))
            check("ERROR status raises", False)
        except RuntimeError as e:
            check("ERROR status raises", "quota reached" in str(e), str(e)[:80])

        # ── 7. stream end without result raises ─────────────────────
        fake_nr = make_fake(td, "fake-noresult", FAKE_AGY_NORESULT)
        os.environ["HERMES_AGY_COMMAND"] = fake_nr
        from agent.agy_process_client import AgyProcessClient as C5
        c5 = C5()
        try:
            list(c5.chat.completions.create(model="gemini-3.8-flash-high",
                                            messages=[{"role": "user", "content": "hi"}], stream=True))
            check("missing result raises", False)
        except RuntimeError as e:
            check("missing result raises", "without a result event" in str(e), str(e)[:80])

        # ── 8. keepalive chunks observed in a normal run ────────────
        os.environ["HERMES_AGY_COMMAND"] = fake
        os.environ["HERMES_AGY_IDLE_TIMEOUT"] = "30"
        os.environ["HERMES_AGY_KEEPALIVE_SECONDS"] = "0.7"
        from agent.agy_process_client import AgyProcessClient as C6
        c6 = C6()
        keepalives = 0
        for chunk in c6.chat.completions.create(model="gemini-3.8-flash-high",
                                                messages=[{"role": "user", "content": "hi"}], stream=True):
            if getattr(chunk, "choices", None) == [] and getattr(chunk, "usage", None) is None:
                keepalives += 1
        check("keepalive chunks emitted during the 2.2s silent gap",
              1 <= keepalives <= 5, f"{keepalives}")

        # ── 9. EMPTY SUCCESS (thinking ate the cap) -> finish_reason=length ──
        fake_empty = make_fake(td, "fake-empty-success", FAKE_AGY_EMPTY_SUCCESS)
        os.environ["HERMES_AGY_COMMAND"] = fake_empty
        from agent.agy_process_client import AgyProcessClient as C7
        c7 = C7()
        chunks7 = list(c7.chat.completions.create(model="gemini-3.8-flash-high",
                                                  messages=[{"role": "user", "content": "hi"}], stream=True))
        fin7 = [c.choices[0].finish_reason for c in chunks7
                if getattr(c, "choices", None) and c.choices[0].finish_reason]
        check("empty SUCCESS yields finish_reason=length (not stop)", fin7 == ["length"], str(fin7))
        comp7 = c7.chat.completions.create(model="gemini-3.8-flash-high",
                                           messages=[{"role": "user", "content": "hi"}], stream=False)
        check("empty SUCCESS non-stream also length",
              comp7.choices[0].finish_reason == "length")
        check("empty SUCCESS content is None", comp7.choices[0].message.content is None)

        # ── 10. deliverable ONLY in result.response -> emitted as content ──
        fake_ro = make_fake(td, "fake-result-only", FAKE_AGY_RESULT_ONLY)
        os.environ["HERMES_AGY_COMMAND"] = fake_ro
        from agent.agy_process_client import AgyProcessClient as C8
        c8 = C8()
        comp8 = c8.chat.completions.create(model="gemini-3.8-flash-high",
                                           messages=[{"role": "user", "content": "hi"}], stream=False)
        check("result.response-only text becomes content",
              comp8.choices[0].message.content == "The answer is 42, delivered via result.response only.",
              repr(comp8.choices[0].message.content))
        check("result.response-only finish is stop",
              comp8.choices[0].finish_reason == "stop")

        # ── 11. malformed fence -> loud raise, never a hollow completion ──
        fake_bf = make_fake(td, "fake-bad-fence", FAKE_AGY_BAD_FENCE)
        os.environ["HERMES_AGY_COMMAND"] = fake_bf
        from agent.agy_process_client import AgyProcessClient as C9
        c9 = C9()
        try:
            list(c9.chat.completions.create(model="gemini-3.8-flash-high",
                                            messages=[{"role": "user", "content": "hi"}], stream=True))
            check("unparseable fence raises", False, "no exception")
        except RuntimeError as e:
            check("unparseable fence raises",
                  "unparseable <tool_call> fence" in str(e) and "/etc/hosts" in str(e),
                  str(e)[:100])

        # ── 12. repairable fence (trailing comma) -> repaired, tool call works ──
        fake_ff = make_fake(td, "fake-fixable-fence", FAKE_AGY_FIXABLE_FENCE)
        os.environ["HERMES_AGY_COMMAND"] = fake_ff
        from agent.agy_process_client import AgyProcessClient as C10
        c10 = C10()
        comp10 = c10.chat.completions.create(model="gemini-3.8-flash-high",
                                             messages=[{"role": "user", "content": "hi"}], stream=False)
        tcs = comp10.choices[0].message.tool_calls
        check("repairable fence -> tool call recovered",
              tcs is not None and tcs[0].function.name == "write_file"
              and json.loads(tcs[0].function.arguments) == {"path": "/tmp/x", "content": "hi"},
              repr(tcs[0].function.arguments) if tcs else "no tool calls")
        check("repairable fence -> finish_reason=tool_calls",
              comp10.choices[0].finish_reason == "tool_calls")

    print()
    if failures:
        print(f"{len(failures)} FAILURE(S): {failures}")
        sys.exit(1)
    print("ALL OFFLINE TESTS PASSED")


if __name__ == "__main__":
    main()
