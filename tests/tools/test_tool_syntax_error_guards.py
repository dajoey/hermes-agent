"""Tests for mechanical guards preventing Hermes tool syntax errors.

Covers:
1. wiki_grep parameter coercion and schema validation (aliasing 'limit' to 'max_results', stripping unexpected 'page').
2. terminal argument validation and alias coercion in _handle_terminal (rejecting empty/missing command with tool_error, aliasing 'cmd' to 'command').
3. tool_call envelope tolerant JSON parsing with strict=False (handling raw unescaped newlines in JSON string payloads).
4. tool_call bridge schema description clarity (not claiming local tools can be batched together).
"""

import json
from unittest.mock import patch
import pytest

from tools.arg_coercion import coerce_tool_args
from tools.terminal_tool import _handle_terminal
from tools.tool_search import bridge_tool_schemas
from tools.tool_search_validation import normalize_tool_call_entries, validate_deferred_call_args


SPARK_WIKI_GREP_SCHEMA = {
    "name": "mcp__spark__wiki_grep",
    "parameters": {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "pattern": {"type": "string"},
            "folder": {"type": "string", "default": ""},
            "max_results": {"type": "integer", "default": 50},
            "case_sensitive": {"type": "boolean", "default": False},
        },
        "required": ["pattern"],
    },
}


def test_wiki_grep_limit_coerced_to_max_results():
    args = {"pattern": "^## 2026-10-02", "limit": 10}
    coerced = coerce_tool_args("mcp__spark__wiki_grep", args)
    assert "limit" not in coerced
    assert coerced["max_results"] == 10

    with patch("tools.registry.registry.get_schema", return_value=SPARK_WIKI_GREP_SCHEMA):
        err = validate_deferred_call_args("mcp__spark__wiki_grep", coerced)
        assert err is None


def test_wiki_grep_page_stripped_for_validation():
    args = {"pattern": "^## 2026-10-02", "page": "Ops Log"}
    coerced = coerce_tool_args("mcp__spark__wiki_grep", args)
    assert "page" not in coerced

    with patch("tools.registry.registry.get_schema", return_value=SPARK_WIKI_GREP_SCHEMA):
        err = validate_deferred_call_args("mcp__spark__wiki_grep", coerced)
        assert err is None


def test_terminal_handle_empty_command_returns_tool_error():
    result = json.loads(_handle_terminal({}))
    assert "error" in result
    assert "command" in result["error"].lower()
    # Must NOT return exit_code -1 / status: "error" which counts as an agent execution failure
    assert "exit_code" not in result or result.get("exit_code") != -1


def test_terminal_handle_cmd_alias_coerced():
    result = json.loads(_handle_terminal({"cmd": "echo test_cmd_alias_ok"}))
    assert result.get("exit_code") == 0
    assert "test_cmd_alias_ok" in result.get("output", "")


def test_normalize_tool_call_tolerant_control_chars():
    raw_str = '{"calls": [{"name": "test", "arguments": {"text": "line1\nline2"}}]}'
    entries, err = normalize_tool_call_entries({"calls": raw_str})
    assert err is None
    assert len(entries) == 1
    assert entries[0]["name"] == "test"
    assert entries[0]["arguments"]["text"] == "line1\nline2"


def test_tool_call_schema_does_not_claim_local_batching():
    schemas = bridge_tool_schemas(1)
    tool_call_def = next(s["function"] for s in schemas if s["function"]["name"] == "tool_call")
    desc = tool_call_def["description"]
    assert "Independent calls may be batched together" not in desc
    assert "one" in desc.lower() or "single" in desc.lower()


def test_tool_call_calls_json_trailing_comma_repaired():
    # cron_1c9fac404210 (2026-10-08) died on "Expecting property name enclosed
    # in double quotes" — the trailing-comma family. Auto-validate: repair and
    # dispatch instead of bouncing the payload back for an identical retry.
    raw = '[{"name": "terminal", "arguments": {"command": "echo hi"}},]'
    entries, err = normalize_tool_call_entries({"calls": raw})
    assert err is None
    assert entries == [{"name": "terminal", "arguments": {"command": "echo hi"}}]


def test_tool_call_arguments_json_trailing_comma_repaired():
    raw = [{"name": "terminal", "arguments": '{"command": "echo hi",}'}]
    entries, err = normalize_tool_call_entries({"calls": raw})
    assert err is None
    assert entries[0]["arguments"] == {"command": "echo hi"}


def test_tool_call_calls_json_error_shows_the_spot():
    # The cited failure gave only "line 1 column 925 (char 924)" of a long
    # payload; the model resent the identical string twice. The error must
    # quote the offending bytes and forbid an unchanged resend.
    raw = '[{"name": "terminal" "arguments": {}}]'
    entries, err = normalize_tool_call_entries({"calls": raw})
    assert entries == []
    assert "'calls' is not valid JSON" in err
    assert "near:" in err
    assert '"arguments"' in err  # the offending bytes are quoted
    assert "resend the payload unchanged" in err


def test_tool_call_arguments_json_error_shows_the_spot():
    raw = [{"name": "terminal", "arguments": "{'command': 'echo hi'}"}]
    entries, err = normalize_tool_call_entries({"calls": raw})
    assert entries == []
    assert "arguments is not valid JSON" in err
    assert "near:" in err
    assert "resend the payload unchanged" in err


# --- execute_code pre-flight syntax check -----------------------------------
# default:cron_1c9fac404210_20261008_093019 (2026-10-08): a shell heredoc nested
# in a double-quoted Python string collapsed its quoting; the SyntaxError only
# surfaced as an opaque hermes_kernel_runner traceback and cost a round trip.

CITED_HEREDOC_CELL = (
    "from hermes_tools import terminal\n"
    "r = terminal(\"python3 - <<'EOF'\n"
    "import json, os, urllib.request\n"
    "print('hi')\n"
    "EOF\")\n"
    "print(r)\n"
)


def test_preflight_syntax_error_flags_cited_heredoc_quote_collapse():
    from tools.code_execution_tool import _preflight_syntax_error
    err = _preflight_syntax_error(CITED_HEREDOC_CELL)
    assert err is not None
    assert "SyntaxError" in err
    assert "line 2" in err
    assert "was NOT run" in err
    # the offending source line is quoted so the model can fix the exact spot
    assert "terminal(" in err
    # the fix hint names the actual pattern, not a bare decode message
    assert "heredoc" in err.lower()
    assert "never resend the code unchanged" in err.lower()


def test_preflight_syntax_error_clear_for_valid_code():
    from tools.code_execution_tool import _preflight_syntax_error
    assert _preflight_syntax_error("from hermes_tools import terminal\nprint('ok')\n") is None
    assert _preflight_syntax_error("import json\nr = terminal(\"echo <<'EOF' is fine in a string\")\n") is None


def test_execute_code_rejects_uncompilable_code_without_spawning_kernel():
    from tools.code_execution_tool import execute_code
    with patch("tools.code_kernel.execute_in_session_kernel",
               side_effect=AssertionError("kernel must not spawn for uncompilable code")):
        result = json.loads(execute_code(code=CITED_HEREDOC_CELL))
    assert "error" in result
    assert "SyntaxError" in result["error"]
    assert "was NOT run" in result["error"]


def test_execute_code_still_runs_valid_code():
    from tools.code_execution_tool import execute_code
    result = json.loads(execute_code(code="print('preflight_ok')"))
    assert "preflight_ok" in json.dumps(result)
