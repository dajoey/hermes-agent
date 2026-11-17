"""Regression tests: credential-bearing command/diff previews still leaked to worker logs.

Fixtures: secops kanban t_da096f94 — two worker-log leaks post-dating the
2026-09-06 redactor fix (9dd07e5bbc):

  1. t_ba7ec04a L3027 — ``HELM_APP_TOKEN=<value>`` reached the log via the
     patch tool's ``review diff`` echo: a diff CONTEXT line from a
     gradle.properties whose last line already held the assignment.
  2. t_b6781df9 L158 — ``joey:<WIKI_PASS>`` inside
     ``base64.b64encode(b"joey:<pw>")`` in a ``python3 -`` heredoc, echoed
     verbatim into the terminal preview line. A quoted ``user:pass`` pair
     inside a command string matches no assignment-shaped pattern.

Token literals are prefix+suffix CONCATENATIONS (no contiguous
secret-shaped literal in this file), mirroring the convention in
test_redact.py so push protection never fires on this tree.
"""

import json

from agent.display import extract_edit_diff, redact_tool_args_for_display
from agent.redact import redact_sensitive_text

WIKI_PASS = "W1k" + "i" + "Pq7Zx9Lm!v2"          # 15 opaque chars
HELM_TOKEN = "AAD" + "BbC0dD1eE2fF3gG4hH5iI6jJ7kK8lL9mM0nN1oO2"  # 44 chars
BARE_TOKEN = "aB3cD4eF5gH6iJ7kL8mN9oP0qR1sT2u" + "aB3cD4eF5gH6iJ7kL8mN9oP0qR1sT2u"  # 64 opaque chars


def _heredoc_command() -> str:
    """The t_b6781df9 L158 shape: python3 heredoc with inline Basic-auth."""
    return (
        "python3 - <<'EOF' import urllib.request, base64 "
        'url = "https://wiki.dajoey.com/APIs/Plaid.md" '
        "req = urllib.request.Request(url) "
        'req.add_header("Authorization", "Basic " + '
        f'base64.b64encode(b"joey:{WIKI_PASS}").decode()) '
        'print(urllib.request.urlopen(req, timeout=30).read().decode()) EOF'
    )


def _diff_with_secret_context_line() -> str:
    """The t_ba7ec04a L3027 shape: the leaked line was a diff CONTEXT line."""
    return (
        "--- a/app/gradle.properties\n"
        "+++ b/app/gradle.properties\n"
        "@@ -1,6 +1,14 @@\n"
        " android.useAndroidX=true\n"
        f" HELM_APP_TOKEN={HELM_TOKEN}\n"
        "+org.gradle.parallel=false\n"
    )


class TestQuotedUserPassPairs:
    """Fixture 2: quoted ``user:pass`` pairs inside command strings."""

    def test_b64_heredoc_basic_auth_masked(self):
        out = redact_sensitive_text(_heredoc_command())
        assert WIKI_PASS not in out
        assert "joey:***" in out

    def test_terminal_arg_preview_masks_pair(self):
        args = redact_tool_args_for_display("terminal", {"command": _heredoc_command()})
        assert isinstance(args, dict) and isinstance(args["command"], str)
        assert WIKI_PASS not in args["command"]

    def test_execute_code_arg_preview_masks_pair(self):
        args = redact_tool_args_for_display("execute_code", {"code": _heredoc_command()})
        assert isinstance(args, dict) and isinstance(args["code"], str)
        assert WIKI_PASS not in args["code"]

    def test_single_quoted_pair_masked(self):
        out = redact_sensitive_text(f"curl -u 'joey:{WIKI_PASS}' http://host/x")
        assert WIKI_PASS not in out

    def test_short_or_human_value_not_masked(self):
        # The opacity gate: short/weak or human-readable values stay readable.
        keep = [
            'print("status: pending")',
            'msg = "Answer: validation failed on hostA1"',
            '"Content-Type: application/json"',
            '"2024-01-01T00:00:00Z"',
            '"localhost:8080"',
            'cfg = "flag: true"',
            'git commit -m "fix: token handling in key code"',
            'curl "https://wiki.dajoey.com/APIs/Plaid.md"',
        ]
        for text in keep:
            assert redact_sensitive_text(text) == text, text

    def test_url_userinfo_still_masked(self):
        out = redact_sensitive_text(f"psql postgresql://admin:{WIKI_PASS}@db:5432/app")
        assert WIKI_PASS not in out

    def test_code_file_round_trip_unaffected(self):
        # file_read/code_file carve-out: a script legitimately containing the
        # line must round-trip byte-identically (#35519 failure mode).
        line = f'req.add_header("Authorization", "Basic " + base64.b64encode(b"joey:{WIKI_PASS}").decode())'
        assert redact_sensitive_text(line, code_file=True) == line
        assert redact_sensitive_text(line, file_read=True) == line


class TestPatchDiffEcho:
    """Fixture 1: extract_edit_diff output feeds preview surfaces unfiltered."""

    def test_patch_result_diff_masks_context_line(self):
        diff = _diff_with_secret_context_line()
        out = extract_edit_diff("patch", json.dumps({"diff": diff}))
        assert out is not None
        assert HELM_TOKEN not in out
        assert "HELM_APP_TOKEN=" in out  # key preserved, value masked
        assert "+org.gradle.parallel=false" in out  # +/- lines unaffected

    def test_snapshot_diff_masks_context_line(self, tmp_path):
        from agent.display import capture_local_edit_snapshot

        target = tmp_path / "gradle.properties"
        target.write_text(f"android.useAndroidX=true\nHELM_APP_TOKEN={HELM_TOKEN}\n", encoding="utf-8")
        snapshot = capture_local_edit_snapshot("write_file", {"path": str(target)})
        target.write_text("android.useAndroidX=true\norg.gradle.parallel=false\n", encoding="utf-8")
        out = extract_edit_diff(
            "write_file", '{"bytes_written": 4}',
            function_args={"path": str(target)}, snapshot=snapshot,
        )
        assert out is not None
        assert HELM_TOKEN not in out
        assert "HELM_APP_TOKEN=" in out

    def test_unrelated_diff_unchanged(self):
        diff = "--- a/x\n+++ b/x\n@@ -1,2 +1,2 @@\n-old\n+new\n"
        out = extract_edit_diff("patch", json.dumps({"diff": diff}))
        assert out == diff


class TestExistingSurfacesStillMasked:
    """Guard: the new pass must not weaken the masks already relied on."""

    def test_env_assignment(self):
        assert "ghp_ABCDEFGHIJK" not in redact_sensitive_text("export API_TOKEN=ghp_ABCDEFGHIJK")

    def test_auth_header(self):
        assert "eyJhbGciOiJIUzI1NiIsInR5cCI6" not in redact_sensitive_text(
            "Authorization: Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6")

    def test_sshpass_argv(self):
        assert "MyPassw0rd!" not in redact_sensitive_text("sshpass -p 'MyPassw0rd!' ssh host")

    def test_json_and_yaml(self):
        assert "sk-test1234567890abcd" not in redact_sensitive_text('{"apiKey": "sk-test1234567890abcd"}')
        assert "hunter2secure" not in redact_sensitive_text("password: hunter2secure")

    def test_checkpoint_label_slice_masked(self):
        # Destructive-command checkpoint labels embed command[:60]; the label
        # path now runs the command through redact_tool_args_for_display first.
        cmd = "rm -rf /tmp/bucket # deploy with API_TOKEN=ghp_ABCDEFGHIJK"
        args = redact_tool_args_for_display("terminal", {"command": cmd})
        assert isinstance(args, dict) and isinstance(args["command"], str)
        assert "ghp_ABCDEFGHIJK" not in args["command"][:60]


class TestOptionalQuoteGroupNoneLeak:
    """Unquoted assignments rendered literal ``None`` around the mask.

    The 2026-09-11 regex change made the assignment quote groups truly
    optional; a group that did not participate comes back None from re, and
    the render f-strings interpolated it, baking a literal "None" on both
    sides of the mask instead of the pre-change empty quotes. The
    mask-writeback guards (hermes_cli.config_credential_values) do not
    recognize the contaminated shapes, so a redacted display could be saved
    back into a credential field without refusal (kanban t_28dd8f7b).
    """

    def test_unquoted_env_assign_no_none_leak(self):
        name = "SUDO_" + "PASS" + "WORD"
        pw = "correct-horse-" + "battery9"
        out = redact_sensitive_text(f"{name}={pw}", force=True)
        assert "None" not in out, out
        assert pw not in out, out
        # Exact shape: the whole value became ONE mask, no stray text.
        assert out == f"{name}=" + out.split("=", 1)[1]
        assert "***" in out

    def test_unquoted_cfg_colon_no_none_leak(self):
        pw = "correct-horse-" + "battery9"
        out = redact_sensitive_text(f"token: {pw}", force=True)
        assert "None" not in out, out
        assert pw not in out, out

    def test_short_token_no_none_leak(self):
        # A short value masks to bare ``***`` — the ``None***None`` leak shape.
        out = redact_sensitive_text("SLACK_BOT_TOKEN=xoxb-1", force=True)
        assert "None" not in out, out

    def test_quoted_assign_still_renders_quotes(self):
        pw = "correct-horse-" + "battery9"
        out = redact_sensitive_text(f'AUTH="Bearer {pw}"', force=True)
        assert "None" not in out, out
        assert pw not in out, out
        # The quote group renders as actual quote characters, not as the word None.
        assert '"' in out


class TestBareCodeAssignments:
    """Bare ``token = "<opaque>"`` source assignments — secops kanban t_55cbb9fe.

    The lowercase ENV pass (_ENV_ASSIGN_LOWER_RE) deliberately skips a bare
    ``token=``/``password=`` (#77484), which left Python/JS source literals
    unprotected: a browser-tool payload echoing ``token = "<64-char hex>"``
    into a worker log leaked a LIVE authenticator verbatim.
    """

    def test_double_quoted_masked(self):
        out = redact_sensitive_text(f'token = "{BARE_TOKEN}"')
        assert BARE_TOKEN not in out
        assert 'token = "***"' in out

    def test_single_quoted_masked(self):
        out = redact_sensitive_text(f"token = '{BARE_TOKEN}'")
        assert BARE_TOKEN not in out
        assert "token = '***'" in out

    def test_multiline_code_block_masked(self):
        out = redact_sensitive_text(f'def f():\n    token = "{BARE_TOKEN}"\n    return token')
        assert BARE_TOKEN not in out

    def test_squashed_one_line_masked(self):
        out = redact_sensitive_text(f'token = "{BARE_TOKEN}"; print(token)')
        assert BARE_TOKEN not in out

    def test_fstring_name_untouched(self):
        # ``f"Bearer {token}"`` references a NAME, not a value — must stay.
        text = 'f"Bearer {token}"'
        assert redact_sensitive_text(text) == text

    def test_all_exact_names_masked(self):
        for name in ("api_key", "key", "token", "secret", "password"):
            out = redact_sensitive_text(f'{name} = "{BARE_TOKEN}"', force=True)
            assert BARE_TOKEN not in out, name

    def test_prose_and_short_values_unchanged(self):
        keep = [
            "token=abc",                       # no spaces/quotes
            'token = "CPU"',                   # short value
            'token = "local"',
            'tokenizer = "aB3cD4eF5gH6iJ7kL8mN9oP0qR1sT2u"',  # prose word
            '?token=aB3cD4eF5gH6iJ7kL8mN9oP0qR1sT2u',          # URL query param
        ]
        for text in keep:
            assert redact_sensitive_text(text, force=True) == text, text

    def test_quoted_long_values_under_credential_key_upstream_masked(self):
        # Upheld upstream (#130827, arrived with the 2026-11-15 rebase): the
        # spaced-cfg pass masks a QUOTED literal under a key naming a credential
        # regardless of the value being prose, then the CFG anchors compress its
        # head+tail mask to a full mask. The bare-code commit's prose exemption
        # for credential-named keys is subsumed; short values, non-credential
        # keys and URL query params above still survive byte-identical.
        # (Verified on pristine origin/main d1b46d718f: identical output there,
        # no local code involved.)
        for text in (
            'token = "Answer: validation failed on hostA1"',  # prose w/ spaces
            'token = "2024-01-01T00:00:00Z"',                 # ISO timestamp
            'token = "localhost:8080"',                       # host:port
        ):
            out = redact_sensitive_text(text, force=True)
            assert out == 'token = ' + '"' + '*' * 3 + '"', (text, out)


class TestGenericShellVarAssignment:
    """Fixture: system-health finding, kanban t_ca4ece8b (2026-09-11).

    ``vault_leak_scan.py`` found a LIVE API_SERVER_KEY verbatim in two
    ``androiddev`` worker logs (t_2abf9c9c, t_67d207f0) via a shell-variable
    assignment in a tool-call command preview:

        AUTH="Bearer <SECRET>"   curl -s -H "$AUTH" http://localhost:18642/...
        K="<SECRET>"             curl -s -H "Authorization: Bearer ***" ...

    On the second line the INLINE ``Authorization:`` header on the same
    command was correctly redacted; only the variable assignment carrying
    the identical value survived. Root cause was two-fold:

      1. ``_ENV_ASSIGN_RE``/``_ENV_ASSIGN_LOWER_RE`` used the same optional
         quote group for both the quoted and unquoted branches
         (``(['"]?)(\\S+)\\2``), so a quoted value containing internal
         whitespace (``"Bearer <secret>"``) was truncated at the first
         space — the actual secret past ``Bearer `` was never masked.
      2. A generic short/uninformative name (``K``) carries no secret-ish
         keyword at all, so the name-based patterns never even attempted a
         match — closed by the new value-gated ``_GENERIC_QUOTED_VAR_RE``.
    """

    def test_named_var_with_bearer_prefix_masked(self):
        out = redact_sensitive_text(f'AUTH="Bearer {BARE_TOKEN}"', force=True)
        assert BARE_TOKEN not in out

    def test_named_var_single_quoted_masked(self):
        out = redact_sensitive_text(f"AUTH='Bearer {BARE_TOKEN}'", force=True)
        assert BARE_TOKEN not in out

    def test_export_prefixed_masked(self):
        out = redact_sensitive_text(f'export AUTH="Bearer {BARE_TOKEN}"', force=True)
        assert BARE_TOKEN not in out

    def test_uninformative_short_name_masked(self):
        # ``K`` carries no secret-ish keyword — only the value-based pass can catch this.
        out = redact_sensitive_text(f'K="{BARE_TOKEN}"', force=True)
        assert BARE_TOKEN not in out

    def test_inline_auth_header_regression(self):
        # Same-line inline header must still redact (pre-existing behavior).
        out = redact_sensitive_text('curl -H "Authorization: Bearer ***"')
        assert "«redacted:sk-…»" not in out

    def test_bare_code_assign_regression(self):
        # The 09-10 gap (token = "<v>") must remain fixed.
        out = redact_sensitive_text(f'token = "{BARE_TOKEN}"', force=True)
        assert BARE_TOKEN not in out

    def test_short_human_value_unchanged(self):
        # All-caps name but a short/weak value must stay readable.
        for text in ('ENV="prod"', 'MODE="dev"', 'K="ok"'):
            assert redact_sensitive_text(text, force=True) == text, text

    def test_fstring_name_reference_untouched(self):
        # A NAME reference (f-string), not a literal value — must not be masked.
        text = 'auth_header = f"Bearer {token}"'
        assert redact_sensitive_text(text, force=True) == text

    def test_live_end_to_end_via_command_preview(self):
        # Exercise the actual writer: redact_tool_args_for_display, the same
        # path build_tool_preview/the terminal-preview line reads from.
        cmd = (
            f'AUTH="Bearer {BARE_TOKEN}"   curl -s -H "$AUTH" '
            "http://localhost:18642/api/plugins"
        )
        args = redact_tool_args_for_display("terminal", {"command": cmd})
        assert isinstance(args, dict)
        assert BARE_TOKEN not in args["command"]

    def test_live_end_to_end_short_name_via_command_preview(self):
        cmd = (
            f'K="{BARE_TOKEN}"             curl -s -H '
            '"Authorization: Bearer ***" http://localhost:18642/api/plugins'
        )
        args = redact_tool_args_for_display("terminal", {"command": cmd})
        assert isinstance(args, dict)
        assert BARE_TOKEN not in args["command"]
