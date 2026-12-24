"""transform_tool_result — the context-mode v2 byte-saving path.

v2 does not deny high-output calls up front (that was v1's PreToolUse behaviour);
it replaces the finished tool output with a cut version plus a ctx_search pointer.
Hermes exposes that channel as the transform_tool_result hook.
"""
import json
from unittest.mock import patch

import context_mode_hermes


def _hook_reply(cut_stdout):
    reply = {
        "hookSpecificOutput": {
            "hookEventName": "PostToolUse",
            "updatedToolOutput": {"stdout": cut_stdout, "stderr": "", "interrupted": False},
        }
    }
    mock = type("R", (), {})()
    mock.returncode = 0
    mock.stdout = json.dumps(reply)
    return mock


BIG = "line\n" * 4000  # comfortably over _TRANSFORM_MIN_BYTES


def test_small_result_is_left_alone():
    with patch("subprocess.run") as mock_run:
        out = context_mode_hermes._transform_tool_result(
            tool_name="terminal", args={"command": "pwd"}, result='{"output": "short"}',
            session_id="s1",
        )
        assert out is None
        assert not mock_run.called  # no subprocess for a result too small to be worth cutting


def test_unmapped_tool_is_left_alone():
    with patch("subprocess.run") as mock_run:
        out = context_mode_hermes._transform_tool_result(
            tool_name="memory", args={}, result=json.dumps({"output": BIG}), session_id="s1",
        )
        assert out is None
        assert not mock_run.called


def test_large_result_is_replaced_and_names_remapped():
    raw_cut = '3 lines\nCut, 20000 B. Call mcp__plugin_context-mode_context-mode__ctx_search({queries:["x"]})'
    expected_cut = '3 lines\nCut, 20000 B. Call ctx_search({queries:["x"]})'
    with patch("context_mode_hermes._resolve_context_mode_binary", return_value="/fake/context-mode"), \
         patch("subprocess.run", return_value=_hook_reply(raw_cut)) as mock_run:
        out = context_mode_hermes._transform_tool_result(
            tool_name="terminal", args={"command": "cat big"}, result=json.dumps({"output": BIG}),
            session_id="s1",
        )
        assert out is not None
        parsed = json.loads(out)
        assert parsed["output"] == expected_cut
        assert parsed["context_mode_cut"] is True
        # The pointer must speak Hermes tool names, not Claude Code's mcp__ prefix.
        assert "mcp__plugin_context-mode" not in parsed["output"]
        assert "ctx_search(" in parsed["output"]
        # v2 hook contract: `hook --agent <id>` + hook_event_name in the payload.
        assert "hook --agent claude-code" in " ".join(mock_run.call_args.args[0])
        payload = json.loads(mock_run.call_args.kwargs["input"])
        assert payload["hook_event_name"] == "PostToolUse"
        assert payload["tool_name"] == "Bash"
        assert payload["tool_response"]["stdout"] == BIG


def test_no_decision_leaves_result_untouched():
    empty = type("R", (), {})()
    empty.returncode = 0
    empty.stdout = ""
    with patch("context_mode_hermes._resolve_context_mode_binary", return_value="/fake/context-mode"), \
         patch("subprocess.run", return_value=empty):
        assert context_mode_hermes._transform_tool_result(
            tool_name="terminal", args={}, result=json.dumps({"output": BIG}), session_id="s1",
        ) is None


def test_binary_failure_fails_open():
    with patch("context_mode_hermes._resolve_context_mode_binary", return_value="/fake/context-mode"), \
         patch("subprocess.run", side_effect=Exception("node missing")):
        # _hook_safe swallows: the tool result must survive untouched.
        assert context_mode_hermes._transform_tool_result(
            tool_name="terminal", args={}, result=json.dumps({"output": BIG}), session_id="s1",
        ) is None


def test_plain_string_result_returns_plain_string():
    cut = "cut output"
    with patch("context_mode_hermes._resolve_context_mode_binary", return_value="/fake/context-mode"), \
         patch("subprocess.run", return_value=_hook_reply(cut)):
        out = context_mode_hermes._transform_tool_result(
            tool_name="terminal", args={}, result=BIG, session_id="s1",
        )
        assert out == cut
