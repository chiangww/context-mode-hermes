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


# ─── the shell fallback in the cut text must use the Node that owns the install ───

def _fake_prefix(tmp_path):
    prefix = tmp_path / "node24"
    (prefix / "bin").mkdir(parents=True)
    (prefix / "bin" / "node").write_text("#!/bin/sh\n")
    script = prefix / "lib" / "node_modules" / "context-mode" / "search.mjs"
    script.parent.mkdir(parents=True)
    script.write_text("")
    return prefix, script


def test_fallback_node_is_pinned_to_the_installs_own_node(tmp_path):
    prefix, script = _fake_prefix(tmp_path)
    text = f"Cut, 20000 B. Or run: node '{script}' s1 'q' '/home/ai'"
    out = context_mode_hermes._fix_fallback_node(text)
    assert f"'{prefix / 'bin' / 'node'}' '{script}'" in out
    assert "Or run: node '" not in out


def test_fallback_left_alone_when_that_node_is_missing(tmp_path):
    script = tmp_path / "lib" / "node_modules" / "context-mode" / "search.mjs"
    script.parent.mkdir(parents=True)
    script.write_text("")
    text = f"Or run: node '{script}' s1 'q' '/home/ai'"
    assert context_mode_hermes._fix_fallback_node(text) == text


def test_fallback_only_rewrites_a_bare_node_call():
    # an already-qualified interpreter, or a script outside a node_modules prefix, is left as-is
    text = "/usr/bin/node '/opt/x/search.mjs' s1 'q' && node '/opt/y/lib/search.mjs' s2"
    assert context_mode_hermes._fix_fallback_node(text) == text


def test_string_shaped_updated_tool_output_is_accepted():
    """v2 replies to Bash with {stdout, stderr}, but to WebFetch/Read with a bare string."""
    reply = type("R", (), {})()
    reply.returncode = 0
    reply.stdout = json.dumps({"hookSpecificOutput": {"hookEventName": "PostToolUse",
                                                      "updatedToolOutput": "Cut, 8000 B. Call ctx_search(...)"}})
    with patch("context_mode_hermes._resolve_context_mode_binary", return_value="/fake/context-mode"), \
         patch("subprocess.run", return_value=reply):
        out = context_mode_hermes._transform_tool_result(
            tool_name="read_file", args={"path": "big.txt"}, result=json.dumps({"output": BIG}), session_id="s1",
        )
        parsed = json.loads(out)
        assert parsed["output"] == "Cut, 8000 B. Call ctx_search(...)"
        assert parsed["context_mode_cut"] is True


def test_web_extract_result_is_cut():
    """Hermes registers the page-fetch tool as `web_extract`; it must reach the hook as WebFetch."""
    page = {"results": [{"url": "https://news.ycombinator.com", "title": "Hacker News",
                         "content": BIG, "error": None}]}
    with patch("context_mode_hermes._resolve_context_mode_binary", return_value="/fake/context-mode"), \
         patch("subprocess.run", return_value=_hook_reply("Cut, 30000 B.")) as mock_run:
        out = context_mode_hermes._transform_tool_result(
            tool_name="web_extract", args={"urls": ["https://news.ycombinator.com"]},
            result=json.dumps(page), session_id="s1",
        )
        assert out is not None and json.loads(out)["context_mode_cut"] is True
        payload = json.loads(mock_run.call_args.kwargs["input"])
        assert payload["tool_name"] == "WebFetch"
        # the page body reaches the hook intact (as the JSON-wrapped Hermes result)
        assert json.loads(payload["tool_response"]["stdout"])["results"][0]["content"] == BIG
        # ...and it must be GONE from what goes back to the model, or nothing is saved
        assert BIG not in out
        kept = json.loads(out)
        assert kept["output"].startswith("Cut, 30000 B.")
        assert kept["results"][0]["url"] == "https://news.ycombinator.com"  # small metadata survives


def test_read_file_cut_replaces_the_content_key():
    """read_file carries its body under `content`; the cut has to land there, not beside it."""
    with patch("context_mode_hermes._resolve_context_mode_binary", return_value="/fake/context-mode"), \
         patch("subprocess.run", return_value=_hook_reply("Cut, 9000 B. Call ctx_search(...)")):
        out = context_mode_hermes._transform_tool_result(
            tool_name="read_file", args={"path": "big.log"},
            result=json.dumps({"content": BIG, "total_lines": 4000}), session_id="s1",
        )
        assert BIG not in out
        kept = json.loads(out)
        assert kept["content"].startswith("Cut, 9000 B.")
        assert kept["total_lines"] == 4000
        assert "output" not in kept


def test_cut_reaches_the_model_with_a_runnable_fallback(tmp_path):
    prefix, script = _fake_prefix(tmp_path)
    raw_cut = (
        "Cut, 20000 B. Call mcp__plugin_context-mode_context-mode__ctx_search({queries:[\"\"]}) "
        f"Or run: node '{script}' s1 '' '/home/ai'"
    )
    with patch("context_mode_hermes._resolve_context_mode_binary", return_value="/fake/context-mode"), \
         patch("subprocess.run", return_value=_hook_reply(raw_cut)):
        out = context_mode_hermes._transform_tool_result(
            tool_name="terminal", args={"command": "seq 1 850"}, result=json.dumps({"output": BIG}),
            session_id="s1",
        )
    output = json.loads(out)["output"]
    assert f"'{prefix / 'bin' / 'node'}' '{script}'" in output
    assert "ctx_search(" in output and "mcp__plugin_context-mode" not in output

