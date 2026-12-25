import pytest
from unittest.mock import patch, MagicMock
import context_mode_hermes

def test_no_session_id_returns_early():
    with patch("context_mode_hermes._read_and_unlink_marker") as mock_read:
        context_mode_hermes._post_tool_call(
            tool_name="terminal", args={}, result="output",
            task_id="t1", session_id="", duration_ms=100
        )
        mock_read.assert_not_called()

def test_reads_and_consumes_rejected_marker(mock_binary_available):
    with patch("context_mode_hermes._check_context_mode", return_value=True), \
         patch("context_mode_hermes._read_and_unlink_marker", side_effect=["webfetch:blocked", None]) as mock_read, \
         patch("context_mode_hermes._resolve_context_mode_binary", return_value="/fake/cm"), \
         patch("subprocess.run"):
        context_mode_hermes._post_tool_call(
            tool_name="terminal", args={"command": "ls"}, result="file1\nfile2",
            task_id="t1", session_id="test-sess", duration_ms=50
        )
        # First call reads the rejected marker (second is latency)
        first_call_args = mock_read.call_args_list[0]
        assert "rejected" in first_call_args.args[0]

def test_forwards_large_result_of_an_unmapped_tool(mock_binary_available):
    """Only tools transform_tool_result will not touch get forwarded here: v2 indexes every
    hook event without dedup, so a mapped tool would be indexed twice."""
    mock_result = MagicMock()
    body = "搜索結果行\n" * 900  # over the 4,096-char trigger
    with patch("context_mode_hermes._check_context_mode", return_value=True), \
         patch("context_mode_hermes._read_and_unlink_marker", return_value=None), \
         patch("context_mode_hermes._resolve_context_mode_binary", return_value="/fake/context-mode"), \
         patch("subprocess.run", return_value=mock_result) as mock_run:
        context_mode_hermes._post_tool_call(
            tool_name="web_search", args={"query": "x"}, result=body,
            task_id="t1", session_id="test-sess", tool_call_id="call-77", duration_ms=50
        )
        cmd = mock_run.call_args.args[0]
        assert "hook --agent claude-code" in " ".join(cmd)
        import json
        payload = json.loads(mock_run.call_args.kwargs["input"])
        assert payload["hook_event_name"] == "PostToolUse"
        assert payload["tool_name"] == "web_search"  # unmapped: passed through verbatim
        assert payload["tool_use_id"] == "call-77"
        assert payload["tool_response"]["stdout"] == body


def test_small_result_costs_no_node_spawn(mock_binary_available):
    """v2 ignores bodies at/below its trigger — don't pay ~70 ms for them."""
    with patch("context_mode_hermes._check_context_mode", return_value=True), \
         patch("context_mode_hermes._read_and_unlink_marker", return_value=None), \
         patch("subprocess.run") as mock_run:
        context_mode_hermes._post_tool_call(
            tool_name="web_search", args={"query": "x"}, result="一小段結果",
            task_id="t1", session_id="test-sess", duration_ms=50
        )
        assert not mock_run.called


def test_mapped_large_result_is_not_forwarded_twice(mock_binary_available):
    """terminal/read_file/... large results are sent by transform_tool_result; forwarding here
    too would store the same body as two sources."""
    body = "行\n" * 4000
    with patch("context_mode_hermes._check_context_mode", return_value=True), \
         patch("context_mode_hermes._read_and_unlink_marker", return_value=None), \
         patch("subprocess.run") as mock_run:
        context_mode_hermes._post_tool_call(
            tool_name="terminal", args={"command": "ls"}, result=body,
            task_id="t1", session_id="test-sess", duration_ms=50
        )
        assert not mock_run.called


def test_markers_are_consumed_even_when_the_forward_is_skipped(mock_binary_available):
    """The gate must not strand latency/rejected markers in the scratch dir."""
    with patch("context_mode_hermes._check_context_mode", return_value=True), \
         patch("context_mode_hermes._read_and_unlink_marker", return_value=None) as mock_read, \
         patch("subprocess.run") as mock_run:
        context_mode_hermes._post_tool_call(
            tool_name="terminal", args={"command": "ls"}, result="小結果",
            task_id="t1", session_id="test-sess", duration_ms=50
        )
        assert not mock_run.called
        assert mock_read.call_count == 2  # rejected + latency markers, both before the gate


def test_posttool_fails_open(mock_binary_available):
    with patch("context_mode_hermes._check_context_mode", return_value=True), \
         patch("context_mode_hermes._read_and_unlink_marker", return_value=None), \
         patch("context_mode_hermes._resolve_context_mode_binary", return_value="/fake/context-mode"), \
         patch("subprocess.run", side_effect=Exception("binary crashed")):
        context_mode_hermes._post_tool_call(
            tool_name="web_search", args={}, result="資料" * 4000,
            task_id="t1", session_id="test-sess", duration_ms=50
        )
