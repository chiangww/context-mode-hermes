"""Integration tests against a REAL context-mode binary (no mocks).

context-mode v2 changed the contract these tests were written for:
  - PreToolUse no longer blocks curl/wget/inline-HTTP/build tools. v1 shipped that
    as built-in routing; v2 only denies on the user's own ask/deny rules, so with
    no rules configured every command passes the pre-tool gate.
  - The byte savings moved to PostToolUse `updatedToolOutput`, exercised here
    through the transform_tool_result hook.
"""
import json

import pytest

import context_mode_hermes

pytestmark = pytest.mark.skipif(
    context_mode_hermes._find_binary() is None,
    reason="context-mode binary not installed",
)


def _reset_caches():
    context_mode_hermes._ctx_available = None
    context_mode_hermes._mcp_ready = None


@pytest.mark.parametrize("command", [
    "curl https://example.org/get",
    "wget https://example.org/get",
    "python -c 'import requests; requests.get(\"https://example.org\")'",
    "gradle build",
    "curl -s -o /tmp/test.json https://example.org/get",
    "git status",
    "ls -la",
])
def test_pre_tool_call_passes_everything_without_user_rules(command):
    """v2: no built-in interception — with no ask/deny rules nothing is blocked."""
    _reset_caches()
    assert context_mode_hermes._pre_tool_call(
        tool_name="terminal", args={"command": command},
        session_id="integration-test", task_id="t1",
    ) is None


def test_route_via_hook_real_binary_passthrough():
    _reset_caches()
    assert context_mode_hermes._route_via_hook(
        "terminal", {"command": "curl https://example.org/get"}, "integration-test"
    ) is None


def test_route_via_hook_real_binary_safe_command_passthrough():
    _reset_caches()
    assert context_mode_hermes._route_via_hook(
        "terminal", {"command": "pwd"}, "integration-test"
    ) is None


def test_real_binary_posttooluse_cut():
    """The v2 saving path: a large tool result comes back cut, with a ctx_search pointer."""
    _reset_caches()
    big = "\n".join(f"row {i}: a fairly long log payload for the index" for i in range(1, 3001))
    out = context_mode_hermes._transform_tool_result(
        tool_name="terminal",
        args={"command": "cat big.log"},
        result=json.dumps({"output": big, "exit_code": 0}),
        session_id="integration-cut",
    )
    assert out is not None, "the real binary returned no cut"
    parsed = json.loads(out)
    assert len(parsed["output"]) < len(big) / 10
    assert "ctx_search(" in parsed["output"]
    assert "mcp__plugin_context-mode" not in parsed["output"]  # remapped to Hermes names
    assert parsed["context_mode_cut"] is True


def test_real_binary_cut_is_skipped_for_small_results():
    _reset_caches()
    assert context_mode_hermes._transform_tool_result(
        tool_name="terminal", args={"command": "pwd"},
        result=json.dumps({"output": "/home/ai"}), session_id="integration-small",
    ) is None
