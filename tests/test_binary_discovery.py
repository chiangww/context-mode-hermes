"""Where the context-mode binary is found, and what happens when it is not.

This is the plugin's single point of silent failure: if discovery misses, every hook
degrades to passthrough and the byte saving disappears without an error.
"""
import json
import logging
import os
from unittest.mock import patch

import context_mode_hermes


def _make_store(root, version, executable=True):
    bindir = root / ".hermes" / "tools" / f"node-{version}-linux-x64" / "bin"
    bindir.mkdir(parents=True, exist_ok=True)
    binary = bindir / "context-mode"
    binary.write_text("#!/bin/sh\n")
    if executable:
        binary.chmod(0o755)
    return binary


def test_newest_managed_node_store_wins(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PATH", str(tmp_path / "empty-path"))
    _make_store(tmp_path, "26.12.1")
    newer = _make_store(tmp_path, "26.15.1")
    assert context_mode_hermes._find_binary() == str(newer)


def test_local_bin_entry_point_is_preferred_over_the_store(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PATH", str(tmp_path / "empty-path"))
    _make_store(tmp_path, "26.15.1")
    local = tmp_path / ".local" / "bin"
    local.mkdir(parents=True)
    entry = local / "context-mode"
    entry.write_text("#!/bin/sh\n")
    assert context_mode_hermes._find_binary() == str(entry)


def test_nothing_installed_returns_none(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PATH", str(tmp_path / "empty-path"))
    assert context_mode_hermes._find_binary() is None


def test_missing_binary_warns_once_and_stays_cached(tmp_path, monkeypatch, caplog):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PATH", str(tmp_path / "empty-path"))
    monkeypatch.setattr(context_mode_hermes, "_ctx_available", None)
    with caplog.at_level(logging.WARNING, logger=context_mode_hermes.logger.name):
        assert context_mode_hermes._check_context_mode() is False
        assert context_mode_hermes._check_context_mode() is False
    messages = [r.message for r in caplog.records if "no context-mode binary" in r.getMessage()]
    assert len(messages) == 1  # cached: one warning per process, not one per tool call
    assert ".hermes/tools/node-*" in messages[0]


def test_transform_payload_carries_the_tool_call_id():
    """Hermes' tool_call_id becomes the hook's tool_use_id so events can be correlated."""
    with patch("context_mode_hermes._resolve_context_mode_binary", return_value="/fake/context-mode"), \
         patch("subprocess.run", return_value=_cut_reply("Cut, 9000 B. Call ctx_search(...)")) as mock_run:
        context_mode_hermes._transform_tool_result(
            tool_name="terminal", args={"command": "seq 1 850"},
            result=json.dumps({"output": "line\n" * 4000}),
            session_id="s1", tool_call_id="toolu_42",
        )
        payload = json.loads(mock_run.call_args.kwargs["input"])
        assert payload["tool_use_id"] == "toolu_42"


def _cut_reply(cut_stdout):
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
