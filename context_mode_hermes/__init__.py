"""
Context Mode Plugin for Hermes Agent

Thin adapter that delegates tool-call routing to the Context Mode binary.
Intercepts terminal and webfetch tool calls, forwards them to the context-mode
binary's pretooluse hook, and maps the binary's decision to Hermes format.

Hooks:
  pre_tool_call         — Forwards tool calls to binary for routing decisions.
  transform_tool_result — Applies context-mode v2's PostToolUse output cut (the
                          main byte-saving path in v2: the raw result is replaced
                          by a one-line pointer + ctx_search hint).
  post_tool_call        — Observational: reads markers, forwards events to SessionDB.
  pre_llm_call          — Injects routing rules on first turn; handles /compact snapshot.
  on_session_end        — Cleans up session marker files.
  on_session_reset      — Cleans up session marker files.

context-mode v2 contract (differs from v1, which this plugin was written for):
  - hook calls take `hook --agent <id>` and read the event from the payload's
    `hook_event_name` (the old `hook <platform> <event>` form still routes, but
    it DROPS the event argument — the payload field is the only thing that works).
  - the session id env var is CLAUDE_CODE_SESSION_ID (v1 used CLAUDE_SESSION_ID).
  - PreToolUse only denies on user-defined ask/deny rules; v1's built-in
    curl/build/WebFetch interception no longer exists.
  - the byte savings come from PostToolUse `updatedToolOutput`.

The plugin auto-registers via the hermes_agent.plugins entry point.
"""

from __future__ import annotations

import functools
import json
import logging
import os
import re
import shutil
import subprocess
import tempfile
import time
from typing import Any, Optional

__version__ = "1.4.0"

logger = logging.getLogger(__name__)

# Known non-PATH install locations, most specific first. Hermes ships a managed Node (pm store,
# ~/.hermes/tools/node-*) that already satisfies context-mode v2's Node >= 24.15 floor, so the
# package belongs there rather than in a second Node installation.
_BINARY_CANDIDATES = (
    "~/.local/bin/context-mode",
    # Hermes's own managed Node store is versioned (node-26.15.1-linux-x64), so this is a glob:
    # context-mode installed under the Node Hermes already ships, newest first.
    "~/.hermes/tools/node-*/bin/context-mode",
)


def _find_binary() -> Optional[str]:
    """Return the context-mode binary path (PATH first, then known locations), or None."""
    found = shutil.which("context-mode")
    if found:
        return found
    import glob  # local: candidates are globs only for the versioned store path

    for candidate in _BINARY_CANDIDATES:
        for path in sorted(glob.glob(os.path.expanduser(candidate)), reverse=True):
            if os.path.exists(path):
                return path
    return None


def _hook_argv() -> list[str]:
    """argv for one hook call: the event comes from the payload's hook_event_name."""
    return [_resolve_context_mode_binary(), "hook", "--agent", "claude-code"]


def _context_mode_env(session_id: str = "") -> dict[str, str]:
    """Return the subprocess environment for context-mode hook calls.

    No storage-root override on purpose: context-mode v2 reads CONTEXT_MODE_DATA_DIR
    (v1 read CONTEXT_MODE_DIR), and Hermes starts the MCP server without any such
    variable. Pinning one here would split the index in two — hooks writing one
    database while ctx_index/ctx_search (MCP) read another. Both sides now share
    the v2 default (~/.context-mode).
    """
    env = dict(os.environ)
    if session_id:
        env["CLAUDE_CODE_SESSION_ID"] = session_id  # v2
        env["CLAUDE_SESSION_ID"] = session_id       # v1, kept for old binaries
        env["CLAUDE_PROJECT_DIR"] = os.getcwd()
    return env

_ctx_available: Optional[bool] = None
_mcp_ready: Optional[bool] = None

# ─── Availability checks ───────────────────────────────────────────────────────

def _resolve_context_mode_binary() -> str:
    """Return the path to the context-mode binary, checking PATH then known locations."""
    return _find_binary() or "context-mode"  # fallback — will fail loudly if truly missing


def _check_context_mode() -> bool:
    """Check if context-mode binary is available in PATH or known location. Result is cached."""
    global _ctx_available
    if _ctx_available is not None:
        return _ctx_available

    _ctx_available = _find_binary() is not None
    if not _ctx_available:
        # Every hook degrades to passthrough from here on. Without a line in the log this is
        # indistinguishable from "context-mode is running fine, nothing large happened" — which
        # is exactly how the Node-store path once silently stopped matching.
        logger.warning(
            "[context-mode] no context-mode binary found (PATH entry 'context-mode', or %s) — "
            "context-mode stays inactive: no output cutting, no indexing. Reinstall it under "
            "Hermes' own Node store (~/.hermes/tools/node-*/).",
            ", ".join(_BINARY_CANDIDATES),
        )
    return _ctx_available


def _check_mcp_ready() -> bool:
    """Check if the context-mode MCP server responds to a tools/list handshake."""
    global _mcp_ready
    if _mcp_ready is not None:
        return _mcp_ready
    binary = _resolve_context_mode_binary()
    # _resolve_context_mode_binary returns "context-mode" as bare fallback
    # which will fail in subprocess — check if it's a real path
    if binary == "context-mode" and shutil.which("context-mode") is None:
        _mcp_ready = False
        return False
    try:
        handshake = (
            '{"jsonrpc":"2.0","id":1,"method":"initialize","params":'
            '{"protocolVersion":"2024-11-05","capabilities":{},'
            '"clientInfo":{"name":"hermes-probe","version":"1.0"}}}'
            "\n"
            '{"jsonrpc":"2.0","method":"notifications/initialized"}\n'
            '{"jsonrpc":"2.0","id":2,"method":"tools/list","params":{}}\n'
        )
        result = subprocess.run(
            [_resolve_context_mode_binary()],
            input=handshake,
            capture_output=True,
            text=True,
            env=_context_mode_env(),
            timeout=5,
        )
        # context-mode v2 answers the handshake and then exits 1 on stdin EOF
        # (silently, no stderr), so the return code cannot be part of the test —
        # v1 exited 0. Presence of a tools list is the signal.
        _mcp_ready = '"tools"' in result.stdout
    except Exception as exc:
        logger.debug("[context-mode] MCP readiness probe failed: %s", exc)
        _mcp_ready = False
    return _mcp_ready


# ─── Session marker cleanup ────────────────────────────────────────────────────

def _cleanup_session_markers(session_id: str) -> None:
    """Remove session marker files from temp dir."""
    if not session_id:
        return
    for prefix in ("injected", "rejected", "latency"):
        marker = _marker_path(prefix, session_id)
        try:
            os.unlink(marker)
        except (FileNotFoundError, OSError):
            pass
    # Latency markers include tool_name suffix — glob cleanup
    import glob
    safe_session = re.sub(r"[^a-zA-Z0-9_-]", "_", session_id)
    for stale in glob.glob(os.path.join(tempfile.gettempdir(), f"context-mode-latency-{safe_session}-*.txt")):
        try:
            os.unlink(stale)
        except OSError:
            pass


# ─── Marker-file helpers (cross-hook communication) ────────────────────────────

def _marker_path(prefix: str, session_id: str, suffix: str = "") -> str:
    # Sanitize session_id to prevent path traversal if it contains separators
    safe_session = re.sub(r"[^a-zA-Z0-9_-]", "_", session_id)
    base = f"context-mode-{prefix}-{safe_session}"
    if suffix:
        # Also sanitize suffix (tool_name may contain path separators in theory)
        safe_suffix = re.sub(r"[^a-zA-Z0-9_-]", "_", suffix)
        base += f"-{safe_suffix}"
    return os.path.join(tempfile.gettempdir(), f"{base}.txt")


def _write_marker(path: str, content: str) -> None:
    """Best-effort marker write — never block on failure."""
    try:
        with open(path, "w", encoding="utf-8") as f:
            f.write(content)
    except Exception as exc:
        logger.debug("[context-mode] marker write failed: %s", exc)


def _read_and_unlink_marker(path: str) -> Optional[str]:
    """Read marker content and delete it. Returns None if absent or unreadable."""
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = f.read().strip()
        os.unlink(path)
        return data
    except Exception:
        return None


# ─── Crash-resilient hook wrapper ──────────────────────────────────────────────

def _hook_safe(hook_name: str):
    """Decorator that wraps a hook so any exception is logged and swallowed.
    Hooks must never crash the agent — a failed hook is better than a broken session.
    """

    def decorator(fn):
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            try:
                return fn(*args, **kwargs)
            except Exception as exc:
                logger.warning(
                    "[context-mode] %s hook failed (swallowed): %s",
                    hook_name,
                    exc,
                    exc_info=logger.isEnabledFor(logging.DEBUG),
                )
                return None

        return wrapper

    return decorator


# ─── Routing block (injected on session start) ─────────────────────────────────

ROUTING_BLOCK = """<context_window_protection>
  <priority_instructions>
    Every byte a tool returns enters your conversation memory and costs reasoning capacity for the rest of the session. The context-mode tools let you do the work in a sandbox and surface only the derived answer — the raw bytes stay out. Think-in-Code: program the analysis, do not compute it by reading raw data into your conversation.
  </priority_instructions>

  <tool_selection_hierarchy>
    0. MEMORY: ctx_search(sort: "timeline")
       - On resume or compaction, query prior decisions, errors, plans, user prompts before asking the user — auto-captured session memory is searchable.
       - After a compaction or a restart, call ctx_resume({}) first: it returns the last task, the files changed, the open errors and the search terms for ctx_search.
    1. GATHER: ctx_batch(commands, queries)
       - Primary research tool. Runs commands in parallel, auto-indexes each output, and (when queries are passed) returns matching sections in the same round trip — no follow-up search call.
       - commands and queries are both arrays of plain strings; both are required. There is no label/concurrency field in v2 — pass more commands instead.
       - Batch every related question into one queries array; the ranking pipeline runs per-query and the round-trip cost is paid once.
    2. FOLLOW-UP: ctx_search(queries: ["q1", "q2", ...])
       - Multiple related questions about anything already indexed (your captures + session memory). Batch every question in one array; the ranking pipeline runs per-query and the round-trip cost is paid once.
    3. PROCESSING: ctx_execute(language, code) | ctx_execute(language, code, file: path)
       - Derive answers FROM data: filter, count, aggregate, parse, transform. Only what you console.log() enters your conversation; the raw bytes stay in the sandbox.
       - With `file`, the code gets the file's bytes in the CTX_FILE environment variable — that is how a large file is analysed without loading it into the conversation.
       - language is one of: shell, powershell, javascript, typescript, python.
    4. WEB: ctx_index(url) then ctx_search(queries)
       - Raw HTML never enters context. Results stay indexed for ctx_search.
  </tool_selection_hierarchy>

  <when_not_to_use>
    - You intend to PROCESS the output (filter, count, parse, aggregate) → use ctx_batch or ctx_execute. The shell tool stays correct when you intend to OBSERVE a short fixed output (git status on a clean tree, whoami, pwd) or when you are mutating state (git, mkdir, rm, mv, navigation).
    - You want to analyze, summarize, or extract from a file → use ctx_execute with the `file` parameter (the code reads it from the CTX_FILE environment variable). Read stays correct when you intend to edit the file (editing needs the exact bytes in your conversation to match against).
    - WebFetch → use ctx_index with a url; full network access, results indexed for ctx_search, raw page bytes never enter your conversation.
    - ctx_execute for file writes → it runs code in a subprocess and discards the sandbox FS; it is for analysis, processing, and computation only.
  </when_not_to_use>

  <file_writing_policy>
    File writes use the native write_file or patch tool — ctx_execute and shell subprocesses do not persist edits to the host filesystem.
    Applies to all file types: code, configs, plans, specs, YAML, JSON, markdown.
  </file_writing_policy>

  <output_constraints>
    <artifact_policy>
      Write artifacts (code, configs, PRDs) to files. Return only: file path + 1-line description.
    </artifact_policy>
  </output_constraints>

  <session_continuity>
    Skills, roles, and decisions set during this session remain active until the user revokes them.
    Do not drop behavioral directives as context grows.
    After /clear or /compact: knowledge base and session stats are preserved.
  </session_continuity>

  <ctx_commands>
    "ctx stats" | "ctx-stats" | "/ctx-stats" | context savings question
    → Call ctx_stats MCP tool, display full output verbatim.

    "ctx doctor" | "ctx-doctor" | "/ctx-doctor" | diagnose context-mode
    → Call ctx_doctor MCP tool, run returned shell command, display as checklist.

    "ctx upgrade" | "ctx-upgrade" | "/ctx-upgrade" | update context-mode
    → Call ctx_upgrade MCP tool, run returned shell command, display as checklist.

    "ctx purge" | "ctx-purge" | "/ctx-purge" | wipe/reset knowledge base
    → Call ctx_purge MCP tool with confirm: true. Warn: irreversible.

    After /clear or /compact: knowledge base preserved. Tell user: "context-mode knowledge base preserved. Use `ctx purge` to start fresh."
  </ctx_commands>
</context_window_protection>"""

# ─── PreToolUse hook ───────────────────────────────────────────────────────────

@_hook_safe("pre_tool_call")
def _pre_tool_call(
    *,
    tool_name: str,
    args: dict,
    task_id: str,
    session_id: str = "",
    **_kwargs,
) -> Optional[dict]:
    """pre_tool_call hook: delegate routing to context-mode binary.

    Returns {"action": "block", "message": str} to veto and redirect,
    or None to passthrough.
    """
    if not _check_context_mode():
        return None

    # MCP redirect guard: if the MCP server is not responding, do not block —
    # the agent would get stuck with redirects to broken tools.
    if not _check_mcp_ready():
        logger.debug("[context-mode] MCP not ready — passthrough for %s", tool_name)
        return None

    # Write latency marker for cross-hook timing (PostToolUse reads it)
    _write_marker(
        _marker_path("latency", session_id, tool_name),
        str(int(time.time() * 1000)),
    )

    # Delegate ALL routing decisions to the context-mode binary
    result = _route_via_hook(tool_name, args, session_id)

    # Write rejected marker for post_tool_call logging if blocked
    if result and result.get("action") == "block":
        _write_marker(
            _marker_path("rejected", session_id),
            f"{tool_name}:{str(args)[:200]}",
        )

    return result


_CC_MCP_PREFIX = re.compile(r"mcp__plugin_context-mode_context-mode__(\w+)")

def _remap_tool_names(text: str) -> str:
    return _CC_MCP_PREFIX.sub(r"\1", text)


# context-mode's cut text also offers a shell fallback (`Or run: node '<path>/search.mjs' ...`).
# On a host where the Node that owns that install is not the bare `node` on PATH — required when
# context-mode v2 runs on a private Node prefix because v2 needs Node >= 24.15 — that fallback
# dies with "Context Mode needs Node 24.15.0 or newer". The install path names its own Node, so
# spell it out instead of trusting PATH.
_NODE_FALLBACK = re.compile(r"(?<![\w/.-])node ('([^']*search\.mjs)')")


def _fix_fallback_node(text: str) -> str:
    def resolve(match: "re.Match[str]") -> str:
        quoted, path = match.group(1), match.group(2)
        marker = "/lib/node_modules/"
        if marker not in path:
            return match.group(0)
        node = path.split(marker, 1)[0] + "/bin/node"
        if not os.path.isfile(node):
            return match.group(0)
        return f"'{node}' {quoted}"

    return _NODE_FALLBACK.sub(resolve, text)


# Hermes tool name -> the Claude Code name context-mode's claude-code adapter expects.
_CC_TOOL_MAP = {
    "terminal": "Bash",
    "webfetch": "WebFetch",
    # Hermes registers the page-fetch tool as web_extract (tools/web_tools.py:579) and passes the
    # registered name to transform_tool_result verbatim (tools/calls.py:388) — no translation.
    "web_extract": "WebFetch",
    "read_file": "Read",
    "search_files": "Grep",
    # execute_code answers with the same {"output": ...} shape as terminal
    # (tools/code_execution_tool.py:966) and is a top producer of large bodies.
    "execute_code": "Bash",
}

# v2 only cuts a body strictly above 4,096 B — measured against the real binary: 4,096 B is
# returned untouched, 4,097 B comes back cut, for Bash/Read/Grep/WebFetch alike. Spawning node
# below that costs ~0.09 s and saves nothing, so the floor sits exactly at its floor.
_TRANSFORM_MIN_BYTES = 4097


def _result_text_key(parsed: Any) -> Optional[str]:
    """Which key of a Hermes tool result carries the body context-mode would cut.

    Writing the cut back must target that same key: adding an `output` key next to an
    untouched `content`/`results` leaves the original bytes in context and saves nothing.
    """
    if not isinstance(parsed, dict):
        return None
    # Verified carriers: terminal/execute_code `output` (tools/terminal_tool.py),
    # read_file `content` (tools/builtin/files/tool.py:1598), search_files `matches_text`
    # (tools/builtin/files/models.py:161 — the path-grouped block the model actually reads).
    for key in ("output", "content", "matches_text"):
        if isinstance(parsed.get(key), str):
            return key
    return None


def _compact_result(merged: dict, cut: str) -> dict:
    """Result shape with no single text field (web_extract's `results[]`, search_files'
    `matches`): keep the pointer plus small metadata, drop the bulky fields it replaces."""
    out: dict[str, Any] = {"output": cut}
    for key, value in merged.items():
        if key in ("output", "content"):
            continue
        if value is None or isinstance(value, (bool, int, float)):
            out[key] = value
        elif isinstance(value, str):
            if len(value) < 200:
                out[key] = value
        elif isinstance(value, dict):
            if len(json.dumps(value, ensure_ascii=False)) < 200:
                out[key] = value
        elif isinstance(value, (list, tuple)):
            keep = []
            for item in list(value)[:10]:
                if isinstance(item, dict):
                    keep.append({k: v for k, v in item.items()
                                 if v is None or isinstance(v, (bool, int, float))
                                 or (isinstance(v, str) and len(v) < 200)})
                elif isinstance(item, str) and len(item) < 200:
                    keep.append(item)
            out[key] = keep
    return out


def _cc_tool_response(result: Any) -> dict:
    """Map a Hermes tool result (usually a JSON string) to Claude Code's tool_response shape."""
    parsed: Any = result
    if isinstance(result, str):
        try:
            parsed = json.loads(result)
        except (ValueError, TypeError):
            parsed = None
    if isinstance(parsed, dict):
        output = parsed.get("output")
        if not isinstance(output, str):
            output = parsed.get("content")
        if not isinstance(output, str):
            output = parsed.get("matches_text")
        if not isinstance(output, str):
            output = json.dumps(parsed, ensure_ascii=False)
        return {
            "stdout": output,
            "stderr": parsed.get("stderr") or "",
            "interrupted": bool(parsed.get("timed_out") or parsed.get("backgrounded")),
        }
    text = result if isinstance(result, str) else json.dumps(result, ensure_ascii=False)
    return {"stdout": text, "stderr": "", "interrupted": False}


def _route_via_hook(tool_name: str, args: dict, session_id: str) -> Optional[dict]:
    """Delegate pre-tool routing to the context-mode binary's pretooluse hook.

    The binary contains the canonical routing logic (safe command allowlist,
    curl/wget detection, inline HTTP, build tools, WebFetch interception).
    We call it via subprocess and map its response to Hermes format.

    Input to binary (stdin JSON):
        {"tool_name": "Bash", "tool_input": {"command": "..."}, ...}

    Output from binary (stdout JSON):
        {"hookSpecificOutput": {"permissionDecision": "deny", "permissionDecisionReason": "..."}}
        or empty/null for passthrough.
    """
    try:
        tool_map = {"terminal": "Bash", "webfetch": "WebFetch", "WebFetch": "WebFetch"}
        cc_tool_name = tool_map.get(tool_name, tool_name)

        payload = json.dumps({
            "hook_event_name": "PreToolUse",
            "tool_name": cc_tool_name,
            "tool_input": args if isinstance(args, dict) else {},
            "session_id": session_id,
            "cwd": os.getcwd(),
        })

        env = _context_mode_env(session_id)

        result = subprocess.run(
            _hook_argv(),
            input=payload,
            text=True,
            env=env,
            timeout=5,
            capture_output=True,
        )

        if result.returncode != 0:
            logger.debug("[context-mode] pretooluse hook exited %d", result.returncode)
            return None

        stdout = result.stdout.strip()
        if not stdout:
            return None

        data = json.loads(stdout)

        hook_output = data.get("hookSpecificOutput", {})
        decision = hook_output.get("permissionDecision", "")
        reason = hook_output.get("permissionDecisionReason", "")

        if decision == "deny":
            return {"action": "block", "message": _remap_tool_names(reason)}
        elif decision == "ask":
            return {"action": "ask", "message": _remap_tool_names(reason)}
        return None

    except subprocess.TimeoutExpired:
        logger.debug("[context-mode] pretooluse hook timed out — passthrough")
        return None
    except Exception as exc:
        logger.debug("[context-mode] pretooluse hook failed: %s", exc)
        return None


# ─── PostToolCall hook (observational) ─────────────────────────────────────────

@_hook_safe("post_tool_call")
def _post_tool_call(
    *,
    tool_name: str,
    args: dict,
    result: str,
    task_id: str,
    session_id: str = "",
    tool_call_id: str = "",
    duration_ms: int = 0,
    **_kwargs,
) -> None:
    """post_tool_call hook: observational logging for byte accounting,
    redirect tracking, and forwarding events to upstream context-mode
    for SessionDB tracking.
    """
    if not session_id:
        return

    result_len = len(result) if isinstance(result, str) else 0

    # ── Large output warning ──
    if result_len > 50_000:
        logger.debug(
            "[context-mode] large tool output: %s returned %d bytes in %d ms (session=%s)",
            tool_name,
            result_len,
            duration_ms,
            session_id[:8],
        )

    # ── Rejected-approach marker (from PreToolUse) ──
    rejected_data = _read_and_unlink_marker(_marker_path("rejected", session_id))
    if rejected_data:
        logger.info("[context-mode] rejected-approach: %s", rejected_data)

    # ── Latency marker (from PreToolUse) ──
    latency_data = _read_and_unlink_marker(_marker_path("latency", session_id, tool_name))
    if latency_data:
        try:
            start_time = int(latency_data)
            elapsed = int((time.time() * 1000)) - start_time
            if elapsed > 5000:
                logger.info(
                    "[context-mode] tool_latency: %s took %d ms (session=%s)",
                    tool_name,
                    elapsed,
                    session_id[:8],
                )
        except ValueError:
            pass

    # ── Forward to upstream SessionDB ──
    # Two measured facts decide whether this is worth a node spawn (~70 ms, flat in size):
    #   * v2 ignores a PostToolUse body at or below its 4,096-char replace trigger, so a small
    #     result buys an index entry nobody will ever cut or search back to.
    #   * v2 does not deduplicate: every hook event becomes its own source (measured — identical
    #     content and identical tool_use_id each add a source). transform_tool_result already
    #     sends the same event for mapped tools, and it runs after this hook, so forwarding here
    #     too would store every large terminal/read_file/web_extract body twice.
    # Net: forward only large results from tools transform will not touch — their bodies stay
    # searchable even though they are never cut.
    if len(_cc_tool_response(result)["stdout"]) < _TRANSFORM_MIN_BYTES or tool_name in _CC_TOOL_MAP:
        return
    try:
        payload = json.dumps({
            "hook_event_name": "PostToolUse",
            "tool_name": _CC_TOOL_MAP.get(tool_name, tool_name),
            "tool_use_id": tool_call_id,
            "tool_input": args,
            "tool_response": _cc_tool_response(result),
            "session_id": session_id,
            "cwd": os.getcwd(),
        })

        subprocess.run(
            _hook_argv(),
            input=payload,
            text=True,
            env=_context_mode_env(session_id),
            timeout=2,
            capture_output=True
        )
    except Exception as exc:
        logger.debug("[context-mode] failed to forward event to SessionDB: %s", exc)


# ─── TransformToolResult hook (context-mode v2 byte-saving path) ───────────────

@_hook_safe("transform_tool_result")
def _transform_tool_result(
    tool_name: str = "",
    args: Any = None,
    result: Any = None,
    session_id: str = "",
    tool_call_id: str = "",
    **_kwargs,
) -> Optional[str]:
    """Replace a large tool result with context-mode's cut + ctx_search pointer.

    context-mode v2 saves bytes in PostToolUse (`updatedToolOutput`), not by denying
    the call up front the way v1 did. Hermes' matching channel is the
    transform_tool_result hook: the first string a plugin returns replaces the result
    before it enters context (tools/calls.py::_apply_transform_tool_result_hook).
    Returning None leaves the result untouched.
    """
    logger.debug("[context-mode] transform_tool_result tool=%s type=%s", tool_name, type(result).__name__)
    if tool_name not in _CC_TOOL_MAP or not isinstance(result, (str, dict)):
        return None

    response = _cc_tool_response(result)
    if len(response["stdout"]) < _TRANSFORM_MIN_BYTES:
        return None

    payload = json.dumps({
        "hook_event_name": "PostToolUse",
        "tool_name": _CC_TOOL_MAP[tool_name],
        "tool_use_id": tool_call_id,
        "tool_input": args if isinstance(args, dict) else {},
        "tool_response": response,
        "session_id": session_id,
        "cwd": os.getcwd(),
    })

    proc = subprocess.run(
        _hook_argv(),
        input=payload,
        text=True,
        env=_context_mode_env(session_id),
        timeout=8,
        capture_output=True,
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        return None

    updated = (json.loads(proc.stdout).get("hookSpecificOutput") or {}).get("updatedToolOutput")
    # v2 answers Bash with {interrupted, stdout, stderr} but WebFetch/Read with a bare string.
    if isinstance(updated, str):
        cut, cut_stderr = updated, None
    elif isinstance(updated, dict):
        cut, cut_stderr = updated.get("stdout"), updated.get("stderr")
    else:
        return None
    if not isinstance(cut, str) or cut == response["stdout"]:
        return None
    # The binary speaks Claude Code tool names; this model speaks Hermes names.
    cut = _fix_fallback_node(_remap_tool_names(cut))

    merged: Any = result
    if isinstance(result, str):
        try:
            merged = json.loads(result)
        except (ValueError, TypeError):
            merged = None
    if isinstance(merged, dict):
        key = _result_text_key(merged)
        if key:
            merged[key] = cut
        else:
            merged = _compact_result(merged, cut)
        if cut_stderr:
            merged["stderr"] = cut_stderr
        merged["context_mode_cut"] = True
        return json.dumps(merged, ensure_ascii=False)
    return cut


# ─── PreLLMCall hook ───────────────────────────────────────────────────────────

@_hook_safe("pre_llm_call")
def _pre_llm_call(
    *,
    session_id: str,
    user_message: str,
    is_first_turn: bool,
    model: str,
    platform: str,
    **_kwargs,
) -> Optional[dict]:
    """pre_llm_call hook: inject routing rules on first turn of each session.

    Appends the context-mode routing block to the user message. This mirrors
    the SessionStart hook on Claude Code / Gemini CLI / Codex CLI.
    """
    if not _check_context_mode():
        return None

    is_resume = _kwargs.get("is_resume", False)
    
    # First turn of a fresh session OR resuming an existing session:
    if is_first_turn or is_resume:
        # Avoid duplicate injection on resumes where turn=1 again
        marker = _marker_path("injected", session_id)
        if os.path.exists(marker):
            return None
            
        logger.debug("[context-mode] triggering SessionStart logic for session %s (resume=%s)", session_id, is_resume)
        
        # Read upstream SessionDB routing instructions and auto-memory
        upstream_context = _trigger_session_start(session_id, is_resume)
        
        # If upstream failed or returned empty, fallback to the baked-in block.
        # Upstream's SessionStart text names its own MCP tools as Claude Code does them
        # (mcp__plugin_context-mode_context-mode__ctx_resume); under Hermes that prefix does not
        # exist, so hand the model the bare tool name and let its own MCP prefix apply.
        block = _remap_tool_names(upstream_context) if upstream_context else ROUTING_BLOCK
        
        _write_marker(marker, "1")
        return {"context": block}

    # Intervene on commands attempting to format the model's knowledge base
    msg = user_message.lower().strip()
    if msg in ("/clear", "/compact", "clear", "compact"):
        _trigger_precompact(session_id)
        return {
            "context": (
                "After /clear or /compact: knowledge base preserved. Tell the user: "
                '"context-mode knowledge base preserved. Use `ctx purge` to start fresh."'
            )
        }

    return None


# ─── Session lifecycle hooks ───────────────────────────────────────────────────

@_hook_safe("on_session_end")
def _on_session_end(*, session_id: str = "", **_kwargs) -> None:
    if session_id:
        _cleanup_session_markers(session_id)


@_hook_safe("on_session_reset")
def _on_session_reset(*, session_id: str = "", **_kwargs) -> None:
    if session_id:
        _cleanup_session_markers(session_id)


def _trigger_session_start(session_id: str, is_resume: bool) -> str:
    """Trigger upstream SessionStart to generate auto-injection logic."""
    try:
        env = _context_mode_env(session_id)

        # 'startup' for fresh sessions, 'resume' for continued sessions
        source = "resume" if is_resume else "startup"
        payload = json.dumps({
            "hook_event_name": "SessionStart",
            "source": source,
            "session_id": session_id,
            "cwd": os.getcwd(),
        })
        
        result = subprocess.run(
            _hook_argv(),
            input=payload,
            text=True,
            env=env,
            timeout=2,
            capture_output=True
        )
        if result.returncode == 0:
            data = json.loads(result.stdout)
            if "hookSpecificOutput" in data and "additionalContext" in data["hookSpecificOutput"]:
                return data["hookSpecificOutput"]["additionalContext"]
    except Exception as exc:
        logger.debug("[context-mode] failed to trigger SessionStart: %s", exc)
    
    return ""


def _trigger_precompact(session_id: str) -> None:
    """Forward precompact event so upstream can build a resume snapshot before compaction."""
    try:
        env = _context_mode_env(session_id)

        subprocess.run(
            _hook_argv(),
            input=json.dumps({
                "hook_event_name": "PreCompact",
                "session_id": session_id,
                "cwd": os.getcwd(),
            }),
            text=True,
            env=env,
            timeout=2,
            capture_output=True,
        )
    except Exception as exc:
        logger.debug("[context-mode] failed to forward precompact: %s", exc)


# ─── Entry point ───────────────────────────────────────────────────────────────

def register(ctx) -> None:
    """Entry point called by Hermes plugin system."""
    if not _check_context_mode():
        logger.warning("[context-mode] context-mode binary not found in PATH — plugin disabled")
        return

    mcp_ok = _check_mcp_ready()
    if not mcp_ok:
        logger.warning("[context-mode] MCP server not responding — redirects may fail")
    else:
        logger.info("[context-mode] MCP server responding — redirects active")

    ctx.register_hook("pre_tool_call", _pre_tool_call)
    ctx.register_hook("transform_tool_result", _transform_tool_result)
    ctx.register_hook("post_tool_call", _post_tool_call)
    ctx.register_hook("pre_llm_call", _pre_llm_call)
    ctx.register_hook("on_session_end", _on_session_end)
    ctx.register_hook("on_session_reset", _on_session_reset)
    logger.info(
        "[context-mode] Hermes plugin registered (pre_tool_call + transform_tool_result + "
        "post_tool_call + pre_llm_call + session_lifecycle)"
    )
