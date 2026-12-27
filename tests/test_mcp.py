"""The MCP bridge starts and offers exactly the arm's tools (what an agent harness sees)."""
import json
import subprocess
import sys
from io import BytesIO


def test_long_arm_motion_preserves_response(tmp_path, monkeypatch):
    from pmbench import mcp_bridge
    from pmbench import harness

    def respond(req, *, timeout):
        assert timeout is None
        return BytesIO(b'{"text":"done","done":false}')

    monkeypatch.setattr(mcp_bridge.urllib.request, "urlopen", respond)
    assert mcp_bridge._call("move_tool_path", points=[]) == ["done"]
    assert harness._get(mcp_bridge.BASE, "/status")["done"] is False
    assert harness._post(mcp_bridge.BASE, "/finish", {})["text"] == "done"
    monkeypatch.setattr(harness, "_version", lambda cmd: "test")
    agent = harness.CliAgent("codex", "test", mcp_bridge.BASE, tmp_path, "test")
    assert "mcp_servers.arm.tool_timeout_sec=86400" in agent.base


def test_bridge_lists_the_arm_tools():
    msgs = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize",
         "params": {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "test", "version": "1"}}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
    ]
    p = subprocess.run([sys.executable, "-m", "pmbench.mcp_bridge"], input="\n".join(json.dumps(m) for m in msgs) + "\n",
                       capture_output=True, text=True, timeout=60)
    out = [json.loads(ln) for ln in p.stdout.splitlines() if ln.startswith("{")]
    tools = next(o for o in out if o.get("id") == 2)["result"]["tools"]
    assert sorted(t["name"] for t in tools) == sorted(["look", "move_joints", "move_tool", "move_tool_path",
                                                       "move_tool_relative", "gripper", "wait", "end_episode"])


def test_claude_benchmark_settings_and_model(tmp_path, monkeypatch):
    from pmbench import harness

    monkeypatch.setattr(harness, "_version", lambda cmd: "test")
    agent = harness.CliAgent("claude-code", "claude-opus-5-6", "http://localhost", tmp_path, "private brief")
    agent.set_effort("medium")
    cmd = agent.cmd("Begin")
    assert cmd[cmd.index("--effort") + 1] == agent.settings["reasoning_effort"] == "medium"
    assert json.loads(cmd[cmd.index("--settings") + 1])["disableAllHooks"]
    assert cmd[cmd.index("--tools") + 1] == "" and "--strict-mcp-config" in cmd
    assert "private brief" not in agent.settings["command"]
    for model in ["claude-opus-5-6", "claude-opus-5-6", "different-model"]:
        agent._claude({"type": "assistant", "message": {"model": model}})
    limit = "You've hit your 5-hour limit"
    notice = {"model": "<synthetic>", "content": [{"type": "text", "text": limit}]}
    assert agent._claude({"type": "assistant", "message": notice}) == limit
    assert agent.usage["observed_models"] == ["claude-opus-5-6", "different-model"]


def test_claude_uses_session_totals_not_stream_fragments(tmp_path, monkeypatch):
    from pmbench import harness

    monkeypatch.setattr(harness, "_version", lambda cmd: "test")
    agent = harness.CliAgent("claude-code", "test", "http://localhost", tmp_path, "test")
    for _ in range(2):
        for _ in range(3):
            agent._claude({"type": "assistant", "message": {"usage": {"input_tokens": 800, "output_tokens": 1}}})
        agent._claude({"type": "result", "usage": {"input_tokens": 2, "cache_read_input_tokens": 100,
                                                   "cache_creation_input_tokens": 30, "output_tokens": 60,
                                                   "output_tokens_details": {"thinking_tokens": 20}}})
    assert agent.usage["input_tokens"] == 264
    assert agent.usage["cache_read"] == 200 and agent.usage["cache_write"] == 60
    assert agent.usage["output_tokens"] == 120 and agent.usage["reasoning_output_tokens"] == 40
