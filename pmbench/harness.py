"""Run one episode with a vendor CLI agent harness (logged-in subscription, no API key needed):

  claude-code : Anthropic models through the Claude Code CLI (`claude -p`, continued with --resume)
  codex       : OpenAI models through the Codex CLI (`codex exec`, continued with `codex exec resume`)

The agent gets the arm's MCP tools and nothing else: Claude Code with --tools "" and only mcp__arm allowed, no
settings sources; Codex with shell, web search, apps, browser, plugins, image generation, memories and sub-agents
switched off, a read-only sandbox and an empty working folder. The harness, its version and these settings are
written into the run's meta.json (submissions must disclose them, see docs/protocol.md).

A CLI session ends when the model stops calling tools; the harness then starts the next session of the same
conversation ("continue, N turns left") until the turn budget is used up. Usage-limit pauses wait by the wall clock
and change nothing in the episode (the budget is in turns, not time).
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from .prompts import RESUME_PROMPT, START_PROMPT, brief_for

PKG = Path(__file__).resolve().parent
MAX_IDLE_SESSIONS = 3          # sessions in a row without a single tool call end the episode
# Codex requires a finite MCP timeout (omitting it restores a short default).
# This is a transport safeguard, never an episode deadline.
ARM_TOOL_TIMEOUT_S = 24 * 60 * 60


def _post(url, path, body):
    req = urllib.request.Request(url + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=None) as r:
        return json.loads(r.read())


def _get(url, path):
    # The single-threaded server also queues status calls behind pending motions.
    with urllib.request.urlopen(url + path, timeout=None) as r:
        return json.loads(r.read())


def sleep_wall(seconds):
    """sleep by the wall clock (time.sleep stops while a laptop sleeps)"""
    end = time.time() + seconds
    while time.time() < end:
        time.sleep(min(60, max(0.0, end - time.time())))


def limit_wait_s(text):
    """seconds until the reset named in a usage-limit message, +2 min; 15 min if it cannot be read"""
    import datetime as dt
    m = re.search(r"(?:resets|try again at)\s+(\d{1,2})(?::(\d{2}))?\s*(am|pm)", text, re.IGNORECASE)
    if not m:
        m2 = re.search(r"in\s+(\d+)\s*(minute|min|hour|h)", text, re.IGNORECASE)
        if m2:
            return int(m2.group(1)) * (3600 if m2.group(2).lower().startswith("h") else 60) + 120
        return 900
    h = int(m.group(1)) % 12 + (12 if m.group(3).lower() == "pm" else 0)
    now = dt.datetime.now().astimezone()
    t = now.replace(hour=h, minute=int(m.group(2) or 0), second=0, microsecond=0)
    if t <= now:
        t += dt.timedelta(days=1)
    return min((t - now).total_seconds() + 120, 6 * 3600)


def _agent_env():
    return {k: v for k, v in os.environ.items() if k != "PMBENCH_HELDOUT_SEEDS"}


def _version(cmd):
    try:
        return subprocess.run([cmd, "--version"], capture_output=True, text=True, timeout=30, env=_agent_env()).stdout.strip()
    except Exception:
        return "unknown"


class CliAgent:
    def __init__(self, harness: str, model: str, url: str, run_dir: Path, brief: str, python: str = sys.executable):
        self.harness, self.model, self.url, self.run_dir = harness, model, url, run_dir
        self.session = None
        self.usage = dict(input_tokens=0, output_tokens=0, cache_read=0, tool_calls=0, sessions=0, paused_s=0.0)
        mcp = {"command": python, "args": ["-m", "pmbench.mcp_bridge"],
               "env": {"PMBENCH_URL": url, "PYTHONPATH": str(PKG.parent)}}
        self.cwd = run_dir / "agent_cwd"          # empty: nothing to read there
        self.cwd.mkdir(exist_ok=True)
        if harness == "claude-code":
            cfg = run_dir / "mcp.json"
            cfg.write_text(json.dumps({"mcpServers": {"arm": mcp}}))
            self.base = ["claude", "-p", "--model", model, "--system-prompt", brief, "--mcp-config", str(cfg),
                         "--strict-mcp-config", "--tools", "", "--allowedTools", "mcp__arm", "--setting-sources", "",
                         "--settings", '{"hooks":{},"disableAllHooks":true}', "--disable-slash-commands",
                         "--output-format", "stream-json", "--verbose"]
            self.version = _version("claude")
        elif harness == "codex":
            self.base = ["codex", "exec", "--json", "--skip-git-repo-check", "--ignore-user-config", "--ignore-rules",
                         "-m", model]
            for f in ("shell_tool", "apps", "browser_use", "image_generation", "plugins", "multi_agent", "hooks",
                      "goals", "in_app_browser", "memories"):
                self.base += ["--disable", f]
            self.base += ["-c", "web_search=disabled", "-c", 'sandbox_mode="read-only"',
                          "-c", "developer_instructions=" + json.dumps(brief),
                          "-c", "mcp_servers.arm.command=" + json.dumps(python),
                          "-c", 'mcp_servers.arm.args=["-m","pmbench.mcp_bridge"]',
                          "-c", "mcp_servers.arm.env={PMBENCH_URL=%s,PYTHONPATH=%s}" % (json.dumps(url), json.dumps(str(PKG.parent))),
                          "-c", 'mcp_servers.arm.default_tools_approval_mode="approve"',
                          "-c", f"mcp_servers.arm.tool_timeout_sec={ARM_TOOL_TIMEOUT_S}"]
            self.version = _version("codex")
        else:
            raise ValueError(f"unknown harness {harness}")
        self.settings = dict(harness=harness, harness_version=self.version, model=model,
                             tools="arm MCP tools only", command=self._redacted())

    def set_effort(self, effort):
        if self.harness == "claude-code":
            self.base.extend(["--effort", effort])
        else:
            self.base.extend(["-c", "model_reasoning_effort=" + json.dumps(effort)])
        self.settings.update(reasoning_effort=effort, command=self._redacted())

    def _redacted(self):
        out, skip = [], False
        for x in self.base:
            if skip:
                out.append("<brief>"); skip = False; continue
            if x == "--system-prompt":
                skip = True
            out.append("developer_instructions=<brief>" if x.startswith("developer_instructions=") else x)
        return out

    def cmd(self, prompt):
        if self.harness == "claude-code":
            return self.base + (["--resume", self.session] if self.session else []) + [prompt]
        if self.session:
            return self.base[:2] + ["resume", self.session] + self.base[2:] + [prompt]
        return self.base + [prompt]

    def say(self, who, text):
        try:
            _post(self.url, "/say", dict(who=who, text=text))
        except Exception:
            pass

    def run_session(self, prompt, log):
        """one CLI session; returns (tool calls made, usage-limit message or None)"""
        self.usage["sessions"] += 1
        calls0 = self.usage["tool_calls"]
        limited = None
        p = subprocess.Popen(self.cmd(prompt), stdout=subprocess.PIPE, stderr=subprocess.PIPE, stdin=subprocess.DEVNULL,
                             text=True, cwd=str(self.cwd),
                             env=_agent_env())
        for line in p.stdout:
            log.write(line); log.flush()
            try:
                ev = json.loads(line)
            except Exception:
                continue
            limited = (self._codex(ev) if self.harness == "codex" else self._claude(ev)) or limited
        p.wait()
        err = p.stderr.read() if p.stderr else ""
        if p.returncode not in (0, None) and err:
            self.say("harness", f"CLI exited {p.returncode}: {err[-300:]}")
            if any(k in err.lower() for k in ("usage limit", "rate limit", "hit your")):
                limited = limited or err[-300:]
        return self.usage["tool_calls"] - calls0, limited

    def _claude(self, ev):
        if ev.get("type") == "system" and ev.get("session_id"):
            self.session = ev["session_id"]
        limited = None
        if ev.get("type") == "assistant":
            msg = ev.get("message", {})
            # Claude Code also emits local quota notices as synthetic assistant messages.
            if msg.get("model") and msg["model"] != "<synthetic>":
                observed = self.usage.setdefault("observed_models", [])
                if msg["model"] not in observed:
                    observed.append(msg["model"])
            for blk in msg.get("content", []):
                t = (blk.get("text") or "").strip()
                if blk.get("type") == "text" and t.startswith("You've hit your"):
                    limited = t
                elif blk.get("type") == "text" and t:
                    self.say("agent", t)
                elif blk.get("type") == "tool_use":
                    self.usage["tool_calls"] += 1
        if ev.get("type") == "result":
            # Streamed blocks can repeat prompt counts and omit generated tokens.
            # Count final session totals once, including cached input as Codex does.
            u = ev.get("usage") or {}
            inputs = ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")
            self.usage["input_tokens"] += sum(u.get(key) or 0 for key in inputs)
            self.usage["cache_read"] += u.get("cache_read_input_tokens") or 0
            self.usage["cache_write"] = self.usage.get("cache_write", 0) + (u.get("cache_creation_input_tokens") or 0)
            self.usage["output_tokens"] += u.get("output_tokens") or 0
            thinking = (u.get("output_tokens_details") or {}).get("thinking_tokens") or 0
            self.usage["reasoning_output_tokens"] = self.usage.get("reasoning_output_tokens", 0) + thinking
            if ev.get("is_error") and "limit" in str(ev.get("result", "")).lower():
                limited = str(ev.get("result"))
        return limited

    def _codex(self, ev):
        self.session = ev.get("thread_id") or self.session
        it = ev.get("item") or {}
        if ev.get("type") == "item.completed" and it.get("type") == "agent_message" and (it.get("text") or "").strip():
            self.say("agent", it["text"].strip())
        if ev.get("type") == "item.started" and it.get("type") == "mcp_tool_call" and it.get("server") == "arm":
            self.usage["tool_calls"] += 1
        if ev.get("type") == "turn.completed":
            u = ev.get("usage") or {}
            self.usage["output_tokens"] += u.get("output_tokens", 0) or 0
            self.usage["input_tokens"] += u.get("input_tokens", 0) or 0
            self.usage["cache_read"] += u.get("cached_input_tokens", 0) or 0
            self.usage["reasoning_output_tokens"] = self.usage.get("reasoning_output_tokens", 0) + (u.get("reasoning_output_tokens") or 0)
        err = ev.get("error")
        msg = ev.get("message") or (err.get("message") if isinstance(err, dict) else err)
        if ev.get("type") in ("error", "turn.failed") or (ev.get("type") == "item.completed" and it.get("type") == "error"):
            text = str(msg or it.get("message") or ev)
            if any(k in text.lower() for k in ("usage limit", "rate limit", "hit your", "try again")):
                return text
            if ev.get("type") != "item.completed":
                self.say("harness", f"codex error: {text[:300]}")
        return None


def run_episode(harness, model, task, seed, run_dir: Path, reasoning_effort=None):
    """Start the episode server, drive it with the CLI agent until the episode is over, return the result."""
    brief = brief_for(task)
    run_dir = Path(run_dir).resolve()          # the agent runs in its own (empty) working folder
    run_dir.mkdir(parents=True, exist_ok=True)
    srv = subprocess.Popen([sys.executable, "-m", "pmbench.cli", "serve", "--task", task.key, "--seed", str(seed),
                            "--run-dir", str(run_dir), "--agent", model, "--harness", harness],
                           stdout=subprocess.PIPE, stderr=open(run_dir / "server.log", "a"), text=True,
                           cwd=str(PKG.parent))
    line = srv.stdout.readline()
    m = re.search(r"listening on (\d+)", line)
    if not m:
        srv.kill()
        raise RuntimeError(f"episode server did not start: {line!r} (see {run_dir / 'server.log'})")
    url = f"http://127.0.0.1:{m.group(1)}"
    (run_dir / "brief.txt").write_text(brief)
    (run_dir / "prompt.txt").write_text(START_PROMPT)
    agent = CliAgent(harness, model, url, run_dir, brief)
    if reasoning_effort:
        agent.set_effort(reasoning_effort)
    meta_p = run_dir / "meta.json"
    meta = json.loads(meta_p.read_text())
    meta["harness_settings"] = agent.settings
    meta_p.write_text(json.dumps(meta, indent=1))
    agent.say("harness", f"{harness} / {model} starts {task.key} seed {seed}: {task.turn_budget} turns")
    log = open(run_dir / "agent_stream.jsonl", "a")
    t0, idle, reason = time.time(), 0, None
    first = True
    try:
        while True:
            st = _get(url, "/status")
            if st["done"]:
                break
            left = st["turn_budget"] - st["turns"]
            prompt = START_PROMPT if first else RESUME_PROMPT.format(left=left, budget=st["turn_budget"])
            first = False
            calls, limited = agent.run_session(prompt, log)
            if limited:
                w = limit_wait_s(limited)
                agent.say("harness", f"usage limit ({limited[:120]}); waiting {w / 60:.0f} min - the episode is paused "
                                     "and its turn budget unchanged")
                tp = time.time(); sleep_wall(w); agent.usage["paused_s"] += time.time() - tp
                continue
            idle = 0 if calls else idle + 1
            if idle >= MAX_IDLE_SESSIONS:
                reason = f"the agent stopped calling tools ({MAX_IDLE_SESSIONS} sessions in a row)"
                break
    finally:
        agent.usage["agent_wall_s"] = round(time.time() - t0 - agent.usage["paused_s"], 1)
        try:
            res = _post(url, "/finish", dict(reason=reason or "turn budget used up", usage=agent.usage))
            _post(url, "/shutdown", {})
        except Exception:
            res = None
        srv.wait(timeout=120)
        if meta_p.exists():
            meta = json.loads(meta_p.read_text())
            meta["harness_settings"] = agent.settings
            meta_p.write_text(json.dumps(meta, indent=1))
    return res
