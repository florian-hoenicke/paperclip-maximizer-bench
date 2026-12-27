"""Episode server: holds one running episode so it survives agent restarts (CLI agents are re-launched with --resume,
and every launch starts a fresh MCP bridge process). Bound to 127.0.0.1 only; one request at a time on the main
thread (MuJoCo's OpenGL context stays on one thread).

    pmbench serve --task easy --seed 0 --run-dir runs/... --port 0      (prints "listening on <port>")

API (used by the MCP bridge, pmbench/mcp_bridge.py):
    POST /call    {"tool": name, "args": {...}}   -> {"text", "image", "done"}
    GET  /status                                  -> {"turns", "turn_budget", "done", "result"}
    POST /finish  {"reason", "usage"}             -> the result (ends the episode if it is still running)
    POST /say     {"who", "text"}                 -> logs the agent's narration into the run
    POST /shutdown
"""
from __future__ import annotations

import base64
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from . import tasks
from .env import Episode


def serve(task: tasks.Task, seed: int, run_dir: Path, port: int = 0, agent: str = "", harness: str = ""):
    ep = Episode(task, seed, run_dir=run_dir, agent=agent, harness=harness)

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, obj, code=200):
            b = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def _body(self):
            n = int(self.headers.get("Content-Length") or 0)
            return json.loads(self.rfile.read(n) or b"{}")

        def do_GET(self):
            if self.path == "/status":
                return self._send(dict(turns=ep.turns, turn_budget=ep.task.turn_budget, done=ep.done, result=ep.result))
            self._send(dict(error="not found"), 404)

        def do_POST(self):
            b = self._body()
            if self.path == "/call":
                text, img = ep.call(b.get("tool", ""), b.get("args") or {})
                response = dict(text=text, image=None, done=ep.done)
                if img:
                    response["image"] = base64.b64encode(img).decode()
                return self._send(response)
            if self.path == "/say":
                ep.log("say", who=b.get("who", "agent"), text=b.get("text", ""))
                return self._send(dict(ok=True))
            if self.path == "/finish":
                return self._send(ep.finish(b.get("reason", "stopped by the harness"), usage=b.get("usage")))
            if self.path == "/shutdown":
                self._send(dict(ok=True))
                raise KeyboardInterrupt
            self._send(dict(error="not found"), 404)

    httpd = HTTPServer(("127.0.0.1", port), H)
    print(f"listening on {httpd.server_address[1]}", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        if not ep.done:
            ep.finish("server stopped")
        ep.cell.close()
        httpd.server_close()
    return ep.result
