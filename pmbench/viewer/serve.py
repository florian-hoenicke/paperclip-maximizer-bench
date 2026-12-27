"""Local replay viewer: `pmbench view runs/` -> http://127.0.0.1:8670 (localhost only).

Lists every recorded episode with its score; an episode page shows the replay video (rendered on demand), the
timeline of the agent's narration and commands with the camera images it saw at each step, and every wire's grade.
"""
from __future__ import annotations

import json
import mimetypes
import threading
import urllib.parse
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .. import __version__, tasks

HERE = Path(__file__).resolve().parent


def main(runs: Path, port: int = 8670):
    runs = Path(runs).resolve()
    rendering = set()
    lock = threading.Lock()

    def episodes():
        out = []
        for p in sorted(runs.rglob("meta.json")):
            d = p.parent
            m = json.loads(p.read_text())
            if m.get("track") not in ("vision", "state"):
                continue
            try:
                task = tasks.BY_ID[m["task"]]
            except KeyError:
                continue
            if m.get("version") != __version__ or m.get("turn_budget") != task.turn_budget:
                continue
            r = json.loads((d / "result.json").read_text()) if (d / "result.json").exists() else {}
            out.append(dict(id=str(d.relative_to(runs)), task=task.key, seed=m.get("seed"), agent=m.get("agent"),
                            harness=m.get("harness"), track=m.get("track"), started=m.get("started"),
                            score=r.get("score"), max_score=r.get("max_score"), gems=r.get("gems"),
                            turns=r.get("turns_used"), budget=m.get("turn_budget"), ended=r.get("ended"),
                            video=(d / "replay.mp4").exists()))
        return sorted(out, key=lambda e: e["started"] or "", reverse=True)

    class H(SimpleHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _json(self, obj, code=200):
            b = json.dumps(obj).encode()
            self.send_response(code); self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)

        def _file(self, p: Path):
            if not p.is_file():
                self.send_error(404); return
            data = p.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", mimetypes.guess_type(p.name)[0] or "application/octet-stream")
            self.send_header("Content-Length", str(len(data))); self.end_headers(); self.wfile.write(data)

        def do_GET(self):
            u = urllib.parse.urlparse(self.path)
            q = urllib.parse.parse_qs(u.query)
            if u.path in ("/", "/index.html"):
                return self._file(HERE / "index.html")
            if u.path == "/api/episodes":
                return self._json(episodes())
            if u.path == "/api/episode":
                d = (runs / q["id"][0]).resolve()
                if runs not in d.parents:
                    return self.send_error(403)
                ev = [json.loads(ln) for ln in (d / "events.jsonl").read_text().splitlines()] if (d / "events.jsonl").exists() else []
                res = json.loads((d / "result.json").read_text()) if (d / "result.json").exists() else None
                if res:
                    res.pop("final_wires_mm", None)
                    res["task"] = tasks.BY_ID[res["task"]].key
                return self._json(dict(meta=json.loads((d / "meta.json").read_text()), events=ev, result=res,
                                        video=(d / "replay.mp4").exists(), rendering=str(d) in rendering))
            if u.path == "/api/render":
                d = (runs / q["id"][0]).resolve()
                if runs not in d.parents:
                    return self.send_error(403)
                with lock:
                    if str(d) not in rendering and not (d / "replay.mp4").exists():
                        rendering.add(str(d))

                        def job():
                            from ..replay import render
                            try:
                                render(d)
                            finally:
                                rendering.discard(str(d))
                        threading.Thread(target=job, daemon=True).start()
                return self._json(dict(ok=True))
            if u.path.startswith("/runs/"):
                p = (runs / urllib.parse.unquote(u.path[len("/runs/"):])).resolve()
                if runs not in p.parents:
                    return self.send_error(403)
                return self._file(p)
            self.send_error(404)

    srv = ThreadingHTTPServer(("127.0.0.1", port), H)
    print(f"Paperclip Maximizer Bench viewer: http://127.0.0.1:{port}/  ({runs})", flush=True)
    srv.serve_forever()
