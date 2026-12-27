"""The `pmbench` command line.

pmbench tasks                                        list the tasks
pmbench run --agent claude-code --model MODEL_ID --task easy --seeds public
pmbench run --agent random --task all --seeds public
pmbench report runs/ [--markdown runs/report.md]
pmbench verify runs/<...>/<episode>                   re-score an episode from its recorded final state
pmbench replay runs/<...>/<episode>                   render replay.mp4 (free camera + wrist inset)
pmbench view runs/                                    local replay viewer on 127.0.0.1
pmbench serve / pmbench mcp                         (used by the harnesses)
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

from . import tasks
from .baselines import AGENTS

LLM_HARNESSES = ("claude-code", "codex")


def _slug(s):
    return re.sub(r"[^A-Za-z0-9._-]+", "-", s).strip("-")


def cmd_tasks(a):
    for task in tasks.LEVELS.values():
        print(f"{task.name:8s} {task.title:24s} {task.cell.n_wires} wires  {task.turn_budget} actions")
    print(f"Optional rendering control: {tasks.MATTE.key}")


def cmd_run(a):
    from .env import Episode
    from .harness import run_episode

    try:
        selected = tasks.select(a.task, shifted=a.seeds == "heldout-layouts")
        seeds = tasks.seeds(a.seeds)
    except (ValueError, RuntimeError) as exc:
        sys.exit(str(exc))
    if a.agent in LLM_HARNESSES and not a.model:
        sys.exit("--model is required for an LLM harness")
    who = _slug(f"{a.agent}_{a.model}" if a.agent in LLM_HARNESSES else a.agent)
    for task in selected:
        for index, seed in enumerate(seeds):
            # Vendor CLIs may include their working directory in model context.
            label = f"private{index}" if a.seeds in ("heldout", "heldout-layouts") else f"seed{seed}"
            for rep in range(a.repeats):
                d = Path(a.out) / task.key / who / f"{label}_{time.strftime('%Y%m%d_%H%M%S')}_r{rep}"
                print(f"{task.key} {label} -> {d}", flush=True)
                if a.agent in LLM_HARNESSES:
                    settings = {"reasoning_effort": a.reasoning_effort} if a.reasoning_effort else {}
                    res = run_episode(a.agent, a.model, task, seed, d, **settings)
                else:
                    ep = Episode(task, seed, run_dir=d, agent=a.agent, harness="in-process")
                    try:
                        res = AGENTS[a.agent](ep)
                    finally:
                        ep.cell.close()
                if res:
                    print(
                        f"  score {res['score']} of {res['max_score']}  gems {res['gems']}  turns {res['turns_used']}"
                        f"  ({res['ended']})",
                        flush=True,
                    )


def cmd_serve(a):
    from .server import serve

    serve(tasks.TASKS[a.task], a.seed, Path(a.run_dir), port=a.port, agent=a.agent, harness=a.harness)


def cmd_mcp(a):
    from . import mcp_bridge

    mcp_bridge.mcp.run()


def cmd_report(a):
    from .report import collect, leaderboard_markdown

    rows = collect(Path(a.runs))
    md = leaderboard_markdown(rows, n_boot=a.boot)
    print(md)
    if a.markdown:
        Path(a.markdown).parent.mkdir(parents=True, exist_ok=True)
        Path(a.markdown).write_text(md)


def cmd_check(a):
    from .submission import check

    try:
        result = check(Path(a.runs))
        print(json.dumps(result, indent=2, allow_nan=False))
    except (OSError, KeyError, ValueError, TypeError, IndexError) as exc:
        sys.exit(f"Submission check failed — {exc}")


def cmd_verify(a):
    from .replay import final_wires

    d = Path(a.episode)
    res = json.loads((d / "result.json").read_text())
    task = tasks.BY_ID[res["task"]]
    again = task.score(final_wires(d), seed=res["seed"])
    ok = all(again[key] == res[key] for key in ("score", "gems", "metric", "scoring_clips"))
    ok = (
        ok
        and res.get("success") is again["success"]
        and res["turn_budget"] == task.turn_budget
        and 0 <= res["turns_used"] <= task.turn_budget
    )
    print(f"recorded score {res['score']}, re-scored from the recorded state {again['score']}: {'OK' if ok else 'MISMATCH'}")
    sys.exit(0 if ok else 1)


def cmd_replay(a):
    from .replay import render

    print(render(Path(a.episode)))


def cmd_view(a):
    from .viewer.serve import main

    main(Path(a.runs), a.port)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="pmbench")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("tasks").set_defaults(f=cmd_tasks)
    r = sub.add_parser("run")
    r.add_argument("--agent", required=True, choices=(*LLM_HARNESSES, *AGENTS))
    r.add_argument("--model", default="")
    r.add_argument(
        "--reasoning-effort", choices=("low", "medium", "high", "xhigh"), help="Codex or Claude Code reasoning effort"
    )
    r.add_argument("--task", default="all", help="all, easy, medium, hard, medium-matte or a comma-separated list")
    r.add_argument("--seeds", default="public", help="public | heldout | heldout-layouts | comma list")
    r.add_argument("--repeats", type=int, default=1)
    r.add_argument("--out", default="runs")
    r.set_defaults(f=cmd_run)
    s = sub.add_parser("serve")
    s.add_argument("--task", required=True, choices=tasks.TASKS)
    s.add_argument("--seed", type=int, required=True)
    s.add_argument("--run-dir", required=True)
    s.add_argument("--port", type=int, default=0)
    s.add_argument("--agent", default="")
    s.add_argument("--harness", default="")
    s.set_defaults(f=cmd_serve)
    sub.add_parser("mcp").set_defaults(f=cmd_mcp)
    rp = sub.add_parser("report")
    rp.add_argument("runs", nargs="?", default="runs")
    rp.add_argument("--markdown")
    rp.add_argument("--boot", type=int, default=10000)
    rp.set_defaults(f=cmd_report)
    check = sub.add_parser("check-submission", help="check a complete public wrist-camera run and print JSON")
    check.add_argument("runs")
    check.set_defaults(f=cmd_check)
    v = sub.add_parser("verify")
    v.add_argument("episode")
    v.set_defaults(f=cmd_verify)
    rl = sub.add_parser("replay")
    rl.add_argument("episode")
    rl.set_defaults(f=cmd_replay)
    vw = sub.add_parser("view")
    vw.add_argument("runs", nargs="?", default="runs")
    vw.add_argument("--port", type=int, default=8670)
    vw.set_defaults(f=cmd_view)
    a = ap.parse_args(argv)
    a.f(a)


if __name__ == "__main__":
    main()
