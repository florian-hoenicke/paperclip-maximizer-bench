"""Check one public, single-repeat submission against the installed benchmark."""
from __future__ import annotations

import json
from dataclasses import asdict
from itertools import product
from pathlib import Path

from PIL import Image

from . import __version__, tasks
from .env import TOOLS
from .prompts import START_PROMPT, brief_for
from .replay import final_wires
from .report import table


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _check_events(directory, result):
    events = [json.loads(line) for line in (directory / "events.jsonl").read_text().splitlines()]
    commands = [e for e in events if e["kind"] == "cmd"]
    # Vendor CLIs may send a closing comment after the simulator has settled.
    # Only narration can follow the single end event.
    ends = [i for i, event in enumerate(events) if event["kind"] == "end"]
    _require(len(ends) == 1 and events[0]["kind"] == "start", "incomplete log")
    _require(all(event["kind"] == "say" for event in events[ends[0] + 1:]), "activity after episode end")
    _require(len(commands) == result["turns_used"] <= result["turn_budget"], "action count mismatch")
    _require(sum(e["kind"] == "physics_glitch" for e in events) == result["physics_glitches"],
             "physics glitch count mismatch")
    _require(not any(e["kind"] == "physics_glitch" and e.get("tool") == "finish" for e in events),
             "final settling failed")
    for i, e in enumerate(commands, 1):
        _require(e["turn"] == i and e["tool"] in TOOLS, f"invalid command {i}")
        if e["tool"] == "end_episode":
            _require(i == len(commands), "commands after end_episode")
            continue
        _require(not any(key.endswith("_image") and value for key, value in e.items()),
                 f"unexpected extra image at turn {i}")
        path = f"images/{i:05d}.jpg"
        _require(e.get("image") == path, f"missing {path} in event log")
        with Image.open(directory / path) as image:
            _require(image.size == (640, 480) and image.format == "JPEG", f"unexpected image format in {path}")
            image.load()


def _episode(directory, r):
    m = json.loads((directory / "meta.json").read_text())
    task = tasks.BY_ID[r["task"]]
    expected = dict(version=__version__, turn_budget=task.turn_budget,
                    observation="calibrated-wrist-v1")
    for key in ("agent", "harness", "seed", "task", "track", *expected):
        _require(m[key] == r[key] == expected.get(key, r[key]), f"inconsistent {key}")
    _require(m.get("finished") and not r.get("unranked") and not m.get("unranked"), "unfinished or unranked")
    _require(m["cell"] == asdict(task.cell_spec(r["seed"])), "different cell configuration")
    settings = m.get("harness_settings", {})
    if r["harness"] != "in-process":
        _require(settings.get("harness_version") and not settings.get("unranked"), "missing version or unranked")
        _require((directory / "brief.txt").read_text() == brief_for(task), "different brief")
        _require((directory / "prompt.txt").read_text() == START_PROMPT, "different launch prompt")
    else:
        _require(r["agent"] in ("null", "random"), "unknown in-process baseline")
    _check_events(directory, r)
    grade = task.score(final_wires(directory))
    for key in ("metric", "score", "success", "gems", "scoring_clips", "max_score"):
        _require(r[key] == grade[key], f"re-scoring mismatch for {key}")
    return (r["agent"], r["harness"], settings.get("harness_version"),
            settings.get("reasoning_effort", settings.get("effort")))


def check(root: Path):
    expected = set(product((task.id for task in tasks.LEVELS.values()), ("vision",), tasks.PUBLIC_SEEDS))
    directories = {p.parent for name in ("meta.json", "result.json") for p in root.rglob(name)}
    rows = {}
    for directory in sorted(directories):
        r = json.loads((directory / "result.json").read_text())
        key = r["task"], r["track"], r["seed"]
        _require(key in expected, f"unexpected task, track or seed {key}")
        _require(key not in rows, f"duplicate {key}")
        rows[key] = directory, r
    missing = expected - rows.keys()
    _require(not missing, f"missing {len(missing)} episodes {sorted(missing)}")
    identities = set()
    for directory, r in rows.values():
        try:
            identities.add(_episode(directory, r))
        except (ValueError, KeyError, OSError, IndexError) as exc:
            raise ValueError(f"{directory} — {exc}") from exc
    _require(len(identities) == 1, "mixed agents, harnesses, versions or reasoning settings")
    agent, harness, version, effort = identities.pop()
    fields = ("task", "track", "seed", "score", "gems", "turns_used", "physics_glitches", "ended")
    results = [r for _, r in rows.values()]
    return dict(benchmark=__version__, split="public", agent=agent, harness=harness,
                harness_version=version, effort=effort, episodes=[{k: r[k] for k in fields} for r in results],
                summary=table(results))
