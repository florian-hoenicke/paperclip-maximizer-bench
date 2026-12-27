"""Replay a scripted demonstration from a fresh simulation with the normal arm tools."""

import argparse
import json
from pathlib import Path

from pmbench import tasks
from pmbench.env import Episode
from pmbench.replay import final_wires

HERE = Path(__file__).resolve().parent


def run(example, directory):
    plan = json.loads((HERE / example / "plan.json").read_text())
    task = tasks.LEVELS[example]
    directory.mkdir(parents=True, exist_ok=False)
    ep = Episode(
        task,
        plan["seed"],
        run_dir=directory,
        track="state",
        render=False,
        agent="privileged-reference",
        harness="in-process",
    )
    try:
        for cmd in plan["commands"]:
            text, _ = ep.call(**cmd)
            print(ep.turns, cmd["tool"], ep.motion_targets, text.splitlines()[1], flush=True)
            if ep.done:
                break
        result = ep.result
    finally:
        ep.cell.close()

    if result is None or result["physics_glitches"]:
        raise SystemExit("Incomplete episode or simulator fault")
    grade = task.score(final_wires(directory))
    print(f"Score {grade['score']}/12, strict Gems {grade['gems']}")
    for key in ("score", "gems", "success", "scoring_clips"):
        if result[key] != grade[key]:
            raise SystemExit(f"Recorded pose disagrees with result for {key}")
    for key in ("turns_used", "motion_targets", "gems", "score"):
        if result[key] != plan[key]:
            raise SystemExit(f"{key} changed from {plan[key]} to {result[key]}")
    if not grade["success"]:
        raise SystemExit("No delivered clip earned points")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("example", choices=tasks.LEVELS)
    parser.add_argument("directory", type=Path, help="new recording directory")
    options = parser.parse_args()
    run(options.example, options.directory)
