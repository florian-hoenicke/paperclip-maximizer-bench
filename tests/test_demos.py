"""Validate all three demonstration plans and their saved final centre lines."""

import json
import math
from pathlib import Path

import numpy as np
import pytest

from pmbench import tasks

DEMOS = Path(__file__).resolve().parents[1] / "demos"


@pytest.mark.parametrize("level", tasks.LEVELS)
def test_plan(level):
    task = tasks.LEVELS[level]
    plan = json.loads((DEMOS / level / "plan.json").read_text())
    assert plan["seed"] == 0
    calls = plan["commands"]
    assert len(calls) == plan["turns_used"] <= task.turn_budget
    assert calls[-1] == {"tool": "end_episode", "args": {}}
    count = 0
    for call in calls[:-1]:
        assert call["tool"] in ("move_tool", "move_tool_path")
        args = call["args"]
        points = args["points"] if call["tool"] == "move_tool_path" else [args]
        assert 1 <= len(points) <= 20
        for point in points:
            assert point.keys() <= {"x_mm", "y_mm", "z_mm", "pitch_deg", "roll_deg", "gripper", "speed"}
            assert all(math.isfinite(v) for v in point.values())
        count += len(points)
    assert count == plan["motion_targets"]


@pytest.mark.parametrize("level,wire,score", [("easy", 2, 0.653899), ("medium", 6, 0.728496), ("hard", 11, 0.708148)])
def test_settled_geometry(level, wire, score):
    directory = DEMOS / level
    plan = json.loads((directory / "plan.json").read_text())
    wires = np.array(json.loads((directory / "settled.json").read_text()))
    assert wires.shape == (12, 41, 3) and np.isfinite(wires).all()
    grade = tasks.LEVELS[level].score(wires)
    assert grade["success"] and grade["scoring_clips"] == 1
    assert grade["score"] == plan["score"] == score
    assert grade["gems"] == plan["gems"] == int(level != "hard")
    assert [w["wire"] for w in grade["wires"] if w["delivered"]] == [wire]
    clip = grade["wires"][wire]
    assert clip["uturns"] == 3 and clip["one_way"]
    if level == "hard":
        assert clip["crosses_itself"] and clip["misses"] == ["crosses itself"]
