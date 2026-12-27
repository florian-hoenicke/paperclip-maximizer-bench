"""Episode mechanics: turn budget, recording, verify, determinism, baselines."""
from dataclasses import replace
import json

import numpy as np
import pytest

from pmbench import tasks
from pmbench.baselines import run_null, run_random
from pmbench.env import Episode
from pmbench.replay import final_wires


def small(task):
    """Use one wire for fast tests of episode mechanics."""
    return replace(task, cell=replace(task.cell, n_wires=1))


def test_registry():
    assert list(tasks.LEVELS) == ["easy", "medium", "hard"]
    assert tasks.select("all") == [tasks.EASY, tasks.MEDIUM, tasks.HARD]
    assert tasks.select("easy,hard") == [tasks.EASY, tasks.HARD]
    assert tasks.select("medium-matte") == [tasks.MATTE]
    assert len(tasks.TASKS) == len(tasks.BY_ID)
    for task in tasks.LEVELS.values():
        assert task.turn_budget == 60 and task.max_score == task.cell.n_wires == 12
        assert tasks.BY_ID[task.id] is task
    with pytest.raises(ValueError):
        tasks.select("easy,unknown")


def test_turn_budget_and_header(tmp_path):
    t = small(tasks.HARD)
    t = replace(t, turn_budget=3)
    ep = Episode(t, 0, run_dir=tmp_path)
    txt, img = ep.call("look", {})
    assert txt.startswith("[turn 1 of 3: 2 left]") and img[:2] == b"\xff\xd8"
    ep.call("move_tool", dict(x_mm=215, y_mm=0, z_mm=60, pitch_deg=90))
    txt, _ = ep.call("gripper", dict(angle_deg=0))
    assert "last turn" in txt and ep.done
    txt, img = ep.call("look", {})
    assert "episode is over" in txt and img is None and ep.turns == 3
    res = json.loads((tmp_path / "result.json").read_text())
    assert res["turns_used"] == 3 and res["score"] == 0.0 and res["ended"] == "turn budget used up"


def test_unknown_tool_is_free(tmp_path):
    ep = Episode(small(tasks.HARD), 0, render=False)
    txt, _ = ep.call("fly", {})
    assert "Unknown tool" in txt and ep.turns == 0


def test_bad_arguments_cost_a_turn_but_move_nothing():
    ep = Episode(small(tasks.HARD), 0, render=False)
    q0 = ep.cell.joints()
    txt, _ = ep.call("move_tool", dict(x_mm=200))
    assert "Bad arguments" in txt and ep.turns == 1
    assert np.allclose(ep.cell.joints(), q0, atol=1e-2)


def test_offline_state_label_does_not_leak_wires():
    ep = Episode(small(tasks.HARD), 0, track="state", render=False)
    txt, _ = ep.call("look", {})
    assert "wire 0:" not in txt and "jaw tip" in txt
    ep2 = Episode(small(tasks.HARD), 0, track="vision", render=False)
    assert "wire 0:" not in ep2.call("look", {})[0]


def test_seeds_differ_and_are_deterministic():
    a = Episode(small(tasks.HARD), 0, render=False).cell.wire_points(0)
    b = Episode(small(tasks.HARD), 0, render=False).cell.wire_points(0)
    c = Episode(small(tasks.HARD), 1, render=False).cell.wire_points(0)
    assert np.allclose(a, b) and not np.allclose(a, c, atol=1e-3)


def test_null_agent_and_verify(tmp_path):
    ep = Episode(tasks.HARD, 2, run_dir=tmp_path, agent="null")
    res = run_null(ep)
    assert res["score"] == 0.0 and res["turns_used"] == 1
    again = tasks.HARD.score(final_wires(tmp_path))
    assert abs(again["score"] - res["score"]) < 1e-3


@pytest.mark.slow
def test_random_agent_runs_full_budget(tmp_path):
    t = small(tasks.HARD)
    res = run_random(Episode(t, 0, run_dir=tmp_path, render=False))
    assert res["turns_used"] == 60 and 0.0 <= res["score"] <= 1.0


def test_move_tool_with_large_roll_change_lands_on_target():
    """IK must solve the position with the new wrist roll (the jaw tip is off the roll axis)"""
    import re
    from pmbench.env import Episode
    ep = Episode(small(tasks.HARD), 0, render=False)
    ep.call("move_tool", dict(x_mm=210, y_mm=0, z_mm=60, pitch_deg=90, roll_deg=0))
    txt, _ = ep.call("move_tool", dict(x_mm=210, y_mm=20, z_mm=60, pitch_deg=90, roll_deg=90))
    x, y, z = map(float, re.search(r"x (-?[\d.]+), y (-?[\d.]+), z (-?[\d.]+)", txt).groups())
    assert "NOT REACHABLE" not in txt
    assert abs(x - 210) < 2 and abs(y - 20) < 2 and abs(z - 60) < 2


def test_straight_wire_in_output_bin_scores_nothing():
    """delivery alone earns nothing: a straight wire in the output bin scores 0"""
    from pmbench.sim import scene as S
    import numpy as np
    t = small(tasks.MEDIUM)
    x = np.linspace(-0.05, 0.05, 21)
    straight = np.c_[x + S.OUT_BIN_CENTER[0], np.full(21, S.OUT_BIN_CENTER[1]), np.full(21, S.BIN_FLOOR + 0.0005)]
    r = t.score([straight])
    assert r["score"] == 0.0 and r["wires"][0]["delivered"]


def test_brief_matches_equipment():
    from pmbench.prompts import brief_for
    bare, form, jig = (brief_for(i) for i in (tasks.HARD, tasks.EASY, tasks.MEDIUM))
    for b in (bare, form, jig):
        assert "{" not in b and "}" not in b
    assert "input bin" in bare and "HINT" not in bare and "WIRE RACK" not in bare
    assert "WIRE RACK" in form and "WIRE RACK" in jig and "PIN PLATE" in jig and "PIN PLATE" not in form
    assert "output tray" in form and "OUTPUT BIN" in jig and "OUTPUT BIN" in bare


@pytest.mark.parametrize("task_id", tasks.LEVELS)
def test_replay_only_accepts_current_protocol(task_id):
    from dataclasses import asdict
    from pmbench import __version__, report
    from pmbench.replay import cell_spec
    task = tasks.LEVELS[task_id]
    spec = task.cell_spec(1)
    meta = dict(task=task.id, version=__version__, seed=1, turn_budget=60,
                metric=tasks.METRIC, cell=asdict(spec))
    assert cell_spec(meta, task) == spec
    for mismatch in [dict(turn_budget=59), dict(version="unsupported")]:
        with pytest.raises(ValueError):
            cell_spec({**meta, **mismatch}, task)
        with pytest.raises(ValueError):
            report.table([{**meta, **mismatch}])


def test_settling_fault_is_counted(monkeypatch):
    from pmbench.sim.cell import PhysicsGlitch

    def fail(seconds):
        raise PhysicsGlitch("settling failed")

    ep = Episode(small(tasks.MEDIUM), 0, render=False)
    try:
        monkeypatch.setattr(ep.cell, "settle", fail)
        assert ep.finish("test")["physics_glitches"] == 1
    finally:
        ep.cell.close()
