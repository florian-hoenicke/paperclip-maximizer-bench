"""Delivered Gem quality scoring."""

import math

import numpy as np
import pytest

from pmbench import cli, report, scoring, tasks
from pmbench.env import Episode
from pmbench.prompts import brief_for
from pmbench.sim import contact_press, scene


def chain(P, seg=0.005):
    """resample a polyline into straight links of `seg` (vertices on the curve), like the simulated wire"""
    d = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    s = np.arange(0, d[-1] + 1e-9, seg)
    return np.stack([np.interp(s, d, P[:, i]) for i in range(P.shape[1])], 1)


def partial(k, n=2001):
    """a wire that follows the Gem template for its first k U-turns, then goes straight"""
    T = scoring.gem_template(0.1)
    phi, L, _ = scoring.turning_profile(T, n)
    phi = phi - phi[0]
    lim = [0, math.pi, 2 * math.pi, 3 * math.pi][k]
    ph = np.minimum(phi, lim) if phi[-1] > 0 else np.maximum(phi, -lim)
    ds = L / (n - 1)
    return chain(np.stack([np.cumsum(np.cos(ph)) * ds, np.cumsum(np.sin(ph)) * ds], 1))


def test_template_length_and_size():
    T = scoring.gem_template(0.100)
    assert abs(np.linalg.norm(np.diff(T, axis=0), axis=1).sum() - 0.100) < 1e-6
    L, W = scoring.outline(T)
    assert 0.026 < L < 0.031 and 0.006 < W < 0.008


def test_template_as_wire_chain_is_a_gem():
    g = scoring.grade_wire(chain(scoring.gem_template(0.1)))
    assert g.gem and g.uturns == 3 and g.one_way and not g.crosses_itself


def test_invariances():
    P = chain(scoring.gem_template(0.1))
    a = math.radians(37)
    R = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    variants = [P @ R.T + 0.05, P[::-1], P * [1, -1]]
    base = scoring.grade_wire(P).similarity
    for V in variants:
        assert abs(scoring.grade_wire(V).similarity - base) < 0.02


def test_3d_tilted_clip_still_flat():
    P = chain(scoring.gem_template(0.1))
    P3 = np.c_[P, np.zeros(len(P))]
    a = math.radians(50)
    Rx = np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])
    g = scoring.grade_wire(P3 @ Rx.T)
    assert g.gem and g.planarity_mm < 0.01


def test_straight_wire_scores_zero():
    S = np.stack([np.linspace(0, 0.1, 21), np.zeros(21), np.zeros(21)], 1)
    g = scoring.grade_wire(S)
    assert not g.gem and not g.bent and g.uturns == 0


def test_not_flat_is_penalised():
    P = chain(scoring.gem_template(0.1))
    z = np.linspace(0, 0.012, len(P))  # a clip twisted 12 mm out of plane
    g = scoring.grade_wire(np.c_[P, z * np.sin(np.linspace(0, 6, len(P)))])
    assert not g.gem and g.planarity_mm > 2.5


def test_crossing_wire_is_not_a_gem():
    # a loop that crosses itself
    t = np.linspace(0, 1.6 * 2 * math.pi, 400)
    P = np.stack([0.012 * np.sin(t) + 0.004 * t, 0.012 * (1 - np.cos(t))], 1)
    P = P * (0.1 / np.linalg.norm(np.diff(P, axis=0), axis=1).sum())
    g = scoring.grade_wire(chain(P))
    assert g.crosses_itself and not g.gem


def test_resting_sag_is_straight():
    """a lying wire with sub-degree sag (as after settling) scores exactly 0"""
    x = np.linspace(0, 0.1, 21)
    P = np.stack([x, 0.0002 * np.sin(x / 0.1 * math.pi), np.zeros(21)], 1)
    assert scoring.grade_delivered(P, 0, 0.1)["clip_score"] == 0


def in_bin(p):
    return np.c_[p - p.mean(axis=0) + scene.OUT_BIN_CENTER, np.full(len(p), 0.004)]


def test_alignment_uses_physical_distance_and_both_ends():
    ideal = scoring.gem_template()
    p = in_bin(ideal)
    rotation, _ = np.linalg.qr(np.random.default_rng(4).normal(size=(3, 3)))
    for pose in [ideal, p, p[::-1] @ rotation, p * [-1, 1, 1] + [1, 2, 3]]:
        assert scoring.gem_alignment(pose)[0] == pytest.approx(0, abs=1e-9)
    # No scale fitting. The target's RMS radius changes by exactly 10 percent.
    rms, _, target = scoring.gem_alignment(ideal * 1.1)
    assert rms == pytest.approx(0.1 * np.sqrt(np.mean(np.sum(target**2, axis=1))))
    shifted = np.vstack((ideal[8:], ideal[-1] - [ideal[8, 0] - ideal[0, 0], 0]))
    assert scoring.gem_alignment(shifted)[0] > 1
    p[:, 2] += 0.001 * np.sin(np.linspace(0, 2 * np.pi, len(p)))
    assert scoring.gem_alignment(p)[0] > 0.1


def test_quality_reduces_points_for_an_open_loop():
    task = tasks.MEDIUM
    ideal = scoring.gem_template()
    clips, linked = [], []
    for spread in [0, 0.001, 0.002]:
        p = ideal.copy()
        p[-30:, 1] += np.linspace(0, spread, 30)
        clips.append(in_bin(p))
        linked.append(in_bin(chain(p, 0.0025)))
    result = task.score(clips)
    assert result["gems"] == 3
    points = [w["clip_score"] for w in result["wires"]]
    assert 1 == points[0] > points[1] > points[2] > 0
    assert result["score"] == pytest.approx(sum(points))
    assert 0 < task.score(linked)["score"] < 3
    for bad in (partial(0), partial(2)):
        row = task.score([in_bin(bad)])["wires"][0]
        assert row["delivered"] and not row["gem"] and row["clip_score"] == 0


def test_quality_detects_crossings_and_overlaps():
    assert scoring._crosses_or_overlaps(np.array([[0.0, 0], [1, 1], [0, 1], [1, 0]]))
    assert scoring._crosses_or_overlaps(np.array([[0.0, 0], [2, 0], [3, 0], [1, 0]]))
    p = scoring.gem_template()
    p[-1, 1] -= 0.002
    grade = scoring.grade_delivered(in_bin(p), 0, 0.1)
    assert grade["crosses_itself"] and 0 < grade["clip_score"] <= 0.8


def test_quality_ignores_outside_and_partial_delivery(monkeypatch):
    task = tasks.MEDIUM
    p = in_bin(scoring.gem_template())

    def unexpected(*args):
        pytest.fail("Outside wires should never be graded")

    monkeypatch.setattr(scoring, "grade_delivered", unexpected)
    result = task.score([p + [0.2, 0, 0], p + [0.055, 0, 0], p + [0, 0, 0.02], p - [0, 0, 0.002]])
    assert result["score"] == result["gems"] == 0 and not result["success"]
    assert all(not w["delivered"] and w["rms_mm"] is None and w["clip_score"] == 0 for w in result["wires"])


@pytest.mark.parametrize("name", tasks.LEVELS)
def test_quality_destination(name):
    task = tasks.LEVELS[name]
    p = in_bin(chain(scoring.gem_template(), task.cell.wire_seg))
    tray = p.copy()
    tray[:, :2] += (contact_press.XY + contact_press.TRAY[:2]) * 0.001 - scene.OUT_BIN_CENTER
    tray[:, 2] = 0.0475
    result = task.score([p, tray])
    press = task.cell.is_press
    assert [w["delivered"] for w in result["wires"]] == [not press, press]
    assert result["success"] and result["gems"] == 1 and 0.8 < result["score"] < 1


def test_quality_replay_and_reporting(tmp_path, capsys):
    task = tasks.MEDIUM
    ep = Episode(task, 0, run_dir=tmp_path, render=False)
    try:
        result = ep.finish("test")
        with np.load(sorted((tmp_path / "states").glob("*.npz"))[-1]) as state:
            np.testing.assert_array_equal(state["qpos"][-1], ep.cell.d.qpos)
    finally:
        ep.cell.close()
    saved = (tmp_path / "result.json").read_bytes()
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["verify", str(tmp_path)])
    assert exit_info.value.code == 0
    assert (tmp_path / "result.json").read_bytes() == saved
    assert "quality points" in report.leaderboard_markdown([result])


def test_public_template_matches_scoring_geometry():
    brief = brief_for(tasks.MEDIUM)
    template = scoring.gem_template()
    assert len(template) == 1 + sum([37, 14, 50, 18, 50, 23, 33])
    assert f"{scoring.gem_scale() * 1000:.10f} mm" in brief
    for position in template[np.cumsum([0, 37, 14, 50, 18, 50, 23, 33])]:
        x, y = position / scoring.gem_scale()
        assert f"({x:g}, {y:g})" in brief
    assert f"{scoring.ZERO_MM:g} mm or more earns zero" in brief
    assert "257 equally spaced positions" in brief and "IDEAL GEM TEMPLATE" in brief


def test_partial_credit():
    p = in_bin(scoring.gem_template())
    crossed = p.copy()
    crossed[-1, 1] -= 0.002
    wires = [p, crossed, in_bin(partial(2)), p + [0.2, 0, 0]]
    new = tasks.MEDIUM.score(wires)
    assert new["gems"] == 1
    assert new["scoring_clips"] == 2
    assert new["wires"][0]["clip_score"] == 1
    rms = scoring.gem_alignment(crossed)[0]
    assert new["wires"][1]["clip_score"] == round(0.8 * (1 - (rms / 6) ** 2), 6)
    assert new["wires"][2]["clip_score"] == new["wires"][3]["clip_score"] == 0
    assert new["wires"][3]["rms_mm"] is None
    assert new["score"] == pytest.approx(1 + new["wires"][1]["clip_score"])
    assert scoring.quality_points(1, dict(new["wires"][1], misses=["crosses itself", "outline"])) == 0
    assert [scoring.quality_points(d, new["wires"][0]) for d in (0, 2, 3, 6, 8)] == pytest.approx([1, 8 / 9, 0.75, 0, 0])
    assert scoring.quality_points(6, new["wires"][1]) == 0
    assert "6 mm or more earns zero" in brief_for(tasks.MEDIUM) and "multiply those points by 0.8" in brief_for(tasks.MEDIUM)


def test_diagnostics_and_report(tmp_path, capsys):
    task = tasks.MEDIUM
    ep = Episode(task, 0, run_dir=tmp_path, render=False)
    try:
        ep.call("look")
        ep.call("move_tool_path", {"points": [{"x_mm": 10000}, {}]})
        assert ep.motion_targets == 0
        ep.call("gripper", {"angle_deg": 8})
        duration = ep.cell.d.time - ep.action_start_s
        result = ep.finish("test")
        assert result["turns_used"] == 3 and result["motion_targets"] == 1
        assert result["action_sim_s"] == pytest.approx(duration)
        assert result["score"] == 0
    finally:
        ep.cell.close()
    runs = [result, dict(result, gems=5, scoring_clips=7, score=4, success=True)]
    (entry,) = report.table(runs)
    assert entry["strict_one"] == entry["strict_five"] == 0.5
    assert entry["mean_strict"] == 2.5 and entry["scoring_clips"] == 3.5
    assert "Motion targets" in report.leaderboard_markdown(runs)
