"""Test the layout transfer split with synthetic seeds only."""
import numpy as np
import pytest

from pmbench import tasks
from pmbench.prompts import brief_for
from pmbench.sim import scene
from pmbench.sim.contact_press import DECK, TRAY, XY


def test_private_seeds(monkeypatch):
    monkeypatch.delenv("PMBENCH_HELDOUT_SEEDS", raising=False)
    with pytest.raises(RuntimeError):
        tasks.seeds("heldout-layouts")
    for seeds in ("0,888", "555,555", "-1"):
        monkeypatch.setenv("PMBENCH_HELDOUT_SEEDS", seeds)
        with pytest.raises(ValueError):
            tasks.seeds("heldout-layouts")
    monkeypatch.setenv("PMBENCH_HELDOUT_SEEDS", "555,888")
    assert tasks.seeds("heldout-layouts") == [555, 888]
    assert tasks.seeds("public") == list(range(5))


@pytest.mark.parametrize("tid", tasks.LEVELS)
def test_layout_and_destination_move_together(tid):
    normal = tasks.LEVELS[tid]
    shifted = tasks.SHIFTED[tid]
    assert brief_for(normal) == brief_for(shifted)
    seed = 555
    a, b = normal.cell_spec(seed), shifted.cell_spec(seed)
    assert not a.shifted and b.shifted and b == shifted.cell_spec(seed)
    offsets = scene.layout_offsets(seed)
    assert all(not np.array_equal(v, scene.layout_offsets(seed + 1)[k]) for k, v in offsets.items())
    baseline, moved = scene.build(a), scene.build(b)
    for name, group in (("base", None), ("rack", "feed"), ("bin", "feed"), ("out_bin", "bin"),
                        ("press", "fixture"), ("pinplate", "fixture"),
                        *((f"w{i}_s0", "feed") for i in range(12))):
        try:
            pos = baseline.body(name).pos
        except KeyError:
            continue
        assert np.allclose(moved.body(name).pos, pos + (offsets[group] if group else 0))
    press = a.is_press
    delta = offsets["fixture" if press else "bin"]
    # A strand 1 mm inside the displaced wall lies beyond the original wall.
    if press:
        centre = np.r_[XY + TRAY[:2], DECK] / 1000
        edge = .030
    else:
        centre = np.r_[scene.OUT_BIN_CENTER, .008]
        edge = .059
    centre[0] += np.sign(delta[0]) * edge
    points = centre + delta + np.array([[0, -.005, 0], [0, .005, 0]])
    assert not normal.score([points])["wires"][0]["delivered"]
    assert shifted.score([points], seed=seed)["wires"][0]["delivered"]
    with pytest.raises(ValueError, match="seed"):
        shifted.score([points])


@pytest.mark.parametrize("levels", ["all", "easy,hard"])
def test_layout_cli_uses_separate_task_ids(monkeypatch, tmp_path, levels):
    from pmbench import cli
    from pmbench import harness

    calls = []

    def record(agent, model, task, seed, directory):
        assert directory.name.startswith("private")
        assert not directory.name.startswith(f"seed{seed}_")
        assert "PMBENCH_HELDOUT_SEEDS" not in harness._agent_env()
        calls.append((task.id, seed))

    monkeypatch.setattr(harness, "run_episode", record)
    monkeypatch.setenv("PMBENCH_HELDOUT_SEEDS", "555,888")
    cli.main(["run", "--agent", "codex", "--model", "test", "--task", levels,
              "--seeds", "heldout-layouts", "--out", str(tmp_path)])
    assert calls == [(task.id, seed)
                     for task in tasks.select(levels, shifted=True) for seed in (555, 888)]
