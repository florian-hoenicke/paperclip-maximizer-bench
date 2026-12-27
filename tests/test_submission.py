"""Public submission checks, including cases that a free-form report would pool."""
import json
from dataclasses import asdict
from itertools import product

import numpy as np
import pytest
from PIL import Image

from pmbench import __version__, submission, tasks


@pytest.fixture
def public_run(tmp_path, monkeypatch):
    # Only stub the physics reconstruction. The grader, log and metadata checks run normally.
    monkeypatch.setattr(submission, "final_wires", lambda _: [np.zeros((41, 3)) for _ in range(12)])
    for task, seed in product(tasks.LEVELS.values(), tasks.PUBLIC_SEEDS):
        tid = task.id
        d = tmp_path / tid / str(seed)
        d.mkdir(parents=True)
        common = dict(agent="null", harness="in-process", version=__version__, seed=seed, task=tid,
                      turn_budget=60, track="vision", observation="calibrated-wrist-v1")
        m = dict(common, cell=asdict(task.cell_spec(seed)), finished="done")
        r = dict(common, score=0., max_score=12., gems=0, scoring_clips=0, metric="gem_quality",
                 success=False, turns_used=1, ended="agent ended the episode", physics_glitches=0)
        (d / "meta.json").write_text(json.dumps(m))
        (d / "result.json").write_text(json.dumps(r))
        (d / "events.jsonl").write_text('{"kind":"start"}\n{"kind":"cmd","tool":"end_episode","turn":1}\n{"kind":"end"}\n')
    return tmp_path


def test_complete_public_run(public_run):
    result = submission.check(public_run)
    assert len(result["episodes"]) == 15
    assert [t["n"] for t in result["summary"]] == [5, 5, 5]
    json.dumps(result, allow_nan=False)
    (public_run / "duplicate").mkdir()
    (public_run / "duplicate/result.json").write_bytes(next(public_run.rglob("result.json")).read_bytes())
    with pytest.raises(ValueError, match="duplicate"):
        submission.check(public_run)


@pytest.mark.parametrize("field,value", [
    ("version", "0.0.1"), ("track", "state"), ("task", "unknown-task"),
    ("score", 0.5), ("gems", 3), ("unranked", True), ("turns_used", 2), ("turn_budget", 59),
])
def test_bad_result(public_run, field, value):
    f = next(public_run.rglob("result.json"))
    r = json.loads(f.read_text())
    r[field] = value
    f.write_text(json.dumps(r))
    with pytest.raises(ValueError):
        submission.check(public_run)


def test_wrong_camera(tmp_path):
    events = [dict(kind="start"), dict(kind="cmd", turn=1, tool="look", image="images/00001.jpg"),
              dict(kind="end")]
    r = dict(turns_used=1, turn_budget=60, track="vision", physics_glitches=0)
    events[1]["second_image"] = "extra.jpg"
    (tmp_path / "events.jsonl").write_text("\n".join(map(json.dumps, events)))
    with pytest.raises(ValueError, match="unexpected extra image"):
        submission._check_events(tmp_path, r)
    del events[1]["second_image"]
    (tmp_path / "events.jsonl").write_text("\n".join(map(json.dumps, events)))
    (tmp_path / "images").mkdir()
    for size in [(320, 240), (640, 480)]:
        Image.new("RGB", size).save(tmp_path / events[1]["image"])
        if size[0] == 320:
            with pytest.raises(ValueError, match="image format"):
                submission._check_events(tmp_path, r)
        else:
            submission._check_events(tmp_path, r)


def test_missing_episode(public_run):
    episode = next(public_run.rglob("result.json")).parent
    episode.rename(public_run.parent / (public_run.name + "-held-out"))
    with pytest.raises(ValueError, match="missing 1 episodes"):
        submission.check(public_run)


def test_closing_comment_after_end(public_run):
    log = next(public_run.rglob("events.jsonl"))
    initial = log.read_text()
    comment = '{"kind":"say","who":"agent","text":"Finished."}\n'
    log.write_text(initial + comment)
    submission.check(public_run)
    for extra in ('{"kind":"cmd","tool":"look"}', '{"kind":"physics_glitch"}', '{"kind":"end"}'):
        log.write_text(initial + comment + extra + "\n")
        with pytest.raises(ValueError, match="activity after episode end|incomplete log"):
            submission.check(public_run)
    log.write_text(initial.removesuffix('{"kind":"end"}\n') + comment)
    with pytest.raises(ValueError, match="incomplete log"):
        submission.check(public_run)
