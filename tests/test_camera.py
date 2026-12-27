"""Wrist-only inputs, action budget and independent scores. No model calls."""

import base64
import json
import asyncio
import subprocess
import sys
from io import BytesIO

import pytest
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from PIL import Image

from pmbench import __version__, cli, report, tasks
from pmbench.env import Episode
from pmbench import harness
from pmbench.prompts import brief_for


def test_wrist_only_runs_and_scores(monkeypatch, tmp_path):
    runs = []

    def record(agent, model, task, seed, directory):
        runs.append((task.id, seed, directory))

    monkeypatch.setattr(harness, "run_episode", record)
    args = ["run", "--agent", "codex", "--model", "test", "--seeds", "0,1", "--out", str(tmp_path)]
    cli.main(args)
    assert len({r[2] for r in runs}) == 6
    assert [r[:2] for r in runs] == [(t.id, s) for t in tasks.LEVELS.values() for s in (0, 1)]
    for track in ("both", "fixed"):
        with pytest.raises(SystemExit):
            cli.main(args + ["--track", track])
    rows = [
        dict(
            version=__version__,
            agent="test",
            harness="codex",
            task=t,
            seed=s,
            track="vision",
            metric="gem_quality",
            turn_budget=60,
            turns_used=60,
            max_score=12,
            score=0,
            gems=0,
            success=False,
        )
        for t, s, _ in runs
    ]
    assert len(report.table(rows)) == 3
    markdown = report.leaderboard_markdown(rows)
    assert "Wrist only" in markdown and "| easy | medium | hard |" in markdown
    assert all(t.id not in markdown for t in tasks.LEVELS.values())


def test_camera_briefs_and_optional_hints():
    for task in tasks.LEVELS.values():
        wrist = brief_for(task)
        assert "a new wrist camera image" in wrist
        assert ("HINT" in wrist) == (task != tasks.HARD)
    text = brief_for(tasks.MEDIUM)
    assert "central pin" in text and "better way" in text
    assert "without bending" in text and "Release the wire" in text
    assert "4. " not in text.split("HINT")[-1].split("\nTASK\n")[0]


def test_only_wrist_images_and_no_object_coordinates(tmp_path):
    task = tasks.MEDIUM
    wrist = Episode(task, 0, tmp_path)
    try:
        assert wrist.cell.m.ncam == 1 and wrist.cell.m.camera("wrist").id == 0
        for tool, args in [("look", {}), ("move_joints", {"shoulder_pan": 25}), ("move_tool", {"x_mm": 20})]:
            text, image = wrist.call(tool, args)
            assert "wire 0:" not in text and "rack" not in text
            assert Image.open(BytesIO(image)).size == (640, 480)
        assert wrist.turns == 3
        assert wrist.call("end_episode")[1] is None
        assert wrist.result["track"] == "vision"
        assert wrist.result["observation"] == "calibrated-wrist-v1"
        assert len(list((tmp_path / "images").iterdir())) == 3
    finally:
        wrist.cell.close()


def test_real_mcp_camera_delivery(tmp_path):
    """Round-trip a look and a motion through stdio, HTTP, the renderer and the event log."""
    cmd = [sys.executable, "-m", "pmbench.cli", "serve", "--task", "medium", "--seed", "0", "--run-dir", str(tmp_path)]
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True) as server:
        try:
            port = int(server.stdout.readline().split()[-1])
            url = f"http://127.0.0.1:{port}"

            async def observe():
                bridge = StdioServerParameters(
                    command=sys.executable, args=["-m", "pmbench.mcp_bridge"], env={"PMBENCH_URL": url}
                )
                async with stdio_client(bridge) as streams, ClientSession(*streams) as session:
                    await session.initialize()
                    first = await session.call_tool("look", {})
                    moved = await session.call_tool("move_joints", {"shoulder_pan": 20})
                    return [first.content, moved.content]

            results = asyncio.run(observe())
            events = [e for e in map(json.loads, (tmp_path / "events.jsonl").read_text().splitlines()) if e["kind"] == "cmd"]
            assert len(events) == 2
            for event, (text, image) in zip(events, results, strict=True):
                assert text.text == event["text"]
                data = base64.b64decode(image.data)
                assert data == (tmp_path / event["image"]).read_bytes()
                assert Image.open(BytesIO(data)).size == (640, 480)
            harness._post(url, "/shutdown", {})
            assert server.wait(timeout=30) == 0
        finally:
            if server.poll() is None:
                server.terminate()
