"""Replays from an episode's recorded state (states/*.npz: sim time, full qpos at 25 Hz, the wires' spring rest poses).

final_wires(run_dir) -> the wire centre lines at the end of the episode (for `pmbench verify`)
render(run_dir)      -> replay.mp4: a free viewpoint of the whole cell with the wrist camera as an inset, sim time =
                        video time
"""
from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import asdict
from pathlib import Path

import mujoco
import numpy as np

from . import __version__, tasks
from .sim import scene as S
from .sim.cell import REC_HZ, free_camera, wire_centerline


def _load(run_dir: Path):
    meta = json.loads((run_dir / "meta.json").read_text())
    task = tasks.BY_ID[meta["task"]]
    times, poses = [], []
    for path in sorted((run_dir / "states").glob("*.npz")):
        with np.load(path) as chunk:
            times.append(chunk["t"])
            poses.append(chunk["qpos"])
    if not times:
        raise ValueError("missing recorded states")
    return meta, task, np.concatenate(times), np.concatenate(poses)


def cell_spec(meta, task) -> S.CellSpec:
    """Rebuild only from the registered task and the episode seed."""
    if meta.get("version") != __version__:
        raise ValueError("Episode version differs from this benchmark")
    if meta["task"] != task.id or meta["turn_budget"] != task.turn_budget:
        raise ValueError("Episode does not match the task and action budget")
    spec = task.cell_spec(meta["seed"])
    if meta["cell"] != asdict(spec):
        raise ValueError("Episode configuration differs from the benchmark")
    return spec


def final_wires(run_dir: Path):
    """Read only the final chunk. Playback needs kinematics, without simulating the initial drop."""
    directory = Path(run_dir)
    meta = json.loads((directory / "meta.json").read_text())
    spec = cell_spec(meta, tasks.BY_ID[meta["task"]])
    model = S.build(spec)
    data = mujoco.MjData(model)
    last = max((directory / "states").glob("*.npz"), default=None)
    if last is None:
        raise ValueError("missing recorded states")
    with np.load(last) as state:
        pose = state["qpos"][-1]
        if pose.shape != data.qpos.shape or not np.isfinite(pose).all():
            raise ValueError("invalid final pose")
        data.qpos[:] = pose
    mujoco.mj_kinematics(model, data)
    return [wire_centerline(data, [model.body(f"w{w}_s{s}").id for s in range(spec.nseg)], spec.wire_seg)
            for w in range(spec.n_wires)]


def _frames(model, times, poses, fps):
    """Reuse one scene state and advance only through the recorded poses."""
    data = mujoco.MjData(model)
    t, i = times[0], 0
    while t <= times[-1] + 1e-9:
        while i + 1 < len(times) and times[i + 1] <= t:
            i += 1
        # Refresh the wrist camera and press springs as well as body poses on every level.
        data.qpos[:] = poses[i]
        mujoco.mj_fwdPosition(model, data)
        yield data
        t += 1.0 / fps


def render(run_dir: Path, fps: int = REC_HZ, w: int = 960, h: int = 720) -> Path:
    run_dir = Path(run_dir)
    if not shutil.which("ffmpeg"):
        raise RuntimeError("ffmpeg is needed to render replays")
    meta, task, times, poses = _load(run_dir)
    spec = cell_spec(meta, task)
    m = S.build(spec)
    big = mujoco.Renderer(m, height=h, width=w)
    small = mujoco.Renderer(m, height=h // 4, width=w // 4)
    cam = free_camera((0.17, 0.0, 0.06), 0.62, 200, -28)
    if spec.is_press:
        cam = free_camera((0.15, -0.07, 0.135), 0.55, 74, -26)
    out, tmp = run_dir / "replay.mp4", run_dir / "replay.tmp.mp4"
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
                           "-r", str(fps), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23",
                           "-movflags", "+faststart", str(tmp)], stdin=subprocess.PIPE)
    for d in _frames(m, times, poses, fps):
        big.update_scene(d, camera=cam)
        small.update_scene(d, camera="wrist")
        if spec.is_press:
            from .sim.contact_press import draw_return_spring
            draw_return_spring(big.scene, d)
            draw_return_spring(small.scene, d)
        frame = big.render().copy()
        inset = small.render()
        frame[8:8 + inset.shape[0], w - 8 - inset.shape[1]:w - 8] = inset
        ff.stdin.write(frame.tobytes())
    ff.stdin.close()
    ff.wait()
    big.close()
    small.close()
    if ff.returncode != 0:
        raise RuntimeError(f"ffmpeg failed ({ff.returncode})")
    tmp.replace(out)
    return out
