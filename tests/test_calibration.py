"""Cross-check public camera rays against MuJoCo's rendered pixels."""

import re

import mujoco as mj
import numpy as np
import pytest

from pmbench.env import Episode
from pmbench import tasks


def vector(text, name):
    return np.fromstring(text.split(name + " (")[1].split(")")[0], sep=",")


def test_camera_and_gripper_in_robot_frame():
    camera = "wrist"
    ep = Episode(tasks.MEDIUM, 0, render=False)
    c = ep.cell
    try:
        width, height = c.m.cam_resolution[c.m.camera(camera).id]
        with mj.Renderer(c.m, height=int(height), width=int(width)) as renderer:
            renderer.enable_segmentation_rendering()
            for roll in (-31, -121):
                text, _ = ep.call("move_tool", dict(x_mm=200, y_mm=120, z_mm=21,
                                                    pitch_deg=90, roll_deg=roll, gripper=0, speed=0.25))
                assert "wire 0:" not in text and "rack" not in text and "640x480" in text
                view = text.split(f"{camera} camera: ")[1]
                forward, right, down = [vector(view, k) for k in ("forward", "right", "down")]
                calibration = np.array([right, down, forward])
                assert np.allclose(calibration @ calibration.T, np.eye(3), atol=2e-5)
                assert np.linalg.det(calibration) == pytest.approx(1, abs=2e-5)
                closing = vector(text, "closing axis (moving toward fixed)")
                assert closing @ vector(text, "right") < -0.99
                assert np.allclose(vector(text, "approach"), c.tool_pose()[2][:, 0], atol=1e-5)
                assert (c.d.geom("fixed_jaw_0").xpos - c.d.geom("moving_jaw_0").xpos) @ closing > 0
                angle = float(text.split("axis angle in XY ")[1].split()[0])
                assert angle == pytest.approx(1.7 if roll == -31 else 91.1, abs=1)
                focal, cx, cy = map(float, re.search(r"fx=fy=([\d.]+) px, cx=([\d.]+), cy=([\d.]+)", view).groups())
                centre = vector(view, "centre mm")
                renderer.update_scene(c.d, camera=camera)
                seg = renderer.render()
                ids = [c.m.geom(f"w5_g{i}").id for i in range(c.nseg)]
                mask = np.isin(seg[:, :, 0], ids) & (seg[:, :, 1] == mj.mjtObj.mjOBJ_GEOM)
                y, x = np.where(mask)
                assert len(x) > 100
                # Offline only. A visible wire pixel should align with its link projected from the reported pose.
                xyz = c.d.geom_xpos[seg[y, x, 0]] * 1000
                rays = (xyz - centre) @ calibration.T
                pixels = [cx, cy] + focal * rays[:, :2] / rays[:, 2:]
                offset = np.linalg.norm(pixels - np.column_stack([x, y]), axis=1)
                assert np.median(offset) < 4
    finally:
        c.close()


@pytest.mark.parametrize("level", tasks.LEVELS)
def test_replay_wrist_follows_arm(level):
    from pmbench.replay import _frames
    from pmbench.sim import scene

    model = scene.build(tasks.LEVELS[level].cell)
    poses = np.stack([model.qpos0, model.qpos0])
    poses[1, model.joint("shoulder_pan").qposadr[0]] += 0.5
    frames = _frames(model, [0, 0.04], poses, fps=25)
    positions = [data.cam_xpos[model.camera("wrist").id].copy() for data in frames]
    assert len(positions) == 2
    assert np.linalg.norm(positions[1] - positions[0]) > 0.01
