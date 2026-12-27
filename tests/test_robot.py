"""The public manual and fingertip readings describe only the simulated SO-101."""
import math
import re

import mujoco
import numpy as np
import pytest

from pmbench import robot, tasks
from pmbench.env import Episode
from pmbench.prompts import brief_for
from pmbench.sim import scene


def test_manual_for_each_level():
    for task in tasks.LEVELS.values():
        manual = robot.robot_manual(task.joint_speed_cap)
        assert brief_for(task).count(manual) == 1
        assert ("0.45 rad/s" in manual) == task.cell.is_press


def test_isolated_arm_matches_robot_in_cell():
    m = robot._arm()
    assert {m.body(i).name for i in range(1, m.nbody)} == set(scene.ARM_BODIES)
    assert m.ncam == 1 and m.camera(0).name == "wrist"
    assert m.njnt == m.nu == len(scene.ARM_JOINTS)
    cell = scene.build(tasks.MEDIUM.cell_spec(3))
    manual = robot.robot_manual()
    for name in scene.ARM_JOINTS:
        j = cell.joint(name)
        body = cell.body(j.bodyid[0])
        np.testing.assert_allclose(j.pos, 0)
        np.testing.assert_allclose(j.axis, [0, 0, 1])
        assert f"{name} {robot._vec(np.degrees(j.range))} {robot._vec(np.degrees(cell.actuator(name).ctrlrange))}" in manual
        for field in ("pos", "quat", "mass"):
            np.testing.assert_allclose(getattr(body, field), getattr(m.body(body.name), field))
    assert "116.00002,135.00019,63.72456" in manual
    assert "28.4*(1-cos(a))+78.4*sin(a)-0.6" in manual
    assert "5.4,6.2" in manual and "13,9" in manual
    for part, g in enumerate(robot._parts(m)):
        assert m.body(g.bodyid[0]).name in scene.ARM_BODIES
        assert m.mesh(g.dataid[0]).name in robot.mesh_page(part)


def test_so101_drive_limits():
    vendor = mujoco.MjModel.from_xml_path(str(scene.SO101))
    model = scene.build(tasks.MEDIUM.cell_spec(0))
    np.testing.assert_allclose(model.opt.gravity, vendor.opt.gravity)
    assert model.nu == vendor.nu == 6 and model.neq == 0
    for name in scene.ARM_BODIES:
        for field in ("mass", "inertia", "pos", "quat"):
            np.testing.assert_allclose(getattr(model.body(name), field), getattr(vendor.body(name), field))
    for name in scene.ARM_JOINTS:
        motor, ref = model.actuator(name), vendor.actuator(name)
        assert motor.forcelimited[0]
        for field in ("forcerange", "gainprm", "biasprm", "gear"):
            np.testing.assert_allclose(getattr(motor, field), getattr(ref, field))
        if name == "gripper":
            lower = scene.taped_closed_angle()
            np.testing.assert_allclose(model.joint(name).range, [lower, 1.7453])
            np.testing.assert_allclose(motor.ctrlrange, model.joint(name).range)
        else:
            np.testing.assert_allclose(model.joint(name).range, vendor.joint(name).range)
            np.testing.assert_allclose(motor.ctrlrange, ref.ctrlrange)


def test_aperture_and_tip_positions_across_joint_range():
    ep = Episode(tasks.MEDIUM, 0, render=False)
    c = ep.cell
    try:
        for roll in (-100, 35):
            for angle in [-13, math.degrees(scene.Q_CLOSED), -9, 0, 30, 99]:
                c.d.joint("wrist_roll").qpos[0] = math.radians(roll)
                c.d.joint("gripper").qpos[0] = math.radians(angle)
                mujoco.mj_forward(c.m, c.d)
                text = ep.readings()
                a = math.radians(angle) + 0.21
                expected = 28.4 * (1 - math.cos(a)) + 78.4 * math.sin(a) - 0.6
                actual = float(re.search(r"signed opening ([-.\d]+) mm", text)[1])
                assert actual == pytest.approx(expected, abs=0.00051)
                tool = c.d.site("jaw_tip").xpos * 1000
                body = c.d.body("gripper")
                local = body.xmat.reshape(3, 3).T
                for label, expected_z in [("fixed", -2.9), ("moving", -0.3 - 28.4*math.sin(a) + 78.4*(1-math.cos(a)))]:
                    pt = np.fromstring(text.split(label + " (")[1].split(")")[0], sep=",")
                    offset = local @ (pt - tool)
                    np.testing.assert_allclose(offset, [0.3 if label == "fixed" else expected + 0.3, 0, expected_z], atol=0.001)
    finally:
        c.close()


def test_look_exposes_only_robot_mesh_pages():
    ep = Episode(tasks.MEDIUM, 0, render=False)
    try:
        start = ep.cell.d.time
        for args in (dict(robot_part=-1), dict(robot_part=19), dict(robot_part=2, page=-1), dict(robot_part="table")):
            assert "Bad arguments" in ep.call("look", args)[0]
        text = ep.call("look", dict(robot_part=0, page=1))[0]
        assert "Robot part 0" in text and "Page 1" in text and "signed opening" in text
        assert "pinplate" not in text and "rack" not in text
        assert ep.turns == 5 and ep.cell.d.time == start
    finally:
        ep.cell.close()


def test_tape_contact_surfaces_and_aperture():
    task = tasks.MEDIUM
    brief = brief_for(task)
    assert "0.3 mm of slightly compressible grip tape" in brief
    assert "28.4*(1-cos(a))+78.4*sin(a)-0.6" in brief

    ep = Episode(task, 0, render=False)
    c = ep.cell
    try:
        for side in ("fixed", "moving"):
            pad = c.m.geom(f"{side}_jaw_0")
            strip = c.m.geom(f"{side}_jaw_tape")
            assert strip.rgba[3] == 1 and strip.bodyid[0] == pad.bodyid[0]
            assert strip.size[0] * 2 == pytest.approx(0.0003)
            np.testing.assert_allclose(strip.size[1:], pad.size[1:])
            assert strip.friction[0] == pytest.approx(0.9)
            assert pad.friction[0] == pytest.approx(0.5)
            assert strip.solimp[0] < pad.solimp[0] == strip.solimp[1]
        fixed, moving = (c.m.geom(f"{side}_jaw_tape").id for side in ("fixed", "moving"))
        # The visual mesh must stay behind the strip throughout the jaw rotation.
        strip = c.m.geom(moving)
        visual = next(g for g in robot._parts(c.m) if g.bodyid[0] == strip.bodyid[0])
        rotation = np.empty(9)
        mujoco.mju_quat2Mat(rotation, strip.quat)
        local = (robot._vertices(c.m, visual) * 0.001 - strip.pos) @ rotation.reshape(3, 3)
        assert local[:, 0].min() >= strip.size[0] - 1e-8
        lower = c.m.actuator("gripper").ctrlrange[0]
        for q in (math.radians(15), math.radians(-10), lower):
            c.d.joint("gripper").qpos[0] = q
            mujoco.mj_forward(c.m, c.d)
            gap = float(re.search(r"signed opening ([-.\d]+) mm", robot.jaw_reading(c))[1])
            a = q - scene.Q_CLOSED
            expected = 28.4 * (1 - math.cos(a)) + 78.4 * math.sin(a) - 0.6
            assert gap == pytest.approx(expected, abs=0.00051)
        assert abs(mujoco.mj_geomDistance(c.m, c.d, fixed, moving, 0.01, None)) < 1e-8
        c.d.joint("gripper").qpos[0] -= 0.0001
        mujoco.mj_forward(c.m, c.d)
        assert any(set(ct.geom) == {fixed, moving} and ct.dist < 0 for ct in c.d.contact)
    finally:
        c.close()
