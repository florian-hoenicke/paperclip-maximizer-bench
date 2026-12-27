"""Wire material against beam theory: a cantilevered wire (first segment fixed in space) loaded at its tip.
Elastic: tip deflection ~ F L^3 / 3EI. Plastic: past the plastic moment it keeps a permanent set after unloading,
below it it springs back fully."""
import math
from dataclasses import asdict

import mujoco
import numpy as np
import pytest

from pmbench import __version__, tasks
from pmbench.prompts import brief_for
from pmbench.replay import cell_spec
from pmbench.sim import scene as S
from pmbench.sim.cell import Cell


@pytest.mark.parametrize("name", tasks.LEVELS)
def test_each_wire_has_steel_cylinder_mass(name):
    spec = tasks.LEVELS[name].cell_spec(0)
    model = S.build(spec)
    density, diameter = 7870, 0.000889
    expected = density * math.pi * (diameter / 2) ** 2 * 0.100
    for w in range(spec.n_wires):
        masses = [model.body(f"w{w}_s{i}").mass[0] for i in range(spec.nseg)]
        np.testing.assert_allclose(masses, expected / spec.nseg, rtol=1e-12)
        assert sum(masses) == pytest.approx(expected, rel=1e-12)


def test_no1_wire_material_and_replay():
    task = tasks.MEDIUM
    spec = task.cell_spec(0)
    meta = dict(version=__version__, task=task.id, seed=0, turn_budget=60, cell=asdict(spec))
    assert cell_spec(meta, task) == spec
    meta["cell"]["wire_d"] *= 2
    with pytest.raises(ValueError):
        cell_spec(meta, task)
    assert spec.wire_stiffness == S.WIRE_E * S.WIRE_I / spec.wire_seg
    c = Cell(spec)
    try:
        np.testing.assert_allclose(c.m.body_mass[c.wire_bodies].sum(axis=1), 0.00048850401, rtol=1e-7)
        assert c.m.geom("w0_g0").size[0] == pytest.approx(0.0004445)
        assert c.m.joint("w0_j1").stiffness[0] == pytest.approx(2.51414774)
        assert c.plastic_moment == pytest.approx(0.0433267144)
        assert c.yield_angle == pytest.approx(0.0172331616)
        # A joint just beyond yield should dissipate Mp times the excess angle.
        q = c.ball_adr[0]
        a = c.yield_angle + 0.01
        c.d.qpos[q:q+4] = [math.cos(a/2), 0, 0, math.sin(a/2)]
        before = c.plastic_work
        c._plastic()
        assert c.plastic_work - before == pytest.approx(c.plastic_moment * 0.01)
    finally:
        c.close()


def load_unload(F, hold_s=1.5, free_s=1.0):
    c = Cell(S.CellSpec(n_wires=1, seed=3, clamp_wire0=True))
    m, d = c.m, c.d
    m.opt.gravity[:] = 0
    m.opt.enableflags &= ~int(mujoco.mjtEnableBit.mjENBL_SLEEP)
    for g in range(m.ngeom):                      # the tip must hang free of the bin
        if m.body(m.geom_bodyid[g]).name == "bin":
            m.geom_contype[g] = 0; m.geom_conaffinity[g] = 0
    mujoco.mj_forward(m, d)
    c.settle(0.5)                                 # recover the sag from settling under gravity
    tip = c.wire_bodies[0][-1]
    P0 = c.wire_points(0)
    steps = int(hold_s / m.opt.timestep)
    for i in range(steps):
        d.xfrc_applied[tip, :3] = [0, 0, -F * min(1.0, i / (0.6 * steps))]
        c.step()
    defl = P0[-1, 2] - c.wire_points(0)[-1, 2]
    # Unload quasi-statically to measure permanent set without launching the free tip.
    for force in np.linspace(F, 0, int(0.5 / m.opt.timestep)):
        d.xfrc_applied[tip, 2] = -force
        c.step()
    c.settle(free_s)
    perm = P0[-1, 2] - c.wire_points(0)[-1, 2]
    return defl, perm


L = S.WIRE_LEN - S.WIRE_SEG
EI = S.WIRE_E * S.WIRE_I


def test_elastic_deflection_matches_beam_theory():
    F = 0.05                                       # well below first yield
    defl, perm = load_unload(F)
    theory = F * L ** 3 / (3 * EI)
    assert abs(defl - theory) / theory < 0.25
    assert abs(perm) < 0.1 * theory                # springs back


def test_plastic_set_past_the_plastic_moment():
    F = 1.5 * S.WIRE_MP / L
    defl, perm = load_unload(F)
    assert perm > 0.005                            # a permanent bend of several mm at the tip
    assert perm < defl                             # and some springback


def test_wire_explosion_is_detected():
    """a wire link thrown faster than GLITCH_WIRE_SPEED raises PhysicsGlitch (the command is then rolled back)"""
    from pmbench.sim.cell import PhysicsGlitch
    c = Cell(S.CellSpec(n_wires=1, seed=0))
    c.step(20)
    root = c.m.body(c.wire_bodies[0][0]).jntadr[0]
    c.d.qvel[c.m.jnt_dofadr[root]:c.m.jnt_dofadr[root] + 3] = [0, 0, 6.0]      # an explosion-like kick
    with pytest.raises(PhysicsGlitch):
        c.step(30)
    snap_ok = Cell(S.CellSpec(n_wires=1, seed=0))
    snap_ok.step(500)                                                           # resting wire: no false alarm
    assert np.isfinite(snap_ok.d.qpos).all()


def _pressed_cantilever(seg, drop, at=0.080):
    """Displacement-controlled bend: wire 0 clamped at its first segment, a kinematic steel ball (mocap) presses it
    `drop` down `at` from the clamp and lifts off again. Returns the permanent tip angle (deg) after release."""
    import contextlib

    @contextlib.contextmanager
    def with_ball():
        orig = mujoco.MjSpec.compile

        def comp(ms):
            b = ms.worldbody.add_body(name="ball", mocap=True, pos=[0, 0, 1])
            b.add_geom(name="ball", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.002, 0, 0],
                       solref=[S.CellSpec().contact_time, 1], solimp=list(S.CONTACT_SOLIMP))
            return orig(ms)
        mujoco.MjSpec.compile = comp
        try:
            yield
        finally:
            mujoco.MjSpec.compile = orig
    with with_ball():
        c = Cell(S.CellSpec(n_wires=1, seed=3, clamp_wire0=True, wire_seg=seg))
    m, d = c.m, c.d
    m.opt.gravity[:] = 0
    m.opt.enableflags &= ~int(mujoco.mjtEnableBit.mjENBL_SLEEP)
    for g in range(m.ngeom):
        if m.body(m.geom_bodyid[g]).name == "bin":
            m.geom_contype[g] = 0
            m.geom_conaffinity[g] = 0
    mujoco.mj_forward(m, d)
    c.settle(0.2)
    P0 = c.wire_points(0)
    u0 = (P0[-1] - P0[0]) / np.linalg.norm(P0[-1] - P0[0])
    p = P0[0] + u0 * at + [0, 0, S.WIRE_D / 2 + 0.002 + 1e-4]
    mi = m.body("ball").mocapid[0]
    for z0, z1, t in ((0, -drop, 1.5), (-drop, 0.01, 0.5)):
        n = int(t / m.opt.timestep)
        for i in range(n):
            d.mocap_pos[mi] = p + [0, 0, z0 + (z1 - z0) * (i + 1) / n]
            c.step()
    c.settle(0.5)
    P = c.wire_points(0)
    u = P[-1] - P[-2]
    return math.degrees(math.atan2(-u[2], np.hypot(u[0], u[1])))


def test_plastic_set_does_not_depend_on_the_segment_length():
    """the joint stiffness is E I / seg and a joint yields at the plastic moment: the same bend leaves the same
    permanent set at 5 and 2.5 mm segments (within the plastic hinge's position, one segment apart)"""
    for at, drop in ((0.080, 0.025), (0.060, 0.035)):
        a5, a25 = _pressed_cantilever(0.005, drop, at), _pressed_cantilever(0.0025, drop, at)
        assert a5 > 3.0
        assert abs(a5 - a25) < 2.5, (at, drop, a5, a25)


def test_speed_guard_requires_sustained_motion_on_one_wire():
    from dataclasses import replace
    from pmbench.sim.cell import PhysicsGlitch

    spec = replace(tasks.MEDIUM.cell_spec(0), n_wires=2)
    c = Cell(spec)
    dt = spec.timestep
    now = 0.0
    positions = np.zeros((2, c.nseg, 3))

    def sample(speed, wire=0):
        nonlocal now
        now += dt
        positions[wire, 0, 0] += speed * dt
        c._check_wire_speed(now, positions.reshape(-1, 3).copy())

    sample(0)
    for _ in range(7):
        sample(3.4)
    for _ in range(7):
        sample(3.4, wire=1)
    sample(0)
    for _ in range(7):
        sample(3.4, wire=1)
    with pytest.raises(PhysicsGlitch, match="wire 2 speed guard"):
        sample(3.4, wire=1)
    c.restore(c.snapshot())
    assert not c._fast_duration.any() and c._wire_prev is None
    sample(0)
    with pytest.raises(PhysicsGlitch, match="wire 1 speed guard"):
        sample(7.0)
    c.close()


def test_rolls_back_a_fast_wire_and_can_continue():
    from dataclasses import replace
    from pmbench.env import Episode

    ep = Episode(replace(tasks.MEDIUM, cell=replace(tasks.MEDIUM.cell, n_wires=1)), 0, render=False)
    c = ep.cell
    try:
        initial = c.d.qpos.copy()
        root = c.m.body(c.wire_bodies[0][0]).jntadr[0]
        c.d.qvel[c.m.jnt_dofadr[root] + 2] = 8.0
        text, _ = ep.call("wait", {"seconds": 0.01})
        assert "stability check" in text and ep.glitches == ep.turns == 1
        np.testing.assert_array_equal(c.d.qpos, initial)
        ep.call("wait", {"seconds": 0.01})
        assert ep.glitches == 1 and ep.turns == 2
    finally:
        c.close()


@pytest.mark.parametrize("task_id", tasks.LEVELS)
def test_shared_grip_and_wire(task_id):
    t = tasks.LEVELS[task_id]
    spec = t.cell_spec(0)
    assert spec.rigid_jaws and spec.grip_tape
    assert (spec.physics_revision, spec.timestep, spec.wire_seg) == (3, .00025, .0025)
    assert (spec.wire_d, spec.wire_rho, spec.wire_e, spec.wire_yield) == (.000889, 7870, 205e9, 370e6)
    prompt = brief_for(t)
    assert "0.3 mm of slightly compressible grip tape" in prompt and "0.889 mm thick" in prompt
    m = S.build(spec)
    assert m.joint("gripper").range[0] == pytest.approx(S.taped_closed_angle())
    for side in ("fixed", "moving"):
        pad = m.geom(side + "_jaw_tape")
        assert pad.size[0] * 2 == pytest.approx(.0003)
        assert pad.condim[0] == 6 and pad.friction[0] == .9
        np.testing.assert_allclose(pad.solimp, S.TAPE_SOLIMP)
        assert pad.solref[0] == pytest.approx(.001)
    assert m.nu == 6


@pytest.mark.slow
@pytest.mark.parametrize("seed", tasks.PUBLIC_SEEDS)
def test_hard_start_clears_input_bin(seed):
    cell = Cell(tasks.HARD.cell_spec(seed))
    try:
        assert cell.plastic_work == 0
        assert not any("jaw" in cell.m.geom(g).name for contact in cell.d.contact for g in contact.geom)
    finally:
        cell.close()
