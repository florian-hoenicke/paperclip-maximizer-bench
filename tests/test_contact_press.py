"""The press is driven through contacts and returns under spring tension."""
from pmbench import tasks
import numpy as np
import pytest

from pmbench.sim.cell import Cell


def remove_first_teeth(m):
    """Disable the first tooth surfaces while retaining the same inertia and hinge."""
    for g in range(m.ngeom):
        if m.geom(g).name.startswith("gear0_"):
            m.geom_contype[g] = m.geom_conaffinity[g] = 0
            m.geom_rgba[g, 3] = 0


@pytest.mark.parametrize("broken", [False, True])
def test_first_gear_needs_teeth(broken):
    c = Cell(tasks.EASY.cell_spec(0))
    try:
        assert c.m.neq == 0 and c.m.nu == 6
        if broken:
            remove_first_teeth(c.m)
        # Apply force only to the same sprung plunger that the real jaw touches.
        plunger = int(c.m.body("plunger").id)
        for k in range(1600):
            q = c.d.joint("slide").qpos[0] + c.d.joint("buffer").qpos[0]
            c.d.xfrc_applied[plunger, 0] = np.clip(6000 * (min(k * 0.000025, 0.042) - q), 0, 21)
            c.step()
            if c.d.joint("slide").qpos[0] > 0.032:
                break
        assert c.d.joint("slide").qpos[0] > 0.030
        angle = abs(c.d.joint("turn0").qpos[0])
        if broken:
            assert angle < 0.001
        else:
            assert angle > 1
    finally:
        c.close()


@pytest.mark.parametrize("with_spring", [True, False])
def test_passive_return(with_spring):
    """Two unloaded strokes, no pose edits. Counterfactual removes only the main spring."""
    import mujoco as mj
    from pmbench.sim import contact_press, scene

    spec = mj.MjSpec()
    spec.compiler.degree = False
    spec.option.timestep = 0.00025
    spec.option.integrator = mj.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.cone = mj.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = 10
    contact_press.add(spec, spec.worldbody)
    contact_time = scene.CellSpec(timestep=spec.option.timestep).contact_time
    for geom in spec.geoms:
        geom.solref = [contact_time, 1.0]
        geom.solimp = list(scene.CONTACT_SOLIMP)
    m = spec.compile()
    assert m.nu == m.neq == 0
    d = mj.MjData(m)
    if not with_spring:
        m.jnt_stiffness[m.joint("slide").id] = 0
    push = m.body("plunger").id
    slide, buffer = d.joint("slide"), d.joint("buffer")
    for _ in range(2):
        for k in range(8400):
            target = min(k * 0.000025, 0.197)
            error = target - slide.qpos[0] - buffer.qpos[0]
            d.xfrc_applied[push, 0] = min(25, max(0, 8000 * error))
            mj.mj_step(m, d)
        assert slide.qpos[0] == pytest.approx(0.195, abs=1e-5)
        assert d.joint("lift").qpos[0] > 0.74
        assert min(abs(d.joint(f"turn{i}").qpos[0]) for i in range(3)) > 3.2
        d.xfrc_applied[push, 0] = 0
        mj.mj_step(m, d, nstep=8500)
        if not with_spring:
            assert slide.qpos[0] > 0.18
            return
        for name in ("slide", "buffer", "pins", "drop", "raise0", "raise1", "raise2"):
            assert abs(d.joint(name).qpos[0]) < 0.00005, name
        for name in ("turn0", "turn1", "turn2", "lift"):
            assert abs(d.joint(name).qpos[0]) < 0.001, name
