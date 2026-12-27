"""The matte experiment changes appearance alone on the four-pin jig."""
from dataclasses import replace

import numpy as np

from pmbench import tasks
from pmbench.prompts import brief_for
from pmbench.sim import scene


def test_matte_task_inherits_physics():
    original = tasks.MEDIUM
    matte = tasks.MATTE
    assert matte.id != original.id and matte.turn_budget == original.turn_budget == 60
    assert matte.cell_spec(0) == replace(original.cell_spec(0), matte=True)
    assert not original.cell_spec(0).matte
    assert brief_for(matte) == brief_for(original)


def test_matte_visual_changes_only():
    spec = tasks.MEDIUM.cell_spec(0)
    original = scene.build(spec)
    matte = scene.build(replace(spec, matte=True))
    table = matte.geom("table").id
    assert original.geom_matid[table] >= 0 and matte.geom_matid[table] == -1
    np.testing.assert_allclose(matte.geom_rgba[table], [.16, .235, .29, 1])
    np.testing.assert_allclose(matte.mat_specular, np.minimum(original.mat_specular, .22))
    np.testing.assert_allclose(matte.light_diffuse, original.light_diffuse * .67)
    np.testing.assert_allclose(matte.vis.headlight.ambient, .38)
    np.testing.assert_allclose(matte.vis.headlight.diffuse, .44)
    for key in ("cam_pos", "cam_quat", "cam_fovy", "cam_resolution", "geom_size", "geom_pos",
                "geom_friction", "geom_solimp", "geom_solref", "body_mass", "body_inertia",
                "actuator_forcerange", "qpos0", "jnt_stiffness", "dof_damping"):
        np.testing.assert_array_equal(getattr(original, key), getattr(matte, key))
