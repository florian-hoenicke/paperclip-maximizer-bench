"""Four-pin candidate. The forming check is a material test, not a robot episode."""

from unittest.mock import patch

import mujoco as mj
import numpy as np
import pytest

from pmbench import tasks
from pmbench.sim import four_pins as jig
from pmbench.sim import scene as S
from pmbench.sim.cell import Cell


@pytest.mark.parametrize("offset", [-1.33, 0, 1.33])
def test_raised_jig_seats_a_free_wire(offset):
    """A straight wire starts above the tips. Gravity and contacts alone should seat it."""
    from dataclasses import replace

    spec = replace(tasks.MEDIUM.cell_spec(0), n_wires=1)
    radius = spec.wire_d * 500
    x, y = jig.ORIGIN
    start = ((x - 82.5) / 1000, (y + offset) / 1000, (jig.TOP + 7.8) / 1000, 0.0)
    with patch.object(S, "wire_layout", lambda _: [start]):
        c = Cell(spec)
    try:
        p = c.wire_points(0) * 1000 - [*jig.ORIGIN, jig.TOP]
        assert np.max(np.abs(p[:, 2] - radius)) < 0.1
        assert p[0, 0] < jig.REST_X and p[-1, 0] > 2
        for x, y, pin_radius in jig.PINS:
            centre = np.interp(x, p[:, 0], p[:, 1])
            assert np.sign(y) * (y - centre) >= pin_radius + radius - 0.01
    finally:
        c.close()


@pytest.mark.parametrize("part", ["pin", "tip"])
def test_polished_wire_contact(part):
    """Check the effective contact, since equal priority would leave friction at 0.4."""
    from dataclasses import replace

    spec = replace(tasks.MEDIUM.cell_spec(0), n_wires=1)
    x, y, radius = jig.PINS[1]
    height = 0.5 if part == "pin" else 1 + jig.TAPER_HEIGHT / 2
    r = radius if part == "pin" else (radius + jig.TIP_RADIUS) / 2
    start = ((jig.ORIGIN[0] + x - 50) / 1000, (jig.ORIGIN[1] + y + r - 0.01) / 1000 + spec.wire_d / 2,
             (jig.TOP + height) / 1000, 0.0)
    with patch.object(S, "wire_layout", lambda _: [start]):
        m = S.build(spec)
    d = mj.MjData(m)
    mj.mj_forward(m, d)
    pin = m.geom(f"pinplate_{part}1")
    hits = [co for co in d.contact if pin.id in co.geom and any(m.geom(i).name.startswith("w0_g") for i in co.geom)]
    assert hits
    for co in hits:
        assert co.dim == 6
        np.testing.assert_allclose(co.friction, [0.25, 0.25, 0.005, S.WIRE_ROLLING, S.WIRE_ROLLING])
    assert m.geom("w0_g0").friction[0] == m.geom("pinplate_base0").friction[0] == 0.4
    assert m.geom("fixed_jaw_tape").priority[0] > pin.priority[0]
    assert m.geom("fixed_jaw_tape").friction[0] == 0.9
