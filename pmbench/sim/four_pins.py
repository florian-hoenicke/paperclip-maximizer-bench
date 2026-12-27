"""Fixed pin jig. Dimensions in millimetres. No actuators or hold-downs."""

import mujoco
import numpy as np

ORIGIN = np.array([229.0, -14.0])
TOP = 10.0
HEIGHT = 1.0
# Local x, y and radius. A and B form the ends, C and D resist rotation.
PINS = ((-1.25, -1.25, 0.65), (-22.5, -2.5, 1.9), (-12.0, 1.25, 0.65), (1.25, 1.25, 0.65))
BOUNDS = (-25.0, 3.0, -5.0, 3.0)
# Raised narrow jig. A separate rest leaves the grasp and sweep areas open.
POLISHED_LAYOUT = "four_pins_polished"
POLISHED_SLIDING = 0.25  # Assumed effective steel-on-steel coefficient, pending measurement.
END_MARGIN = 0.4  # mm beyond the two small shanks
REST_X = -67.0
REST_SIZE = (4.0, 8.0)
TAPER_HEIGHT = 2.5
TIP_RADIUS = 0.12
BEVEL_RADIUS = 0.25  # mm at the high edge of the small polished tips
# Open notches at both edges leave space for the fingers to straddle the wire.
# The central pin needs support to y=1.9 mm. Deepen the opposite notch.
# Leave a 4 mm waist from y=-1.9 to +2.1, and full-width seats at both ends.
NOTCHES = ((-11.25, 10.0, 16.0, 15.8), (-11.25, -10.0, 16.0, 16.2))


def _add_rounded_end(ms, body, name, pins, join_x):
    """One fixed convex support from the waist to the rims of the two end pins."""
    angles = np.linspace(0, 2 * np.pi, 64, endpoint=False)
    ring = np.column_stack((np.cos(angles), np.sin(angles)))
    edge = [[join_x, -1.9], [join_x, 2.1]]
    for i in (0, 3):
        x, y, r = pins[i]
        edge.extend([x, y] + (r + END_MARGIN) * ring)
    verts = np.vstack([np.column_stack((edge, np.full(len(edge), z))) for z in (0, TOP)])
    # MuJoCo builds the convex hull of the supplied vertices for both views and contact.
    ms.add_mesh(name=name, uservert=(verts * 0.001).ravel().tolist())
    body.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_MESH, meshname=name,
                  rgba=[0.55, 0.57, 0.60, 1], friction=[0.4, 0.005, 0.00005])


def _pin_surface():
    # Equal priority would take the maximum with the wire's 0.4 friction.
    # Keep all six contact dimensions and the original torsional/rolling resistance.
    return dict(material="polished_pin", priority=1, condim=6, friction=[POLISHED_SLIDING, 0.005, 0.00005])


def _add_tip(ms, body, index, x, y, radius, bottom, height):
    """The polished pins taper concentrically.

    Both rings fit inside the straight shank so there is no lip to hook the clip.
    The visible mesh and the contact surface use the same vertices.
    """
    a = np.linspace(0, 2 * np.pi, 32, endpoint=False)
    ring = np.column_stack((np.cos(a), np.sin(a), np.zeros_like(a)))
    if radius < 1.0:
        # Intersect a concentric cone with a 45° plane sloping down toward the
        # feed gap. At height h below the high edge, r = BEVEL_RADIUS + slope*h
        # and h = BEVEL_RADIUS - r*outward. No shoulder projects past the shaft.
        slope = (radius - BEVEL_RADIUS) / height
        outward = np.sign(y) * ring[:, 1]
        radii = BEVEL_RADIUS * (1 + slope) / (1 + slope * outward)
        cap = ring * radii[:, None]
        cap[:, 2] = height - BEVEL_RADIUS + radii * outward
    else:
        cap = TIP_RADIUS * ring + [0, 0, height]
    points = np.vstack((radius * ring, cap))
    name = f"pinplate_tip{index}"
    ms.add_mesh(name=name, uservert=(points * 0.001).ravel().tolist())
    body.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_MESH, meshname=name,
                  pos=[x / 1000, y / 1000, bottom / 1000],
                  **_pin_surface())


def _bed_boxes(x0, x1, y0, y1, holes):
    """rectangles covering [x0,x1]x[y0,y1] minus the holes [(cx, cy, sx, sy)]"""
    xs = sorted({x0, x1} | {h[0] + d * h[2] / 2 for h in holes for d in (-1, 1) if x0 < h[0] + d * h[2] / 2 < x1})
    ys = sorted({y0, y1} | {h[1] + d * h[3] / 2 for h in holes for d in (-1, 1) if y0 < h[1] + d * h[3] / 2 < y1})
    out = []
    for i in range(len(xs) - 1):
        col = []
        for j in range(len(ys) - 1):
            cx, cy = (xs[i] + xs[i + 1]) / 2, (ys[j] + ys[j + 1]) / 2
            if any(abs(cx - h[0]) < h[2] / 2 and abs(cy - h[1]) < h[3] / 2 for h in holes):
                continue
            if col and abs(col[-1][3] - ys[j]) < 1e-12:
                col[-1][3] = ys[j + 1]
            else:
                col.append([xs[i], xs[i + 1], ys[j], ys[j + 1]])
        out += col
    return out


def add_jig(wb, origin=ORIGIN, pins=PINS, *, ms):
    body = wb.add_body(name="pinplate", pos=[*origin * 0.001, 0])
    ms.add_material(name="polished_pin", rgba=[0.54, 0.62, 0.70, 1], specular=0.9, shininess=0.85)
    shank, taper = HEIGHT, TAPER_HEIGHT
    bounds, notches, top = BOUNDS, NOTCHES, TOP
    # The loaded wire's centre of mass is beyond the end of the narrow base.
    body.add_geom(name="pinplate_rest", type=mujoco.mjtGeom.mjGEOM_BOX,
                  pos=[REST_X / 1000, 0, top / 2000],
                  size=[REST_SIZE[0] / 2000, REST_SIZE[1] / 2000, top / 2000],
                  rgba=[0.55, 0.57, 0.60, 1], friction=[0.4, 0.005, 0.00005])
    for i, (x0, x1, y0, y1) in enumerate(_bed_boxes(*bounds, notches)):
        if x1 == bounds[1]:
            _add_rounded_end(ms, body, f"pinplate_base{i}", pins, x0)
            continue
        body.add_geom(
            name=f"pinplate_base{i}",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[(x0 + x1) / 2000, (y0 + y1) / 2000, top / 2000],
            size=[(x1 - x0) / 2000, (y1 - y0) / 2000, top / 2000],
            rgba=[0.55, 0.57, 0.60, 1],
            friction=[0.4, 0.005, 0.00005],
        )
    for i, (x, y, radius) in enumerate(pins):
        body.add_geom(
            name=f"pinplate_pin{i}",
            type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            pos=[x / 1000, y / 1000, (top + shank / 2) / 1000],
            size=[radius / 1000, shank / 2000],
            **_pin_surface(),
        )
        _add_tip(ms, body, i, x, y, radius, top + shank, taper)
