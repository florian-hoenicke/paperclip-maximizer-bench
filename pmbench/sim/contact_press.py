"""One sliding carriage carrying racks and cam ramps. All drive forces come from contacts."""

import math
import numpy as np
import mujoco as mj
from .four_pins import PINS

XY = np.array([226.5, -41.0])
# axis xy in mm, orbit, initial and final angles (deg)
SWEEPS = (
    (-1.25, -1.25, 9.5, 31, -164),
    (-22.5, -2.5, 10, 145, 336),
    (-1.25, -1.25, 10.5, -68, 147),
)
CLIP = [1.0, 0.112, 0.018, 1.0]
NAVY = [0.065, 0.16, 0.22, 1.0]
STEEL = [0.54, 0.65, 0.71, 1.0]
BRASS = [0.86, 0.51, 0.15, 1.0]
CLEAR = [0.60, 0.84, 0.93, 0.14]

DECK = 52.0
TRAY = (-11, 47, -6)
TRAY_SIZE = (66, 35, 2)


def in_tray(points):
    """Released wire entirely inside the tray walls, above its floor and below its lip."""
    x, y, z = np.asarray(points).T * 1000
    cx, cy = XY + TRAY[:2]
    floor = DECK + TRAY[2] + TRAY_SIZE[2] / 2
    return bool(np.all(np.abs(x - cx) <= 31) and np.all((y >= cy - 17.5) & (y <= cy + 16))
                and np.all((z >= floor) & (z <= DECK + 3)))


STROKE = 195.0
TEAL = [0.02, 0.6, 0.54, 1]
ORANGE = [1, 0.27, 0.035, 1]
# Pinion teeth, module (mm), number of rack teeth, handle position at first pitch crossing, wheel z
GEARS = ((32, 0.77, 14, 18, -34), (35, 0.76, 15, 72, -24), (29, 0.82, 14, 126, -14))
M = 0.001
axis = mj.mjtJoint
shape = mj.mjtGeom
stop = dict(limited=True, solref_limit=[0.00075, 1.0], solimp_limit=[0.999, 0.9999, 0.0001, 0.5, 2])
detail = dict(contype=0, conaffinity=0, mass=0)
tool = dict(contype=4, conaffinity=1, friction=[0.4, 0.005, 0.0001])


def mesh(ms, name, points, depth):
    vs = [[x * M, y * M, z * M] for z in (-depth / 2, depth / 2) for x, y in points]
    ms.add_mesh(name=name, uservert=np.array(vs).ravel().tolist())


def rot(a):
    return [math.cos(a / 2), 0, 0, math.sin(a / 2)]


def teeth(ms, i, n, mod):
    # Involute flanks of a spur gear, convex hull of each individual tooth.
    pa = math.radians(22)
    r = mod * n / 2
    base = r * math.cos(pa)
    pts = []
    for rad in np.linspace(r - 1.23 * mod, r + mod, 7):
        a = math.acos(min(1, base / rad))
        half = math.pi / (2 * n) + math.tan(pa) - pa - (math.tan(a) - a) - 0.015 / r
        pts.extend([[rad * math.cos(half), sign * rad * math.sin(half)] for sign in (-1, 1)])
    mesh(ms, f"flank{i}", pts, 3.2)
    mesh(
        ms,
        f"bar{i}",
        [(side * (math.pi * mod / 4 - y * math.tan(pa) - 0.015), y) for side in (-1, 1) for y in (-1.25 * mod, mod)],
        3.8,
    )


def draw_return_spring(scene, d):
    """Draw the lumped slide spring between the fixed and moving brackets."""
    fixed, moving = (d.geom(n).xpos for n in ("spring_anchor", "spring_hook"))
    phase = np.linspace(0, 32 * math.tau, 385)
    points = np.linspace(fixed, moving, len(phase))
    points[:, 1] += 0.005 * np.sin(phase)
    points[:, 2] += 0.005 * np.cos(phase)
    kind = shape.mjGEOM_CAPSULE
    color = np.array([0.95, 0.58, 0.16, 1], dtype=np.float32)
    for start, end in zip(points, points[1:]):
        geom = scene.geoms[scene.ngeom]
        mj.mjv_initGeom(geom, kind, np.zeros(3), start, np.eye(3).ravel(), color)
        mj.mjv_connector(geom, kind, 0.00072, start, end)
        scene.ngeom += 1


def add(ms, wb):
    frame = wb.add_body(name="press", pos=[*XY * M, DECK * M])

    def box(b, name, p, size, color, **kw):
        return b.add_geom(
            name=name, type=shape.mjGEOM_BOX, pos=np.array(p) * M, size=np.array(size) * M / 2, rgba=color, **kw
        )

    def disk(b, name, p, r, h, color, **kw):
        return b.add_geom(
            name=name, type=shape.mjGEOM_CYLINDER, pos=np.array(p) * M, size=[r * M, h * M / 2], rgba=color, **kw
        )

    def body(name, xyz):
        part = frame.add_body(name=name, pos=np.array(xyz) * M)
        # Keep loaded followers awake even during a long hold at the stop.
        part.sleep = mj.mjtSleepPolicy.mjSLEEP_NEVER
        return part

    def layer(i):
        bit = 8 << i
        return dict(contype=bit, conaffinity=bit, condim=3, friction=[0.02, 0.0001, 0.00001])

    box(frame, "cover", [-32.5, -14, -1], [126, 87, 2], CLEAR, **tool)
    box(frame, "base", [-32.5, -18, -51], [152, 105, 2], NAVY, **detail)
    box(frame, "tray", TRAY, TRAY_SIZE, STEEL, **tool)
    box(frame, "tray_lip", [-11, 64, -1], [66, 2, 8], NAVY, **tool)
    box(frame, "tray_step", [-11, 28.5, -3.5], [66, 2, 3], NAVY, **tool)
    for side in (-1, 1):
        box(frame, f"tray_side{side}", [-11 + 32 * side, 47, -1], [2, 35, 8], NAVY, **tool)
    h = body("handle", [0, 0, 0])
    # Linear extension spring with initial tension 1.26 N at the home stop.
    # The negative reference encodes preload, outside the physical travel.
    box(frame, "spring_anchor", [-157, -97, -39], [4, 16, 13], NAVY, **detail)
    box(h, "spring_hook", [-101, -97, -39], [4, 16, 13], NAVY, **detail)
    box(h, "spring_arm", [-101, -87, -43], [4, 11, 5], STEEL, **detail)
    h.add_joint(
        name="slide",
        type=axis.mjJNT_SLIDE,
        axis=[1, 0, 0],
        range=[0, STROKE * M],
        armature=0.05,
        damping=7,
        frictionloss=0.08,
        stiffness=3,
        springref=-0.42,
        **stop,
    )
    # The arm bears on a sprung plunger. At the end stop it can keep moving
    # without trapping the jaw between two very stiff contact surfaces.
    grip = h.add_body(name="plunger")
    grip.add_joint(
        name="buffer", type=axis.mjJNT_SLIDE, axis=[1, 0, 0], range=[-0.014, 0.014], stiffness=4200, damping=20, **stop
    )
    # Wider towards -y and higher to intercept the arc of a joint-space move.
    # Specify the low-friction interface for this one face only. The default
    # contact mixing rule otherwise selects the rubber jaw's coefficient.
    x = -117.5
    face = dict(tool, priority=1, condim=3, friction=[0.08, 0.0001, 0.00001])
    box(grip, "grip", [x, -98, 53], [8, 40, 78], ORANGE, mass=0.031, **face)
    box(grip, "stem", [x, -77, -13], [9, 14, 57], NAVY, mass=0.02, **tool)
    box(h, "socket", [x, -77, -43], [39, 17, 5], STEEL, **detail)
    box(frame, "track", [-32.5, -77, -27], [260, 27, 48], CLEAR, **tool)
    for side in (-1, 1):
        box(frame, f"rail{side}", [-32.5, -77 + side * 9, -3], [245, 2, 2], STEEL, **detail)
    box(h, "carriage", [-117, -7, -45], [230, 114, 3], STEEL, mass=0.08, contype=0, conaffinity=0)
    box(h, "bridge", [-130, -69, -45], [9, 31, 5], NAVY, **detail)

    # A follower foot rides on a trapezoidal ramp fixed to the carriage.
    def ramp(b, name, j, x, y, z, height, interval, base=0, spring=320, damping=1.5):
        lo, up, down, hi = interval
        b.add_joint(
            name=name,
            type=axis.mjJNT_SLIDE,
            axis=[0, 0, 1],
            range=[base * M, (base + height + 0.05) * M],
            stiffness=spring,
            springref=(base - 1) * M,
            damping=damping,
            armature=0.003,
            **stop,
        )
        contact = layer(j + 3)
        b.add_geom(
            name="foot_" + name,
            type=shape.mjGEOM_SPHERE,
            pos=[0, (y - b.pos[1] / M) * M, (z - b.pos[2] / M) * M],
            size=[0.001],
            rgba=TEAL,
            mass=0.002,
            **contact,
        )
        # Extrude in y by rotating a convex x-z profile onto the vertical plane.
        mesh(
            ms,
            "ramp_" + name,
            [(x - hi, 0), (x - down, height), (x - up, height), (x - lo, 0), (x - lo, -1), (x - hi, -1)],
            2.5,
        )
        h.add_geom(
            name="track_" + name,
            type=shape.mjGEOM_MESH,
            meshname="ramp_" + name,
            pos=[0, y * M, (z + base - 1) * M],
            quat=[0.70710678, 0.70710678, 0, 0],
            rgba=TEAL,
            mass=0.006,
            **contact,
        )
        box(
            b,
            "fork_" + name,
            [0, (y - b.pos[1] / M) * 0.5, (z - b.pos[2] / M) + 1.4],
            [2, abs(y - b.pos[1] / M) + 1, 1.5],
            STEEL,
            **detail,
        )
        # Each sloping shoe sits on the common carriage.
        thick = z + base - 2 + 43.5
        if thick > 0:
            box(h, "seat_" + name, [x - (hi + lo) / 2, y, -43.5 + thick / 2], [hi - lo, 2.4, thick], NAVY, **detail)

    for i, ((n, mod, count, first, z), (x, y, orbit, start, finish)) in enumerate(zip(GEARS, SWEEPS)):
        direction = 1 if finish > start else -1
        radius = n * mod / 2
        pitch = math.pi * mod
        teeth(ms, i, n, mod)
        # Each pinion floats vertically on its thrust bearing and spins freely about z.
        carrier = body(f"shoe{i}", [x, y, z - 3])
        ramp(
            carrier,
            f"raise{i}",
            i,
            x,
            (21, -23, -29)[i],
            z - 7,
            3,
            ((7, 14, 61, 68), (61, 68, 118, 124), (115, 122, 173, 180))[i],
            spring=410,
        )
        wheel = carrier.add_body(name=f"pinion{i}")
        # An over-centre extension spring indexes the sector after wire springback.
        # The next rack tooth can then enter the same gap from either direction.
        end_angle = math.radians((198, 193, 217)[i])
        anchor = direction * (end_angle / 2 - math.pi)
        carrier.add_site(
            name=f"fixed{i}",
            pos=[0.007 * math.cos(anchor), 0.007 * math.sin(anchor), -0.0024],
            size=[0.0006] * 3,
            rgba=NAVY,
        )
        wheel.add_site(name=f"crank{i}", pos=[0.007, 0, -0.0024], size=[0.0006] * 3, rgba=TEAL)
        spring = ms.add_tendon(
            name=f"index_spring{i}", stiffness=85, springlength=[0.003, 0.003], width=0.00032, rgba=TEAL
        )
        spring.wrap_site(f"fixed{i}")
        spring.wrap_site(f"crank{i}")
        wheel.add_joint(
            name=f"turn{i}",
            type=axis.mjJNT_HINGE,
            axis=[0, 0, 1],
            armature=1e-6,
            damping=0.00025,
            frictionloss=0.0007,
            **dict(stop, range=sorted([0, direction * end_angle])),
        )
        contact = layer(i)
        disk(wheel, f"core{i}", [0, 0, 0], radius - 1.23 * mod, 3.2, BRASS, mass=0.014, **contact)
        # A toothed sector and a smooth back. The leading flank must clear the
        # first rack tip, and the last tooth must release before the next stage.
        for k in range(n):
            tooth = (k if direction < 0 else -k - 1) % n
            if tooth > count + 1:
                continue
            angle = -direction * math.pi / 2 + (k + 0.5 - direction * 0.27) * math.tau / n
            wheel.add_geom(
                name=f"gear{i}_{k}",
                type=shape.mjGEOM_MESH,
                meshname=f"flank{i}",
                quat=rot(angle),
                rgba=BRASS,
                mass=0.00005,
                **contact,
            )
        for j in range(3):
            t = math.radians(120 * j)
            disk(
                wheel,
                f"index{i}_{j}",
                [6 * math.cos(t), 6 * math.sin(t), 1.59],
                1.2,
                0.09,
                TEAL if j == 0 else NAVY,
                **detail,
            )
        for k in range(count):
            h.add_geom(
                name=f"rack{i}_{k}",
                type=shape.mjGEOM_MESH,
                meshname=f"bar{i}",
                pos=[(x - first - k * pitch) * M, (y - direction * radius) * M, z * M],
                quat=rot(0 if direction > 0 else math.pi),
                rgba=STEEL,
                mass=0.00005,
                **contact,
            )
        cx = x - first - (count - 1) * pitch / 2
        cy = y - direction * (radius + 1.25 * mod + 1)
        box(h, f"rack_base{i}", [cx, cy, z], [count * pitch, 2, 3.8], STEEL, mass=0.007, **contact)
        box(h, f"rack_back{i}", [cx, cy - direction * 3, (z - 45) / 2], [count * pitch, 4, 45 + z], NAVY, **detail)
        a = math.radians(start)
        ax, ay = orbit * math.cos(a), orbit * math.sin(a)
        level = (-2.1, -3.3, -7)[i] - z
        disk(wheel, f"hub{i}", [0, 0, level / 2], (1.7, 2.4, 2.6)[i], level, STEEL, **detail)
        box(
            wheel,
            f"link{i}",
            [ax / 2, ay / 2, level],
            [orbit + 1, 1.8, 0.9],
            BRASS,
            quat=rot(a),
            mass=0.002,
            contype=0,
            conaffinity=0,
        )
        disk(wheel, f"shaft{i}", [ax, ay, (level - z) / 2], 0.66, -z - level, STEEL, **detail)
        head = wheel.add_body(name=f"wheel_{i}", pos=[ax * M, ay * M, -z * M])
        head.add_joint(name=f"bearing{i}", type=axis.mjJNT_HINGE, axis=[0, 0, 1], damping=0.000002, armature=2e-8)
        disk(head, f"roller{i}", [0, 0, 0], 1.5, 2.6, BRASS, mass=0.003, **tool)
    die = body("pin_carrier", [0, 0, 0])
    die.add_joint(
        name="pins",
        type=axis.mjJNT_SLIDE,
        axis=[0, 0, 1],
        range=[-0.0019, 0],
        stiffness=900,
        springref=0.001,
        damping=1.5,
        armature=0.008,
        **stop,
    )
    die.add_geom(
        name="foot_pins", type=shape.mjGEOM_SPHERE, pos=[0, 0.041, -0.028], size=[0.001], rgba=TEAL, mass=0.003, **layer(8)
    )
    mesh(ms, "pin_cam", [(-204, -1.7), (-182, -1.7), (-167, 0), (-167, 1), (-204, 1)], 2.5)
    h.add_geom(
        name="track_pins",
        type=shape.mjGEOM_MESH,
        meshname="pin_cam",
        pos=[0, 0.041, -0.027],
        quat=[0.70710678, 0.70710678, 0, 0],
        rgba=TEAL,
        mass=0.004,
        **layer(8),
    )
    for i, (x, y, r) in enumerate(PINS):
        disk(die, f"die{i}", [x, y, 0], r, 2.6, NAVY, mass=0.002, **tool)
    clamp = body("hold", [-37, 0, 0])
    ramp(clamp, "drop", 3, -37, 28, -30, 3.6, (-14, -5, 60, 67), base=-3.6, spring=330)
    for i, side in enumerate((-1, 1)):
        box(clamp, f"guide{i}", [0, side * 1.54, 1.5], [7, 2, 3], STEEL, mass=0.003, **tool)
    # After pin retraction the last cam tips two bars toward the lowered
    # tray. Gravity clears the complete sweep of the next wire.
    lift = body("ejector", [-11, 29, -0.05])
    lift.add_joint(
        name="lift",
        type=axis.mjJNT_HINGE,
        axis=[-1, 0, 0],
        range=[0, 0.9],
        stiffness=0.004,
        damping=0.0008,
        armature=1e-6,
        **stop,
    )
    for i, x in enumerate((-7, 6)):
        box(lift, f"pad{i}", [x, -20, -0.6], [5, 40, 1.2], TEAL, mass=0.002, **tool)
    box(lift, "crosshead", [-13.5, 0, -1], [43, 2, 2], TEAL, mass=0.002, **dict(contype=0, conaffinity=0))
    box(lift, "lever", [-34, -3.5, -5], [2, 8, 11], STEEL, **detail)
    lift.add_geom(
        name="foot_lift",
        type=shape.mjGEOM_SPHERE,
        pos=[-0.034, -0.007, -0.010],
        size=[0.001],
        rgba=TEAL,
        mass=0.002,
        **layer(7),
    )
    mesh(ms, "ramp_lift", [(-250, 0), (-245, 7.6), (-239, 7.6), (-227, 0), (-227, -1), (-250, -1)], 10)
    h.add_geom(
        name="track_lift",
        type=shape.mjGEOM_MESH,
        meshname="ramp_lift",
        pos=[0, 0.019, -0.01105],
        quat=[0.70710678, 0.70710678, 0, 0],
        rgba=TEAL,
        mass=0.006,
        **layer(7),
    )
    box(h, "seat_lift", [-238.5, 19, -27.8], [23, 4, 31.5], NAVY, **detail)

    # The moving forks, guide posts and mounting plates show the bearing layout.
    # These are rigid parts of their parent and do not supply driving forces.
    box(die, "pin_crosshead", [-11, 0, -6.8], [29, 7, 1], NAVY, **detail)
    box(die, "pin_yoke", [5, 21, -6.8], [2, 43, 1], STEEL, **detail)
    box(die, "pin_stem", [5, 41, -17], [2, 2, 21], STEEL, **detail)
    box(die, "pin_toe", [2.5, 41, -28], [5, 1.5, 1.3], TEAL, **detail)
    for k, (x, y, _) in enumerate(PINS):
        disk(die, f"post{k}", [x, y, -3.9], 0.5, 5.4, STEEL, **detail)
    box(h, "seat_pins", [-185.5, 43, -34.5], [37, 1.5, 18], NAVY, **detail)
    box(clamp, "post_guide", [0, 0, -14], [3, 4, 28], STEEL, **detail)
    for i, x in enumerate((-93, 28)):
        for j, y in enumerate((-51, 25)):
            disk(frame, f"column{i}_{j}", [x, y, -21], 1.5, 39, STEEL, **detail)
            disk(frame, f"cap{i}_{j}", [x, y, -0.55], 2.2, 1.2, NAVY, **detail)
    for sign in (-1, 1):
        box(frame, f"window{sign}", [-32.5, -14 + sign * 43, -21], [126, 0.8, 40], CLEAR, **detail)
        box(frame, f"rim{sign}", [-32.5, -14 + sign * 43, -1], [126, 0.9, 0.9], TEAL, **detail)
