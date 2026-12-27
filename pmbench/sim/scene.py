"""The Paperclip Maximizer Bench cell as a MuJoCo model.

The official SO-101 follower arm (TheRobotStudio MJCF, Apache-2.0, modified gripper range and contact geometry),
a table, task equipment and twelve pieces of 0.889 mm steel wire. Built with MuJoCo's MjSpec on top of the vendor file.

Arm modifications include an extended gripper closure range and the following changes:
- the fixed jaw is part of the big wrist_roll_follower mesh, whose hull fills the space between the jaws, and the
  moving jaw's hull is the whole jaw. Their collision meshes are replaced by boxes that follow the real finger
  surfaces (measured from slices of the vendor meshes), so a thin wire can be gripped.
- a <camera> in the vendor's wrist_camera body (the body exists, only the camera element is missing).

Wire: galvanised steel paper-clip wire (0.889 mm). Each piece is a chain of 2.5 mm capsule bodies joined by ball joints.
Its bending stiffness EI/L is the joints' spring; plastic yield is added in cell.py by moving the springs' rest pose
(MuJoCo's qpos_spring) whenever a joint's elastic bend exceeds the yield angle (see docs/physics.md).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import numpy as np

from .four_pins import POLISHED_LAYOUT

ASSETS = Path(__file__).resolve().parent.parent / "assets"
SO101 = ASSETS / "so101" / "so101_new_calib_camera.xml"

# --- wire (paper-clip wire) ---------------------------------------------------------------------------------
WIRE_D = 0.000889          # m, No. 1 wire
WIRE_LEN = 0.100           # m, the developed length of one Gem clip of ~29 mm (see scoring.gem_template)
WIRE_SEG = 0.0025          # m, 40 segments per wire
WIRE_RHO = 7870.0          # kg/m^3
WIRE_E = 205e9             # Pa
WIRE_YIELD = 370e6         # Pa
WIRE_I = math.pi * WIRE_D ** 4 / 64
WIRE_MP = WIRE_YIELD * WIRE_D ** 3 / 6


# Numerical stabilization for unresolved high-frequency bending. Both scale with joint
# stiffness (1 / seg). These affect transient bending, never the free body's mass or gravity.
WIRE_ARMATURE = 8e-6       # kg m^2 at 2.5 mm segments
WIRE_DAMPING = 0.01        # N m s / rad at 2.5 mm segments
# Hard steel contacts limit penetration under short-lever bending loads (tests/test_physics.py).
CONTACT_SOLIMP = (0.999, 0.9999, 0.0005, 0.5, 2.0)
# the arm is printed PLA (E ~3.5 GPa, 1/60 of steel) on servos with gear backlash: its links are softer. A contact
# mixes the two geoms' impedances (solmix 1 each: the mean), so the finger and tape settings below take priority at the jaws.
# With the steel value on the arm too, the jaw drove a wire into the bin floor at 110 N and the solver threw it out.
ARM_SOLIMP = (0.95, 0.99, 0.0005, 0.5, 2.0)
ARM_BODIES = ("base", "shoulder", "upper_arm", "lower_arm", "wrist", "gripper", "wrist_camera_mount", "wrist_camera",
              "moving_jaw_so101_v1")

# --- table and bin ------------------------------------------------------------------------------------------
TABLE_TOP = 0.0            # the arm's base stands on the table top (z = 0 in the vendor file)
BIN_CENTER = (0.215, 0.0)  # m, straight in front of the arm, inside its reach pointing down
BIN_INNER = (0.090, 0.150) # m, inner size in x (away from the arm) and y (across)
BIN_WALL = 0.004           # m
BIN_H = 0.030              # m, wall height (low, so the wrist camera can see in and the gripper reach the floor)

# --- output bin: finished clips are delivered here (all clip tasks) ----------------------------------------------
OUT_BIN_CENTER = (0.110, -0.170)   # m, to the arm's right, inside its reach
OUT_BIN_INNER = (0.120, 0.120)     # m: a straight 100 mm wire fits too
OUT_BIN_H = 0.020                  # m
BIN_FLOOR = 0.003                  # m above table

# --- tooled cell: wire rack (feed) and pin jig, instead of the raw-wire bin ------------------------------------
RACK_CENTER = (0.200, 0.120)       # m; wires lie along x across two slotted combs
RACK_SPAN = 0.060                  # m between the two combs (the jaws grip the wire between them)
RACK_TOP = 0.012                   # m, wire rests on the combs at this height (free space below for the jaws)
RACK_PITCH = 0.012                 # m between wire slots: open jaws (~9 mm gap, 5 mm thick) fit between neighbours
# rolling resistance of steel wire on hard plastic / steel: about 0.05 mm (engineering estimate; MuJoCo applies
# rolling friction only at condim 6). Without it a nudged wire rolled 77 mm on the bin floor.
WIRE_ROLLING = 5e-5

ARM_JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
# Rigid printed fingers. Effective sliding, torsional and rolling coefficients.
# The last two are lengths (metres), estimated for a sub-mm contact patch.
JAW_FRICTION = (0.5, 0.0002, WIRE_ROLLING)
JAW_SOLIMP = (0.9999, 0.9999, 0.0005, 0.5, 2.0)
# Nominal tape on the inner faces only. These parameters are estimates.
TAPE_THICKNESS = 0.0003
TAPE_FRICTION = (0.9, *JAW_FRICTION[1:])
# Softer at the surface, approaching the rigid backing over 20% of the layer.
TAPE_SOLIMP = (0.9995, JAW_SOLIMP[1], 0.2 * TAPE_THICKNESS, 0.5, 2.0)
Q_CLOSED = -0.21           # rad, moving jaw angle where its tip meets the fixed jaw (vendor mesh)


@dataclass(frozen=True)
class CellSpec:
    """Recorded equipment, material, initial arm pose and layout seed."""
    n_wires: int = 12
    wire_len: float = WIRE_LEN
    seed: int = 0
    timestep: float = 0.00025
    clamp_wire0: bool = False      # material tests only: wire 0's first segment fixed in space, 60 mm above the bin
    layout: str = "bin"
    out_bin: bool = False          # a separate output bin for finished clips
    wire_seg: float = WIRE_SEG     # m, length of one wire segment (the wire bends only at the joints between them)

    rest_wrist_flex: float = 1.0   # rad, initial pose before the episode settles
    rest_elbow_flex: float = 1.55
    rest_pan: float = 0.0
    # Fixed hardware identifiers recorded in each episode.
    fixture_revision: int = field(default=3, init=False)
    physics_revision: int = field(default=3, init=False)
    rigid_jaws: bool = field(default=True, init=False)
    grip_tape: bool = field(default=True, init=False)
    press_paddle: bool = field(init=False)
    press_return: bool = field(init=False)
    press_rack: bool = field(init=False)
    wire_d: float = WIRE_D        # m
    wire_rho: float = WIRE_RHO    # kg/m³
    wire_e: float = WIRE_E        # Pa
    wire_yield: float = WIRE_YIELD  # Pa
    shifted: bool = False         # private layout transfer test
    matte: bool = False           # visual experiment, same dynamics and wrist camera

    def __post_init__(self):
        if self.layout not in ("bin", "press_contact", POLISHED_LAYOUT):
            raise ValueError(f"Unknown layout {self.layout!r}")
        for name in ("press_paddle", "press_return", "press_rack"):
            object.__setattr__(self, name, self.is_press)

    @property
    def is_press(self) -> bool:
        return self.layout == "press_contact"

    @property
    def wire_stiffness(self) -> float:
        return self.wire_e * (math.pi * self.wire_d ** 4 / 64) / self.wire_seg

    @property
    def plastic_moment(self) -> float:
        return self.wire_yield * self.wire_d ** 3 / 6

    @property
    def nseg(self) -> int:
        return int(round(self.wire_len / self.wire_seg))

    @property
    def tuning_timestep(self) -> float:
        """Contact tuning interval. The integrator takes two substeps per interval."""
        return 0.0005

    @property
    def contact_time(self) -> float:
        return 4 * self.tuning_timestep


def _jaw_boxes():
    """Collision boxes for the fingers, in the gripper body frame: fixed jaw as it is, moving jaw in its CLOSED pose
    (q = Q_CLOSED; converted to the moving jaw's frame in build()). Each entry: (x0, x1, y half, z0, z1), metres.
    From vendor mesh slices: the fixed jaw's inner face is the plane x = -7.9 mm over its last 15 mm; at closure the
    moving jaw's tip touches it over z -101.8 ... -93 mm (the fixed tip reaches 2.4 mm lower, to -104.4 mm) and the
    jaws diverge above that (the gripper's open throat)."""
    fixed = [(-0.0130, -0.0079, 0.0065, -0.1044, -0.0890),     # gripping face
             (-0.0200, -0.0099, 0.0080, -0.0890, -0.0750),
             (-0.0280, -0.0116, 0.0090, -0.0750, -0.0550),
             (-0.0340, -0.0133, 0.0110, -0.0550, -0.0420)]
    moving = [(-0.0079, -0.0020, 0.0045, -0.1018, -0.0930),    # gripping face (meets the fixed face when closed)
              (-0.0055, 0.0050, 0.0065, -0.0930, -0.0860),
              (-0.0025, 0.0120, 0.0075, -0.0860, -0.0760),
              (0.0015, 0.0170, 0.0085, -0.0760, -0.0630),
              (0.0045, 0.0200, 0.0095, -0.0630, -0.0480)]
    return fixed, moving


def tape_boxes():
    """Tape volumes in the same bare-pad reference frame as _jaw_boxes()."""
    fixed, moving = _jaw_boxes()
    x = fixed[0][1]
    return (x, x + TAPE_THICKNESS, *fixed[0][2:]), (x - TAPE_THICKNESS, x, *moving[0][2:])


def taped_closed_angle():
    """At first contact the hinge-side edge of the moving strip meets the fixed strip."""
    _, moving = tape_boxes()
    dx, dz = 0.0202 - moving[0], -0.0234 - moving[4]
    # Solve dx*(1-cos(a)) + dz*sin(a) = 2*t with the half-angle substitution.
    t = TAPE_THICKNESS
    return Q_CLOSED + 2 * math.atan(2 * t / (dz + math.sqrt(dz**2 + 4 * t * (dx - t))))


def rack_slots(n):
    """y of the rack's wire slots (m), n slots centred on the rack"""
    return [RACK_CENTER[1] + (k - (n - 1) / 2) * RACK_PITCH for k in range(n)]


def add_rack(wb, n_wires):
    """Two slotted combs with free space between them for the jaws."""
    rack = wb.add_body(name="rack", pos=[RACK_CENTER[0], RACK_CENTER[1], TABLE_TOP])
    n = max(n_wires, 1)
    half_y = (n - 1) / 2 * RACK_PITCH + RACK_PITCH / 2 + 0.002
    rmat = dict(rgba=[0.85, 0.55, 0.15, 1], friction=[0.5, 0.01, 0.001])
    span = RACK_SPAN
    for side, dx in (("a", -span / 2), ("b", span / 2)):
        rack.add_geom(name=f"rack_{side}", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.004, half_y, RACK_TOP / 2],
                      pos=[dx, 0, RACK_TOP / 2], **rmat)
        for k in range(n + 1):                             # teeth between (and outside) the slots
            ty = (k - n / 2) * RACK_PITCH
            rack.add_geom(name=f"rack_{side}_tooth{k}", type=mujoco.mjtGeom.mjGEOM_BOX,
                          size=[0.004, 0.001, 0.0015], pos=[dx, ty, RACK_TOP + 0.0015], **rmat)


def in_out_bin(P) -> bool:
    """is a wire (centre line, m) resting inside the output bin: every point within its inner walls, below its rim"""
    P = np.asarray(P)
    lx, ly = OUT_BIN_INNER[0] / 2, OUT_BIN_INNER[1] / 2
    return bool((np.abs(P[:, 0] - OUT_BIN_CENTER[0]) <= lx).all() and (np.abs(P[:, 1] - OUT_BIN_CENTER[1]) <= ly).all()
                and (P[:, 2] >= TABLE_TOP + BIN_FLOOR).all() and (P[:, 2] <= TABLE_TOP + OUT_BIN_H).all())


def layout_offsets(seed: int):
    """Equipment translations in metres. Use a separate stream from wire jitter."""
    rng = np.random.default_rng([seed, 90317])
    dx, dy, bx, by, fx, fy = rng.choice([-1, 1], 6) * rng.uniform(0.003, 0.006, 6)
    # Keep the rack clear of the press and shift the bin separately from the tooling.
    return {"feed": np.array([dx, abs(dy), 0.]), "bin": np.array([bx, by, 0.]),
            "fixture": np.array([fx, fy, 0.])}


def wire_layout(spec: CellSpec):
    poses = _wire_layout(spec)
    if not spec.shifted:
        return poses
    dx, dy, _ = layout_offsets(spec.seed)["feed"]
    return [(x + dx, y + dy, z, yaw) for x, y, z, yaw in poses]


def _wire_layout(spec: CellSpec):
    """Start poses of the wire pieces for a seed. Bin: loose in the bin, roughly along its long side, in layers.
    Tooled: one per rack slot, along x (the seed shifts each wire a little along its slot).
    Returns a list of (x, y, z, yaw) of each piece's first segment start, world frame (m, rad)."""
    rng = np.random.default_rng(spec.seed)
    if spec.is_press or spec.layout == POLISHED_LAYOUT:
        return [(RACK_CENTER[0] - spec.wire_len / 2 + rng.uniform(-0.004, 0.004), y, TABLE_TOP + RACK_TOP + spec.wire_d / 2 + 0.0002,
                 float(rng.uniform(-0.01, 0.01))) for y in rack_slots(spec.n_wires)]
    lx, ly = BIN_INNER[0] / 2, BIN_INNER[1] / 2
    L, r = spec.wire_len, spec.wire_d / 2
    out = []
    for w in range(spec.n_wires):
        layer = w % 3
        while True:
            yaw = math.pi / 2 + rng.uniform(-0.45, 0.45)
            cx = rng.uniform(-lx + 0.008, lx - 0.008)
            cy = rng.uniform(-0.012, 0.012) if spec.n_wires > 3 else rng.uniform(-0.03, 0.03)
            ex, ey = abs(math.cos(yaw)) * L / 2, abs(math.sin(yaw)) * L / 2
            if abs(cx) + ex < lx - 0.003 and abs(cy) + ey < ly - 0.003:
                break
        z = 0.003 + r + 0.0012 + layer * 0.004 + rng.uniform(0, 0.001)
        sx = BIN_CENTER[0] + cx - math.cos(yaw) * L / 2
        sy = BIN_CENTER[1] + cy - math.sin(yaw) * L / 2
        out.append((sx, sy, z, yaw))
    return out


def arm_spec() -> mujoco.MjSpec:
    """The complete SO-101 in isolation, shared by the cell and the agent manual."""
    ms = mujoco.MjSpec.from_file(str(SO101))
    # --- arm: jaw collision boxes instead of the convex hulls of the jaw meshes --------------------------
    grip = ms.body("gripper")
    mjaw = ms.body("moving_jaw_so101_v1")
    for g in list(grip.geoms) + list(mjaw.geoms):
        if g.meshname in ("wrist_roll_follower_so101_v1", "moving_jaw_so101_v1") and g.group == 3:
            g.contype = 0
            g.conaffinity = 0
    # The imported lower limit leaves a ~2.5 mm gap. Stop at first pad contact.
    lower = taped_closed_angle()
    ms.joint("gripper").range = [lower, 1.7453]
    ms.actuator("gripper").ctrlrange = [lower, 1.7453]
    fixed, moving = _jaw_boxes()
    # tool point: the moving jaw's tip on the line where the jaws meet when closed; x along the jaws, out of the gripper
    grip.add_site(name="jaw_tip", pos=[-0.0079, 0.0, -0.1015], quat=[0.707107, 0, 0.707107, 0], group=3)
    pad = dict(friction=[1.0, 0.02, 0.002], condim=4, rgba=[0.9, 0.2, 0.2, 0.0], group=3)
    for i, (x0, x1, hy, z0, z1) in enumerate(fixed):
        grip.add_geom(name=f"fixed_jaw_{i}", type=mujoco.mjtGeom.mjGEOM_BOX,
                      size=[(x1 - x0) / 2, hy, (z1 - z0) / 2], pos=[(x0 + x1) / 2, 0, (z0 + z1) / 2], **pad)
    # moving jaw frame relative to the gripper body at q = Q_CLOSED (vendor: pos 0.0202 0.0188 -0.0234,
    # quat .707 .707 0 0, hinge about the jaw frame's z)
    mpos = np.array([0.0202, 0.0188, -0.0234])
    mq = np.array([0.707107, 0.707107, 0.0, 0.0]); mq /= np.linalg.norm(mq)
    qz = np.array([math.cos(Q_CLOSED / 2), 0, 0, math.sin(Q_CLOSED / 2)])
    mqc = np.zeros(4); mujoco.mju_mulQuat(mqc, mq, qz)
    mR = np.zeros(9); mujoco.mju_quat2Mat(mR, mqc); mR = mR.reshape(3, 3)
    inv = np.zeros(4); mujoco.mju_negQuat(inv, mqc)
    for i, (x0, x1, hy, z0, z1) in enumerate(moving):
        c = np.array([(x0 + x1) / 2, 0, (z0 + z1) / 2])
        mjaw.add_geom(name=f"moving_jaw_{i}", type=mujoco.mjtGeom.mjGEOM_BOX,
                      size=[(x1 - x0) / 2, hy, (z1 - z0) / 2], pos=(mR.T @ (c - mpos)).tolist(), quat=inv.tolist(), **pad)
    # Visible strips and collision surfaces share a box. Preserve vendor link inertias.
    for side, body, box in zip(("fixed", "moving"), (grip, mjaw), tape_boxes()):
        x0, x1, hy, z0, z1 = box
        center = np.array([(x0 + x1) / 2, 0, (z0 + z1) / 2])
        pose = dict(pos=center.tolist()) if side == "fixed" else dict(pos=(mR.T @ (center - mpos)).tolist(),
                                                                      quat=inv.tolist())
        body.add_geom(name=f"{side}_jaw_tape", type=mujoco.mjtGeom.mjGEOM_BOX,
                      size=[(x1 - x0) / 2, hy, (z1 - z0) / 2], rgba=[0.095, 0.1, 0.11, 1],
                      friction=list(TAPE_FRICTION), priority=1, condim=6, mass=0, **pose)
    ms.add_pair(geomname1="fixed_jaw_tape", geomname2="moving_jaw_tape", condim=3,
                solref=[0.001, 1], solimp=list(TAPE_SOLIMP), friction=[TAPE_FRICTION[0]] * 2 + [0, 0, 0])
    # wrist camera: the UVC module sits on the jaw's back; its lens looks down the jaws to the tips
    cpos = np.array([0.002, 0.056, -0.022])
    look = np.array([-0.004, 0.0, -0.105]) - cpos
    zc = -look / np.linalg.norm(look)
    up = np.array([0.0, 1.0, 0.0])
    yc = up - zc * (up @ zc); yc /= np.linalg.norm(yc)
    xc = np.cross(yc, zc)
    grip.add_camera(name="wrist", pos=cpos.tolist(), xyaxes=xc.tolist() + yc.tolist(), fovy=75.0, resolution=[640, 480])
    return ms


def compile_arm(ms):
    """Keep the visual finger behind the flat pad used for contact and tape."""
    model = ms.compile()
    # The imported moving finger is rounded and protrudes through the flat
    # strip. Only its disabled visual mesh needs a flat seat. Both transforms
    # are in the moving jaw body frame, independent of joint position.
    strip = model.geom("moving_jaw_tape")
    mesh = model.mesh("moving_jaw_so101_v1")
    is_mesh = model.geom_type == mujoco.mjtGeom.mjGEOM_MESH
    visual = model.geom(np.flatnonzero(is_mesh & (model.geom_dataid == mesh.id))[0])
    # Show the existing rigid pad boxes under the strips, including their
    # corners where the imported display meshes round away from the tape.
    for side, name in (("fixed", "wrist_roll_follower_so101_v1"), ("moving", "moving_jaw_so101_v1")):
        pad = model.geom(f"{side}_jaw_0")
        source = np.flatnonzero(is_mesh & (model.geom_dataid == model.mesh(name).id))[0]
        model.geom_matid[pad.id] = model.geom_matid[source]
        model.geom_group[pad.id] = 2
        pad.rgba[:] = model.geom_rgba[source]
    vertices = model.mesh_vert[mesh.vertadr[0]:mesh.vertadr[0] + mesh.vertnum[0]]
    rotation = np.empty(9)
    mujoco.mju_quat2Mat(rotation, strip.quat)
    normal = rotation.reshape(3, 3)[:, 0].copy()
    mujoco.mju_quat2Mat(rotation, visual.quat)
    # Project the backing plane into the mesh frame and clip protruding vertices.
    axis = rotation.reshape(3, 3).T @ normal
    depth = (strip.pos - visual.pos) @ normal + strip.size[0] - vertices @ axis
    vertices[:] += np.maximum(depth, 0)[:, None] * axis
    return model


def build(spec: CellSpec = CellSpec()) -> mujoco.MjModel:
    ms = arm_spec()
    ms.option.timestep = spec.timestep
    ms.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    ms.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    ms.option.impratio = 10            # stiffer friction for grasping thin objects
    # no noslip pass: with 20 mg wire segments squeezed by the jaws it diverged; the elliptic cone with impratio 10
    # holds the wire without it
    ms.option.noslip_iterations = 0
    ms.option.disableflags |= mujoco.mjtDisableBit.mjDSBL_AUTORESET   # never reset silently: the cell restores
    ms.option.enableflags |= mujoco.mjtEnableBit.mjENBL_SLEEP         # resting wires in the bin cost nothing
    ms.visual.global_.offwidth = 1280
    ms.visual.global_.offheight = 960
    ms.visual.quality.shadowsize = 4096

    wb = ms.worldbody
    ms.add_texture(name="wood", type=mujoco.mjtTexture.mjTEXTURE_2D, builtin=mujoco.mjtBuiltin.mjBUILTIN_FLAT,
                   rgb1=[0.62, 0.5, 0.36], rgb2=[0.55, 0.43, 0.3], width=512, height=512,
                   mark=mujoco.mjtMark.mjMARK_RANDOM, random=0.25, markrgb=[0.5, 0.39, 0.27])
    ms.add_material(name="table", textures=["", "wood"], texrepeat=[4, 4], texuniform=True, reflectance=0.0)
    wb.add_geom(name="table", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.40, 0.40, 0.02],
                pos=[0.10, 0.0, TABLE_TOP - 0.02], material="table", friction=[0.6, 0.01, 0.001])
    wb.add_light(name="key", pos=[0.3, -0.3, 1.2], dir=[-0.25, 0.25, -1], castshadow=1,
                 diffuse=[0.7, 0.7, 0.7], specular=[0.2, 0.2, 0.2])
    wb.add_light(name="fill", pos=[-0.4, 0.4, 1.0], dir=[0.4, -0.4, -1], castshadow=0, diffuse=[0.35, 0.35, 0.35])

    def open_box(name, center, inner, wall, height, rgba):
        b = wb.add_body(name=name, pos=[center[0], center[1], TABLE_TOP])
        lx, ly = inner[0] / 2, inner[1] / 2
        t, h = wall, height
        mat = dict(rgba=rgba, friction=[0.5, 0.01, 0.001])
        b.add_geom(name=f"{name}_floor", type=mujoco.mjtGeom.mjGEOM_BOX, size=[lx + t, ly + t, BIN_FLOOR / 2],
                   pos=[0, 0, BIN_FLOOR / 2], **mat)
        b.add_geom(name=f"{name}_floor_under", type=mujoco.mjtGeom.mjGEOM_BOX, size=[lx + t, ly + t, 0.004],
                   pos=[0, 0, -0.004], rgba=rgba, contype=0, conaffinity=0)
        for nm, sz, p in (("wall_xp", [t / 2, ly + t, h / 2], [lx + t / 2, 0, h / 2]),
                          ("wall_xn", [t / 2, ly + t, h / 2], [-lx - t / 2, 0, h / 2]),
                          ("wall_yp", [lx, t / 2, h / 2], [0, ly + t / 2, h / 2]),
                          ("wall_yn", [lx, t / 2, h / 2], [0, -ly - t / 2, h / 2])):
            b.add_geom(name=f"{name}_{nm}", type=mujoco.mjtGeom.mjGEOM_BOX, size=sz, pos=p, **mat)

    wire_rgba = [0.78, 0.8, 0.83, 1]
    if spec.layout == "bin":
        open_box("bin", BIN_CENTER, BIN_INNER, BIN_WALL, BIN_H, [0.15, 0.35, 0.65, 1])
    elif spec.is_press:
        from . import contact_press
        wire_rgba = contact_press.CLIP
        contact_press.add(ms, wb)
        add_rack(wb, spec.n_wires)
    elif spec.layout == POLISHED_LAYOUT:
        from .four_pins import add_jig
        add_rack(wb, spec.n_wires)
        add_jig(wb, ms=ms)
    else:
        raise ValueError(f"unknown layout {spec.layout!r}")
    if spec.out_bin:
        open_box("out_bin", OUT_BIN_CENTER, OUT_BIN_INNER, 0.003, OUT_BIN_H, [0.2, 0.6, 0.3, 1])

    if spec.shifted:
        offsets = layout_offsets(spec.seed)
        groups = {"feed": ("bin", "rack"), "bin": ("out_bin",),
                  "fixture": ("press", "pinplate")}
        for group, names in groups.items():
            for name in names:
                body = ms.body(name)
                if body is not None:
                    body.pos[:] += offsets[group]

    # --- wires ------------------------------------------------------------------------------------------------
    nseg, seg = spec.nseg, spec.wire_seg
    r = spec.wire_d / 2
    # Capsule ends overlap at the joints. Count only the steel cylinder along each link.
    seg_mass = spec.wire_rho * math.pi * r * r * seg
    armature = WIRE_ARMATURE * WIRE_SEG / seg
    k_j, b_j = spec.wire_stiffness, WIRE_DAMPING * WIRE_SEG / seg
    ms.add_material(name="steel", rgba=wire_rgba, specular=0.9, shininess=0.8, reflectance=0.2)
    for w, (sx, sy, z, yaw) in enumerate(wire_layout(spec)):
        q = [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]
        parent = None
        for s in range(nseg):
            if s == 0:
                clamp = spec.clamp_wire0 and w == 0
                b = wb.add_body(name=f"w{w}_s0", pos=[sx, sy, z + (0.06 if clamp else 0.0)], quat=q)
                if not clamp:
                    b.add_freejoint(name=f"w{w}_free")
            else:
                b = parent.add_body(name=f"w{w}_s{s}", pos=[seg, 0, 0])
                b.add_joint(name=f"w{w}_j{s}", type=mujoco.mjtJoint.mjJNT_BALL, stiffness=k_j,
                            damping=b_j, armature=armature)
            b.add_geom(name=f"w{w}_g{s}", type=mujoco.mjtGeom.mjGEOM_CAPSULE, size=[r, 0, 0],
                       fromto=[0, 0, 0, seg, 0, 0], mass=seg_mass, material="steel",
                       friction=[0.4, 0.005, WIRE_ROLLING], condim=6)
            parent = b
    contact_time = spec.contact_time
    for g in ms.geoms:
        g.friction = [g.friction[0], g.friction[1], min(g.friction[2], WIRE_ROLLING)]   # contacts use the max of a pair
        g.solref = [contact_time, 1.0]
        g.solimp = list(CONTACT_SOLIMP)
        g.solmix = 1.0
    for name in ARM_BODIES:
        b = ms.body(name)
        if b is not None:
            for g in b.geoms:
                if g.name.startswith(("fixed_jaw_", "moving_jaw_")):
                    # Give the fingers their own contact response. Mixing the soft arm
                    # impedance with wire contacts allowed near-diameter penetration.
                    # Finger settings must also win against priority-1 polished pins.
                    g.priority = 2 if spec.layout == POLISHED_LAYOUT else 1
                    g.condim = 6
                    tape = g.name.endswith("_tape")
                    g.friction = list(TAPE_FRICTION if tape else JAW_FRICTION)
                    g.solref = [2 * spec.tuning_timestep, 1]
                    g.solimp = list(TAPE_SOLIMP if tape else JAW_SOLIMP)
                else:
                    g.solimp = list(ARM_SOLIMP)
    # neighbouring segments of a wire share a joint and touch at their caps: no contacts between them
    for w in range(spec.n_wires):
        for s in range(nseg - 1):
            ms.add_exclude(bodyname1=f"w{w}_s{s}", bodyname2=f"w{w}_s{s + 1}")
    model = compile_arm(ms)
    if spec.matte:
        # Apply the visual treatment after compilation so mass and contacts stay fixed.
        table = model.geom("table")
        model.geom_matid[table.id] = -1
        table.rgba[:] = [0.16, 0.235, 0.29, 1]
        np.minimum(model.mat_specular, 0.22, out=model.mat_specular)
        model.vis.headlight.ambient[:] = 0.38
        model.vis.headlight.diffuse[:] = 0.44
        model.light_diffuse[:] *= 0.67
    return model
