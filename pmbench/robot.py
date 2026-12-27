"""SO-101 measurements for agents. The reference model has no task, seed or workcell."""
from functools import cache
import math

import mujoco
import numpy as np

from .sim import scene
from .sim.cell import MAX_JOINT_SPEED, STALL_TORQUE


@cache
def _arm():
    ms = scene.arm_spec()
    return scene.compile_arm(ms)


def _vec(values, digits=5):
    def number(x):
        n = round(float(x), digits)
        return f"{n or 0:.{digits}f}".rstrip("0").rstrip(".")
    return "(" + ",".join(map(number, values)) + ")"


def _parts(m):
    # Visual and contact copies share a mesh and placement. Prefer the contact copy.
    parts = {}
    for i in range(m.ngeom):
        g = m.geom(i)
        if g.dataid[0] >= 0:
            parts[g.bodyid[0], g.dataid[0]] = g
    return list(parts.values())


def _vertices(m, g):
    mesh = m.mesh(g.dataid[0])
    # MuJoCo recentres meshes at compilation. Undo this by applying the compiled geom pose.
    rotation = np.empty(9)
    mujoco.mju_quat2Mat(rotation, g.quat)
    start = mesh.vertadr[0]
    return (m.mesh_vert[start:start + mesh.vertnum[0]] @ rotation.reshape(3, 3).T + g.pos) * 1000


def mesh_page(part, page=0):
    """Optional full triangle geometry, indexed only into the isolated arm."""
    m = _arm()
    parts = _parts(m)
    if type(part) is not int or not 0 <= part < len(parts):
        raise ValueError("Unknown robot part")
    g = parts[part]
    mesh = m.mesh(g.dataid[0])
    count = int(mesh.facenum[0])
    size = 64
    if type(page) is not int or not 0 <= page * size < count:
        raise ValueError("Unknown mesh page")
    start = mesh.faceadr[0] + page * size
    triangles = m.mesh_face[start:start + min(size, count - page * size)]
    points = _vertices(m, g)[triangles]
    header = (f"Robot part {part} {mesh.name}, {m.body(g.bodyid[0]).name} frame, mm. "
              f"Page {page} of 0..{(count-1)//size}. Each line gives one triangle.")
    return header + "\n" + "\n".join(" ".join(_vec(p, 6) for p in tri) for tri in points)


def jaw_reading(cell):
    """Inner distal corners at the middle of each pad's width, from arm kinematics alone."""
    tips = []
    for side in ("fixed", "moving"):
        geom = cell.m.geom(f"{side}_jaw_tape")
        sx, _, sz = geom.size
        rotation = cell.d.geom_xmat[geom.id].reshape(3, 3)
        tips.append(cell.d.geom_xpos[geom.id] + rotation @ [sx if side == "fixed" else -sx, 0, -sz])
    fixed, moving = np.array(tips) * 1000
    axis = cell.d.body("gripper").xmat.reshape(3, 3)[:, 0]
    gap = (moving - fixed) @ axis
    return (f"gripper {math.degrees(cell.joints()[5]):.4f} deg, "
            f"inner tip midpoints in base mm: fixed {_vec(fixed, 3)}, moving {_vec(moving, 3)}, "
            f"signed opening {gap:.3f} mm")


@cache
def robot_manual(speed_cap=1.0):
    m = _arm()
    lines = [
        f"SO-101 joint command ramp up to {MAX_JOINT_SPEED * speed_cap:g} rad/s. "
        f"Each servo has a {STALL_TORQUE:g} N m torque limit. Targets are clipped to the command range.",
        "KINEMATIC CHAIN (mm, degrees)",
        "Each row gives child/parent, parent-frame translation, zero-angle quaternion (w,x,y,z), mass in g, "
        "then joint, physical limits and command limits. Translate, apply the quaternion, then rotate about "
        "local +Z by the measured joint angle. All hinges are at the child origin. Base is the reference frame.",
    ]
    for name in scene.ARM_BODIES:
        body = m.body(name)
        line = (f"{name}/{m.body(body.parentid[0]).name} {_vec(1000 * body.pos)} "
                f"{_vec(body.quat, 8)} {1000 * body.mass[0]:g}")
        if body.jntnum[0]:
            j = m.joint(body.jntadr[0])
            command = m.actuator(j.name).ctrlrange
            line += f" {j.name} {_vec(np.degrees(j.range))} {_vec(np.degrees(command))}"
        lines.append(line)
    lengths = [np.linalg.norm(m.body(name).pos) * 1000 for name in ("lower_arm", "wrist", "gripper")]
    lines.append(f"Pivot distances shoulder lift to elbow, elbow to wrist flex, wrist flex to roll (mm) {_vec(lengths)}.")
    lines.append(f"The reported jaw tip and move_tool target are the same fixed point "
                 f"{_vec(m.site('jaw_tip').pos * 1000)} in the gripper frame, independent of jaw angle.")
    camera = m.camera("wrist")
    lines.append(f"Wrist optical frame in gripper coordinates: origin {_vec(camera.pos * 1000)}, "
                 f"quaternion {_vec(camera.quat, 8)} (+X right, +Y up, -Z forward).")
    lines.append("GRIPPER CONTACT GEOMETRY (mm, gripper frame)")
    thickness = scene.TAPE_THICKNESS * 1000
    lines.append(f"Rigid printed fingers with {thickness:g} mm of slightly compressible grip tape on each inner pad. "
                 f"Sliding friction coefficients are {scene.TAPE_FRICTION[0]:g} on tape and "
                 f"{scene.JAW_FRICTION[0]:g} on exposed plastic. Readings use the unloaded tape surfaces.")
    reference = "at the bare-pad reference angle, before rotation"
    lines.append("Local +X opens the gap, -Z points toward the tips. Each box gives X range, Y range, Z range. "
                 f"The first box on each finger is its gripping pad. Moving boxes are shown {reference}.")
    fixed, moving = scene._jaw_boxes()
    groups = [("Fixed", fixed), ("Moving", moving)]
    fixed_strip, moving_strip = scene.tape_boxes()
    groups.extend([("Fixed tape", [fixed_strip]), ("Moving tape", [moving_strip])])
    for label, boxes in groups:
        lines.append(label + " " + " / ".join(_vec(np.array([x0, x1, -y, y, z0, z1]) * 1000)
                                             for x0, x1, y, z0, z1 in boxes))
    pivot = m.body("moving_jaw_so101_v1").pos * 1000
    dx = pivot[0] - moving[0][0] * 1000 + thickness
    dz = pivot[2] - moving[0][3] * 1000
    contact = scene.taped_closed_angle()
    correction = f"-{2*thickness:g}"
    lines.extend([
        f"Pads touch at q={math.degrees(contact):.6f} deg. For measured gripper angle q, "
        f"rotate the moving boxes about gripper -Y through {_vec(pivot)} by a=q*pi/180+{-scene.Q_CLOSED:g} radians.",
        f"Signed opening at the moving inner tip projected on +X is {dx:g}*(1-cos(a))+{dz:g}*sin(a){correction} mm. "
        "It differs from the narrowest clearance because the finger rotates. A negative value indicates overlap.",
        f"Fixed and moving pad thicknesses (mm) {_vec([(b[1]-b[0])*1000 + thickness for b in (fixed[0], moving[0])])}, "
        f"widths {_vec([b[2]*2000 for b in (fixed[0], moving[0])])}. "
        f"The fixed tip projects {(moving[0][3]-fixed[0][3])*1000:g} mm farther {reference}. "
        "Readings give both inner tip midpoints.",
        "ARM MESH BOUNDS (mm)",
        "Part ID, body, local minimum and maximum XYZ. C uses the mesh convex hull for contact. "
        "V is visual only. The fingers use the boxes above. Full triangles are available with look(robot_part, page).",
    ])
    for part, g in enumerate(_parts(m)):
        points = _vertices(m, g)
        kind = "C" if g.contype[0] or g.conaffinity[0] else "V"
        lines.append(f"{part} {m.body(g.bodyid[0]).name} {kind} {_vec(points.min(0), 3)} {_vec(points.max(0), 3)}")
    return "\n".join(lines)
