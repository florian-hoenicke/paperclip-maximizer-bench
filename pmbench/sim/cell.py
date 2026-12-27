"""Running the cell: MuJoCo stepping with the wire's plastic yield, the SO-101's servo commands, the arm's own inverse
kinematics (from its kinematic model only, never from object poses), camera images and the state recording.

Plastic wire (elastic-perfectly-plastic hinge per joint): every physics step, each wire ball joint's elastic bend
(the rotation between its spring rest pose qpos_spring and its pose qpos) is limited to the yield angle by moving
the rest pose along with the joint. Unloading then springs back by the elastic part only: permanent set plus
springback, as a real wire bent round a pin or an edge.
"""
from __future__ import annotations

import math

import mujoco
import numpy as np

from . import scene as S

MAX_JOINT_SPEED = 3.0       # rad/s, STS3215 at 12 V: 0.222 s / 60 deg no load = 4.7 rad/s; kept below
STALL_TORQUE = 3.35         # N m, STS3215 at 12 V (servo load is reported in % of this)
REC_HZ = 25                 # recording rate of the full state


def _qmul(a, b):
    """Hamilton product for arrays of quaternions (..., 4) [w x y z]"""
    w1, x1, y1, z1 = np.moveaxis(a, -1, 0)
    w2, x2, y2, z2 = np.moveaxis(b, -1, 0)
    return np.stack([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2], -1)


def _qconj(q):
    return q * np.array([1, -1, -1, -1])


class PhysicsGlitch(RuntimeError):
    """A numerical or speed guard tripped. The caller restores the pre-command pose."""


class Cell:
    # |qvel| above this (rad/s or m/s of any dof) is treated as a solver divergence and the command is rolled back.
    # A wire squeezed out of the jaws really flicks away at <= 2.4 m/s with its wire segments spinning at
    # 300-900 rad/s, then settles; only true runaways (NaN, or 5000+) count.
    GLITCH_QVEL = 5000.0
    # A free tip can briefly exceed 3 m/s while the jaw bends the other end.
    # The guard monitors each wire every step and keeps an immediate upper limit.
    GLITCH_WIRE_SPEED = 3.0
    FAST_WIRE_DURATION = 0.002
    FAST_WIRE_LIMIT = 6.0

    def __init__(self, spec: S.CellSpec = S.CellSpec(), record: bool = False):
        self.spec = spec
        self.m = S.build(spec)
        self.d = mujoco.MjData(self.m)
        m = self.m
        self.n_wires = spec.n_wires
        self.nseg = spec.nseg
        self.arm_q = np.array([m.joint(n).qposadr[0] for n in S.ARM_JOINTS])
        self.arm_v = np.array([m.joint(n).dofadr[0] for n in S.ARM_JOINTS])
        self.act = np.array([m.actuator(n).id for n in S.ARM_JOINTS])
        self.ctrl_lo = m.actuator_ctrlrange[self.act, 0].copy()
        self.ctrl_hi = m.actuator_ctrlrange[self.act, 1].copy()
        bj = [j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_BALL]
        self.ball_adr = np.array([m.jnt_qposadr[j] for j in bj])
        self.ball_idx = (self.ball_adr[:, None] + np.arange(4)[None, :])
        self.plastic_moment = spec.plastic_moment
        self.yield_angle = self.plastic_moment / spec.wire_stiffness
        self.plastic_work = 0.0
        self.wire_bodies = np.array([[m.body(f"w{w}_s{s}").id for s in range(self.nseg)] for w in range(self.n_wires)])
        self._wire_ids = self.wire_bodies.ravel()
        self._wire_prev = None
        self._fast_duration = np.zeros(self.n_wires)
        self.site_tool = m.site("jaw_tip").id
        # Fold the arm over its base before the initial settling step.
        self.target = np.array([spec.rest_pan, -1.7, spec.rest_elbow_flex, spec.rest_wrist_flex, 0.0, 0.5])
        self.d.qpos[self.arm_q] = self.target
        self.d.ctrl[self.act] = self.target
        mujoco.mj_forward(m, self.d)
        self.renderer = None
        self.record = record
        self.t_rec = -1.0
        self.frames_q, self.frames_t = [], []
        self.settle(1.5)

    # ---------------------------------------------------------------- physics
    def _plastic(self):
        q = self.d.qpos[self.ball_idx]
        qs = self.m.qpos_spring[self.ball_idx]
        rel = _qmul(_qconj(qs), q)                       # elastic bend: rest -> current
        rel *= np.sign(rel[:, :1] + 1e-12)
        w = np.clip(rel[:, 0], -1.0, 1.0)
        ang = 2 * np.arccos(w)
        over = ang > self.yield_angle
        if not over.any():
            return
        rel_o = rel[over]
        ax = rel_o[:, 1:] / np.maximum(np.linalg.norm(rel_o[:, 1:], axis=1, keepdims=True), 1e-12)
        a_el = self.yield_angle
        el = np.concatenate([np.full((len(ax), 1), math.cos(a_el / 2)), ax * math.sin(a_el / 2)], 1)
        new_qs = _qmul(q[over], _qconj(el))              # new rest pose: current pose minus the (limited) elastic part
        new_qs /= np.linalg.norm(new_qs, axis=1, keepdims=True)
        self.plastic_work += float(np.sum((ang[over] - a_el) * self.plastic_moment))
        self.m.qpos_spring[self.ball_idx[over]] = new_qs

    def step(self, n=1):
        for _ in range(n):
            mujoco.mj_step(self.m, self.d)
            if not np.isfinite(self.d.qacc).all() or np.abs(self.d.qvel).max() > self.GLITCH_QVEL:
                raise PhysicsGlitch(f"solver diverged at t {self.d.time:.3f} (max |qvel| {np.abs(self.d.qvel).max():.0f})")
            self._check_wire_speed(self.d.time, self.d.xpos[self._wire_ids])
            self._plastic()
            self._record()

    def _check_wire_speed(self, now, positions):
        # Advanced indexing in step() gives us a copy independent of the next MuJoCo step.
        previous = self._wire_prev
        self._wire_prev = (now, positions)
        if previous is None or now <= previous[0]:
            self._fast_duration.fill(0)
            return
        dt = now - previous[0]
        speeds = np.linalg.norm(positions - previous[1], axis=1) / dt
        peak = float(speeds.max())
        if not np.isfinite(peak):
            raise PhysicsGlitch(f"non-finite wire speed at t {now:.3f}")
        if peak <= self.GLITCH_WIRE_SPEED:
            self._fast_duration.fill(0)
            return
        fastest = speeds.reshape(self.n_wires, self.nseg).max(axis=1)
        fast = fastest > self.GLITCH_WIRE_SPEED
        self._fast_duration[~fast] = 0
        self._fast_duration[fast] += dt
        tripped = (fastest >= self.FAST_WIRE_LIMIT) | (self._fast_duration >= self.FAST_WIRE_DURATION - 1e-12)
        if tripped.any():
            w = int(np.flatnonzero(tripped)[0])
            raise PhysicsGlitch(f"wire {w + 1} speed guard at t {now:.4f} ({fastest[w]:.2f} m/s, "
                                f"{self._fast_duration[w] * 1000:.2f} ms above {self.GLITCH_WIRE_SPEED:g} m/s)")

    def snapshot(self):
        return (self.d.qpos.copy(), self.d.ctrl.copy(), self.m.qpos_spring.copy(),
                self.target.copy(), self.d.act.copy())

    def restore(self, snap):
        """back to a snapshot; sim time keeps running forward so the recording stays in order"""
        qpos, ctrl, spring, target, act = snap
        self.d.qpos[:] = qpos
        self.d.qvel[:] = 0
        self.d.ctrl[:] = ctrl
        self.d.act[:] = act
        self.m.qpos_spring[:] = spring
        self.target = target
        self.d.qacc_warmstart[:] = 0
        self._wire_prev = None
        self._fast_duration.fill(0)
        mujoco.mj_forward(self.m, self.d)

    def settle(self, seconds):
        self.step(int(round(seconds / self.m.opt.timestep)))

    def _record(self):
        if not self.record:
            return
        if self.d.time - self.t_rec >= 1.0 / REC_HZ - 1e-9:
            self.t_rec = self.d.time
            self.frames_q.append(self.d.qpos.astype(np.float32).copy())
            self.frames_t.append(self.d.time)

    def take_frames(self):
        """the recorded frames since the last call (t, qpos) and the current spring rest poses"""
        t, q = self.frames_t, self.frames_q
        self.frames_t, self.frames_q = [], []
        return t, q, self.m.qpos_spring.astype(np.float32).copy()

    # ---------------------------------------------------------------- arm
    def joints(self):
        return self.d.qpos[self.arm_q].copy()

    def servo_load(self):
        """servo load as a fraction of stall torque (signed), per joint"""
        return self.d.actuator_force[self.act] / STALL_TORQUE

    def move_joints(self, target, speed=MAX_JOINT_SPEED, settle_s=0.3):
        """Servo position commands, ramped at the servo speed like the real bus servos' goal position. Returns the
        tracking error after the move (a blocked arm shows it: the servo is at its torque limit)."""
        target = np.clip(np.asarray(target, float), self.ctrl_lo, self.ctrl_hi)
        start = self.d.ctrl[self.act].copy()
        dist = np.abs(target - start).max()
        T = max(dist / speed, 0.05)
        n = int(T / self.m.opt.timestep)
        for i in range(1, n + 1):
            self.d.ctrl[self.act] = start + (target - start) * (i / n)
            self.step()
        self.d.ctrl[self.act] = target
        self.target = target
        self.settle(settle_s)
        err = self.joints() - target
        return dict(error_deg=np.degrees(err).round(2).tolist(), load=np.round(self.servo_load(), 2).tolist())

    def tool_pose(self, d=None):
        d = d or self.d
        p = d.site_xpos[self.site_tool].copy()
        R = d.site_xmat[self.site_tool].reshape(3, 3)
        ax = R[:, 0]                                      # tool axis: from the wrist out between the jaw tips
        pitch = math.degrees(math.asin(np.clip(-ax[2], -1, 1)))
        return p, pitch, R

    def ik(self, pos, pitch_deg, roll_deg=None, q0=None):
        """ik_once from the current joints and from a few standard arm postures; the closest valid answer wins
        (ties: the one nearest to the current joints)."""
        cur = self.joints()
        seeds = [cur if q0 is None else np.array(q0, float)]
        for lift, elbow, wflex in ((-0.5, 0.5, 1.2), (0.3, -0.3, 1.4), (-1.0, 1.2, 0.8), (0.6, 0.6, 0.3), (0.0, 0.0, 0.0)):
            sd = cur.copy(); sd[0] = math.atan2(pos[1], pos[0]); sd[1:4] = (lift, elbow, wflex); seeds.append(sd)
        best = None
        for sd in seeds:
            q, ep, ea = self.ik_once(pos, pitch_deg, roll_deg, sd)
            score = ep * 1e3 + abs(ea) * 0.5 + 0.01 * float(np.abs(q[:4] - cur[:4]).sum())
            if best is None or score < best[0]:
                best = (score, q, ep, ea)
        return best[1], best[2], best[3]

    def ik_once(self, pos, pitch_deg, roll_deg=None, q0=None, iters=300):
        """Joint angles that put the jaw tip at pos with the tool axis pitched down by pitch_deg (0 = horizontal,
        90 = straight down), in the vertical plane through the pan axis (a 5-axis arm has no other choice). Uses only
        the arm's kinematic model. Returns (q, position error m, pitch error deg)."""
        m = self.m
        d = mujoco.MjData(m)
        q = (self.joints() if q0 is None else np.array(q0, float)).copy()
        if roll_deg is not None:
            q[4] = math.radians(roll_deg)       # the jaw tip is off the roll axis: solve with the roll it will have
        pos = np.asarray(pos, float)
        jac_p = np.zeros((3, m.nv)); jac_r = np.zeros((3, m.nv))
        cols = self.arm_v[:4]
        for _ in range(iters):
            d.qpos[self.arm_q] = q
            mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d)
            p, pitch, R = self.tool_pose(d)
            ax = R[:, 0]
            h = ax[:2] if np.linalg.norm(ax[:2]) > 0.05 else np.array(pos[:2]) / max(np.linalg.norm(pos[:2]), 1e-6)
            h = h / np.linalg.norm(h)
            pr = math.radians(pitch_deg)
            ax_goal = np.array([math.cos(pr) * h[0], math.cos(pr) * h[1], -math.sin(pr)])
            e = np.concatenate([pos - p, 0.05 * np.cross(ax, ax_goal)])
            if np.linalg.norm(e[:3]) < 2e-5 and np.linalg.norm(e[3:]) < 0.05 * 2e-4:
                break
            mujoco.mj_jacSite(m, d, jac_p, jac_r, self.site_tool)
            J = np.vstack([jac_p[:, cols], 0.05 * jac_r[:, cols]])
            lam = 1e-7 + 1e-3 * float(e @ e)
            dq = np.linalg.solve(J.T @ J + lam * np.eye(4), J.T @ e)
            q[:4] += np.clip(dq, -0.15, 0.15)
            q[:4] = np.clip(q[:4], self.ctrl_lo[:4], self.ctrl_hi[:4])
        if roll_deg is not None:
            q[4] = math.radians(roll_deg)
        d.qpos[self.arm_q] = q
        mujoco.mj_kinematics(m, d)
        p, pitch, _ = self.tool_pose(d)
        return q, float(np.linalg.norm(pos - p)), float(pitch - pitch_deg)

    def wrist_image(self):
        if self.renderer is None:
            width, height = self.m.cam_resolution[self.m.camera("wrist").id]
            self.renderer = mujoco.Renderer(self.m, height=int(height), width=int(width))
        self.renderer.update_scene(self.d, camera="wrist")
        if self.spec.is_press:
            from .contact_press import draw_return_spring
            draw_return_spring(self.renderer.scene, self.d)
        return self.renderer.render()

    def close(self):
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None

    def wire_points(self, w):
        """Wire centreline in world coordinates (metres)."""
        return wire_centerline(self.d, self.wire_bodies[w], self.spec.wire_seg)

    def all_wire_points(self):
        return [self.wire_points(w) for w in range(self.n_wires)]


def wire_centerline(data, ids, segment_length):
    """World-space points from segment body IDs, including the free end."""
    pts = data.xpos[ids].copy()
    end = pts[-1] + data.xmat[ids[-1]].reshape(3, 3)[:, 0] * segment_length
    return np.vstack([pts, end])


def free_camera(lookat=(0.12, -0.12, 0.04), distance=0.75, azimuth=-135.0, elevation=-32.0):
    """A viewpoint for replays (MuJoCo's free camera of a viewer, not a camera in the cell)."""
    c = mujoco.MjvCamera()
    c.type = mujoco.mjtCamera.mjCAMERA_FREE
    c.lookat[:] = lookat
    c.distance, c.azimuth, c.elevation = distance, azimuth, elevation
    return c
