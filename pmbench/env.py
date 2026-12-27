"""One Paperclip Maximizer Bench episode: a cell, a task, a turn budget, the agent's tools, the recording and the final score.

Every tool call is one turn (looking included). Every tool result starts with the turn counter, so the agent always
knows how many turns are left. When the budget is used up (or the agent calls end_episode) the episode is over: the
gripper opens, the wires settle, and the task is scored from the wires' simulated shapes.

    ep = Episode(tasks.EASY, seed=0, run_dir=Path("runs/x"))
    text, jpeg = ep.call("look", {})
    ...
    result = ep.finish("budget")

Observation tracks:
  vision (default): the wrist camera image and the arm's own readings (joint angles, servo
         loads, jaw-tip pose, jaw orientation and calibrated camera pose from its kinematics). No object poses.
  state  labels offline scripted demonstrations. Tool observations never include object poses.
"""
from __future__ import annotations

import dataclasses
import io
import json
import math
import time
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

from . import __version__
from .robot import jaw_reading, mesh_page
from .sim.cell import MAX_JOINT_SPEED, REC_HZ, Cell, PhysicsGlitch
from .tasks import Task

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
TOOLS = ["look", "move_joints", "move_tool", "move_tool_path", "move_tool_relative", "gripper", "wait", "end_episode"]
TRACKS = ("vision", "state")


def xyz(vector, digits=5):
    return "(" + ", ".join(f"{v:.{digits}f}" for v in vector) + ")"


def camera_readings(cell):
    """Pinhole calibration. Pixel centres start at (0, 0) in the top left."""
    i = cell.m.camera("wrist").id
    width, height = cell.m.cam_resolution[i]
    fovy = cell.m.cam_fovy[i]
    focal = 0.5 * height / math.tan(math.radians(fovy / 2))
    centre = cell.d.cam_xpos[i] * 1000
    # MuJoCo uses OpenGL camera axes, +X right, +Y up, -Z forward.
    right, up, back = cell.d.cam_xmat[i].reshape(3, 3).T
    return (
        f"wrist camera: {width}x{height}, vertical FOV {fovy:g} deg, pinhole, no distortion, "
        f"fx=fy={focal:.3f} px, cx={(width-1)/2:.1f}, cy={(height-1)/2:.1f}\n"
        f"camera in base frame: centre mm {xyz(centre, 2)}, right {xyz(right)}, down {xyz(-up)}, forward {xyz(-back)}"
    )


def wrist_readings(cell):
    # The gripper body's +X is the fixed pad normal toward the moving pad.
    opening, _, palm = cell.d.body("gripper").xmat.reshape(3, 3).T
    angle = math.degrees(math.atan2(opening[1], opening[0])) % 180
    azimuth = f"{angle:.1f} deg" if math.hypot(*opening[:2]) > 1e-5 else "vertical"

    return (
        f"{camera_readings(cell)}\n"
        f"gripper in base frame: approach {xyz(-palm)}, closing axis (moving toward fixed) {xyz(-opening)}, "
        f"axis angle in XY {azimuth} from +X toward +Y modulo 180"
    )


def jpeg(arr) -> bytes:
    b = io.BytesIO()
    Image.fromarray(arr).save(b, format="JPEG", quality=85)
    return b.getvalue()


class Episode:
    def __init__(self, task: Task, seed: int, run_dir: Path | None = None, track: str = "vision",
                 agent: str = "", harness: str = "", render: bool = True):
        if track not in TRACKS:
            raise ValueError(f"track must be one of {TRACKS}")
        self.task, self.seed, self.track = task, seed, track
        self.run_dir = Path(run_dir) if run_dir else None
        self.render_images = render
        self.cell = Cell(task.cell_spec(seed), record=self.run_dir is not None)
        self.turns = 0
        self.motion_targets = 0
        self.action_start_s = self.cell.d.time
        self.done = False
        self.result = None
        self.glitches = 0
        self.t_wall0 = time.time()
        self.meta = dict(benchmark="pmbench", version=__version__, task=task.id, seed=seed, track=track,
                         turn_budget=task.turn_budget, agent=agent, harness=harness,
                         started=time.strftime("%Y-%m-%d %H:%M:%S"), wire_len_mm=task.cell.wire_len * 1e3,
                         n_wires=task.cell.n_wires)
        self.meta["observation"] = "calibrated-wrist-v1" if track == "vision" else "scripted"
        self.meta["cell"] = dataclasses.asdict(self.cell.spec)   # exactly what was built (replay, verify)
        if self.run_dir:
            (self.run_dir / "images").mkdir(parents=True, exist_ok=True)
            (self.run_dir / "states").mkdir(exist_ok=True)
            self._write_meta()
            self._flush_states()
        self.log("start", text=f"{task.id} seed {seed}, {task.turn_budget} turns, track {track}")

    # ------------------------------------------------------------------------------------------ recording
    def log(self, kind, **kw):
        ev = dict(t=round(self.cell.d.time, 3), wall=time.strftime("%Y-%m-%d %H:%M:%S"), turn=self.turns, kind=kind, **kw)
        if self.run_dir:
            with open(self.run_dir / "events.jsonl", "a") as f:
                f.write(json.dumps(ev) + "\n")
        return ev

    def _write_meta(self):
        (self.run_dir / "meta.json").write_text(json.dumps(self.meta, indent=1))

    def _flush_states(self):
        if not self.run_dir:
            return
        t, q, spring = self.cell.take_frames()
        if self.done:
            # Re-score the exact settled pose, including the interval after the last video frame.
            if t and t[-1] == self.cell.d.time:
                t.pop()
                q.pop()
            t.append(self.cell.d.time)
            q.append(self.cell.d.qpos.copy())
        if not t:
            t, q = [self.cell.d.time], [self.cell.d.qpos.astype(np.float32).copy()]
        sd = self.run_dir / "states"
        n = len(list(sd.glob("*.npz")))
        np.savez_compressed(sd / f"{n:05d}.npz", t=np.array(t), qpos=np.stack(q), qpos_spring=spring)

    # ------------------------------------------------------------------------------------------ what the agent gets
    def header(self):
        left = self.task.turn_budget - self.turns
        return f"[turn {self.turns} of {self.task.turn_budget}: {left} left]"

    def readings(self):
        c = self.cell
        q = np.degrees(c.joints())
        load = c.servo_load() * 100
        p, pitch, _ = c.tool_pose()
        s = ("joints (deg): " + ", ".join(f"{n} {v:.1f}" for n, v in zip(JOINTS, q)) +
             "\nservo load (% of stall torque): " + ", ".join(f"{n} {v:.0f}" for n, v in zip(JOINTS, load)) +
             f"\njaw tip from the arm's own kinematics (mm, base frame): x {p[0]*1e3:.1f}, y {p[1]*1e3:.1f}, "
             f"z {p[2]*1e3:.1f}; tool pitch {pitch:.1f} deg (90 = pointing straight down), wrist roll {q[4]:.1f} deg")
        s += "\n" + jaw_reading(c) + "\n" + wrist_readings(c)
        return s

    # ------------------------------------------------------------------------------------------ tools
    def call(self, tool: str, args: dict | None = None):
        """Return text and a wrist JPEG, or None for no observation."""
        args = dict(args or {})
        if self.done:
            return (f"The episode is over ({self.result['ended']}). Final score: {self.result['score']} "
                    f"of {self.task.max_score}. No more commands are executed."), None
        if tool not in TOOLS:
            return f"{self.header()}\nUnknown tool {tool!r}; tools: {', '.join(TOOLS)}. (Not counted as a turn.)", None
        self.turns += 1
        c = self.cell
        t0 = c.d.time
        if tool == "end_episode":
            self.log("cmd", tool=tool, args=args, sim_from=round(t0, 3), text="end_episode")
            self.finish("agent ended the episode")
            return f"{self.header()}\nEpisode ended by you. Final score: {self.result['score']} of {self.task.max_score}.", None
        snap = c.snapshot()
        try:
            note = self._run(tool, args)
        except PhysicsGlitch as e:
            c.restore(snap)
            self.glitches += 1
            self.log("physics_glitch", tool=tool, args=args, text=str(e))
            note = ("The simulator stopped the command after a stability check. The pre-command pose was restored. "
                    "Try a slower or smaller motion.")
        except (KeyError, TypeError, ValueError) as e:
            note = f"Bad arguments for {tool}: {e}. Nothing moved."
        # Capture the wrist view before any final release and settling, without advancing simulation time.
        path = f"images/{self.turns:05d}.jpg" if self.render_images else None
        img = jpeg(self.cell.wrist_image()) if self.render_images else None
        if path and self.run_dir:
            (self.run_dir / path).write_bytes(img)
        text = f"{self.header()}\n" + (note + "\n" if note else "") + self.readings()
        self.log("cmd", tool=tool, args=args, sim_from=round(t0, 3), image=path, text=text)
        if self.run_dir and len(c.frames_t) > REC_HZ * 60:
            self._flush_states()
        if self.turns >= self.task.turn_budget:
            self.finish("turn budget used up")
            text += f"\nThat was your last turn: the episode is over. Final score: {self.result['score']} of {self.task.max_score}."
        return text, img

    def _speed(self, a, key="speed"):
        cap = self.task.joint_speed_cap
        return MAX_JOINT_SPEED * float(np.clip(float(a.get(key, 1.0)), 0.05, cap))

    def _ik_target(self, pos, pitch_t, roll, grip):
        c = self.cell
        q, ep, ea = c.ik(pos, float(np.clip(pitch_t, -90, 90)), roll_deg=roll)
        q[5] = c.target[5] if grip is None else math.radians(float(grip))
        if roll is None:
            q[4] = c.target[4]
        return q, ep, ea

    def _move(self, target, speed):
        """Count each arm target sent to the controller, including blocked attempts."""
        self.motion_targets += 1
        return self.cell.move_joints(target, speed=speed)

    def _run(self, tool, a):
        c = self.cell
        if tool == "look":
            if a.get("robot_part") is None:
                return ""
            return mesh_page(a["robot_part"], a.get("page", 0))
        if tool == "move_joints":
            tgt = c.target.copy()
            for i, n in enumerate(JOINTS):
                if a.get(n) is not None:
                    tgt[i] = math.radians(float(a[n]))
            return self._note(tgt, self._move(tgt, speed=self._speed(a)))
        if tool in ("move_tool", "move_tool_relative"):
            p, pitch, _ = c.tool_pose()
            if tool == "move_tool":
                pos = np.array([a["x_mm"], a["y_mm"], a["z_mm"]], float) / 1e3
                pitch_t = float(a["pitch_deg"]) if a.get("pitch_deg") is not None else pitch
            else:
                pos = p + np.array([a.get("dx_mm", 0), a.get("dy_mm", 0), a.get("dz_mm", 0)], float) / 1e3
                pitch_t = pitch + float(a.get("dpitch_deg", 0) or 0)
            roll = a.get("roll_deg")
            if roll is None and a.get("droll_deg") is not None:
                roll = math.degrees(c.joints()[4]) + float(a["droll_deg"])
            q, ep, ea = self._ik_target(pos, pitch_t, roll, a.get("gripper"))
            note = ""
            if ep > 0.002 or abs(ea) > 2:
                note = (f"NOT REACHABLE as asked: the closest the arm can get is {ep*1e3:.1f} mm away and "
                        f"{ea:+.1f} deg off in pitch (joint limits / reach). ")
            return note + self._note(q, self._move(q, speed=self._speed(a)))
        if tool == "move_tool_path":
            pts = a.get("points") or []
            if not pts or len(pts) > 20:
                return "points: give 1 to 20 waypoints. Nothing moved."
            notes = []
            for k, w in enumerate(pts):
                p, pitch, _ = c.tool_pose()
                pos = np.array([w.get("x_mm", p[0] * 1e3), w.get("y_mm", p[1] * 1e3), w.get("z_mm", p[2] * 1e3)], float) / 1e3
                q, ep, ea = self._ik_target(pos, w.get("pitch_deg", pitch), w.get("roll_deg"), w.get("gripper"))
                if ep > 0.002 or abs(ea) > 2:
                    notes.append(f"waypoint {k + 1}: NOT REACHABLE ({ep*1e3:.1f} mm, {ea:+.1f} deg off); stopped before it.")
                    break
                rn = self._note(q, self._move(q, speed=self._speed({"speed": w.get("speed", a.get("speed", 1.0))})))
                if rn != "Move done.":
                    notes.append(f"waypoint {k + 1}: {rn} Stopped there.")
                    break
            else:
                notes.append(f"All {len(pts)} waypoints done.")
            return " ".join(notes)
        if tool == "gripper":
            tgt = c.target.copy()
            tgt[5] = math.radians(float(a["angle_deg"]))
            return self._note(tgt, self._move(tgt, speed=self._speed(a)))
        if tool == "wait":
            c.settle(float(np.clip(float(a.get("seconds", 1.0)), 0.0, 10.0)))
            return ""
        raise ValueError(tool)

    @staticmethod
    def _note(tgt, r):
        err = np.array(r["error_deg"])
        bad = [i for i in range(6) if abs(err[i]) > 2.0]
        if not bad:
            return "Move done."
        return ("Move done, but these joints did not reach their goal (blocked by contact or the load): " +
                ", ".join(f"{JOINTS[i]} {err[i]:+.1f} deg" for i in bad) + ".")

    # ------------------------------------------------------------------------------------------ end of episode
    def finish(self, reason: str, usage: dict | None = None):
        """End the episode: open the gripper, let everything settle, score the released wires, write result.json."""
        if self.done:
            if usage:
                self.result["usage"] = usage
                self._write_result()
            return self.result
        self.done = True
        c = self.cell
        action_sim_s = round(c.d.time - self.action_start_s, 6)
        try:
            tgt = c.target.copy(); tgt[5] = math.radians(30.0)
            c.move_joints(tgt, speed=1.0)
            c.settle(2.0)
        except PhysicsGlitch as e:
            self.glitches += 1
            self.log("physics_glitch", tool="finish", text=str(e))
        mujoco.mj_kinematics(c.m, c.d)
        wires = c.all_wire_points()
        sc = self.task.score(wires, seed=self.seed)
        self.result = dict(**sc, seed=self.seed, track=self.track, observation=self.meta["observation"], turns_used=self.turns,
                           turn_budget=self.task.turn_budget, ended=reason, physics_glitches=self.glitches,
                           motion_targets=self.motion_targets, action_sim_s=action_sim_s,
                           sim_s=round(c.d.time, 2), wall_s=round(time.time() - self.t_wall0, 1),
                           agent=self.meta["agent"], harness=self.meta["harness"], version=self.meta["version"],
                           final_wires_mm=[np.round(P * 1e3, 2).tolist() for P in wires])
        if usage:
            self.result["usage"] = usage
        self.log("end", text=f"{reason}; score {sc['score']} of {self.task.max_score}, {sc['gems']} Gem clip(s)")
        if self.run_dir:
            self._flush_states()
            self.meta.update(finished=time.strftime("%Y-%m-%d %H:%M:%S"), score=sc["score"], gems=sc["gems"])
            self._write_meta()
            self._write_result()
        return self.result

    def _write_result(self):
        if self.run_dir:
            (self.run_dir / "result.json").write_text(json.dumps(self.result, indent=1))
