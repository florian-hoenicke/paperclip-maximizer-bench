"""MCP (stdio) server with the arm's tools: a thin proxy to the episode server (pmbench/server.py), so the
simulation survives agent restarts. Any MCP-capable agent harness can drive Paperclip Maximizer Bench through it.

    PMBENCH_URL=http://127.0.0.1:<port> python -m pmbench.mcp_bridge

Every tool call counts as one turn of the episode's budget; each result starts with "[turn k of N: m left]".
"""
from __future__ import annotations

import base64
import json
import os
import urllib.request

from mcp.server.fastmcp import FastMCP, Image

BASE = os.environ.get("PMBENCH_URL", "http://127.0.0.1:8660")
mcp = FastMCP("arm")


def _call(tool, **args):
    args = {k: v for k, v in args.items() if v is not None}
    req = urllib.request.Request(BASE + "/call", data=json.dumps(dict(tool=tool, args=args)).encode(),
                                 headers={"Content-Type": "application/json"})
    # The local simulation can be busy solving a stack of clips for a long time.
    # A client disconnect does not cancel that motion, and retrying moves twice.
    with urllib.request.urlopen(req, timeout=None) as r:
        res = json.loads(r.read())
    out = [res["text"]]
    if res.get("image"):
        out.append(Image(data=base64.b64decode(res["image"]), format="jpeg"))
    return out


@mcp.tool()
def look(robot_part: int | None = None, page: int = 0):
    """Current wrist image and arm readings. Optionally include one page of a robot part's
    mesh triangles in its body frame, using the part ID from the manual and a zero-based page.
    Each look costs one step."""
    return _call("look", robot_part=robot_part, page=page if robot_part is not None else None)


@mcp.tool()
def move_joints(shoulder_pan: float | None = None, shoulder_lift: float | None = None, elbow_flex: float | None = None,
                wrist_flex: float | None = None, wrist_roll: float | None = None, gripper: float | None = None,
                speed: float = 1.0):
    """Set any combination of the five joint targets and the gripper together in degrees. Omitted targets stay unchanged.
    Speed is a fraction of full servo speed (0.05-1). Returns wrist image, readings and any blocked joints."""
    return _call("move_joints", shoulder_pan=shoulder_pan, shoulder_lift=shoulder_lift, elbow_flex=elbow_flex,
                 wrist_flex=wrist_flex, wrist_roll=wrist_roll, gripper=gripper, speed=speed)


@mcp.tool()
def move_tool(x_mm: float, y_mm: float, z_mm: float, pitch_deg: float | None = None, roll_deg: float | None = None,
              gripper: float | None = None, speed: float = 1.0):
    """Move the jaw tip to a point in the arm's base frame (mm: x forward, y left, z up from the table top) with
    the tool pitched down by pitch_deg (0 horizontal, 90 straight down; default: keep). The heading is set by the
    position (a 5-axis arm). roll_deg sets the wrist roll; gripper (deg) the jaw. Uses the arm's own inverse
    kinematics; if the pose is out of reach the arm goes to the closest pose it can and says so."""
    return _call("move_tool", x_mm=x_mm, y_mm=y_mm, z_mm=z_mm, pitch_deg=pitch_deg, roll_deg=roll_deg,
                 gripper=gripper, speed=speed)


@mcp.tool()
def move_tool_path(points: list[dict], speed: float = 1.0):
    """Execute up to 20 waypoints in one step. Each waypoint can combine movement, rotation and grip. Fields are
    {"x_mm", "y_mm", "z_mm", optional "pitch_deg", "roll_deg", "gripper", "speed"} (omitted values keep the current
    ones). Stops at the first unreachable or blocked waypoint and reports its index."""
    return _call("move_tool_path", points=points, speed=speed)


@mcp.tool()
def move_tool_relative(dx_mm: float = 0, dy_mm: float = 0, dz_mm: float = 0, dpitch_deg: float = 0,
                       droll_deg: float | None = None, speed: float = 1.0):
    """Move the jaw tip by an offset (mm, base frame: x forward, y left, z up) and change the pitch/roll by the
    given degrees."""
    return _call("move_tool_relative", dx_mm=dx_mm, dy_mm=dy_mm, dz_mm=dz_mm, dpitch_deg=dpitch_deg,
                 droll_deg=droll_deg, speed=speed)


@mcp.tool()
def gripper(angle_deg: float, speed: float = 1.0):
    """Set the moving jaw in degrees. The pads meet near -12.032 degrees. The upper limit is about
    100 degrees. Readings report the actual angle, projected tip opening in mm and servo load."""
    return _call("gripper", angle_deg=angle_deg, speed=speed)


@mcp.tool()
def wait(seconds: float = 1.0):
    """Let time pass (0-10 s) without commanding anything, e.g. to let things settle."""
    return _call("wait", seconds=seconds)


@mcp.tool()
def end_episode():
    """End the episode now. The gripper opens and the scene settles before scoring."""
    return _call("end_episode")


if __name__ == "__main__":
    mcp.run()
