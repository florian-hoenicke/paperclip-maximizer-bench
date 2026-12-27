"""Reference agents that run in-process (no LLM): the floors of the benchmark.

null   : ends the episode at once. Scores what untouched wires score (0 on every task).
random : spends the whole budget on random but valid commands over the bin (random jaw-tip poses, gripper angles
         and pushes). Shows what undirected contact does to the wires by chance.
"""

from __future__ import annotations

import numpy as np

from .env import Episode


def run_null(ep: Episode):
    ep.call("end_episode", {})
    return ep.result


def run_random(ep: Episode, rng_seed: int = 0):
    rng = np.random.default_rng(rng_seed)
    while not ep.done:
        k = rng.integers(4)
        if k == 0:
            a = dict(
                x_mm=rng.uniform(160, 270),
                y_mm=rng.uniform(-75, 75),
                z_mm=rng.uniform(2, 60),
                pitch_deg=rng.uniform(30, 90),
                roll_deg=rng.uniform(-90, 90),
                speed=rng.uniform(0.1, 1.0),
            )
            ep.call("move_tool", a)
        elif k == 1:
            ep.call("gripper", dict(angle_deg=rng.uniform(-12, 60), speed=rng.uniform(0.1, 1.0)))
        elif k == 2:
            ep.call(
                "move_tool_relative",
                dict(
                    dx_mm=rng.uniform(-20, 20),
                    dy_mm=rng.uniform(-20, 20),
                    dz_mm=rng.uniform(-15, 15),
                    speed=rng.uniform(0.1, 0.5),
                ),
            )
        else:
            ep.call(
                "move_tool_relative",
                dict(dpitch_deg=rng.uniform(-20, 20), droll_deg=rng.uniform(-45, 45), speed=rng.uniform(0.1, 0.5)),
            )
    return ep.result


AGENTS = {"null": run_null, "random": run_random}
