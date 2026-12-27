# Scripted demonstrations

Each trajectory starts with 12 straight wires on public seed 0. The arm delivers one wire and ends the episode. All three use the same tools, physics, action limit and grader as the benchmark. They are privileged examples and do not count as model results.

| Plan | Actions | Motion targets | Points | Strict Gems |
|---|---:|---:|---:|---:|
| [Easy](easy/plan.json) | 4 | 17 | 0.653899 | 1 |
| [Medium](medium/plan.json) | 5 | 60 | 0.728496 | 1 |
| [Hard](hard/plan.json) | 47 | 46 | 0.708148 | 0 |

We used simulator coordinates and intermediate checkpoints to design the moves, then selected successful plans from repeated trials. The press sequence adapts a move by Astra 6.3. The four-pin sequence adapts moves by Opus 5.6. The runner starts from reset and executes ordinary arm commands. It does not edit object poses, apply external forces or restore checkpoints during the scored episode.

The examples establish positive points on one seed. They give no estimate of reliability, optimal performance or transfer to other layouts. Keep these files outside model contexts and workspaces.

## Replay from a fresh simulation

Each level has a `plan.json` with the ordered tool calls and expected result, and a `settled.json` with the final 12 wire centrelines in metres. The [runner](run.py) starts the simulation from the plan's seed and regrades the final recording. It fails if any simulator fault occurs or the score, strict count, action count or motion target count changes.

Run these commands at the repository root with fresh output directories. Contact simulation can take several minutes.

```bash
uv run --locked python demos/run.py easy runs/demo/easy
uv run --locked python demos/run.py medium runs/demo/medium
uv run --locked python demos/run.py hard runs/demo/hard
uv run --locked pmbench report runs/demo
```

To check scoring alone, run `uv run --locked --extra dev pytest -q tests/test_demos.py`. These tests grade the saved centrelines without simulating the arm.

The original runs used macOS on arm64, Python 3.14.5, MuJoCo 4.0.1 and NumPy 2.5.5. Small numerical differences between platforms can change a grasp.

## How the arm makes a clip on Hard

The arm uses only the walls and rim of the green bin for support. It sends 46 individual waypoints and ends the episode with its 47th action.

![One wire through pickup, both end folds and the middle fold, beside the target](hard/sequence.svg)

1. Grasp a raised strand near one end and lift it free of the pile.
2. Bring the short end against the inside of a wall. Rotate the wrist as the
   arm presses forward, folding the strand around the stationary finger.
3. Lay the wire diagonally across a corner of the bin. The two edges support
   it high enough for the gripper to release and take a new grip.
4. Fold the opposite end against the adjacent wall. Use the corner again to
   grip near the middle.
5. Fold the middle against the first wall, bring the ends together and release
   the clip over the bin.

The delivered wire (zero-based index 11) has three same-direction U-turns,
a 25.9 × 9.0 mm outline and a 2.033 mm RMS error. Its projected strands cross.
This is the only failed strict check. The [grading rule](../docs/scoring.md#distance-and-points)
awards 80% of the distance-based points.
