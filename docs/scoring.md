# Scoring

The [task](../pmbench/tasks.py) checks delivery after automatic release and two seconds of settling. Each wire has 41 centreline points. On Easy every point must lie inside the press tray. On Medium and Hard every point must be inside the green bin, between its floor and rim. All other wires receive zero and skip shape grading.

## Delivered quality

The [grader](../pmbench/scoring.py) compares each delivered wire to the [Gem template shown to agents](../pmbench/prompts/quality.md). The 100 mm reference wire has four straight legs and three semicircles. Its centreline spans 28.004 × 6.565 mm.

A wire must meet all four conditions to earn points.

1. At least three U-turns in the same direction, each turning at least 150° within 25 mm of wire.
2. Every centreline point within 2.5 mm of the best-fit plane.
3. Minimum-area rectangle on that plane between 80% and 125% of the ideal length and between 60% and 160% of its width.
4. Turning-profile similarity of at least 0.80. The grader compares cumulative turns at 256 samples, allowing either direction, reflection, rotation and up to 10 mm of shift along the wire. It normalizes the angular error by the straight-wire error.

## Distance and points

The grader samples 257 equally spaced points along each 3D centreline including both ends. It minimizes root-mean-square distance over translation, rotation, reflection and either endpoint first. This distance allows no sliding, scaling or stretching.

For an eligible wire with error **d** in millimetres, award **max(0, 1 − (d / 6)²)**. Multiply by 0.8 once if any nonadjacent segments cross or overlap in the best-fit plane. An eligible wire without a crossing is a **strict Gem**. A strict Gem can still score zero if its distance reaches 6 mm.

Round each wire's points to six decimals and sum them for an episode score between 0 and 12. A positive total counts as success. Strict counts, simulated time and the number of motions are separate diagnostics.

The [tests](../tests/test_scoring.py) cover alignment, the distance cutoff, crossings and partial delivery. The grader measures shape. It has no test for holding paper and has not been validated against human judgments.
