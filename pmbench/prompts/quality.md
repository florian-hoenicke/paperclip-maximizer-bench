Maximize total delivered quality, up to 12 points. After the gripper opens and the scene settles
for two seconds, only wires entirely inside the {destination} are graded. Everything else earns zero.

IDEAL GEM TEMPLATE
The target is a flat wire with four parallel straight legs and three nested semicircles.
The centreline spans 28.004 by 6.565 mm before adding wire thickness. Both free ends are included.
These are drawing dimensions local to the clip. They give no positions in the robot workspace.
For the exact template, multiply every drawing unit below by 0.8753624114 mm.
Trace the wire in order using pairs (along, across) in drawing units.
1. Start at (10, 1.5). Go straight to (28.75, 1.5).
2. Follow a semicircle bulging to the right of radius 2.25 to (28.75, 6).
3. Go straight to (3.5, 6).
4. Follow a semicircle bulging to the left of radius 3 to (3.5, 0).
5. Go straight to (28.75, 0).
6. Follow a semicircle bulging to the right of radius 3.75 to (28.75, 7.5).
7. Go straight to (12, 7.5) and stop.
Right and left refer to the side of the drawing where the arc bulges. All turns go the same way.
The two right arcs share a centre. The grader uses 37, 14, 50, 18, 50, 23 and 33 equal intervals
for these seven parts, respectively, sampling the arcs at equal angles. Total wire length is 100 mm.

HOW POINTS ARE AWARDED
A clip must pass all the following checks to earn any points.
- At least three U-turns in the same direction, each turning at least 150 degrees within 25 mm.
- No point more than 2.5 mm from the best-fit plane.
- Minimum-area centreline rectangle with length 80–125% and width 60–160% of the ideal dimensions.
- At least 0.80 turning-profile similarity. This compares cumulative direction changes along
  the wire at 256 samples, allowing either direction, mirroring, rotation and up to 10 mm of
  shift. Similarity is one minus RMS angular error divided by the corresponding straight-wire error.

Each eligible clip earns max(0, 1 - (d / {cutoff:g})²) points. The error d is the root-mean-square
3D distance in mm from the ideal Gem. Pair 257 equally spaced positions by distance along each
wire, including both ends. Use the best alignment over translation, rotation, reflection and
either end first. This distance allows no sliding along the wire, scaling or stretching.
A perfect match earns 1 point, 2 mm earns about 0.89, 3 mm earns 0.75 and {cutoff:g} mm or more earns zero.
If strands cross or overlap in the best-fit plane, multiply those points by {factor:g} once.
Only clips passing the shape checks without a crossing or overlap count as strict Gems.
The ranking uses total points. Time and number of waypoints do not affect points.
