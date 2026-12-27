# Physics model and validation

The [scene builder](../pmbench/sim/scene.py) compiles a MuJoCo 4.0.1 model for each seed. All levels use the same SO-101, taped fingers and 40-link wire. These are simulation parameters. No physical arm or wire batch has been calibrated against them.

## Arm model and hardware limits

TheRobotStudio's SO-101 follower MJCF supplies link transforms, masses, inertias, five arm joint ranges and six position actuators. The controller retains the supplied gains and ±3.35 N·m torque limits. It ramps targets at up to 3 rad/s on Medium and Hard and 0.45 rad/s on Easy. Cartesian motion uses inverse kinematics. The fixed torque limits can overestimate available torque during motion. The model omits voltage sag, thermal derating, measured backlash and torque-speed curves.

A convex collision hull around the wrist would fill the jaw opening. Collision boxes follow slices of the finger meshes. Each inside face has a 0.30 mm simulated grip strip. The effective sliding friction coefficient is 0.9 on tape and 0.5 on exposed plastic. These are estimates. The command range stops at first tape contact, near −11.54°. The vendor lower limit of −10° would leave a gap. Compliant contacts can allow numerical penetration under load.

The simulated wrist camera is a 640 × 480 pinhole camera with 75° vertical field of view. MuJoCo renders the model input without lens distortion, motion blur or sensor noise. The [robot manual](../pmbench/robot.py) derives dimensions and camera geometry from an isolated arm. It contains no task geometry. Joint angles, actuator loads and jaw pose come from the simulator.

## No. 1 clip wire

[USITC publication 5418, p. I-8](https://www.usitc.gov/publications/701_731/pub5418.pdf) gives a diameter range of 0.034–0.036 inches for No. 1 paper clips. We use the midpoint, 0.889 mm. The [original investigation](https://www.usitc.gov/publications/701_731/pub2829.pdf) identifies low-carbon steel as the primary raw material. We use [AISI 1018 properties](https://www.azom.com/article.aspx?ArticleID=6115) as estimates. Actual wire properties depend on the alloy and drawing history.

| Quantity | Value |
|---|---:|
| Length | 100 mm |
| Density | 7,870 kg/m³ |
| Mass | 0.4885 g |
| Young's modulus | 205 GPa |
| Yield stress | 370 MPa |
| Fully plastic moment | 43.33 N·mm |
| Stiffness per joint | 2.514 N·m/rad |

Each wire consists of 40 capsule links with ball joints. Each link has the mass of a 2.5 mm steel cylinder. The spring stiffness is EI divided by link length, with I = πd⁴/64. When the bending moment exceeds σᵧd³/6, the [cell](../pmbench/sim/cell.py) advances the joint's spring rest pose to retain the excess bend. This ideal plastic model omits strain hardening. Tight bends are limited by link spacing. Springback has no real-wire calibration.

## Numerical checks

The integration step is 0.25 ms. Each wire joint uses 8 × 10⁻⁶ kg·m² of numerical armature and 0.01 N·m·s/rad of damping. These affect transient motion. The guard detects nonfinite motion, excessive generalized velocity, or wire speeds of at least 6 m/s immediately or above 3 m/s for 2 ms on one wire. The simulator restores the pre-command pose, clears velocities, logs the fault and charges the action. A fault during final settling invalidates a submission.

The [physics tests](../tests/test_physics.py) cover mass, beam deflection, plastic set and fault recovery. [Robot tests](../tests/test_robot.py) check actuator limits and tape geometry. [Calibration tests](../tests/test_calibration.py) compare reported rays with rendered wire pixels. These checks establish internal consistency only.
