# Third-party material

| What | Where | Source | License |
|---|---|---|---|
| SO-101 follower arm model (MJCF + STL meshes, "new calibration" with wrist camera mount) | `pmbench/assets/so101/` | [TheRobotStudio/SO-ARM100](https://github.com/TheRobotStudio/SO-ARM100), `Simulation/SO101` | Apache-2.0 (`pmbench/assets/so101/LICENSE`) |
| MuJoCo (runtime dependency, not vendored) | – | [google-deepmind/mujoco](https://github.com/google-deepmind/mujoco) | Apache-2.0 |

Changes to the SO-101 model are made at load time in `pmbench/sim/scene.py` (jaw collision boxes, wrist camera
element, gripper closing range). The camera-equipped MJCF file and its meshes are unmodified.

The README animations use [Workshop](https://polyhaven.com/a/workshop) and
[Wood Table 001](https://polyhaven.com/a/wood_table_001) from Poly Haven (CC0).
