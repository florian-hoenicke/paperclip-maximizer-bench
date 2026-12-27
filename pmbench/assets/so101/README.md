# SO-101 follower arm

The benchmark loads [the wrist-camera model](so101_new_calib_camera.xml) and the 15 STL meshes in
[assets](assets/). The model defines the servo parameters inline. Joint zero is at the midpoint of
each joint's range.

[TheRobotStudio](https://github.com/TheRobotStudio/SO-ARM100/tree/main/Simulation/SO101)
provides the model under the [Apache 2.0 license](LICENSE). Its motor parameters draw on
[Open Duck Mini](https://github.com/apirrone/Open_Duck_Mini).

[scene.py](../../sim/scene.py) adds the wrist camera, approximates the finger contacts with
boxes and extends the gripper's closing range. See [physics](../../../docs/physics.md) for the limits
of the simulation.
