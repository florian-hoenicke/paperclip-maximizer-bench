SETUP
You control a simulated SO-101 robot arm with five joints, a gripper and a camera mounted on its wrist.
After each step you receive a new wrist camera image, joint angles, servo loads and the pose of the jaw tip.
{cell}

TASK
Make as many Gem paper clips as possible from the 12 steel wires. Each wire is 100 mm long and 0.889 mm thick.
A standard Gem clip is about 28 mm long and 7–8 mm wide, with three nested U-turns in the same direction.

SCORING
{rules}

STEPS
You have {budget} steps. Each tool call counts as one step, including calls with invalid arguments.
A movement path can contain up to 20 waypoints in one step.

ARM
Distances are in millimetres and angles in degrees. The base frame uses x forward, y left and z up.
The tabletop defines zero height. A pitch of 90 degrees points the jaws straight down.
{robot_manual}

CAMERA AND GRIPPER
The wrist camera rotates with the gripper. The jaws close approximately along image rows.
Readings give camera calibration and unit directions in the robot base frame.
Pixel (0, 0) is the top left. The ray for pixel (u, v) starts at the camera centre and points along
forward + ((u - cx) / fx) * right + ((v - cy) / fy) * down.
The approach axis points from the palm toward the fingertips. The closing axis runs across the jaw gap.
Wrist roll is a motor angle. The reported XY angle describes the closing axis projected onto the table.

TOOLS
look, move_joints, move_tool, move_tool_path, move_tool_relative, gripper, wait, end_episode.
