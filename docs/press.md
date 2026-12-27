# Easy · Spring-return press

The press starts empty. The arm picks one of twelve wires from a slotted rack, lays it in the guide channel, releases it and pushes an orange paddle. The task limits the commanded joint speed to 0.45 rad/s.

The paddle drives a 195 mm slide. A sprung plunger gives the gripper room to continue moving near the stop. Racks turn three pinions in sequence. Cam ramps raise and lower the forming parts. At the end of the stroke the machine tips the clip into its own tray. A preloaded spring pulls the carriage home when the arm withdraws.

The press has no motor. The arm supplies the input force. The [contact tests](../tests/test_contact_press.py) check the first gear with and without teeth and compare return strokes with and without the spring. The [seed 0 demonstration](../demos/easy/plan.json) uses ordinary arm commands.

The mechanism is a simulation design. Contact parameters, clearances and spring forces have not been validated on a physical press. See the [MuJoCo construction](../pmbench/sim/contact_press.py) and the [model brief](../pmbench/prompts/easy.md).
