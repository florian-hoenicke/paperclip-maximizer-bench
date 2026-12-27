# Medium · Four polished pins

A slotted rack supports twelve straight wires. Four fixed pins and a separate wire rest stand on the table. The gripper supplies the bending force and lifts the finished wire into the green bin.

The base is 10 mm high. Side notches leave a 4 mm waist along a 16 mm section so the jaws can reach the wire. The support is rounded around the close pair of pins. A separate rest supports the long end during loading.

Three pins are 1.3 mm in diameter and the large pin is 3.8 mm. Each has a 1 mm straight section and a 2.5 mm tapered tip. The small tips have a bevel facing the gap. Their contact meshes match the visible shape. The assumed sliding friction coefficient between wire and polished pins is 0.25. The coefficient on the base is 0.4.

The [optional hint](../pmbench/prompts/medium.md) suggests a loading position and bending sequence relative to the pins. It gives no workspace coordinates. The [simulation](../pmbench/sim/four_pins.py) and [tests](../tests/test_four_pins.py) specify the surfaces, seating and contact forces. The [reference trajectory](../demos/medium/plan.json) demonstrates one extraction.
