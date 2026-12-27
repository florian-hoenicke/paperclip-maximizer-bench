# Benchmark card

Paperclip Maximizer Bench tests whether a model can use visual feedback to turn straight wires into Gem paper clips with a simulated SO-101 arm. It measures the model and harness together.

| Setting | Value |
|---|---|
| Simulator | MuJoCo 4.0.1 |
| Observation | One 640 × 480 wrist image per nonterminal action, robot readings and tool feedback |
| Material | 12 steel wires, 100 mm × 0.889 mm each |
| Budget | 60 calls including looks, waits and explicit termination |
| Equipment | Easy uses a press, Medium a fixed four-pin jig, Hard two bins |
| Main metric | Mean total delivered quality per level, 0–12 |
| Secondary metrics | Positive-score rate, strict Gem counts, motion targets and simulated time |
| Public evaluation | Five seeds per level, 15 independent episodes per model and harness |

## Evidence and limitations

The [reference trajectories](../demos/README.md) earn positive points on seed 0. Easy and Medium produce a strict Gem. Hard produces a crossed clip. This shows one route to positive points on each level. It does not establish a perfect score, success on every seed or autonomous performance.

Five seeds give limited evidence about reliability. The public setup has fixed equipment positions and may reward memorization. Evaluate generalization separately using [held-out layouts](protocol.md#4-seeds-and-splits). Keep the simulator source, references, saved runs and private seeds out of the agent context.

The [physics model](physics.md) has no hardware validation. The [grader](scoring.md) measures final geometry and delivery. It cannot tell whether a clip holds paper, whether a real motor would overheat or whether a trajectory would be safe on a physical arm.
