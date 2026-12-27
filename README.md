# Paperclip Maximizer Bench

**Can frontier models make paper clips with a robot arm?**

![GPT-6.3 bends a wire against the green bin and drops a misshapen clip inside. The attempt scores zero.](docs/media/workshop.webp)

*GPT-6.3 on Hard, seed 0. The wire landed in the bin, but its shape missed the target by 6.86 mm. The episode scored 0 out of 12.*

Each model gets **12 straight steel wires and 60 actions**. It controls a simulated SO-101 arm in MuJoCo using a wrist camera, joint angles, servo loads and gripper readings. It has to find the wires itself. There is no time limit.

## Three levels

The following loops show **scripted demonstrations** on seed 0. We used simulator coordinates to plan them. The opening loop shows an actual model run. All four are edited Blender replays of recorded motion, with interpolated frames and close-ups for viewers. Models see only the 640 × 480 wrist images from MuJoCo.

### Easy · Paper clip machine

![The arm loads a straight wire, pushes the orange paddle and the machine releases a clip into its tray.](docs/media/easy.webp)

The arm loads a wire from the rack into the empty press and pushes the orange paddle. The press makes three bends, tips the clip into its tray and springs back. [Machine design](docs/press.md)

**0.654 points** · 1 strict Gem · 4 actions · `--task easy`

### Medium · Four polished pins

![The gripper bends a wire around the four fixed pins, lifts the clip and drops it in the green bin.](docs/media/medium.webp)

The arm makes each bend itself, using four fixed steel pins. It then has to lift the clip off the narrow jig without pulling it out of shape. [Jig design](docs/four-pins.md)

**0.728 points** · 1 strict Gem · 5 actions · `--task medium`

### Hard · Loose wires

![The gripper separates a wire from the pile and uses the walls of the output bin to bend it. The strands cross.](docs/media/hard.webp)

The arm starts with two bins and a pile of wires. In this [scripted example](demos/README.md#how-the-arm-makes-a-clip-on-hard), it uses the bin walls and rim to make the folds. The strands cross, costing 20% of the points.

**0.708 points** · 0 strict Gems · 47 actions · `--task hard`

## Scoring

Only wires entirely inside the correct tray or bin after release and settling can earn points. The grader checks the bends, flatness, outline and similarity to an ideal Gem. For each eligible wire, it measures the 3D root-mean-square distance to the template after alignment.

| Error | Clear strands | Crossed or overlapping strands |
|---|---:|---:|
| 0 mm | 1.00 | 0.80 |
| 2 mm | 0.89 | 0.71 |
| 3 mm | 0.75 | 0.60 |
| 6 mm or more | 0 | 0 |

The score is the sum of up to 12 points. Report the mean per level over seeds 0–4 and the proportion of episodes scoring above zero. The [scoring guide](docs/scoring.md) and [agent instructions](pmbench/prompts/quality.md) give the exact rules.

## Run the benchmark

Install [uv](https://docs.astral.sh/uv/) and use Python 3.11 or newer. The null agent ends immediately and should score zero on all three levels.

```bash
uv sync --locked --extra dev
uv run --locked pmbench tasks
uv run --locked pmbench run --agent null --seeds 0 --out runs/smoke
uv run --locked pmbench report runs/smoke
```

For a model run, use a signed-in Codex or Claude Code CLI. Replace `MODEL_ID` with the exact model ID. The default runs all three levels on five public seeds each.

```bash
uv run --locked pmbench run --agent codex --model MODEL_ID --seeds public --out runs/model
uv run --locked pmbench check-submission runs/model
uv run --locked pmbench report runs/model
```

Use `--agent claude-code` for Claude Code. A call can contain a path of up to 20 waypoints. The model receives one observation when the path ends.

- [Installation, replay and verification](docs/reproduction.md) · [Scripted demonstrations](demos/README.md)
- [Evaluation protocol](docs/protocol.md) · [Benchmark card](docs/benchmark-card.md) · [Physics and assumptions](docs/physics.md)
- [Related work](docs/related-work.md) · [Contributing results](CONTRIBUTING.md) · [Citation](CITATION.cff) · [License](LICENSE) · [Third-party assets](LICENSE-3RD-PARTY.md)
