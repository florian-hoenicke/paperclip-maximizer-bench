# Reproduce a result

## Install

Use Python 3.11 or newer and [uv](https://docs.astral.sh/uv/). Install FFmpeg for MP4 replays. On headless Linux install OSMesa and set `MUJOCO_GL=osmesa` and `PYOPENGL_PLATFORM=osmesa`, or build the included [Dockerfile](../Dockerfile). On macOS use the native OpenGL backend.

```bash
uv sync --locked --extra dev
uv run --locked ruff check pmbench tests demos
uv run --locked pytest -q
uv run --locked pmbench tasks
```

Each level allows 60 actions. The default `--task all` runs all three levels. Select one with `--task easy`, `--task medium` or `--task hard`, or combine levels with `--task easy,medium`.

## Public evaluation

Use one clean directory for each model, harness and settings configuration. The following runs a do-nothing baseline on all five public seeds per level. Replace `--agent null` with `--agent codex --model MODEL_ID` or `--agent claude-code --model MODEL_ID` for a signed-in CLI.

```bash
out="$(mktemp -d)"
uv run --locked pmbench run --agent null --seeds public --out "$out"
uv run --locked pmbench check-submission "$out" > "$out/check.json"
uv run --locked pmbench report "$out" --markdown "$out/report.md"
```

The checker expects 15 complete episodes, one per level and seed. It checks task identity, settings, logs, observations and the score from the final pose. It cannot prove that a harness withheld private information. Disclose deviations and failures under the [protocol](protocol.md).

## Inspect an episode

```bash
episode="$(dirname "$(find "$out" -name result.json -print -quit)")"
uv run --locked pmbench verify "$episode"
uv run --locked pmbench replay "$episode"
uv run --locked pmbench view "$out"
```

The viewer runs locally on port 8670. The replay shows the simulated scene and the wrist image. The scripted demonstrations have [separate reproduction instructions](../demos/README.md). Keep those files outside model contexts.

## Private evaluation

Set `PMBENCH_HELDOUT_SEEDS` to five distinct comma-separated nonnegative integers outside 0–4. Use `--seeds heldout` for new wire placements or `--seeds heldout-layouts` to also translate the equipment. Keep each split in a separate private directory. Logs and recordings contain the actual seeds. Use `verify` on individual episodes. The submission checker accepts only the public matrix.

The optional `--task medium-matte` rendering control changes the table and lighting on Medium. It uses the same physics and scoring, and is excluded from the public matrix.
