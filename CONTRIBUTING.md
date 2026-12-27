# Contributing

## Submit a public result

1. Follow the [reproduction guide](docs/reproduction.md). Use a clean output folder for one model, harness, version and effort setting. Evaluate all three difficulties on seeds 0–4. Use only the wrist camera.
2. Run `pmbench check-submission`. Keep the output JSON, the Markdown report and the original episodes. Include failed attempts and interruptions in your accounting.
3. Open a [results issue](.github/ISSUE_TEMPLATE/results.yml). Link the exact benchmark commit, harness code or CLI version and settings, summary and reviewable recordings. Review artifacts for private data before posting. If an artifact cannot be shared, explain why.
4. Public results are provisional. A maintainer should reproduce the checks and review the harness before listing an entry. A held-out result requires an independent rerun on a reserved split. No such ranking has been published yet.

Single seeds, alternate prompts, privileged state and retrieval across episodes belong in clearly labeled exploratory reports. Document the source and overlap of any retrieved examples.

## Add a harness

Start the episode server (`pmbench serve`), connect the agent to its MCP bridge
(`pmbench mcp`, with `PMBENCH_URL` set), and call `/finish` at the end.
Follow [protocol §6](docs/protocol.md#6-harness-disclosure) and the
[reference implementation](pmbench/harness.py). Save the exact `brief.txt`
and `prompt.txt`. Persist `harness_settings` in the completed `meta.json`, including
`harness_version`, effort and every setting that can affect results. Include a test
that checks the single wrist image, the empty starting context and the action count.

## Add a task

1. Define the level in [the task registry](pmbench/tasks.py) with a unique recording ID. Add its equipment description in [prompts](pmbench/prompts/).
2. Test the metric on synthetic positive, borderline and invalid examples.
3. Show a nonzero scripted or human trajectory under the proposed budget and a zero null baseline.
4. Document observations, allowed actions, hints, failure cases and limitations.

## Development

```bash
uv sync --locked --extra dev
uv run --locked ruff check pmbench tests demos
uv run --locked pytest -q
```

Include a regression test for behavior changes. Review the
[versioning rules](docs/protocol.md#9-versioning) before changing physics, grading, tools, prompts or budgets.
