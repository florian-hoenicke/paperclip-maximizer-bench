"""Aggregate episode results into the leaderboard.

Groups are descriptive. Check submission completeness before interpreting intervals.
The percentile bootstrap can be unstable or degenerate for small samples.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from . import __version__, tasks


def collect(runs: Path) -> list[dict]:
    rows = []
    for p in sorted(Path(runs).rglob("result.json")):
        r = json.loads(p.read_text())
        if r.get("unranked") or r["track"] not in ("vision", "state"):
            continue
        r["path"] = str(p.parent)
        rows.append(r)
    return rows


def boot_ci(x, n_boot=10000, seed=0):
    x = np.asarray(x, float)
    if len(x) < 2:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    means = rng.choice(x, size=(n_boot, len(x)), replace=True).mean(1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def table(rows, n_boot=10000):
    groups = defaultdict(list)
    for r in rows:
        task = tasks.BY_ID[r["task"]]
        metric, budget = r["metric"], r["turn_budget"]
        if r["version"] != __version__ or metric != tasks.METRIC or budget != task.turn_budget:
            raise ValueError("Result does not match the benchmark version, metric and budget")
        groups[(r["agent"], r["harness"], r["track"], task.id)].append(r)
    out = []
    for (agent, harness, track, task_id), rs in groups.items():
        s = [r["score"] for r in rs]
        lo, hi = boot_ci(s, n_boot)
        tok = [((r.get("usage") or {}).get("input_tokens", 0) + (r.get("usage") or {}).get("output_tokens", 0)) for r in rs]
        stats = dict(successes=sum(r["success"] for r in rs), success_rate=float(np.mean([r["success"] for r in rs])))
        stats.update(
            strict_one=float(np.mean([r["gems"] >= 1 for r in rs])),
            strict_five=float(np.mean([r["gems"] >= 5 for r in rs])),
            mean_strict=float(np.mean([r["gems"] for r in rs])),
        )
        for field in ("motion_targets", "action_sim_s", "scoring_clips"):
            if all(field in r for r in rs):
                stats[field] = float(np.mean([r[field] for r in rs]))
        out.append(
            dict(
                **stats,
                metric=tasks.METRIC,
                agent=agent,
                harness=harness,
                track=track,
                task=task_id,
                n=len(rs),
                mean=float(np.mean(s)),
                lo=lo,
                hi=hi,
                gems=sum(r["gems"] for r in rs),
                seeds=sorted({r["seed"] for r in rs}),
                turns=float(np.mean([r["turns_used"] for r in rs])),
                tokens=float(np.mean(tok)),
                max_score=rs[0]["max_score"],
                version=__version__,
                turn_budget=rs[0]["turn_budget"],
            )
        )
    return out


def leaderboard_markdown(rows, n_boot=10000):
    tab = table(rows, n_boot)
    lines = [f"## Paperclip Maximizer Bench {__version__}", ""]
    for track in sorted({x["track"] for x in tab}):
        tr = [x for x in tab if x["track"] == track]
        label = "Wrist only" if track == "vision" else "Scripted demonstrations"
        lines.append(f"### Mean delivered quality points out of 12 within {tasks.ACTION_BUDGET} actions ({label})\n")
        by_agent = defaultdict(dict)
        for row in tr:
            by_agent[row["agent"], row["harness"]][row["task"]] = row
        present = {row["task"] for row in tr}
        levels = [task for task in tasks.TASKS.values() if task.id in present]
        lines.append("| Agent | Harness | " + " | ".join(task.key for task in levels) + " | Strict Gems |")
        lines.append("|---|---|" + "---|" * len(levels) + "---|")

        def rank(agent):
            return -sum(row["mean"] for row in by_agent[agent].values()), agent

        for ag, hn in sorted(by_agent, key=rank):
            cells, gems = [], 0
            for level in levels:
                x = by_agent[ag, hn].get(level.id)
                if x is None:
                    cells.append("–")
                    continue
                gems += x["gems"]
                ci = "" if x["n"] < 2 else f" [{x['lo']:.2f}, {x['hi']:.2f}]"
                cells.append(f"{x['mean']:.2f}{ci} · {x['success_rate']:.1%} success ({x['successes']}/{x['n']})")
            lines.append(f"| {ag} | {hn} | " + " | ".join(cells) + f" | {gems} |")
        lines.append("")
        lines.extend(
            [
                "**Per-episode results and efficiency**",
                "",
                "| Agent | Harness | Task | Scoring clips | Strict Gems | ≥1 strict | ≥5 strict | Actions | Motion targets | Simulated s |",
                "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for x in tr:

            def mean_value(field):
                return f"{x[field]:.2f}" if field in x else "–"

            lines.append(
                f"| {x['agent']} | {x['harness']} | {tasks.BY_ID[x['task']].key} | "
                f"{mean_value('scoring_clips')} | {x['mean_strict']:.2f} | "
                f"{x['strict_one']:.1%} | {x['strict_five']:.1%} | {x['turns']:.2f} | "
                f"{mean_value('motion_targets')} | {mean_value('action_sim_s')} |"
            )
        lines.extend(
            [
                "",
                "Counts and seconds are means. Percentages show the share of episodes reaching each "
                "strict count at the end. Actions, motion targets and simulated time do not affect points.",
                "",
            ]
        )
    lines.append(
        "Success rate is the share of episodes earning a positive score on the delivery metric. "
        "Brackets show 95% bootstrap confidence intervals over episodes when n ≥ 2."
    )
    return "\n".join(lines) + "\n"
