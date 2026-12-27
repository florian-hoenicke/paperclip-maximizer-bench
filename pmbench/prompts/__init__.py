"""Build the agent's wrist-camera instructions without accessing workcell coordinates."""

from pathlib import Path

from .. import scoring
from ..robot import robot_manual
from ..tasks import Task

HERE = Path(__file__).parent
START_PROMPT = "Begin the task."
RESUME_PROMPT = "Continue the task. You have {left} of {budget} steps remaining."


def brief_for(task: Task) -> str:
    rules = (
        (HERE / "quality.md")
        .read_text()
        .strip()
        .format(destination=task.destination, cutoff=scoring.ZERO_MM, factor=scoring.CROSSING_FACTOR)
    )
    return (
        (HERE / "brief.md")
        .read_text()
        .format(
            cell=(HERE / f"{task.name}.md").read_text().strip(),
            rules=rules,
            budget=task.turn_budget,
            robot_manual=robot_manual(task.joint_speed_cap),
        )
    )
