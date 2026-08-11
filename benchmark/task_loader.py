"""Load and validate benchmark task instances."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from environment import TransactionRule

TASK_DIRECTORY = Path(__file__).parent / "tasks"
Difficulty = Literal["easy", "medium", "hard"]


@dataclass(frozen=True)
class TaskInstance:
    task_id: str
    family: str
    instruction: str
    max_experiments: int
    difficulty: Difficulty
    rule: TransactionRule

    def public_info(self) -> dict[str, Any]:
        """Return agent-visible metadata; deliberately exclude ground truth."""
        return {
            "task_id": self.task_id, "family": self.family,
            "instruction": self.instruction, "max_experiments": self.max_experiments,
            "difficulty": self.difficulty,
        }


def _parse_task(data: dict[str, Any], source: Path) -> TaskInstance:
    required = {"task_id", "family", "instruction", "max_experiments", "difficulty", "rule"}
    missing = required - data.keys()
    if missing:
        raise ValueError(f"{source.name}: missing fields {sorted(missing)}")
    if data["difficulty"] not in {"easy", "medium", "hard"}:
        raise ValueError(f"{source.name}: invalid difficulty")
    if not isinstance(data["max_experiments"], int) or data["max_experiments"] < 1:
        raise ValueError(f"{source.name}: max_experiments must be positive")
    try:
        rule = TransactionRule(**data["rule"])
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{source.name}: invalid rule: {exc}") from exc
    if not 0 <= rule.minimum_amount <= 500:
        raise ValueError(f"{source.name}: minimum_amount must be between 0 and 500")
    return TaskInstance(
        task_id=str(data["task_id"]), family=str(data["family"]),
        instruction=str(data["instruction"]), max_experiments=data["max_experiments"],
        difficulty=data["difficulty"], rule=rule,
    )


def load_task(task_id: str, task_directory: Path = TASK_DIRECTORY) -> TaskInstance:
    if not task_id or Path(task_id).name != task_id:
        raise ValueError("task_id must be a simple filename stem")
    path = task_directory / f"{task_id}.json"
    if not path.is_file():
        raise FileNotFoundError(f"Unknown task: {task_id}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path.name}: root must be an object")
    task = _parse_task(data, path)
    if task.task_id != task_id:
        raise ValueError(f"{path.name}: task_id does not match filename")
    return task


def list_tasks(difficulty: Difficulty | None = None, task_directory: Path = TASK_DIRECTORY) -> list[str]:
    ids = sorted(path.stem for path in task_directory.glob("*.json"))
    return [task_id for task_id in ids if difficulty is None or load_task(task_id, task_directory).difficulty == difficulty]
